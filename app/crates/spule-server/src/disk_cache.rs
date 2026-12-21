// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

//! The second tier of the prefix cache: saved session states on disk.
//!
//! When the in-memory cache ([`crate::cache`]) evicts a state, and for every state it
//! holds when the server stops, the engine writes the session to a snapshot file
//! (`spule_session_save`; with tensor parallelism every rank writes its own part on its
//! own machine). This index remembers what each file holds, so that a later prompt that
//! extends one of those histories, also after a restart, loads the file instead of
//! prefilling the history again. The index lives in memory: at startup the engine
//! rebuilds it from the files' own descriptions, newest first, and deletes the files it
//! does not index.
//!
//! A file is named by its key, a SHA-256 of the history. Its meta (stored in the file)
//! spells the history out and says what kind of state it is; a load succeeds only if
//! the stored meta equals the one the index expects, so a hash collision or a stale
//! file can never load a wrong state.

use crate::backend::ImageKey;
use crate::cache::{prefix_images_match, EntryKind};
use crate::vision::Sha256;

/// Length of a snapshot key (`SPULE_SNAPSHOT_KEY_BYTES`).
pub const SNAPSHOT_KEY_BYTES: usize = 32;

/// A snapshot file's key: the SHA-256 of its history.
pub type SnapshotKey = [u8; SNAPSHOT_KEY_BYTES];

const META_MAGIC: &[u8; 4] = b"SPM1";
const KEY_MAGIC: &[u8; 4] = b"SPK1";
/// Bytes of one image in the encoded history.
const IMAGE_BYTES: usize = 8 + 8 + 4 + 4 + 32;

/// The history as bytes: token count and tokens, image count and images.
fn encode_history(tokens: &[u32], images: &[ImageKey]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + 4 * tokens.len() + IMAGE_BYTES * images.len());
    out.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
    for t in tokens {
        out.extend_from_slice(&t.to_le_bytes());
    }
    out.extend_from_slice(&(images.len() as u32).to_le_bytes());
    for im in images {
        out.extend_from_slice(&(im.token_offset as u64).to_le_bytes());
        out.extend_from_slice(&(im.token_span as u64).to_le_bytes());
        out.extend_from_slice(&im.width.to_le_bytes());
        out.extend_from_slice(&im.height.to_le_bytes());
        out.extend_from_slice(&im.content_hash);
    }
    out
}

/// The key of a history (independent of the kind of state).
pub fn snapshot_key(tokens: &[u32], images: &[ImageKey]) -> SnapshotKey {
    let mut h = Sha256::new();
    h.update(KEY_MAGIC);
    h.update(&encode_history(tokens, images));
    h.finalize()
}

/// The meta stored with a snapshot.
pub fn encode_meta(kind: EntryKind, tokens: &[u32], images: &[ImageKey]) -> Vec<u8> {
    let history = encode_history(tokens, images);
    let mut out = Vec::with_capacity(5 + history.len());
    out.extend_from_slice(META_MAGIC);
    out.push(match kind {
        EntryKind::Snapshot => 0,
        EntryKind::Generation => 1,
    });
    out.extend_from_slice(&history);
    out
}

/// A snapshot's meta, decoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotMeta {
    pub kind: EntryKind,
    pub tokens: Vec<u32>,
    pub images: Vec<ImageKey>,
}

/// Parses [`encode_meta`]'s bytes; None for anything else.
pub fn decode_meta(bytes: &[u8]) -> Option<SnapshotMeta> {
    struct Reader<'a>(&'a [u8]);
    impl Reader<'_> {
        fn take<const N: usize>(&mut self) -> Option<[u8; N]> {
            let (head, rest) = self.0.split_first_chunk::<N>()?;
            self.0 = rest;
            Some(*head)
        }
        fn u32(&mut self) -> Option<u32> {
            self.take::<4>().map(u32::from_le_bytes)
        }
        fn u64(&mut self) -> Option<u64> {
            self.take::<8>().map(u64::from_le_bytes)
        }
    }
    let mut r = Reader(bytes);
    if &r.take::<4>()? != META_MAGIC {
        return None;
    }
    let kind = match r.take::<1>()?[0] {
        0 => EntryKind::Snapshot,
        1 => EntryKind::Generation,
        _ => return None,
    };
    let n_tokens = r.u32()? as usize;
    if r.0.len() < n_tokens.checked_mul(4)? {
        return None;
    }
    let tokens = (0..n_tokens).map(|_| r.u32()).collect::<Option<Vec<_>>>()?;
    let n_images = r.u32()? as usize;
    if r.0.len() != n_images.checked_mul(IMAGE_BYTES)? {
        return None;
    }
    let mut images = Vec::with_capacity(n_images);
    for _ in 0..n_images {
        images.push(ImageKey {
            token_offset: usize::try_from(r.u64()?).ok()?,
            token_span: usize::try_from(r.u64()?).ok()?,
            width: r.u32()?,
            height: r.u32()?,
            content_hash: r.take::<32>()?,
        });
    }
    Some(SnapshotMeta { kind, tokens, images })
}

/// Parses a snapshot file name (`<key in lower-case hex>.spule`).
pub fn key_from_file_name(name: &str) -> Option<SnapshotKey> {
    let hex = name.strip_suffix(".spule")?;
    if hex.len() != 2 * SNAPSHOT_KEY_BYTES {
        return None;
    }
    let mut key = [0u8; SNAPSHOT_KEY_BYTES];
    for (i, byte) in key.iter_mut().enumerate() {
        let digit = |c: u8| match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            _ => None,
        };
        *byte = digit(hex.as_bytes()[2 * i])? << 4 | digit(hex.as_bytes()[2 * i + 1])?;
    }
    Some(key)
}

/// The file name of a key.
pub fn file_name(key: &SnapshotKey) -> String {
    let mut name: String = key.iter().map(|b| format!("{b:02x}")).collect();
    name.push_str(".spule");
    name
}

#[derive(Debug, Clone)]
struct DiskEntry {
    key: SnapshotKey,
    tokens: Vec<u32>,
    images: Vec<ImageKey>,
    kind: EntryKind,
    bytes: u64,
    last_used: u64,
}

/// A usable file: its index in the index, how many prompt tokens it covers, its kind.
/// Valid until the index changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiskHit {
    pub index: usize,
    pub tokens: usize,
    pub kind: EntryKind,
}

/// What the snapshot files hold, within a size budget (least recently used first out).
/// Files dropped from the index stay on disk until the engine prunes the directory;
/// their bytes count as garbage until then.
#[derive(Debug)]
pub struct DiskIndex {
    entries: Vec<DiskEntry>,
    budget: u64,
    used: u64,
    garbage: u64,
    /// Use stamps: new uses count up from the middle of the range, files found at
    /// startup (newest first) count down from it, so each is older than the last.
    clock: u64,
    oldest: u64,
}

const CLOCK_START: u64 = 1 << 62;

impl DiskIndex {
    pub fn new(budget: u64) -> Self {
        Self {
            entries: Vec::new(),
            budget,
            used: 0,
            garbage: 0,
            clock: CLOCK_START,
            oldest: CLOCK_START,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn budget(&self) -> u64 {
        self.budget
    }

    /// Bytes of the indexed files.
    pub fn used_bytes(&self) -> u64 {
        self.used
    }

    /// Bytes of files that left the index and are not deleted yet.
    pub fn garbage_bytes(&self) -> u64 {
        self.garbage
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// The file with the longest history that is a prefix of `(prompt, images)` (ties
    /// go to the most recently used), with the image rules of the memory cache.
    pub fn lookup(&self, prompt: &[u32], images: &[ImageKey]) -> Option<DiskHit> {
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                !e.tokens.is_empty()
                    && prompt.starts_with(&e.tokens)
                    && prefix_images_match(&e.images, images, e.tokens.len())
            })
            .max_by_key(|(_, e)| (e.tokens.len(), e.last_used))
            .map(|(index, e)| DiskHit {
                index,
                tokens: e.tokens.len(),
                kind: e.kind,
            })
    }

    /// Every history with its last use (for realigning a prompt on them).
    pub fn histories(&self) -> impl Iterator<Item = (&[u32], &[ImageKey], u64)> {
        self.entries
            .iter()
            .map(|e| (e.tokens.as_slice(), e.images.as_slice(), e.last_used))
    }

    pub fn key(&self, hit: DiskHit) -> SnapshotKey {
        self.entries[hit.index].key
    }

    /// The meta the file of `hit` must hold.
    pub fn meta(&self, hit: DiskHit) -> Vec<u8> {
        let e = &self.entries[hit.index];
        encode_meta(e.kind, &e.tokens, &e.images)
    }

    pub fn touch(&mut self, hit: DiskHit) {
        let now = self.tick();
        self.entries[hit.index].last_used = now;
    }

    /// Marks the entry of `key` as just used; false if there is none.
    pub fn touch_key(&mut self, key: &SnapshotKey) -> bool {
        match self.find(key) {
            Some(hit) => {
                self.touch(hit);
                true
            }
            None => false,
        }
    }

    /// The entry of `key`, as a hit.
    pub fn find(&self, key: &SnapshotKey) -> Option<DiskHit> {
        self.entries.iter().position(|e| &e.key == key).map(|index| DiskHit {
            index,
            tokens: self.entries[index].tokens.len(),
            kind: self.entries[index].kind,
        })
    }

    /// Drops the entry of `hit` (its file becomes garbage).
    pub fn remove(&mut self, hit: DiskHit) {
        let e = self.entries.swap_remove(hit.index);
        self.used -= e.bytes;
        self.garbage += e.bytes;
    }

    pub fn contains_key(&self, key: &SnapshotKey) -> bool {
        self.entries.iter().any(|e| &e.key == key)
    }

    /// Whether a prompt-end snapshot file serves `(tokens, images)` nearly as well as its
    /// own would: one whose history is a prefix of it, at most `slack` tokens shorter. Any
    /// prompt that extends `tokens` extends that history too and needs at most `slack`
    /// more tokens of prefill, so writing `tokens` would buy little. That file now stands
    /// in for this state and counts as used. (A generation end state does not count: its
    /// file leaves the index at its next load.)
    pub fn covers(&mut self, tokens: &[u32], images: &[ImageKey], slack: usize) -> bool {
        let found = self.entries.iter().position(|e| {
            e.kind == EntryKind::Snapshot
                && !e.tokens.is_empty()
                && e.tokens.len() + slack >= tokens.len()
                && tokens.starts_with(&e.tokens)
                && prefix_images_match(&e.images, images, e.tokens.len())
        });
        if let Some(index) = found {
            let now = self.tick();
            self.entries[index].last_used = now;
        }
        found.is_some()
    }

    /// Indexes a file of `bytes` (replacing an entry with the same key) as the most
    /// recently used one, or as least recently used if `oldest` (for files found at
    /// startup, inserted newest first). Least recently used entries leave the index to
    /// keep it within the budget; their files become garbage. A file larger than the
    /// whole budget, or found at startup with the budget full of newer ones, is not
    /// indexed (it becomes garbage itself); returns whether it was.
    pub fn insert(
        &mut self,
        key: SnapshotKey,
        meta: SnapshotMeta,
        bytes: u64,
        oldest: bool,
    ) -> bool {
        if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            let e = self.entries.swap_remove(pos);
            self.used -= e.bytes;
            // The new file replaced the old one under the same name.
        }
        if bytes > self.budget || (oldest && self.used + bytes > self.budget) {
            self.garbage += bytes;
            return false;
        }
        while self.used + bytes > self.budget {
            let Some(lru) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(i, _)| i)
            else {
                break;
            };
            let e = self.entries.swap_remove(lru);
            self.used -= e.bytes;
            self.garbage += e.bytes;
        }
        let last_used = if oldest {
            self.oldest = self.oldest.saturating_sub(1);
            self.oldest
        } else {
            self.tick()
        };
        self.used += bytes;
        self.entries.push(DiskEntry {
            key,
            tokens: meta.tokens,
            images: meta.images,
            kind: meta.kind,
            bytes,
            last_used,
        });
        true
    }

    /// The keys of all indexed files (what a prune keeps).
    pub fn keys(&self) -> Vec<SnapshotKey> {
        self.entries.iter().map(|e| e.key).collect()
    }

    /// Whether deleting the garbage is due: when it would push the disk use past the
    /// budget, or once it is a quarter of the budget.
    pub fn needs_prune(&self) -> bool {
        self.garbage > 0 && (self.used + self.garbage > self.budget || self.garbage >= self.budget / 4)
    }

    /// The directory was pruned to [`Self::keys`].
    pub fn pruned(&mut self) {
        self.garbage = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use EntryKind::{Generation, Snapshot};

    fn meta(kind: EntryKind, tokens: &[u32]) -> SnapshotMeta {
        SnapshotMeta {
            kind,
            tokens: tokens.to_vec(),
            images: Vec::new(),
        }
    }

    fn image(offset: usize, hash: u8) -> ImageKey {
        ImageKey {
            token_offset: offset,
            token_span: 3,
            width: 28,
            height: 28,
            content_hash: [hash; 32],
        }
    }

    #[test]
    fn meta_round_trips_and_rejects_anything_else() {
        let images = vec![image(1, 0xAB), image(5, 0xCD)];
        let tokens = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, u32::MAX];
        let bytes = encode_meta(Generation, &tokens, &images);
        let m = decode_meta(&bytes).unwrap();
        assert_eq!((m.kind, &m.tokens, &m.images), (Generation, &tokens, &images));
        assert_eq!(decode_meta(&encode_meta(Snapshot, &[], &[])).unwrap(), meta(Snapshot, &[]));
        // Truncated, extended, wrong magic or kind: rejected.
        for cut in 0..bytes.len() {
            assert!(decode_meta(&bytes[..cut]).is_none(), "cut at {cut}");
        }
        let mut longer = bytes.clone();
        longer.push(0);
        assert!(decode_meta(&longer).is_none());
        let mut bad = bytes.clone();
        bad[0] = b'X';
        assert!(decode_meta(&bad).is_none());
        bad = bytes.clone();
        bad[4] = 2;
        assert!(decode_meta(&bad).is_none());
        // A huge token count does not allocate before the length check.
        let mut huge = encode_meta(Snapshot, &[], &[]);
        huge[5..9].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(decode_meta(&huge).is_none());
    }

    #[test]
    fn keys_depend_on_the_history_only() {
        let a = snapshot_key(&[1, 2, 3], &[]);
        assert_eq!(a, snapshot_key(&[1, 2, 3], &[]));
        assert_ne!(a, snapshot_key(&[1, 2], &[]));
        assert_ne!(a, snapshot_key(&[1, 2, 3], &[image(0, 1)]));
        assert_ne!(snapshot_key(&[1, 2, 3], &[image(0, 1)]), snapshot_key(&[1, 2, 3], &[image(0, 2)]));
        // Token boundaries are part of the encoding.
        assert_ne!(snapshot_key(&[0x0102], &[]), snapshot_key(&[0x01, 0x02], &[]));
        let name = file_name(&a);
        assert_eq!(name.len(), 64 + 6);
        assert_eq!(key_from_file_name(&name), Some(a));
        assert_eq!(key_from_file_name(&name.to_uppercase().replace(".SPULE", ".spule")), None);
        assert_eq!(key_from_file_name(&format!("{name}.tmp.12")), None);
        assert_eq!(key_from_file_name("notes.spule"), None);
    }

    #[test]
    fn lookup_prefers_the_longest_then_the_newest() {
        let mut d = DiskIndex::new(1000);
        assert!(d.insert([1; 32], meta(Snapshot, &[1, 2]), 10, false));
        assert!(d.insert([2; 32], meta(Generation, &[1, 2, 3, 4]), 10, false));
        assert!(d.insert([3; 32], meta(Snapshot, &[1, 2, 9]), 10, false));
        let hit = d.lookup(&[1, 2, 3, 4, 5], &[]).unwrap();
        assert_eq!((hit.tokens, hit.kind, d.key(hit)), (4, Generation, [2; 32]));
        assert_eq!(d.key(d.lookup(&[1, 2, 7], &[]).unwrap()), [1; 32]);
        assert!(d.lookup(&[5], &[]).is_none());
        assert_eq!(decode_meta(&d.meta(hit)).unwrap(), meta(Generation, &[1, 2, 3, 4]));
        // Same key again: replaced, not duplicated.
        assert!(d.insert([2; 32], meta(Snapshot, &[1, 2, 3, 4]), 20, false));
        assert_eq!((d.len(), d.used_bytes()), (3, 40));
        assert_eq!(d.lookup(&[1, 2, 3, 4], &[]).unwrap().kind, Snapshot);
        // Images within the history must match.
        let im = image(0, 7);
        let with = SnapshotMeta { images: vec![im.clone()], ..meta(Snapshot, &[8, 8, 8, 8]) };
        assert!(d.insert([4; 32], with, 10, false));
        assert!(d.lookup(&[8, 8, 8, 8, 1], std::slice::from_ref(&im)).is_some());
        assert!(d.lookup(&[8, 8, 8, 8, 1], &[image(0, 6)]).is_none());
        assert!(d.lookup(&[8, 8, 8, 8, 1], &[]).is_none());
    }

    #[test]
    fn budget_evicts_least_recently_used_and_counts_garbage() {
        let mut d = DiskIndex::new(100);
        d.insert([1; 32], meta(Snapshot, &[1]), 40, false);
        d.insert([2; 32], meta(Snapshot, &[2]), 40, false);
        let hit = d.lookup(&[1], &[]).unwrap();
        d.touch(hit);
        // [2] is now the least recently used.
        d.insert([3; 32], meta(Snapshot, &[3]), 40, false);
        assert!(d.contains_key(&[1; 32]) && !d.contains_key(&[2; 32]) && d.contains_key(&[3; 32]));
        assert_eq!((d.used_bytes(), d.garbage_bytes()), (80, 40));
        // Touching by key: [1] was used before [3], now after it.
        assert!(d.touch_key(&[1; 32]) && !d.touch_key(&[2; 32]));
        assert_eq!(d.find(&[3; 32]).map(|h| h.tokens), Some(1));
        assert!(d.needs_prune());
        d.pruned();
        assert!(!d.needs_prune());
        // Larger than the budget: never indexed.
        assert!(!d.insert([4; 32], meta(Snapshot, &[4]), 101, false));
        assert_eq!((d.len(), d.garbage_bytes()), (2, 101));
        d.pruned();
        let hit = d.lookup(&[3, 3], &[]).unwrap();
        d.remove(hit);
        assert_eq!((d.used_bytes(), d.garbage_bytes(), d.len()), (40, 40, 1));
        let mut keys = d.keys();
        keys.sort();
        assert_eq!(keys, vec![[1; 32]]);
    }

    #[test]
    fn startup_order_keeps_the_newest_files() {
        let mut d = DiskIndex::new(120);
        // Found newest first: each later one is older.
        d.insert([1; 32], meta(Snapshot, &[1]), 40, true);
        d.insert([2; 32], meta(Snapshot, &[2]), 40, true);
        d.insert([3; 32], meta(Snapshot, &[3]), 40, true);
        // New saves evict the oldest files first: [3], then [2].
        d.insert([4; 32], meta(Snapshot, &[4]), 40, false);
        assert!(d.contains_key(&[1; 32]) && d.contains_key(&[2; 32]) && !d.contains_key(&[3; 32]));
        d.insert([5; 32], meta(Snapshot, &[5]), 40, false);
        assert!(d.contains_key(&[1; 32]) && !d.contains_key(&[2; 32]));
        // A file found at startup and used since is newer than every other one found.
        let hit = d.lookup(&[1], &[]).unwrap();
        d.touch(hit);
        d.insert([6; 32], meta(Snapshot, &[6]), 40, false);
        assert!(d.contains_key(&[1; 32]) && !d.contains_key(&[4; 32]));
    }

    #[test]
    fn covers_spots_a_close_prefix_on_disk() {
        let mut d = DiskIndex::new(1000);
        d.insert([1; 32], meta(Snapshot, &[1, 2, 3]), 10, false);
        assert!(d.covers(&[1, 2, 3], &[], 0));
        assert!(d.covers(&[1, 2, 3, 4, 5], &[], 2));
        assert!(!d.covers(&[1, 2, 3, 4, 5, 6], &[], 2));
        assert!(!d.covers(&[1, 2, 4], &[], 5));
        assert!(!d.covers(&[1, 2], &[], 5));
        let hist: Vec<_> = d.histories().map(|(t, _, _)| t.to_vec()).collect();
        assert_eq!(hist, vec![vec![1, 2, 3]]);
    }

    #[test]
    fn only_prompt_end_files_cover_and_covering_counts_as_use() {
        let mut d = DiskIndex::new(100);
        // A generation end state leaves the index at its next load: it covers nothing.
        d.insert([1; 32], meta(Generation, &[1, 2, 3]), 40, false);
        assert!(!d.covers(&[1, 2, 3, 4], &[], 5));
        d.insert([2; 32], meta(Snapshot, &[7, 8]), 40, false);
        d.insert([3; 32], meta(Snapshot, &[9]), 20, false);
        // [2] stands in for [7, 8, 9] now, so the next save evicts [1], then [3].
        assert!(d.covers(&[7, 8, 9], &[], 5));
        d.insert([4; 32], meta(Snapshot, &[4]), 40, false);
        assert!(d.contains_key(&[2; 32]) && !d.contains_key(&[1; 32]) && d.contains_key(&[3; 32]));
    }

    #[test]
    fn startup_files_over_the_budget_never_push_out_newer_ones() {
        let mut d = DiskIndex::new(100);
        assert!(d.insert([1; 32], meta(Snapshot, &[1]), 60, true));
        // Older than [1] and too large for what is left: garbage, [1] stays.
        assert!(!d.insert([2; 32], meta(Snapshot, &[2]), 60, true));
        assert!(d.contains_key(&[1; 32]) && !d.contains_key(&[2; 32]));
        assert_eq!((d.used_bytes(), d.garbage_bytes()), (60, 60));
        assert!(d.needs_prune());
        // A smaller older one still fits.
        assert!(d.insert([3; 32], meta(Snapshot, &[3]), 40, true));
        assert_eq!(d.used_bytes(), 100);
    }
}
