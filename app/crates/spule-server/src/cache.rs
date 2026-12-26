// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

//! Prefix cache: saved session states keyed by their token history.
//!
//! spule cannot rewind a session (the GDP layers carry a recurrent state), so a
//! saved state is only reusable when its whole history is a prefix of the new
//! prompt, or becomes one when the prompt's own spelling of the history's text is
//! replaced by the history's tokens ([`crate::realign`]: a reply that the client
//! sent back as text). The engine therefore saves states at points that later
//! prompts tend to share: the end of a prompt, a block boundary inside a long
//! prompt, and the state after a generation (which the next chat turn extends).
//! Every entry holds a full session allocation that grows with its history (about 1.5 GiB
//! at 190k tokens of NemoChonk-Flash), so the cache is a small LRU with a fixed number of
//! slots, and the engine also bounds its bytes (`EngineConfig::prefix_cache_bytes`).
//!
//! States that sampled are saved like any other: the engine reseeds a session
//! with the request's seed at the first decode step of every request, so a saved
//! state never reuses the random numbers of the request that left it.
//!
//! States that leave the cache can go on to the disk tier ([`crate::disk_cache`]):
//! evictions come back as [`Evicted`] with their history.

use crate::backend::ImageKey;
use crate::realign::{realign, Realigned, TokenKind};

/// What a saved state is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntryKind {
    /// A prompt prefix (block boundary or prompt end). Reused by forking it, so it
    /// stays available for further requests.
    Snapshot,
    /// The state after a generation. The next request that extends it takes it out
    /// of the cache instead of forking it: its own end state supersedes it.
    Generation,
}

/// One saved state.
#[derive(Debug)]
struct CacheEntry<S> {
    tokens: Vec<u32>,
    images: Vec<ImageKey>,
    session: S,
    kind: EntryKind,
    last_used: u64,
}

#[derive(Debug)]
pub struct PrefixCache<S> {
    entries: Vec<CacheEntry<S>>,
    capacity: usize,
    clock: u64,
}

/// A state that left the cache, with its history.
#[derive(Debug)]
pub struct Evicted<S> {
    pub tokens: Vec<u32>,
    pub images: Vec<ImageKey>,
    pub kind: EntryKind,
    pub session: S,
    /// Whether the state is worth keeping elsewhere: false when a newer entry with the
    /// same history replaced it, or when it never entered the cache.
    pub keep: bool,
}

impl<S> Evicted<S> {
    fn from_entry(e: CacheEntry<S>, keep: bool) -> Self {
        Self {
            tokens: e.tokens,
            images: e.images,
            kind: e.kind,
            session: e.session,
            keep,
        }
    }
}

/// A usable entry: its index, how many prompt tokens it covers and what kind it is.
/// Valid until the cache changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheHit {
    pub index: usize,
    pub tokens: usize,
    pub kind: EntryKind,
}

impl<S> PrefixCache<S> {
    pub fn new(capacity: usize) -> Self {
        Self {
            entries: Vec::with_capacity(capacity),
            capacity,
            clock: 0,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.capacity > 0
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// The entry with the longest history that is a prefix of `(prompt, images)`
    /// (ties go to the most recently used). An entry never matches if an image in
    /// `images` straddles its length boundary or if any image within the prefix has
    /// different content/dimensions/offset. Looking does not count as use: call
    /// [`Self::touch`] for a hit that gets used.
    pub fn lookup(&self, prompt: &[u32], images: &[ImageKey]) -> Option<CacheHit> {
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                !e.tokens.is_empty()
                    && prompt.starts_with(&e.tokens)
                    && prefix_images_match(&e.images, images, e.tokens.len())
            })
            .max_by_key(|(_, e)| (e.tokens.len(), e.last_used))
            .map(|(index, e)| CacheHit {
                index,
                tokens: e.tokens.len(),
                kind: e.kind,
            })
    }

    /// A version of `prompt` that an entry longer than `min_tokens` covers once the
    /// prompt's respelled runs are replaced by the entry's tokens (see
    /// [`crate::realign`]); the longest such entry wins. [`Self::lookup`] on the
    /// result then finds that entry. `images` must keep their place around it, and
    /// the result must be shorter than `max_len` tokens.
    pub fn realign(
        &self,
        prompt: &[u32],
        images: &[ImageKey],
        min_tokens: usize,
        max_len: usize,
        kind: impl Fn(u32) -> TokenKind,
        decode: impl Fn(&[u32]) -> Option<String>,
    ) -> Option<Realigned> {
        realign_on(self.histories(), prompt, images, min_tokens, max_len, kind, decode)
    }

    /// Every history with its last use (for realigning a prompt on them).
    pub fn histories(&self) -> impl Iterator<Item = (&[u32], &[ImageKey], u64)> {
        self.entries
            .iter()
            .map(|e| (e.tokens.as_slice(), e.images.as_slice(), e.last_used))
    }

    /// Marks the entry of `hit` as just used.
    pub fn touch(&mut self, hit: CacheHit) {
        let now = self.tick();
        self.entries[hit.index].last_used = now;
    }

    pub fn session(&self, hit: CacheHit) -> &S {
        &self.entries[hit.index].session
    }

    /// Removes the entry of `hit` and returns its session.
    pub fn take(&mut self, hit: CacheHit) -> S {
        self.entries.swap_remove(hit.index).session
    }

    /// Whether an entry with exactly this `(tokens, images)` history exists.
    pub fn covers(&self, tokens: &[u32], images: &[ImageKey]) -> bool {
        self.entries
            .iter()
            .any(|e| e.tokens == tokens && e.images == images)
    }

    /// Saves a state. An entry with the same history is replaced; beyond capacity
    /// the least recently used entries are evicted. Returns the states that left or
    /// never entered the cache, so the caller can free, recycle or spill them.
    pub fn insert(
        &mut self,
        tokens: Vec<u32>,
        images: Vec<ImageKey>,
        session: S,
        kind: EntryKind,
    ) -> Vec<Evicted<S>> {
        if self.capacity == 0 || tokens.is_empty() {
            return vec![Evicted {
                tokens,
                images,
                kind,
                session,
                keep: false,
            }];
        }
        let mut evicted = Vec::new();
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.tokens == tokens && e.images == images)
        {
            evicted.push(Evicted::from_entry(self.entries.swap_remove(pos), false));
        }
        evicted.extend(self.make_room());
        let now = self.tick();
        self.entries.push(CacheEntry {
            tokens,
            images,
            session,
            kind,
            last_used: now,
        });
        evicted
    }

    /// Evicts least recently used entries until `n` more fit (all of them if `n`
    /// exceeds the capacity).
    pub fn make_room_for(&mut self, n: usize) -> Vec<Evicted<S>> {
        let mut evicted = Vec::new();
        while self.capacity > 0 && !self.entries.is_empty() && self.entries.len() + n > self.capacity {
            match self.evict_lru() {
                Some(e) => evicted.push(e),
                None => break,
            }
        }
        evicted
    }

    /// Evicts least recently used entries until one more fits, so a new session can
    /// be allocated before it is inserted.
    pub fn make_room(&mut self) -> Vec<Evicted<S>> {
        let mut evicted = Vec::new();
        while self.capacity > 0 && self.entries.len() >= self.capacity {
            evicted.extend(self.evict_lru());
        }
        evicted
    }

    /// Removes the least recently used entry (to free memory).
    pub fn evict_lru(&mut self) -> Option<Evicted<S>> {
        let oldest = self
            .entries
            .iter()
            .enumerate()
            .min_by_key(|(_, e)| e.last_used)
            .map(|(i, _)| i)?;
        Some(Evicted::from_entry(self.entries.swap_remove(oldest), true))
    }

    /// Like [`Self::evict_lru`], but never the most recently used entry.
    pub fn evict_lru_but_newest(&mut self) -> Option<Evicted<S>> {
        if self.entries.len() < 2 {
            return None;
        }
        self.evict_lru()
    }

    /// Puts back an entry just taken out by an eviction, as the least recently used one.
    pub fn restore(&mut self, e: Evicted<S>) {
        self.entries.push(CacheEntry {
            tokens: e.tokens,
            images: e.images,
            session: e.session,
            kind: e.kind,
            last_used: 0,
        });
    }

    /// The session of every entry.
    pub fn sessions(&self) -> impl Iterator<Item = &S> {
        self.entries.iter().map(|e| &e.session)
    }

    /// The most recently used entry's session.
    pub fn newest(&self) -> Option<&S> {
        self.entries.iter().max_by_key(|e| e.last_used).map(|e| &e.session)
    }

    /// Empties the cache, e.g. after an engine failure.
    pub fn clear(&mut self) -> Vec<S> {
        self.entries.drain(..).map(|e| e.session).collect()
    }

    /// Empties the cache, most recently used state first (to spill them all).
    pub fn drain_recent_first(&mut self) -> Vec<Evicted<S>> {
        self.entries.sort_by_key(|e| std::cmp::Reverse(e.last_used));
        self.entries.drain(..).map(|e| Evicted::from_entry(e, true)).collect()
    }
}

/// A version of `prompt` that one of `histories` longer than `min_tokens` covers once
/// the prompt's respelled runs are replaced by that history's tokens (see
/// [`crate::realign`]); the longest such history wins, then the most recently used.
/// `images` must keep their place around it, and the result must be shorter than
/// `max_len` tokens.
pub fn realign_on<'a>(
    histories: impl Iterator<Item = (&'a [u32], &'a [ImageKey], u64)>,
    prompt: &[u32],
    images: &[ImageKey],
    min_tokens: usize,
    max_len: usize,
    kind: impl Fn(u32) -> TokenKind,
    decode: impl Fn(&[u32]) -> Option<String>,
) -> Option<Realigned> {
    let mut candidates: Vec<(&[u32], &[ImageKey], u64)> =
        histories.filter(|(tokens, _, _)| tokens.len() > min_tokens).collect();
    candidates.sort_by_key(|(tokens, _, last_used)| std::cmp::Reverse((tokens.len(), *last_used)));
    candidates.into_iter().find_map(|(tokens, entry_images, _)| {
        let r = realign(tokens, prompt, &kind, &decode)?;
        if r.prompt.len() >= max_len {
            return None;
        }
        let moved = images
            .iter()
            .map(|im| {
                let token_offset = r.map_span(im.token_offset, im.token_span)?;
                Some(ImageKey { token_offset, ..im.clone() })
            })
            .collect::<Option<Vec<_>>>()?;
        prefix_images_match(entry_images, &moved, tokens.len()).then_some(r)
    })
}

/// Checks that `cached_images` matches every image in `prompt_images` falling
/// within `0..prefix_len` and that no prompt image straddles `prefix_len`.
pub(crate) fn prefix_images_match(cached_images: &[ImageKey], prompt_images: &[ImageKey], prefix_len: usize) -> bool {
    let mut matched = 0usize;
    for img in prompt_images {
        let end = img.token_offset.saturating_add(img.token_span);
        if img.token_offset >= prefix_len {
            continue;
        }
        if end > prefix_len {
            // An image straddles the prefix boundary — cannot split an image across prefills.
            return false;
        }
        if cached_images.get(matched) != Some(img) {
            return false;
        }
        matched += 1;
    }
    matched == cached_images.len()
}

/// Tokens at the end of a prompt that a block snapshot stays clear of: that is
/// where a follow-up prompt usually differs (a new question about the same
/// document, an edited last message).
const SNAPSHOT_TAIL_MARGIN: usize = 256;

/// The block boundary inside a prompt where a snapshot is worth taking: the last
/// multiple of `block` that keeps a margin to the prompt end, if it lies at least
/// `min_gain` tokens beyond what is already cached.
pub fn snapshot_point(cached: usize, prompt_len: usize, block: usize, min_gain: usize) -> Option<usize> {
    if block == 0 {
        return None;
    }
    let margin = (block / 2).clamp(1, SNAPSHOT_TAIL_MARGIN);
    let b = prompt_len.checked_sub(margin)? / block * block;
    (b > 0 && b > cached && b - cached >= min_gain.max(1)).then_some(b)
}

/// Like [`snapshot_point`], but adjusts the split boundary so it never cuts
/// through any image token span (including back-to-back or overlapping spans).
pub fn snapshot_point_safe(
    cached: usize,
    prompt_len: usize,
    block: usize,
    min_gain: usize,
    images: &[ImageKey],
) -> Option<usize> {
    let raw_b = snapshot_point(cached, prompt_len, block, min_gain)?;
    let gain = min_gain.max(1);
    let try_shift = |forward: bool| -> Option<usize> {
        let mut b = raw_b;
        loop {
            let mut shifted = false;
            for img in images {
                let start = img.token_offset;
                let end = start.saturating_add(img.token_span);
                if start < b && b < end {
                    let next = if forward { end } else { start };
                    if next <= cached || next >= prompt_len || next - cached < gain {
                        return None;
                    }
                    b = next;
                    shifted = true;
                    break;
                }
            }
            if !shifted {
                return Some(b);
            }
        }
    };
    try_shift(true).or_else(|| try_shift(false))
}

#[cfg(test)]
mod tests {
    use super::*;
    use EntryKind::{Generation, Snapshot};

    fn sessions<S>(evicted: Vec<Evicted<S>>) -> Vec<S> {
        evicted.into_iter().map(|e| e.session).collect()
    }

    #[test]
    fn the_newest_entry_is_never_evicted_for_space() {
        let mut c: PrefixCache<&str> = PrefixCache::new(4);
        assert!(c.evict_lru_but_newest().is_none());
        c.insert(vec![1], vec![], "a", EntryKind::Snapshot);
        c.insert(vec![2], vec![], "b", EntryKind::Snapshot);
        assert_eq!(c.newest(), Some(&"b"));
        assert_eq!(c.evict_lru_but_newest().map(|e| e.session), Some("a"));
        assert!(c.evict_lru_but_newest().is_none());
        assert_eq!(c.sessions().collect::<Vec<_>>(), [&"b"]);
        c.insert(vec![3], vec![], "c", EntryKind::Snapshot);
        let b = c.evict_lru().unwrap();
        c.restore(b);
        assert!(c.lookup(&[2, 9], &[]).is_some());
        assert_eq!(c.newest(), Some(&"c"));
        assert_eq!(c.evict_lru().map(|e| e.session), Some("b"));
    }

    #[test]
    fn longest_prefix_wins_and_lru_evicts() {
        let mut c: PrefixCache<&str> = PrefixCache::new(2);
        assert!(c.insert(vec![1, 2], vec![], "a", Snapshot).is_empty());
        assert!(c.insert(vec![1, 2, 3, 4], vec![], "b", Generation).is_empty());
        let hit = c.lookup(&[1, 2, 3, 4, 5], &[]).unwrap();
        assert_eq!((hit.tokens, hit.kind, *c.session(hit)), (4, Generation, "b"));
        // A prompt that diverges after token 2 can only use "a".
        let hit = c.lookup(&[1, 2, 9], &[]).unwrap();
        assert_eq!(*c.session(hit), "a");
        // Looking is not using: "a" stays the least recently used entry ...
        assert_eq!(sessions(c.insert(vec![7], vec![], "c", Snapshot)), vec!["a"]);
        // ... until a hit is touched.
        let hit = c.lookup(&[1, 2, 3, 4], &[]).unwrap();
        c.touch(hit);
        assert_eq!(sessions(c.insert(vec![8], vec![], "d", Snapshot)), vec!["c"]);
        assert!(c.lookup(&[5, 6], &[]).is_none());
    }

    #[test]
    fn realign_falls_back_to_a_shorter_entry_that_fits_the_context() {
        // Ordinary tokens 100 "a", 101 "b", 102 "ab"; control tokens are below 10.
        let decode = |ids: &[u32]| -> Option<String> {
            ids.iter()
                .map(|&t| match t {
                    100 => Some("a"),
                    101 => Some("b"),
                    102 => Some("ab"),
                    _ => None,
                })
                .collect()
        };
        let kind = |t: u32| if t < 10 { TokenKind::Control } else { TokenKind::Text };
        let mut c: PrefixCache<&str> = PrefixCache::new(4);
        // The model wrote "ab" as "a" "b"; the prompt spells it "ab".
        c.insert(vec![1, 100, 101, 2], vec![], "short", Generation);
        c.insert(vec![1, 100, 101, 2, 3, 100, 101, 2], vec![], "long", Generation);
        let prompt = [1, 102, 2, 3, 102, 2, 4];
        let r = c.realign(&prompt, &[], 0, 10, kind, decode).unwrap();
        assert_eq!(r.prompt, [1, 100, 101, 2, 3, 100, 101, 2, 4]);
        // Realigned on the longer entry, the prompt would not fit 9 tokens.
        let r = c.realign(&prompt, &[], 0, 9, kind, decode).unwrap();
        assert_eq!(r.prompt, [1, 100, 101, 2, 3, 102, 2, 4]);
        assert!(c.realign(&prompt, &[], 0, 8, kind, decode).is_none());
    }

    #[test]
    fn take_removes_the_entry() {
        let mut c: PrefixCache<&str> = PrefixCache::new(4);
        c.insert(vec![1], vec![], "a", Snapshot);
        c.insert(vec![1, 2], vec![], "b", Generation);
        let hit = c.lookup(&[1, 2, 3], &[]).unwrap();
        assert_eq!(c.take(hit), "b");
        assert_eq!(c.len(), 1);
        let hit = c.lookup(&[1, 2, 3], &[]).unwrap();
        assert_eq!(*c.session(hit), "a");
    }

    #[test]
    fn same_history_replaces_and_room_can_be_made_ahead() {
        let mut c: PrefixCache<&str> = PrefixCache::new(2);
        c.insert(vec![1, 2, 3], vec![], "old", Snapshot);
        assert!(c.covers(&[1, 2, 3], &[]) && !c.covers(&[1, 2], &[]));
        let replaced = c.insert(vec![1, 2, 3], vec![], "new", Snapshot);
        // The replaced state is not worth keeping elsewhere: the cache has its history.
        assert_eq!((replaced.len(), replaced[0].session, replaced[0].keep), (1, "old", false));
        c.insert(vec![4], vec![], "x", Snapshot);
        // Full: making room evicts the least recently used entry, so the next
        // insert evicts nothing.
        let evicted = c.make_room();
        assert_eq!((evicted[0].tokens.as_slice(), evicted[0].keep), (&[1, 2, 3][..], true));
        assert_eq!(sessions(evicted), vec!["new"]);
        assert!(c.insert(vec![5], vec![], "y", Snapshot).is_empty());
        let x = c.evict_lru().unwrap();
        assert_eq!((x.session, x.tokens, x.kind, x.keep), ("x", vec![4], Snapshot, true));
        assert_eq!(c.evict_lru().map(|e| e.session), Some("y"));
        assert!(c.evict_lru().is_none());
    }

    #[test]
    fn drain_recent_first_orders_by_last_use() {
        let mut c: PrefixCache<&str> = PrefixCache::new(4);
        c.insert(vec![1], vec![], "a", Snapshot);
        c.insert(vec![2], vec![], "b", Generation);
        c.insert(vec![3], vec![], "c", Snapshot);
        let hit = c.lookup(&[1, 9], &[]).unwrap();
        c.touch(hit);
        let drained = c.drain_recent_first();
        assert!(drained.iter().all(|e| e.keep));
        assert_eq!(sessions(drained), vec!["a", "c", "b"]);
        assert!(c.is_empty());
    }

    #[test]
    fn disabled_cache_returns_the_session() {
        let mut c: PrefixCache<u8> = PrefixCache::new(0);
        let back = c.insert(vec![1], vec![], 7, Snapshot);
        assert!(!back[0].keep);
        assert_eq!(sessions(back), vec![7]);
        assert!(c.make_room().is_empty());
        assert!(c.lookup(&[1], &[]).is_none());
    }

    #[test]
    fn image_content_hash_prevents_cross_image_reuse_and_allows_followup() {
        let mut c: PrefixCache<&str> = PrefixCache::new(4);
        let img_a = ImageKey {
            token_offset: 2,
            token_span: 4,
            width: 28,
            height: 56,
            content_hash: [0xAA; 32],
        };
        let img_b = ImageKey {
            content_hash: [0xBB; 32],
            ..img_a.clone()
        };
        // Same token sequence [1, 3, 10, 12, 10, 13, 99, 4] for both images.
        let tokens = vec![1, 3, 10, 12, 10, 13, 99, 4];
        c.insert(vec![1, 3], vec![], "sys_only", Snapshot);
        c.insert(tokens.clone(), vec![img_a.clone()], "with_img_a", Snapshot);

        // Follow-up turn with the SAME image A hits "with_img_a".
        let mut turn2 = tokens.clone();
        turn2.extend_from_slice(&[55, 56]);
        let hit_a = c.lookup(&turn2, std::slice::from_ref(&img_a)).unwrap();
        assert_eq!(*c.session(hit_a), "with_img_a");
        assert_eq!(hit_a.tokens, 8);

        // Different image B of the exact same dimensions MUST NOT hit "with_img_a";
        // it safely falls back to the pre-image prefix "sys_only".
        let hit_b = c.lookup(&turn2, std::slice::from_ref(&img_b)).unwrap();
        assert_eq!(*c.session(hit_b), "sys_only");
        assert_eq!(hit_b.tokens, 2);

        // An entry whose length cuts into the middle of an image is rejected.
        c.insert(vec![1, 3, 10, 12], vec![], "mid_img", Snapshot);
        let hit_mid = c.lookup(&turn2, std::slice::from_ref(&img_b)).unwrap();
        assert_eq!(*c.session(hit_mid), "sys_only");
    }

    #[test]
    fn snapshot_point_safe_never_splits_an_image() {
        let img = ImageKey {
            token_offset: 4000,
            token_span: 200,
            width: 280,
            height: 280,
            content_hash: [1; 32],
        };
        // Raw snapshot_point(0, 6000, 4096, 1) = 4096, which falls inside [4000, 4200).
        assert_eq!(snapshot_point_safe(0, 6000, 4096, 1, std::slice::from_ref(&img)), Some(4200));
        // If image reaches end of prompt, snap before image.
        let img_tail = ImageKey {
            token_offset: 4000,
            token_span: 2000,
            ..img
        };
        assert_eq!(snapshot_point_safe(0, 6000, 4096, 1, &[img_tail]), Some(4000));

        // Adjacent / overlapping multi-image cluster must not leave b inside a second image.
        let cluster = [
            ImageKey { token_offset: 4000, token_span: 200, ..img },
            ImageKey { token_offset: 4150, token_span: 300, ..img },
        ];
        assert_eq!(snapshot_point_safe(0, 6000, 4096, 1, &cluster), Some(4450));
    }

    #[test]
    fn snapshot_point_picks_the_last_boundary_clear_of_the_tail() {
        assert_eq!(snapshot_point(0, 25_641, 4096, 1), Some(24_576));
        assert_eq!(snapshot_point(24_576, 25_641, 4096, 1), None);
        assert_eq!(snapshot_point(20_480, 25_641, 4096, 1), Some(24_576));
        assert_eq!(snapshot_point(24_000, 25_641, 4096, 1024), None);
        assert_eq!(snapshot_point(0, 4096, 4096, 1), None);
        // A boundary just before the end would sit inside the next question.
        assert_eq!(snapshot_point(0, 4097, 4096, 1), None);
        assert_eq!(snapshot_point(0, 24_700, 4096, 1), Some(20_480));
        assert_eq!(snapshot_point(0, 4400, 4096, 1), Some(4096));
        assert_eq!(snapshot_point(0, 323, 64, 1), Some(256));
        assert_eq!(snapshot_point(0, 9000, 0, 1), None);
        assert_eq!(snapshot_point(0, 10, 64, 1), None);
    }
}
