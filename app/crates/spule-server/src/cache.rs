// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

//! Prefix cache: saved session states keyed by their token history.
//!
//! spule cannot rewind a session (the GDP layers carry a recurrent state), so a
//! saved state is only reusable when its whole history is a prefix of the new
//! prompt. The engine therefore saves states at points that later prompts tend to
//! share: the end of a prompt, a block boundary inside a long prompt, and the
//! state after a generation (which the next chat turn extends). Every entry holds
//! a full session allocation, so the cache is a small LRU with a fixed number of
//! slots.
//!
//! Only states that never sampled are saved: a fork keeps the random state of its
//! source, and the engine ignores a new seed once a session is seeded, so a
//! sampled state would replay its random stream for the next request.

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

    /// The entry with the longest history that is a prefix of `prompt` (ties go to
    /// the most recently used). Looking does not count as use: call [`Self::touch`]
    /// for a hit that gets used.
    pub fn lookup(&self, prompt: &[u32]) -> Option<CacheHit> {
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, e)| !e.tokens.is_empty() && prompt.starts_with(&e.tokens))
            .max_by_key(|(_, e)| (e.tokens.len(), e.last_used))
            .map(|(index, e)| CacheHit {
                index,
                tokens: e.tokens.len(),
                kind: e.kind,
            })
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

    /// Whether an entry with exactly this history exists.
    pub fn covers(&self, tokens: &[u32]) -> bool {
        self.entries.iter().any(|e| e.tokens == tokens)
    }

    /// Saves a state. An entry with the same history is replaced; beyond capacity
    /// the least recently used entries are evicted. Returns the sessions that left
    /// or never entered the cache, so the caller can free or recycle them.
    pub fn insert(&mut self, tokens: Vec<u32>, session: S, kind: EntryKind) -> Vec<S> {
        if self.capacity == 0 || tokens.is_empty() {
            return vec![session];
        }
        let mut evicted = Vec::new();
        if let Some(pos) = self.entries.iter().position(|e| e.tokens == tokens) {
            evicted.push(self.entries.swap_remove(pos).session);
        }
        evicted.extend(self.make_room());
        let now = self.tick();
        self.entries.push(CacheEntry {
            tokens,
            session,
            kind,
            last_used: now,
        });
        evicted
    }

    /// Evicts least recently used entries until one more fits, so a new session can
    /// be allocated before it is inserted.
    pub fn make_room(&mut self) -> Vec<S> {
        let mut evicted = Vec::new();
        while self.capacity > 0 && self.entries.len() >= self.capacity {
            evicted.extend(self.evict_lru());
        }
        evicted
    }

    /// Removes the least recently used entry (to free memory).
    pub fn evict_lru(&mut self) -> Option<S> {
        let oldest = self
            .entries
            .iter()
            .enumerate()
            .min_by_key(|(_, e)| e.last_used)
            .map(|(i, _)| i)?;
        Some(self.entries.swap_remove(oldest).session)
    }

    /// Empties the cache, e.g. after an engine failure.
    pub fn clear(&mut self) -> Vec<S> {
        self.entries.drain(..).map(|e| e.session).collect()
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use EntryKind::{Generation, Snapshot};

    #[test]
    fn longest_prefix_wins_and_lru_evicts() {
        let mut c: PrefixCache<&str> = PrefixCache::new(2);
        assert!(c.insert(vec![1, 2], "a", Snapshot).is_empty());
        assert!(c.insert(vec![1, 2, 3, 4], "b", Generation).is_empty());
        let hit = c.lookup(&[1, 2, 3, 4, 5]).unwrap();
        assert_eq!((hit.tokens, hit.kind, *c.session(hit)), (4, Generation, "b"));
        // A prompt that diverges after token 2 can only use "a".
        let hit = c.lookup(&[1, 2, 9]).unwrap();
        assert_eq!(*c.session(hit), "a");
        // Looking is not using: "a" stays the least recently used entry ...
        assert_eq!(c.insert(vec![7], "c", Snapshot), vec!["a"]);
        // ... until a hit is touched.
        let hit = c.lookup(&[1, 2, 3, 4]).unwrap();
        c.touch(hit);
        assert_eq!(c.insert(vec![8], "d", Snapshot), vec!["c"]);
        assert!(c.lookup(&[5, 6]).is_none());
    }

    #[test]
    fn take_removes_the_entry() {
        let mut c: PrefixCache<&str> = PrefixCache::new(4);
        c.insert(vec![1], "a", Snapshot);
        c.insert(vec![1, 2], "b", Generation);
        let hit = c.lookup(&[1, 2, 3]).unwrap();
        assert_eq!(c.take(hit), "b");
        assert_eq!(c.len(), 1);
        let hit = c.lookup(&[1, 2, 3]).unwrap();
        assert_eq!(*c.session(hit), "a");
    }

    #[test]
    fn same_history_replaces_and_room_can_be_made_ahead() {
        let mut c: PrefixCache<&str> = PrefixCache::new(2);
        c.insert(vec![1, 2, 3], "old", Snapshot);
        assert!(c.covers(&[1, 2, 3]) && !c.covers(&[1, 2]));
        assert_eq!(c.insert(vec![1, 2, 3], "new", Snapshot), vec!["old"]);
        c.insert(vec![4], "x", Snapshot);
        // Full: making room evicts the least recently used entry, so the next
        // insert evicts nothing.
        assert_eq!(c.make_room(), vec!["new"]);
        assert!(c.insert(vec![5], "y", Snapshot).is_empty());
        assert_eq!(c.evict_lru(), Some("x"));
        assert_eq!(c.evict_lru(), Some("y"));
        assert_eq!(c.evict_lru(), None);
    }

    #[test]
    fn disabled_cache_returns_the_session() {
        let mut c: PrefixCache<u8> = PrefixCache::new(0);
        assert_eq!(c.insert(vec![1], 7, Snapshot), vec![7]);
        assert!(c.make_room().is_empty());
        assert!(c.lookup(&[1]).is_none());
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
