// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

//! A scripted stand-in for the GPU engine, for tests and UI development.
//!
//! It follows the session contract of `spule_api.h`: pending logits and pending
//! token, forks copy everything, cancellation is checked before a step changes
//! anything, and a prefill cancelled between chunks leaves the session unusable
//! until it is reset. It records what each call saw, so tests can check what the
//! prefix cache saved and that no request ever ran on a stale state, and it can
//! inject failures (including running out of memory). With a [`MockDisk`] it also
//! keeps snapshot "files", which outlive the backend (a restart).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use crate::backend::{
    Backend, BackendError, DecodeStep, ImageKey, ModelInfo, PreparedImage, SamplingParams,
    StepOptions,
};
use crate::disk_cache::SnapshotKey;

/// Maps the prompt (all tokens prefilled before the first decode) to the tokens
/// the "model" will produce. Output past the script repeats the last token.
pub type Script = Arc<dyn Fn(&[u32]) -> Vec<u32> + Send + Sync>;

/// Tokens per prefill chunk. Like the core, the mock checks for cancellation
/// between chunks.
pub const PREFILL_CHUNK: usize = 64;

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct MockStats {
    pub sessions_created: usize,
    pub forks: usize,
    /// Prefix forks armed (MockBackend::prefix_forks).
    pub prefix_forks: usize,
    pub resets: usize,
    /// Token count of every completed prefill call, in order.
    pub prefills: Vec<usize>,
    pub decode_steps: usize,
    pub live_sessions: isize,
    /// The session history each generation started from (seen by its first decode).
    pub generation_inputs: Vec<Vec<u32>>,
    /// Image keys seen by each generation at its first decode.
    pub generation_images: Vec<Vec<ImageKey>>,
    /// Number of multimodal prefill calls that carried at least one image.
    pub multimodal_prefills: usize,
    /// Sampling steps whose non-zero seed was ignored because the session's random
    /// state was already seeded (by an earlier request or the fork source) and the
    /// step did not reseed. The real engine would then replay the earlier random
    /// stream.
    pub ignored_seeds: usize,
    /// Decode steps that asked for a reseed (the engine sends one per request).
    pub reseeds: usize,
    /// Calls on a session whose prefill was interrupted and that was not reset
    /// since. The real engine would compute garbage.
    pub stale_uses: usize,
    /// Token counts of every `reserve` call, in order.
    pub reserves: Vec<usize>,
    /// Calls of `release_unused`.
    pub releases: usize,
}

impl MockStats {
    pub fn prefilled_tokens(&self) -> usize {
        self.prefills.iter().sum()
    }
}

/// Failures to inject. Every `Option` fires once.
#[derive(Debug, Default)]
pub struct MockFaults {
    pub create: Option<BackendError>,
    pub fork: Option<BackendError>,
    pub reset: Option<BackendError>,
    /// Fires before the prefill changes anything (like a failed KV cache growth).
    pub prefill: Option<BackendError>,
    pub decode: Option<BackendError>,
    /// The next decode panics (a bug on the engine thread).
    pub panic_decode: bool,
    /// The next this many decode steps fail with `OutOfMemory` before they change
    /// anything (the KV cache could not grow).
    pub decode_oom: usize,
    /// Creating or forking a session fails with `OutOfMemory` while this many
    /// sessions are alive (a full GPU).
    pub max_live_sessions: Option<isize>,
    /// The next this many `reserve` calls fail with `OutOfMemory`.
    pub reserve_oom: usize,
    /// Memory for sessions on the machine; what living ones leave of it is available.
    pub memory: Option<u64>,
    /// Bytes of snapshot files still being written.
    pub pending_writes: u64,
}

/// The mock's snapshot directory. Share one between backends to model a restart.
#[derive(Debug, Default)]
pub struct MockDisk {
    files: HashMap<SnapshotKey, MockFile>,
    clock: u64,
    pub saves: usize,
    /// Successful loads.
    pub loads: usize,
    /// Loads that failed with `NotFound`.
    pub misses: usize,
    pub prunes: usize,
    /// Every successful save: the state's history, and how many prefill calls the
    /// backend had completed by then.
    pub save_log: Vec<(Vec<u32>, usize)>,
    /// The next save fails with this error.
    pub fail_save: Option<BackendError>,
    /// The next load fails with this error (after emptying the session, like the core).
    pub fail_load: Option<BackendError>,
}

impl MockDisk {
    pub fn new() -> Arc<Mutex<Self>> {
        Arc::new(Mutex::new(Self::default()))
    }

    /// Histories of the files there are, sorted.
    pub fn histories(&self) -> Vec<Vec<u32>> {
        let mut h: Vec<Vec<u32>> = self.files.values().map(|f| f.state.history.clone()).collect();
        h.sort();
        h
    }

    /// Deletes a file behind the engine's back (a lost or damaged file).
    pub fn delete(&mut self, key: &SnapshotKey) -> bool {
        self.files.remove(key).is_some()
    }

    pub fn keys(&self) -> Vec<SnapshotKey> {
        self.files.keys().copied().collect()
    }

    /// Adds a file that no engine indexed (a leftover or another model's).
    pub fn plant(&mut self, key: SnapshotKey, meta: Vec<u8>, bytes: u64) {
        self.clock += 1;
        self.files.insert(
            key,
            MockFile {
                meta,
                state: MockState::default(),
                bytes,
                mtime: self.clock,
            },
        );
    }
}

#[derive(Debug, Clone, Default)]
struct MockState {
    history: Vec<u32>,
    images: Vec<ImageKey>,
    pending_token: Option<u32>,
    pending_logits: bool,
    plan: Vec<u32>,
    cursor: usize,
    rng_seeded: bool,
    rng_seed: u64,
}

/// A prefix fork's state, filled by the source session's next prefill.
type ForkFill = Arc<Mutex<Option<MockState>>>;

#[derive(Debug, Clone)]
struct MockFile {
    meta: Vec<u8>,
    state: MockState,
    bytes: u64,
    mtime: u64,
}

#[derive(Debug)]
pub struct MockSession {
    history: Vec<u32>,
    images: Vec<ImageKey>,
    pending_token: Option<u32>,
    pending_logits: bool,
    plan: Vec<u32>,
    cursor: usize,
    rng_seeded: bool,
    rng_seed: u64,
    /// A prefill was cancelled midway: part of it is in the session, without logits.
    interrupted: bool,
    /// Prefix forks armed on this session for its next prefill: (tokens into it, slot).
    armed: Vec<(usize, ForkFill)>,
    /// Set for a prefix fork: its state once the source's prefill filled it.
    fill: Option<ForkFill>,
    stats: Arc<Mutex<MockStats>>,
}

impl MockSession {
    /// The state this session stands for (a prefix fork's filled state, if it is one).
    fn state(&self) -> MockState {
        if let Some(st) = self.fill.as_ref().and_then(|f| f.lock().unwrap().clone()) {
            return st;
        }
        MockState {
            history: self.history.clone(),
            images: self.images.clone(),
            pending_token: self.pending_token,
            pending_logits: self.pending_logits,
            plan: self.plan.clone(),
            cursor: self.cursor,
            rng_seeded: self.rng_seeded,
            rng_seed: self.rng_seed,
        }
    }
}

impl Drop for MockSession {
    fn drop(&mut self) {
        self.stats.lock().unwrap().live_sessions -= 1;
    }
}

pub struct MockBackend {
    pub script: Script,
    pub max_context: usize,
    pub has_vision: bool,
    /// Tokens per decode step after the first (models speculative decoding, which
    /// the core uses when sampling and for greedy decoding without a repeat penalty).
    pub tokens_per_step: usize,
    pub step_delay: Duration,
    /// Time to create or fork a session (the real engine builds HIP graphs).
    pub session_delay: Duration,
    /// Prefill time per token.
    pub prefill_per_token: Duration,
    pub faults: Arc<Mutex<MockFaults>>,
    pub stats: Arc<Mutex<MockStats>>,
    /// Snapshot files (None: the backend has none).
    pub disk: Option<Arc<Mutex<MockDisk>>>,
    /// Supports arm_prefix_forks (snapshots inside one prefill).
    pub prefix_forks: bool,
    /// Memory of one session, whatever its length (0: unknown).
    pub session_bytes: u64,
}

impl MockBackend {
    pub fn new(script: Script) -> Self {
        Self {
            script,
            max_context: 4096,
            has_vision: false,
            tokens_per_step: 1,
            step_delay: Duration::ZERO,
            session_delay: Duration::ZERO,
            prefill_per_token: Duration::ZERO,
            faults: Arc::new(Mutex::new(MockFaults::default())),
            stats: Arc::new(Mutex::new(MockStats::default())),
            disk: None,
            prefix_forks: false,
            session_bytes: 0,
        }
    }

    fn disk(&self) -> Result<std::sync::MutexGuard<'_, MockDisk>, BackendError> {
        match &self.disk {
            Some(d) => Ok(d.lock().unwrap()),
            None => Err(BackendError::Unsupported("mock: no snapshot directory".into())),
        }
    }

    /// Fails with an injected error or when the session limit is reached.
    fn allocate(&self, injected: Option<BackendError>) -> Result<MockSession, BackendError> {
        if let Some(err) = injected {
            return Err(err);
        }
        let limit = self.faults.lock().unwrap().max_live_sessions;
        if limit.is_some_and(|max| self.stats.lock().unwrap().live_sessions >= max) {
            return Err(BackendError::OutOfMemory("mock: no memory for another session".into()));
        }
        if !self.session_delay.is_zero() {
            std::thread::sleep(self.session_delay);
        }
        self.stats.lock().unwrap().live_sessions += 1;
        Ok(MockSession {
            history: Vec::new(),
            images: Vec::new(),
            pending_token: None,
            pending_logits: false,
            plan: Vec::new(),
            cursor: 0,
            rng_seeded: false,
            rng_seed: 0,
            interrupted: false,
            armed: Vec::new(),
            fill: None,
            stats: Arc::clone(&self.stats),
        })
    }

    fn note_stale_use(&self, s: &MockSession) {
        if s.interrupted {
            self.stats.lock().unwrap().stale_uses += 1;
        }
    }
}

fn check_cancel(cancel: &AtomicU8) -> Result<(), BackendError> {
    if cancel.load(Ordering::Relaxed) != 0 {
        Err(BackendError::Cancelled)
    } else {
        Ok(())
    }
}

impl Backend for MockBackend {
    type Session = MockSession;

    fn info(&self) -> ModelInfo {
        ModelInfo {
            name: "mock-model".into(),
            max_context: self.max_context,
            has_mtp: self.tokens_per_step > 1,
            has_vision: self.has_vision,
            max_tokens_per_step: self.tokens_per_step.max(1),
            prefill_slice: 4096,
        }
    }

    fn create_session(&mut self) -> Result<MockSession, BackendError> {
        let injected = self.faults.lock().unwrap().create.take();
        let s = self.allocate(injected)?;
        self.stats.lock().unwrap().sessions_created += 1;
        Ok(s)
    }

    fn fork_session(&mut self, src: &MockSession) -> Result<MockSession, BackendError> {
        let injected = self.faults.lock().unwrap().fork.take();
        let mut s = self.allocate(injected)?;
        self.stats.lock().unwrap().forks += 1;
        let st = src.state();
        s.history = st.history;
        s.images = st.images;
        s.pending_token = st.pending_token;
        s.pending_logits = st.pending_logits;
        s.plan = st.plan;
        s.cursor = st.cursor;
        s.rng_seeded = st.rng_seeded;
        s.rng_seed = st.rng_seed;
        s.interrupted = src.interrupted;
        Ok(s)
    }

    fn reserve(&mut self, _s: &mut MockSession, n_tokens: usize) -> Result<(), BackendError> {
        let mut faults = self.faults.lock().unwrap();
        if faults.reserve_oom > 0 {
            faults.reserve_oom -= 1;
            return Err(BackendError::OutOfMemory("mock reserve".into()));
        }
        drop(faults);
        self.stats.lock().unwrap().reserves.push(n_tokens);
        Ok(())
    }

    fn arm_prefix_forks(&mut self, src: &mut MockSession, at: &[u32]) -> Result<Option<Vec<MockSession>>, BackendError> {
        if !self.prefix_forks {
            return Ok(None);
        }
        src.armed.clear();
        let mut forks = Vec::with_capacity(at.len());
        for &a in at {
            let mut f = self.allocate(None)?;
            let slot: ForkFill = Arc::new(Mutex::new(None));
            f.fill = Some(Arc::clone(&slot));
            src.armed.push((a as usize, slot));
            forks.push(f);
        }
        self.stats.lock().unwrap().prefix_forks += at.len();
        Ok(Some(forks))
    }

    fn session_bytes(&self, _s: &MockSession) -> u64 {
        self.session_bytes
    }

    fn state_bytes(&self, _n_tokens: usize) -> u64 {
        self.session_bytes
    }

    fn release_unused(&mut self) {
        self.stats.lock().unwrap().releases += 1;
    }

    fn pending_write_bytes(&self) -> u64 {
        self.faults.lock().unwrap().pending_writes
    }

    fn can_write_now(&self, _s: &MockSession) -> bool {
        self.faults.lock().unwrap().pending_writes == 0
    }

    fn memory_available(&self) -> Option<u64> {
        let live = u64::try_from(self.stats.lock().unwrap().live_sessions).unwrap_or(0);
        self.faults.lock().unwrap().memory.map(|m| m.saturating_sub(live * self.session_bytes))
    }

    fn session_ready(&self, s: &MockSession) -> bool {
        s.fill.as_ref().is_none_or(|f| f.lock().unwrap().is_some())
    }

    fn reset_session(&mut self, s: &mut MockSession) -> Result<(), BackendError> {
        if let Some(err) = self.faults.lock().unwrap().reset.take() {
            return Err(err);
        }
        self.stats.lock().unwrap().resets += 1;
        s.armed.clear();
        s.history.clear();
        s.images.clear();
        s.pending_token = None;
        s.pending_logits = false;
        s.plan.clear();
        s.cursor = 0;
        s.rng_seeded = false;
        s.rng_seed = 0;
        s.interrupted = false;
        Ok(())
    }

    fn prefill(&mut self, s: &mut MockSession, tokens: &[u32], cancel: &AtomicU8) -> Result<(), BackendError> {
        let armed = std::mem::take(&mut s.armed);
        check_cancel(cancel)?;
        self.note_stale_use(s);
        if tokens.is_empty() {
            // A no-op, like in the core.
            return Ok(());
        }
        let extra = usize::from(s.pending_token.is_some());
        if s.history.len() + extra + tokens.len() > self.max_context {
            return Err(BackendError::ContextFull("prefill exceeds max_context".into()));
        }
        if let Some(err) = self.faults.lock().unwrap().prefill.take() {
            return Err(err);
        }
        if let Some(t) = s.pending_token.take() {
            s.history.push(t);
        }
        let start = s.history.len();
        s.pending_logits = false;
        for (i, chunk) in tokens.chunks(PREFILL_CHUNK).enumerate() {
            if i > 0 && cancel.load(Ordering::Relaxed) != 0 {
                // The chunks so far are in the session, but there are no logits.
                s.interrupted = true;
                return Err(BackendError::Cancelled);
            }
            s.history.extend_from_slice(chunk);
            if !self.prefill_per_token.is_zero() {
                std::thread::sleep(self.prefill_per_token * u32::try_from(chunk.len()).unwrap_or(u32::MAX));
            }
        }
        s.pending_logits = true;
        for (at, slot) in armed {
            if at > 0 && at < tokens.len() {
                let mut st = s.state();
                st.history.truncate(start + at);
                st.images.retain(|im| im.token_offset + im.token_span <= start + at);
                *slot.lock().unwrap() = Some(st);
            }
        }
        self.stats.lock().unwrap().prefills.push(tokens.len());
        Ok(())
    }

    fn prefill_multimodal(
        &mut self,
        s: &mut MockSession,
        tokens: &[u32],
        images: &[PreparedImage],
        cancel: &AtomicU8,
    ) -> Result<(), BackendError> {
        if images.is_empty() {
            return self.prefill(s, tokens, cancel);
        }
        // Forks stay unfilled here: images join the history after the prefill below.
        s.armed.clear();
        if !self.has_vision {
            return Err(BackendError::InvalidArgument(
                "mock backend does not have vision enabled".into(),
            ));
        }
        let base_off = s.history.len() + usize::from(s.pending_token.is_some());
        for img in images {
            if img.token_offset.saturating_add(img.token_span) > tokens.len() {
                return Err(BackendError::InvalidArgument(
                    "mock image span exceeds prefill slice".into(),
                ));
            }
        }
        self.prefill(s, tokens, cancel)?;
        for img in images {
            let mut key = img.key();
            key.token_offset += base_off;
            s.images.push(key);
        }
        self.stats.lock().unwrap().multimodal_prefills += 1;
        Ok(())
    }

    fn decode(
        &mut self,
        s: &mut MockSession,
        params: &SamplingParams,
        step: StepOptions<'_>,
        out: &mut [u32],
        cancel: &AtomicU8,
    ) -> Result<DecodeStep, BackendError> {
        s.armed.clear();
        let reseed = step.reseed;
        check_cancel(cancel)?;
        self.note_stale_use(s);
        {
            let mut faults = self.faults.lock().unwrap();
            if std::mem::take(&mut faults.panic_decode) {
                drop(faults);
                panic!("mock decode panicked");
            }
            if let Some(err) = faults.decode.take() {
                return Err(err);
            }
            if faults.decode_oom > 0 {
                faults.decode_oom -= 1;
                return Err(BackendError::OutOfMemory("mock: the KV cache cannot grow".into()));
            }
        }
        if !self.step_delay.is_zero() {
            std::thread::sleep(self.step_delay);
            // Still before the step changes anything, like the core's check.
            check_cancel(cancel)?;
        }
        {
            let mut st = self.stats.lock().unwrap();
            st.decode_steps += 1;
            st.reseeds += usize::from(reseed);
        }
        if !params.is_greedy() && params.seed != 0 {
            // Same rule as the engine: a reseed always takes the seed, otherwise only
            // the first seed of a session counts.
            if reseed || !s.rng_seeded {
                s.rng_seeded = true;
                s.rng_seed = params.seed;
            } else if s.rng_seed != params.seed {
                self.stats.lock().unwrap().ignored_seeds += 1;
                s.rng_seed = params.seed;
            }
        }
        let next = |s: &mut MockSession| -> u32 {
            let tok = s
                .plan
                .get(s.cursor)
                .or(s.plan.last())
                .copied()
                .unwrap_or(0);
            s.cursor += 1;
            tok
        };
        if s.pending_logits {
            // First token after a prefill: decide what the "model" says.
            {
                let mut st = self.stats.lock().unwrap();
                st.generation_inputs.push(s.history.clone());
                st.generation_images.push(s.images.clone());
            }
            s.plan = (self.script)(&s.history);
            s.cursor = 0;
            s.pending_logits = false;
            let tok = next(s);
            s.pending_token = Some(tok);
            out[0] = tok;
            return Ok(DecodeStep {
                tokens: 1,
                ..DecodeStep::default()
            });
        }
        let Some(pending) = s.pending_token.take() else {
            return Err(BackendError::InvalidArgument("decode called before prefill".into()));
        };
        if s.history.len() + 1 > self.max_context {
            s.pending_token = Some(pending);
            return Err(BackendError::ContextFull("decode exceeds max_context".into()));
        }
        s.history.push(pending);
        let room = self.max_context - s.history.len();
        // The core drafts when sampling, and for greedy decoding without a repeat penalty.
        let speculative = !params.is_greedy() || params.repeat_penalty == 1.0;
        let per_step = if speculative { self.tokens_per_step.max(1) } else { 1 };
        let mut n = 0;
        let mut stopped = false;
        for slot in out.iter_mut().take(per_step.min(room.max(1))) {
            *slot = next(s);
            n += 1;
            // Like the core: a stop token ends the step and stays pending.
            if step.stop_tokens.contains(slot) {
                stopped = true;
                break;
            }
        }
        // All but the last returned token were fed while verifying the draft.
        s.history.extend_from_slice(&out[..n - 1]);
        s.pending_token = Some(out[n - 1]);
        // A stop token drafted before the last slot ends the drafting; it counts as
        // proposed but not accepted (it is returned in the place of the bonus token).
        let drafts = if stopped && n < per_step { n } else { per_step - 1 };
        let drafts = u32::try_from(drafts).unwrap_or(0);
        Ok(DecodeStep {
            tokens: n,
            drafts_proposed: drafts,
            drafts_accepted: u32::try_from(n - 1).unwrap_or(0).min(drafts),
        })
    }

    fn save_session(&mut self, s: &MockSession, key: &SnapshotKey, meta: &[u8]) -> Result<u64, BackendError> {
        self.note_stale_use(s);
        let prefills = self.stats.lock().unwrap().prefills.len();
        let mut disk = self.disk()?;
        if let Some(err) = disk.fail_save.take() {
            return Err(err);
        }
        disk.clock += 1;
        disk.saves += 1;
        let state = s.state();
        disk.save_log.push((state.history.clone(), prefills));
        let bytes = 4096 + 64 * state.history.len() as u64;
        let file = MockFile {
            meta: meta.to_vec(),
            state,
            bytes,
            mtime: disk.clock,
        };
        disk.files.insert(*key, file);
        Ok(bytes)
    }

    fn load_session(&mut self, s: &mut MockSession, key: &SnapshotKey, meta: &[u8]) -> Result<(), BackendError> {
        let mut disk = self.disk()?;
        // Like the core: the session is empty unless the load succeeds.
        s.history.clear();
        s.images.clear();
        s.pending_token = None;
        s.pending_logits = false;
        s.plan.clear();
        s.cursor = 0;
        s.rng_seeded = false;
        s.rng_seed = 0;
        s.interrupted = false;
        if let Some(err) = disk.fail_load.take() {
            if matches!(err, BackendError::NotFound(_)) {
                disk.misses += 1;
            }
            return Err(err);
        }
        let Some(file) = disk.files.get(key).filter(|f| f.meta == meta).cloned() else {
            disk.misses += 1;
            return Err(BackendError::NotFound("mock: no such snapshot".into()));
        };
        disk.loads += 1;
        drop(disk);
        let st = file.state;
        s.history = st.history;
        s.images = st.images;
        s.pending_token = st.pending_token;
        s.pending_logits = st.pending_logits;
        s.plan = st.plan;
        s.cursor = st.cursor;
        s.rng_seeded = st.rng_seeded;
        s.rng_seed = st.rng_seed;
        Ok(())
    }

    fn list_snapshots(&mut self) -> Result<Vec<(SnapshotKey, SystemTime)>, BackendError> {
        let disk = self.disk()?;
        Ok(disk
            .files
            .iter()
            .map(|(k, f)| (*k, SystemTime::UNIX_EPOCH + Duration::from_secs(f.mtime)))
            .collect())
    }

    fn snapshot_meta(&mut self, key: &SnapshotKey) -> Result<(Vec<u8>, u64), BackendError> {
        let disk = self.disk()?;
        disk.files
            .get(key)
            .map(|f| (f.meta.clone(), f.bytes))
            .ok_or_else(|| BackendError::NotFound("mock: no such snapshot".into()))
    }

    fn touch_snapshot(&mut self, key: &SnapshotKey) {
        if let Ok(mut disk) = self.disk() {
            disk.clock += 1;
            let now = disk.clock;
            if let Some(f) = disk.files.get_mut(key) {
                f.mtime = now;
            }
        }
    }

    fn prune_snapshots(&mut self, keep: &[SnapshotKey]) -> Result<(), BackendError> {
        let mut disk = self.disk()?;
        disk.prunes += 1;
        disk.files.retain(|k, _| keep.contains(k));
        Ok(())
    }
}
