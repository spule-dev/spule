// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

//! The engine thread: owns the backend, runs the admitted generations and keeps
//! the prefix cache.
//!
//! The GPU engine computes one step of one sequence at a time. The thread admits up
//! to `max_active` requests and time-slices between them: each action is one decode
//! step or one prefill slice of one request, picked by fair share of GPU time
//! (interactive requests get `interactive_weight` times the share of background
//! ones). Sessions are independent and the slices do not depend on the load, so this
//! changes only the order of the work, not its result (the slices of a long prompt
//! may round differently from one long call). Requests beyond `max_active` wait in a
//! queue (interactive ones ahead of background ones, otherwise first come first
//! served) and hear their position.
//! Dropping the job handle (e.g. when the client disconnects) raises the cancel flag,
//! which the backend polls during prefill and decode, and takes a waiting request out
//! of the queue at once.
//!
//! The thread never takes the server down silently: a panic marks the engine as
//! failed (health checks report it), and running out of memory for a saved state
//! costs that state, not the request. A request that runs out of memory while others
//! run waits for one of them to end.
//!
//! With a disk budget, saved states that leave memory go to snapshot files
//! ([`crate::disk_cache`]), and so does every saved state when the engine stops; a
//! prompt that extends a history on disk by more than the memory cache offers loads
//! the file into a clean session.

use std::any::Any;
use std::cell::Cell;
use std::collections::VecDeque;
use std::io::Write;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};

use crate::backend::{
    Backend, BackendError, DecodeStep, ImageKey, ModelInfo, PreparedImage, SamplingParams,
    StepOptions,
};
use crate::cache::{realign_on, snapshot_point_safe, CacheHit, EntryKind, Evicted, PrefixCache};
use crate::disk_cache::{decode_meta, encode_meta, snapshot_key, DiskHit, DiskIndex, SnapshotMeta};
use crate::parse::{MarkerIds, OutputEvent, OutputParser};
use crate::realign::TokenKind;
use crate::stop::StopMatcher;
use crate::template::strftime_utc;
use crate::tokenizer::TextTokenizer;

/// Tokens a request may decode while looking for a respelled saved state (a few tens of
/// milliseconds; a long reply that was respelled needs a small part of it).
const REALIGN_DECODE_BUDGET: usize = 1 << 18;

/// A state is not written to disk while the disk holds a prefix of it that is at most an
/// eighth of it, and at most this many tokens, shorter: loading that one and prefilling
/// the rest costs about as much. Kept small: the prompt end, the generation end and the
/// block snapshot below them lie a few hundred tokens apart and serve different follow-ups
/// (regenerate, continue, another question on the same text).
const DISK_SLACK_TOKENS: usize = 32;

/// A snapshot file replaces a usable saved state in memory only if it covers this many
/// more prompt tokens (or a quarter more, for short ones).
const DISK_MIN_GAIN: usize = 128;

/// States that left memory wait for a quiet moment (no job waiting) to be written to disk;
/// beyond this many the oldest goes without a file, since each holds its device memory.
const MAX_PENDING_SPILLS: usize = 4;

/// How long the shutdown waits for a full write queue while it writes the saved states.
const FLUSH_TIME: Duration = Duration::from_secs(20);

/// How often the engine compares the free memory with the reserve while requests run, and
/// while it sleeps with saved states in memory (another program may have grown).
const MEMORY_CHECK_BUSY: Duration = Duration::from_millis(250);
const MEMORY_CHECK_IDLE: Duration = Duration::from_millis(if cfg!(test) { 20 } else { 5000 });

/// How soon an idle engine looks again while snapshot files are being written.
const WRITE_QUEUE_POLL: Duration = Duration::from_millis(50);

/// A released session larger than this is freed instead of kept as the spare.
const SPARE_MAX_BYTES: u64 = 512 << 20;

const MIB: f64 = 1024.0 * 1024.0;
const GIB: f64 = 1024.0 * MIB;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineConfig {
    /// Saved session states kept for prefix reuse (0 disables the cache).
    pub prefix_cache_slots: usize,
    /// Most memory those states may hold, in bytes, those waiting to be written to disk
    /// included (None: no limit but the slots).
    pub prefix_cache_bytes: Option<u64>,
    /// Memory to leave free for the rest of the machine, in bytes: saved states go when less
    /// is left, all but the most recently used one (0: only when an allocation fails). GPU and
    /// host share their memory here, so a cache that fills it starves the desktop first.
    pub memory_reserve: u64,
    /// Block size for snapshots inside long prompts (0 disables them).
    pub snapshot_block: usize,
    /// A finer block for a second snapshot close to the end of a long prompt, taken
    /// when it lies at least two fine blocks past the first (0 disables it). A
    /// follow-up that differs only in its last part, such as a new question about the
    /// same document, then prefills a few hundred tokens instead of up to a block.
    pub snapshot_fine_block: usize,
    /// Fewest new prompt tokens worth a snapshot. The engine raises this to twice
    /// the measured cost of a fork (in prefill tokens), since forking builds a new
    /// session.
    pub snapshot_min_tokens: usize,
    /// Requests that may wait while `max_active` ones run.
    pub queue_capacity: usize,
    /// Requests computed at the same time, time-sliced (one step of one of them at a
    /// time). 1 serves them one after the other.
    pub max_active: usize,
    /// Prompt tokens per prefill step, alone or not: other requests wait for one such
    /// slice (up to twice as long at the end of a prompt or before a snapshot point, and
    /// never cut inside an image). None: the model's
    /// default (`ModelInfo::prefill_slice`).
    pub prefill_slice: Option<usize>,
    /// Longest wait in the queue before a request is refused (None: no limit).
    pub max_queue_wait: Option<Duration>,
    /// GPU time share of an interactive request relative to a background one.
    pub interactive_weight: u32,
    /// Print one line per request (timings, cache use) to stderr.
    pub log_requests: bool,
    /// Size budget of the snapshot files of the disk tier, in bytes (0 disables the
    /// tier; it also needs a backend with snapshot files).
    pub disk_cache_bytes: u64,
    /// States shorter than this are neither written to disk nor loaded from it: their
    /// recurrent state alone (12 to 24 MiB) takes about as long to read as their prefill.
    pub disk_min_tokens: usize,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            prefix_cache_slots: 8,
            prefix_cache_bytes: Some(12 << 30),
            memory_reserve: 6 << 30,
            snapshot_block: 4096,
            snapshot_fine_block: 256,
            snapshot_min_tokens: 128,
            queue_capacity: 16,
            max_active: 4,
            prefill_slice: None,
            max_queue_wait: Some(Duration::from_secs(300)),
            interactive_weight: 3,
            log_requests: false,
            disk_cache_bytes: 0,
            disk_min_tokens: 256,
        }
    }
}

/// How the engine shares the GPU between requests that run at the same time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Priority {
    /// Someone waits for the answer (chat, web UI): the larger share, and ahead in the
    /// queue.
    #[default]
    Interactive,
    /// Agents, batch jobs: the smaller share while interactive requests run.
    Background,
}

impl Priority {
    pub fn as_str(self) -> &'static str {
        match self {
            Priority::Interactive => "interactive",
            Priority::Background => "background",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GenerationRequest {
    /// For log lines (the completion id).
    pub id: String,
    pub prompt: Vec<u32>,
    /// Pre-resized images aligned to token spans inside `prompt` (empty for text-only).
    pub images: Vec<PreparedImage>,
    /// Most completion tokens to return (already clamped to the context).
    pub max_tokens: usize,
    /// With `temperature > 0`, `seed` must be non-zero: the first decode step of
    /// every request reseeds the session with it, and 0 would keep the random state
    /// of the saved state the request continues.
    pub sampling: SamplingParams,
    pub stop: Vec<String>,
    /// Token ids that end generation (end of sequence).
    pub eos: Vec<u32>,
    pub priority: Priority,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
}

impl FinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::ToolCalls => "tool_calls",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    /// GPU time spent prefilling the uncached prompt tokens.
    pub prefill_ms: f64,
    /// Time spent copying sessions for the prefix cache (reusing a saved state,
    /// saving snapshots).
    pub fork_ms: f64,
    pub decode_ms: f64,
    /// Speculative (MTP) draft tokens proposed and accepted.
    pub drafts_proposed: u64,
    pub drafts_accepted: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureKind {
    /// The request cannot run as given (e.g. it does not fit the context).
    BadRequest,
    /// Temporary shortage, e.g. no memory for another session.
    Unavailable,
    /// The server is shutting down.
    Stopping,
    /// The request waited longer than `max_queue_wait` for its turn.
    QueueTimeout,
    /// The engine failed and needs a restart.
    Fatal,
}

#[derive(Debug, Clone, PartialEq)]
pub enum EngineEvent {
    /// The request waits in the queue: `position` requests start before it (1: it is
    /// next). Sent when it starts waiting and whenever the position changes. `eta_s`
    /// is a rough guess of the wait, in seconds.
    Queued { position: usize, eta_s: u64 },
    /// The prompt is in the session; generation starts.
    Prefilled {
        prompt_tokens: usize,
        cached_tokens: usize,
        prefill_ms: f64,
    },
    Output(OutputEvent),
    Finished { reason: FinishReason, usage: Usage },
    Failed { kind: FailureKind, message: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubmitError {
    Loading,
    Busy,
    Stopping,
    Failed(String),
}

/// Engine state for health checks and the UI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineState {
    Loading,
    Ready,
    Failed(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct EngineStatus {
    pub state: EngineState,
    pub busy: bool,
    /// Requests waiting for their turn.
    pub queued: usize,
    /// Requests being computed (time-sliced).
    pub active: usize,
    pub max_active: usize,
    pub queue_capacity: usize,
    pub completed: u64,
    pub cache_entries: usize,
    /// Memory of the saved states, those waiting to be written to disk included.
    pub cache_bytes: u64,
    /// Saved states in snapshot files (the disk tier).
    pub disk_entries: usize,
    /// States that left memory and wait for a quiet moment to be written to disk.
    pub disk_pending: usize,
    /// Measured cost of forking a session, in milliseconds.
    pub fork_ms: Option<f64>,
    /// Measured prefill speed, in tokens per second.
    pub prefill_tokens_per_s: Option<f64>,
    /// Measured decode speed of one request's steps, in tokens per second.
    pub decode_tokens_per_s: Option<f64>,
}

/// A request the engine computes (for `/v1/queue`).
#[derive(Debug, Clone, PartialEq)]
pub struct ActiveView {
    pub id: String,
    pub priority: Priority,
    /// "prefill" or "decode".
    pub phase: &'static str,
    pub prompt_tokens: usize,
    /// Prompt tokens in the session so far, cached ones included.
    pub prefilled: usize,
    pub generated: usize,
    pub running_s: f64,
}

/// A request waiting for its turn (for `/v1/queue`).
#[derive(Debug, Clone, PartialEq)]
pub struct WaitingView {
    pub id: String,
    pub priority: Priority,
    /// Requests that start before this one, plus one.
    pub position: usize,
    pub prompt_tokens: usize,
    pub waited_s: f64,
    /// A rough guess of the remaining wait.
    pub eta_s: u64,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct QueueView {
    pub active: Vec<ActiveView>,
    pub waiting: Vec<WaitingView>,
}

#[derive(Default)]
struct Shared {
    info: OnceLock<ModelInfo>,
    failure: Mutex<Option<String>>,
    busy: AtomicBool,
    /// Entries of `queue.waiting`, readable without the lock.
    queued: AtomicUsize,
    /// Entries of `queue.active`, readable without the lock (for `/health`).
    active: AtomicUsize,
    queue_capacity: usize,
    max_active: usize,
    max_queue_wait: Option<Duration>,
    completed: AtomicU64,
    cache_entries: AtomicUsize,
    cache_bytes: AtomicU64,
    disk_entries: AtomicUsize,
    disk_pending: AtomicUsize,
    costs: Mutex<CostModel>,
    stopping: AtomicBool,
    /// Every engine handle is gone: the thread ends once nothing runs or waits.
    orphaned: AtomicBool,
    /// Waiting and running requests. Lock order: `queue` before `costs`.
    queue: Mutex<QueueState>,
    queue_cv: Condvar,
    /// Set once the engine thread has ended (and freed the GPU engine).
    exited: Mutex<bool>,
    exited_cv: Condvar,
}

#[derive(Default)]
struct QueueState {
    /// Interactive requests first, then background ones, each in order of arrival.
    waiting: VecDeque<Waiting>,
    /// What the engine thread last published about the requests it computes.
    active: Vec<ActiveInfo>,
    /// Jobs taken from the queue and not yet published as running (or ended).
    starting: usize,
    /// A job found no memory to start: no slot counts as free until a running one ends.
    blocked: bool,
    next_seq: u64,
    /// Set by a shutdown, so that an idle engine thread wakes up.
    wake: bool,
}

struct Waiting {
    job: Job,
    /// The position last sent to the client (0: none yet).
    reported: usize,
}

#[derive(Clone)]
struct ActiveInfo {
    id: String,
    priority: Priority,
    decoding: bool,
    prompt_tokens: usize,
    prefilled: usize,
    generated: usize,
    max_tokens: usize,
    started: Instant,
    cancel: Arc<AtomicU8>,
}

/// Running estimates of what a fork, a prefilled and a decoded token cost, so the
/// engine only forks when that is cheaper than recomputing, and can guess queue waits.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct CostModel {
    fork_ms: Option<f64>,
    prefill_tokens_per_ms: Option<f64>,
    decode_tokens_per_ms: Option<f64>,
    /// Completion tokens of a typical request.
    typical_out: Option<f64>,
}

impl CostModel {
    /// Prefill speed assumed until one is measured (tokens per millisecond).
    const DEFAULT_RATE: f64 = 2.0;
    /// Decode speed assumed until one is measured (tokens per millisecond).
    const DEFAULT_DECODE_RATE: f64 = 0.05;
    /// Completion length assumed until requests have finished.
    const DEFAULT_OUT: f64 = 512.0;
    /// Smallest prefill that gives a usable speed sample.
    const MIN_RATE_SAMPLE: usize = 256;
    const SMOOTHING: f64 = 0.3;
    /// Decode steps are many and short: they move the estimate more slowly.
    const DECODE_SMOOTHING: f64 = 0.02;

    fn smooth(old: Option<f64>, sample: f64) -> f64 {
        Self::smooth_by(old, sample, Self::SMOOTHING)
    }

    fn smooth_by(old: Option<f64>, sample: f64, by: f64) -> f64 {
        match old {
            Some(v) => v + by * (sample - v),
            None => sample,
        }
    }

    fn observe_fork(&mut self, took: Duration) {
        self.fork_ms = Some(Self::smooth(self.fork_ms, took.as_secs_f64() * 1e3));
    }

    fn observe_prefill(&mut self, tokens: usize, took: Duration) {
        let ms = took.as_secs_f64() * 1e3;
        if tokens < Self::MIN_RATE_SAMPLE || ms <= 0.0 {
            return;
        }
        let rate = (tokens as f64 / ms).clamp(0.05, 50.0);
        self.prefill_tokens_per_ms = Some(Self::smooth(self.prefill_tokens_per_ms, rate));
    }

    fn observe_decode(&mut self, tokens: usize, took: Duration) {
        let ms = took.as_secs_f64() * 1e3;
        if tokens == 0 || ms <= 0.0 {
            return;
        }
        let rate = (tokens as f64 / ms).clamp(0.001, 10.0);
        self.decode_tokens_per_ms = Some(Self::smooth_by(self.decode_tokens_per_ms, rate, Self::DECODE_SMOOTHING));
    }

    fn observe_output(&mut self, tokens: usize) {
        self.typical_out = Some(Self::smooth(self.typical_out, tokens as f64));
    }

    /// A rough guess of the GPU time a request still needs, in milliseconds: the rest
    /// of its prompt, and the rest of a typical answer (longer once it has outgrown
    /// one), at most `max_tokens`.
    fn remaining_ms(&self, prompt_left: usize, generated: usize, max_tokens: usize) -> f64 {
        let typical = self.typical_out.unwrap_or(Self::DEFAULT_OUT);
        let total = typical.max(generated as f64 * 1.25 + 16.0).min(max_tokens as f64);
        let out_left = (total - generated as f64).max(0.0);
        prompt_left as f64 / self.prefill_tokens_per_ms.unwrap_or(Self::DEFAULT_RATE)
            + out_left / self.decode_tokens_per_ms.unwrap_or(Self::DEFAULT_DECODE_RATE)
    }

    /// How many prompt tokens the GPU prefills in the time one fork takes.
    fn fork_in_tokens(&self) -> f64 {
        self.fork_ms.unwrap_or(0.0) * self.prefill_tokens_per_ms.unwrap_or(Self::DEFAULT_RATE)
    }

    /// A saved state must cover at least this many tokens to be worth forking.
    fn min_reuse_tokens(&self) -> usize {
        self.fork_in_tokens().ceil() as usize
    }

    /// New tokens that justify a snapshot: it costs a fork now and pays off only if
    /// a later prompt reuses it.
    fn min_snapshot_tokens(&self, floor: usize) -> usize {
        floor.max((2.0 * self.fork_in_tokens()).ceil() as usize)
    }
}

/// Longest wait a guess reports, and the most `Retry-After` asks for.
const MAX_ETA_S: u64 = 3600;

impl Shared {
    fn fail(&self, message: String) {
        let mut slot = self.failure.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(message);
        }
    }

    fn failure(&self) -> Option<String> {
        self.failure.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn costs(&self) -> CostModel {
        *self.costs.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn stopping(&self) -> bool {
        self.stopping.load(Ordering::SeqCst)
    }

    fn lock_queue(&self) -> MutexGuard<'_, QueueState> {
        self.queue.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The answer for a job the engine will not run.
    fn refusal(&self) -> EngineEvent {
        match self.failure() {
            Some(message) => EngineEvent::Failed {
                kind: FailureKind::Fatal,
                message,
            },
            None => EngineEvent::Failed {
                kind: FailureKind::Stopping,
                message: "the server is shutting down".into(),
            },
        }
    }

    /// Answers every waiting job.
    fn refuse_queued(&self) {
        let jobs: Vec<Job> = {
            let mut st = self.lock_queue();
            let jobs = st.waiting.drain(..).map(|w| w.job).collect();
            self.queued.store(0, Ordering::Release);
            jobs
        };
        for job in jobs {
            let _ = job.events.send(self.refusal());
        }
    }

    fn free_slots(&self, st: &QueueState) -> usize {
        if st.blocked {
            return 0;
        }
        self.max_active.saturating_sub(st.active.len() + st.starting)
    }

    /// Requests that start before waiting entry `i`, plus one; 0 if a slot is free for it.
    fn position(&self, st: &QueueState, i: usize) -> usize {
        (i + 1).saturating_sub(self.free_slots(st))
    }

    /// Requests that really wait (no slot is free for them).
    fn backlog(&self, st: &QueueState) -> usize {
        st.waiting.len().saturating_sub(self.free_slots(st))
    }

    /// A rough guess of how long waiting entry `i` (or a new request, for
    /// `i == waiting.len()`) waits: the requests that run share the GPU, so the first of
    /// them ends after about their count times its own remaining work; each request
    /// ahead in the queue adds its work.
    fn eta_s(&self, st: &QueueState, i: usize) -> u64 {
        let costs = self.costs();
        let first = st
            .active
            .iter()
            .map(|a| costs.remaining_ms(a.prompt_tokens.saturating_sub(a.prefilled), a.generated, a.max_tokens))
            .fold(f64::INFINITY, f64::min);
        let mut ms = if first.is_finite() { first * st.active.len() as f64 } else { 0.0 };
        for (j, w) in st.waiting.iter().enumerate().take(i) {
            if self.position(st, j) > 0 {
                ms += costs.remaining_ms(w.job.request.prompt.len(), 0, w.job.request.max_tokens);
            }
        }
        ((ms / 1e3).ceil() as u64).min(MAX_ETA_S)
    }

    /// Tells each waiting request its position, if it changed.
    fn report_positions(&self, st: &mut QueueState) {
        for i in 0..st.waiting.len() {
            let position = self.position(st, i);
            if position == 0 || position == st.waiting[i].reported {
                continue;
            }
            let eta_s = self.eta_s(st, i);
            let w = &mut st.waiting[i];
            w.reported = position;
            let _ = w.job.events.send(EngineEvent::Queued { position, eta_s });
        }
    }

    /// Adds a job to the queue. Returns its sequence number and, if it has to wait,
    /// its position.
    fn enqueue(&self, mut job: Job) -> Result<(u64, Option<usize>), SubmitError> {
        let mut st = self.lock_queue();
        // Checked under the lock: the thread's exit guard sets the flag, then empties
        // the queue under it.
        if *self.exited.lock().unwrap_or_else(|e| e.into_inner()) {
            return Err(SubmitError::Failed(
                self.failure().unwrap_or_else(|| "engine thread stopped".into()),
            ));
        }
        if self.stopping() {
            return Err(SubmitError::Stopping);
        }
        if self.backlog(&st) >= self.queue_capacity {
            return Err(SubmitError::Busy);
        }
        let seq = st.next_seq;
        st.next_seq += 1;
        job.seq = seq;
        let at = match job.request.priority {
            Priority::Interactive => st
                .waiting
                .iter()
                .position(|w| w.job.request.priority == Priority::Background)
                .unwrap_or(st.waiting.len()),
            Priority::Background => st.waiting.len(),
        };
        st.waiting.insert(at, Waiting { job, reported: 0 });
        self.queued.store(st.waiting.len(), Ordering::Release);
        self.report_positions(&mut st);
        let position = st.waiting.get(at).map(|w| w.reported).filter(|&p| p > 0);
        self.queue_cv.notify_all();
        Ok((seq, position))
    }

    /// Takes a waiting job out of the queue (its client is gone). Its event channel
    /// closes with it.
    fn withdraw(&self, seq: u64) {
        let job = {
            let mut st = self.lock_queue();
            let Some(i) = st.waiting.iter().position(|w| w.job.seq == seq) else {
                return;
            };
            let job = st.waiting.remove(i).map(|w| w.job);
            self.queued.store(st.waiting.len(), Ordering::Release);
            self.report_positions(&mut st);
            job
        };
        drop(job);
    }

    /// The next job to start. Marks the engine busy before the queue count drops, so
    /// that whoever reads the count and then the flag never sees the engine idle with
    /// a job in between.
    fn pop_waiting(&self) -> Option<Job> {
        let mut st = self.lock_queue();
        let w = st.waiting.pop_front()?;
        st.starting += 1;
        self.busy.store(true, Ordering::Release);
        self.queued.store(st.waiting.len(), Ordering::Release);
        Some(w.job)
    }

    /// Puts a job that found no memory to start back at the head of its priority class
    /// and blocks admission until a running job ends.
    fn requeue_blocked(&self, job: Job) {
        let mut st = self.lock_queue();
        let at = match job.request.priority {
            Priority::Interactive => 0,
            Priority::Background => st
                .waiting
                .iter()
                .position(|w| w.job.request.priority == Priority::Background)
                .unwrap_or(st.waiting.len()),
        };
        st.waiting.insert(at, Waiting { job, reported: 0 });
        st.blocked = true;
        self.queued.store(st.waiting.len(), Ordering::Release);
        self.report_positions(&mut st);
    }

    fn admission_blocked(&self) -> bool {
        self.lock_queue().blocked
    }

    /// A running job ended (or the engine failed): waiting jobs may start again.
    fn unblock(&self) {
        self.lock_queue().blocked = false;
    }

    /// Takes out the jobs that waited longer than `max_queue_wait`.
    fn expire(&self) -> Vec<Job> {
        let Some(limit) = self.max_queue_wait else {
            return Vec::new();
        };
        let mut st = self.lock_queue();
        let mut out = Vec::new();
        let mut i = 0;
        while i < st.waiting.len() {
            if self.position(&st, i) > 0 && st.waiting[i].job.submitted.elapsed() >= limit {
                out.extend(st.waiting.remove(i).map(|w| w.job));
            } else {
                i += 1;
            }
        }
        if !out.is_empty() {
            self.queued.store(st.waiting.len(), Ordering::Release);
            self.report_positions(&mut st);
        }
        out
    }

    /// Publishes the running requests (for status, positions and wait guesses).
    fn publish_active(&self, infos: Vec<ActiveInfo>) {
        let mut st = self.lock_queue();
        self.active.store(infos.len(), Ordering::Relaxed);
        st.active = infos;
        st.starting = 0;
        self.report_positions(&mut st);
    }

    /// Blocks until a job waits or a shutdown (or the last handle's drop) wakes the
    /// thread.
    /// Sleeps until a job arrives, the engine stops or `at_most` passed.
    fn wait_for_work(&self, at_most: Option<Duration>) {
        let mut st = self.lock_queue();
        while st.waiting.is_empty() && !st.wake && !self.stopping() && !self.orphaned.load(Ordering::SeqCst) {
            st = match at_most {
                None => self.queue_cv.wait(st).unwrap_or_else(|e| e.into_inner()),
                Some(d) => {
                    let (st, waited) = self.queue_cv.wait_timeout(st, d).unwrap_or_else(|e| e.into_inner());
                    if waited.timed_out() {
                        return;
                    }
                    st
                }
            };
        }
        st.wake = false;
    }
}

struct Job {
    /// Set by the queue: identifies the job for a withdrawal.
    seq: u64,
    request: GenerationRequest,
    events: UnboundedSender<EngineEvent>,
    cancel: Arc<AtomicU8>,
    submitted: Instant,
}

/// Dropped when the engine thread ends, also by a panic: records the failure, tells
/// `shutdown` that the GPU engine is gone and answers the jobs still waiting.
struct ExitGuard(Arc<Shared>);

impl Drop for ExitGuard {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.fail("the engine thread panicked".into());
        }
        self.0.busy.store(false, Ordering::Release);
        *self.0.exited.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.0.refuse_queued();
        self.0.exited_cv.notify_all();
    }
}

fn panic_message(payload: &(dyn Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".into()
    }
}

/// Raises the job's cancel flag when dropped, unless the job already finished. A job
/// still waiting leaves the queue at once.
pub struct CancelOnDrop {
    flag: Arc<AtomicU8>,
    armed: bool,
    queue: Option<(Arc<Shared>, u64)>,
}

impl std::fmt::Debug for CancelOnDrop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CancelOnDrop")
            .field("cancelled", &(self.flag.load(Ordering::Relaxed) != 0))
            .field("armed", &self.armed)
            .finish()
    }
}

impl CancelOnDrop {
    pub fn disarm(&mut self) {
        self.armed = false;
    }

    pub fn cancel(&self) {
        self.flag.store(1, Ordering::Relaxed);
        if let Some((shared, seq)) = &self.queue {
            shared.withdraw(*seq);
        }
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.cancel();
        }
    }
}

/// A submitted generation: its event stream and its cancel guard.
#[derive(Debug)]
pub struct JobHandle {
    pub events: UnboundedReceiver<EngineEvent>,
    pub cancel: CancelOnDrop,
    /// The queue position at submission, if the request has to wait.
    pub queue_position: Option<usize>,
}

/// Cloneable handle to the engine thread. When the last one is dropped, the thread
/// finishes what runs and waits, writes its states to disk and ends.
#[derive(Clone)]
pub struct EngineHandle {
    shared: Arc<Shared>,
    _owner: Arc<Owner>,
}

/// Shared by the handles: its drop tells the engine thread that nobody can submit.
struct Owner(Arc<Shared>);

impl Drop for Owner {
    fn drop(&mut self) {
        self.0.orphaned.store(true, Ordering::SeqCst);
        let _st = self.0.lock_queue();
        self.0.queue_cv.notify_all();
    }
}

impl std::fmt::Debug for EngineHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineHandle").field("status", &self.status()).finish()
    }
}

impl EngineHandle {
    /// Starts the engine thread. `load` runs on that thread and creates the backend
    /// (opening the GPU engine there keeps all GPU calls on one thread). Requests
    /// submitted before loading completes are refused with `SubmitError::Loading`;
    /// if loading fails (or panics), the engine reports `EngineState::Failed`.
    pub fn start<B, F>(load: F, tokenizer: Arc<TextTokenizer>, config: EngineConfig) -> Self
    where
        B: Backend + 'static,
        F: FnOnce() -> Result<B, String> + Send + 'static,
    {
        let shared = Arc::new(Shared {
            queue_capacity: config.queue_capacity.max(1),
            max_active: config.max_active.max(1),
            max_queue_wait: config.max_queue_wait.filter(|d| !d.is_zero()),
            ..Shared::default()
        });
        let thread_shared = Arc::clone(&shared);
        thread::Builder::new()
            .name("spule-engine".into())
            .spawn(move || {
                let _guard = ExitGuard(Arc::clone(&thread_shared));
                let backend = match panic::catch_unwind(AssertUnwindSafe(load)) {
                    Ok(Ok(b)) => b,
                    Ok(Err(e)) => {
                        thread_shared.fail(format!("model load failed: {e}"));
                        return;
                    }
                    Err(payload) => {
                        thread_shared.fail(format!("model load panicked: {}", panic_message(&*payload)));
                        return;
                    }
                };
                if thread_shared.stopping() {
                    return;
                }
                // Busy until the first spare session is ready (see `Worker::run`).
                thread_shared.busy.store(true, Ordering::Relaxed);
                let _ = thread_shared.info.set(backend.info());
                Worker::new(backend, tokenizer, config, Arc::clone(&thread_shared)).run();
            })
            .expect("spawn engine thread");
        Self {
            _owner: Arc::new(Owner(Arc::clone(&shared))),
            shared,
        }
    }

    pub fn info(&self) -> Option<&ModelInfo> {
        self.shared.info.get()
    }

    /// Why the engine failed, if it did (also a failed model load).
    pub fn failure(&self) -> Option<String> {
        self.shared.failure()
    }

    /// Whether `submit` would refuse a request as `Busy` right now.
    pub fn queue_full(&self) -> bool {
        let st = self.shared.lock_queue();
        self.shared.backlog(&st) >= self.shared.queue_capacity
    }

    /// A rough guess, in seconds (at least 1), of when a request refused as `Busy`
    /// could find room: when the queue has moved by one.
    pub fn retry_after_secs(&self) -> u64 {
        let st = self.shared.lock_queue();
        let wait = if self.shared.backlog(&st) == 0 {
            0
        } else {
            // The first waiting request starts: one place frees up.
            let first = st.waiting.len() - self.shared.backlog(&st);
            self.shared.eta_s(&st, first)
        };
        wait.clamp(1, MAX_ETA_S)
    }

    /// Stops the engine thread: cancels the running jobs, refuses waiting ones and
    /// frees the GPU engine. Returns false if the thread has not ended within
    /// `timeout` (a model load cannot be interrupted).
    pub fn shutdown(&self, timeout: Duration) -> bool {
        self.shared.stopping.store(true, Ordering::SeqCst);
        {
            let mut st = self.shared.lock_queue();
            for a in &st.active {
                a.cancel.store(1, Ordering::Relaxed);
            }
            // An idle thread waits for work; a busy one checks the flag after its step.
            st.wake = true;
            self.shared.queue_cv.notify_all();
        }
        let exited = self.shared.exited.lock().unwrap_or_else(|e| e.into_inner());
        let (exited, _) = self
            .shared
            .exited_cv
            .wait_timeout_while(exited, timeout, |done| !*done)
            .unwrap_or_else(|e| e.into_inner());
        *exited
    }

    pub fn status(&self) -> EngineStatus {
        let state = match (self.shared.failure(), self.shared.info.get()) {
            (Some(message), _) => EngineState::Failed(message),
            (None, Some(_)) => EngineState::Ready,
            (None, None) => EngineState::Loading,
        };
        // The count first, then the flag (see `Shared::pop_waiting`).
        let queued = self.shared.queued.load(Ordering::Acquire);
        let busy = self.shared.busy.load(Ordering::Acquire);
        let active = self.shared.active.load(Ordering::Relaxed);
        let costs = self.shared.costs();
        EngineStatus {
            state,
            busy,
            queued,
            active,
            max_active: self.shared.max_active,
            queue_capacity: self.shared.queue_capacity,
            completed: self.shared.completed.load(Ordering::Relaxed),
            cache_entries: self.shared.cache_entries.load(Ordering::Relaxed),
            cache_bytes: self.shared.cache_bytes.load(Ordering::Relaxed),
            // Acquire: whoever sees no state waiting also sees the disk index it went to.
            disk_pending: self.shared.disk_pending.load(Ordering::Acquire),
            disk_entries: self.shared.disk_entries.load(Ordering::Relaxed),
            fork_ms: costs.fork_ms,
            prefill_tokens_per_s: costs.prefill_tokens_per_ms.map(|r| r * 1e3),
            decode_tokens_per_s: costs.decode_tokens_per_ms.map(|r| r * 1e3),
        }
    }

    /// The running and the waiting requests.
    pub fn queue(&self) -> QueueView {
        let st = self.shared.lock_queue();
        let active = st
            .active
            .iter()
            .map(|a| ActiveView {
                id: a.id.clone(),
                priority: a.priority,
                phase: if a.decoding { "decode" } else { "prefill" },
                prompt_tokens: a.prompt_tokens,
                prefilled: a.prefilled,
                generated: a.generated,
                running_s: a.started.elapsed().as_secs_f64(),
            })
            .collect();
        let waiting = st
            .waiting
            .iter()
            .enumerate()
            .map(|(i, w)| WaitingView {
                id: w.job.request.id.clone(),
                priority: w.job.request.priority,
                position: self.shared.position(&st, i),
                prompt_tokens: w.job.request.prompt.len(),
                waited_s: w.job.submitted.elapsed().as_secs_f64(),
                eta_s: self.shared.eta_s(&st, i),
            })
            .collect();
        QueueView { active, waiting }
    }

    pub fn submit(&self, request: GenerationRequest) -> Result<JobHandle, SubmitError> {
        if let Some(message) = self.shared.failure() {
            return Err(SubmitError::Failed(message));
        }
        if self.shared.stopping() {
            return Err(SubmitError::Stopping);
        }
        if self.shared.info.get().is_none() {
            return Err(SubmitError::Loading);
        }
        let (events_tx, events_rx) = unbounded_channel();
        let cancel = Arc::new(AtomicU8::new(0));
        let job = Job {
            seq: 0,
            request,
            events: events_tx,
            cancel: Arc::clone(&cancel),
            submitted: Instant::now(),
        };
        let (seq, queue_position) = self.shared.enqueue(job)?;
        Ok(JobHandle {
            events: events_rx,
            cancel: CancelOnDrop {
                flag: cancel,
                armed: true,
                queue: Some((Arc::clone(&self.shared), seq)),
            },
            queue_position,
        })
    }
}

/// Why a job ended early.
enum Abort {
    Cancelled,
    Backend(BackendError),
}

impl From<BackendError> for Abort {
    fn from(e: BackendError) -> Self {
        match e {
            BackendError::Cancelled => Abort::Cancelled,
            other => Abort::Backend(other),
        }
    }
}

/// Why a job did not start.
enum StartError {
    /// No memory for its session while other requests run: it waits for one to end.
    Retry(Box<Job>),
    Abort(Abort),
}

/// What became of a state that should go to the disk tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Saved {
    Written,
    /// The disk had it, or close enough.
    Already,
    /// It has no file: too short, or no disk tier.
    No,
    /// The save failed, for example because another rank's write queue is full.
    Failed,
    /// The write queue is full; it drains in the background.
    Later,
}

struct Worker<B: Backend> {
    backend: B,
    tokenizer: Arc<TextTokenizer>,
    markers: MarkerIds,
    config: EngineConfig,
    shared: Arc<Shared>,
    cache: PrefixCache<B::Session>,
    /// What the snapshot files hold (None: no disk tier).
    disk: Option<DiskIndex>,
    /// States that left memory, waiting (oldest first) to be written while no job runs.
    pending: VecDeque<Evicted<B::Session>>,
    /// A released session kept to avoid a fresh allocation for the next cold prompt.
    spare: Option<B::Session>,
    /// When [`Self::trim`] last looked at the memory.
    memory_checked: Instant,
    /// No more headroom until a request has ended (see `make_headroom`).
    headroom_paused: bool,
    max_tokens_per_step: usize,
    max_context: usize,
    /// Prompt tokens per prefill step (configured, or the model's default).
    prefill_slice: usize,
    costs: CostModel,
    /// The requests being computed.
    active: Vec<Active<B::Session>>,
    /// Virtual time at which the last step started: where a newcomer joins. Joining at the
    /// others' current value would put it behind the slice that just ended, and a long
    /// prompt would take another one before the newcomer's first token.
    vclock: f64,
}

/// A request the engine computes.
struct Active<S> {
    req: GenerationRequest,
    events: UnboundedSender<EngineEvent>,
    cancel: Arc<AtomicU8>,
    session: S,
    image_keys: Vec<ImageKey>,
    /// Prompt tokens the session held when the request started.
    cached: usize,
    trace: Trace,
    /// GPU time used so far divided by the priority's weight, in milliseconds: the
    /// request with the least runs next.
    vtime: f64,
    /// Ran out of memory with nothing left to free: waits for another request to end.
    stalled: bool,
    seq: u64,
    phase: Phase,
}

enum Phase {
    Prefill(PrefillState),
    Decode(Box<DecodeState>),
}

struct PrefillState {
    /// Prompt tokens in the session.
    pos: usize,
    /// Where block snapshots are taken, in order.
    points: VecDeque<usize>,
    /// The last snapshot point reached (or `cached`).
    saved: usize,
    min_snapshot: usize,
    /// Memory for the rest of the prompt was reserved (or did not need to be).
    reserved: bool,
    /// The backend took no prefix forks: slices end at snapshot points instead.
    split: bool,
}

struct DecodeState {
    parser: OutputParser,
    stop: StopMatcher,
    generated: Vec<u32>,
    completion_tokens: usize,
    finish: Option<FinishReason>,
    stopped_by_sequence: bool,
    reached_eos: bool,
    context_full: bool,
    buf: Vec<u32>,
    parsed: Vec<OutputEvent>,
    max_tokens: usize,
    drafts_proposed: u64,
    drafts_accepted: u64,
    /// The session may come from an earlier request that sampled (or from a fork of
    /// one): the first step starts this request's own random stream.
    reseed: bool,
    /// Time in this request's own decode steps (not the other requests' between them).
    decode_ms: f64,
}

/// Where a request spent its time before decoding (for usage and the log line).
#[derive(Debug, Default, Clone, Copy)]
struct Trace {
    /// How the prefix cache was used: "take", "fork", "disk" or "none".
    reuse: &'static str,
    /// Time spent loading a snapshot file.
    disk_ms: f64,
    /// Runs of the prompt replaced by a saved state's spelling of the same text.
    realigned: usize,
    snapshots: u32,
    fork_ms: f64,
    prefill_ms: f64,
    /// Time in the queue before the engine took the request.
    queued_ms: f64,
    /// When the engine took the request, and how long until the first token.
    start: Option<Instant>,
    first_token_ms: Option<f64>,
}

fn ms_since(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// Tokens for the next slice when `rest` remain (to the prompt's end, or to a snapshot
/// point where the call has to stop): `slice`, but the whole rest once it is under two
/// slices, so no call is a short tail. Depends on the prompt only, not on the load.
fn slice_limit(rest: usize, slice: usize) -> usize {
    if rest < slice.saturating_mul(2) { rest } else { slice }
}

/// Prefix forks one prefill call takes at most (the core's limit).
const MAX_PREFIX_FORKS: usize = 4;

/// Image keys that lie wholly inside the first `end` tokens.
fn keys_before(keys: &[ImageKey], end: usize) -> Vec<ImageKey> {
    keys.iter()
        .filter(|im| im.token_offset + im.token_span <= end)
        .cloned()
        .collect()
}

/// End of the next prefill slice from `pos`: at most `limit` tokens and never past
/// `target`, but never inside an image span (it ends before the image, or after it
/// when the image starts the slice).
fn slice_end(pos: usize, target: usize, limit: usize, images: &[PreparedImage]) -> usize {
    let mut end = target.min(pos.saturating_add(limit.max(1)));
    if end == target {
        return end;
    }
    for im in images {
        let (start, stop) = (im.token_offset, im.token_offset.saturating_add(im.token_span));
        if start < end && end < stop {
            end = if start > pos { start } else { stop.min(target) };
            break;
        }
    }
    end
}

impl<B: Backend> Worker<B> {
    fn new(backend: B, tokenizer: Arc<TextTokenizer>, config: EngineConfig, shared: Arc<Shared>) -> Self {
        let markers = MarkerIds::from_specials(tokenizer.specials());
        let info = backend.info();
        let prefill_slice = config.prefill_slice.unwrap_or(info.prefill_slice).max(1);
        Self {
            backend,
            markers,
            tokenizer,
            cache: PrefixCache::new(config.prefix_cache_slots),
            disk: None,
            pending: VecDeque::new(),
            config,
            shared,
            spare: None,
            memory_checked: Instant::now(),
            headroom_paused: false,
            max_tokens_per_step: info.max_tokens_per_step.max(1),
            max_context: info.max_context,
            prefill_slice,
            costs: CostModel::default(),
            active: Vec::new(),
            vclock: 0.0,
        }
    }

    fn run(mut self) {
        self.open_disk();
        self.publish_disk();
        self.prepare_spare();
        self.shared.busy.store(false, Ordering::Release);
        loop {
            if self.shared.stopping() {
                break;
            }
            self.expire_waiting();
            self.admit();
            if self.active.is_empty() {
                // Without handles nobody can submit: the disk flush below writes the rest.
                let orphaned = self.shared.orphaned.load(Ordering::SeqCst) && self.shared.queued.load(Ordering::Acquire) == 0;
                if self.shared.stopping() || orphaned {
                    break;
                }
                self.idle();
                continue;
            }
            if self.shared.stopping() {
                break;
            }
            self.trim();
            self.run_one();
        }
        self.wind_down();
        self.flush_disk();
    }

    /// Nothing to compute: writes a state that left memory to disk (when no job waits),
    /// else prepares the spare session and sleeps until a job arrives.
    fn idle(&mut self) {
        if self.make_space(0, 0).is_err() {
            return;
        }
        while self.make_headroom() {}
        if self.pending.is_empty() {
            self.prepare_spare();
            self.publish_status();
            // Release: whoever sees the engine idle also sees the jobs' bookkeeping.
            self.shared.busy.store(false, Ordering::Release);
            self.shared.wait_for_work(self.next_memory_check());
        } else {
            self.publish_status();
            self.shared.busy.store(false, Ordering::Release);
            if self.shared.queued.load(Ordering::Acquire) == 0 && !self.spill_pending() {
                self.shared.wait_for_work(Some(WRITE_QUEUE_POLL));
            }
        }
    }

    /// How long an idle engine may sleep: other programs share its memory, so it looks again
    /// now and then while it holds saved states, and soon while files are being written.
    fn next_memory_check(&self) -> Option<Duration> {
        if self.cache.is_empty() {
            None
        } else if self.backend.pending_write_bytes() > 0 {
            Some(WRITE_QUEUE_POLL)
        } else {
            (self.config.memory_reserve > 0 && self.backend.memory_available().is_some()).then_some(MEMORY_CHECK_IDLE)
        }
    }

    /// Publishes the counters the status reports.
    fn publish_status(&self) {
        self.shared.cache_entries.store(self.cache.len(), Ordering::Relaxed);
        self.shared.cache_bytes.store(self.saved_bytes(), Ordering::Relaxed);
        self.publish_disk();
        *self.shared.costs.lock().unwrap_or_else(|e| e.into_inner()) = self.costs;
    }

    /// Publishes the running requests (and the costs the wait guesses use).
    fn publish_active(&self) {
        *self.shared.costs.lock().unwrap_or_else(|e| e.into_inner()) = self.costs;
        let infos = self
            .active
            .iter()
            .map(|a| {
                let (decoding, prefilled, generated) = match &a.phase {
                    Phase::Prefill(p) => (false, p.pos, 0),
                    Phase::Decode(d) => (true, a.req.prompt.len(), d.generated.len()),
                };
                ActiveInfo {
                    id: a.req.id.clone(),
                    priority: a.req.priority,
                    decoding,
                    prompt_tokens: a.req.prompt.len(),
                    prefilled,
                    generated,
                    max_tokens: a.req.max_tokens.max(1),
                    started: a.trace.start.unwrap_or_else(Instant::now),
                    cancel: Arc::clone(&a.cancel),
                }
            })
            .collect();
        self.shared.publish_active(infos);
    }

    /// Refuses the jobs that waited too long.
    fn expire_waiting(&mut self) {
        for job in self.shared.expire() {
            let waited = job.submitted.elapsed().as_secs_f64();
            self.note(&format!("{} waited {waited:.0}s in the queue: refused", job.request.id));
            let _ = job.events.send(EngineEvent::Failed {
                kind: FailureKind::QueueTimeout,
                message: format!("the request waited {waited:.0} s in the queue without starting; the server is busy"),
            });
        }
    }

    /// Starts waiting jobs while there is a free slot.
    fn admit(&mut self) {
        let max_active = self.config.max_active.max(1);
        while self.active.len() < max_active && !self.shared.admission_blocked() {
            let Some(job) = self.shared.pop_waiting() else {
                break;
            };
            if self.shared.stopping() || self.shared.failure().is_some() {
                let _ = job.events.send(self.shared.refusal());
                self.publish_active();
                continue;
            }
            let id = job.request.id.clone();
            let events = job.events.clone();
            match panic::catch_unwind(AssertUnwindSafe(|| self.start(job))) {
                Ok(Ok(active)) => self.active.push(active),
                Ok(Err(StartError::Retry(job))) => {
                    self.note(&format!("{id} waits for memory: {} requests run", self.active.len()));
                    self.shared.requeue_blocked(*job);
                }
                Ok(Err(StartError::Abort(Abort::Cancelled))) => {
                    self.note(&format!("{id} cancelled before it started"));
                }
                Ok(Err(StartError::Abort(Abort::Backend(err)))) => self.fail_job(&id, &events, err),
                Err(payload) => self.panicked(&id, &events, &*payload),
            }
            self.publish_active();
        }
    }

    /// Runs one action (a decode step or a prefill slice) of the request with the least
    /// weighted GPU time.
    fn run_one(&mut self) {
        let pick = self
            .active
            .iter()
            .enumerate()
            // A cancelled request leaves even while it waits for memory (its step ends it).
            .filter(|(_, a)| !a.stalled || a.cancel.load(Ordering::Relaxed) != 0)
            .min_by(|(_, a), (_, b)| a.vtime.total_cmp(&b.vtime).then(a.seq.cmp(&b.seq)))
            .map(|(i, _)| i);
        let Some(i) = pick else {
            // Not reached (`out_of_memory` keeps one request unstalled), but never spin.
            for a in &mut self.active {
                a.stalled = false;
            }
            return;
        };
        let mut a = self.active.swap_remove(i);
        // A cancelled request that waited for memory may be behind the clock.
        self.vclock = self.vclock.max(a.vtime);
        let t = Instant::now();
        let result = panic::catch_unwind(AssertUnwindSafe(|| self.step(&mut a)));
        let weight = match a.req.priority {
            Priority::Interactive => f64::from(self.config.interactive_weight.max(1)),
            Priority::Background => 1.0,
        };
        a.vtime += ms_since(t) / weight;
        if !matches!(result, Ok(Ok(None))) {
            // It leaves (or waits for memory): its time still counts, so that requests that
            // end within their first step cannot keep the others from running.
            self.vclock = self.vclock.max(a.vtime.min(self.least_vtime()));
        }
        match result {
            Ok(Ok(None)) => self.active.push(a),
            Ok(Ok(Some(outcome))) => self.end(a, outcome),
            Ok(Err(Abort::Cancelled)) => {
                // A prefill cancelled midway: that session is half-advanced.
                self.note(&format!("{} cancelled after {:.2}s", a.req.id, self.running_s(&a)));
                if self.shared.stopping() {
                    let _ = a.events.send(self.shared.refusal());
                }
                self.recycle(vec![a.session]);
                self.after_end();
            }
            Ok(Err(Abort::Backend(BackendError::OutOfMemory(m)))) => self.out_of_memory(a, m),
            Ok(Err(Abort::Backend(err))) => self.end_failed(a, err),
            Err(payload) => {
                let (id, events) = (a.req.id.clone(), a.events.clone());
                drop(a);
                self.panicked(&id, &events, &*payload);
            }
        }
        self.publish_active();
    }

    /// The least virtual time among the requests that can run (infinite without one).
    fn least_vtime(&self) -> f64 {
        self.active.iter().filter(|a| !a.stalled).map(|a| a.vtime).fold(f64::INFINITY, f64::min)
    }

    /// A step found no memory and nothing to free. Its state is unchanged: while another
    /// request still runs, it takes the step again once one ends. Otherwise the
    /// youngest of the waiting ones and this one gives up its memory.
    fn out_of_memory(&mut self, mut a: Active<B::Session>, message: String) {
        if self.active.iter().any(|o| !o.stalled) {
            self.note(&format!("{} waits for memory ({message})", a.req.id));
            a.stalled = true;
            self.active.push(a);
            return;
        }
        let youngest = (0..self.active.len())
            .filter(|&i| self.active[i].seq > a.seq)
            .max_by_key(|&i| self.active[i].seq);
        match youngest {
            Some(i) => {
                let y = self.active.swap_remove(i);
                self.active.push(a);
                self.end_failed(y, BackendError::OutOfMemory(message));
            }
            None => self.end_failed(a, BackendError::OutOfMemory(message)),
        }
    }

    fn running_s(&self, a: &Active<B::Session>) -> f64 {
        a.trace.start.map_or(0.0, |t| t.elapsed().as_secs_f64())
    }

    /// A request ended (finished or cancelled): saves its state.
    fn end(&mut self, a: Active<B::Session>, outcome: Outcome) {
        if outcome.cancelled {
            self.note(&format!("{} cancelled after {:.2}s", a.req.id, self.running_s(&a)));
            // Cancelled by the shutdown, not by its client: tell it so.
            if self.shared.stopping() {
                let _ = a.events.send(self.shared.refusal());
            }
        } else {
            self.shared.completed.fetch_add(1, Ordering::Relaxed);
            self.costs.observe_output(outcome.completion_tokens);
        }
        let max_context = self.max_context;
        self.keep(a.session, outcome, max_context);
        self.after_end();
    }

    /// A request failed: frees its session and tells the client.
    fn end_failed(&mut self, a: Active<B::Session>, err: BackendError) {
        let (id, events) = (a.req.id.clone(), a.events.clone());
        self.recycle(vec![a.session]);
        self.fail_job(&id, &events, err);
        self.after_end();
    }

    /// A slot is free and memory may be: stalled requests try again, waiting ones may
    /// start. Under steady load, writes a state that left memory to disk before the
    /// next one would be dropped unwritten.
    fn after_end(&mut self) {
        // A stalled request did not compute meanwhile: it rejoins at the others' virtual
        // time (or where the last one left) instead of taking every step until it caught up.
        let least = self.least_vtime();
        let floor = if least.is_finite() { least } else { self.vclock };
        for a in &mut self.active {
            if a.stalled {
                a.vtime = a.vtime.max(floor);
            }
            a.stalled = false;
        }
        self.headroom_paused = false;
        self.shared.unblock();
        if !self.active.is_empty() && self.pending.len() >= MAX_PENDING_SPILLS {
            self.spill_pending();
        }
        self.publish_status();
    }

    fn fail_job(&mut self, id: &str, events: &UnboundedSender<EngineEvent>, err: BackendError) {
        self.note(&format!("{id} failed: {err}"));
        let kind = match &err {
            BackendError::Fatal(_) => FailureKind::Fatal,
            BackendError::OutOfMemory(_) => FailureKind::Unavailable,
            _ => FailureKind::BadRequest,
        };
        if err.is_fatal() {
            self.poison(err.to_string());
        }
        let _ = events.send(EngineEvent::Failed {
            kind,
            message: err.to_string(),
        });
    }

    fn panicked(&mut self, id: &str, events: &UnboundedSender<EngineEvent>, payload: &(dyn Any + Send)) {
        let message = format!("engine thread panicked: {}", panic_message(payload));
        log_line(&format!("{id} failed: {message}"));
        self.poison(message.clone());
        let _ = events.send(EngineEvent::Failed {
            kind: FailureKind::Fatal,
            message,
        });
    }

    /// The engine stops: the running requests end where they are and are refused (their
    /// clients saw the output so far). Decoding ones keep their state for the disk, ones
    /// still prefilling the prompt part they have.
    fn wind_down(&mut self) {
        for mut a in std::mem::take(&mut self.active) {
            let _ = a.events.send(self.shared.refusal());
            let outcome = match &mut a.phase {
                Phase::Decode(d) => Some(Self::decode_outcome(&a.req, &a.image_keys, d, true)),
                Phase::Prefill(p) => {
                    (p.pos > 0).then(|| Outcome {
                        history: a.req.prompt[..p.pos].to_vec(),
                        images: keys_before(&a.image_keys, p.pos),
                        generated: 0,
                        completion_tokens: 0,
                        context_full: false,
                        cancelled: true,
                    })
                }
            };
            match outcome {
                Some(outcome) if self.shared.failure().is_none() => {
                    let max_context = self.max_context;
                    self.keep(a.session, outcome, max_context);
                }
                _ => self.recycle(vec![a.session]),
            }
        }
        self.publish_active();
    }

    /// Marks the engine as failed and drops every saved session.
    fn poison(&mut self, message: String) {
        self.shared.fail(message);
        // Admission refuses the waiting jobs now (one blocked for memory included).
        self.shared.unblock();
        // The running requests end with the engine.
        for a in std::mem::take(&mut self.active) {
            let _ = a.events.send(self.shared.refusal());
        }
        drop(self.cache.clear());
        self.pending.clear();
        self.spare = None;
        self.disk = None;
        self.publish_disk();
    }

    /// Publishes the disk tier's counts: its entries, then the states waiting for it.
    fn publish_disk(&self) {
        self.shared.disk_entries.store(self.disk.as_ref().map_or(0, DiskIndex::len), Ordering::Relaxed);
        self.shared.disk_pending.store(self.pending.len(), Ordering::Release);
    }

    /// Indexes the snapshot files the backend has (newest first, within the budget) and
    /// deletes the others. Without a budget or snapshot files the disk tier stays off.
    fn open_disk(&mut self) {
        let budget = self.config.disk_cache_bytes;
        if budget == 0 {
            return;
        }
        let t = Instant::now();
        let mut files = match self.backend.list_snapshots() {
            Ok(files) => files,
            Err(e) if e.is_fatal() => return self.poison(e.to_string()),
            Err(e) => return log_line(&format!("disk cache off: {e}")),
        };
        files.sort_by_key(|(_, mtime)| std::cmp::Reverse(*mtime));
        let mut index = DiskIndex::new(budget);
        let mut dropped = 0usize;
        for (key, _) in files {
            match self.backend.snapshot_meta(&key) {
                Ok((meta, bytes)) => match decode_meta(&meta) {
                    // A file of another model, build or rank count reads as missing; one
                    // whose name does not match its history is not ours either.
                    Some(m)
                        if !m.tokens.is_empty()
                            && snapshot_key(&m.tokens, &m.images) == key
                            && index.used_bytes() + bytes <= budget =>
                    {
                        index.insert(key, m, bytes, true);
                    }
                    _ => dropped += 1,
                },
                Err(e) if e.is_fatal() => return self.poison(e.to_string()),
                Err(e @ BackendError::Unsupported(_)) => return log_line(&format!("disk cache off: {e}")),
                Err(_) => dropped += 1,
            }
        }
        // Also deletes the files of other ranks that rank 0 does not have.
        match self.backend.prune_snapshots(&index.keys()) {
            Ok(()) => index.pruned(),
            Err(e) if e.is_fatal() => return self.poison(e.to_string()),
            Err(e) => return log_line(&format!("disk cache off: {e}")),
        }
        log_line(&format!(
            "disk cache: {} saved states, {:.1} of {:.1} GiB ({dropped} other files deleted) in {:.0} ms",
            index.len(),
            index.used_bytes() as f64 / GIB,
            budget as f64 / GIB,
            ms_since(t)
        ));
        self.disk = Some(index);
    }

    /// Writes every state still in memory to disk before the engine stops, least
    /// recently used first (the files' times then keep the order of use), so that the
    /// next start can load them.
    fn flush_disk(&mut self) {
        if self.disk.is_none() || self.shared.failure().is_some() {
            return;
        }
        let t = Instant::now();
        let deadline = t + FLUSH_TIME;
        let mut states: Vec<Evicted<B::Session>> = self.pending.drain(..).collect();
        let mut cached = self.cache.drain_recent_first();
        cached.reverse();
        states.extend(cached);
        let (n, before) = (states.len(), self.disk.as_ref().map_or(0, DiskIndex::len));
        for e in states {
            self.spill(&e.tokens, &e.images, e.kind, &e.session, Some(deadline));
        }
        let after = self.disk.as_ref().map_or(0, DiskIndex::len);
        log_line(&format!(
            "disk cache: {} of {n} saved states written before stopping in {:.0} ms",
            after.saturating_sub(before),
            ms_since(t)
        ));
    }

    /// Writes the oldest state that left memory to disk, then recycles its session. Runs while
    /// no job waits. Returns false if the write queue is full, or
    /// holds the memory a write needs: the state waits on.
    fn spill_pending(&mut self) -> bool {
        let Some(e) = self.pending.pop_front() else {
            return true;
        };
        let bytes = self.backend.session_bytes(&e.session);
        if !self.room_to_write(bytes) && self.backend.pending_write_bytes() > 0 {
            // The copies of the writes before it free their memory first.
            self.pending.push_front(e);
            return false;
        }
        let saved = self.write_out(&e);
        // A failed engine keeps no sessions (a fatal save error poisons it).
        if self.shared.failure().is_none() {
            if saved == Saved::Later {
                self.pending.push_front(e);
                return false;
            }
            self.recycle(vec![e.session]);
        }
        self.publish_disk();
        true
    }

    /// [`Self::spill`] for a state that left the cache. A panic marks the engine as failed.
    fn write_out(&mut self, e: &Evicted<B::Session>) -> Saved {
        if self.shared.failure().is_some() {
            return Saved::No;
        }
        match panic::catch_unwind(AssertUnwindSafe(|| self.spill(&e.tokens, &e.images, e.kind, &e.session, None))) {
            Ok(saved) => saved,
            Err(payload) => {
                self.poison(format!("engine thread panicked: {}", panic_message(&*payload)));
                Saved::No
            }
        }
    }

    /// Writes a state that left memory to a snapshot file, unless it is short or the disk
    /// has its history or a close prefix of it already. A failure costs only the file (a
    /// fatal one poisons the engine). Until `deadline`, a full write queue is waited for.
    fn spill(
        &mut self,
        tokens: &[u32],
        images: &[ImageKey],
        kind: EntryKind,
        session: &B::Session,
        deadline: Option<Instant>,
    ) -> Saved {
        let min_tokens = self.config.disk_min_tokens.max(1);
        let Some(disk) = self.disk.as_mut() else {
            return Saved::No;
        };
        let key = snapshot_key(tokens, images);
        let slack = (tokens.len() / 8).min(DISK_SLACK_TOKENS);
        if tokens.len() < min_tokens {
            return Saved::No;
        }
        if disk.touch_key(&key) || disk.covers(tokens, images, slack) {
            return Saved::Already;
        }
        // Asked before any work is done, on any rank. (Another rank's queue may still be full:
        // that costs the file.)
        if deadline.is_none() && !self.backend.can_write_now(session) {
            return Saved::Later;
        }
        let meta = encode_meta(kind, tokens, images);
        let t = Instant::now();
        let result = loop {
            match self.backend.save_session(session, &key, &meta) {
                // The queue drains in the background. Another rank may have queued its
                // part of this save already: the prune drops it.
                Err(BackendError::OutOfMemory(_)) if deadline.is_some_and(|d| Instant::now() < d) => {
                    if !self.prune_disk() {
                        return Saved::No;
                    }
                    thread::sleep(Duration::from_millis(20));
                }
                other => break other,
            }
        };
        match result {
            Ok(bytes) => {
                let Some(disk) = self.disk.as_mut() else {
                    return Saved::No;
                };
                let meta = SnapshotMeta {
                    kind,
                    tokens: tokens.to_vec(),
                    images: images.to_vec(),
                };
                if disk.insert(key, meta, bytes, false) {
                    self.note(&format!(
                        "disk cache: saved {} tokens ({:.0} MiB) in {:.0} ms",
                        tokens.len(),
                        bytes as f64 / MIB,
                        ms_since(t)
                    ));
                }
                if self.disk.as_ref().is_some_and(DiskIndex::needs_prune) {
                    self.prune_disk();
                }
                Saved::Written
            }
            Err(e) if e.is_fatal() => {
                self.poison(e.to_string());
                Saved::No
            }
            Err(e @ BackendError::Unsupported(_)) => {
                log_line(&format!("disk cache off: {e}"));
                self.disk = None;
                Saved::No
            }
            Err(e) => {
                self.note(&format!("disk cache: saving {} tokens skipped: {e}", tokens.len()));
                // Another rank may have queued its part of the save: the prune drops it.
                self.prune_disk();
                Saved::Failed
            }
        }
    }

    /// Deletes the files that left the index, and drops pending writes of keys that are
    /// not in it (without waiting for the others). Returns whether the disk tier is
    /// still on.
    fn prune_disk(&mut self) -> bool {
        let Some(keys) = self.disk.as_ref().map(DiskIndex::keys) else {
            return false;
        };
        match self.backend.prune_snapshots(&keys) {
            Ok(()) => {
                if let Some(disk) = self.disk.as_mut() {
                    disk.pruned();
                }
                true
            }
            Err(e) if e.is_fatal() => {
                self.poison(e.to_string());
                false
            }
            Err(e) => {
                log_line(&format!("disk cache off: {e}"));
                self.disk = None;
                false
            }
        }
    }

    /// Loads the snapshot file of `hit` into a clean session. Returns None if that
    /// fails other than fatally; a file that is missing or damaged leaves the index.
    fn load_from_disk(
        &mut self,
        hit: DiskHit,
        id: &str,
        trace: &mut Trace,
    ) -> Result<Option<B::Session>, BackendError> {
        let Some(disk) = self.disk.as_mut() else {
            return Ok(None);
        };
        let (key, meta) = (disk.key(hit), disk.meta(hit));
        // Making space may write a state, which must not push this file out.
        disk.touch_key(&key);
        self.make_space(0, self.backend.state_bytes(hit.tokens))?;
        let mut session = self.new_session()?;
        let t = Instant::now();
        let result = loop {
            match self.backend.load_session(&mut session, &key, &meta) {
                // Growing the session's KV cache needs memory: free a saved state.
                Err(BackendError::OutOfMemory(_)) if self.free_memory() => {}
                other => break other,
            }
        };
        trace.disk_ms += ms_since(t);
        // Freeing memory may have spilled a state and changed the index.
        let hit = self.disk.as_ref().and_then(|d| d.find(&key));
        match result {
            Ok(()) => {
                if let (Some(disk), Some(hit)) = (self.disk.as_mut(), hit) {
                    if hit.kind == EntryKind::Generation {
                        // Superseded by this request's own end state, like in memory.
                        disk.remove(hit);
                    } else {
                        disk.touch(hit);
                        self.backend.touch_snapshot(&key);
                    }
                }
                Ok(Some(session))
            }
            Err(e) if e.is_fatal() => Err(e),
            Err(e) => {
                self.note(&format!("{id} loading a saved state from disk failed: {e}"));
                if let (BackendError::NotFound(_), Some(disk), Some(hit)) = (&e, self.disk.as_mut(), hit) {
                    disk.remove(hit);
                }
                // The failed load left the session empty.
                self.recycle(vec![session]);
                Ok(None)
            }
        }
    }

    /// A line for the request log, if it is enabled.
    fn note(&self, message: &str) {
        if self.config.log_requests {
            log_line(message);
        }
    }

    /// Creates the spare session while no request waits, so that the next cold
    /// prompt does not pay for a new session (creating one captures the HIP
    /// graphs, about 0.1 s). Never frees saved states for it.
    fn prepare_spare(&mut self) {
        let waiting = self.shared.queued.load(Ordering::Relaxed) > 0;
        // A state waiting to be written to disk becomes the spare once it is written.
        if self.spare.is_some()
            || !self.pending.is_empty()
            || waiting
            || self.shortage(0, self.backend.state_bytes(0)).1 > 0
            || self.shared.stopping()
            || self.shared.failure().is_some()
        {
            return;
        }
        match panic::catch_unwind(AssertUnwindSafe(|| self.backend.create_session())) {
            Ok(Ok(session)) => self.spare = Some(session),
            Ok(Err(e)) if e.is_fatal() => self.poison(e.to_string()),
            Ok(Err(e)) => self.note(&format!("no spare session: {e}")),
            Err(payload) => self.poison(format!("engine thread panicked: {}", panic_message(&*payload))),
        }
    }

    /// A clean session: the spare (reset) or a new one.
    fn new_session(&mut self) -> Result<B::Session, BackendError> {
        if let Some(mut s) = self.spare.take() {
            match self.backend.reset_session(&mut s) {
                Ok(()) => return Ok(s),
                Err(e) if e.is_fatal() => return Err(e),
                Err(_) => drop(s),
            }
        }
        loop {
            match self.backend.create_session() {
                Err(BackendError::OutOfMemory(m)) => {
                    if !self.free_memory() {
                        return Err(BackendError::OutOfMemory(m));
                    }
                }
                other => return other,
            }
        }
    }

    /// Memory of the states kept for reuse: the cache and those waiting for the disk.
    fn saved_bytes(&self) -> u64 {
        let waiting = self.pending.iter().map(|e| &e.session);
        self.cache.sessions().chain(waiting).map(|s| self.backend.session_bytes(s)).sum()
    }

    /// How many bytes too many there would be with `copies` more bytes of saved states and
    /// `live` more bytes of running sessions: over the cache's budget, and into the memory
    /// left free for the rest of the machine. Files being written give theirs back soon.
    fn shortage(&self, copies: u64, live: u64) -> (u64, u64) {
        let budget = self
            .config
            .prefix_cache_bytes
            .map_or(0, |max| (self.saved_bytes() + copies).saturating_sub(max));
        let reserve = self.config.memory_reserve;
        let memory = match self.backend.memory_available() {
            Some(free) if reserve > 0 => {
                (reserve + copies + live).saturating_sub(free + self.backend.pending_write_bytes())
            }
            _ => 0,
        };
        (budget, memory)
    }

    /// Makes space for `copies` bytes of new saved states and `live` bytes of a running
    /// session: least recently used states leave memory (for the disk tier, if there is one)
    /// until the cache's budget and the memory reserve hold. The most recently used state
    /// stays: it is what the running conversation continues from.
    ///
    /// A write copies the state in host memory first, which holds up the running requests: one
    /// per call, and the next steps go on (see [`Self::trim`]). Only with half the reserve
    /// gone do states go at once, unwritten.
    ///
    /// Returns false if the copies should not be made: they are optional, and no state is lost
    /// for them that could be written later. An error means the engine failed.
    fn make_space(&mut self, copies: u64, live: u64) -> Result<bool, BackendError> {
        self.memory_checked = Instant::now();
        let (budget, mut memory) = self.shortage(copies, live);
        if memory > 0 {
            self.spare = None;
            self.backend.release_unused();
            memory = self.shortage(copies, live).1;
        }
        let mut excess = budget.max(memory);
        if copies > 0 && excess > 0 {
            let newest = self.cache.newest().map_or(0, |s| self.backend.session_bytes(s));
            if self.saved_bytes() - newest < excess {
                return Ok(false);
            }
        }
        let urgent = self.shortage(0, 0).1 > self.config.memory_reserve / 2;
        let mut written = false;
        while excess > 0 {
            let waited = !self.pending.is_empty();
            let Some(e) = self.pending.pop_front().or_else(|| self.cache.evict_lru_but_newest()) else {
                break;
            };
            let bytes = self.backend.session_bytes(&e.session);
            let room = self.room_to_write(bytes);
            let saved = if self.disk.is_none() || written {
                Saved::No
            } else if room {
                self.write_out(&e)
            } else {
                Saved::Later
            };
            if let Some(m) = self.shared.failure() {
                return Err(BackendError::Fatal(m));
            }
            // It stays for now, unless memory is needed at once (or a write has none to spare,
            // and no other write is about to give some back).
            let wait = room || copies > 0 || self.backend.pending_write_bytes() > 0;
            if saved == Saved::Later && !urgent && wait {
                if waited {
                    self.pending.push_front(e);
                } else {
                    self.cache.restore(e);
                }
                return Ok(copies == 0);
            }
            self.note_left(&e, bytes, saved);
            drop(e);
            // An unknown size: one state at a time.
            excess = if bytes == 0 { 0 } else { excess.saturating_sub(bytes) };
            if saved == Saved::Written {
                if !urgent {
                    break;
                }
                written = true;
            }
        }
        Ok(true)
    }

    /// Whether a write may copy a state of `bytes` now: with at least that much, and half the
    /// reserve, still free after it.
    fn room_to_write(&self, bytes: u64) -> bool {
        let floor = bytes.max(self.config.memory_reserve / 2);
        self.backend.memory_available().is_none_or(|free| free >= bytes + floor)
    }

    fn note_left(&self, e: &Evicted<B::Session>, bytes: u64, saved: Saved) {
        let lost = self.disk.is_some() && matches!(saved, Saved::No | Saved::Failed | Saved::Later);
        self.note(&format!(
            "prefix cache: {} tokens ({:.2} GiB) left memory{}",
            e.tokens.len(),
            bytes as f64 / GIB,
            if lost { ", not on disk" } else { "" }
        ));
    }

    /// [`Self::make_space`] for what is there already, now and then between two steps.
    fn trim(&mut self) {
        if self.memory_checked.elapsed() >= MEMORY_CHECK_BUSY && !(self.cache.is_empty() && self.pending.is_empty()) {
            // A failure ends the running requests with the engine.
            let _ = self.make_space(0, 0);
        }
    }

    /// With a disk tier and no job waiting, moves one state to disk if the next request, which
    /// saves about two more like the newest, would have to do it first. The state stays in
    /// memory (and usable) until its write is queued. One write at a time: each holds a copy of
    /// its state, and another rank's disk may be slower. Returns whether to go on.
    fn make_headroom(&mut self) -> bool {
        let waiting = self.shared.queued.load(Ordering::Acquire) > 0;
        if self.disk.is_none() || !self.pending.is_empty() || waiting || self.shared.stopping() {
            return false;
        }
        if self.headroom_paused || self.backend.pending_write_bytes() > 0 {
            return false;
        }
        let newest = self.cache.newest().map_or(0, |s| self.backend.session_bytes(s));
        let (budget, memory) = self.shortage(2 * newest, 0);
        if budget.max(memory) == 0 {
            return false;
        }
        let Some(e) = self.cache.evict_lru_but_newest() else {
            return false;
        };
        let bytes = self.backend.session_bytes(&e.session);
        let saved = if self.room_to_write(bytes) { self.write_out(&e) } else { Saved::Later };
        if self.shared.failure().is_some() {
            return false;
        }
        if matches!(saved, Saved::Later | Saved::Failed) {
            // Each failed save is work for nothing: the next one after another request.
            self.headroom_paused = saved == Saved::Failed;
            self.cache.restore(e);
            return false;
        }
        self.note_left(&e, bytes, saved);
        true
    }

    /// Frees one saved session (the spare, else a state waiting to be written to disk,
    /// else the least recently used cache entry) without writing it: that would need a
    /// host copy, and host and device memory are the same memory on these machines.
    /// Returns false if there was none.
    fn free_memory(&mut self) -> bool {
        if self.spare.take().is_some() {
            return true;
        }
        if let Some(e) = self.pending.pop_front() {
            drop(e.session);
            self.note("out of memory: dropped a state before writing it to disk");
            return true;
        }
        match self.cache.evict_lru() {
            Some(e) => {
                drop(e.session);
                self.note("out of memory: dropped a saved state");
                true
            }
            None => false,
        }
    }

    /// Forks `session`, freeing saved sessions while memory runs out.
    fn fork(&mut self, session: &B::Session) -> Result<B::Session, BackendError> {
        loop {
            let t = Instant::now();
            match self.backend.fork_session(session) {
                Ok(copy) => {
                    self.costs.observe_fork(t.elapsed());
                    return Ok(copy);
                }
                Err(BackendError::OutOfMemory(m)) => {
                    if !self.free_memory() {
                        return Err(BackendError::OutOfMemory(m));
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Keeps released sessions around as the spare, frees the rest.
    fn recycle(&mut self, sessions: Vec<B::Session>) {
        for s in sessions {
            if self.spare.is_none() && self.backend.session_bytes(&s) <= SPARE_MAX_BYTES {
                self.spare = Some(s);
            }
        }
    }

    /// Queues states that left the cache to be written to disk while no job runs (where
    /// worth it), and recycles the others.
    fn retire(&mut self, evicted: Vec<Evicted<B::Session>>) {
        let mut sessions = Vec::with_capacity(evicted.len());
        for e in evicted {
            if e.keep && self.disk.is_some() && e.tokens.len() >= self.config.disk_min_tokens {
                self.pending.push_back(e);
            } else {
                sessions.push(e.session);
            }
        }
        while self.pending.len() > MAX_PENDING_SPILLS {
            if let Some(e) = self.pending.pop_front() {
                self.note(&format!("disk cache: {} tokens dropped, too many states wait", e.tokens.len()));
                sessions.push(e.session);
            }
        }
        self.recycle(sessions);
    }

    /// Reserves memory for the rest of a prompt that prefills in several slices, so
    /// that the session does not grow (and copy itself) slice by slice. Without the
    /// memory the slices still grow it as far as it goes.
    fn reserve(&mut self, session: &mut B::Session, n_tokens: usize) -> Result<(), BackendError> {
        loop {
            match self.backend.reserve(session, n_tokens) {
                Err(BackendError::OutOfMemory(_)) if self.free_memory() => {}
                Err(BackendError::OutOfMemory(_)) => return Ok(()),
                other => return other,
            }
        }
    }

    fn prefill(
        &mut self,
        session: &mut B::Session,
        prompt: &[u32],
        images: &[PreparedImage],
        range: std::ops::Range<usize>,
        cancel: &AtomicU8,
        trace: &mut Trace,
    ) -> Result<(), BackendError> {
        let start = range.start;
        let end = range.end;
        let tokens = &prompt[start..end];
        let mut slice_imgs = Vec::new();
        for im in images {
            let im_end = im.token_offset.checked_add(im.token_span).ok_or_else(|| {
                BackendError::InvalidArgument("image token span overflows".into())
            })?;
            if im_end <= start || im.token_offset >= end {
                continue;
            }
            if im.token_offset < start || im_end > end {
                return Err(BackendError::InvalidArgument(format!(
                    "image token span {}..{} straddles prefill slice {start}..{end}",
                    im.token_offset, im_end
                )));
            }
            slice_imgs.push(im.shifted(start));
        }
        let t = Instant::now();
        loop {
            let result = if slice_imgs.is_empty() {
                self.backend.prefill(session, tokens, cancel)
            } else {
                self.backend.prefill_multimodal(session, tokens, &slice_imgs, cancel)
            };
            match result {
                // The engine grows the session's KV cache (and allocates image buffers)
                // before a prefill changes anything: free a saved state and try again.
                Err(BackendError::OutOfMemory(_)) if self.free_memory() => {}
                other => {
                    other?;
                    break;
                }
            }
        }
        self.costs.observe_prefill(tokens.len(), t.elapsed());
        trace.prefill_ms += ms_since(t);
        Ok(())
    }

    /// Saves a copy of `session` (history `(tokens, images)`). Failing to copy only costs
    /// the snapshot, unless the engine itself failed.
    fn snapshot(
        &mut self,
        session: &B::Session,
        tokens: &[u32],
        images: &[ImageKey],
        trace: &mut Trace,
    ) -> Result<(), BackendError> {
        if !self.cache.is_enabled() || self.cache.covers(tokens, images) {
            return Ok(());
        }
        if !self.make_space(self.backend.state_bytes(tokens.len()), 0)? {
            self.note(&format!("snapshot at {} tokens skipped: no memory to spare", tokens.len()));
            return Ok(());
        }
        // Evict first, so the copy never needs memory for one entry too many.
        let evicted = self.cache.make_room();
        self.retire(evicted);
        let t = Instant::now();
        let copy = self.fork(session);
        trace.fork_ms += ms_since(t);
        match copy {
            Ok(copy) => {
                trace.snapshots += 1;
                let evicted = self
                    .cache
                    .insert(tokens.to_vec(), images.to_vec(), copy, EntryKind::Snapshot);
                self.retire(evicted);
                Ok(())
            }
            Err(e) if e.is_fatal() => Err(e),
            Err(e) => {
                self.note(&format!("snapshot at {} tokens skipped: {e}", tokens.len()));
                Ok(())
            }
        }
    }

    /// Arms one prefix fork per point (absolute prompt lengths past `cached`) for the next
    /// prefill of `session`. `None`: split the prefill instead (backend cannot, or no memory).
    fn arm_prefix_forks(
        &mut self,
        session: &mut B::Session,
        cached: usize,
        points: &[usize],
        trace: &mut Trace,
    ) -> Result<Option<Vec<B::Session>>, BackendError> {
        let at: Vec<u32> = match points.iter().map(|&b| u32::try_from(b - cached)).collect() {
            Ok(at) => at,
            Err(_) => return Ok(None),
        };
        let evicted = self.cache.make_room_for(points.len());
        self.retire(evicted);
        let t = Instant::now();
        let armed = self.backend.arm_prefix_forks(session, &at);
        trace.fork_ms += ms_since(t);
        match armed {
            Ok(forks) => Ok(forks),
            Err(e) if e.is_fatal() => Err(e),
            Err(e) => {
                self.note(&format!("prefix forks skipped, splitting the prefill: {e}"));
                Ok(None)
            }
        }
    }

    /// Caches a prefix fork the prefill just filled (see [`Self::arm_prefix_forks`]).
    /// Returns whether it was filled (and cached).
    fn keep_prefix_fork(&mut self, fork: B::Session, tokens: &[u32], images: Vec<ImageKey>, trace: &mut Trace) -> bool {
        if !self.backend.session_ready(&fork) {
            self.note(&format!("prefix fork at {} tokens was not filled", tokens.len()));
            return false;
        }
        trace.snapshots += 1;
        let evicted = self.cache.insert(tokens.to_vec(), images, fork, EntryKind::Snapshot);
        self.retire(evicted);
        true
    }

    /// Whether reusing `hit` beats recomputing it. Taking a generation end state
    /// costs nothing. Forking a snapshot costs about as much as creating a session,
    /// so it pays off unless a spare session is at hand and the snapshot covers
    /// fewer tokens than the GPU prefills in the time of a fork.
    fn worth_reusing(&self, hit: CacheHit) -> bool {
        hit.kind == EntryKind::Generation || self.spare.is_none() || hit.tokens >= self.costs.min_reuse_tokens()
    }

    /// Takes a job in: checks it, finds the longest saved state its prompt extends and
    /// plans its snapshots. The work itself happens in steps.
    fn start(&mut self, job: Job) -> Result<Active<B::Session>, StartError> {
        let start = Instant::now();
        if job.cancel.load(Ordering::Relaxed) != 0 {
            return Err(StartError::Abort(Abort::Cancelled));
        }
        let abort = |e: BackendError| StartError::Abort(Abort::Backend(e));
        job.request.sampling.validate().map_err(|m| abort(BackendError::InvalidArgument(m)))?;
        let max_context = self.max_context;
        if job.request.prompt.is_empty() || job.request.prompt.len() >= max_context {
            return Err(abort(BackendError::ContextFull(format!(
                "prompt has {} tokens, the context holds {max_context}",
                job.request.prompt.len()
            ))));
        }
        validate_images(&job.request).map_err(abort)?;

        let mut trace = Trace {
            reuse: "none",
            queued_ms: ms_since(job.submitted),
            start: Some(start),
            ..Trace::default()
        };
        // Realigning rewrites the prompt: a job that has to wait for memory goes back
        // to the queue as it came.
        let mut req = job.request.clone();
        let (session, cached) = match self.acquire(&mut req, &mut trace) {
            Ok(found) => found,
            Err(BackendError::OutOfMemory(_)) if !self.active.is_empty() => return Err(StartError::Retry(Box::new(job))),
            Err(e) => return Err(StartError::Abort(e.into())),
        };
        let image_keys: Vec<ImageKey> = req.images.iter().map(PreparedImage::key).collect();

        // A request saves up to four states (block snapshots on the coarse and the fine
        // grid, prompt end, generation end); with fewer slots its own later saves would
        // evict the earlier ones.
        let slots = self.cache.capacity();
        let min_snapshot = self.costs.min_snapshot_tokens(self.config.snapshot_min_tokens);
        let mut points: Vec<usize> = Vec::with_capacity(2);
        if slots >= 3 {
            points.extend(snapshot_point_safe(
                cached,
                req.prompt.len(),
                self.config.snapshot_block,
                min_snapshot,
                &image_keys,
            ));
        }
        let (block, fine) = (self.config.snapshot_block, self.config.snapshot_fine_block);
        if slots >= 4 && fine > 0 && fine < block {
            // Worth a slot and a fork only if it saves a follow-up a few hundred tokens.
            let from = points.last().copied().unwrap_or(cached);
            let gain = min_snapshot.max(fine.saturating_mul(2));
            points.extend(snapshot_point_safe(from, req.prompt.len(), fine, gain, &image_keys));
        }
        if self.cache.is_enabled() {
            points.retain(|&b| !self.cache.covers(&req.prompt[..b], &keys_before(&image_keys, b)));
        }
        Ok(Active {
            req,
            events: job.events,
            cancel: job.cancel,
            session,
            image_keys,
            cached,
            trace,
            vtime: self.vclock,
            stalled: false,
            seq: job.seq,
            phase: Phase::Prefill(PrefillState {
                pos: cached,
                points: points.into(),
                saved: cached,
                min_snapshot,
                reserved: false,
                split: false,
            }),
        })
    }

    /// The session a request starts from: the longest saved state (in memory or on
    /// disk) that its prompt extends, or a clean one. Its random state does not matter:
    /// the first decode step reseeds with the request's seed.
    fn acquire(&mut self, req: &mut GenerationRequest, trace: &mut Trace) -> Result<(B::Session, usize), BackendError> {
        let max_context = self.max_context;
        let mut image_keys: Vec<ImageKey> = req.images.iter().map(PreparedImage::key).collect();
        let mut hit = self.cache.lookup(&req.prompt, &image_keys);
        let mut disk_hit = self.disk.as_ref().and_then(|d| d.lookup(&req.prompt, &image_keys));
        let covered = hit.map_or(0, |h| h.tokens).max(disk_hit.map_or(0, |h| h.tokens));
        if self.realign(req, &image_keys, covered, max_context, trace) {
            image_keys = req.images.iter().map(PreparedImage::key).collect();
            hit = self.cache.lookup(&req.prompt, &image_keys);
            disk_hit = self.disk.as_ref().and_then(|d| d.lookup(&req.prompt, &image_keys));
        }
        let hit = hit.filter(|h| self.worth_reusing(*h));
        // A snapshot file serves the prompt if it is long enough to be worth a load and
        // memory has nothing usable, or clearly less.
        let min_disk = self.config.disk_min_tokens.max(1);
        let disk_hit = disk_hit.filter(|d| {
            d.tokens >= min_disk && hit.is_none_or(|h| d.tokens >= h.tokens + DISK_MIN_GAIN.min(d.tokens / 4).max(1))
        });
        let loaded = match disk_hit {
            Some(d) => self.load_from_disk(d, &req.id, trace)?.map(|s| (s, d.tokens)),
            None => None,
        };
        // Loading may have freed memory, which changes the memory cache.
        let hit = if loaded.is_some() {
            None
        } else if disk_hit.is_some() {
            self.cache.lookup(&req.prompt, &image_keys).filter(|h| self.worth_reusing(*h))
        } else {
            hit
        };
        Ok(match (loaded, hit) {
            (Some(loaded), _) => {
                trace.reuse = "disk";
                loaded
            }
            // A generation end state is superseded by this request's own end state.
            (None, Some(hit)) if hit.kind == EntryKind::Generation => {
                trace.reuse = "take";
                (self.cache.take(hit), hit.tokens)
            }
            (None, Some(hit)) => {
                // The most recently used state stays when others make space for the copy.
                self.cache.touch(hit);
                self.make_space(0, self.backend.state_bytes(hit.tokens))?;
                let Some(hit) = self.cache.lookup(&req.prompt, &image_keys) else {
                    return Ok((self.new_session()?, 0));
                };
                let t = Instant::now();
                let copy = self.backend.fork_session(self.cache.session(hit));
                trace.fork_ms += ms_since(t);
                match copy {
                    Ok(session) => {
                        self.costs.observe_fork(t.elapsed());
                        trace.reuse = "fork";
                        (session, hit.tokens)
                    }
                    Err(e) if e.is_fatal() => return Err(e),
                    // Out of memory or similar: recompute instead (a new session
                    // frees saved states if it must).
                    Err(e) => {
                        self.note(&format!("{} reusing {} cached tokens failed: {e}", req.id, hit.tokens));
                        (self.new_session()?, 0)
                    }
                }
            }
            (None, None) => (self.new_session()?, 0),
        })
    }

    /// Rewrites the prompt where it spells a saved state's text with other tokens
    /// (a reply the client sent back, tokenized anew, its tool arguments maybe serialized
    /// anew), if that state then covers more of the prompt than `hit`. Returns whether the
    /// prompt changed.
    fn realign(
        &self,
        req: &mut GenerationRequest,
        image_keys: &[ImageKey],
        covered: usize,
        max_context: usize,
        trace: &mut Trace,
    ) -> bool {
        let specials = self.tokenizer.specials();
        // Decoding is what realigning costs, on this thread: bound it per request (runs of
        // different text, two long documents, say, are decoded whole before they differ).
        let budget = Cell::new(REALIGN_DECODE_BUDGET);
        // On equal length a state in memory wins: it needs no load.
        let disk = self.disk.iter().flat_map(DiskIndex::histories).map(|(t, i, _)| (t, i, 0));
        let Some(r) = realign_on(
            self.cache.histories().chain(disk),
            &req.prompt,
            image_keys,
            covered,
            max_context,
            |t| match t {
                t if self.markers.args == Some(t) => TokenKind::ArgsMarker,
                t if specials.is_special(t) => TokenKind::Control,
                _ => TokenKind::Text,
            },
            |ids| {
                budget.set(budget.get().checked_sub(ids.len())?);
                self.tokenizer.decode(ids).ok()
            },
        ) else {
            return false;
        };
        let Some(offsets) = req
            .images
            .iter()
            .map(|im| r.map_span(im.token_offset, im.token_span))
            .collect::<Option<Vec<_>>>()
        else {
            return false;
        };
        for (im, offset) in req.images.iter_mut().zip(offsets) {
            im.token_offset = offset;
        }
        req.prompt = r.prompt;
        trace.realigned = r.runs;
        true
    }

    /// Saves the final state of a request for the next one, or recycles it.
    fn keep(&mut self, session: B::Session, outcome: Outcome, max_context: usize) {
        // Sampled states are fine to keep: the next request reseeds at its first
        // decode step. A state at the context end is useless.
        let usable = self.cache.is_enabled()
            && !outcome.context_full
            && outcome.history.len() < max_context
            && !self.cache.covers(&outcome.history, &outcome.images);
        if !usable {
            self.recycle(vec![session]);
            return;
        }
        // Cancelled before its first token, a request leaves the prompt-end state,
        // which other prompts can share.
        let kind = if outcome.generated == 0 {
            EntryKind::Snapshot
        } else {
            EntryKind::Generation
        };
        let evicted = self.cache.insert(outcome.history, outcome.images, session, kind);
        self.retire(evicted);
    }

    /// One action of a request: a prefill slice (with the snapshot that ends it, if
    /// any) or a decode step. Returns the outcome once the request ended.
    fn step(&mut self, a: &mut Active<B::Session>) -> Result<Option<Outcome>, Abort> {
        match a.phase {
            Phase::Prefill(_) => self.prefill_step(a),
            Phase::Decode(_) => self.decode_step(a),
        }
    }

    /// Prefills the next slice of the prompt: up to the next snapshot point and at most
    /// `prefill_slice` tokens, alone or not, so that the slices (and the results) do not
    /// depend on the load. Once the prompt is in, saves its end state and turns to
    /// decoding.
    fn prefill_step(&mut self, a: &mut Active<B::Session>) -> Result<Option<Outcome>, Abort> {
        let Active {
            req,
            events,
            cancel,
            session,
            image_keys,
            cached,
            trace,
            phase,
            ..
        } = a;
        let Phase::Prefill(p) = phase else {
            return Ok(None);
        };
        let len = req.prompt.len();
        if cancel.load(Ordering::Relaxed) != 0 {
            // Between two slices the session holds a clean part of the prompt.
            if p.pos == 0 {
                return Err(Abort::Cancelled);
            }
            return Ok(Some(Outcome {
                history: req.prompt[..p.pos].to_vec(),
                images: keys_before(image_keys, p.pos),
                generated: 0,
                completion_tokens: 0,
                context_full: false,
                cancelled: true,
            }));
        }
        if p.pos < len {
            if !p.reserved {
                p.reserved = true;
                if slice_limit(len - p.pos, self.prefill_slice) < len - p.pos {
                    self.make_space(0, self.backend.state_bytes(len))?;
                    self.reserve(session, len - p.pos)?;
                }
            }
            let slice = self.prefill_slice;
            // Snapshot points inside this slice become prefix forks of its one prefill
            // call where the backend can (a split prefill costs Flash ~17 % on a cold 6k
            // prompt); otherwise, and past the fork limit, the slice ends at the next one.
            let limit = slice_limit(len - p.pos, slice);
            let mut end = slice_end(p.pos, len, limit, &req.images);
            if let Some(&cut) = p.points.get(MAX_PREFIX_FORKS) {
                end = end.min(cut);
            }
            let mut inside: Vec<usize> = p.points.iter().copied().take_while(|&b| b < end).collect();
            // Not worth splitting the prefill for snapshots there is no memory for; the last
            // point serves the next turn of the conversation, so the earlier ones go first.
            while !inside.is_empty() && !self.make_space(inside.iter().map(|&b| self.backend.state_bytes(b)).sum(), 0)? {
                self.note(&format!("snapshot at {} tokens skipped: no memory to spare", inside[0]));
                inside.remove(0);
                p.points.pop_front();
            }
            let forks = if inside.is_empty() || p.split || !self.cache.is_enabled() {
                None
            } else {
                self.arm_prefix_forks(session, p.pos, &inside, trace)?
            };
            match forks.filter(|f| f.len() == inside.len()) {
                Some(forks) => {
                    self.prefill(session, &req.prompt, &req.images, p.pos..end, cancel, trace)?;
                    for (&b, fork) in inside.iter().zip(forks) {
                        p.points.pop_front();
                        if self.keep_prefix_fork(fork, &req.prompt[..b], keys_before(image_keys, b), trace) {
                            p.saved = b;
                        }
                    }
                }
                None => {
                    if !inside.is_empty() {
                        p.split = true;
                    }
                    let target = p.points.front().copied().unwrap_or(len);
                    end = slice_end(p.pos, target, slice_limit(target - p.pos, slice), &req.images);
                    self.prefill(session, &req.prompt, &req.images, p.pos..end, cancel, trace)?;
                }
            }
            p.pos = end;
            if p.points.front() == Some(&end) {
                p.points.pop_front();
                self.snapshot(session, &req.prompt[..end], &keys_before(image_keys, end), trace)?;
                p.saved = end;
            }
            if p.pos < len {
                return Ok(None);
            }
        }
        if self.cache.capacity() >= 2 && len - p.saved >= p.min_snapshot {
            self.snapshot(session, &req.prompt, image_keys, trace)?;
        }
        let _ = events.send(EngineEvent::Prefilled {
            prompt_tokens: len,
            cached_tokens: *cached,
            prefill_ms: trace.prefill_ms,
        });
        *phase = Phase::Decode(Box::new(DecodeState {
            parser: OutputParser::new(Arc::clone(&self.tokenizer), self.markers),
            stop: StopMatcher::new(req.stop.iter().cloned()),
            generated: Vec::new(),
            completion_tokens: 0,
            finish: None,
            stopped_by_sequence: false,
            reached_eos: false,
            context_full: false,
            buf: vec![0u32; self.max_tokens_per_step],
            parsed: Vec::new(),
            max_tokens: req.max_tokens.max(1),
            drafts_proposed: 0,
            drafts_accepted: 0,
            reseed: true,
            decode_ms: 0.0,
        }));
        Ok(None)
    }

    /// One decode step: streams what it produced and ends the request at a stop
    /// condition or a cancel.
    fn decode_step(&mut self, a: &mut Active<B::Session>) -> Result<Option<Outcome>, Abort> {
        let Active {
            req,
            events,
            cancel,
            session,
            image_keys,
            cached,
            trace,
            phase,
            ..
        } = a;
        let Phase::Decode(d) = phase else {
            return Ok(None);
        };
        let send = |ev: EngineEvent| {
            let _ = events.send(ev);
        };
        let budget = d.max_tokens - d.completion_tokens;
        let room = self.max_context.saturating_sub(req.prompt.len() + d.generated.len());
        let max_out = d.buf.len().min(budget).min(room.max(1));
        let t = Instant::now();
        let step = self.backend.decode(
            session,
            &req.sampling,
            StepOptions {
                reseed: d.reseed,
                stop_tokens: &req.eos,
            },
            &mut d.buf[..max_out],
            cancel,
        );
        d.decode_ms += ms_since(t);
        let n = match step {
            Ok(DecodeStep {
                tokens,
                drafts_proposed: p,
                drafts_accepted: acc,
            }) => {
                d.reseed = false;
                if trace.first_token_ms.is_none() {
                    trace.first_token_ms = trace.start.map(ms_since);
                }
                d.drafts_proposed += u64::from(p);
                d.drafts_accepted += u64::from(acc);
                self.costs.observe_decode(tokens, t.elapsed());
                tokens.min(max_out)
            }
            Err(BackendError::ContextFull(_)) => {
                d.context_full = true;
                d.finish = Some(FinishReason::Length);
                0
            }
            // A step grows the session's KV cache before it changes anything: free a
            // saved state and take the step again.
            Err(BackendError::OutOfMemory(_)) if self.free_memory() => return Ok(None),
            // The engine checks the flag before a step changes anything, so the
            // session holds exactly the prompt plus what was generated.
            Err(BackendError::Cancelled) => return Ok(Some(Self::decode_outcome(req, image_keys, d, true))),
            Err(e) => return Err(e.into()),
        };
        if n == 0 && d.finish.is_none() {
            return Err(Abort::Backend(BackendError::Fatal(
                "decode step returned no tokens".into(),
            )));
        }
        for &token in &d.buf[..n] {
            // Tokens past the end still entered the session, so they belong to its
            // history even though the client never sees them.
            d.generated.push(token);
            if d.finish.is_some() {
                continue;
            }
            d.completion_tokens += 1;
            if req.eos.contains(&token) {
                d.reached_eos = true;
                d.finish = Some(FinishReason::Stop);
                continue;
            }
            d.parser.push(token, &mut d.parsed);
            if route(&mut d.parsed, &mut d.stop, &send) {
                d.stopped_by_sequence = true;
                d.finish = Some(FinishReason::Stop);
                continue;
            }
            if d.completion_tokens >= d.max_tokens {
                d.finish = Some(FinishReason::Length);
            }
        }
        let Some(finish) = d.finish else {
            return Ok(None);
        };
        if !d.stopped_by_sequence {
            d.parser.finish(&mut d.parsed);
            if !route(&mut d.parsed, &mut d.stop, &send) {
                let rest = d.stop.flush();
                if !rest.is_empty() {
                    send(EngineEvent::Output(OutputEvent::Content(rest)));
                }
            }
        }
        let mut reason = finish;
        // Decided after `finish`, which may still complete a dangling call.
        if d.reached_eos && d.parser.tool_calls() > 0 {
            reason = FinishReason::ToolCalls;
        }
        let usage = Usage {
            prompt_tokens: req.prompt.len(),
            cached_tokens: *cached,
            completion_tokens: d.completion_tokens,
            prefill_ms: trace.prefill_ms,
            fork_ms: trace.fork_ms,
            decode_ms: d.decode_ms,
            drafts_proposed: d.drafts_proposed,
            drafts_accepted: d.drafts_accepted,
        };
        if self.config.log_requests {
            log_line(&describe(&req.id, &usage, reason, trace));
        }
        send(EngineEvent::Finished { reason, usage });
        Ok(Some(Self::decode_outcome(req, image_keys, d, false)))
    }

    /// What a request that decoded leaves behind.
    fn decode_outcome(req: &GenerationRequest, image_keys: &[ImageKey], d: &DecodeState, cancelled: bool) -> Outcome {
        let mut history = req.prompt.clone();
        history.extend_from_slice(&d.generated);
        Outcome {
            history,
            images: image_keys.to_vec(),
            generated: d.generated.len(),
            completion_tokens: d.completion_tokens,
            context_full: d.context_full && !cancelled,
            cancelled,
        }
    }
}

/// Checks the images of a request against its prompt: sizes, byte lengths, spans in
/// order and inside the prompt.
fn validate_images(req: &GenerationRequest) -> Result<(), BackendError> {
    let mut prev_img_end = 0usize;
    for (idx, img) in req.images.iter().enumerate() {
        if img.width == 0 || img.height == 0 || img.token_span == 0 {
            return Err(BackendError::InvalidArgument(format!(
                "image[{idx}] has zero dimensions or token span"
            )));
        }
        let expected_bytes = (img.width as u64)
            .checked_mul(img.height as u64)
            .and_then(|px| px.checked_mul(3))
            .and_then(|b| usize::try_from(b).ok());
        if expected_bytes != Some(img.rgb_bytes.len()) {
            return Err(BackendError::InvalidArgument(format!(
                "image[{idx}] RGB byte length does not match {}x{}",
                img.width, img.height
            )));
        }
        let Some(end) = img.token_offset.checked_add(img.token_span) else {
            return Err(BackendError::InvalidArgument(format!(
                "image[{idx}] token span overflows"
            )));
        };
        if end > req.prompt.len() {
            return Err(BackendError::InvalidArgument(format!(
                "image[{idx}] token span {}..{end} exceeds prompt length {}",
                img.token_offset,
                req.prompt.len()
            )));
        }
        if img.token_offset < prev_img_end {
            return Err(BackendError::InvalidArgument(format!(
                "image[{idx}] overlaps or is out of order with preceding image"
            )));
        }
        prev_img_end = end;
    }
    Ok(())
}

/// What a request leaves behind.
struct Outcome {
    /// Everything the session has seen, including tokens past a stop.
    history: Vec<u32>,
    /// Images belonging to the prompt portion of `history`.
    images: Vec<ImageKey>,
    /// Tokens produced by decode steps (part of `history`).
    generated: usize,
    /// Tokens the client got (no stop token, nothing past a stop).
    completion_tokens: usize,
    context_full: bool,
    /// The request was cancelled (or the engine stopped) before it finished.
    cancelled: bool,
}

/// Sends parsed events, passing content through the stop matcher. Text held back
/// by the matcher is released before any non-content event. Returns true once a
/// stop sequence matched; the remaining events are dropped.
fn route(
    parsed: &mut Vec<OutputEvent>,
    stop: &mut StopMatcher,
    send: &impl Fn(EngineEvent),
) -> bool {
    for ev in parsed.drain(..) {
        match ev {
            OutputEvent::Content(text) => {
                let (out, matched) = stop.push(&text);
                if !out.is_empty() {
                    send(EngineEvent::Output(OutputEvent::Content(out)));
                }
                if matched {
                    return true;
                }
            }
            other => {
                let held = stop.flush();
                if !held.is_empty() {
                    send(EngineEvent::Output(OutputEvent::Content(held)));
                }
                send(EngineEvent::Output(other));
            }
        }
    }
    false
}

/// Writes one timestamped line to stderr. Never panics: a closed or broken stderr
/// (e.g. a terminal that went away) must not take the engine thread down.
pub fn log_line(message: &str) {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let _ = writeln!(
        std::io::stderr().lock(),
        "[{}] {message}",
        strftime_utc(now, "%Y-%m-%d %H:%M:%S")
    );
}

fn rate(tokens: usize, ms: f64) -> f64 {
    if ms > 0.0 {
        tokens as f64 * 1e3 / ms
    } else {
        0.0
    }
}

/// One log line per finished request.
fn describe(id: &str, u: &Usage, reason: FinishReason, trace: &Trace) -> String {
    let fresh = u.prompt_tokens - u.cached_tokens.min(u.prompt_tokens);
    let mut line = format!(
        "{id} prompt={} cached={} out={} prefill={:.0}ms ({:.0} tok/s) decode={:.2}s ({:.1} tok/s) finish={}",
        u.prompt_tokens,
        u.cached_tokens,
        u.completion_tokens,
        u.prefill_ms,
        rate(fresh, u.prefill_ms),
        u.decode_ms / 1e3,
        rate(u.completion_tokens, u.decode_ms),
        reason.as_str(),
    );
    if u.drafts_proposed > 0 {
        line.push_str(&format!(
            " drafts={}/{} ({:.0}%)",
            u.drafts_accepted,
            u.drafts_proposed,
            100.0 * u.drafts_accepted as f64 / u.drafts_proposed as f64
        ));
    }
    line.push_str(&format!(" cache={}", trace.reuse));
    if trace.disk_ms > 0.0 {
        line.push_str(&format!(" disk={:.0}ms", trace.disk_ms));
    }
    if trace.realigned > 0 {
        line.push_str(&format!(" realigned={}", trace.realigned));
    }
    if trace.snapshots > 0 || u.fork_ms > 0.0 {
        line.push_str(&format!(" snapshots={} fork={:.0}ms", trace.snapshots, u.fork_ms));
    }
    // Server-side time to the first token (the client adds HTTP, template and tokenizer
    // time), and any wait behind another request.
    if let Some(ms) = trace.first_token_ms {
        line.push_str(&format!(" ttft={ms:.0}ms"));
    }
    if trace.queued_ms >= 1.0 {
        line.push_str(&format!(" queued={:.0}ms", trace.queued_ms));
    }
    line
}
