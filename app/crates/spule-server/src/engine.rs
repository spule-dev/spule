// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

//! The engine thread: owns the backend, runs one generation at a time and keeps
//! the prefix cache.
//!
//! The GPU engine decodes a single sequence at a time, so requests queue up in a
//! bounded channel and a dedicated thread works through them. Each job streams
//! events back to the HTTP handler. Dropping the job handle (e.g. when the client
//! disconnects) raises the cancel flag, which the backend polls during prefill and
//! decode.
//!
//! The thread never takes the server down silently: a panic marks the engine as
//! failed (health checks report it), and running out of memory for a saved state
//! costs that state, not the request.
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
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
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

const MIB: f64 = 1024.0 * 1024.0;
const GIB: f64 = 1024.0 * MIB;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineConfig {
    /// Saved session states kept for prefix reuse (0 disables the cache).
    pub prefix_cache_slots: usize,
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
    /// Requests that may wait while one is running.
    pub queue_capacity: usize,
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
            snapshot_block: 4096,
            snapshot_fine_block: 256,
            snapshot_min_tokens: 128,
            queue_capacity: 16,
            log_requests: false,
            disk_cache_bytes: 0,
            disk_min_tokens: 256,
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
    /// The engine failed and needs a restart.
    Fatal,
}

#[derive(Debug, Clone, PartialEq)]
pub enum EngineEvent {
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
    pub queued: usize,
    pub completed: u64,
    pub cache_entries: usize,
    /// Saved states in snapshot files (the disk tier).
    pub disk_entries: usize,
    /// States that left memory and wait for a quiet moment to be written to disk.
    pub disk_pending: usize,
    /// Measured cost of forking a session, in milliseconds.
    pub fork_ms: Option<f64>,
    /// Measured prefill speed, in tokens per second.
    pub prefill_tokens_per_s: Option<f64>,
}

#[derive(Default)]
struct Shared {
    info: OnceLock<ModelInfo>,
    failure: Mutex<Option<String>>,
    busy: AtomicBool,
    queued: AtomicUsize,
    queue_capacity: usize,
    completed: AtomicU64,
    cache_entries: AtomicUsize,
    disk_entries: AtomicUsize,
    disk_pending: AtomicUsize,
    costs: Mutex<CostModel>,
    stopping: AtomicBool,
    /// Cancel flag of the running job, so a shutdown can stop it.
    active: Mutex<Option<Arc<AtomicU8>>>,
    /// Set once the engine thread has ended (and freed the GPU engine).
    exited: Mutex<bool>,
    exited_cv: Condvar,
}

/// Running estimates of what a fork and a prefilled token cost, so the engine only
/// forks when that is cheaper than recomputing.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct CostModel {
    fork_ms: Option<f64>,
    prefill_tokens_per_ms: Option<f64>,
}

impl CostModel {
    /// Prefill speed assumed until one is measured (tokens per millisecond).
    const DEFAULT_RATE: f64 = 2.0;
    /// Smallest prefill that gives a usable speed sample.
    const MIN_RATE_SAMPLE: usize = 256;
    const SMOOTHING: f64 = 0.3;

    fn smooth(old: Option<f64>, sample: f64) -> f64 {
        match old {
            Some(v) => v + Self::SMOOTHING * (sample - v),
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

    fn set_active(&self, cancel: Option<Arc<AtomicU8>>) {
        *self.active.lock().unwrap_or_else(|e| e.into_inner()) = cancel;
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

    /// Answers every queued job.
    fn refuse_queued(&self, rx: &Receiver<Msg>) {
        while let Ok(msg) = rx.try_recv() {
            if let Msg::Run(job) = msg {
                self.queued.fetch_sub(1, Ordering::Relaxed);
                let _ = job.events.send(self.refusal());
            }
        }
    }
}

struct Job {
    request: GenerationRequest,
    events: UnboundedSender<EngineEvent>,
    cancel: Arc<AtomicU8>,
    submitted: Instant,
}

enum Msg {
    Run(Job),
    /// Wakes an idle engine thread, so it notices a shutdown.
    Wake,
}

/// Dropped when the engine thread ends, also by a panic: records the failure and
/// tells `shutdown` that the GPU engine is gone.
struct ExitGuard(Arc<Shared>);

impl Drop for ExitGuard {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.fail("the engine thread panicked".into());
        }
        self.0.busy.store(false, Ordering::Release);
        *self.0.exited.lock().unwrap_or_else(|e| e.into_inner()) = true;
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

/// Raises the job's cancel flag when dropped, unless the job already finished.
#[derive(Debug)]
pub struct CancelOnDrop {
    flag: Arc<AtomicU8>,
    armed: bool,
}

impl CancelOnDrop {
    pub fn disarm(&mut self) {
        self.armed = false;
    }

    pub fn cancel(&self) {
        self.flag.store(1, Ordering::Relaxed);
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
}

/// Cloneable handle to the engine thread.
#[derive(Clone)]
pub struct EngineHandle {
    tx: SyncSender<Msg>,
    shared: Arc<Shared>,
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
        let capacity = config.queue_capacity.max(1);
        let (tx, rx) = mpsc::sync_channel::<Msg>(capacity);
        let shared = Arc::new(Shared {
            queue_capacity: capacity,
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
                        thread_shared.refuse_queued(&rx);
                        return;
                    }
                    Err(payload) => {
                        thread_shared.fail(format!("model load panicked: {}", panic_message(&*payload)));
                        thread_shared.refuse_queued(&rx);
                        return;
                    }
                };
                if thread_shared.stopping() {
                    return;
                }
                // Busy until the first spare session is ready (see `Worker::run`).
                thread_shared.busy.store(true, Ordering::Relaxed);
                let _ = thread_shared.info.set(backend.info());
                Worker::new(backend, tokenizer, config, Arc::clone(&thread_shared)).run(&rx);
                thread_shared.refuse_queued(&rx);
            })
            .expect("spawn engine thread");
        Self { tx, shared }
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
        self.shared.queued.load(Ordering::Relaxed) >= self.shared.queue_capacity
    }

    /// Stops the engine thread: cancels the running job, refuses queued ones and
    /// frees the GPU engine. Returns false if the thread has not ended within
    /// `timeout` (a model load cannot be interrupted).
    pub fn shutdown(&self, timeout: Duration) -> bool {
        self.shared.stopping.store(true, Ordering::SeqCst);
        if let Some(cancel) = self.shared.active.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            cancel.store(1, Ordering::Relaxed);
        }
        // An idle thread waits for a message; a busy one checks the flag after its job.
        let _ = self.tx.try_send(Msg::Wake);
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
        EngineStatus {
            state,
            busy: self.shared.busy.load(Ordering::Acquire),
            queued: self.shared.queued.load(Ordering::Relaxed),
            completed: self.shared.completed.load(Ordering::Relaxed),
            cache_entries: self.shared.cache_entries.load(Ordering::Relaxed),
            // Acquire: whoever sees no state waiting also sees the disk index it went to.
            disk_pending: self.shared.disk_pending.load(Ordering::Acquire),
            disk_entries: self.shared.disk_entries.load(Ordering::Relaxed),
            fork_ms: self.shared.costs().fork_ms,
            prefill_tokens_per_s: self.shared.costs().prefill_tokens_per_ms.map(|r| r * 1e3),
        }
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
            request,
            events: events_tx,
            cancel: Arc::clone(&cancel),
            submitted: Instant::now(),
        };
        self.shared.queued.fetch_add(1, Ordering::Relaxed);
        match self.tx.try_send(Msg::Run(job)) {
            Ok(()) => Ok(JobHandle {
                events: events_rx,
                cancel: CancelOnDrop {
                    flag: cancel,
                    armed: true,
                },
            }),
            Err(err) => {
                self.shared.queued.fetch_sub(1, Ordering::Relaxed);
                Err(match err {
                    TrySendError::Full(_) => SubmitError::Busy,
                    TrySendError::Disconnected(_) => SubmitError::Failed(
                        self.shared
                            .failure()
                            .unwrap_or_else(|| "engine thread stopped".into()),
                    ),
                })
            }
        }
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
    max_tokens_per_step: usize,
    costs: CostModel,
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

impl<B: Backend> Worker<B> {
    fn new(backend: B, tokenizer: Arc<TextTokenizer>, config: EngineConfig, shared: Arc<Shared>) -> Self {
        let markers = MarkerIds::from_specials(tokenizer.specials());
        let max_tokens_per_step = backend.info().max_tokens_per_step.max(1);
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
            max_tokens_per_step,
            costs: CostModel::default(),
        }
    }

    fn run(mut self, rx: &Receiver<Msg>) {
        self.open_disk();
        self.publish_disk();
        self.prepare_spare();
        self.shared.busy.store(false, Ordering::Release);
        loop {
            let msg = if self.pending.is_empty() {
                match rx.recv() {
                    Ok(msg) => msg,
                    Err(_) => break,
                }
            } else {
                match rx.try_recv() {
                    Ok(msg) => msg,
                    // Nothing waits: write one state that left memory, then look again.
                    Err(mpsc::TryRecvError::Empty) => {
                        self.spill_pending();
                        continue;
                    }
                    Err(mpsc::TryRecvError::Disconnected) => break,
                }
            };
            let Msg::Run(job) = msg else {
                if self.shared.stopping() {
                    break;
                }
                continue;
            };
            self.shared.queued.fetch_sub(1, Ordering::Relaxed);
            if self.shared.stopping() || self.shared.failure().is_some() {
                let _ = job.events.send(self.shared.refusal());
                if self.shared.stopping() {
                    break;
                }
                continue;
            }
            self.shared.busy.store(true, Ordering::Relaxed);
            self.shared.set_active(Some(Arc::clone(&job.cancel)));
            if self.shared.stopping() {
                // A shutdown that started meanwhile did not see this job.
                job.cancel.store(1, Ordering::Relaxed);
            }
            let events = job.events.clone();
            let id = job.request.id.clone();
            let started = Instant::now();
            let result = panic::catch_unwind(AssertUnwindSafe(|| self.run_job(job)));
            self.shared.set_active(None);
            match result {
                Ok(Ok(())) => {
                    self.shared.completed.fetch_add(1, Ordering::Relaxed);
                }
                Ok(Err(Abort::Cancelled)) => {
                    self.note(&format!("{id} cancelled after {:.2}s", started.elapsed().as_secs_f64()));
                }
                Ok(Err(Abort::Backend(err))) => {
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
                Err(payload) => {
                    let message = format!("engine thread panicked: {}", panic_message(&*payload));
                    log_line(&format!("{id} failed: {message}"));
                    self.poison(message.clone());
                    let _ = events.send(EngineEvent::Failed {
                        kind: FailureKind::Fatal,
                        message,
                    });
                }
            }
            self.prepare_spare();
            self.shared.cache_entries.store(self.cache.len(), Ordering::Relaxed);
            self.publish_disk();
            *self.shared.costs.lock().unwrap_or_else(|e| e.into_inner()) = self.costs;
            // Release: whoever sees the engine idle also sees the job's bookkeeping.
            self.shared.busy.store(false, Ordering::Release);
            if self.shared.stopping() {
                break;
            }
        }
        self.flush_disk();
    }

    /// Marks the engine as failed and drops every saved session.
    fn poison(&mut self, message: String) {
        self.shared.fail(message);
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

    /// Writes the oldest state that left memory to disk, then recycles its session.
    /// Runs while no job waits.
    fn spill_pending(&mut self) {
        let Some(e) = self.pending.pop_front() else {
            return;
        };
        if self.shared.failure().is_none() {
            let spilled = panic::catch_unwind(AssertUnwindSafe(|| {
                self.spill(&e.tokens, &e.images, e.kind, &e.session, None)
            }));
            if let Err(payload) = spilled {
                self.poison(format!("engine thread panicked: {}", panic_message(&*payload)));
                return;
            }
        }
        // A failed engine keeps no sessions (a fatal save error poisons it).
        if self.shared.failure().is_none() {
            self.recycle(vec![e.session]);
        }
        self.publish_disk();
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
    ) {
        let min_tokens = self.config.disk_min_tokens.max(1);
        let Some(disk) = self.disk.as_mut() else {
            return;
        };
        let key = snapshot_key(tokens, images);
        let slack = (tokens.len() / 8).min(DISK_SLACK_TOKENS);
        if tokens.len() < min_tokens || disk.touch_key(&key) || disk.covers(tokens, images, slack) {
            return;
        }
        let meta = encode_meta(kind, tokens, images);
        let t = Instant::now();
        let result = loop {
            match self.backend.save_session(session, &key, &meta) {
                // The queue drains in the background. Another rank may have queued its
                // part of this save already: the prune drops it.
                Err(BackendError::OutOfMemory(_)) if deadline.is_some_and(|d| Instant::now() < d) => {
                    if !self.prune_disk() {
                        return;
                    }
                    thread::sleep(Duration::from_millis(20));
                }
                other => break other,
            }
        };
        match result {
            Ok(bytes) => {
                let Some(disk) = self.disk.as_mut() else {
                    return;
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
            }
            Err(e) if e.is_fatal() => self.poison(e.to_string()),
            Err(e @ BackendError::Unsupported(_)) => {
                log_line(&format!("disk cache off: {e}"));
                self.disk = None;
            }
            Err(e) => {
                self.note(&format!("disk cache: saving {} tokens skipped: {e}", tokens.len()));
                // Another rank may have queued its part of the save: the prune drops it.
                self.prune_disk();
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
        let Some(disk) = self.disk.as_ref() else {
            return Ok(None);
        };
        let (key, meta) = (disk.key(hit), disk.meta(hit));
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
            if self.spare.is_none() {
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
                sessions.push(e.session);
            }
        }
        self.recycle(sessions);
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
    fn keep_prefix_fork(&mut self, fork: B::Session, tokens: &[u32], images: Vec<ImageKey>, trace: &mut Trace) {
        if !self.backend.session_ready(&fork) {
            self.note(&format!("prefix fork at {} tokens was not filled", tokens.len()));
            return;
        }
        trace.snapshots += 1;
        let evicted = self.cache.insert(tokens.to_vec(), images, fork, EntryKind::Snapshot);
        self.retire(evicted);
    }

    /// Whether reusing `hit` beats recomputing it. Taking a generation end state
    /// costs nothing. Forking a snapshot costs about as much as creating a session,
    /// so it pays off unless a spare session is at hand and the snapshot covers
    /// fewer tokens than the GPU prefills in the time of a fork.
    fn worth_reusing(&self, hit: CacheHit) -> bool {
        hit.kind == EntryKind::Generation || self.spare.is_none() || hit.tokens >= self.costs.min_reuse_tokens()
    }

    fn run_job(&mut self, job: Job) -> Result<(), Abort> {
        let Job {
            request: mut req,
            events,
            cancel,
            submitted,
        } = job;
        let start = Instant::now();
        if cancel.load(Ordering::Relaxed) != 0 {
            return Err(Abort::Cancelled);
        }
        req.sampling
            .validate()
            .map_err(|m| Abort::Backend(BackendError::InvalidArgument(m)))?;
        let max_context = self.backend.info().max_context;
        if req.prompt.is_empty() || req.prompt.len() >= max_context {
            return Err(Abort::Backend(BackendError::ContextFull(format!(
                "prompt has {} tokens, the context holds {max_context}",
                req.prompt.len()
            ))));
        }
        let mut prev_img_end = 0usize;
        for (idx, img) in req.images.iter().enumerate() {
            if img.width == 0 || img.height == 0 || img.token_span == 0 {
                return Err(Abort::Backend(BackendError::InvalidArgument(format!(
                    "image[{idx}] has zero dimensions or token span"
                ))));
            }
            let expected_bytes = (img.width as u64)
                .checked_mul(img.height as u64)
                .and_then(|px| px.checked_mul(3))
                .and_then(|b| usize::try_from(b).ok());
            if expected_bytes != Some(img.rgb_bytes.len()) {
                return Err(Abort::Backend(BackendError::InvalidArgument(format!(
                    "image[{idx}] RGB byte length does not match {}x{}",
                    img.width, img.height
                ))));
            }
            let Some(end) = img.token_offset.checked_add(img.token_span) else {
                return Err(Abort::Backend(BackendError::InvalidArgument(format!(
                    "image[{idx}] token span overflows"
                ))));
            };
            if end > req.prompt.len() {
                return Err(Abort::Backend(BackendError::InvalidArgument(format!(
                    "image[{idx}] token span {}..{end} exceeds prompt length {}",
                    img.token_offset,
                    req.prompt.len()
                ))));
            }
            if img.token_offset < prev_img_end {
                return Err(Abort::Backend(BackendError::InvalidArgument(format!(
                    "image[{idx}] overlaps or is out of order with preceding image"
                ))));
            }
            prev_img_end = end;
        }

        // Start from the longest saved state that the prompt extends. Its random
        // state does not matter: the first decode step reseeds with the request's seed.
        let mut trace = Trace {
            reuse: "none",
            queued_ms: ms_since(submitted),
            start: Some(start),
            ..Trace::default()
        };
        let mut image_keys: Vec<ImageKey> = req.images.iter().map(PreparedImage::key).collect();
        let mut hit = self.cache.lookup(&req.prompt, &image_keys);
        let mut disk_hit = self.disk.as_ref().and_then(|d| d.lookup(&req.prompt, &image_keys));
        let covered = hit.map_or(0, |h| h.tokens).max(disk_hit.map_or(0, |h| h.tokens));
        if self.realign(&mut req, &image_keys, covered, max_context, &mut trace) {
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
            Some(d) => self.load_from_disk(d, &req.id, &mut trace)?.map(|s| (s, d.tokens)),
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
        let (mut session, cached) = match (loaded, hit) {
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
                let t = Instant::now();
                let copy = self.backend.fork_session(self.cache.session(hit));
                trace.fork_ms += ms_since(t);
                match copy {
                    Ok(session) => {
                        self.costs.observe_fork(t.elapsed());
                        self.cache.touch(hit);
                        trace.reuse = "fork";
                        (session, hit.tokens)
                    }
                    Err(e) if e.is_fatal() => return Err(e.into()),
                    // Out of memory or similar: recompute instead (a new session
                    // frees saved states if it must).
                    Err(e) => {
                        self.note(&format!("{} reusing {} cached tokens failed: {e}", req.id, hit.tokens));
                        (self.new_session()?, 0)
                    }
                }
            }
            (None, None) => (self.new_session()?, 0),
        };

        match self.generate(&req, &mut session, cached, &mut trace, &events, &cancel) {
            Ok(outcome) => {
                let cancelled = outcome.cancelled;
                self.keep(session, outcome, max_context);
                if cancelled {
                    Err(Abort::Cancelled)
                } else {
                    Ok(())
                }
            }
            Err(e) => {
                // Includes a prefill cancelled midway: that session is half-advanced.
                self.recycle(vec![session]);
                Err(e)
            }
        }
    }

    /// Rewrites the prompt where it spells a saved state's text with other tokens
    /// (a reply the client sent back, tokenized anew), if that state then covers
    /// more of the prompt than `hit`. Returns whether the prompt changed.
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
            |t| specials.is_special(t),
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

    /// Prefills the uncached part of the prompt (taking snapshots where they pay
    /// off) and decodes until a stop condition or a cancel.
    fn generate(
        &mut self,
        req: &GenerationRequest,
        session: &mut B::Session,
        cached: usize,
        trace: &mut Trace,
        events: &UnboundedSender<EngineEvent>,
        cancel: &AtomicU8,
    ) -> Result<Outcome, Abort> {
        let send = |ev: EngineEvent| {
            let _ = events.send(ev);
        };
        let prompt = &req.prompt;
        let image_keys: Vec<ImageKey> = req.images.iter().map(PreparedImage::key).collect();
        let max_context = self.backend.info().max_context;

        // A request saves up to four states (block snapshots on the coarse and the fine
        // grid, prompt end, generation end); with fewer slots its own later saves would
        // evict the earlier ones.
        let slots = self.cache.capacity();
        let min_snapshot = self.costs.min_snapshot_tokens(self.config.snapshot_min_tokens);
        let mut points: Vec<usize> = Vec::with_capacity(2);
        if slots >= 3 {
            points.extend(snapshot_point_safe(
                cached,
                prompt.len(),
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
            points.extend(snapshot_point_safe(from, prompt.len(), fine, gain, &image_keys));
        }
        let prefix_imgs = |b: usize| -> Vec<ImageKey> {
            image_keys
                .iter()
                .filter(|im| im.token_offset + im.token_span <= b)
                .cloned()
                .collect()
        };
        if self.cache.is_enabled() {
            points.retain(|&b| !self.cache.covers(&prompt[..b], &prefix_imgs(b)));
        }
        // Snapshots inside the one prefill call where the backend can (a split prefill
        // costs Flash ~17 % on a cold 6k prompt); otherwise split the prefill at them.
        let forks = if points.is_empty() || !self.cache.is_enabled() {
            None
        } else {
            self.arm_prefix_forks(session, cached, &points, trace)?
        };
        let mut pos = cached;
        if let Some(forks) = forks {
            if pos < prompt.len() {
                self.prefill(session, prompt, &req.images, pos..prompt.len(), cancel, trace)?;
            }
            for (&b, fork) in points.iter().zip(forks) {
                self.keep_prefix_fork(fork, &prompt[..b], prefix_imgs(b), trace);
            }
            pos = points.last().copied().unwrap_or(pos);
        } else {
            for &b in &points {
                self.prefill(session, prompt, &req.images, pos..b, cancel, trace)?;
                pos = b;
                self.snapshot(session, &prompt[..b], &prefix_imgs(b), trace)?;
            }
            if pos < prompt.len() {
                self.prefill(session, prompt, &req.images, pos..prompt.len(), cancel, trace)?;
            }
        }
        let saved = pos;
        if slots >= 2 && prompt.len() - saved >= min_snapshot {
            self.snapshot(session, prompt, &image_keys, trace)?;
        }
        send(EngineEvent::Prefilled {
            prompt_tokens: prompt.len(),
            cached_tokens: cached,
            prefill_ms: trace.prefill_ms,
        });

        let t_decode = Instant::now();
        let mut parser = OutputParser::new(Arc::clone(&self.tokenizer), self.markers);
        let mut stop = StopMatcher::new(req.stop.iter().cloned());
        let mut generated: Vec<u32> = Vec::new();
        let mut completion_tokens = 0usize;
        let mut finish: Option<FinishReason> = None;
        let mut stopped_by_sequence = false;
        let mut reached_eos = false;
        let mut context_full = false;
        let mut cancelled = false;
        let mut buf = vec![0u32; self.max_tokens_per_step];
        let mut parsed = Vec::new();
        let max_tokens = req.max_tokens.max(1);
        let (mut drafts_proposed, mut drafts_accepted) = (0u64, 0u64);
        // The session may come from an earlier request that sampled (or from a fork
        // of one): the first step starts this request's own random stream.
        let mut reseed = true;

        while finish.is_none() {
            let budget = max_tokens - completion_tokens;
            let room = max_context.saturating_sub(prompt.len() + generated.len());
            let max_out = buf.len().min(budget).min(room.max(1));
            let n = match self
                .backend
                .decode(
                    session,
                    &req.sampling,
                    StepOptions {
                        reseed,
                        stop_tokens: &req.eos,
                    },
                    &mut buf[..max_out],
                    cancel,
                )
            {
                Ok(DecodeStep {
                    tokens,
                    drafts_proposed: p,
                    drafts_accepted: a,
                }) => {
                    reseed = false;
                    if trace.first_token_ms.is_none() {
                        trace.first_token_ms = trace.start.map(ms_since);
                    }
                    drafts_proposed += u64::from(p);
                    drafts_accepted += u64::from(a);
                    tokens.min(max_out)
                }
                Err(BackendError::ContextFull(_)) => {
                    context_full = true;
                    finish = Some(FinishReason::Length);
                    break;
                }
                // A step grows the session's KV cache before it changes anything: free a
                // saved state and take the step again.
                Err(BackendError::OutOfMemory(_)) if self.free_memory() => continue,
                // The engine checks the flag before a step changes anything, so
                // the session holds exactly the prompt plus what was generated.
                Err(BackendError::Cancelled) => {
                    cancelled = true;
                    break;
                }
                Err(e) => return Err(e.into()),
            };
            if n == 0 {
                return Err(Abort::Backend(BackendError::Fatal(
                    "decode step returned no tokens".into(),
                )));
            }
            for &token in &buf[..n] {
                // Tokens past the end still entered the session, so they belong to
                // its history even though the client never sees them.
                generated.push(token);
                if finish.is_some() {
                    continue;
                }
                completion_tokens += 1;
                if req.eos.contains(&token) {
                    reached_eos = true;
                    finish = Some(FinishReason::Stop);
                    continue;
                }
                parser.push(token, &mut parsed);
                if route(&mut parsed, &mut stop, &send) {
                    stopped_by_sequence = true;
                    finish = Some(FinishReason::Stop);
                    continue;
                }
                if completion_tokens >= max_tokens {
                    finish = Some(FinishReason::Length);
                }
            }
        }
        let mut history = prompt.clone();
        history.extend_from_slice(&generated);
        if cancelled {
            return Ok(Outcome {
                history,
                images: image_keys,
                generated: generated.len(),
                context_full: false,
                cancelled: true,
            });
        }
        if !stopped_by_sequence {
            parser.finish(&mut parsed);
            if !route(&mut parsed, &mut stop, &send) {
                let rest = stop.flush();
                if !rest.is_empty() {
                    send(EngineEvent::Output(OutputEvent::Content(rest)));
                }
            }
        }
        let mut reason = finish.unwrap_or(FinishReason::Stop);
        // Decided after `finish`, which may still complete a dangling call.
        if reached_eos && parser.tool_calls() > 0 {
            reason = FinishReason::ToolCalls;
        }
        let usage = Usage {
            prompt_tokens: prompt.len(),
            cached_tokens: cached,
            completion_tokens,
            prefill_ms: trace.prefill_ms,
            fork_ms: trace.fork_ms,
            decode_ms: ms_since(t_decode),
            drafts_proposed,
            drafts_accepted,
        };
        if self.config.log_requests {
            log_line(&describe(&req.id, &usage, reason, trace));
        }
        send(EngineEvent::Finished { reason, usage });

        Ok(Outcome {
            history,
            images: image_keys,
            generated: generated.len(),
            context_full,
            cancelled: false,
        })
    }
}

/// What a generation leaves behind.
struct Outcome {
    /// Everything the session has seen, including tokens past a stop.
    history: Vec<u32>,
    /// Images belonging to the prompt portion of `history`.
    images: Vec<ImageKey>,
    /// Tokens produced by decode steps (part of `history`).
    generated: usize,
    context_full: bool,
    /// The request was cancelled during decoding.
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
