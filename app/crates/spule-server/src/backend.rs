// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

//! The engine interface the server drives.
//!
//! `spule-cli` implements it on top of the C ABI (`spule-ffi`); tests use the
//! mock in [`crate::mock`]. The contract mirrors `spule_api.h`:
//!
//! * `prefill` appends tokens to a session and computes the logits of the last one.
//! * The first `decode` after a prefill samples from those logits and returns one
//!   token. That token is *pending*: it is fed to the model by the next `decode`
//!   (which may return several tokens with speculative decoding) or by the next
//!   `prefill`, which prepends it. The session's logical history is therefore
//!   "everything prefilled plus everything returned by decode".
//! * `fork_session` copies a session's full state, including pending logits or a
//!   pending token.
//! * `save_session` / `load_session` do the same through a snapshot file (the disk
//!   tier of the prefix cache, [`crate::disk_cache`]); backends without snapshot
//!   files keep the default methods, which report `Unsupported`.

use std::fmt;
use std::sync::atomic::AtomicU8;
use std::sync::Arc;
use std::time::SystemTime;

use crate::disk_cache::SnapshotKey;

/// Content-addressed identity of one image embedded inside a prompt token sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageKey {
    /// Start index of the image's expanded token span in the prompt.
    pub token_offset: usize,
    /// Number of prompt tokens occupied by the image (`hm * (wm + 1)`).
    pub token_span: usize,
    pub width: u32,
    pub height: u32,
    /// SHA-256 over `(width, height, rgb_bytes)`.
    pub content_hash: [u8; 32],
}

/// A decoded, resized RGB8 image placed at a specific offset inside a prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedImage {
    pub rgb_bytes: Arc<[u8]>,
    pub width: u32,
    pub height: u32,
    pub token_offset: usize,
    pub token_span: usize,
    pub content_hash: [u8; 32],
}

impl PreparedImage {
    pub fn key(&self) -> ImageKey {
        ImageKey {
            token_offset: self.token_offset,
            token_span: self.token_span,
            width: self.width,
            height: self.height,
            content_hash: self.content_hash,
        }
    }

    /// Returns a copy with `token_offset` shifted relative to `slice_start`.
    pub fn shifted(&self, slice_start: usize) -> Self {
        Self {
            rgb_bytes: Arc::clone(&self.rgb_bytes),
            width: self.width,
            height: self.height,
            token_offset: self.token_offset - slice_start,
            token_span: self.token_span,
            content_hash: self.content_hash,
        }
    }
}

/// What a decode step needs besides the sampling parameters.
#[derive(Debug, Clone, Copy, Default)]
pub struct StepOptions<'a> {
    /// Seed the session's random state from the sampling seed (if non-zero) before
    /// this step samples, whatever the session sampled before (also in a fork it came
    /// from). The engine sets it on the first step of every request; without it, only
    /// the first non-zero seed a session sees counts.
    pub reseed: bool,
    /// Tokens that end the generation (EOS). The step returns nothing after one: a
    /// speculative step stops there, and the stop token stays the session's pending
    /// token, so the session ends exactly at the stop. The GPU engine honours the
    /// first six; later ones still end the generation, but may let a step overshoot.
    pub stop_tokens: &'a [u32],
}

/// Sampling parameters, as in `SpuleSamplingParams`. `temperature == 0` is greedy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: u32,
    /// 0 leaves the session's random state as it is.
    pub seed: u64,
}

impl SamplingParams {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 0,
        }
    }

    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0
    }

    /// Checks the ranges the engine accepts (`valid_sampling_params` in the core),
    /// so a bad value fails before any GPU work instead of after the prefill.
    pub fn validate(&self) -> Result<(), String> {
        let check = |name: &str, v: f32, ok: bool| {
            if v.is_finite() && ok {
                Ok(())
            } else {
                Err(format!("sampling parameter {name} = {v} is out of range"))
            }
        };
        check("temperature", self.temperature, self.temperature >= 0.0)?;
        check("repeat_penalty", self.repeat_penalty, self.repeat_penalty > 0.0)?;
        check("top_p", self.top_p, (0.0..=1.0).contains(&self.top_p))?;
        check("min_p", self.min_p, (0.0..=1.0).contains(&self.min_p))?;
        Ok(())
    }
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self::greedy()
    }
}

/// What the server needs to know about the loaded model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    pub name: String,
    pub max_context: usize,
    pub has_mtp: bool,
    pub has_vision: bool,
    /// Largest number of tokens one decode step can return.
    pub max_tokens_per_step: usize,
    /// Prompt tokens per prefill step when the server sets none (`EngineConfig::prefill_slice`).
    pub prefill_slice: usize,
}

/// Result of one decode step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DecodeStep {
    /// Tokens written to the output buffer.
    pub tokens: usize,
    /// Speculative (MTP) draft tokens proposed and accepted in this step.
    pub drafts_proposed: u32,
    pub drafts_accepted: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendError {
    Cancelled,
    ContextFull(String),
    InvalidArgument(String),
    OutOfMemory(String),
    /// A snapshot file is missing, damaged or holds another history (a clean miss).
    NotFound(String),
    /// The backend cannot do this, e.g. snapshots without a snapshot directory.
    Unsupported(String),
    /// The engine cannot run anymore (e.g. after a HIP fault) and must be restarted.
    Fatal(String),
}

impl BackendError {
    pub fn is_fatal(&self) -> bool {
        matches!(self, BackendError::Fatal(_))
    }
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BackendError::Cancelled => f.write_str("cancelled"),
            BackendError::ContextFull(m) => write!(f, "context full: {m}"),
            BackendError::InvalidArgument(m) => write!(f, "invalid argument: {m}"),
            BackendError::OutOfMemory(m) => write!(f, "out of memory: {m}"),
            BackendError::NotFound(m) => write!(f, "not found: {m}"),
            BackendError::Unsupported(m) => write!(f, "unsupported: {m}"),
            BackendError::Fatal(m) => write!(f, "engine failure: {m}"),
        }
    }
}

impl std::error::Error for BackendError {}

/// A loaded model that can run sessions. All calls happen on one thread.
pub trait Backend {
    type Session;

    fn info(&self) -> ModelInfo;

    fn create_session(&mut self) -> Result<Self::Session, BackendError>;

    fn fork_session(&mut self, src: &Self::Session) -> Result<Self::Session, BackendError>;

    fn reset_session(&mut self, session: &mut Self::Session) -> Result<(), BackendError>;

    /// Makes room for `n_tokens` more prompt tokens at once, so that a prompt
    /// prefilled in several calls does not grow the session's memory call by call.
    /// Optional; `OutOfMemory` leaves the session as it was.
    fn reserve(&mut self, _session: &mut Self::Session, _n_tokens: usize) -> Result<(), BackendError> {
        Ok(())
    }

    /// Prefix snapshots without splitting a prefill: sessions that the next prefill of
    /// `session` fills with its state after `at[i]` of that call's tokens (ascending, each
    /// below its count). `Ok(None)`: this backend cannot; split the prefill instead. Use a
    /// returned session only if [`Self::session_ready`] says so after that prefill.
    fn arm_prefix_forks(
        &mut self,
        _session: &mut Self::Session,
        _at: &[u32],
    ) -> Result<Option<Vec<Self::Session>>, BackendError> {
        Ok(None)
    }

    /// Memory `session` occupies, in bytes (0: unknown).
    fn session_bytes(&self, _session: &Self::Session) -> u64 {
        0
    }

    /// Memory a fork of a session at `n_tokens` tokens would occupy, in bytes (0: unknown).
    fn state_bytes(&self, _n_tokens: usize) -> u64 {
        0
    }

    /// Memory still free for sessions, in bytes, shared with everything else that runs on
    /// the machine (`None`: unknown).
    fn memory_available(&self) -> Option<u64> {
        None
    }

    /// Frees memory no session uses (buffers kept for the next one).
    fn release_unused(&mut self) {}

    /// Memory held by snapshot files still being written; it frees itself.
    fn pending_write_bytes(&self) -> u64 {
        0
    }

    /// False while the queue of snapshot files to write has no room for `session`.
    fn can_write_now(&self, _session: &Self::Session) -> bool {
        true
    }

    /// False for an armed prefix fork whose prefill did not complete.
    fn session_ready(&self, _session: &Self::Session) -> bool {
        true
    }

    /// Appends `tokens` (after a pending token, if any) and computes the logits of
    /// the last one. `cancel` is polled; non-zero aborts with `Cancelled`.
    fn prefill(
        &mut self,
        session: &mut Self::Session,
        tokens: &[u32],
        cancel: &AtomicU8,
    ) -> Result<(), BackendError>;

    /// Appends `tokens` together with pre-resized images whose `token_offset` is
    /// relative to `tokens`. Default implementation delegates to [`Self::prefill`]
    /// when `images` is empty and rejects non-empty images.
    fn prefill_multimodal(
        &mut self,
        session: &mut Self::Session,
        tokens: &[u32],
        images: &[PreparedImage],
        cancel: &AtomicU8,
    ) -> Result<(), BackendError> {
        if images.is_empty() {
            self.prefill(session, tokens, cancel)
        } else {
            Err(BackendError::InvalidArgument(
                "vision prefill is not supported by this backend".into(),
            ))
        }
    }

    /// Produces the next token(s) into `out`.
    fn decode(
        &mut self,
        session: &mut Self::Session,
        params: &SamplingParams,
        step: StepOptions<'_>,
        out: &mut [u32],
        cancel: &AtomicU8,
    ) -> Result<DecodeStep, BackendError>;

    /// Writes `session` (unchanged) as snapshot `key`, storing `meta` with it; the
    /// file may be written in the background. Returns the file's size.
    fn save_session(
        &mut self,
        _session: &Self::Session,
        _key: &SnapshotKey,
        _meta: &[u8],
    ) -> Result<u64, BackendError> {
        Err(BackendError::Unsupported("no snapshot files".into()))
    }

    /// Replaces `session`'s state with snapshot `key`, whose stored meta must equal
    /// `meta`. After any error but `Fatal` the session is empty; `NotFound` means the
    /// file is missing, damaged or holds something else.
    fn load_session(
        &mut self,
        _session: &mut Self::Session,
        _key: &SnapshotKey,
        _meta: &[u8],
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported("no snapshot files".into()))
    }

    /// The snapshot files there are, with their modification times.
    fn list_snapshots(&mut self) -> Result<Vec<(SnapshotKey, SystemTime)>, BackendError> {
        Err(BackendError::Unsupported("no snapshot files".into()))
    }

    /// The stored meta and the size of snapshot file `key`.
    fn snapshot_meta(&mut self, _key: &SnapshotKey) -> Result<(Vec<u8>, u64), BackendError> {
        Err(BackendError::Unsupported("no snapshot files".into()))
    }

    /// Marks snapshot file `key` as just used (the order at the next start).
    fn touch_snapshot(&mut self, _key: &SnapshotKey) {}

    /// Waits for pending writes, then deletes every snapshot file whose key is not in
    /// `keep`.
    fn prune_snapshots(&mut self, _keep: &[SnapshotKey]) -> Result<(), BackendError> {
        Err(BackendError::Unsupported("no snapshot files".into()))
    }
}
