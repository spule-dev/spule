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

use std::fmt;
use std::sync::atomic::AtomicU8;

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
    /// Largest number of tokens one decode step can return.
    pub max_tokens_per_step: usize,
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

    /// Appends `tokens` (after a pending token, if any) and computes the logits of
    /// the last one. `cancel` is polled; non-zero aborts with `Cancelled`.
    fn prefill(
        &mut self,
        session: &mut Self::Session,
        tokens: &[u32],
        cancel: &AtomicU8,
    ) -> Result<(), BackendError>;

    /// Produces the next token(s) into `out`.
    ///
    /// The first sampling step seeds the session's random state with
    /// `params.seed` (if non-zero); later seeds are ignored, also in forks of the
    /// session. Callers that want a fresh seed must start from a state that never
    /// sampled.
    fn decode(
        &mut self,
        session: &mut Self::Session,
        params: &SamplingParams,
        out: &mut [u32],
        cancel: &AtomicU8,
    ) -> Result<DecodeStep, BackendError>;
}
