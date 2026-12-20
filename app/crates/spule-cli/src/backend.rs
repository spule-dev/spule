// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

//! The serving layer's `Backend` on top of the C ABI.

use std::sync::atomic::AtomicU8;

use spule_ffi::{
    Engine, EngineConfig, ImageInput, Session, SpuleSamplingParams, Status, SPULE_MAX_STOP_TOKENS,
    SPULE_SAMPLING_FLAG_RESEED,
};
use spule_server::backend::{
    Backend, BackendError, DecodeStep, ModelInfo, PreparedImage, SamplingParams, StepOptions,
};

/// Largest number of tokens one MTP verify step returns (`kMaxVerifyTokens` in the core).
const MAX_VERIFY_TOKENS: u32 = 8;

pub struct FfiBackend {
    engine: Engine,
    info: ModelInfo,
}

impl FfiBackend {
    /// Opens the model (this reads all weights and takes a while).
    pub fn open(cfg: &EngineConfig, name: String) -> Result<Self, String> {
        let engine = Engine::open(cfg).map_err(|e| format!("open({}) failed: {e}", cfg.model_path))?;
        let raw = engine.info().map_err(|e| format!("info failed: {e}"))?;
        let drafts = if raw.has_mtp { cfg.mtp_drafts.min(MAX_VERIFY_TOKENS - 1) } else { 0 };
        let info = ModelInfo {
            name,
            max_context: raw.max_context as usize,
            has_mtp: raw.has_mtp,
            has_vision: raw.has_vision,
            max_tokens_per_step: drafts as usize + 1,
        };
        Ok(Self { engine, info })
    }

    pub fn engine(&self) -> &Engine {
        &self.engine
    }
}

fn map_status(st: Status, what: &str) -> BackendError {
    match st {
        Status::Cancelled => BackendError::Cancelled,
        Status::ContextFull => BackendError::ContextFull(format!("{what}: {st}")),
        Status::InvalidArg => BackendError::InvalidArgument(format!("{what}: {st}")),
        Status::OutOfMemory => BackendError::OutOfMemory(format!("{what}: {st}")),
        // A HIP fault or an internal error leaves the device in an unknown state.
        _ => BackendError::Fatal(format!("{what}: {st}")),
    }
}

fn raw_params(p: &SamplingParams, step: StepOptions<'_>) -> SpuleSamplingParams {
    let mut stop_tokens = [0u32; SPULE_MAX_STOP_TOKENS];
    let n_stop = step.stop_tokens.len().min(SPULE_MAX_STOP_TOKENS);
    stop_tokens[..n_stop].copy_from_slice(&step.stop_tokens[..n_stop]);
    SpuleSamplingParams {
        temperature: p.temperature,
        top_p: p.top_p,
        top_k: p.top_k,
        min_p: p.min_p,
        repeat_penalty: p.repeat_penalty,
        repeat_last_n: p.repeat_last_n,
        seed: p.seed,
        flags: if step.reseed { SPULE_SAMPLING_FLAG_RESEED } else { 0 },
        n_stop_tokens: n_stop as u32,
        stop_tokens,
    }
}

impl Backend for FfiBackend {
    type Session = Session;

    fn info(&self) -> ModelInfo {
        self.info.clone()
    }

    fn create_session(&mut self) -> Result<Session, BackendError> {
        self.engine
            .create_session()
            .map_err(|e| map_status(e, "session_create"))
    }

    fn fork_session(&mut self, src: &Session) -> Result<Session, BackendError> {
        self.engine
            .fork_session(src)
            .map_err(|e| map_status(e, "session_fork"))
    }

    fn reset_session(&mut self, session: &mut Session) -> Result<(), BackendError> {
        session.reset().map_err(|e| map_status(e, "session_reset"))
    }

    fn prefill(&mut self, session: &mut Session, tokens: &[u32], cancel: &AtomicU8) -> Result<(), BackendError> {
        session
            .prefill(tokens, Some(cancel))
            .map(|_| ())
            .map_err(|e| map_status(e, "prefill"))
    }

    fn prefill_multimodal(
        &mut self,
        session: &mut Session,
        tokens: &[u32],
        images: &[PreparedImage],
        cancel: &AtomicU8,
    ) -> Result<(), BackendError> {
        if images.is_empty() {
            return self.prefill(session, tokens, cancel);
        }
        let mut ffi_imgs = Vec::with_capacity(images.len());
        for img in images {
            let offset = u32::try_from(img.token_offset)
                .map_err(|_| BackendError::InvalidArgument("image token_offset exceeds u32".into()))?;
            ffi_imgs.push(ImageInput {
                rgb_bytes: &img.rgb_bytes,
                width: img.width,
                height: img.height,
                token_offset: offset,
            });
        }
        session
            .prefill_multimodal(tokens, &ffi_imgs, Some(cancel))
            .map(|_| ())
            .map_err(|e| map_status(e, "prefill_multimodal"))
    }

    fn decode(
        &mut self,
        session: &mut Session,
        params: &SamplingParams,
        step: StepOptions<'_>,
        out: &mut [u32],
        cancel: &AtomicU8,
    ) -> Result<DecodeStep, BackendError> {
        let (n, stats) = session
            .decode_step(&raw_params(params, step), out, Some(cancel))
            .map_err(|e| map_status(e, "decode_step"))?;
        Ok(DecodeStep {
            tokens: n as usize,
            drafts_proposed: stats.mtp_drafts_proposed,
            drafts_accepted: stats.mtp_drafts_accepted,
        })
    }
}
