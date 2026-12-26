// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

//! The serving layer's `Backend` on top of the C ABI.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::AtomicU8;
use std::time::SystemTime;

use spule_ffi::{
    probe_device, Engine, EngineConfig, ImageInput, Session, SpuleSamplingParams, Status, SPULE_MAX_STOP_TOKENS,
    SPULE_SAMPLING_FLAG_RESEED,
};
use spule_server::backend::{
    Backend, BackendError, DecodeStep, ModelInfo, PreparedImage, SamplingParams, StepOptions,
};
use spule_server::disk_cache::{file_name, key_from_file_name, SnapshotKey};

/// Largest number of tokens one MTP verify step returns (`kMaxVerifyTokens` in the core).
const MAX_VERIFY_TOKENS: u32 = 8;

/// Prompt tokens per prefill step. A step is what a short request waits for next to a long
/// prompt. NemoChonk-Flash ("mistral_large5") on TP=2: 2.6 s at 2048 against 5.8 s at 4096,
/// for 7 % less prefill speed. The others stay at 4096, the smallest call that TP=2 runs as
/// two overlapped micro-batches.
fn default_prefill_slice(model_type: &str) -> usize {
    match model_type {
        "mistral_large5" => 2048,
        _ => 4096,
    }
}

pub struct FfiBackend {
    engine: Engine,
    info: ModelInfo,
    /// Rank 0's snapshot directory (the core writes it; this lists it).
    disk_cache_dir: Option<PathBuf>,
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
            prefill_slice: default_prefill_slice(&raw.model_type),
        };
        Ok(Self {
            engine,
            info,
            disk_cache_dir: cfg.disk_cache_dir.as_ref().map(PathBuf::from),
        })
    }

    fn snapshot_dir(&self) -> Result<&PathBuf, BackendError> {
        self.disk_cache_dir
            .as_ref()
            .ok_or_else(|| BackendError::Unsupported("no --disk-cache-dir".into()))
    }

    pub fn engine(&self) -> &Engine {
        &self.engine
    }
}

/// `MemAvailable` of `/proc/meminfo`, in bytes.
fn mem_available(meminfo: &str) -> Option<u64> {
    let line = meminfo.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?;
    let kib: u64 = line.trim().strip_suffix("kB")?.trim().parse().ok()?;
    kib.checked_mul(1024)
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

/// Snapshot calls: a miss is `NotFound`, a missing directory (on any rank) `Unsupported`,
/// and an I/O error costs the call, not the engine.
fn map_snapshot_status(st: Status, what: &str) -> BackendError {
    match st {
        Status::NotFound => BackendError::NotFound(format!("{what}: {st}")),
        Status::NotImplemented => BackendError::Unsupported(format!(
            "{what}: a rank has no snapshot directory (--disk-cache-dir on serve and worker)"
        )),
        Status::Io => BackendError::InvalidArgument(format!("{what}: {st}")),
        other => map_status(other, what),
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

    fn reserve(&mut self, session: &mut Session, n_tokens: usize) -> Result<(), BackendError> {
        session.reserve(n_tokens).map_err(|e| map_status(e, "session_reserve"))
    }

    fn arm_prefix_forks(&mut self, session: &mut Session, at: &[u32]) -> Result<Option<Vec<Session>>, BackendError> {
        match self.engine.arm_prefix_forks(session, at) {
            Ok(forks) => Ok(Some(forks)),
            Err(Status::NotImplemented) => Ok(None),
            Err(e) => Err(map_status(e, "arm_prefix_forks")),
        }
    }

    fn session_bytes(&self, session: &Session) -> u64 {
        session.bytes()
    }

    fn state_bytes(&self, n_tokens: usize) -> u64 {
        self.engine.state_bytes(n_tokens)
    }

    fn release_unused(&mut self) {
        self.engine.release_unused();
    }

    fn pending_write_bytes(&self) -> u64 {
        self.engine.snapshot_pending_bytes()
    }

    fn can_write_now(&self, session: &Session) -> bool {
        // With an empty queue the save itself decides (the state may be larger than the queue).
        self.engine.snapshot_pending_bytes() == 0 || session.bytes() <= self.engine.snapshot_room_bytes()
    }

    /// The least of what the GPU can still map and what the host has left: device memory is
    /// host memory here, and either can run out first. This rank only.
    fn memory_available(&self) -> Option<u64> {
        let device = probe_device().ok().map(|d| d.free_memory_bytes).filter(|&b| b > 0);
        let host = fs::read_to_string("/proc/meminfo").ok().and_then(|s| mem_available(&s));
        [device, host].into_iter().flatten().min()
    }

    fn session_ready(&self, session: &Session) -> bool {
        session.ready()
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

    fn save_session(&mut self, session: &Session, key: &SnapshotKey, meta: &[u8]) -> Result<u64, BackendError> {
        session
            .save(key, meta)
            .map_err(|e| map_snapshot_status(e, "session_save"))
    }

    fn load_session(&mut self, session: &mut Session, key: &SnapshotKey, meta: &[u8]) -> Result<(), BackendError> {
        session
            .load_into(key, meta)
            .map_err(|e| map_snapshot_status(e, "session_load_into"))
    }

    fn list_snapshots(&mut self) -> Result<Vec<(SnapshotKey, SystemTime)>, BackendError> {
        let dir = self.snapshot_dir()?;
        let entries = std::fs::read_dir(dir)
            .map_err(|e| BackendError::Unsupported(format!("reading {}: {e}", dir.display())))?;
        let mut files = Vec::new();
        for entry in entries.flatten() {
            let Some(key) = entry.file_name().to_str().and_then(key_from_file_name) else {
                continue;
            };
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if meta.is_file() {
                files.push((key, meta.modified().unwrap_or(SystemTime::UNIX_EPOCH)));
            }
        }
        Ok(files)
    }

    fn snapshot_meta(&mut self, key: &SnapshotKey) -> Result<(Vec<u8>, u64), BackendError> {
        self.engine
            .snapshot_meta(key)
            .map_err(|e| map_snapshot_status(e, "snapshot_meta"))
    }

    fn touch_snapshot(&mut self, key: &SnapshotKey) {
        if let Ok(dir) = self.snapshot_dir() {
            if let Ok(file) = std::fs::File::options().write(true).open(dir.join(file_name(key))) {
                let _ = file.set_modified(SystemTime::now());
            }
        }
    }

    fn prune_snapshots(&mut self, keep: &[SnapshotKey]) -> Result<(), BackendError> {
        self.engine
            .prune_snapshots(keep)
            .map_err(|e| map_snapshot_status(e, "snapshot_prune"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_available_host_memory() {
        let s = "MemTotal:       130000000 kB\nMemFree:  1 kB\nMemAvailable:   50471476 kB\n";
        assert_eq!(super::mem_available(s), Some(50_471_476 * 1024));
        assert_eq!(super::mem_available("MemFree: 1 kB\n"), None);
    }

    #[test]
    fn flash_prefills_in_smaller_steps() {
        assert_eq!(default_prefill_slice("mistral_large5"), 2048);
        assert_eq!(default_prefill_slice("nemochonk"), 4096);
        assert_eq!(default_prefill_slice(""), 4096);
    }
}
