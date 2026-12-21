// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

//! `spule worker`: rank-1 tensor-parallel worker process driven by a rank-0
//! leader (`spule serve` or `spule bench` with `--world-size 2`).

use clap::Args;
use spule_ffi::{Engine, EngineConfig};
use spule_server::engine::log_line;

#[derive(Args, Debug, Clone)]
pub struct WorkerArgs {
    /// Model directory (must match the rank-0 leader's weights and quantization)
    #[arg(long)]
    pub model: String,
    /// Context length in tokens (must match the rank-0 leader)
    #[arg(long, default_value_t = 32768)]
    pub max_context: u32,
    /// MTP draft tokens per decode step (must match the rank-0 leader; 0 disables MTP)
    #[arg(long, default_value_t = 3)]
    pub mtp_drafts: u32,
    /// Use FP16 KV cache instead of FP8 (must match the rank-0 leader)
    #[arg(long)]
    pub kv_fp16: bool,
    /// Disable loading the vision encoder (must match the rank-0 leader)
    #[arg(long)]
    pub no_vision: bool,
    /// Tensor-parallel world size (must be 2)
    #[arg(long, default_value_t = 2)]
    pub world_size: u32,
    /// Worker rank (must be 1)
    #[arg(long, default_value_t = 1)]
    pub rank: u32,
    /// TCP bind address for the RDMA control handshake (e.g. ":29500")
    #[arg(long, default_value = ":29500")]
    pub rdma_peer: String,
    /// Number of RDMA rails (0 = auto-detect)
    #[arg(long, default_value_t = 0)]
    pub rdma_rails: u32,
    /// Directory for this rank's part of the saved session states (needed when the
    /// leader runs with --disk-cache-dir; one directory per model)
    #[arg(long)]
    pub disk_cache_dir: Option<std::path::PathBuf>,
}

use crate::serve::validate_rdma_peer;

impl WorkerArgs {
    pub fn validate(&self) -> Result<(), String> {
        if self.model.trim().is_empty() {
            return Err("--model must be non-empty".into());
        }
        if self.world_size != 2 {
            return Err(format!(
                "spule worker requires --world-size 2 (got {})",
                self.world_size
            ));
        }
        if self.rank != 1 {
            return Err(format!(
                "spule worker requires --rank 1 (got {})",
                self.rank
            ));
        }
        if self.rdma_rails > 2 {
            return Err(format!(
                "--rdma-rails must be 0, 1, or 2 (got {})",
                self.rdma_rails
            ));
        }
        validate_rdma_peer(&self.rdma_peer, false)?;
        if let Some(dir) = &self.disk_cache_dir {
            if dir.as_os_str().is_empty() || dir.to_str().is_none() {
                return Err("--disk-cache-dir must be a non-empty UTF-8 path".into());
            }
        }
        Ok(())
    }

    pub fn engine_config(&self) -> EngineConfig {
        let mut cfg = EngineConfig::new(&self.model);
        cfg.max_context = self.max_context;
        cfg.rank = self.rank;
        cfg.world_size = self.world_size;
        cfg.rdma_peer = Some(self.rdma_peer.trim().to_string());
        cfg.rdma_rails = self.rdma_rails;
        cfg.kv_fp8 = !self.kv_fp16;
        cfg.enable_mtp = self.mtp_drafts > 0;
        cfg.enable_vision = !self.no_vision;
        cfg.mtp_drafts = self.mtp_drafts;
        cfg.disk_cache_dir = self.disk_cache_dir.as_ref().map(|d| d.to_string_lossy().into_owned());
        cfg
    }
}

pub fn run(args: WorkerArgs) -> Result<(), String> {
    args.validate()?;
    let cfg = args.engine_config();
    log_line(&format!(
        "spule worker: rank={}/{} listening on {} (max_context={} mtp_drafts={} kv_fp8={} vision={} rails={})",
        cfg.rank,
        cfg.world_size,
        args.rdma_peer,
        cfg.max_context,
        cfg.mtp_drafts,
        cfg.kv_fp8,
        cfg.enable_vision,
        cfg.rdma_rails
    ));
    Engine::run_worker(&cfg).map_err(|e| format!("worker failed: {e}"))?;
    log_line("spule worker: clean shutdown");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_args() -> WorkerArgs {
        WorkerArgs {
            model: "/models/nemo".into(),
            max_context: 32768,
            mtp_drafts: 3,
            kv_fp16: false,
            no_vision: false,
            world_size: 2,
            rank: 1,
            rdma_peer: ":29500".into(),
            rdma_rails: 0,
            disk_cache_dir: None,
        }
    }

    #[test]
    fn worker_args_validate_and_map_config() {
        let mut args = sample_args();
        args.validate().expect("valid worker args");
        let cfg = args.engine_config();
        assert_eq!(cfg.rank, 1);
        assert_eq!(cfg.world_size, 2);
        assert_eq!(cfg.rdma_peer.as_deref(), Some(":29500"));
        assert!(cfg.kv_fp8);
        assert!(cfg.enable_mtp);
        assert!(cfg.enable_vision);
        assert_eq!(cfg.mtp_drafts, 3);
        assert!(cfg.disk_cache_dir.is_none());

        args.disk_cache_dir = Some("/var/cache/spule-rank1".into());
        args.validate().expect("valid with a disk cache directory");
        assert_eq!(args.engine_config().disk_cache_dir.as_deref(), Some("/var/cache/spule-rank1"));
        args.disk_cache_dir = Some(std::path::PathBuf::new());
        assert!(args.validate().is_err());
        args.disk_cache_dir = None;

        args.kv_fp16 = true;
        args.no_vision = true;
        args.mtp_drafts = 0;
        args.rdma_rails = 2;
        let cfg = args.engine_config();
        assert!(!cfg.kv_fp8);
        assert!(!cfg.enable_mtp);
        assert!(!cfg.enable_vision);
        assert_eq!(cfg.rdma_rails, 2);
    }

    #[test]
    fn worker_args_reject_invalid_rank_world_or_peer() {
        let mut args = sample_args();
        args.world_size = 1;
        assert!(args.validate().is_err());

        let mut args = sample_args();
        args.rank = 0;
        assert!(args.validate().is_err());

        let mut args = sample_args();
        args.rdma_peer = "   ".into();
        assert!(args.validate().is_err());

        let mut args = sample_args();
        args.model = String::new();
        assert!(args.validate().is_err());

        let mut args = sample_args();
        args.rdma_rails = 3;
        assert!(args.validate().is_err());

        let mut args = sample_args();
        args.rdma_peer = "no_colon_port".into();
        assert!(args.validate().is_err());

        let mut args = sample_args();
        args.rdma_peer = ":0".into();
        assert!(args.validate().is_err());

        let mut args = sample_args();
        args.rdma_peer = "  :29500  ".into();
        args.validate().expect("trimmed peer valid");
        assert_eq!(args.engine_config().rdma_peer.as_deref(), Some(":29500"));
    }
}
