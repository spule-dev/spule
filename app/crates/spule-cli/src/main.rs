// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

mod backend;
mod bench;
mod serve;
mod worker;

use clap::{Parser, Subcommand};
use spule_ffi::{api_version, hip_selftest, probe_device, Engine, EngineConfig, SPULE_HIP_SELFTEST_MAGIC};
use std::process::ExitCode;

const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;

#[derive(Parser)]
#[command(name = "spule", version, about = "Standalone EXL3 inference engine for AMD Strix Halo")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect runtime ABI, GPU device, and optionally a model path
    Inspect {
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        hip_selftest: bool,
    },
    /// Measure prefill, decode and prefix-cache reuse through the serving path
    Bench(bench::BenchArgs),
    /// Start the OpenAI-compatible HTTP server (/v1/chat/completions, /v1/models)
    Serve(Box<serve::ServeArgs>),
    /// Run a rank-1 tensor-parallel worker node over RDMA
    Worker(worker::WorkerArgs),
}

fn format_version(v: u32) -> String {
    format!("{}.{}.{}", (v >> 16) & 0xFFFF, (v >> 8) & 0xFF, v & 0xFF)
}

fn run_inspect(model: Option<String>, do_selftest: bool) -> Result<(), String> {
    let ver = api_version();
    println!(
        "spule: version={} api_version={} (0x{ver:08x})",
        env!("CARGO_PKG_VERSION"),
        format_version(ver)
    );

    let dev = probe_device().map_err(|e| format!("probe_device failed: {e}"))?;
    println!(
        "device: count={} active={} name=\"{}\" arch=\"{}\" cus={} warp={} total={:.2} GiB free={:.2} GiB hip={} rdma={}",
        dev.device_count,
        dev.active_device,
        dev.device_name,
        dev.gcn_arch_name,
        dev.compute_units,
        dev.warp_size,
        dev.total_memory_bytes as f64 / BYTES_PER_GIB,
        dev.free_memory_bytes as f64 / BYTES_PER_GIB,
        dev.has_hip,
        dev.has_rdma
    );

    if do_selftest {
        let magic = hip_selftest().map_err(|e| format!("hip_selftest failed: {e}"))?;
        if magic != SPULE_HIP_SELFTEST_MAGIC {
            return Err(format!(
                "hip_selftest magic mismatch: got 0x{magic:08x}, expected 0x{SPULE_HIP_SELFTEST_MAGIC:08x}"
            ));
        }
        println!("hip_selftest: ok (magic=0x{magic:08x})");
    }

    if let Some(model_path) = model {
        let engine = Engine::open(&EngineConfig::new(&model_path))
            .map_err(|e| format!("open({model_path}) failed: {e}"))?;
        let info = engine.info().map_err(|e| format!("info failed: {e}"))?;
        println!(
            "model: name=\"{}\" type=\"{}\" vocab_size={} max_context={} rank={}/{} kv_fp8={} has_mtp={} has_vision={} has_rdma={}",
            info.model_name,
            info.model_type,
            info.vocab_size,
            info.max_context,
            info.rank,
            info.world_size,
            info.kv_fp8,
            info.has_mtp,
            info.has_vision,
            info.has_rdma
        );
    }

    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    if let Err(msg) = spule_ffi::check_core_abi() {
        eprintln!("error: {msg}");
        return ExitCode::FAILURE;
    }
    let res = match cli.command {
        Commands::Inspect {
            model,
            hip_selftest,
        } => run_inspect(model, hip_selftest),
        Commands::Bench(args) => bench::run(args),
        Commands::Serve(args) => serve::run(*args),
        Commands::Worker(args) => worker::run(args),
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_version_matches_workspace_package() {
        let err = Cli::try_parse_from(["spule", "--version"])
            .err()
            .expect("--version should exit with DisplayVersion");
        assert_eq!(err.kind(), clap::error::ErrorKind::DisplayVersion);
        assert_eq!(
            err.to_string(),
            format!("spule {}\n", env!("CARGO_PKG_VERSION"))
        );
    }

    #[test]
    fn cli_parses_tp2_serve_bench_and_worker() {
        let cli = Cli::try_parse_from([
            "spule",
            "serve",
            "--model",
            "/models/nemo",
            "--world-size",
            "2",
            "--rdma-peer",
            "node2:29500",
            "--rdma-rails",
            "2",
            "--kv-fp16",
            "--port",
            "8101",
        ])
        .expect("parse serve tp2");
        let Commands::Serve(args) = cli.command else {
            panic!("expected serve");
        };
        args.engine.validate().expect("valid tp2 serve");
        let cfg = args.engine.engine_config();
        assert_eq!(cfg.world_size, 2);
        assert_eq!(cfg.rank, 0);
        assert_eq!(cfg.rdma_peer.as_deref(), Some("node2:29500"));
        assert_eq!(cfg.rdma_rails, 2);
        assert!(!cfg.kv_fp8);
        assert!(cfg.enable_vision);
        assert_eq!(args.port, 8101);

        let cli_novis = Cli::try_parse_from([
            "spule",
            "serve",
            "--model",
            "/models/nemo",
            "--no-vision",
        ])
        .expect("parse serve no-vision");
        let Commands::Serve(nv_args) = cli_novis.command else {
            panic!("expected serve");
        };
        assert!(!nv_args.engine.engine_config().enable_vision);
        assert!(nv_args.disk_cache_dir.is_none());
        assert_eq!(serve::disk_cache_bytes(&nv_args), Ok(0));
        assert_eq!((nv_args.prefix_cache_max_gb, nv_args.memory_reserve_gb), (12.0, 6.0));
        assert_eq!(serve::gib_bytes("--x", 0.5), Ok(1 << 29));
        assert_eq!(serve::gib_bytes("--x", 0.0), Ok(0));
        assert!(serve::gib_bytes("--x", -1.0).is_err());
        assert!(serve::gib_bytes("--x", f64::NAN).is_err());

        let cli_disk = Cli::try_parse_from([
            "spule",
            "serve",
            "--model",
            "/models/nemo",
            "--disk-cache-dir",
            "/var/cache/spule",
            "--disk-cache-max-gb",
            "8",
        ])
        .expect("parse serve disk cache");
        let Commands::Serve(mut disk_args) = cli_disk.command else {
            panic!("expected serve");
        };
        assert_eq!(serve::disk_cache_bytes(&disk_args), Ok(8 << 30));
        disk_args.disk_cache_max_gb = 0.0;
        assert!(serve::disk_cache_bytes(&disk_args).is_err());
        disk_args.disk_cache_max_gb = f64::NAN;
        assert!(serve::disk_cache_bytes(&disk_args).is_err());
        disk_args.disk_cache_max_gb = 0.5;
        assert_eq!(serve::disk_cache_bytes(&disk_args), Ok(1 << 29));
        disk_args.disk_cache_dir = Some(std::path::PathBuf::new());
        assert!(serve::disk_cache_bytes(&disk_args).is_err());

        let cli = Cli::try_parse_from([
            "spule",
            "bench",
            "--model",
            "/models/nemo",
            "--world-size",
            "2",
            "--rdma-peer",
            "node2:29500",
        ])
        .expect("parse bench tp2");
        let Commands::Bench(args) = cli.command else {
            panic!("expected bench");
        };
        args.engine.validate().expect("valid tp2 bench");

        let cli = Cli::try_parse_from([
            "spule",
            "worker",
            "--model",
            "/models/nemo",
            "--rdma-peer",
            ":29500",
        ])
        .expect("parse worker");
        let Commands::Worker(args) = cli.command else {
            panic!("expected worker");
        };
        args.validate().expect("valid worker");
        assert_eq!(args.world_size, 2);
        assert_eq!(args.rank, 1);
    }

    #[test]
    fn serve_rejects_pathological_queue_values() {
        let parse = |flag: &str, value: &str| {
            Cli::try_parse_from(["spule", "serve", "--model", "/m", flag, value]).map(|_| ())
        };
        assert!(parse("--max-active", "0").is_err());
        assert!(parse("--max-active", "65").is_err());
        assert!(parse("--max-active", "64").is_ok());
        assert!(parse("--prefill-slice", "1").is_err());
        assert!(parse("--prefill-slice", "256").is_ok());
        assert!(parse("--queue", "1025").is_err());
        assert!(parse("--queue", "0").is_ok());
        assert!(parse("--max-queue-wait", "0").is_ok());
    }

    #[test]
    fn engine_args_reject_misconfigured_tp() {
        let cli = Cli::try_parse_from(["spule", "serve", "--model", "/m", "--world-size", "2"])
            .expect("parse");
        let Commands::Serve(args) = cli.command else {
            panic!("expected serve");
        };
        assert!(args.engine.validate().is_err());

        let cli = Cli::try_parse_from([
            "spule",
            "serve",
            "--model",
            "/m",
            "--rdma-peer",
            "node2:29500",
        ])
        .expect("parse");
        let Commands::Serve(args) = cli.command else {
            panic!("expected serve");
        };
        assert!(args.engine.validate().is_err());

        let cli = Cli::try_parse_from(["spule", "serve", "--model", "/m", "--world-size", "4"])
            .expect("parse");
        let Commands::Serve(args) = cli.command else {
            panic!("expected serve");
        };
        assert!(args.engine.validate().is_err());

        for bad in [
            vec!["spule", "serve", "--model", "", "--world-size", "1"],
            vec!["spule", "serve", "--model", "/m", "--world-size", "0"],
            vec!["spule", "serve", "--model", "/m", "--world-size", "1", "--rdma-rails", "1"],
            vec!["spule", "serve", "--model", "/m", "--world-size", "2", "--rdma-peer", "   "],
            vec!["spule", "serve", "--model", "/m", "--world-size", "2", "--rdma-peer", ":29500"],
            vec!["spule", "serve", "--model", "/m", "--world-size", "2", "--rdma-peer", "node2:0"],
            vec!["spule", "serve", "--model", "/m", "--world-size", "2", "--rdma-peer", "node2:29500", "--rdma-rails", "3"],
        ] {
            let cli = Cli::try_parse_from(bad).expect("parse bad case");
            let Commands::Serve(args) = cli.command else {
                panic!("expected serve");
            };
            assert!(args.engine.validate().is_err());
        }

        let cli = Cli::try_parse_from([
            "spule",
            "bench",
            "--model",
            "/m",
            "--world-size",
            "2",
            "--rdma-peer",
            " node2:29500 ",
            "--rdma-rails",
            "2",
        ])
        .expect("parse bench tp2");
        let Commands::Bench(args) = cli.command else {
            panic!("expected bench");
        };
        args.engine.validate().expect("valid bench tp2");
        let cfg = args.engine.engine_config();
        assert_eq!(cfg.world_size, 2);
        assert_eq!(cfg.rank, 0);
        assert_eq!(cfg.rdma_peer.as_deref(), Some("node2:29500"));
        assert_eq!(cfg.rdma_rails, 2);
    }
}
