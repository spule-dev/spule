// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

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
    /// Run engine benchmarks (M0 stub)
    Bench {
        #[arg(long, default_value = "stub://m0")]
        model: String,
    },
    /// Start OpenAI-compatible HTTP server (planned for M5)
    Serve {
        #[arg(long)]
        model: String,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8102)]
        port: u16,
    },
}

fn format_version(v: u32) -> String {
    format!("{}.{}.{}", (v >> 16) & 0xFFFF, (v >> 8) & 0xFF, v & 0xFF)
}

fn run_inspect(model: Option<String>, do_selftest: bool) -> Result<(), String> {
    let ver = api_version();
    println!("spule: api_version={} (0x{ver:08x})", format_version(ver));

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

fn run_bench(model: String) -> Result<(), String> {
    let mut engine =
        Engine::open(&EngineConfig::new(&model)).map_err(|e| format!("open({model}) failed: {e}"))?;
    let info = engine.info().map_err(|e| format!("info failed: {e}"))?;
    let mut session = engine
        .create_session()
        .map_err(|e| format!("create_session failed: {e}"))?;
    session.reset().map_err(|e| format!("reset failed: {e}"))?;
    println!(
        "bench (M0 stub): opened \"{}\" (type={}, vocab_size={}, max_context={}) — EXL3 benchmarks arrive in M1-M3",
        info.model_name, info.model_type, info.vocab_size, info.max_context
    );
    Ok(())
}

fn run_serve(model: String, host: String, port: u16) -> Result<(), String> {
    println!(
        "serve (M0 stub): model=\"{model}\" bind={host}:{port} — HTTP/SSE server is planned for M5"
    );
    Err("not implemented in M0".to_string())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let res = match cli.command {
        Commands::Inspect {
            model,
            hip_selftest,
        } => run_inspect(model, hip_selftest),
        Commands::Bench { model } => run_bench(model),
        Commands::Serve { model, host, port } => run_serve(model, host, port),
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
