// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

//! `spule serve`: the OpenAI-compatible HTTP server.

use std::future::IntoFuture;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::serve::ListenerExt;
use axum::Router;
use clap::Args;
use serde_json::{Map, Value};
use spule_ffi::{EngineConfig, SPULE_MAX_STOP_TOKENS};
use spule_server::backend::Backend;
use spule_server::engine::{self, log_line, EngineHandle, EngineState};
use spule_server::modeldir::{default_model_name, load_serving_files_with_model_dir};
use spule_server::server::{router, AppState, ServerConfig};

use crate::backend::FfiBackend;

/// How long open requests may continue after Ctrl-C or SIGTERM.
const SHUTDOWN_GRACE: Duration = Duration::from_secs(3);
/// How long to wait at exit for the engine thread to free the GPU.
const ENGINE_STOP: Duration = Duration::from_secs(30);

#[derive(Args, Debug, Clone)]
pub struct EngineArgs {
    /// Model directory (EXL3 weights, tokenizer.json, chat template)
    #[arg(long)]
    pub model: String,
    /// Directory with tokenizer.json, tokenizer_config.json, the chat template and
    /// generation_config.json, if not the model directory
    #[arg(long)]
    pub tokenizer: Option<PathBuf>,
    /// Context length in tokens (a session's KV cache grows on demand up to this
    /// length, so a long limit costs memory only for sessions that use it)
    #[arg(long, default_value_t = 32768)]
    pub max_context: u32,
    /// MTP draft tokens per decode step (0 disables MTP; greedy requests with a
    /// repeat penalty decode one token per step)
    #[arg(long, default_value_t = 3)]
    pub mtp_drafts: u32,
    /// Use FP16 KV cache instead of FP8
    #[arg(long)]
    pub kv_fp16: bool,
    /// Disable loading the vision encoder even when the model supports images
    #[arg(long)]
    pub no_vision: bool,
    /// Tensor-parallel world size (1 = single node, 2 = 2-node RDMA TP)
    #[arg(long, default_value_t = 1)]
    pub world_size: u32,
    /// Peer TCP control address for TP=2 (e.g. "host:29500")
    #[arg(long)]
    pub rdma_peer: Option<String>,
    /// Number of RDMA rails for TP=2 (0 = auto-detect)
    #[arg(long, default_value_t = 0)]
    pub rdma_rails: u32,
}

pub(crate) fn validate_rdma_peer(peer: &str, require_host: bool) -> Result<&str, String> {
    let s = peer.trim();
    if s.is_empty() {
        return Err(if require_host {
            "--rdma-peer must be non-empty (expected <host>:<port>)".into()
        } else {
            "--rdma-peer must be non-empty (expected :port or <host>:<port>)".into()
        });
    }
    let Some((host, port_s)) = s.rsplit_once(':') else {
        return Err(format!(
            "invalid --rdma-peer \"{s}\" (expected {}:port)",
            if require_host { "<host>" } else { "[host]" }
        ));
    };
    if require_host && host.is_empty() {
        return Err(format!("--rdma-peer \"{s}\" requires a non-empty host on rank 0"));
    }
    if host.chars().any(char::is_whitespace) {
        return Err(format!("invalid --rdma-peer \"{s}\": whitespace in host"));
    }
    let port: u16 = port_s
        .parse()
        .map_err(|_| format!("invalid --rdma-peer \"{s}\": bad port \"{port_s}\""))?;
    if port == 0 {
        return Err(format!("invalid --rdma-peer \"{s}\": port must be 1..=65535"));
    }
    Ok(s)
}

impl EngineArgs {
    pub fn validate(&self) -> Result<(), String> {
        if self.model.trim().is_empty() {
            return Err("--model must be non-empty".into());
        }
        if self.world_size != 1 && self.world_size != 2 {
            return Err(format!(
                "--world-size must be 1 or 2 (got {})",
                self.world_size
            ));
        }
        if self.rdma_rails > 2 {
            return Err(format!(
                "--rdma-rails must be 0, 1, or 2 (got {})",
                self.rdma_rails
            ));
        }
        if self.world_size == 2 {
            let Some(peer) = self.rdma_peer.as_deref() else {
                return Err("--world-size 2 requires --rdma-peer <host:port>".into());
            };
            validate_rdma_peer(peer, true)?;
        }
        if self.world_size == 1 {
            if self.rdma_peer.is_some() {
                return Err("--rdma-peer requires --world-size 2".into());
            }
            if self.rdma_rails > 0 {
                return Err("--rdma-rails requires --world-size 2".into());
            }
        }
        Ok(())
    }
    pub fn files_dir(&self) -> PathBuf {
        self.tokenizer
            .clone()
            .unwrap_or_else(|| PathBuf::from(&self.model))
    }

    /// The model id to report: from the model directory, else the one derived
    /// from the files directory.
    pub fn model_name(&self, files_name: &str) -> String {
        let model = Path::new(&self.model);
        if !self.model.contains("://") && model.is_dir() {
            default_model_name(model)
        } else {
            files_name.to_string()
        }
    }

    pub fn engine_config(&self) -> EngineConfig {
        let mut cfg = EngineConfig::new(&self.model);
        cfg.max_context = self.max_context;
        cfg.rank = 0;
        cfg.world_size = self.world_size;
        cfg.rdma_peer = self.rdma_peer.as_deref().map(|p| p.trim().to_string());
        cfg.rdma_rails = self.rdma_rails;
        cfg.kv_fp8 = !self.kv_fp16;
        cfg.enable_mtp = self.mtp_drafts > 0;
        cfg.enable_vision = !self.no_vision;
        cfg.mtp_drafts = self.mtp_drafts;
        cfg
    }
}

#[derive(Args, Debug, Clone)]
pub struct ServeArgs {
    #[command(flatten)]
    pub engine: EngineArgs,
    /// Address to listen on (anything but a loopback address exposes the API to
    /// the network)
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    #[arg(long, default_value_t = 8102)]
    pub port: u16,
    /// Model id reported by /v1/models (default: from the model directory)
    #[arg(long)]
    pub served_model_name: Option<String>,
    /// Extra model id /v1/models also reports (repeatable), e.g. a fixed name clients keep
    /// when the model behind the server changes
    #[arg(long = "model-alias", value_name = "ID")]
    pub model_aliases: Vec<String>,
    /// Saved session states for prompt-prefix reuse (0 disables the cache)
    #[arg(long, default_value_t = 8)]
    pub prefix_cache_slots: usize,
    /// Most memory those states may hold, in GiB (0: no limit but the slots). A state of a
    /// long conversation takes over 1 GiB. The other TP rank needs the same
    #[arg(long, default_value_t = 12.0)]
    pub prefix_cache_max_gb: f64,
    /// Memory to leave free for the rest of the machine, in GiB: saved states go when less is
    /// left, all but the last used one (0: only when an allocation fails). With --world-size 2
    /// only this machine is watched; the worker's is bounded by --prefix-cache-max-gb
    #[arg(long, default_value_t = 6.0)]
    pub memory_reserve_gb: f64,
    /// Snapshot interval inside long prompts, in tokens (0 disables snapshots)
    #[arg(long, default_value_t = 4096)]
    pub prefix_block: usize,
    /// Finer interval for a second snapshot near the end of a long prompt, in tokens
    /// (0 disables it; needs 4 or more cache slots)
    #[arg(long, default_value_t = 256)]
    pub prefix_fine_block: usize,
    /// Fewest new prompt tokens worth a snapshot (raised automatically to twice
    /// the measured cost of a session fork)
    #[arg(long, default_value_t = 128)]
    pub prefix_min_tokens: usize,
    /// Requests that may wait while --max-active ones run
    #[arg(long, default_value_t = 16, value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(0..=1024))]
    pub queue: usize,
    /// Requests computed at the same time, time-sliced step by step (1: one after the
    /// other). Interactive requests get three times the GPU share of background ones
    /// (header x-spule-priority: background, or "service_tier": "flex")
    #[arg(long, default_value_t = 4, value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..=64))]
    pub max_active: usize,
    /// Prompt tokens prefilled per step (other requests wait for one slice, up to twice as
    /// long at the end of a prompt or before a snapshot point); the same alone or not, so
    /// results do not depend on the load. A slice above the core's chunk
    /// (SPULE_PREFILL_CHUNK, 8192) runs as several chunks in one step.
    /// Default: 2048 for NemoChonk-Flash, 4096 for other models
    #[arg(long, value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(256..))]
    pub prefill_slice: Option<usize>,
    /// Seconds a request may wait in the queue before it is refused (0: no limit)
    #[arg(long, default_value_t = 300)]
    pub max_queue_wait: u64,
    /// Directory for saved session states on disk, the second tier of the prefix cache
    /// (states that leave memory, and all of them at shutdown; the next start loads them).
    /// Use one directory per model: other snapshot files there are deleted. With
    /// --world-size 2 the worker needs its own --disk-cache-dir too
    #[arg(long)]
    pub disk_cache_dir: Option<PathBuf>,
    /// Size budget of --disk-cache-dir, in GiB (least recently used states go first)
    #[arg(long, default_value_t = 32.0)]
    pub disk_cache_max_gb: f64,
    /// reasoning_effort for requests that do not set one ("null" leaves it out)
    #[arg(long)]
    pub reasoning_effort: Option<String>,
    /// Largest accepted request body, in MiB
    #[arg(long, default_value_t = 32)]
    pub max_body_mib: usize,
    /// Bearer token required on every request but /health (default: the
    /// SPULE_API_KEY environment variable, if set)
    #[arg(long)]
    pub api_key: Option<String>,
    /// Web origin whose pages may call the API, besides local pages (repeatable;
    /// "*" allows any)
    #[arg(long = "allow-origin")]
    pub allow_origins: Vec<String>,
    /// No per-request log lines
    #[arg(long)]
    pub quiet: bool,
}

/// Starts the engine thread; the model loads in the background.
pub fn start_engine(
    args: &EngineArgs,
    disk_cache_dir: Option<&Path>,
    name: String,
    tokenizer: Arc<spule_server::tokenizer::TextTokenizer>,
    config: engine::EngineConfig,
) -> EngineHandle {
    let mut cfg = args.engine_config();
    cfg.disk_cache_dir = disk_cache_dir.map(|d| d.to_string_lossy().into_owned());
    let (max_active, prefill_slice) = (config.max_active, config.prefill_slice);
    let (slots, cache_bytes, reserve) = (config.prefix_cache_slots, config.prefix_cache_bytes, config.memory_reserve);
    EngineHandle::start(
        move || {
            let t0 = Instant::now();
            let backend = FfiBackend::open(&cfg, name)?;
            let info = backend.info();
            // This runs on the engine thread: log_line never panics on a broken stderr.
            log_line(&format!(
                "model ready after {:.1}s: max_context={} mtp={} (up to {} tokens per step) vision={}",
                t0.elapsed().as_secs_f64(),
                info.max_context,
                info.has_mtp,
                info.max_tokens_per_step,
                info.has_vision
            ));
            if let Ok(raw) = backend.engine().info() {
                log_line(&format!(
                    "  weights {:.1} GiB, pool {:.1} GiB, kv_fp8={}, tp={}/{}",
                    raw.weight_bytes as f64 / f64::from(1u32 << 30),
                    raw.pool_bytes as f64 / f64::from(1u32 << 30),
                    raw.kv_fp8,
                    raw.rank,
                    raw.world_size
                ));
            }
            log_line(&format!(
                "  up to {max_active} requests at a time, {} prompt tokens per prefill step",
                prefill_slice.unwrap_or(info.prefill_slice)
            ));
            let gib = |b: u64| b as f64 / f64::from(1u32 << 30);
            log_line(&format!(
                "  prefix cache: up to {slots} states{}, {:.1} GiB of memory kept free (now {:.1} GiB free)",
                cache_bytes.map_or(String::new(), |b| format!(" and {:.1} GiB", gib(b))),
                gib(reserve),
                backend.memory_available().map_or(f64::NAN, gib)
            ));
            // Below the reserve plus a few states of a medium conversation, most reuse is gone.
            if slots > 0 && reserve > 0 && backend.memory_available().is_some_and(|b| b < reserve + (2 << 30)) {
                log_line("warning: little free memory: the prefix cache keeps few states (see --memory-reserve-gb)");
            }
            Ok(backend)
        },
        tokenizer,
        config,
    )
}

fn is_loopback(host: &str) -> bool {
    host.eq_ignore_ascii_case("localhost")
        || host
            .trim_matches(['[', ']'])
            .parse::<IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// A size in GiB given as `flag`, in bytes (0 allowed).
pub(crate) fn gib_bytes(flag: &str, gb: f64) -> Result<u64, String> {
    if !gb.is_finite() || !(0.0..=1.0e6).contains(&gb) {
        return Err(format!("{flag} must be a size in GiB or 0 (got {gb})"));
    }
    Ok((gb * f64::from(1u32 << 30)) as u64)
}

/// The disk budget in bytes (0 without a directory).
pub(crate) fn disk_cache_bytes(args: &ServeArgs) -> Result<u64, String> {
    let Some(dir) = &args.disk_cache_dir else {
        return Ok(0);
    };
    if dir.as_os_str().is_empty() || dir.to_str().is_none() {
        return Err("--disk-cache-dir must be a non-empty UTF-8 path".into());
    }
    let gb = args.disk_cache_max_gb;
    if !gb.is_finite() || gb <= 0.0 || gb > 1.0e6 {
        return Err(format!("--disk-cache-max-gb must be a positive size in GiB (got {gb})"));
    }
    Ok((gb * f64::from(1u32 << 30)) as u64)
}

pub fn run(args: ServeArgs) -> Result<(), String> {
    args.engine.validate()?;
    let disk_cache_bytes = disk_cache_bytes(&args)?;
    let prefix_cache_bytes = gib_bytes("--prefix-cache-max-gb", args.prefix_cache_max_gb)?;
    let memory_reserve = gib_bytes("--memory-reserve-gb", args.memory_reserve_gb)?;
    let files_dir = args.engine.files_dir();
    let model_dir = {
        let p = Path::new(&args.engine.model);
        if !args.engine.model.contains("://") && p.is_dir() {
            p.to_path_buf()
        } else {
            files_dir.clone()
        }
    };
    let files = load_serving_files_with_model_dir(&files_dir, &model_dir)?;
    for warning in &files.warnings {
        log_line(&format!("warning: {warning}"));
    }
    if files.eos.len() > SPULE_MAX_STOP_TOKENS {
        // The server still stops on every one; the core just runs a speculative step past
        // the extra ones, and the state it leaves then no longer matches the next prompt.
        log_line(&format!(
            "warning: the model has {} stop tokens, but the core checks only the first {SPULE_MAX_STOP_TOKENS} inside a step",
            files.eos.len()
        ));
    }
    let name = args
        .served_model_name
        .clone()
        .unwrap_or_else(|| args.engine.model_name(&files.name));
    let mut aliases: Vec<String> = Vec::new();
    for a in &args.model_aliases {
        if a.is_empty() || a.chars().any(|c| c.is_whitespace() || c.is_control()) {
            return Err(format!("invalid --model-alias '{a}'"));
        }
        if *a != name && !aliases.contains(a) {
            aliases.push(a.clone());
        }
    }
    if !aliases.is_empty() {
        log_line(&format!("model aliases: {}", aliases.join(", ")));
    }

    let mut default_kwargs = Map::new();
    if let Some(effort) = &args.reasoning_effort {
        let value = if effort == "null" {
            Value::Null
        } else {
            Value::String(effort.clone())
        };
        default_kwargs.insert("reasoning_effort".into(), value);
    }
    let api_key = args
        .api_key
        .clone()
        .or_else(|| std::env::var("SPULE_API_KEY").ok())
        .filter(|k| !k.is_empty());
    let loopback = is_loopback(&args.host);
    if !loopback && api_key.is_none() {
        log_line(&format!(
            "warning: listening on {} without an API key: anyone who can reach the port can use the model",
            args.host
        ));
    }

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_name("spule-http")
        .build()
        .map_err(|e| format!("tokio runtime: {e}"))?;
    // Bind HTTP listener BEFORE starting the engine thread so EADDRINUSE / bad --host exits
    // immediately without initiating RDMA handshakes or leaving a TP=2 worker wedged.
    let listener = runtime
        .block_on(tokio::net::TcpListener::bind((args.host.as_str(), args.port)))
        .map_err(|e| format!("bind {}:{}: {e}", args.host, args.port))?;

    let engine = start_engine(
        &args.engine,
        args.disk_cache_dir.as_deref(),
        name.clone(),
        Arc::clone(&files.tokenizer),
        engine::EngineConfig {
            prefix_cache_slots: args.prefix_cache_slots,
            prefix_cache_bytes: (prefix_cache_bytes > 0).then_some(prefix_cache_bytes),
            memory_reserve,
            snapshot_block: args.prefix_block,
            snapshot_fine_block: args.prefix_fine_block,
            snapshot_min_tokens: args.prefix_min_tokens,
            queue_capacity: args.queue.max(1),
            max_active: args.max_active,
            prefill_slice: args.prefill_slice,
            max_queue_wait: (args.max_queue_wait > 0).then(|| Duration::from_secs(args.max_queue_wait)),
            log_requests: !args.quiet,
            disk_cache_bytes,
            ..engine::EngineConfig::default()
        },
    );
    let prompts = if args.engine.no_vision {
        files.prompts.without_vision()
    } else {
        files.prompts
    };
    let state = AppState::new(
        engine.clone(),
        prompts,
        ServerConfig {
            model_name: name.clone(),
            model_aliases: aliases,
            defaults: files.defaults,
            eos: files.eos,
            default_kwargs,
            max_body_bytes: args.max_body_mib.saturating_mul(1 << 20),
            api_key,
            allowed_origins: args.allow_origins.clone(),
            loopback_only: loopback,
        },
    );
    let app = router(state);

    let result = runtime.block_on(serve(listener, &name, app, engine));
    // Prompt builds still running are not waited for.
    runtime.shutdown_timeout(Duration::from_secs(1));
    result
}

async fn serve(
    listener: tokio::net::TcpListener,
    name: &str,
    app: Router,
    engine: EngineHandle,
) -> Result<(), String> {
    let addr = match listener.local_addr() {
        Ok(addr) => addr,
        Err(e) => {
            stop_engine(engine).await;
            return Err(format!("local address: {e}"));
        }
    };
    // Token chunks are small: send them at once instead of waiting for Nagle.
    let listener = listener.tap_io(|tcp| {
        let _ = tcp.set_nodelay(true);
    });
    log_line(&format!("spule serve: http://{addr}/v1 (model \"{name}\" is loading)"));

    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let server = axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            let _ = stop_rx.await;
        })
        .into_future();
    tokio::pin!(server);
    let outcome = tokio::select! {
        res = &mut server => {
            stop_engine(engine).await;
            return res.map_err(|e| format!("server: {e}"));
        }
        () = shutdown_signal() => {
            log_line("shutting down");
            Ok(())
        }
        // A failed engine cannot recover: exit, so a supervisor can restart.
        failure = engine_failure(&engine) => Err(failure),
    };
    let _ = stop_tx.send(());
    // Streams that do not finish in time are dropped, which cancels their jobs.
    let _ = tokio::time::timeout(SHUTDOWN_GRACE, &mut server).await;
    stop_engine(engine).await;
    outcome
}

/// Resolves with the reason once the engine has failed (also a failed load).
async fn engine_failure(engine: &EngineHandle) -> String {
    loop {
        if let EngineState::Failed(message) = engine.status().state {
            return message;
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
}

/// Stops the engine thread, so the GPU engine is freed before the process exits.
/// A second Ctrl-C exits at once.
async fn stop_engine(engine: EngineHandle) {
    let stopping = tokio::task::spawn_blocking(move || engine.shutdown(ENGINE_STOP));
    tokio::select! {
        res = stopping => {
            if !matches!(res, Ok(true)) {
                log_line("the engine did not stop in time (a model load cannot be interrupted)");
            }
        }
        _ = tokio::signal::ctrl_c() => {
            log_line("exiting without stopping the engine");
            std::process::exit(130);
        }
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut s) => {
                s.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}
