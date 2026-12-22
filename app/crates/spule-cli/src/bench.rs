// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

//! `spule bench`: the serving path without HTTP. Chat template, tokenizer, engine
//! thread and prefix cache run exactly as in `spule serve`, so the numbers are
//! what a client sees minus network and JSON overhead.

use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use clap::Args;
use serde_json::{json, Map, Value};
use spule_ffi::{Engine, EngineConfig};
use spule_server::backend::SamplingParams;
use spule_server::engine::{self, log_line, EngineEvent, EngineHandle, EngineState, GenerationRequest, Priority};
use spule_server::modeldir::load_serving_files;
use spule_server::prompt::{PromptBuilder, PromptOptions};
use spule_server::tokenizer::TextTokenizer;

use crate::serve::{start_engine, EngineArgs};

#[derive(Args, Debug, Clone)]
pub struct BenchArgs {
    #[command(flatten)]
    pub engine: EngineArgs,
    /// Approximate prompt length in tokens (a synthetic document plus a question)
    #[arg(long, default_value_t = 8192)]
    pub prompt_tokens: usize,
    /// Tokens to generate per case (end-of-sequence is ignored)
    #[arg(long, default_value_t = 256)]
    pub gen_tokens: usize,
    /// reasoning_effort passed to the chat template
    #[arg(long, default_value = "low")]
    pub reasoning_effort: String,
}

/// Deterministic filler text of roughly `tokens` tokens.
fn synthetic_document(tok: &TextTokenizer, tokens: usize) -> Result<String, String> {
    const WORDS: &[&str] = &[
        "the", "engine", "streams", "weights", "through", "memory", "while", "every", "layer",
        "reads", "its", "experts", "once", "per", "token", "and", "a", "small", "draft", "model",
        "guesses", "ahead", "so", "that", "verification", "can", "accept", "several", "tokens",
        "in", "one", "pass", "bandwidth", "decides", "speed", "cache", "holds", "keys", "values",
        "for", "long", "documents", "questions", "follow", "with", "different", "details",
        "about", "rivers", "mountains", "cities", "history", "trade", "weather", "harvest",
        "bridges", "music", "letters", "numbers", "machines", "gardens", "travel", "markets",
    ];
    let mut state: u64 = 0x2545_F491_4F6C_DD1D;
    let mut next = |n: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % n as u64) as usize
    };
    let mut doc = String::new();
    let mut count = 0usize;
    let mut paragraph = 0usize;
    while count < tokens {
        let mut sentence = String::new();
        let len = 8 + next(10);
        for i in 0..len {
            let w = WORDS[next(WORDS.len())];
            if i == 0 {
                let mut c = w.chars();
                if let Some(first) = c.next() {
                    sentence.extend(first.to_uppercase());
                    sentence.push_str(c.as_str());
                }
            } else {
                sentence.push(' ');
                sentence.push_str(w);
            }
        }
        sentence.push_str(". ");
        paragraph += 1;
        if paragraph.is_multiple_of(6) {
            sentence.push_str("\n\n");
        }
        count += tok.encode(&sentence).map_err(|e| e.to_string())?.len();
        doc.push_str(&sentence);
    }
    Ok(doc)
}

fn chat_prompt(prompts: &PromptBuilder, doc: &str, question: &str, effort: &str) -> Result<Vec<u32>, String> {
    let messages = vec![json!({
        "role": "user",
        "content": format!("Read the following notes.\n\n{doc}\n\nQuestion: {question}"),
    })];
    let mut kwargs = Map::new();
    kwargs.insert("reasoning_effort".into(), Value::String(effort.to_string()));
    let opts = PromptOptions {
        tools: None,
        kwargs,
        add_generation_prompt: true,
    };
    prompts
        .build(&messages, &opts)
        .map(|b| b.tokens)
        .map_err(|e| e.to_string())
}

struct CaseResult {
    prompt: usize,
    cached: usize,
    ttft: Duration,
    prefill_ms: f64,
    fork_ms: f64,
    out: usize,
    decode_ms: f64,
    drafts: (u64, u64),
}

fn run_case(engine: &EngineHandle, prompt: Vec<u32>, gen_tokens: usize) -> Result<CaseResult, String> {
    let t0 = Instant::now();
    let mut job = engine
        .submit(GenerationRequest {
            id: "bench".into(),
            prompt,
            images: Vec::new(),
            max_tokens: gen_tokens,
            sampling: SamplingParams::greedy(),
            stop: Vec::new(),
            eos: Vec::new(),
            priority: Priority::Interactive,
        })
        .map_err(|e| format!("submit: {e:?}"))?;
    let mut ttft = None;
    while let Some(ev) = job.events.blocking_recv() {
        match ev {
            EngineEvent::Prefilled { .. } | EngineEvent::Queued { .. } => {}
            EngineEvent::Output(_) => {
                ttft.get_or_insert_with(|| t0.elapsed());
            }
            EngineEvent::Finished { usage, .. } => {
                job.cancel.disarm();
                return Ok(CaseResult {
                    prompt: usage.prompt_tokens,
                    cached: usage.cached_tokens,
                    ttft: ttft.unwrap_or_else(|| t0.elapsed()),
                    prefill_ms: usage.prefill_ms,
                    fork_ms: usage.fork_ms,
                    out: usage.completion_tokens,
                    decode_ms: usage.decode_ms,
                    drafts: (usage.drafts_accepted, usage.drafts_proposed),
                });
            }
            EngineEvent::Failed { message, .. } => return Err(message),
        }
    }
    Err("engine stopped".into())
}

fn print_case(label: &str, r: &CaseResult) {
    let fresh = r.prompt - r.cached.min(r.prompt);
    let prefill_tps = if r.prefill_ms > 0.0 { fresh as f64 * 1e3 / r.prefill_ms } else { 0.0 };
    let decode_tps = if r.decode_ms > 0.0 { r.out as f64 * 1e3 / r.decode_ms } else { 0.0 };
    let mut line = format!(
        "{label:<7} prompt={:>6} cached={:>6} ttft={:>7.3}s prefill={:>6.0} tok/s decode={:>6.1} tok/s ({} tok)",
        r.prompt,
        r.cached,
        r.ttft.as_secs_f64(),
        prefill_tps,
        decode_tps,
        r.out
    );
    if r.fork_ms > 0.0 {
        // Session copies for the prefix cache: part of the TTFT, not of the prefill.
        line.push_str(&format!(" fork={:.0}ms", r.fork_ms));
    }
    if r.drafts.1 > 0 {
        line.push_str(&format!(
            " mtp={}/{} ({:.0}%)",
            r.drafts.0,
            r.drafts.1,
            100.0 * r.drafts.0 as f64 / r.drafts.1 as f64
        ));
    }
    println!("{line}");
}

pub fn run(args: BenchArgs) -> Result<(), String> {
    args.engine.validate()?;
    if args.engine.model.starts_with("stub://") {
        return run_stub(&args.engine.engine_config());
    }
    let files = load_serving_files(&args.engine.files_dir())?;
    for warning in &files.warnings {
        log_line(&format!("warning: {warning}"));
    }
    let doc = synthetic_document(&files.tokenizer, args.prompt_tokens.saturating_sub(64))?;
    let cold = chat_prompt(&files.prompts, &doc, "Which rivers are mentioned most often?", &args.reasoning_effort)?;
    let warm = chat_prompt(&files.prompts, &doc, "Summarize the notes about markets in two sentences.", &args.reasoning_effort)?;
    let needed = cold.len().max(warm.len()) + args.gen_tokens + 1;
    if needed > args.engine.max_context as usize {
        return Err(format!(
            "prompt ({} tokens) plus {} generated tokens exceed --max-context {}",
            cold.len().max(warm.len()),
            args.gen_tokens,
            args.engine.max_context
        ));
    }

    let name = args.engine.model_name(&files.name);
    let engine = start_engine(
        &args.engine,
        None,
        name.clone(),
        Arc::clone(&files.tokenizer),
        engine::EngineConfig::default(),
    );
    loop {
        match engine.status().state {
            EngineState::Ready => break,
            EngineState::Failed(m) => return Err(m),
            EngineState::Loading => thread::sleep(Duration::from_millis(100)),
        }
    }
    println!(
        "bench: model=\"{}\" max_context={} tp={} mtp_drafts={} effort={} gen_tokens={}",
        name,
        args.engine.max_context,
        args.engine.world_size,
        args.engine.mtp_drafts,
        args.reasoning_effort,
        args.gen_tokens
    );
    // cold: nothing cached. warm: same document, new question (block snapshot).
    // repeat: identical prompt (prompt-end snapshot).
    let result = (|| {
        print_case("cold", &run_case(&engine, cold, args.gen_tokens)?);
        print_case("warm", &run_case(&engine, warm.clone(), args.gen_tokens)?);
        print_case("repeat", &run_case(&engine, warm, args.gen_tokens)?);
        Ok(())
    })();
    // Free the GPU engine before the process exits.
    if !engine.shutdown(Duration::from_secs(30)) {
        log_line("the engine did not stop in time");
    }
    result
}

fn run_stub(cfg: &EngineConfig) -> Result<(), String> {
    let engine =
        Engine::open(cfg).map_err(|e| format!("open({}) failed: {e}", cfg.model_path))?;
    let info = engine.info().map_err(|e| format!("info failed: {e}"))?;
    let mut session = engine
        .create_session()
        .map_err(|e| format!("create_session failed: {e}"))?;
    session.reset().map_err(|e| format!("reset failed: {e}"))?;
    println!(
        "bench (stub): opened \"{}\" (type={}, vocab_size={}, max_context={})",
        info.model_name, info.model_type, info.vocab_size, info.max_context
    );
    Ok(())
}
