// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

//! Engine-thread tests against the mock backend and the toy tokenizer.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::backend::{BackendError, SamplingParams};
use crate::engine::{
    EngineConfig, EngineEvent, EngineHandle, EngineState, FailureKind, FinishReason,
    GenerationRequest, JobHandle, Priority, SubmitError,
};
use crate::disk_cache::{encode_meta, snapshot_key};
use crate::cache::EntryKind;
use crate::mock::{MockBackend, MockDisk, MockFaults, MockStats, Script};
use crate::parse::OutputEvent;
use crate::tokenizer::test_support::{toy_tokenizer, toy_tokenizer_with_merges};
use crate::tokenizer::TextTokenizer;

/// Engine settings for tests: snapshots (in memory and on disk) for any prompt length.
fn cfg() -> EngineConfig {
    EngineConfig {
        snapshot_min_tokens: 1,
        disk_min_tokens: 1,
        ..EngineConfig::default()
    }
}

struct Rig {
    tok: Arc<TextTokenizer>,
    engine: EngineHandle,
    stats: Arc<std::sync::Mutex<MockStats>>,
    faults: Arc<std::sync::Mutex<MockFaults>>,
}

/// Engine over a mock whose reply is `reply(prompt_text)` followed by `</s>`.
fn rig(
    config: EngineConfig,
    tweak: impl FnOnce(&mut MockBackend),
    reply: impl Fn(&str) -> String + Send + Sync + 'static,
) -> Rig {
    let tok = Arc::new(toy_tokenizer());
    let script_tok = Arc::clone(&tok);
    let eos = tok.specials().id("</s>").unwrap();
    let script: Script = Arc::new(move |history: &[u32]| {
        let prompt = script_tok.decode(history).unwrap();
        let mut out = script_tok.encode(&reply(&prompt)).unwrap();
        out.push(eos);
        out
    });
    let mut backend = MockBackend::new(script);
    tweak(&mut backend);
    let stats = Arc::clone(&backend.stats);
    let faults = Arc::clone(&backend.faults);
    let engine = EngineHandle::start(move || Ok(backend), Arc::clone(&tok), config);
    wait_loaded(&engine);
    // Also wait for the spare session made after loading.
    wait_idle(&engine);
    Rig { tok, engine, stats, faults }
}

fn wait_loaded(engine: &EngineHandle) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while engine.status().state == EngineState::Loading {
        assert!(Instant::now() < deadline, "engine did not load");
        std::thread::sleep(Duration::from_millis(1));
    }
}

impl Rig {
    fn request(&self, prompt: &str) -> GenerationRequest {
        GenerationRequest {
            id: "test".into(),
            prompt: self.tok.encode(prompt).unwrap(),
            images: Vec::new(),
            max_tokens: 1000,
            sampling: SamplingParams::greedy(),
            stop: Vec::new(),
            eos: vec![self.tok.specials().id("</s>").unwrap()],
            priority: Priority::Interactive,
        }
    }

    /// Runs a request to its end, including the bookkeeping after the last event.
    fn run(&self, req: GenerationRequest) -> Vec<EngineEvent> {
        let events = collect(self.engine.submit(req).expect("submit"));
        wait_idle(&self.engine);
        events
    }

    /// The prompt the last generation started from, as the mock saw it.
    fn last_generation_input(&self) -> Vec<u32> {
        self.stats.lock().unwrap().generation_inputs.last().cloned().expect("a generation")
    }

    fn stale_uses(&self) -> usize {
        self.stats.lock().unwrap().stale_uses
    }
}

/// Waits until the engine thread is idle (after a cancel, nothing signals the end).
/// Waits until no job runs or waits and no state waits to be written to disk.
fn wait_idle(engine: &EngineHandle) {
    let deadline = Instant::now() + Duration::from_secs(5);
    // One snapshot: `status` reads the queue before the busy flag (see `pop_waiting`).
    while {
        let st = engine.status();
        st.busy || st.queued > 0 || st.disk_pending > 0
    } {
        assert!(Instant::now() < deadline, "engine stayed busy");
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn text_of(events: &[EngineEvent]) -> String {
    events
        .iter()
        .filter_map(|e| match e {
            EngineEvent::Output(OutputEvent::Content(s)) => Some(s.as_str()),
            _ => None,
        })
        .collect()
}

fn collect(mut job: JobHandle) -> Vec<EngineEvent> {
    let mut events = Vec::new();
    while let Some(ev) = job.events.blocking_recv() {
        let done = matches!(ev, EngineEvent::Finished { .. } | EngineEvent::Failed { .. });
        events.push(ev);
        if done {
            job.cancel.disarm();
            break;
        }
    }
    events
}

fn content(events: &[EngineEvent]) -> String {
    events
        .iter()
        .filter_map(|e| match e {
            EngineEvent::Output(OutputEvent::Content(s)) => Some(s.as_str()),
            _ => None,
        })
        .collect()
}

fn finished(events: &[EngineEvent]) -> (FinishReason, crate::engine::Usage) {
    match events.last() {
        Some(EngineEvent::Finished { reason, usage }) => (*reason, usage.clone()),
        other => panic!("expected Finished, got {other:?}"),
    }
}

fn cached_tokens(events: &[EngineEvent]) -> usize {
    events
        .iter()
        .find_map(|e| match e {
            EngineEvent::Prefilled { cached_tokens, .. } => Some(*cached_tokens),
            _ => None,
        })
        .expect("Prefilled event")
}

#[test]
fn generates_text_and_reports_usage() {
    let r = rig(cfg(), |_| {}, |p| {
        assert!(p.ends_with("Wie geht's?"), "{p}");
        "Gut, danke! 😀".into()
    });
    let req = r.request("<s>[INST]Wie geht's?[/INST]");
    let prompt_len = req.prompt.len();
    let ev = r.run(req);
    assert!(matches!(ev[0], EngineEvent::Prefilled { cached_tokens: 0, .. }));
    assert_eq!(content(&ev), "Gut, danke! 😀");
    let (reason, usage) = finished(&ev);
    assert_eq!(reason, FinishReason::Stop);
    assert_eq!(usage.prompt_tokens, prompt_len);
    assert_eq!(usage.completion_tokens, "Gut, danke! 😀".len() + 1);
}

#[test]
fn reasoning_and_tool_calls_flow_through() {
    let r = rig(cfg(), |_| {}, |_| {
        "[THINK]Ich brauche das Wetter.[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Köln\"}".into()
    });
    let ev = r.run(r.request("<s>[INST]Wetter?[/INST]"));
    let reasoning: String = ev
        .iter()
        .filter_map(|e| match e {
            EngineEvent::Output(OutputEvent::Reasoning(s)) => Some(s.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(reasoning, "Ich brauche das Wetter.");
    assert!(ev.iter().any(|e| matches!(e, EngineEvent::Output(OutputEvent::ToolCallStart { index: 0, name, .. }) if name == "get_weather")));
    let args: String = ev
        .iter()
        .filter_map(|e| match e {
            EngineEvent::Output(OutputEvent::ToolCallArgs { delta, .. }) => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(args, "{\"city\": \"Köln\"}");
    assert_eq!(content(&ev), "");
    assert_eq!(finished(&ev).0, FinishReason::ToolCalls);
}

#[test]
fn max_tokens_and_stop_sequences_end_generation() {
    let r = rig(cfg(), |_| {}, |_| "eins zwei drei vier".into());
    let mut req = r.request("<s>[INST]Zähle[/INST]");
    req.max_tokens = 5;
    let ev = r.run(req);
    assert_eq!(content(&ev), "eins ");
    assert_eq!(finished(&ev).0, FinishReason::Length);
    assert_eq!(finished(&ev).1.completion_tokens, 5);

    let mut req = r.request("<s>[INST]Zähle[/INST]");
    req.stop = vec!["drei".into()];
    let ev = r.run(req);
    assert_eq!(content(&ev), "eins zwei ");
    assert_eq!(finished(&ev).0, FinishReason::Stop);
}

#[test]
fn speculative_steps_produce_the_same_text() {
    let r = rig(cfg(), |b| b.tokens_per_step = 4, |_| "abcdefghij".into());
    let ev = r.run(r.request("<s>[INST]x[/INST]"));
    assert_eq!(content(&ev), "abcdefghij");
    assert_eq!(finished(&ev).1.completion_tokens, 11);
    // 1 sampled token, then 10 more in steps of up to 4: 1 + 3 steps.
    assert_eq!(r.stats.lock().unwrap().decode_steps, 4);
}

#[test]
fn next_chat_turn_reuses_the_generated_state() {
    let r = rig(cfg(), |_| {}, |p| {
        if p.ends_with("Noch was?") { "Ja.".into() } else { "Antwort eins".into() }
    });
    let first = "<s>[INST]Frage eins[/INST]";
    let ev = r.run(r.request(first));
    assert_eq!(content(&ev), "Antwort eins");
    let prefilled_before = r.stats.lock().unwrap().prefilled_tokens();

    // The client sends the history back, rendered by the template.
    let second = format!("{first}Antwort eins</s>[INST]Noch was?[/INST]");
    let req = r.request(&second);
    let ev = r.run(req.clone());
    assert_eq!(content(&ev), "Ja.");
    let cached = cached_tokens(&ev);
    let history_len = r.tok.encode(&format!("{first}Antwort eins</s>")).unwrap().len();
    assert_eq!(cached, history_len);
    let prefilled = r.stats.lock().unwrap().prefilled_tokens() - prefilled_before;
    // The pending </s> is fed by the core itself, so only the new turn is prefilled.
    assert_eq!(prefilled, req.prompt.len() - history_len);
    // The first turn's end state was taken over, not copied: two prompt snapshots
    // and the second turn's end state remain.
    assert_eq!(r.engine.status().cache_entries, 3);
}

#[test]
fn same_prompt_again_skips_prefill() {
    let r = rig(cfg(), |_| {}, |_| "ok".into());
    let req = r.request("<s>[INST]Wiederholen[/INST]");
    r.run(req.clone());
    let prefills = r.stats.lock().unwrap().prefills.len();
    let ev = r.run(req.clone());
    assert_eq!(cached_tokens(&ev), req.prompt.len());
    assert_eq!(content(&ev), "ok");
    assert_eq!(r.stats.lock().unwrap().prefills.len(), prefills);
}

#[test]
fn long_documents_reuse_block_snapshots() {
    let config = EngineConfig { snapshot_block: 64, ..cfg() };
    let r = rig(config, |_| {}, |_| "a".into());
    let doc: String = "Ein langes Dokument mit vielen Zeilen. ".repeat(8);
    let p1 = format!("<s>[INST]{doc}Frage A?[/INST]");
    let p2 = format!("<s>[INST]{doc}Ganz andere Frage B?[/INST]");
    r.run(r.request(&p1));
    let ev = r.run(r.request(&p2));
    let shared = r
        .request(&p1)
        .prompt
        .iter()
        .zip(&r.request(&p2).prompt)
        .take_while(|(a, b)| a == b)
        .count();
    let cached = cached_tokens(&ev);
    assert_eq!(cached, shared / 64 * 64, "shared prefix {shared}");
    assert!(cached >= 256);
}

#[test]
fn a_fine_snapshot_serves_a_new_question_and_the_block_one_an_earlier_change() {
    let config = EngineConfig { snapshot_block: 256, snapshot_fine_block: 32, ..cfg() };
    let r = rig(config, |_| {}, |_| "a".into());
    let doc: String = "Ein langes Dokument mit vielen Zeilen. ".repeat(24);
    let p1 = r.request(&format!("<s>[INST]{doc}Frage A?[/INST]")).prompt;
    r.run(r.request(&format!("<s>[INST]{doc}Frage A?[/INST]")));
    let shared = |p: &[u32]| p1.iter().zip(p).take_while(|(a, b)| a == b).count();
    // The block snapshot keeps a margin of 128 to the prompt end, the fine one of 16.
    let (block_point, fine_point) = ((p1.len() - 128) / 256 * 256, (p1.len() - 16) / 32 * 32);
    assert!(fine_point - block_point >= 64, "{block_point} {fine_point}");

    // A new question after the document reuses the fine snapshot ...
    let req = r.request(&format!("<s>[INST]{doc}Ganz andere Frage B?[/INST]"));
    assert!(shared(&req.prompt) >= fine_point);
    assert_eq!(cached_tokens(&r.run(req)), fine_point);
    // ... a change inside the document's last lines still the block snapshot.
    let cut = doc.len() - 120;
    let req = r.request(&format!("<s>[INST]{}Anders.[/INST]", &doc[..cut]));
    assert!((block_point..fine_point).contains(&shared(&req.prompt)), "{}", shared(&req.prompt));
    assert_eq!(cached_tokens(&r.run(req)), block_point);
}

#[test]
fn prefix_forks_take_block_and_fine_snapshots_in_one_prefill() {
    let config = EngineConfig { snapshot_block: 256, snapshot_fine_block: 32, ..cfg() };
    let r = rig(config, |b| b.prefix_forks = true, |_| "a".into());
    let doc: String = "Ein langes Dokument mit vielen Zeilen. ".repeat(24);
    let p1 = r.request(&format!("<s>[INST]{doc}Frage A?[/INST]")).prompt;
    r.run(r.request(&format!("<s>[INST]{doc}Frage A?[/INST]")));
    {
        let st = r.stats.lock().unwrap();
        assert_eq!(st.prefills, vec![p1.len()], "one prefill call for the cold prompt");
        assert_eq!(st.prefix_forks, 2);
    }
    let shared = |p: &[u32]| p1.iter().zip(p).take_while(|(a, b)| a == b).count();
    let (block_point, fine_point) = ((p1.len() - 128) / 256 * 256, (p1.len() - 16) / 32 * 32);
    // Same reuse as with a split prefill: the fine fork for a new question ...
    let req = r.request(&format!("<s>[INST]{doc}Ganz andere Frage B?[/INST]"));
    assert!(shared(&req.prompt) >= fine_point);
    let ev = r.run(req.clone());
    assert_eq!(cached_tokens(&ev), fine_point);
    assert_eq!(content(&ev), "a");
    assert_eq!(r.last_generation_input(), req.prompt);
    // ... and the block fork for a change inside the document's last lines.
    let cut = doc.len() - 120;
    let req = r.request(&format!("<s>[INST]{}Anders.[/INST]", &doc[..cut]));
    assert!((block_point..fine_point).contains(&shared(&req.prompt)));
    assert_eq!(cached_tokens(&r.run(req.clone())), block_point);
    assert_eq!(r.last_generation_input(), req.prompt);
}

#[test]
fn no_fine_snapshot_when_disabled_or_slots_are_few() {
    let doc: String = "Ein langes Dokument mit vielen Zeilen. ".repeat(24);
    for config in [
        EngineConfig { snapshot_block: 256, snapshot_fine_block: 0, ..cfg() },
        EngineConfig { snapshot_block: 256, snapshot_fine_block: 32, prefix_cache_slots: 3, ..cfg() },
    ] {
        let r = rig(config.clone(), |_| {}, |_| "a".into());
        let p1 = r.request(&format!("<s>[INST]{doc}Frage A?[/INST]")).prompt;
        r.run(r.request(&format!("<s>[INST]{doc}Frage A?[/INST]")));
        let ev = r.run(r.request(&format!("<s>[INST]{doc}Ganz andere Frage B?[/INST]")));
        assert_eq!(cached_tokens(&ev), (p1.len() - 128) / 256 * 256, "{config:?}");
    }
}

#[test]
fn cache_slots_bound_live_sessions() {
    let config = EngineConfig { prefix_cache_slots: 2, ..cfg() };
    let r = rig(config, |_| {}, |_| "x".into());
    for i in 0..6 {
        r.run(r.request(&format!("<s>[INST]Frage {i}[/INST]")));
    }
    // Two cached states plus at most one spare session.
    let live = r.stats.lock().unwrap().live_sessions;
    assert!(live <= 3, "live sessions: {live}");
    assert_eq!(r.engine.status().cache_entries, 2);
}

#[test]
fn cancel_stops_generation_and_engine_keeps_serving() {
    let r = rig(
        cfg(),
        |b| b.step_delay = Duration::from_millis(2),
        |p| if p.contains("kurz") { "fertig".into() } else { "x".repeat(2000) },
    );
    let mut job = r.engine.submit(r.request("<s>[INST]lang[/INST]")).unwrap();
    let mut seen = 0;
    while let Some(ev) = job.events.blocking_recv() {
        if matches!(ev, EngineEvent::Output(_)) {
            seen += 1;
            if seen == 5 {
                break;
            }
        }
    }
    drop(job);
    let req = r.request("<s>[INST]kurz[/INST]");
    let ev = r.run(req.clone());
    assert_eq!(content(&ev), "fertig");
    assert!(r.stats.lock().unwrap().decode_steps < 500);
    // The new request started from its own prompt, not from leftovers.
    assert_eq!(r.last_generation_input(), req.prompt);
    assert_eq!(r.stale_uses(), 0);
}

#[test]
fn full_queue_reports_busy() {
    let config = EngineConfig { queue_capacity: 1, max_active: 1, ..cfg() };
    let r = rig(config, |b| b.step_delay = Duration::from_millis(5), |_| "y".repeat(50));
    let mut handles = Vec::new();
    let mut busy = 0;
    for _ in 0..5 {
        match r.engine.submit(r.request("<s>[INST]q[/INST]")) {
            Ok(h) => handles.push(h),
            Err(SubmitError::Busy) => busy += 1,
            Err(e) => panic!("unexpected {e:?}"),
        }
    }
    assert!(busy >= 1);
    for h in handles {
        let ev = collect(h);
        assert!(matches!(ev.last(), Some(EngineEvent::Finished { .. })));
    }
}

#[test]
fn fatal_errors_poison_the_engine() {
    let r = rig(cfg(), |_| {}, |_| "z".into());
    r.faults.lock().unwrap().decode = Some(BackendError::Fatal("HIP fault".into()));
    let ev = r.run(r.request("<s>[INST]boom[/INST]"));
    assert!(matches!(ev.last(), Some(EngineEvent::Failed { kind: FailureKind::Fatal, .. })));
    assert!(matches!(r.engine.status().state, EngineState::Failed(_)));
    assert!(matches!(r.engine.submit(r.request("<s>[INST]x[/INST]")), Err(SubmitError::Failed(_))));
}

#[test]
fn oversized_prompts_are_rejected() {
    let r = rig(cfg(), |b| b.max_context = 32, |_| "z".repeat(100));
    let ev = r.run(r.request(&format!("<s>[INST]{}[/INST]", "y".repeat(40))));
    assert!(matches!(ev.last(), Some(EngineEvent::Failed { kind: FailureKind::BadRequest, .. })));
    // Generation stops at the context limit with finish reason "length".
    let req = r.request("<s>[INST]ab[/INST]");
    let prompt_len = req.prompt.len();
    let ev = r.run(req);
    let (reason, usage) = finished(&ev);
    assert_eq!(reason, FinishReason::Length);
    // The last sampled token needs no KV slot, so one more than the context fits.
    assert_eq!(prompt_len + usage.completion_tokens, 33);
}

fn sampled(seed: u64) -> SamplingParams {
    SamplingParams {
        temperature: 0.8,
        seed,
        ..SamplingParams::greedy()
    }
}

#[test]
fn sampled_end_states_are_reused_with_a_fresh_seed() {
    let r = rig(cfg(), |_| {}, |p| {
        if p.ends_with("Weiter?") { "Ja.".into() } else { "Eins.".into() }
    });
    let first = "<s>[INST]Hallo[/INST]";
    let mut req = r.request(first);
    req.sampling = sampled(11);
    let prompt_len = req.prompt.len();
    r.run(req.clone());

    // "Regenerate": the same prompt reuses the prompt-end state.
    req.sampling = sampled(12);
    let ev = r.run(req);
    assert_eq!(cached_tokens(&ev), prompt_len);

    // A sampled next turn takes over the state the first turn left after sampling ...
    let second = format!("{first}Eins.</s>[INST]Weiter?[/INST]");
    let mut req = r.request(&second);
    req.sampling = sampled(13);
    let prefilled_before = r.stats.lock().unwrap().prefilled_tokens();
    let ev = r.run(req.clone());
    assert_eq!(content(&ev), "Ja.");
    let history_len = r.tok.encode(&format!("{first}Eins.</s>")).unwrap().len();
    assert_eq!(cached_tokens(&ev), history_len);
    // ... so only the new turn is prefilled (the core feeds the pending </s>).
    let prefilled = r.stats.lock().unwrap().prefilled_tokens() - prefilled_before;
    assert_eq!(prefilled, req.prompt.len() - history_len);

    // A greedy next turn continues the sampled turn's end state as well.
    let second_history = r.tok.encode(&format!("{second}Ja.</s>")).unwrap().len();
    let third = format!("{second}Ja.</s>[INST]Und?[/INST]");
    let ev = r.run(r.request(&third));
    assert_eq!(cached_tokens(&ev), second_history);

    // Each request reseeded at its first step only, so no seed was ever ignored
    // although the second turn continued a state that had sampled with seed 11.
    let stats = r.stats.lock().unwrap().clone();
    assert_eq!(stats.ignored_seeds, 0, "{stats:?}");
    assert_eq!(stats.reseeds, 4, "{stats:?}");
    assert!(stats.decode_steps > 4, "{stats:?}");
}

#[test]
fn a_retried_first_step_of_a_continued_sampled_state_still_reseeds() {
    // The reseed request is dropped only once a step succeeded: a first step that ran
    // out of memory and was retried must still start the request's own random stream.
    let r = rig(cfg(), |_| {}, |p| {
        if p.ends_with("Weiter?") { "Ja.".into() } else { "Eins.".into() }
    });
    let first = "<s>[INST]Hallo[/INST]";
    let mut req = r.request(first);
    req.sampling = sampled(11);
    r.run(req);
    let second = format!("{first}Eins.</s>[INST]Weiter?[/INST]");
    let mut req = r.request(&second);
    req.sampling = sampled(13);
    r.faults.lock().unwrap().decode = Some(BackendError::OutOfMemory("full".into()));
    let ev = r.run(req);
    assert_eq!(content(&ev), "Ja.", "{ev:?}");
    assert!(r.faults.lock().unwrap().decode.is_none(), "the fault fired");
    let history_len = r.tok.encode(&format!("{first}Eins.</s>")).unwrap().len();
    assert_eq!(cached_tokens(&ev), history_len);
    let stats = r.stats.lock().unwrap().clone();
    assert_eq!(stats.ignored_seeds, 0, "{stats:?}");
    assert_eq!(stats.reseeds, 2, "{stats:?}");
}

#[test]
fn a_reply_sent_back_in_another_spelling_continues_the_saved_state() {
    // The tokenizer spells "Ei" as one token, while the "model" wrote "E" "i".
    let tok = Arc::new(toy_tokenizer_with_merges(&[("E", "i")]));
    let eos = tok.specials().id("</s>").unwrap();
    let mut reply = toy_tokenizer().encode("Eins.").unwrap();
    reply.push(eos);
    assert_ne!(tok.encode("Eins.").unwrap(), reply[..reply.len() - 1], "two spellings");
    let generated = reply.clone();
    let backend = MockBackend::new(Arc::new(move |_: &[u32]| reply.clone()));
    let stats = Arc::clone(&backend.stats);
    let faults = Arc::clone(&backend.faults);
    let engine = EngineHandle::start(move || Ok(backend), Arc::clone(&tok), cfg());
    wait_loaded(&engine);
    wait_idle(&engine);
    let r = Rig { tok, engine, stats, faults };

    let first = "<s>[INST]Hallo[/INST]";
    let mut req = r.request(first);
    req.sampling = sampled(31);
    let first_len = req.prompt.len();
    r.run(req);

    // The client sends "Eins." back as text, which the tokenizer spells "Ei" "n" "s" ".".
    let second = format!("{first}Eins.</s>[INST]Weiter?[/INST]");
    let mut req = r.request(&second);
    req.sampling = sampled(32);
    let canonical_len = req.prompt.len();
    let ev = r.run(req);
    // The saved state continues the turn: only the new message is prefilled ...
    let history_len = first_len + generated.len();
    assert_eq!(cached_tokens(&ev), history_len);
    // ... and the model sees its own spelling of the reply.
    let input = r.last_generation_input();
    assert_eq!(input[first_len..history_len], generated[..]);
    assert_eq!(input.len(), canonical_len + 1);
    assert_eq!(finished(&ev).1.prompt_tokens, canonical_len + 1);
}

#[test]
fn tool_arguments_serialized_anew_continue_the_saved_state() {
    // The model puts spaces into its JSON; the client parses the arguments and sends them
    // back without.
    let r = rig(cfg(), |_| {}, |p| {
        if p.ends_with("18 Grad") {
            "Sonnig.".into()
        } else {
            "[THINK]Wetter.[/THINK][TOOL_CALLS]get[ARGS]{\"city\": \"Bad Ems\", \"days\": [1, 2]}".into()
        }
    });
    let first = "<s>[INST]Wetter?[/INST]";
    r.run(r.request(first));
    let turn = |args: &str| {
        format!("{first}[THINK]Wetter.[/THINK][TOOL_CALLS]get[ARGS]{args}</s>[TOOL_RESULTS]18 Grad[/TOOL_RESULTS]")
    };
    let as_written = r.tok.encode(&turn("{\"city\": \"Bad Ems\", \"days\": [1, 2]}")).unwrap();
    let ev = r.run(r.request(&turn("{\"city\":\"Bad Ems\",\"days\":[1,2]}")));
    assert_eq!(content(&ev), "Sonnig.");
    // Only the tool result is prefilled, and the model sees the arguments as it wrote them.
    let result_len = r.tok.encode("[TOOL_RESULTS]18 Grad[/TOOL_RESULTS]").unwrap().len();
    assert_eq!(cached_tokens(&ev), as_written.len() - result_len);
    assert_eq!(r.last_generation_input(), as_written);

    // Other arguments are another conversation from there on.
    let ev = r.run(r.request(&turn("{\"city\":\"BadEms\",\"days\":[1,2]}")));
    assert!(cached_tokens(&ev) <= r.tok.encode(first).unwrap().len(), "{ev:?}");
}

#[test]
fn a_respelled_reply_between_images_continues_the_saved_state() {
    use crate::backend::PreparedImage;
    use crate::vision::hash_rgb_image;

    // As above, the tokenizer spells "Ei" as one token while the "model" wrote "E" "i".
    // Turn 1 has an image before the reply, turn 2 another one after it.
    let tok = Arc::new(toy_tokenizer_with_merges(&[("E", "i")]));
    let sp = |name: &str| tok.specials().id(name).unwrap();
    let (bos, eos, inst, inst_end) = (sp("<s>"), sp("</s>"), sp("[INST]"), sp("[/INST]"));
    let (img, img_end) = (sp("[IMG]"), sp("[IMG_END]"));
    let mut reply = toy_tokenizer().encode("Eins.").unwrap();
    reply.push(eos);
    let generated = reply.clone();
    let mut backend = MockBackend::new(Arc::new(move |_: &[u32]| reply.clone()));
    backend.has_vision = true;
    let stats = Arc::clone(&backend.stats);
    let faults = Arc::clone(&backend.faults);
    let engine = EngineHandle::start(move || Ok(backend), Arc::clone(&tok), cfg());
    wait_loaded(&engine);
    wait_idle(&engine);
    let r = Rig { tok, engine, stats, faults };

    let make_img = |val: u8, offset: usize| {
        let rgb: Arc<[u8]> = Arc::from(vec![val; 28 * 28 * 3]);
        let content_hash = hash_rgb_image(28, 28, &rgb);
        PreparedImage { rgb_bytes: rgb, width: 28, height: 28, token_offset: offset, token_span: 2, content_hash }
    };
    let request = |id: &str, prompt: &[u32], images: Vec<PreparedImage>, seed: u64| GenerationRequest {
        id: id.into(),
        prompt: prompt.to_vec(),
        images,
        max_tokens: 10,
        sampling: sampled(seed),
        stop: Vec::new(),
        eos: vec![eos],
        priority: Priority::Interactive,
    };

    let mut prompt1 = vec![bos, inst, img, img_end];
    prompt1.extend(r.tok.encode("Was ist das?").unwrap());
    prompt1.push(inst_end);
    let img_a = make_img(10, 2);
    r.run(request("v1", &prompt1, vec![img_a.clone()], 41));

    // The client sends "Eins." back as text; the new message holds image B.
    let mut prompt2 = prompt1.clone();
    prompt2.extend(r.tok.encode("Eins.").unwrap());
    prompt2.extend([eos, inst]);
    let b_offset = prompt2.len();
    prompt2.extend([img, img_end]);
    prompt2.extend(r.tok.encode("Und das?").unwrap());
    prompt2.push(inst_end);
    let ev = r.run(request("v2", &prompt2, vec![img_a.clone(), make_img(250, b_offset)], 42));

    // The saved state (with image A) continues the turn, in the model's own spelling ...
    let history_len = prompt1.len() + generated.len();
    assert_eq!(cached_tokens(&ev), history_len, "{ev:?}");
    let input = r.last_generation_input();
    assert_eq!(input[prompt1.len()..history_len], generated[..]);
    assert_eq!(input.len(), prompt2.len() + 1);
    // ... image B moved with the longer spelling before it, and only B was encoded anew.
    let st = r.stats.lock().unwrap();
    assert_eq!(st.generation_images.last().unwrap(), &vec![img_a.key(), make_img(250, b_offset + 1).key()]);
    assert_eq!(st.multimodal_prefills, 2);
}

#[test]
fn draft_statistics_are_reported() {
    let r = rig(cfg(), |b| b.tokens_per_step = 4, |_| "abcdefghij".into());
    let ev = r.run(r.request("<s>[INST]x[/INST]"));
    let usage = finished(&ev).1;
    // Steps "bcde" and "fghi" accept all three drafts; the last step drafts "j" and
    // </s>, which ends it unaccepted.
    assert_eq!(usage.drafts_proposed, 8);
    assert_eq!(usage.drafts_accepted, 7);
}

#[test]
fn speculative_steps_end_at_the_stop_token() {
    // Several tokens per step: if the step that drafts </s> also fed the tokens after
    // it, the end state would no longer be a prefix of the next turn.
    let r = rig(cfg(), |b| b.tokens_per_step = 4, |p| {
        if p.ends_with("Weiter?") { "Ja.".into() } else { "Eins.".into() }
    });
    let first = "<s>[INST]Hallo[/INST]";
    let mut req = r.request(first);
    req.sampling = sampled(21);
    let ev = r.run(req);
    assert_eq!(content(&ev), "Eins.");

    let second = format!("{first}Eins.</s>[INST]Weiter?[/INST]");
    let mut req = r.request(&second);
    req.sampling = sampled(22);
    let ev = r.run(req);
    assert_eq!(content(&ev), "Ja.");
    let history_len = r.tok.encode(&format!("{first}Eins.</s>")).unwrap().len();
    assert_eq!(cached_tokens(&ev), history_len);
}

#[test]
fn expensive_forks_raise_the_thresholds() {
    // A fork takes 40 ms and the "GPU" prefills 50 tokens/ms, so a fork is worth
    // about 2000 prompt tokens: snapshots need 4000 new tokens.
    let config = EngineConfig { snapshot_block: 0, ..cfg() };
    let r = rig(
        config,
        |b| {
            b.max_context = 16_384;
            b.session_delay = Duration::from_millis(40);
            b.prefill_per_token = Duration::from_micros(20);
        },
        |_| "ok".into(),
    );
    let short = format!("<s>[INST]{}[/INST]", "x".repeat(600));
    let short_len = r.tok.encode(&short).unwrap().len();
    // Costs are unknown at first, so the first prompt gets a snapshot. The engine
    // cannot replace the spare it used (memory is "full" once).
    r.faults.lock().unwrap().create = Some(BackendError::OutOfMemory("full".into()));
    let ev = r.run(r.request(&short));
    let status = r.engine.status();
    assert!(status.fork_ms.unwrap() >= 40.0, "{status:?}");
    // Fork time is not prefill time.
    let usage = finished(&ev).1;
    assert!(usage.fork_ms >= 40.0 && usage.prefill_ms < 40.0, "{usage:?}");

    // Without a spare session, a cold start would create one (as costly as a
    // fork) and prefill on top, so even a short snapshot is worth forking.
    let forks = r.stats.lock().unwrap().forks;
    let ev = r.run(r.request(&short));
    assert_eq!(cached_tokens(&ev), short_len);
    assert_eq!(r.stats.lock().unwrap().forks, forks + 1);
    // With the spare the idle engine made since, the 603-token snapshot is not
    // worth a fork.
    let other = format!("{short}Neue Frage");
    let ev = r.run(r.request(&other));
    assert_eq!(cached_tokens(&ev), 0);
    assert_eq!(r.stats.lock().unwrap().forks, forks + 1);

    // A generation end state costs nothing to take, however short.
    let turn = format!("{short}ok</s>[INST]Weiter[/INST]");
    let ev = r.run(r.request(&turn));
    assert_eq!(cached_tokens(&ev), short_len + 3);

    // A long prompt is worth a snapshot ...
    let forks = r.stats.lock().unwrap().forks;
    let long = format!("<s>[INST]{}[/INST]", "y".repeat(5000));
    r.run(r.request(&long));
    assert_eq!(r.stats.lock().unwrap().forks, forks + 1);
    // ... and its reuse is worth a fork.
    let ev = r.run(r.request(&long));
    assert_eq!(cached_tokens(&ev), r.tok.encode(&long).unwrap().len());
}

#[test]
fn spare_sessions_start_clean() {
    // Without a cache, every end state becomes the spare.
    let config = EngineConfig {
        prefix_cache_slots: 0,
        ..cfg()
    };
    let r = rig(config, |_| {}, |_| "Antwort".into());
    let mut first = r.request("<s>[INST]Erste Frage[/INST]");
    first.sampling = sampled(5);
    r.run(first);
    let req = r.request("<s>[INST]Etwas ganz anderes[/INST]");
    r.run(req.clone());
    // Both requests ran on the session made at startup, reset each time.
    let stats = r.stats.lock().unwrap().clone();
    assert_eq!(stats.resets, 2, "{stats:?}");
    assert_eq!(stats.sessions_created, 1, "{stats:?}");
    assert_eq!(stats.generation_inputs.last(), Some(&req.prompt));
    assert_eq!(stats.stale_uses, 0);
}

#[test]
fn idle_engine_prepares_a_spare_session() {
    let r = rig(cfg(), |_| {}, |_| "ok".into());
    // Made right after loading.
    assert_eq!(r.stats.lock().unwrap().sessions_created, 1);
    for i in 0..3 {
        r.run(r.request(&format!("<s>[INST]Neues Gespräch {i}[/INST]")));
        let stats = r.stats.lock().unwrap().clone();
        // The cold prompt ran on the prepared spare instead of a new session ...
        assert_eq!(stats.resets, i + 1, "{stats:?}");
        // ... and the engine prepared the next spare afterwards.
        assert_eq!(stats.sessions_created, i + 2, "{stats:?}");
    }
}

#[test]
fn preparing_a_spare_never_frees_saved_states() {
    let config = EngineConfig {
        snapshot_block: 0,
        snapshot_min_tokens: 1 << 20,
        ..cfg()
    };
    let r = rig(config, |_| {}, |_| "ok".into());
    r.run(r.request("<s>[INST]Eins[/INST]"));
    // Saved: the first end state, plus the spare made after it. No more room.
    assert_eq!(r.engine.status().cache_entries, 1);
    r.faults.lock().unwrap().max_live_sessions = Some(2);
    r.run(r.request("<s>[INST]Zwei[/INST]"));
    // The second request used the spare; replacing it failed without evicting.
    assert_eq!(r.engine.status().cache_entries, 2);
    assert_eq!(r.stats.lock().unwrap().sessions_created, 2);
    // A cold prompt still works: it frees the oldest saved state for itself.
    let ev = r.run(r.request("<s>[INST]Drei[/INST]"));
    assert_eq!(content(&ev), "ok");
    assert_eq!(r.engine.status().cache_entries, 2);
}

#[test]
fn cancelled_turn_keeps_its_state_for_the_next_turn() {
    let r = rig(
        cfg(),
        |b| b.step_delay = Duration::from_millis(2),
        |p| if p.ends_with("Weiter?") { "Gern.".into() } else { "Eine lange Antwort ".repeat(50) },
    );
    let first = "<s>[INST]Erzähl was[/INST]";
    let mut job = r.engine.submit(r.request(first)).unwrap();
    let mut events = Vec::new();
    while let Some(ev) = job.events.blocking_recv() {
        let output = matches!(ev, EngineEvent::Output(_));
        events.push(ev);
        if output && text_of(&events).len() >= 10 {
            // Like "stop" in a chat UI, but keep reading what was produced.
            job.cancel.cancel();
        }
    }
    let partial = text_of(&events);
    assert!(!events.iter().any(|e| matches!(e, EngineEvent::Finished { .. })));
    assert!(partial.len() < 200, "{partial}");
    wait_idle(&r.engine);

    // The client keeps the partial answer: the next turn continues the saved state.
    let history = format!("{first}{partial}");
    let next = format!("{history}</s>[INST]Weiter?[/INST]");
    let ev = r.run(r.request(&next));
    assert_eq!(content(&ev), "Gern.");
    assert_eq!(cached_tokens(&ev), r.tok.encode(&history).unwrap().len());
    assert_eq!(r.stale_uses(), 0);
}

#[test]
fn cancel_during_prefill_discards_the_session() {
    let r = rig(cfg(), |b| b.prefill_per_token = Duration::from_micros(50), |_| "ok".into());
    let prompt = format!("<s>[INST]{}[/INST]", "Lang. ".repeat(400));
    let job = r.engine.submit(r.request(&prompt)).unwrap();
    std::thread::sleep(Duration::from_millis(20));
    job.cancel.cancel();
    drop(job);
    wait_idle(&r.engine);
    // Whatever the cancel hit, the next run starts from a consistent state.
    let req = r.request(&prompt);
    let ev = r.run(req.clone());
    assert_eq!(content(&ev), "ok");
    assert_eq!(r.last_generation_input(), req.prompt);
    assert_eq!(r.stale_uses(), 0);
}

#[test]
fn running_out_of_memory_frees_saved_states() {
    // Room for two sessions only: the working one and one copy.
    let r = rig(cfg(), |_| {}, |_| "Antwort".into());
    r.faults.lock().unwrap().max_live_sessions = Some(2);
    for i in 0..5 {
        let req = r.request(&format!("<s>[INST]Frage Nummer {i}[/INST]"));
        let ev = r.run(req.clone());
        assert_eq!(content(&ev), "Antwort", "{ev:?}");
        assert_eq!(r.last_generation_input(), req.prompt);
    }
    assert!(r.engine.status().cache_entries <= 2);
    assert!(matches!(r.engine.status().state, EngineState::Ready));
}

#[test]
fn a_step_out_of_memory_frees_a_saved_state_and_retries() {
    // The engine grows a session's KV cache before a prefill or a decode step changes
    // anything; when that runs out of memory, a saved state goes and the step is retried.
    let r = rig(cfg(), |_| {}, |_| "Antwort".into());
    let ev = r.run(r.request("<s>[INST]Eins[/INST]"));
    assert_eq!(content(&ev), "Antwort");
    r.faults.lock().unwrap().prefill = Some(BackendError::OutOfMemory("full".into()));
    let req = r.request("<s>[INST]Zwei[/INST]");
    let ev = r.run(req.clone());
    assert_eq!(content(&ev), "Antwort", "{ev:?}");
    assert_eq!(r.last_generation_input(), req.prompt);
    r.faults.lock().unwrap().decode = Some(BackendError::OutOfMemory("full".into()));
    let req = r.request("<s>[INST]Drei[/INST]");
    let ev = r.run(req.clone());
    assert_eq!(content(&ev), "Antwort", "{ev:?}");
    assert_eq!(r.last_generation_input(), req.prompt);
    assert!(r.faults.lock().unwrap().prefill.is_none() && r.faults.lock().unwrap().decode.is_none());
    assert!(matches!(r.engine.status().state, EngineState::Ready));
}

#[test]
fn failed_copies_cost_only_the_cache() {
    let r = rig(cfg(), |_| {}, |_| "Antwort".into());
    // A snapshot that cannot be copied is skipped.
    r.faults.lock().unwrap().fork = Some(BackendError::OutOfMemory("full".into()));
    let req = r.request("<s>[INST]Eins[/INST]");
    let ev = r.run(req.clone());
    assert_eq!(content(&ev), "Antwort");
    assert_eq!(r.stats.lock().unwrap().forks, 0);
    // A saved state that cannot be copied is recomputed.
    let req = r.request("<s>[INST]Zwei[/INST]");
    r.run(req.clone());
    r.faults.lock().unwrap().fork = Some(BackendError::InvalidArgument("odd".into()));
    let ev = r.run(req.clone());
    assert_eq!(content(&ev), "Antwort");
    assert_eq!(cached_tokens(&ev), 0);
    assert_eq!(r.last_generation_input(), req.prompt);
    // A fatal error while copying poisons the engine.
    r.faults.lock().unwrap().fork = Some(BackendError::Fatal("HIP fault".into()));
    let ev = r.run(r.request("<s>[INST]Fünf[/INST]"));
    assert!(matches!(ev.last(), Some(EngineEvent::Failed { kind: FailureKind::Fatal, .. })), "{ev:?}");
    assert!(matches!(r.engine.status().state, EngineState::Failed(_)));
}

#[test]
fn no_memory_for_any_session_fails_the_request_only() {
    // Not even the spare after loading fits.
    let r = rig(cfg(), |b| b.faults.lock().unwrap().max_live_sessions = Some(0), |_| "Antwort".into());
    assert!(matches!(r.engine.status().state, EngineState::Ready));
    let ev = r.run(r.request("<s>[INST]Drei[/INST]"));
    assert!(matches!(ev.last(), Some(EngineEvent::Failed { kind: FailureKind::Unavailable, .. })), "{ev:?}");
    r.faults.lock().unwrap().max_live_sessions = None;
    let ev = r.run(r.request("<s>[INST]Vier[/INST]"));
    assert_eq!(content(&ev), "Antwort");
}

#[test]
fn panics_mark_the_engine_failed() {
    let r = rig(cfg(), |_| {}, |_| "z".into());
    r.faults.lock().unwrap().panic_decode = true;
    let ev = r.run(r.request("<s>[INST]boom[/INST]"));
    match ev.last() {
        Some(EngineEvent::Failed { kind: FailureKind::Fatal, message }) => {
            assert!(message.contains("panicked"), "{message}");
        }
        other => panic!("unexpected {other:?}"),
    }
    assert!(matches!(r.engine.status().state, EngineState::Failed(_)));
    assert!(!r.engine.status().busy);
    assert!(matches!(r.engine.submit(r.request("<s>[INST]x[/INST]")), Err(SubmitError::Failed(_))));
}

#[test]
fn load_failures_are_reported() {
    let tok = Arc::new(toy_tokenizer());
    let failing = EngineHandle::start(|| Err::<MockBackend, _>("no weights".into()), Arc::clone(&tok), cfg());
    wait_loaded(&failing);
    assert_eq!(failing.status().state, EngineState::Failed("model load failed: no weights".into()));
    assert_eq!(failing.failure().as_deref(), Some("model load failed: no weights"));

    let panicking = EngineHandle::start(|| -> Result<MockBackend, String> { panic!("boom") }, tok, cfg());
    wait_loaded(&panicking);
    match panicking.status().state {
        EngineState::Failed(m) => assert!(m.contains("model load panicked: boom"), "{m}"),
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn invalid_sampling_fails_before_any_work() {
    let r = rig(cfg(), |_| {}, |_| "z".into());
    let mut req = r.request("<s>[INST]x[/INST]");
    req.sampling = SamplingParams {
        repeat_penalty: 0.0,
        ..SamplingParams::greedy()
    };
    let before = r.stats.lock().unwrap().clone();
    let ev = r.run(req);
    assert!(matches!(ev.last(), Some(EngineEvent::Failed { kind: FailureKind::BadRequest, .. })), "{ev:?}");
    let stats = r.stats.lock().unwrap().clone();
    assert!(stats.prefills.is_empty(), "{stats:?}");
    assert_eq!((stats.sessions_created, stats.resets), (before.sessions_created, before.resets));
}

#[test]
fn dangling_tool_calls_finish_as_tool_calls() {
    let r = rig(cfg(), |_| {}, |_| "[TOOL_CALLS]lookup".into());
    let ev = r.run(r.request("<s>[INST]Suche[/INST]"));
    assert_eq!(finished(&ev).0, FinishReason::ToolCalls);
    assert!(ev.iter().any(|e| matches!(e, EngineEvent::Output(OutputEvent::ToolCallArgs { delta, .. }) if delta == "{}")));
}

#[test]
fn shutdown_cancels_refuses_and_joins() {
    let config = EngineConfig { max_active: 1, ..cfg() };
    let r = rig(config, |b| b.step_delay = Duration::from_millis(2), |_| "x".repeat(5000));
    let mut running = r.engine.submit(r.request("<s>[INST]lang[/INST]")).unwrap();
    let queued = r.engine.submit(r.request("<s>[INST]auch lang[/INST]")).unwrap();
    // Wait until the first one produces output.
    while let Some(ev) = running.events.blocking_recv() {
        if matches!(ev, EngineEvent::Output(_)) {
            break;
        }
    }
    let t = Instant::now();
    assert!(r.engine.shutdown(Duration::from_secs(5)));
    assert!(t.elapsed() < Duration::from_secs(2));
    // The running job ends with a refusal after its output; the queued one is refused.
    let mut last = None;
    while let Some(ev) = running.events.blocking_recv() {
        if let Some(prev) = last.replace(ev) {
            assert!(matches!(prev, EngineEvent::Output(_)), "{prev:?}");
        }
    }
    assert!(matches!(last, Some(EngineEvent::Failed { kind: FailureKind::Stopping, .. })), "{last:?}");
    let ev = collect(queued);
    assert!(matches!(ev.last(), Some(EngineEvent::Failed { kind: FailureKind::Stopping, .. })), "{ev:?}");
    // Every session is gone with the engine.
    assert_eq!(r.stats.lock().unwrap().live_sessions, 0);
    assert!(matches!(r.engine.submit(r.request("<s>[INST]x[/INST]")), Err(SubmitError::Stopping)));
}

#[test]
fn multimodal_prefix_cache_distinguishes_same_size_images_and_reuses_same_image() {
    use crate::backend::PreparedImage;
    use crate::vision::hash_rgb_image;

    let r = rig(cfg(), |b| b.has_vision = true, |_| "ok".into());
    let img_id = r.tok.specials().id("[IMG]").unwrap();
    let end_id = r.tok.specials().id("[IMG_END]").unwrap();
    let inst = r.tok.specials().id("[INST]").unwrap();
    let inst_end = r.tok.specials().id("[/INST]").unwrap();
    let bos = r.tok.specials().id("<s>").unwrap();
    let eos = r.tok.specials().id("</s>").unwrap();

    let make_img = |val: u8, offset: usize| {
        let rgb: Arc<[u8]> = Arc::from(vec![val; 28 * 28 * 3]);
        let hash = hash_rgb_image(28, 28, &rgb);
        PreparedImage {
            rgb_bytes: rgb,
            width: 28,
            height: 28,
            token_offset: offset,
            token_span: 2,
            content_hash: hash,
        }
    };

    // Turn 1 with image A (all-10s).
    let mut prompt1 = vec![bos, inst, img_id, end_id];
    prompt1.extend(r.tok.encode("what is this?").unwrap());
    prompt1.push(inst_end);
    let img_a = make_img(10, 2);
    let req1 = GenerationRequest {
        id: "m1".into(),
        prompt: prompt1.clone(),
        images: vec![img_a.clone()],
        max_tokens: 10,
        sampling: SamplingParams::greedy(),
        stop: Vec::new(),
        eos: vec![eos],
        priority: Priority::Interactive,
    };
    let ev1 = r.run(req1);
    assert_eq!(finished(&ev1).1.cached_tokens, 0);
    assert_eq!(r.stats.lock().unwrap().multimodal_prefills, 1);

    // Turn 2: follow-up on SAME image A -> must hit cache, 0 extra multimodal prefills!
    let mut prompt2 = prompt1.clone();
    prompt2.extend(r.tok.encode("ok").unwrap());
    prompt2.push(eos);
    prompt2.push(inst);
    prompt2.extend(r.tok.encode("more").unwrap());
    prompt2.push(inst_end);
    let req2 = GenerationRequest {
        id: "m2".into(),
        prompt: prompt2,
        images: vec![img_a.clone()],
        max_tokens: 10,
        sampling: SamplingParams::greedy(),
        stop: Vec::new(),
        eos: vec![eos],
        priority: Priority::Interactive,
    };
    let ev2 = r.run(req2);
    assert_eq!(finished(&ev2).1.cached_tokens, prompt1.len() + 3);
    assert_eq!(r.stats.lock().unwrap().multimodal_prefills, 1);

    // Turn 3: DIFFERENT image B of identical dimensions (identical token sequence!).
    // Must NOT reuse image A's cached state; must run multimodal prefill with image B.
    let img_b = make_img(250, 2);
    let req3 = GenerationRequest {
        id: "m3".into(),
        prompt: prompt1,
        images: vec![img_b.clone()],
        max_tokens: 10,
        sampling: SamplingParams::greedy(),
        stop: Vec::new(),
        eos: vec![eos],
        priority: Priority::Interactive,
    };
    let ev3 = r.run(req3);
    assert_eq!(finished(&ev3).1.cached_tokens, 0);
    let st = r.stats.lock().unwrap();
    assert_eq!(st.multimodal_prefills, 2);
    assert_eq!(st.generation_images.last().unwrap(), &vec![img_b.key()]);
}

#[test]
fn rejects_unsorted_overlapping_and_oob_images_before_prefill() {
    use crate::backend::PreparedImage;
    use crate::vision::hash_rgb_image;

    let r = rig(cfg(), |b| b.has_vision = true, |_| "ok".into());
    let make_img = |offset: usize, span: usize| -> PreparedImage {
        let rgb = vec![10u8; 28 * 28 * 3];
        PreparedImage {
            content_hash: hash_rgb_image(28, 28, &rgb),
            rgb_bytes: Arc::from(rgb),
            width: 28,
            height: 28,
            token_offset: offset,
            token_span: span,
        }
    };
    let prompt = vec![1, 3, 10, 13, 10, 13, 4];
    let eos = r.tok.specials().id("</s>").unwrap();
    let run_bad = |images: Vec<PreparedImage>| {
        let ev = r.run(GenerationRequest {
            id: "bad".into(),
            prompt: prompt.clone(),
            images,
            max_tokens: 4,
            sampling: SamplingParams::greedy(),
            stop: Vec::new(),
            eos: vec![eos],
            priority: Priority::Interactive,
        });
        assert!(
            matches!(ev.last(), Some(EngineEvent::Failed { kind: FailureKind::BadRequest, .. })),
            "expected BadRequest, got {ev:?}"
        );
    };
    // Out of order
    run_bad(vec![make_img(4, 2), make_img(2, 2)]);
    // Overlapping
    run_bad(vec![make_img(2, 3), make_img(4, 2)]);
    // Out of bounds
    run_bad(vec![make_img(6, 2)]);
    assert_eq!(r.stats.lock().unwrap().multimodal_prefills, 0);
}

// ---------------------------------------------------------------------------------------
// The disk tier.

/// Engine settings with a disk budget.
fn disk_cfg() -> EngineConfig {
    EngineConfig {
        disk_cache_bytes: 1 << 30,
        ..cfg()
    }
}

fn disk_rig(
    config: EngineConfig,
    disk: &Arc<std::sync::Mutex<MockDisk>>,
    reply: impl Fn(&str) -> String + Send + Sync + 'static,
) -> Rig {
    let d = Arc::clone(disk);
    rig(config, move |b| b.disk = Some(d), reply)
}

fn chat_reply(p: &str) -> String {
    // Control tokens do not decode to text.
    if p.ends_with("Noch was?") {
        "Ja.".into()
    } else {
        "Antwort eins mit etwas mehr Text".into()
    }
}

#[test]
fn saved_states_survive_a_restart_on_disk() {
    let disk = MockDisk::new();
    let first = "<s>[INST]Frage eins[/INST]";
    {
        let r = disk_rig(disk_cfg(), &disk, chat_reply);
        assert_eq!(content(&r.run(r.request(first))), "Antwort eins mit etwas mehr Text");
        // Nothing left memory yet.
        assert_eq!(disk.lock().unwrap().saves, 0);
        assert!(r.engine.shutdown(Duration::from_secs(5)));
    }
    // The shutdown wrote the prompt end and the generation end state.
    assert_eq!(disk.lock().unwrap().saves, 2);

    let r = disk_rig(disk_cfg(), &disk, chat_reply);
    assert_eq!(r.engine.status().disk_entries, 2);
    let second = format!("{first}Antwort eins mit etwas mehr Text</s>[INST]Noch was?[/INST]");
    let req = r.request(&second);
    let ev = r.run(req.clone());
    assert_eq!(content(&ev), "Ja.");
    let history_len = r.tok.encode(&format!("{first}Antwort eins mit etwas mehr Text</s>")).unwrap().len();
    assert_eq!(cached_tokens(&ev), history_len);
    // Only the new turn is prefilled, on top of the loaded state.
    assert_eq!(r.stats.lock().unwrap().prefilled_tokens(), req.prompt.len() - history_len);
    assert_eq!(disk.lock().unwrap().loads, 1);
    // The model saw exactly the prompt: the loaded history, then the new turn.
    assert_eq!(r.last_generation_input(), req.prompt);
    // The generation end state was taken over, like in memory: the prompt end is left.
    assert_eq!(r.engine.status().disk_entries, 1);
    assert_eq!(r.stale_uses(), 0);
}

#[test]
fn evicted_states_go_to_disk_and_serve_a_later_prompt() {
    let disk = MockDisk::new();
    let config = EngineConfig { prefix_cache_slots: 2, ..disk_cfg() };
    let r = disk_rig(config, &disk, |_| "x".into());
    let first = r.request("<s>[INST]Die erste Frage hier[/INST]");
    r.run(first.clone());
    for i in 0..3 {
        r.run(r.request(&format!("<s>[INST]Andere Frage {i}[/INST]")));
    }
    assert!(disk.lock().unwrap().saves >= 2, "{:?}", disk.lock().unwrap().saves);
    assert!(r.engine.status().disk_entries >= 2);
    // The first prompt left memory long ago; its prompt end comes back from disk.
    let prefills = r.stats.lock().unwrap().prefills.len();
    let ev = r.run(first.clone());
    assert_eq!(content(&ev), "x");
    assert_eq!(cached_tokens(&ev), first.prompt.len());
    assert_eq!(r.stats.lock().unwrap().prefills.len(), prefills);
    assert_eq!(disk.lock().unwrap().loads, 1);
    assert_eq!(r.last_generation_input(), first.prompt);
}

#[test]
fn a_lost_file_falls_back_to_prefill_and_leaves_the_index() {
    let disk = MockDisk::new();
    let first = "<s>[INST]Frage eins[/INST]";
    {
        let r = disk_rig(disk_cfg(), &disk, chat_reply);
        r.run(r.request(first));
        assert!(r.engine.shutdown(Duration::from_secs(5)));
    }
    let r = disk_rig(disk_cfg(), &disk, chat_reply);
    assert_eq!(r.engine.status().disk_entries, 2);
    // Both files vanish behind the engine's back.
    let keys = disk.lock().unwrap().keys();
    for key in keys {
        disk.lock().unwrap().delete(&key);
    }
    let second = format!("{first}Antwort eins mit etwas mehr Text</s>[INST]Noch was?[/INST]");
    let req = r.request(&second);
    let ev = r.run(req.clone());
    assert_eq!(content(&ev), "Ja.");
    assert_eq!(cached_tokens(&ev), 0);
    assert_eq!(r.stats.lock().unwrap().prefilled_tokens(), req.prompt.len());
    assert_eq!(disk.lock().unwrap().misses, 1);
    // The missing file left the index; the prompt end is still listed until it misses too.
    assert_eq!(r.engine.status().disk_entries, 1);
    assert_eq!(r.stale_uses(), 0);
}

#[test]
fn startup_indexes_usable_files_and_deletes_the_rest() {
    let disk = MockDisk::new();
    let tokens = vec![1u32, 2, 3, 4];
    let good = snapshot_key(&tokens, &[]);
    {
        let mut d = disk.lock().unwrap();
        d.plant(good, encode_meta(EntryKind::Snapshot, &tokens, &[]), 5000);
        // Meta that is not ours, a name that does not match the history, an empty history.
        d.plant([1; 32], b"not a spule meta".to_vec(), 5000);
        d.plant([2; 32], encode_meta(EntryKind::Snapshot, &tokens, &[]), 5000);
        d.plant(snapshot_key(&[], &[]), encode_meta(EntryKind::Snapshot, &[], &[]), 5000);
    }
    let r = disk_rig(disk_cfg(), &disk, |_| "x".into());
    assert_eq!(r.engine.status().disk_entries, 1);
    let d = disk.lock().unwrap();
    assert_eq!(d.keys(), vec![good]);
    assert_eq!(d.prunes, 1);
}

#[test]
fn startup_keeps_the_newest_files_within_the_budget() {
    let disk = MockDisk::new();
    let keys: Vec<_> = (0..3u32)
        .map(|i| {
            let tokens = vec![10 + i, 20, 30];
            let key = snapshot_key(&tokens, &[]);
            // Planted in order: the last one is the newest.
            disk.lock().unwrap().plant(key, encode_meta(EntryKind::Snapshot, &tokens, &[]), 4000);
            key
        })
        .collect();
    let config = EngineConfig { disk_cache_bytes: 9000, ..cfg() };
    let r = disk_rig(config, &disk, |_| "x".into());
    assert_eq!(r.engine.status().disk_entries, 2);
    let mut left = disk.lock().unwrap().keys();
    left.sort();
    let mut newest = vec![keys[1], keys[2]];
    newest.sort();
    assert_eq!(left, newest);
}

#[test]
fn the_disk_budget_evicts_the_least_recently_used_files() {
    let disk = MockDisk::new();
    // Room for about two of these states (4096 + 64 bytes per token each).
    let config = EngineConfig {
        prefix_cache_slots: 2,
        disk_cache_bytes: 2 * (4096 + 64 * 40),
        ..cfg()
    };
    let r = disk_rig(config, &disk, |_| "x".into());
    for i in 0..6 {
        r.run(r.request(&format!("<s>[INST]Frage Nummer {i} mit Text[/INST]")));
    }
    let d = disk.lock().unwrap();
    assert!(d.saves >= 3, "saves {}", d.saves);
    assert!(d.prunes >= 1, "prunes {}", d.prunes);
    assert!(d.keys().len() <= 2, "files {}", d.keys().len());
    drop(d);
    assert!(r.engine.status().disk_entries <= 2);
}

#[test]
fn failed_saves_cost_only_the_file() {
    let disk = MockDisk::new();
    let config = EngineConfig { prefix_cache_slots: 2, ..disk_cfg() };
    let r = disk_rig(config, &disk, |_| "x".into());
    disk.lock().unwrap().fail_save = Some(BackendError::OutOfMemory("mock: write queue full".into()));
    for i in 0..3 {
        let ev = r.run(r.request(&format!("<s>[INST]Frage {i}[/INST]")));
        assert_eq!(content(&ev), "x");
    }
    assert_eq!(r.engine.status().state, EngineState::Ready);
    assert!(r.engine.status().disk_entries >= 1);
    // A rank without a directory turns the tier off, nothing else.
    disk.lock().unwrap().fail_save = Some(BackendError::Unsupported("mock: no directory".into()));
    for i in 3..6 {
        assert_eq!(content(&r.run(r.request(&format!("<s>[INST]Frage {i}[/INST]")))), "x");
    }
    assert_eq!(r.engine.status().state, EngineState::Ready);
    let saves = disk.lock().unwrap().saves;
    r.run(r.request("<s>[INST]Noch eine[/INST]"));
    assert_eq!(disk.lock().unwrap().saves, saves);
}

#[test]
fn a_backend_without_snapshot_files_serves_without_the_tier() {
    let r = rig(disk_cfg(), |_| {}, |_| "x".into());
    assert_eq!(content(&r.run(r.request("<s>[INST]Hallo[/INST]"))), "x");
    assert_eq!(r.engine.status().disk_entries, 0);
    assert!(r.engine.shutdown(Duration::from_secs(5)));
}

#[test]
fn a_reply_sent_back_in_another_spelling_continues_a_state_from_disk() {
    let tok = Arc::new(toy_tokenizer_with_merges(&[("E", "i")]));
    let eos = tok.specials().id("</s>").unwrap();
    let mut reply = toy_tokenizer().encode("Eins und noch viel mehr.").unwrap();
    reply.push(eos);
    let generated = reply.clone();
    let disk = MockDisk::new();
    let start = |disk: &Arc<std::sync::Mutex<MockDisk>>| {
        let reply = reply.clone();
        let mut backend = MockBackend::new(Arc::new(move |_: &[u32]| reply.clone()));
        backend.disk = Some(Arc::clone(disk));
        let stats = Arc::clone(&backend.stats);
        let faults = Arc::clone(&backend.faults);
        let engine = EngineHandle::start(move || Ok(backend), Arc::clone(&tok), disk_cfg());
        wait_loaded(&engine);
        wait_idle(&engine);
        Rig { tok: Arc::clone(&tok), engine, stats, faults }
    };
    let first = "<s>[INST]Hallo[/INST]";
    let first_len;
    {
        let r = start(&disk);
        let req = r.request(first);
        first_len = req.prompt.len();
        r.run(req);
        assert!(r.engine.shutdown(Duration::from_secs(5)));
    }
    let r = start(&disk);
    let second = format!("{first}Eins und noch viel mehr.</s>[INST]Weiter?[/INST]");
    let req = r.request(&second);
    let canonical_len = req.prompt.len();
    let ev = r.run(req);
    let history_len = first_len + generated.len();
    assert_eq!(cached_tokens(&ev), history_len);
    let input = r.last_generation_input();
    assert_eq!(input[first_len..history_len], generated[..]);
    assert_eq!(input.len(), canonical_len + 1);
    assert_eq!(disk.lock().unwrap().loads, 1);
}

#[test]
fn states_that_leave_memory_are_written_once_no_job_waits() {
    let disk = MockDisk::new();
    let config = EngineConfig { prefix_cache_slots: 2, ..disk_cfg() };
    let d = Arc::clone(&disk);
    let r = rig(
        config,
        move |b| {
            b.disk = Some(d);
            b.step_delay = Duration::from_millis(2);
        },
        |_| "y".repeat(20),
    );
    // Four jobs at once: each one evicts the states of the one before, while the
    // next one already waits.
    let handles: Vec<_> = (0..4)
        .map(|i| r.engine.submit(r.request(&format!("<s>[INST]Frage {i} mit Text[/INST]"))).expect("submit"))
        .collect();
    for h in handles {
        assert!(matches!(collect(h).last(), Some(EngineEvent::Finished { .. })));
    }
    wait_idle(&r.engine);
    let prefills = r.stats.lock().unwrap().prefills.len();
    let d = disk.lock().unwrap();
    assert!(d.saves >= 2, "saves {}", d.saves);
    // Every write came after the last job's prefill: none while a job waited.
    assert!(d.save_log.iter().all(|(_, p)| *p == prefills), "{:?} of {prefills}", d.save_log);
    drop(d);
    assert_eq!(r.engine.status().disk_entries, disk.lock().unwrap().keys().len());
}

#[test]
fn memory_pressure_drops_saved_states_without_writing_them() {
    let disk = MockDisk::new();
    let config = EngineConfig { prefix_cache_slots: 8, ..disk_cfg() };
    let r = disk_rig(config, &disk, |_| "x".into());
    for i in 0..2 {
        r.run(r.request(&format!("<s>[INST]Frage {i} mit Text[/INST]")));
    }
    assert_eq!(r.engine.status().cache_entries, 4);
    // A full GPU: the next copy of a state needs a saved one freed first.
    let live = r.stats.lock().unwrap().live_sessions;
    r.faults.lock().unwrap().max_live_sessions = Some(live);
    let ev = r.run(r.request("<s>[INST]Ganz neue Frage[/INST]"));
    assert_eq!(content(&ev), "x");
    // One state went to make room (4 - 1 + 2), and it went without a file: writing it
    // would have needed host memory, which is the same memory.
    assert_eq!(r.engine.status().cache_entries, 5);
    assert_eq!(disk.lock().unwrap().saves, 0);
    assert_eq!(r.engine.status().state, EngineState::Ready);
}

/// Sessions of 100 bytes each.
fn sized(b: &mut MockBackend) {
    b.session_bytes = 100;
}

#[test]
fn saved_states_stay_within_the_byte_budget() {
    let config = EngineConfig { prefix_cache_slots: 8, prefix_cache_bytes: Some(350), ..cfg() };
    let r = rig(config, sized, |_| "x".into());
    for i in 0..5 {
        r.run(r.request(&format!("<s>[INST]Frage {i} mit Text[/INST]")));
        let st = r.engine.status();
        assert!(st.cache_bytes <= 350 && st.cache_entries <= 3, "{} bytes, {}", st.cache_bytes, st.cache_entries);
    }
    assert_eq!(r.engine.status().cache_entries, 3);
    // The last conversation is still there.
    let ev = r.run(r.request("<s>[INST]Frage 4 mit Text[/INST]x</s>[INST]Und?[/INST]"));
    assert!(cached_tokens(&ev) > 0);
}

#[test]
fn states_over_the_byte_budget_go_to_disk() {
    let disk = MockDisk::new();
    let config = EngineConfig { prefix_cache_slots: 8, prefix_cache_bytes: Some(350), ..disk_cfg() };
    let d = Arc::clone(&disk);
    let r = rig(
        config,
        move |b| {
            b.disk = Some(d);
            b.session_bytes = 100;
        },
        |_| "x".into(),
    );
    for i in 0..4 {
        r.run(r.request(&format!("<s>[INST]Frage {i} mit Text[/INST]")));
    }
    let st = r.engine.status();
    // Idle, the engine keeps room for the two states of the next request.
    assert_eq!((st.cache_entries, st.disk_pending), (1, 0));
    assert_eq!(st.cache_bytes, 100);
    assert!(st.disk_entries >= 4, "{} on disk", st.disk_entries);
    // The first conversation comes back from there.
    let ev = r.run(r.request("<s>[INST]Frage 0 mit Text[/INST]x</s>[INST]Und?[/INST]"));
    assert!(cached_tokens(&ev) > 0);
    assert!(disk.lock().unwrap().loads > 0);
}

#[test]
fn saved_states_leave_the_memory_reserve_free() {
    let config = EngineConfig { prefix_cache_slots: 8, memory_reserve: 500, ..cfg() };
    let r = rig(config, sized, |_| "x".into());
    r.faults.lock().unwrap().memory = Some(1000);
    for i in 0..6 {
        r.run(r.request(&format!("<s>[INST]Frage {i} mit Text[/INST]")));
        let live = r.stats.lock().unwrap().live_sessions;
        assert!(live <= 5, "{live} sessions of 100 bytes leave less than 500 of 1000");
    }
    assert!(r.engine.status().cache_entries >= 3);
}

#[test]
fn an_idle_engine_gives_memory_back_when_others_need_it() {
    let config = EngineConfig { prefix_cache_slots: 8, memory_reserve: 500, ..cfg() };
    let r = rig(config, sized, |_| "x".into());
    r.faults.lock().unwrap().memory = Some(10_000);
    for i in 0..3 {
        r.run(r.request(&format!("<s>[INST]Frage {i} mit Text[/INST]")));
    }
    assert_eq!(r.engine.status().cache_entries, 6);
    // Another program takes the memory; nobody sends a request.
    r.faults.lock().unwrap().memory = Some(700);
    let deadline = Instant::now() + Duration::from_secs(5);
    while r.engine.status().cache_entries > 2 {
        assert!(Instant::now() < deadline, "{} states", r.engine.status().cache_entries);
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(r.engine.status().state, EngineState::Ready);
}

#[test]
fn too_little_memory_for_the_reserve_still_serves_and_continues_a_conversation() {
    let config = EngineConfig { prefix_cache_slots: 8, memory_reserve: 500, ..cfg() };
    let r = rig(config, sized, |_| "x".into());
    // Never 500 free, whatever goes.
    r.faults.lock().unwrap().memory = Some(400);
    let ev = r.run(r.request("<s>[INST]Frage mit Text[/INST]"));
    assert_eq!(content(&ev), "x");
    // The end state is kept, but no copy was made for the prompt's end.
    assert_eq!(r.engine.status().cache_entries, 1);
    assert_eq!(r.stats.lock().unwrap().forks, 0);
    let ev = r.run(r.request("<s>[INST]Frage mit Text[/INST]x</s>[INST]Und?[/INST]"));
    assert_eq!(content(&ev), "x");
    assert!(cached_tokens(&ev) > 0);
    // Another conversation replaces it.
    r.run(r.request("<s>[INST]Etwas anderes[/INST]"));
    assert_eq!(r.engine.status().cache_entries, 1);
}

#[test]
fn states_wait_in_memory_while_the_write_queue_is_full() {
    let disk = MockDisk::new();
    let config = EngineConfig { prefix_cache_slots: 8, prefix_cache_bytes: Some(350), ..disk_cfg() };
    let d = Arc::clone(&disk);
    let r = rig(
        config,
        move |b| {
            b.disk = Some(d);
            b.session_bytes = 100;
        },
        |_| "x".into(),
    );
    // The write queue is full: no headroom is made, and within the budget no state goes.
    r.faults.lock().unwrap().pending_writes = 1000;
    r.run(r.request("<s>[INST]Frage 0 mit Text[/INST]"));
    std::thread::sleep(Duration::from_millis(150));
    assert_eq!((r.engine.status().cache_entries, disk.lock().unwrap().saves), (2, 0));
    // Over the budget now: the states stay, and are found, until the queue has room.
    let ev = r.run(r.request("<s>[INST]Frage 1 mit Text[/INST]"));
    assert_eq!(content(&ev), "x");
    assert_eq!(disk.lock().unwrap().saves, 0);
    let ev = r.run(r.request("<s>[INST]Frage 0 mit Text[/INST]x</s>[INST]Und?[/INST]"));
    assert!(cached_tokens(&ev) > 0);
    r.faults.lock().unwrap().pending_writes = 0;
    let first = r.tok.encode("<s>[INST]Frage 1 mit Text[/INST]").unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while !disk.lock().unwrap().histories().iter().any(|h| h.starts_with(&first)) {
        assert!(Instant::now() < deadline, "the state never reached the disk");
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn a_failed_save_between_requests_keeps_the_state() {
    let disk = MockDisk::new();
    // The first request leaves 200 bytes and would like 200 more.
    let config = EngineConfig { prefix_cache_slots: 8, prefix_cache_bytes: Some(350), ..disk_cfg() };
    disk.lock().unwrap().fail_save = Some(BackendError::OutOfMemory("mock: worker queue full".into()));
    let d = Arc::clone(&disk);
    let r = rig(
        config,
        move |b| {
            b.disk = Some(d);
            b.session_bytes = 100;
        },
        |_| "x".into(),
    );
    r.run(r.request("<s>[INST]Frage 0 mit Text[/INST]"));
    let deadline = Instant::now() + Duration::from_secs(5);
    while disk.lock().unwrap().fail_save.is_some() {
        assert!(Instant::now() < deadline, "nothing was saved");
        std::thread::sleep(Duration::from_millis(5));
    }
    // It stays, and the save is not tried again until another request has ended.
    std::thread::sleep(Duration::from_millis(150));
    assert_eq!((r.engine.status().cache_entries, disk.lock().unwrap().saves), (2, 0));
    r.run(r.request("<s>[INST]Frage 1 mit Text[/INST]"));
    let deadline = Instant::now() + Duration::from_secs(5);
    while disk.lock().unwrap().saves == 0 {
        assert!(Instant::now() < deadline, "no save after the next request");
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn unused_buffers_go_before_saved_states() {
    let config = EngineConfig { prefix_cache_slots: 8, memory_reserve: 500, ..cfg() };
    let r = rig(config, sized, |_| "x".into());
    r.faults.lock().unwrap().memory = Some(10_000);
    r.run(r.request("<s>[INST]Frage mit Text[/INST]"));
    assert_eq!(r.engine.status().cache_entries, 2);
    // 400 free with the spare session, 500 without it: both states can stay.
    r.faults.lock().unwrap().memory = Some(700);
    let deadline = Instant::now() + Duration::from_secs(5);
    while r.stats.lock().unwrap().live_sessions > 2 {
        assert!(Instant::now() < deadline, "the spare is still there");
        std::thread::sleep(Duration::from_millis(5));
    }
    std::thread::sleep(Duration::from_millis(80));
    assert_eq!(r.engine.status().cache_entries, 2);
    assert!(r.stats.lock().unwrap().releases > 0);
}

#[test]
fn prefix_forks_without_memory_to_spare_do_not_split_the_prefill() {
    let config = EngineConfig { prefix_cache_slots: 8, snapshot_block: 16, memory_reserve: 500, ..cfg() };
    let prompt = format!("<s>[INST]{}[/INST]", "Text ".repeat(20));
    let run = |memory: u64| {
        let r = rig(
            config.clone(),
            |b| {
                b.session_bytes = 100;
                b.prefix_forks = true;
            },
            |_| "x".into(),
        );
        r.faults.lock().unwrap().memory = Some(memory);
        r.run(r.request(&prompt));
        let st = r.stats.lock().unwrap().clone();
        (st.prefills, st.prefix_forks)
    };
    let (whole, forks) = run(10_000);
    assert!(forks > 0);
    assert_eq!(run(400), (whole, 0));
}

#[test]
fn the_shutdown_writes_saved_states_least_recently_used_first() {
    let disk = MockDisk::new();
    let r = disk_rig(disk_cfg(), &disk, chat_reply);
    let prompts = ["<s>[INST]Erste Frage[/INST]", "<s>[INST]Zweite Frage[/INST]", "<s>[INST]Dritte Frage[/INST]"];
    for p in prompts {
        r.run(r.request(p));
    }
    assert_eq!(disk.lock().unwrap().saves, 0);
    assert!(r.engine.shutdown(Duration::from_secs(5)));
    let encoded: Vec<Vec<u32>> = prompts.iter().map(|p| r.tok.encode(p).unwrap()).collect();
    let d = disk.lock().unwrap();
    let order: Vec<usize> = d
        .save_log
        .iter()
        .map(|(h, _)| encoded.iter().position(|e| h.starts_with(e)).expect("a known prompt"))
        .collect();
    // Prompt end and generation end state of each, oldest first: the files' times
    // keep the order of use for the next start.
    assert_eq!(order, vec![0, 0, 1, 1, 2, 2]);
}

#[test]
fn short_states_stay_off_the_disk() {
    let disk = MockDisk::new();
    let prompt = "<s>[INST]Frage eins[/INST]";
    let config = EngineConfig { disk_min_tokens: 10_000, ..disk_cfg() };
    {
        let r = disk_rig(config.clone(), &disk, chat_reply);
        r.run(r.request(prompt));
        assert!(r.engine.shutdown(Duration::from_secs(5)));
    }
    assert_eq!(disk.lock().unwrap().saves, 0);
    // A file of a short state (from a run with another floor) is not loaded either: its
    // fixed part takes about as long to read as the prefill it saves.
    let tokens = toy_tokenizer().encode(prompt).unwrap();
    let head = tokens[..tokens.len() - 2].to_vec();
    disk.lock()
        .unwrap()
        .plant(snapshot_key(&head, &[]), encode_meta(EntryKind::Snapshot, &head, &[]), 5000);
    let r = disk_rig(config, &disk, chat_reply);
    assert_eq!(r.engine.status().disk_entries, 1);
    let ev = r.run(r.request(prompt));
    assert_eq!(cached_tokens(&ev), 0);
    let d = disk.lock().unwrap();
    assert_eq!((d.loads, d.misses), (0, 0));
}

#[test]
fn a_prefix_on_disk_a_few_dozen_tokens_shorter_does_not_keep_a_state_off_it() {
    // The prompt end, the generation end and the block snapshot below them lie a few
    // hundred tokens apart and serve different follow-ups: each gets its own file.
    let disk = MockDisk::new();
    let prompt = format!("<s>[INST]{}[/INST]", "Lange Frage ".repeat(40));
    let tokens = toy_tokenizer().encode(&prompt).unwrap();
    let head = tokens[..tokens.len() - 40].to_vec();
    disk.lock()
        .unwrap()
        .plant(snapshot_key(&head, &[]), encode_meta(EntryKind::Snapshot, &head, &[]), 5000);
    // The planted file is too short to be loaded; the states of this prompt are not.
    let config = EngineConfig { disk_min_tokens: tokens.len() - 20, ..disk_cfg() };
    let r = disk_rig(config, &disk, chat_reply);
    assert_eq!(r.engine.status().disk_entries, 1);
    r.run(r.request(&prompt));
    assert!(r.engine.shutdown(Duration::from_secs(5)));
    let d = disk.lock().unwrap();
    assert_eq!(d.loads, 0);
    let saved: Vec<&Vec<u32>> = d.save_log.iter().map(|(h, _)| h).collect();
    assert_eq!(saved.len(), 2, "{saved:?}");
    assert_eq!(saved[0], &tokens);
    assert!(saved[1].len() > tokens.len() && saved[1].starts_with(&tokens));
}

// ---------------------------------------------------------------------------------------
// Several requests at once: time-slicing, priorities and the queue.

/// Collects a job's events on a thread, with the time each one arrived.
fn collect_timed(job: JobHandle) -> std::thread::JoinHandle<Vec<(Instant, EngineEvent)>> {
    std::thread::spawn(move || {
        let mut job = job;
        let mut events = Vec::new();
        while let Some(ev) = job.events.blocking_recv() {
            let done = matches!(ev, EngineEvent::Finished { .. } | EngineEvent::Failed { .. });
            events.push((Instant::now(), ev));
            if done {
                job.cancel.disarm();
                break;
            }
        }
        events
    })
}

fn untimed(events: &[(Instant, EngineEvent)]) -> Vec<EngineEvent> {
    events.iter().map(|(_, e)| e.clone()).collect()
}

fn first_output_at(events: &[(Instant, EngineEvent)]) -> Instant {
    events
        .iter()
        .find(|(_, e)| matches!(e, EngineEvent::Output(_)))
        .map(|(t, _)| *t)
        .expect("an output")
}

fn last_at(events: &[(Instant, EngineEvent)]) -> Instant {
    events.last().map(|(t, _)| *t).expect("an event")
}

fn queued_positions(events: &[(Instant, EngineEvent)]) -> Vec<usize> {
    events
        .iter()
        .filter_map(|(_, e)| match e {
            EngineEvent::Queued { position, .. } => Some(*position),
            _ => None,
        })
        .collect()
}

fn numbered_reply(p: &str) -> String {
    // A different, longish answer per prompt.
    let n = p.chars().filter(|c| c.is_ascii_digit()).collect::<String>();
    format!("Antwort {n}: ") + &"bla ".repeat(30 + n.len() * 7)
}

#[test]
fn requests_run_side_by_side_and_produce_what_they_produce_alone() {
    let prompts: Vec<String> = (1..=4).map(|i| format!("<s>[INST]Frage {}[/INST]", "7".repeat(i))).collect();
    // One after the other.
    let serial = rig(EngineConfig { max_active: 1, ..cfg() }, |_| {}, numbered_reply);
    let alone: Vec<String> = prompts.iter().map(|p| content(&serial.run(serial.request(p)))).collect();

    let r = rig(cfg(), |b| b.step_delay = Duration::from_millis(1), numbered_reply);
    let handles: Vec<_> = prompts
        .iter()
        .map(|p| collect_timed(r.engine.submit(r.request(p)).expect("submit")))
        .collect();
    let runs: Vec<Vec<(Instant, EngineEvent)>> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    wait_idle(&r.engine);
    for (run, want) in runs.iter().zip(&alone) {
        assert_eq!(&content(&untimed(run)), want);
        assert!(queued_positions(run).is_empty(), "four slots: nobody waits");
    }
    // Interleaved: every request had output before the first one finished.
    let first_end = runs.iter().map(|r| last_at(r)).min().unwrap();
    for run in &runs {
        assert!(first_output_at(run) < first_end);
    }
    assert_eq!(r.stale_uses(), 0);
    assert_eq!(r.engine.status().completed, 4);
}

#[test]
fn a_new_request_does_not_wait_for_a_long_generation() {
    let r = rig(
        cfg(),
        |b| b.step_delay = Duration::from_millis(1),
        |p| if p.contains("kurz") { "fertig".into() } else { "x".repeat(20_000) },
    );
    let mut long = r.engine.submit(r.request("<s>[INST]lang[/INST]")).unwrap();
    while let Some(ev) = long.events.blocking_recv() {
        if matches!(ev, EngineEvent::Output(_)) {
            break;
        }
    }
    let t = Instant::now();
    let ev = collect(r.engine.submit(r.request("<s>[INST]kurz[/INST]")).unwrap());
    assert_eq!(content(&ev), "fertig");
    assert!(t.elapsed() < Duration::from_secs(2), "{:?}", t.elapsed());
    assert!(r.engine.status().busy, "the long one still runs");
    drop(long);
    wait_idle(&r.engine);
    assert_eq!(r.stale_uses(), 0);
}

#[test]
fn a_newcomer_waits_for_one_slice_only() {
    let config = EngineConfig { prefill_slice: Some(32), snapshot_block: 0, ..cfg() };
    let r = rig(config, |b| b.prefill_per_token = Duration::from_millis(4), |_| "ok".into());
    let doc = r.request(&format!("<s>[INST]Dokument: {}[/INST]", "Satz. ".repeat(60)));
    let long = r.engine.submit(doc).unwrap();
    let short = r.request("<s>[INST]kurze Frage[/INST]");
    let len = short.prompt.len();
    assert!(len < 20, "{len}");
    let slices = || r.stats.lock().unwrap().prefills.len();
    // Submitted at the start of a slice: that one ends, then the newcomer runs.
    let from = slices().max(2);
    while slices() <= from {
        std::thread::sleep(Duration::from_micros(200));
    }
    let running = slices();
    // Past the moment between two slices, when waiting requests are admitted.
    std::thread::sleep(Duration::from_millis(20));
    let ev = untimed(&collect_timed(r.engine.submit(short).unwrap()).join().unwrap());
    let after = r.stats.lock().unwrap().prefills[running..].to_vec();
    assert_eq!(content(&ev), "ok");
    // The slice that ran, then the newcomer to its end: no other slice before or within.
    assert_eq!(after, [32, len]);
    drop(long);
    wait_idle(&r.engine);
}

#[test]
fn the_models_prefill_slice_applies_unless_configured() {
    // The mock's own slice is 4096.
    let slices = |prefill_slice| {
        let r = rig(EngineConfig { prefill_slice, snapshot_block: 0, ..cfg() }, |b| b.max_context = 32_768, |_| "ok".into());
        let doc = r.request(&format!("<s>[INST]{}[/INST]", "Satz. ".repeat(2000)));
        let len = doc.prompt.len();
        r.run(doc);
        let p = r.stats.lock().unwrap().prefills.clone();
        assert_eq!(p.iter().sum::<usize>(), len);
        assert!(len > 8192, "{len}");
        p[0]
    };
    assert_eq!(slices(None), 4096);
    assert_eq!(slices(Some(2048)), 2048);
}

#[test]
fn long_prompts_prefill_in_slices_while_others_decode() {
    let config = EngineConfig { prefill_slice: Some(16), snapshot_block: 0, ..cfg() };
    let r = rig(
        config,
        |b| {
            b.step_delay = Duration::from_millis(1);
            b.prefill_per_token = Duration::from_micros(200);
        },
        |p| if p.contains("Dokument") { "gelesen".into() } else { "x".repeat(3000) },
    );
    let mut long = r.engine.submit(r.request("<s>[INST]erzähl[/INST]")).unwrap();
    while let Some(ev) = long.events.blocking_recv() {
        if matches!(ev, EngineEvent::Output(_)) {
            break;
        }
    }
    let before = r.stats.lock().unwrap().prefills.len();
    let doc = format!("<s>[INST]Dokument: {}[/INST]", "Satz. ".repeat(60));
    let len = r.tok.encode(&doc).unwrap().len();
    let reader = collect_timed(r.engine.submit(r.request(&doc)).unwrap());
    // The decoding request keeps producing while the document is read.
    let mut outputs = 0;
    while let Some(ev) = long.events.blocking_recv() {
        if matches!(ev, EngineEvent::Output(_)) {
            outputs += 1;
        }
        if r.stats.lock().unwrap().prefills.len() > before + 3 {
            break;
        }
    }
    let ev = untimed(&reader.join().unwrap());
    assert_eq!(content(&ev), "gelesen");
    let prefills = r.stats.lock().unwrap().prefills[before..].to_vec();
    assert_eq!(prefills.iter().sum::<usize>(), len, "{prefills:?}");
    assert!(prefills.len() >= len / 32, "{prefills:?}");
    // The slice holds alone too: the same slices whatever else runs. Only the last one
    // takes a short rest along (under two slices in all).
    let (last, body) = prefills.split_last().unwrap();
    assert!(body.iter().all(|&n| n == 16), "{prefills:?}");
    assert!((16..32).contains(last), "{prefills:?}");
    assert!(outputs > 0);
    drop(long);
    wait_idle(&r.engine);
}

#[test]
fn interactive_requests_get_the_larger_share() {
    let r = rig(cfg(), |b| b.step_delay = Duration::from_millis(1), |_| "wort ".repeat(150));
    let mut background = r.request("<s>[INST]Hintergrund[/INST]");
    background.priority = Priority::Background;
    let background = collect_timed(r.engine.submit(background).unwrap());
    std::thread::sleep(Duration::from_millis(5));
    let interactive = collect_timed(r.engine.submit(r.request("<s>[INST]Vordergrund[/INST]")).unwrap());
    let (b, i) = (background.join().unwrap(), interactive.join().unwrap());
    assert_eq!(content(&untimed(&b)), content(&untimed(&i)));
    // Same work, started later, ends first.
    assert!(last_at(&i) < last_at(&b));
}

#[test]
fn waiting_requests_hear_their_position_and_interactive_ones_go_first() {
    let config = EngineConfig { max_active: 1, ..cfg() };
    let r = rig(config, |b| b.step_delay = Duration::from_millis(1), numbered_reply);
    let running = collect_timed(r.engine.submit(r.request("<s>[INST]Eins 1[/INST]")).unwrap());
    while r.engine.status().active == 0 {
        std::thread::sleep(Duration::from_millis(1));
    }
    let mut batch = r.request("<s>[INST]Zwei 22[/INST]");
    batch.priority = Priority::Background;
    let batch = r.engine.submit(batch).unwrap();
    assert_eq!(batch.queue_position, Some(1));
    let chat = r.engine.submit(r.request("<s>[INST]Drei 333[/INST]")).unwrap();
    assert_eq!(chat.queue_position, Some(1), "ahead of the background request");
    let queue = r.engine.queue();
    assert_eq!(queue.active.len(), 1);
    let order: Vec<(usize, Priority)> = queue.waiting.iter().map(|w| (w.position, w.priority)).collect();
    assert_eq!(order, vec![(1, Priority::Interactive), (2, Priority::Background)]);
    let (batch, chat) = (collect_timed(batch), collect_timed(chat));
    let (running, batch, chat) = (running.join().unwrap(), batch.join().unwrap(), chat.join().unwrap());
    assert_eq!(queued_positions(&batch), vec![1, 2, 1]);
    assert_eq!(queued_positions(&chat), vec![1]);
    assert!(last_at(&running) < first_output_at(&chat));
    assert!(last_at(&chat) < first_output_at(&batch));
    for (run, n) in [(&running, "1"), (&chat, "333"), (&batch, "22")] {
        assert_eq!(content(&untimed(run)), numbered_reply(n));
    }
}

#[test]
fn a_client_that_leaves_the_queue_frees_its_place_at_once() {
    let config = EngineConfig { max_active: 1, queue_capacity: 1, ..cfg() };
    let r = rig(config, |b| b.step_delay = Duration::from_millis(2), |_| "y".repeat(300));
    let running = r.engine.submit(r.request("<s>[INST]a[/INST]")).unwrap();
    while r.engine.status().active == 0 {
        std::thread::sleep(Duration::from_millis(1));
    }
    let waiting = r.engine.submit(r.request("<s>[INST]b[/INST]")).unwrap();
    assert!(matches!(r.engine.submit(r.request("<s>[INST]c[/INST]")), Err(SubmitError::Busy)));
    drop(waiting);
    assert_eq!(r.engine.status().queued, 0);
    let next = r.engine.submit(r.request("<s>[INST]c[/INST]")).expect("room again");
    assert!(matches!(collect(running).last(), Some(EngineEvent::Finished { .. })));
    assert!(matches!(collect(next).last(), Some(EngineEvent::Finished { .. })));
    wait_idle(&r.engine);
    // The client that left never reached the model.
    assert_eq!(r.stats.lock().unwrap().generation_inputs.len(), 2);
}

#[test]
fn requests_that_wait_too_long_are_refused() {
    let config = EngineConfig {
        max_active: 1,
        max_queue_wait: Some(Duration::from_millis(30)),
        ..cfg()
    };
    let r = rig(config, |b| b.step_delay = Duration::from_millis(1), |_| "y".repeat(400));
    let running = r.engine.submit(r.request("<s>[INST]a[/INST]")).unwrap();
    while r.engine.status().active == 0 {
        std::thread::sleep(Duration::from_millis(1));
    }
    let t = Instant::now();
    let ev = collect(r.engine.submit(r.request("<s>[INST]b[/INST]")).unwrap());
    assert!(matches!(ev.last(), Some(EngineEvent::Failed { kind: FailureKind::QueueTimeout, .. })), "{ev:?}");
    assert!(t.elapsed() < Duration::from_millis(300), "{:?}", t.elapsed());
    assert!(matches!(collect(running).last(), Some(EngineEvent::Finished { .. })));
}

#[test]
fn a_request_out_of_memory_waits_for_another_to_end() {
    let config = EngineConfig { prefix_cache_slots: 0, ..cfg() };
    let r = rig(config, |b| b.step_delay = Duration::from_millis(1), numbered_reply);
    let a = collect_timed(r.engine.submit(r.request("<s>[INST]Eins 1[/INST]")).unwrap());
    let b = collect_timed(r.engine.submit(r.request("<s>[INST]Zwei 22[/INST]")).unwrap());
    while r.stats.lock().unwrap().decode_steps < 4 {
        std::thread::sleep(Duration::from_millis(1));
    }
    // Nothing to free (no cache, the spare is in use): one waits for the other.
    r.faults.lock().unwrap().decode_oom = 1;
    let (a, b) = (a.join().unwrap(), b.join().unwrap());
    assert_eq!(content(&untimed(&a)), numbered_reply("1"));
    assert_eq!(content(&untimed(&b)), numbered_reply("22"));
    assert_eq!(r.faults.lock().unwrap().decode_oom, 0);
    assert_eq!(r.stale_uses(), 0);
}

#[test]
fn a_request_back_from_waiting_for_memory_does_not_hold_up_a_newcomer() {
    let config = EngineConfig { prefix_cache_slots: 0, max_active: 2, ..cfg() };
    let r = rig(
        config,
        |b| b.step_delay = Duration::from_millis(1),
        |p| if p.contains("neu") { "ok".into() } else { "x".repeat(400) },
    );
    let a = collect_timed(r.engine.submit(r.request("<s>[INST]eins[/INST]")).unwrap());
    let b = collect_timed(r.engine.submit(r.request("<s>[INST]zwei[/INST]")).unwrap());
    while r.stats.lock().unwrap().decode_steps < 4 {
        std::thread::sleep(Duration::from_millis(1));
    }
    // One waits for memory while the other computes alone to its end.
    r.faults.lock().unwrap().decode_oom = 1;
    let start = Instant::now();
    let new = collect_timed(r.engine.submit(r.request("<s>[INST]neu[/INST]")).unwrap());
    let (a, b, new) = (a.join().unwrap(), b.join().unwrap(), new.join().unwrap());
    let first_end = last_at(&a).min(last_at(&b));
    let alone = first_end - start;
    let wait = first_output_at(&new) - first_end;
    assert!(wait < alone / 4, "{wait:?} of {alone:?}");
    assert_eq!(content(&untimed(&new)), "ok");
}

#[test]
fn when_every_request_lacks_memory_the_youngest_gives_up() {
    let config = EngineConfig { prefix_cache_slots: 0, ..cfg() };
    let r = rig(config, |b| b.step_delay = Duration::from_millis(1), numbered_reply);
    let a = collect_timed(r.engine.submit(r.request("<s>[INST]Eins 1[/INST]")).unwrap());
    let b = collect_timed(r.engine.submit(r.request("<s>[INST]Zwei 22[/INST]")).unwrap());
    while r.stats.lock().unwrap().decode_steps < 4 {
        std::thread::sleep(Duration::from_millis(1));
    }
    // One waits for memory, then the other finds none either.
    r.faults.lock().unwrap().decode_oom = 2;
    let (a, b) = (untimed(&a.join().unwrap()), untimed(&b.join().unwrap()));
    assert_eq!(content(&a), numbered_reply("1"));
    assert!(matches!(b.last(), Some(EngineEvent::Failed { kind: FailureKind::Unavailable, .. })), "{b:?}");
    assert_eq!(r.stale_uses(), 0);
    let ev = r.run(r.request("<s>[INST]Drei 333[/INST]"));
    assert_eq!(content(&ev), numbered_reply("333"));
}

#[test]
fn a_request_without_memory_to_start_waits_for_a_running_one() {
    // Room for one session only: the spare made after loading.
    let config = EngineConfig { prefix_cache_slots: 0, ..cfg() };
    let r = rig(config, |b| b.step_delay = Duration::from_millis(1), numbered_reply);
    r.faults.lock().unwrap().max_live_sessions = Some(1);
    let a = collect_timed(r.engine.submit(r.request("<s>[INST]Eins 1[/INST]")).unwrap());
    while r.engine.status().active == 0 {
        std::thread::sleep(Duration::from_millis(1));
    }
    let b = collect_timed(r.engine.submit(r.request("<s>[INST]Zwei 22[/INST]")).unwrap());
    let (a, b) = (a.join().unwrap(), b.join().unwrap());
    assert_eq!(content(&untimed(&a)), numbered_reply("1"));
    assert_eq!(content(&untimed(&b)), numbered_reply("22"));
    assert!(last_at(&a) < first_output_at(&b));
    r.faults.lock().unwrap().max_live_sessions = None;
}

#[test]
fn a_cancel_between_prefill_slices_keeps_the_prompt_part() {
    let config = EngineConfig { prefill_slice: Some(8), snapshot_block: 0, ..cfg() };
    let r = rig(config, |b| b.prefill_per_token = Duration::from_micros(300), |_| "ok".into());
    let prompt = format!("<s>[INST]{}[/INST]", "Lang. ".repeat(100));
    let job = r.engine.submit(r.request(&prompt)).unwrap();
    while r.stats.lock().unwrap().prefills.len() < 3 {
        std::thread::sleep(Duration::from_millis(1));
    }
    drop(job);
    wait_idle(&r.engine);
    let ev = r.run(r.request(&prompt));
    assert_eq!(content(&ev), "ok");
    assert!(cached_tokens(&ev) >= 24, "{}", cached_tokens(&ev));
    assert_eq!(r.last_generation_input(), r.request(&prompt).prompt);
    assert_eq!(r.stale_uses(), 0);
}

#[test]
fn shutdown_ends_every_running_request() {
    let r = rig(cfg(), |b| b.step_delay = Duration::from_millis(2), |_| "x".repeat(5000));
    let mut jobs: Vec<JobHandle> = (0..3)
        .map(|i| r.engine.submit(r.request(&format!("<s>[INST]lang {i}[/INST]"))).unwrap())
        .collect();
    for job in &mut jobs {
        while let Some(ev) = job.events.blocking_recv() {
            if matches!(ev, EngineEvent::Output(_)) {
                break;
            }
        }
    }
    assert_eq!(r.engine.status().active, 3);
    assert!(r.engine.shutdown(Duration::from_secs(5)));
    for job in &mut jobs {
        let mut last = None;
        while let Some(ev) = job.events.blocking_recv() {
            if let Some(prev) = last.replace(ev) {
                assert!(matches!(prev, EngineEvent::Output(_)), "{prev:?}");
            }
        }
        // The output so far, then the reason it stopped.
        assert!(
            matches!(last, Some(EngineEvent::Failed { kind: FailureKind::Stopping, .. })),
            "{last:?}"
        );
    }
    assert_eq!(r.stats.lock().unwrap().live_sessions, 0);
}

#[test]
fn dropping_every_handle_ends_the_engine_thread() {
    let r = rig(cfg(), |_| {}, |_| "x".into());
    r.run(r.request("<s>[INST]a[/INST]"));
    let Rig { engine, stats, .. } = r;
    let probe = engine.clone();
    drop(engine);
    // A clone still owns the engine.
    std::thread::sleep(Duration::from_millis(20));
    assert!(stats.lock().unwrap().live_sessions > 0);
    drop(probe);
    let deadline = Instant::now() + Duration::from_secs(5);
    while stats.lock().unwrap().live_sessions > 0 {
        assert!(Instant::now() < deadline, "the engine thread kept its sessions");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn a_panic_refuses_the_request_that_waits_for_memory() {
    let config = EngineConfig { prefix_cache_slots: 0, ..cfg() };
    let r = rig(config, |b| b.step_delay = Duration::from_millis(1), |_| "x".repeat(3000));
    r.faults.lock().unwrap().max_live_sessions = Some(1);
    let a = collect_timed(r.engine.submit(r.request("<s>[INST]Eins[/INST]")).unwrap());
    while r.engine.status().active == 0 {
        std::thread::sleep(Duration::from_millis(1));
    }
    let b = collect_timed(r.engine.submit(r.request("<s>[INST]Zwei[/INST]")).unwrap());
    // Blocked for memory, the request really waits: it has a place in the queue.
    let deadline = Instant::now() + Duration::from_secs(5);
    while r.engine.queue().waiting.first().map(|w| w.position) != Some(1) {
        assert!(Instant::now() < deadline, "the second request was not blocked");
        std::thread::sleep(Duration::from_millis(1));
    }
    r.faults.lock().unwrap().panic_decode = true;
    let (a, b) = (untimed(&a.join().unwrap()), untimed(&b.join().unwrap()));
    for ev in [&a, &b] {
        assert!(matches!(ev.last(), Some(EngineEvent::Failed { kind: FailureKind::Fatal, .. })), "{ev:?}");
    }
    let st = r.engine.status();
    assert_eq!((st.queued, st.active, st.busy), (0, 0, false));
    r.faults.lock().unwrap().max_live_sessions = None;
}

#[test]
fn a_request_blocked_for_memory_still_times_out() {
    let config = EngineConfig {
        prefix_cache_slots: 0,
        max_queue_wait: Some(Duration::from_millis(30)),
        ..cfg()
    };
    let r = rig(config, |b| b.step_delay = Duration::from_millis(1), |p| {
        if p.contains("Eins") { "x".repeat(400) } else { "y".into() }
    });
    r.faults.lock().unwrap().max_live_sessions = Some(1);
    let a = collect_timed(r.engine.submit(r.request("<s>[INST]Eins[/INST]")).unwrap());
    while r.engine.status().active == 0 {
        std::thread::sleep(Duration::from_millis(1));
    }
    let b = untimed(&collect_timed(r.engine.submit(r.request("<s>[INST]Zwei[/INST]")).unwrap()).join().unwrap());
    assert!(
        matches!(b.last(), Some(EngineEvent::Failed { kind: FailureKind::QueueTimeout, .. })),
        "{b:?}"
    );
    assert!(b.iter().any(|e| matches!(e, EngineEvent::Queued { position: 1, .. })), "{b:?}");
    assert!(matches!(untimed(&a.join().unwrap()).last(), Some(EngineEvent::Finished { .. })));
    r.faults.lock().unwrap().max_live_sessions = None;
}

#[test]
fn a_long_prompt_reserves_its_memory_once() {
    let config = EngineConfig { prefill_slice: Some(16), snapshot_block: 0, ..cfg() };
    let r = rig(config, |_| {}, |_| "ok".into());
    let short = r.request("<s>[INST]kurz[/INST]");
    assert!(short.prompt.len() <= 16);
    assert_eq!(content(&r.run(short)), "ok");
    assert!(r.stats.lock().unwrap().reserves.is_empty());
    let doc = r.request(&format!("<s>[INST]Dokument: {}[/INST]", "Satz. ".repeat(40)));
    let len = doc.prompt.len();
    assert_eq!(content(&r.run(doc)), "ok");
    // One reservation for the whole prompt, before its first slice.
    assert_eq!(r.stats.lock().unwrap().reserves, vec![len]);
    // Without memory to reserve, the slices still run.
    r.faults.lock().unwrap().reserve_oom = 100;
    let other = r.request(&format!("<s>[INST]Anderes: {}[/INST]", "Wort ".repeat(40)));
    assert_eq!(content(&r.run(other)), "ok");
    r.faults.lock().unwrap().reserve_oom = 0;
}

#[test]
fn prefix_forks_work_inside_prefill_slices() {
    let config = EngineConfig { snapshot_block: 256, snapshot_fine_block: 32, prefill_slice: Some(64), ..cfg() };
    let r = rig(config, |b| b.prefix_forks = true, |_| "a".into());
    let doc: String = "Ein langes Dokument mit vielen Zeilen. ".repeat(24);
    let p1 = r.request(&format!("<s>[INST]{doc}Frage A?[/INST]")).prompt;
    r.run(r.request(&format!("<s>[INST]{doc}Frage A?[/INST]")));
    {
        let st = r.stats.lock().unwrap();
        assert_eq!(st.prefilled_tokens(), p1.len());
        assert!(st.prefills.iter().all(|&n| n < 128), "{:?}", st.prefills);
        // A point that falls on a slice end is a plain snapshot, every other one a fork.
        assert!(st.prefix_forks >= 1, "{st:?}");
    }
    let (block_point, fine_point) = ((p1.len() - 128) / 256 * 256, (p1.len() - 16) / 32 * 32);
    let req = r.request(&format!("<s>[INST]{doc}Ganz andere Frage B?[/INST]"));
    let ev = r.run(req.clone());
    assert_eq!(cached_tokens(&ev), fine_point);
    assert_eq!(r.last_generation_input(), req.prompt);
    let cut = doc.len() - 120;
    let req = r.request(&format!("<s>[INST]{}Anders.[/INST]", &doc[..cut]));
    assert_eq!(cached_tokens(&r.run(req.clone())), block_point);
    assert_eq!(r.last_generation_input(), req.prompt);
    assert_eq!(r.stale_uses(), 0);
}
