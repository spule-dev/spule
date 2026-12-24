// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

//! HTTP tests against the mock engine and the toy tokenizer.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use http_body_util::BodyExt;
use serde_json::{json, Map, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tower::ServiceExt;

use crate::backend::{BackendError, SamplingParams};
use crate::engine::{EngineConfig, EngineHandle, EngineState};
use crate::mock::{MockBackend, MockStats, Script};
use crate::prompt::PromptBuilder;
use crate::server::{
    json_values, router, AppState, ServerConfig, MAX_JSON_VALUES, PROMPT_BUILDS, SMALL_BODY_BYTES,
};
use crate::template::ChatTemplate;
use crate::tokenizer::test_support::toy_tokenizer;

/// A small template in the shape of the Mistral one.
const TEMPLATE: &str = r#"{{ bos_token }}
{%- if tools %}[AVAILABLE_TOOLS]{{ tools | tojson }}[/AVAILABLE_TOOLS]{% endif %}
{%- if reasoning_effort is defined and reasoning_effort is not none %}[MODEL_SETTINGS]{{ {"reasoning_effort": reasoning_effort} | tojson }}[/MODEL_SETTINGS]{% endif %}
{%- for m in messages %}
{%- if m.role == 'system' %}[SYSTEM_PROMPT]{{ m.content }}[/SYSTEM_PROMPT]
{%- elif m.role == 'user' %}[INST]{{ m.content }}[/INST]
{%- elif m.role == 'assistant' %}{% if m.content is string %}{{ m.content }}{% endif %}
{%- for tc in m.tool_calls or [] %}[TOOL_CALLS]{{ tc.function.name }}[ARGS]{{ tc.function.arguments }}{% endfor %}{{ eos_token }}
{%- elif m.role == 'tool' %}[TOOL_RESULTS]{{ m.content }}[/TOOL_RESULTS]
{%- endif %}
{%- endfor %}"#;

struct TestServer {
    router: Router,
    stats: Arc<Mutex<MockStats>>,
    engine: EngineHandle,
    app: Arc<AppState>,
}

struct Options {
    engine: EngineConfig,
    max_body_bytes: usize,
    default_kwargs: Map<String, Value>,
    api_key: Option<String>,
    allowed_origins: Vec<String>,
    model_aliases: Vec<String>,
    /// Makes the model load fail with this message.
    load_error: Option<String>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            engine: EngineConfig {
                snapshot_min_tokens: 1,
                ..EngineConfig::default()
            },
            max_body_bytes: 1 << 20,
            default_kwargs: Map::new(),
            api_key: None,
            allowed_origins: Vec::new(),
            model_aliases: Vec::new(),
            load_error: None,
        }
    }
}

/// The mock answers `reply(prompt text without control tokens)` and then `</s>`.
fn server_with(
    opts: Options,
    tweak: impl FnOnce(&mut MockBackend),
    reply: impl Fn(&str) -> String + Send + Sync + 'static,
) -> TestServer {
    let tok = Arc::new(toy_tokenizer());
    let mut globals = Map::new();
    globals.insert("bos_token".into(), json!("<s>"));
    globals.insert("eos_token".into(), json!("</s>"));
    let template = ChatTemplate::new(TEMPLATE.into(), globals, Some(Arc::clone(tok.specials()))).unwrap();
    let prompts = PromptBuilder::new(template, Arc::clone(&tok));
    let eos = tok.specials().id("</s>").unwrap();

    let script_tok = Arc::clone(&tok);
    let script: Script = Arc::new(move |history: &[u32]| {
        let text = script_tok.decode(history).unwrap();
        let mut out = script_tok.encode(&reply(&text)).unwrap();
        out.push(eos);
        out
    });
    let mut backend = MockBackend::new(script);
    tweak(&mut backend);
    let stats = Arc::clone(&backend.stats);
    let load_error = opts.load_error;
    let engine = EngineHandle::start(
        move || match load_error {
            Some(e) => Err(e),
            None => Ok(backend),
        },
        Arc::clone(&tok),
        opts.engine,
    );
    let deadline = Instant::now() + Duration::from_secs(5);
    while engine.status().state == EngineState::Loading {
        assert!(Instant::now() < deadline, "engine did not load");
        std::thread::sleep(Duration::from_millis(1));
    }
    let config = ServerConfig {
        model_name: "test-model".into(),
        defaults: SamplingParams::greedy(),
        eos: vec![eos],
        default_kwargs: opts.default_kwargs,
        max_body_bytes: opts.max_body_bytes,
        api_key: opts.api_key,
        allowed_origins: opts.allowed_origins,
        model_aliases: opts.model_aliases,
        ..ServerConfig::default()
    };
    let state = AppState::new(engine.clone(), prompts, config);
    TestServer {
        router: router(Arc::clone(&state)),
        stats,
        engine,
        app: state,
    }
}

fn server(reply: impl Fn(&str) -> String + Send + Sync + 'static) -> TestServer {
    server_with(Options::default(), |_| {}, reply)
}

struct Reply {
    status: StatusCode,
    headers: axum::http::HeaderMap,
    body: String,
}

impl Reply {
    fn json(&self) -> Value {
        serde_json::from_str(&self.body).unwrap_or_else(|e| panic!("{e}: {}", self.body))
    }

    /// The `data:` payloads of an SSE body.
    fn sse(&self) -> Vec<String> {
        self.body
            .lines()
            .filter_map(|l| l.strip_prefix("data: ").or_else(|| l.strip_prefix("data:")))
            .map(|l| l.trim().to_string())
            .collect()
    }
}

impl TestServer {
    async fn call(&self, req: Request<Body>) -> Reply {
        let resp = self.router.clone().oneshot(req).await.unwrap();
        let status = resp.status();
        let headers = resp.headers().clone();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        Reply {
            status,
            headers,
            body: String::from_utf8(bytes.to_vec()).unwrap(),
        }
    }

    async fn get(&self, path: &str) -> Reply {
        self.call(Request::get(path).body(Body::empty()).unwrap()).await
    }

    async fn post_raw(&self, body: impl Into<Body>) -> Reply {
        let req = Request::post("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(body.into())
            .unwrap();
        self.call(req).await
    }

    async fn chat(&self, body: Value) -> Reply {
        self.post_raw(body.to_string()).await
    }

    /// A chat request with extra headers.
    async fn chat_with(&self, body: Value, headers: &[(&str, &str)]) -> Reply {
        let mut req = Request::post("/v1/chat/completions").header("content-type", "application/json");
        for (name, value) in headers {
            req = req.header(*name, *value);
        }
        self.call(req.body(Body::from(body.to_string())).unwrap()).await
    }
}

fn user(text: &str) -> Value {
    json!([{ "role": "user", "content": text }])
}

#[tokio::test]
async fn model_alias_is_listed_and_echoed() {
    let s = server_with(
        Options {
            model_aliases: vec!["spule_tp2".into()],
            ..Options::default()
        },
        |_| {},
        |_| "x".into(),
    );
    let models = s.get("/v1/models").await.json();
    assert_eq!(models["data"][0]["id"], "test-model");
    assert!(models["data"][0].get("root").is_none());
    assert_eq!(models["data"][1]["id"], "spule_tp2");
    assert_eq!(models["data"][1]["root"], "test-model");
    assert_eq!(s.get("/v1/models/spule_tp2").await.status, StatusCode::OK);
    assert_eq!(s.get("/health").await.json()["aliases"], json!(["spule_tp2"]));
    for (asked, echoed) in [("spule_tp2", "spule_tp2"), ("test-model", "test-model"), ("other", "test-model")] {
        let body = json!({ "model": asked, "messages": user("Hi"), "max_tokens": 4, "temperature": 0 });
        let r = s.chat(body).await;
        assert_eq!(r.status, StatusCode::OK);
        assert_eq!(r.json()["model"], echoed, "asked {asked}");
    }
}

#[tokio::test]
async fn models_health_and_unknown_routes() {
    let s = server(|_| "x".into());
    let models = s.get("/v1/models").await.json();
    assert_eq!(models["data"][0]["id"], "test-model");
    assert_eq!(models["data"][0]["max_model_len"], 4096);
    assert_eq!(s.get("/v1/models/test-model").await.status, StatusCode::OK);
    let missing = s.get("/v1/models/other/model").await;
    assert_eq!(missing.status, StatusCode::NOT_FOUND);
    assert_eq!(missing.json()["error"]["type"], "invalid_request_error");
    assert_eq!(missing.json()["error"]["code"], "model_not_found");
    let wrong_method = s.get("/v1/chat/completions").await;
    assert_eq!(wrong_method.status, StatusCode::METHOD_NOT_ALLOWED);
    assert!(wrong_method.json()["error"]["message"].is_string());
    let health = s.get("/health").await;
    assert_eq!((health.status, health.json()["status"].clone()), (StatusCode::OK, json!("ok")));
    let nope = s.get("/v1/completions").await;
    assert_eq!(nope.status, StatusCode::NOT_FOUND);
    assert!(nope.json()["error"]["message"].is_string());
}

#[tokio::test]
async fn non_streaming_completion_and_prompt_cache() {
    let s = server(|p| {
        assert!(p.ends_with("Wer bist du?"), "{p}");
        "Ich bin ein Test. 😀".into()
    });
    let body = json!({ "model": "test-model", "messages": user("Wer bist du?"), "temperature": 0 });
    let r = s.chat(body.clone()).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.body);
    let v = r.json();
    assert_eq!(v["object"], "chat.completion");
    assert!(v["id"].as_str().unwrap().starts_with("chatcmpl-"));
    assert_eq!(v["choices"][0]["message"]["role"], "assistant");
    assert_eq!(v["choices"][0]["message"]["content"], "Ich bin ein Test. 😀");
    assert!(v["choices"][0]["message"].get("tool_calls").is_none());
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    let prompt_tokens = v["usage"]["prompt_tokens"].as_u64().unwrap();
    // <s> [INST] "Wer bist du?" [/INST]: control tokens are one token, text one per byte.
    assert_eq!(prompt_tokens, 3 + "Wer bist du?".len() as u64);
    assert_eq!(v["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    assert_eq!(v["timings"]["predicted_n"], v["usage"]["completion_tokens"]);

    let again = s.chat(body).await.json();
    assert_eq!(again["usage"]["prompt_tokens_details"]["cached_tokens"], prompt_tokens);
}

#[tokio::test]
async fn streaming_completion_with_usage() {
    let s = server(|_| "Hallo Welt, wie geht's?".into());
    let r = s
        .chat(json!({
            "messages": user("Hi"),
            "stream": true,
            "stream_options": { "include_usage": true },
            "temperature": 0.0,
        }))
        .await;
    assert_eq!(r.status, StatusCode::OK);
    assert!(r.headers["content-type"].to_str().unwrap().starts_with("text/event-stream"));
    assert_eq!(r.headers["x-accel-buffering"], "no");
    let events = r.sse();
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"));
    let chunks: Vec<Value> = events[..events.len() - 1]
        .iter()
        .map(|e| serde_json::from_str(e).unwrap())
        .collect();
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    let content: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(content, "Hallo Welt, wie geht's?");
    let finish = &chunks[chunks.len() - 2];
    assert_eq!(finish["choices"][0]["finish_reason"], "stop");
    let usage = &chunks[chunks.len() - 1];
    assert_eq!(usage["choices"], json!([]));
    assert_eq!(usage["usage"]["completion_tokens"], "Hallo Welt, wie geht's?".len() + 1);
    assert!(usage["timings"]["prompt_ms"].is_number());
    assert!(chunks.iter().all(|c| c["object"] == "chat.completion.chunk"));
    let id = &chunks[0]["id"];
    assert!(chunks.iter().all(|c| &c["id"] == id));
}

#[tokio::test]
async fn streaming_reasoning_and_tool_calls() {
    let s = server(|p| {
        assert!(p.contains("get_weather"), "tools must reach the template: {p}");
        "[THINK]Ich frage das Wetter ab.[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Zürich\", \"unit\": \"celsius\"}".into()
    });
    let tools = json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": { "type": "object", "properties": { "city": { "type": "string" } } },
        },
    }]);
    let r = s
        .chat(json!({ "messages": user("Wetter in Zürich?"), "tools": tools, "stream": true, "temperature": 0 }))
        .await;
    let events = r.sse();
    let chunks: Vec<Value> = events[..events.len() - 1]
        .iter()
        .map(|e| serde_json::from_str(e).unwrap())
        .collect();
    let reasoning: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["reasoning_content"].as_str())
        .collect();
    assert_eq!(reasoning, "Ich frage das Wetter ab.");
    let calls: Vec<&Value> = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["tool_calls"].as_array())
        .flatten()
        .collect();
    assert_eq!(calls[0]["function"]["name"], "get_weather");
    assert!(calls[0]["id"].as_str().unwrap().starts_with("call_"));
    let args: String = calls
        .iter()
        .filter_map(|c| c["function"]["arguments"].as_str())
        .collect();
    assert_eq!(args, "{\"city\": \"Zürich\", \"unit\": \"celsius\"}");
    assert!(calls.iter().all(|c| c["index"] == 0));
    let last = chunks.last().unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "tool_calls");
    assert!(last["timings"].is_object(), "timings ride on the last chunk without include_usage");
}

#[tokio::test]
async fn non_streaming_tool_call_like_the_benchmark() {
    let s = server(|_| "[TOOL_CALLS]get_weather[ARGS]{\"location\": \"Zurich\"}".into());
    let r = s
        .chat(json!({
            "messages": user("What is the current weather in Zurich in Celsius? Use the tool."),
            "tools": [{ "type": "function", "function": { "name": "get_weather", "parameters": {} } }],
            "tool_choice": "auto",
            "temperature": 0.0,
            "max_tokens": 256,
            "reasoning_effort": "low",
        }))
        .await
        .json();
    let msg = &r["choices"][0]["message"];
    assert_eq!(msg["content"], Value::Null);
    assert_eq!(msg["tool_calls"][0]["type"], "function");
    assert_eq!(msg["tool_calls"][0]["function"]["name"], "get_weather");
    assert_eq!(msg["tool_calls"][0]["function"]["arguments"], "{\"location\": \"Zurich\"}");
    assert_eq!(r["choices"][0]["finish_reason"], "tool_calls");
}

#[tokio::test]
async fn tool_results_round_trip() {
    let s = server(|p| {
        if p.contains("18 Grad") { "Es sind 18 Grad.".into() } else { "[TOOL_CALLS]get_weather[ARGS]{}".into() }
    });
    let first = s
        .chat(json!({ "messages": user("Wetter?"), "tools": [{ "type": "function", "function": { "name": "get_weather" } }] }))
        .await
        .json();
    let call = first["choices"][0]["message"]["tool_calls"][0].clone();
    let messages = json!([
        { "role": "user", "content": "Wetter?" },
        { "role": "assistant", "content": null, "tool_calls": [call.clone()] },
        { "role": "tool", "tool_call_id": call["id"], "content": "18 Grad" },
    ]);
    let second = s.chat(json!({ "messages": messages })).await.json();
    assert_eq!(second["choices"][0]["message"]["content"], "Es sind 18 Grad.");
}

#[tokio::test]
async fn reasoning_effort_reaches_the_template() {
    let reply = |p: &str| {
        if p.contains("{\"reasoning_effort\": \"low\"}") {
            "low".to_string()
        } else if p.contains("reasoning_effort") {
            "other".to_string()
        } else {
            "unset".to_string()
        }
    };
    let s = server(reply);
    let ask = |extra: Value| {
        let mut body = json!({ "messages": user("x") });
        for (k, v) in extra.as_object().unwrap() {
            body[k] = v.clone();
        }
        body
    };
    let content = |v: Value| v["choices"][0]["message"]["content"].as_str().unwrap().to_string();
    assert_eq!(content(s.chat(ask(json!({ "reasoning_effort": "low" }))).await.json()), "low");
    assert_eq!(content(s.chat(ask(json!({}))).await.json()), "unset");
    assert_eq!(
        content(s.chat(ask(json!({ "chat_template_kwargs": { "reasoning_effort": "high" } }))).await.json()),
        "other"
    );

    let mut defaults = Map::new();
    defaults.insert("reasoning_effort".into(), json!("low"));
    let s = server_with(Options { default_kwargs: defaults, ..Options::default() }, |_| {}, reply);
    assert_eq!(content(s.chat(ask(json!({}))).await.json()), "low");
    assert_eq!(content(s.chat(ask(json!({ "reasoning_effort": null }))).await.json()), "unset");
}

#[tokio::test]
async fn stop_sequences_and_max_tokens() {
    let s = server(|_| "eins zwei drei vier".into());
    let r = s.chat(json!({ "messages": user("z"), "stop": ["drei"] })).await.json();
    assert_eq!(r["choices"][0]["message"]["content"], "eins zwei ");
    assert_eq!(r["choices"][0]["finish_reason"], "stop");
    let r = s.chat(json!({ "messages": user("z"), "max_tokens": 4 })).await.json();
    assert_eq!(r["choices"][0]["message"]["content"], "eins");
    assert_eq!(r["choices"][0]["finish_reason"], "length");
    assert_eq!(r["usage"]["completion_tokens"], 4);
}

fn large_body_server(reply: &'static str) -> TestServer {
    server_with(
        Options { max_body_bytes: 32 << 20, ..Options::default() },
        |b| b.max_context = 4 << 20,
        move |_| reply.into(),
    )
}

/// A valid request whose body is a little over [`SMALL_BODY_BYTES`].
fn large_request() -> String {
    let pad = " ".repeat(SMALL_BODY_BYTES);
    format!(r#"{{"messages":[{{"role":"user","content":"ok"}}],"max_tokens":4{pad}}}"#)
}

#[tokio::test]
async fn bodies_of_many_tiny_values_are_refused_unparsed() {
    let s = large_body_server("x");
    let r = s.post_raw(format!(r#"{{"messages":[0{}]}}"#, ",0".repeat(MAX_JSON_VALUES))).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST);
    assert!(r.body.contains("JSON values"), "{}", r.body);
}

#[test]
fn json_values_is_an_upper_bound() {
    let cases = [
        ("0", 1),
        ("[]", 2),
        ("[1,2,3]", 4),
        (r#"{"a":1,"b":[2]}"#, 4),
        // Text does not count, whatever it contains.
        (r#"["a,b\\",",[{\""]"#, 3),
    ];
    for (text, n) in cases {
        assert_eq!(json_values(text.as_bytes()), n, "{text}");
    }
}

#[tokio::test]
async fn large_bodies_share_a_memory_budget() {
    let s = large_body_server("eins");
    let all = s.app.large_bodies.available_permits();
    assert!(all >= 32 << 20, "one request of the maximum size always fits");
    let taken = Arc::clone(&s.app.large_bodies).try_acquire_many_owned(all as u32).unwrap();
    let r = s.post_raw(large_request()).await;
    assert_eq!(r.status, StatusCode::SERVICE_UNAVAILABLE, "{}", r.body);
    assert_eq!(r.json()["error"]["code"], "server_busy");
    // Ordinary chats do not depend on it.
    let r = s.chat(json!({ "messages": user("z"), "max_tokens": 4 })).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.body);
    drop(taken);
    let r = s.post_raw(large_request()).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.body);
    assert_eq!(s.app.large_bodies.available_permits(), all, "given back");
}

#[tokio::test]
async fn large_bodies_are_parsed_only_with_a_build_slot() {
    let s = large_body_server("x");
    let slots = Arc::clone(&s.app.builds).try_acquire_many_owned(PROMPT_BUILDS as u32).unwrap();
    // A small one is parsed (and refused) at once, a large one has to wait.
    assert_eq!(s.post_raw("{not json").await.status, StatusCode::BAD_REQUEST);
    let large = s.post_raw(format!("{{not json{}", " ".repeat(SMALL_BODY_BYTES)));
    // Under 1 MiB, but tens of megabytes once parsed.
    let many = s.post_raw(format!("{{not json{}", ",0".repeat(400_000)));
    tokio::pin!(large, many);
    assert!(tokio::time::timeout(Duration::from_millis(300), &mut large).await.is_err());
    assert!(tokio::time::timeout(Duration::from_millis(300), &mut many).await.is_err());
    drop(slots);
    assert_eq!(large.await.status, StatusCode::BAD_REQUEST);
    assert_eq!(many.await.status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn requests_up_to_the_body_limit_still_pass() {
    let s = large_body_server("eins");
    let limit = 32 << 20;
    let head = r#"{"max_tokens":4,"messages":[{"role":"user","content":"ok"}]"#;
    let body = |len: usize| format!("{head}{}}}", " ".repeat(len - head.len() - 1));
    let r = s.post_raw(body(limit)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.body);
    assert_eq!(s.post_raw(body(limit + 1)).await.status, StatusCode::PAYLOAD_TOO_LARGE);
    // The same in pieces, as it arrives from the network.
    let all = s.app.large_bodies.available_permits();
    let bytes = body(limit).into_bytes();
    let pieces: Vec<_> = bytes.chunks(64 << 10).map(|c| Ok::<_, std::io::Error>(c.to_vec())).collect();
    let r = s.post_raw(Body::from_stream(futures_util::stream::iter(pieces))).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.body);
    assert_eq!(s.app.large_bodies.available_permits(), all, "given back");
    // A prompt of over a megabyte of text.
    let r = s.chat(json!({ "messages": user(&"lang ".repeat(250_000)), "max_tokens": 4 })).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.body);
}

#[tokio::test]
async fn errors_are_openai_shaped() {
    let s = server_with(
        Options { max_body_bytes: 4096, ..Options::default() },
        |b| b.max_context = 64,
        |_| "x".into(),
    );
    let r = s.post_raw("{not json").await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST);
    assert_eq!(r.json()["error"]["type"], "invalid_request_error");

    let image = json!([{ "role": "user", "content": [
        { "type": "text", "text": "Was ist das?" },
        { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAAA" } },
    ]}]);
    let r = s.chat(json!({ "messages": image })).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST);
    assert_eq!(r.json()["error"]["code"], "unsupported");

    let r = s.chat(json!({ "messages": user(&"lang ".repeat(30)) })).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST);
    assert_eq!(r.json()["error"]["code"], "context_length_exceeded");
    // Far too much text is refused before rendering and tokenizing.
    let r = s.chat(json!({ "messages": user(&"y".repeat(3000)) })).await;
    assert_eq!(r.json()["error"]["code"], "context_length_exceeded");
    assert!(r.json()["error"]["message"].as_str().unwrap().contains("bytes of text"), "{}", r.body);

    let r = s.chat(json!({ "messages": user(&"x".repeat(5000)) })).await;
    assert_eq!(r.status, StatusCode::PAYLOAD_TOO_LARGE);
    assert!(r.json()["error"]["message"].as_str().unwrap().contains("4096"));

    let r = s.chat(json!({ "messages": [{ "role": "wizard", "content": "x" }] })).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST);

    // max_tokens beyond the context is clamped, not refused.
    let r = s.chat(json!({ "messages": user("ok"), "max_tokens": 100000 })).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.body);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn full_queue_returns_503_with_retry_after() {
    let opts = Options {
        engine: EngineConfig { queue_capacity: 1, max_active: 1, ..Options::default().engine },
        ..Options::default()
    };
    let s = server_with(opts, |b| b.step_delay = Duration::from_millis(5), |_| "y".repeat(60));
    let body = json!({ "messages": user("q") });
    let (a, b, c) = tokio::join!(s.chat(body.clone()), s.chat(body.clone()), s.chat(body));
    let busy: Vec<&Reply> = [&a, &b, &c]
        .into_iter()
        .filter(|r| r.status == StatusCode::SERVICE_UNAVAILABLE)
        .collect();
    assert!(!busy.is_empty(), "statuses: {} {} {}", a.status, b.status, c.status);
    // A guess from the measured speeds: whole seconds, at least one.
    let retry: u64 = busy[0].headers["retry-after"].to_str().unwrap().parse().unwrap();
    assert!(retry >= 1, "{retry}");
    assert_eq!(busy[0].json()["error"]["code"], "queue_full");
    assert!([&a, &b, &c].iter().any(|r| r.status == StatusCode::OK));
}

#[tokio::test]
async fn failed_model_load_is_an_error_not_loading() {
    let opts = Options {
        load_error: Some("no weights in /models/x".into()),
        ..Options::default()
    };
    let s = server_with(opts, |_| {}, |_| "x".into());
    let r = s.chat(json!({ "messages": user("hi") })).await;
    assert_eq!(r.status, StatusCode::INTERNAL_SERVER_ERROR, "{}", r.body);
    let message = r.json()["error"]["message"].as_str().unwrap().to_string();
    assert_eq!(message, "model load failed: no weights in /models/x");
    let health = s.get("/health").await;
    assert_eq!(health.status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(health.json()["status"], "error");
}

#[tokio::test]
async fn browser_requests_for_other_sites_are_refused() {
    let opts = Options {
        allowed_origins: vec!["https://ui.example".into()],
        ..Options::default()
    };
    let s = server_with(opts, |_| {}, |_| "ok".into());
    let body = json!({ "messages": user("hi") });
    for (headers, expected) in [
        (vec![], StatusCode::OK),
        (vec![("origin", "http://localhost:5173")], StatusCode::OK),
        (vec![("origin", "http://127.0.0.1:8080")], StatusCode::OK),
        (vec![("origin", "https://ui.example")], StatusCode::OK),
        (vec![("origin", "https://evil.example")], StatusCode::FORBIDDEN),
        (vec![("origin", "http://localhost.evil.example")], StatusCode::FORBIDDEN),
        (vec![("origin", "null")], StatusCode::FORBIDDEN),
        // DNS rebinding: a foreign name that resolves to this machine.
        (vec![("host", "evil.example:8102")], StatusCode::FORBIDDEN),
        (vec![("host", "127.0.0.1:8102")], StatusCode::OK),
        (vec![("host", "[::1]:8102")], StatusCode::OK),
        (vec![("host", "localhost")], StatusCode::OK),
    ] {
        let r = s.chat_with(body.clone(), &headers).await;
        assert_eq!(r.status, expected, "{headers:?}: {}", r.body);
        if expected == StatusCode::FORBIDDEN {
            assert_eq!(r.json()["error"]["type"], "permission_error");
        }
    }
}

#[tokio::test]
async fn api_key_is_required_when_set() {
    let opts = Options {
        api_key: Some("sekret".into()),
        ..Options::default()
    };
    let s = server_with(opts, |_| {}, |_| "ok".into());
    let r = s.get("/v1/models").await;
    assert_eq!(r.status, StatusCode::UNAUTHORIZED);
    assert_eq!(r.json()["error"]["code"], "invalid_api_key");
    let body = json!({ "messages": user("hi") });
    let r = s.chat_with(body.clone(), &[("authorization", "Bearer falsch")]).await;
    assert_eq!(r.status, StatusCode::UNAUTHORIZED);
    let r = s.chat_with(body, &[("authorization", "Bearer sekret")]).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.body);
    // The queue shows request ids and timings: it needs the key like the API.
    assert_eq!(s.get("/v1/queue").await.status, StatusCode::UNAUTHORIZED);
    // Health checks stay open for supervisors.
    assert_eq!(s.get("/health").await.status, StatusCode::OK);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn queued_requests_are_dropped_when_the_client_leaves() {
    let opts = Options {
        engine: EngineConfig { max_active: 1, ..Options::default().engine },
        ..Options::default()
    };
    let s = server_with(opts, |b| b.step_delay = Duration::from_millis(3), |p| {
        if p.ends_with("zweite") { "nie".into() } else { "x".repeat(150) }
    });
    let s = Arc::new(s);
    let first = {
        let s = Arc::clone(&s);
        tokio::spawn(async move { s.chat(json!({ "messages": user("erste") })).await })
    };
    // Wait until the first request is generating, then queue a second and leave.
    let deadline = Instant::now() + Duration::from_secs(5);
    while s.stats.lock().unwrap().decode_steps == 0 {
        assert!(Instant::now() < deadline, "generation did not start");
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    let second = {
        let s = Arc::clone(&s);
        tokio::spawn(async move { s.chat(json!({ "messages": user("zweite") })).await })
    };
    while s.engine.status().queued == 0 {
        assert!(Instant::now() < deadline, "the second request was not queued");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    assert_eq!(s.stats.lock().unwrap().generation_inputs.len(), 1, "the first request ended too early");
    second.abort();
    assert!(second.await.is_err_and(|e| e.is_cancelled()));
    let r = first.await.unwrap();
    assert_eq!(r.status, StatusCode::OK);
    wait_idle(&s).await;
    // Only the first request ever reached the model.
    assert_eq!(s.stats.lock().unwrap().generation_inputs.len(), 1);
}

#[tokio::test]
async fn engine_failure_mid_stream_ends_the_stream_cleanly() {
    let s = server_with(
        Options::default(),
        |b| b.faults.lock().unwrap().decode = Some(BackendError::Fatal("HIP fault".into())),
        |_| "x".into(),
    );
    let r = s.chat(json!({ "messages": user("hi"), "stream": true })).await;
    assert_eq!(r.status, StatusCode::OK);
    let events = r.sse();
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"), "{events:?}");
    let error: Value = serde_json::from_str(&events[events.len() - 2]).unwrap();
    assert_eq!(error["error"]["message"], "engine failure: HIP fault");
}

/// Serves the router on a local port and returns its address.
async fn listen(router: Router) -> std::net::SocketAddr {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    addr
}

async fn open_request(addr: std::net::SocketAddr, body: &Value) -> tokio::net::TcpStream {
    let body = body.to_string();
    let mut conn = tokio::net::TcpStream::connect(addr).await.unwrap();
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    conn.write_all(head.as_bytes()).await.unwrap();
    conn.write_all(body.as_bytes()).await.unwrap();
    conn
}

/// Waits until the engine is idle again and returns the decode steps it ran.
async fn wait_idle(s: &TestServer) -> usize {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        tokio::time::sleep(Duration::from_millis(20)).await;
        if !s.engine.status().busy {
            return s.stats.lock().unwrap().decode_steps;
        }
        assert!(Instant::now() < deadline, "generation was not cancelled");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn client_disconnect_cancels_streaming_generation() {
    let s = server_with(Options::default(), |b| b.step_delay = Duration::from_millis(2), |_| "x".repeat(3000));
    let addr = listen(s.router.clone()).await;
    let mut conn = open_request(addr, &json!({ "messages": user("lang"), "stream": true })).await;
    let mut buf = vec![0u8; 4096];
    let mut seen = String::new();
    while seen.matches("\"content\":\"x").count() < 3 {
        let n = conn.read(&mut buf).await.unwrap();
        assert!(n > 0, "connection closed early: {seen}");
        seen.push_str(&String::from_utf8_lossy(&buf[..n]));
    }
    drop(conn);
    let steps = wait_idle(&s).await;
    assert!(steps < 2000, "decode steps after disconnect: {steps}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn client_disconnect_cancels_non_streaming_generation() {
    let s = server_with(Options::default(), |b| b.step_delay = Duration::from_millis(2), |_| "x".repeat(3000));
    let addr = listen(s.router.clone()).await;
    let conn = open_request(addr, &json!({ "messages": user("lang") })).await;
    // Let generation start, then hang up.
    let deadline = Instant::now() + Duration::from_secs(5);
    while s.stats.lock().unwrap().decode_steps < 10 {
        assert!(Instant::now() < deadline, "generation did not start");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    drop(conn);
    let steps = wait_idle(&s).await;
    assert!(steps < 2000, "decode steps after disconnect: {steps}");
}

#[tokio::test]
async fn multimodal_chat_completion_and_vision_gating() {
    use crate::vision::VisionConfig;
    use base64::Engine as _;
    use image::{ImageFormat, Rgb, RgbImage};
    use std::io::Cursor;

    let tok = Arc::new(toy_tokenizer());
    let img_id = tok.specials().id("[IMG]").unwrap();
    let brk_id = tok.specials().id("[IMG_BREAK]").unwrap();
    let end_id = tok.specials().id("[IMG_END]").unwrap();
    let vcfg = VisionConfig {
        patch_size: 14,
        spatial_merge_size: 2,
        longest_edge: 1540,
        image_token_id: img_id,
        image_break_token_id: brk_id,
        image_end_token_id: end_id,
    };
    let v_template = concat!(
        "{{ bos_token }}",
        "{%- for m in messages -%}",
        "{%- if m.role == 'user' -%}[INST]",
        "{%- if m.content is string -%}{{ m.content }}",
        "{%- else -%}{%- for p in m.content -%}",
        "{%- if p.type == 'text' -%}{{ p.text }}",
        "{%- elif p.type == 'image_url' or p.type == 'image' -%}[IMG]",
        "{%- endif -%}{%- endfor -%}{%- endif -%}[/INST]{%- endif -%}{%- endfor -%}"
    );
    let mut globals = Map::new();
    globals.insert("bos_token".into(), json!("<s>"));
    globals.insert("eos_token".into(), json!("</s>"));
    let template = ChatTemplate::new(v_template.into(), globals, Some(Arc::clone(tok.specials()))).unwrap();
    let prompts = PromptBuilder::with_vision(template, Arc::clone(&tok), Some(vcfg));
    let eos = tok.specials().id("</s>").unwrap();

    let script_tok = Arc::clone(&tok);
    let script: Script = Arc::new(move |_history: &[u32]| {
        let mut out = script_tok.encode("green square").unwrap();
        out.push(eos);
        out
    });
    let mut backend = MockBackend::new(script);
    backend.has_vision = true;
    let stats = Arc::clone(&backend.stats);
    let engine = EngineHandle::start(move || Ok(backend), Arc::clone(&tok), EngineConfig::default());
    let deadline = Instant::now() + Duration::from_secs(5);
    while engine.status().state == EngineState::Loading {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(1));
    }
    let state = AppState::new(
        engine.clone(),
        prompts,
        ServerConfig {
            model_name: "vision-test".into(),
            defaults: SamplingParams::greedy(),
            eos: vec![eos],
            ..ServerConfig::default()
        },
    );
    let srv = TestServer {
        router: router(Arc::clone(&state)),
        stats: Arc::clone(&stats),
        engine,
        app: state,
    };

    let png_url = {
        let im = RgbImage::from_pixel(28, 28, Rgb([0, 200, 0]));
        let mut cur = Cursor::new(Vec::new());
        im.write_to(&mut cur, ImageFormat::Png).unwrap();
        let b64 = base64::engine::general_purpose::STANDARD.encode(cur.into_inner());
        format!("data:image/png;base64,{b64}")
    };

    // Valid base64 image succeeds and invokes prefill_multimodal.
    let rep = srv
        .post_raw(
            json!({
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": png_url}},
                        {"type": "text", "text": "describe"}
                    ]
                }]
            })
            .to_string(),
        )
        .await;
    assert_eq!(rep.status, StatusCode::OK, "{}", rep.body);
    assert_eq!(rep.json()["choices"][0]["message"]["content"], "green square");
    assert_eq!(stats.lock().unwrap().multimodal_prefills, 1);

    // Remote URLs are rejected with 400 unsupported.
    let rep = srv
        .post_raw(
            json!({
                "messages": [{
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}]
                }]
            })
            .to_string(),
        )
        .await;
    assert_eq!(rep.status, StatusCode::BAD_REQUEST, "{}", rep.body);
    assert_eq!(rep.json()["error"]["code"], "unsupported");

    // Health and model endpoints advertise vision: true.
    let rep = srv.get("/health").await;
    assert_eq!(rep.status, StatusCode::OK);
    assert_eq!(rep.json()["vision"], true);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn queue_endpoint_health_and_priorities() {
    let opts = Options {
        engine: EngineConfig { max_active: 1, ..Options::default().engine },
        ..Options::default()
    };
    let s = Arc::new(server_with(opts, |b| b.step_delay = Duration::from_millis(2), |_| "y".repeat(300)));
    let health = s.get("/health").await.json();
    assert_eq!((health["active"].as_u64(), health["max_active"].as_u64()), (Some(0), Some(1)));
    assert_eq!(health["queue_capacity"], 16);

    let r = s.chat_with(json!({ "messages": user("x") }), &[("x-spule-priority", "sofort")]).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST);
    let r = s.chat(json!({ "messages": user("x"), "service_tier": 3 })).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST);

    let first = {
        let s = Arc::clone(&s);
        tokio::spawn(async move { s.chat(json!({ "messages": user("erste") })).await })
    };
    let deadline = Instant::now() + Duration::from_secs(5);
    while s.engine.status().active == 0 {
        assert!(Instant::now() < deadline, "the first request did not start");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    let by_header = {
        let s = Arc::clone(&s);
        tokio::spawn(async move {
            s.chat_with(json!({ "messages": user("zweite") }), &[("x-spule-priority", "background")]).await
        })
    };
    while s.engine.status().queued == 0 {
        assert!(Instant::now() < deadline, "the second request was not queued");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    let by_tier = {
        let s = Arc::clone(&s);
        tokio::spawn(async move { s.chat(json!({ "messages": user("dritte"), "service_tier": "flex" })).await })
    };
    let chat = {
        let s = Arc::clone(&s);
        tokio::spawn(async move { s.chat(json!({ "messages": user("vierte"), "stream": true })).await })
    };
    while s.engine.status().queued < 3 {
        assert!(Instant::now() < deadline, "the requests were not queued");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    let q = s.get("/v1/queue").await.json();
    assert_eq!(q["max_active"], 1);
    assert_eq!(q["active"][0]["phase"], "decode");
    assert_eq!(q["active"][0]["priority"], "interactive");
    let waiting: Vec<(u64, String)> = q["waiting"]
        .as_array()
        .unwrap()
        .iter()
        .map(|w| (w["position"].as_u64().unwrap(), w["priority"].as_str().unwrap().to_string()))
        .collect();
    assert_eq!(
        waiting,
        vec![(1, "interactive".into()), (2, "background".into()), (3, "background".into())]
    );
    assert!(q["waiting"][0]["eta_s"].is_u64());

    // The streamed request heard its place, in a header and in SSE comments.
    let chat = chat.await.unwrap();
    assert_eq!(chat.status, StatusCode::OK);
    assert_eq!(chat.headers["x-spule-queue-position"], "1");
    let lines: Vec<&str> = chat.body.lines().collect();
    let queued = lines.iter().position(|l| l.starts_with(": queued position=1 eta_s="));
    let role = lines.iter().position(|l| l.starts_with("data:") && l.contains("\"role\""));
    // The role chunk opens the stream; the queue comments follow it, before any text.
    assert!(matches!((role, queued), (Some(r), Some(q)) if r < q), "{}", chat.body);
    assert_eq!(chat.sse().last().map(String::as_str), Some("[DONE]"));
    for r in [first, by_header, by_tier] {
        assert_eq!(r.await.unwrap().status, StatusCode::OK);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn requests_that_wait_too_long_get_queue_timeout() {
    let opts = Options {
        engine: EngineConfig {
            max_active: 1,
            max_queue_wait: Some(Duration::from_millis(40)),
            ..Options::default().engine
        },
        ..Options::default()
    };
    let s = Arc::new(server_with(opts, |b| b.step_delay = Duration::from_millis(3), |_| "y".repeat(200)));
    let first = {
        let s = Arc::clone(&s);
        tokio::spawn(async move { s.chat(json!({ "messages": user("erste") })).await })
    };
    let deadline = Instant::now() + Duration::from_secs(5);
    while s.engine.status().active == 0 {
        assert!(Instant::now() < deadline, "the first request did not start");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    let (plain, streamed) = tokio::join!(
        s.chat(json!({ "messages": user("zweite") })),
        s.chat(json!({ "messages": user("dritte"), "stream": true })),
    );
    // Not yet answered: a 503 a client can retry on.
    assert_eq!(plain.status, StatusCode::SERVICE_UNAVAILABLE, "{}", plain.body);
    assert_eq!(plain.json()["error"]["code"], "queue_timeout");
    assert!(plain.headers.contains_key("retry-after"));
    // The stream's 200 is out: the error comes as an SSE event before [DONE].
    assert_eq!(streamed.status, StatusCode::OK);
    let events = streamed.sse();
    let error: Value = serde_json::from_str(&events[events.len() - 2]).unwrap();
    assert_eq!(error["error"]["code"], "queue_timeout", "{}", streamed.body);
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"));
    assert_eq!(first.await.unwrap().status, StatusCode::OK);
}
