// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

//! HTTP routes: OpenAI-compatible chat completions (streamed or not), the model
//! list and a health check.
//!
//! A streamed response owns its job handle. When the client disconnects, the
//! response body is dropped, the handle's guard raises the cancel flag and the
//! engine stops within one decode step (or one prefill chunk).
//!
//! The API has no accounts. Unless an API key is set, anything that can reach
//! the port can use it, so the server refuses what a browser sends on behalf of
//! another web site (an `Origin` that is not local) and, on a loopback address,
//! requests for other host names (DNS rebinding).

use std::collections::VecDeque;
use std::convert::Infallible;
use std::net::Ipv4Addr;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::extract::{Path, Request, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::Stream;
use http_body_util::{BodyExt, LengthLimitError, Limited};
use serde_json::{json, Map, Value};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::backend::SamplingParams;
use crate::engine::{
    EngineEvent, EngineHandle, EngineState, FailureKind, GenerationRequest, JobHandle, Priority,
    SubmitError,
};
use crate::ids::{random_id, random_u64};
use crate::openai::{self, ApiError, MessageAssembler, ResponseMeta};
use crate::parse::OutputEvent;
use crate::prompt::PromptBuilder;

/// Interval of SSE comment lines that keep idle streams (long prefills) open.
const KEEP_ALIVE: Duration = Duration::from_secs(10);
/// Prompt builds that may run at once. Rendering and tokenizing is CPU work that
/// grows with the request, so a burst of large requests must not take every core
/// and gigabytes of memory.
pub(crate) const PROMPT_BUILDS: usize = 4;
/// How long a request may wait for a build slot.
const BUILD_WAIT: Duration = Duration::from_secs(10);
/// How long reading a request body may take.
const BODY_TIMEOUT: Duration = Duration::from_secs(60);
/// Bodies up to this size are read and parsed without waiting. Chats are far smaller; only
/// images and very long prompts go beyond.
pub(crate) const SMALL_BODY_BYTES: usize = 1 << 20;
/// Bytes of larger bodies held in memory at a time, in bodies of the maximum size.
const LARGE_BODIES: usize = 8;
/// JSON values one request may hold. A value takes 72 bytes or more once parsed, but as
/// little as two bytes in the body (`0,`).
pub(crate) const MAX_JSON_VALUES: usize = 1_000_000;
/// Requests with more JSON values than this count as large, whatever their size in bytes.
const SMALL_BODY_VALUES: usize = 50_000;

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub model_name: String,
    /// Further ids /v1/models reports for the same model (e.g. a fixed name clients keep
    /// while the model behind it changes). Responses echo an alias the request named.
    pub model_aliases: Vec<String>,
    /// Sampling for fields a request leaves out (from `generation_config.json`).
    pub defaults: SamplingParams,
    /// Token ids that end generation.
    pub eos: Vec<u32>,
    /// Template variables used when a request does not set them, e.g. a default
    /// `reasoning_effort`.
    pub default_kwargs: Map<String, Value>,
    pub max_body_bytes: usize,
    /// Bearer token every request but the health check must present.
    pub api_key: Option<String>,
    /// Browser origins accepted besides local ones (`*` accepts any).
    pub allowed_origins: Vec<String>,
    /// The server listens on a loopback address only, so requests must name a
    /// loopback host.
    pub loopback_only: bool,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            model_name: String::new(),
            model_aliases: Vec::new(),
            defaults: SamplingParams::greedy(),
            eos: Vec::new(),
            default_kwargs: Map::new(),
            max_body_bytes: 8 << 20,
            api_key: None,
            allowed_origins: Vec::new(),
            loopback_only: true,
        }
    }
}

pub struct AppState {
    engine: EngineHandle,
    prompts: Arc<PromptBuilder>,
    config: ServerConfig,
    started: u64,
    pub(crate) builds: Arc<Semaphore>,
    /// Bytes that may still be read into large request bodies.
    pub(crate) large_bodies: Arc<Semaphore>,
}

impl AppState {
    pub fn new(engine: EngineHandle, prompts: PromptBuilder, config: ServerConfig) -> Arc<Self> {
        let large_bodies = config
            .max_body_bytes
            .saturating_mul(LARGE_BODIES)
            .min(u32::MAX as usize)
            .min(Semaphore::MAX_PERMITS);
        Arc::new(Self {
            engine,
            prompts: Arc::new(prompts),
            config,
            started: unix_now(),
            builds: Arc::new(Semaphore::new(PROMPT_BUILDS)),
            large_bodies: Arc::new(Semaphore::new(large_bodies)),
        })
    }

    pub fn engine(&self) -> &EngineHandle {
        &self.engine
    }
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/models/{*model}", get(get_model))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/queue", get(queue))
        .fallback(not_found)
        .method_not_allowed_fallback(method_not_allowed)
        .layer(middleware::from_fn_with_state(Arc::clone(&state), guard))
        .with_state(state)
}

async fn guard(State(app): State<Arc<AppState>>, req: Request, next: Next) -> Response {
    match check_request(&app.config, req.uri().path(), req.headers()) {
        Ok(()) => next.run(req).await,
        Err(e) => e.into_response(),
    }
}

/// Refuses requests a browser sent for another web site, requests for a foreign
/// host name on a loopback-only server, and requests without the API key.
fn check_request(config: &ServerConfig, path: &str, headers: &HeaderMap) -> Result<(), ApiError> {
    if let Some(origin) = headers.get(header::ORIGIN) {
        let origin = origin.to_str().unwrap_or("");
        if !origin_allowed(origin, &config.allowed_origins) {
            return Err(ApiError::forbidden(format!(
                "requests from the web origin '{origin}' are not allowed (see --allow-origin)"
            )));
        }
    }
    if config.loopback_only {
        if let Some(host) = headers.get(header::HOST) {
            let host = host.to_str().unwrap_or("");
            if !is_loopback_host(&host_of(host)) {
                return Err(ApiError::forbidden(format!("this server does not serve the host '{host}'")));
            }
        }
    }
    if let Some(key) = &config.api_key {
        let open = matches!(path, "/health" | "/v1/health");
        let presented = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .map(str::trim);
        if !open && !presented.is_some_and(|p| constant_time_eq(p.as_bytes(), key.as_bytes())) {
            return Err(ApiError::unauthorized("missing or wrong API key"));
        }
    }
    Ok(())
}

/// The host of an authority (`host[:port]`, IPv6 in brackets), lowercase.
fn host_of(authority: &str) -> String {
    let a = authority.trim();
    let host = if a.starts_with('[') {
        a.find(']').map_or(a, |end| &a[..=end])
    } else {
        match a.rsplit_once(':') {
            Some((h, port)) if port.bytes().all(|b| b.is_ascii_digit()) => h,
            _ => a,
        }
    };
    host.trim_end_matches('.').to_ascii_lowercase()
}

fn is_loopback_host(host: &str) -> bool {
    host == "localhost"
        || host.ends_with(".localhost")
        || host == "[::1]"
        || host.parse::<Ipv4Addr>().is_ok_and(|ip| ip.is_loopback())
}

/// Local pages (any port) and the configured origins. `null` (sandboxed frames,
/// local files) is refused.
fn origin_allowed(origin: &str, allowed: &[String]) -> bool {
    if allowed.iter().any(|a| a == "*" || a.eq_ignore_ascii_case(origin)) {
        return true;
    }
    match origin.split_once("://") {
        Some((_, authority)) => is_loopback_host(&host_of(authority)),
        None => false,
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = StatusCode::from_u16(self.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let mut resp = (status, Json(self.body())).into_response();
        if let Some(secs) = self.retry_after {
            resp.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from(secs));
        }
        resp
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

async fn not_found() -> ApiError {
    ApiError::not_found("no such endpoint")
}

async fn method_not_allowed() -> ApiError {
    ApiError::method_not_allowed("this endpoint does not support the request method")
}

fn vision_enabled(app: &AppState) -> bool {
    app.engine.info().is_some_and(|i| i.has_vision) && app.prompts.vision().is_some()
}

async fn health(State(app): State<Arc<AppState>>) -> Response {
    let st = app.engine.status();
    match st.state {
        EngineState::Ready => Json(json!({
            "status": "ok",
            "model": app.config.model_name,
            "aliases": app.config.model_aliases,
            "max_context": app.engine.info().map(|i| i.max_context),
            "vision": vision_enabled(&app),
            "busy": st.busy,
            "queued": st.queued,
            "active": st.active,
            "max_active": st.max_active,
            "queue_capacity": st.queue_capacity,
            "completed": st.completed,
            "cache_entries": st.cache_entries,
            "cache_bytes": st.cache_bytes,
            "disk_entries": st.disk_entries,
            "disk_pending": st.disk_pending,
            "fork_ms": st.fork_ms,
            "prefill_tokens_per_s": st.prefill_tokens_per_s,
            "decode_tokens_per_s": st.decode_tokens_per_s,
        }))
        .into_response(),
        EngineState::Loading => {
            (StatusCode::SERVICE_UNAVAILABLE, Json(json!({ "status": "loading" }))).into_response()
        }
        EngineState::Failed(message) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "status": "error", "message": message })),
        )
            .into_response(),
    }
}

/// The requests the engine computes and the ones that wait (their ids are the
/// completion ids the clients got).
async fn queue(State(app): State<Arc<AppState>>) -> Json<Value> {
    let q = app.engine.queue();
    let st = app.engine.status();
    let active: Vec<Value> = q
        .active
        .iter()
        .map(|a| {
            json!({
                "id": a.id,
                "priority": a.priority.as_str(),
                "phase": a.phase,
                "prompt_tokens": a.prompt_tokens,
                "prefilled_tokens": a.prefilled,
                "completion_tokens": a.generated,
                "running_s": (a.running_s * 10.0).round() / 10.0,
            })
        })
        .collect();
    let waiting: Vec<Value> = q
        .waiting
        .iter()
        .map(|w| {
            json!({
                "id": w.id,
                "priority": w.priority.as_str(),
                "position": w.position,
                "prompt_tokens": w.prompt_tokens,
                "waited_s": (w.waited_s * 10.0).round() / 10.0,
                "eta_s": w.eta_s,
            })
        })
        .collect();
    Json(json!({
        "object": "queue",
        "max_active": st.max_active,
        "queue_capacity": st.queue_capacity,
        "active": active,
        "waiting": waiting,
    }))
}

fn is_alias(app: &AppState, id: &str) -> bool {
    app.config.model_aliases.iter().any(|a| a == id)
}

fn model_object(app: &AppState, id: &str) -> Value {
    let mut m = json!({
        "id": id,
        "object": "model",
        "created": app.started,
        "owned_by": "spule",
    });
    if id != app.config.model_name {
        m["root"] = json!(app.config.model_name);
    }
    if let Some(info) = app.engine.info() {
        m["max_model_len"] = json!(info.max_context);
        m["vision"] = json!(info.has_vision && app.prompts.vision().is_some());
    }
    m
}

async fn list_models(State(app): State<Arc<AppState>>) -> Json<Value> {
    let data: Vec<Value> = std::iter::once(&app.config.model_name)
        .chain(app.config.model_aliases.iter())
        .map(|id| model_object(&app, id))
        .collect();
    Json(json!({ "object": "list", "data": data }))
}

async fn get_model(State(app): State<Arc<AppState>>, Path(model): Path<String>) -> Response {
    if model == app.config.model_name || is_alias(&app, &model) {
        Json(model_object(&app, &model)).into_response()
    } else {
        ApiError::model_not_found(format!("model '{model}' does not exist")).into_response()
    }
}

fn submit_error(app: &AppState, e: SubmitError) -> ApiError {
    match e {
        SubmitError::Loading => ApiError::unavailable("the model is still loading", "model_loading", 5),
        SubmitError::Busy => {
            let retry = u32::try_from(app.engine.retry_after_secs()).unwrap_or(u32::MAX);
            ApiError::unavailable("too many queued requests", "queue_full", retry)
        }
        SubmitError::Stopping => {
            ApiError::unavailable("the server is shutting down", "server_shutting_down", 5)
        }
        SubmitError::Failed(m) => ApiError::internal(m),
    }
}

fn failure_error(kind: FailureKind, message: String) -> ApiError {
    match kind {
        FailureKind::BadRequest => ApiError::invalid(message, None),
        FailureKind::Unavailable => ApiError::unavailable(message, "out_of_memory", 5),
        FailureKind::Stopping => ApiError::unavailable(message, "server_shutting_down", 5),
        FailureKind::QueueTimeout => ApiError::unavailable(message, "queue_timeout", 5),
        FailureKind::Fatal => ApiError::internal(message),
    }
}

/// Header that sets a request's share of the GPU: `background` (agents, batch jobs) or
/// `interactive` (the default). It wins over the body's `service_tier`.
const PRIORITY_HEADER: &str = "x-spule-priority";

fn header_priority(headers: &HeaderMap) -> Result<Option<Priority>, ApiError> {
    let Some(value) = headers.get(PRIORITY_HEADER) else {
        return Ok(None);
    };
    match value.to_str().map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Ok("background" | "low" | "batch") => Ok(Some(Priority::Background)),
        Ok("interactive" | "normal" | "high") => Ok(Some(Priority::Interactive)),
        _ => Err(ApiError::invalid(
            format!(
                "header {PRIORITY_HEADER} must be 'interactive' (or 'normal', 'high') or 'background' (or 'low', 'batch')"
            ),
            None,
        )),
    }
}

/// Reads a request body of at most `max_body_bytes`. What goes beyond the first
/// [`SMALL_BODY_BYTES`] is taken from the budget all large bodies share, as it arrives (a client
/// that announces much and sends nothing holds nothing). The permit gives it back.
async fn read_body(app: &AppState, body: Body) -> Result<(Vec<u8>, Option<OwnedSemaphorePermit>), ApiError> {
    let limit = app.config.max_body_bytes;
    let mut body = Limited::new(body, limit);
    let mut data = Vec::new();
    let mut held: Option<OwnedSemaphorePermit> = None;
    while let Some(frame) = body.frame().await {
        let frame = frame.map_err(|e| {
            if e.downcast_ref::<LengthLimitError>().is_some() {
                ApiError::too_large(format!("request body exceeds {limit} bytes"))
            } else {
                ApiError::invalid(format!("could not read the request body: {e}"), None)
            }
        })?;
        let Ok(chunk) = frame.into_data() else { continue };
        data.extend_from_slice(&chunk);
        let have = held.as_ref().map_or(0, OwnedSemaphorePermit::num_permits);
        let more = data.len().saturating_sub(SMALL_BODY_BYTES).saturating_sub(have);
        if more > 0 {
            let permit = u32::try_from(more)
                .ok()
                .and_then(|n| Arc::clone(&app.large_bodies).try_acquire_many_owned(n).ok())
                .ok_or_else(|| {
                    ApiError::unavailable("too many large requests are being received", "server_busy", 1)
                })?;
            match held.as_mut() {
                Some(h) => h.merge(permit),
                None => held = Some(permit),
            }
        }
    }
    Ok((data, held))
}

/// An upper bound for the number of JSON values in `body`: every value but the first follows
/// a `,`, `[`, `{` or, in an object, its key.
pub(crate) fn json_values(body: &[u8]) -> usize {
    let (mut n, mut in_string, mut escaped) = (1usize, false, false);
    for &b in body {
        if in_string {
            match b {
                _ if escaped => escaped = false,
                b'\\' => escaped = true,
                b'"' => in_string = false,
                _ => {}
            }
        } else {
            match b {
                b'"' => in_string = true,
                b',' | b'[' | b'{' => n += 1,
                _ => {}
            }
        }
    }
    n
}

async fn build_permit(app: &AppState) -> Result<OwnedSemaphorePermit, ApiError> {
    match tokio::time::timeout(BUILD_WAIT, Arc::clone(&app.builds).acquire_owned()).await {
        Ok(Ok(permit)) => Ok(permit),
        _ => Err(ApiError::unavailable("too many prompts are being prepared", "server_busy", 1)),
    }
}

async fn chat_completions(State(app): State<Arc<AppState>>, req: Request) -> Response {
    let priority = match header_priority(req.headers()) {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    let read = tokio::time::timeout(BODY_TIMEOUT, read_body(&app, req.into_body())).await;
    let (body, held) = match read {
        Ok(Ok(read)) => read,
        Ok(Err(e)) => return e.into_response(),
        Err(_) => return ApiError::timeout("reading the request body took too long").into_response(),
    };
    match chat(app, body, held, priority).await {
        Ok(resp) => resp,
        Err(e) => e.into_response(),
    }
}

async fn chat(
    app: Arc<AppState>,
    body: Vec<u8>,
    held: Option<OwnedSemaphorePermit>,
    priority: Option<Priority>,
) -> Result<Response, ApiError> {
    let values = json_values(&body);
    if values > MAX_JSON_VALUES {
        return Err(ApiError::invalid(
            format!("the request holds more than {MAX_JSON_VALUES} JSON values"),
            None,
        ));
    }
    // A large request takes its build slot before it is parsed: the parsed copy lives until
    // the prompt is built, so only a few of them exist at once.
    let early_permit = if body.len() > SMALL_BODY_BYTES || values > SMALL_BODY_VALUES {
        Some(build_permit(&app).await?)
    } else {
        None
    };
    let mut req = openai::parse_chat_request(&body)?;
    let priority = priority.or(req.priority).unwrap_or_default();
    drop(body);
    drop(held);
    for (key, value) in &app.config.default_kwargs {
        req.prompt
            .kwargs
            .entry(key.clone())
            .or_insert_with(|| value.clone());
    }
    let Some(engine_info) = app.engine.info().cloned() else {
        return Err(match app.engine.failure() {
            Some(message) => ApiError::internal(message),
            None => submit_error(&app, SubmitError::Loading),
        });
    };
    let max_context = engine_info.max_context;
    // Turn requests away before the costly part when they could not run anyway.
    if app.engine.queue_full() {
        return Err(submit_error(&app, SubmitError::Busy));
    }
    if crate::prompt::messages_have_images(&req.messages)
        && !(engine_info.has_vision && app.prompts.vision().is_some())
    {
        return Err(ApiError::unsupported(
            "image input is not supported by this model or server configuration",
            Some("messages"),
        ));
    }
    let text = crate::prompt::text_bytes(&req.messages);
    let fits = max_context.saturating_mul(app.prompts.tokenizer().max_token_bytes());
    if text > fits {
        return Err(ApiError::context_length(format!(
            "the messages hold {text} bytes of text, more than the model's context of {max_context} tokens can take"
        )));
    }

    // Rendering and tokenizing takes CPU time and memory in proportion to the
    // text, so only a few builds run at once.
    let permit = match early_permit {
        Some(permit) => permit,
        None => build_permit(&app).await?,
    };
    let prompts = Arc::clone(&app.prompts);
    let messages = std::mem::take(&mut req.messages);
    let options = std::mem::take(&mut req.prompt);
    let built = tokio::task::spawn_blocking(move || {
        // Held until the build ends, also if the client is gone by then.
        let _permit = permit;
        prompts.build(&messages, &options)
    })
    .await
    .map_err(|e| ApiError::internal(format!("prompt builder failed: {e}")))??;

    let prompt_len = built.tokens.len();
    if prompt_len >= max_context {
        return Err(ApiError::context_length(format!(
            "the model's context holds {max_context} tokens, but the messages take {prompt_len}"
        )));
    }
    let room = max_context - prompt_len;
    let meta = ResponseMeta {
        id: random_id("chatcmpl-", 24),
        created: unix_now(),
        model: req
            .model
            .as_deref()
            .filter(|m| is_alias(&app, m))
            .map_or_else(|| app.config.model_name.clone(), str::to_owned),
    };
    let job = app
        .engine
        .submit(GenerationRequest {
            id: meta.id.clone(),
            prompt: built.tokens,
            images: built.images,
            max_tokens: req.max_tokens.map_or(room, |m| m.min(room)),
            sampling: req.sampling.resolve(&app.config.defaults, random_u64()),
            stop: req.stop,
            eos: app.config.eos.clone(),
            priority,
        })
        .map_err(|e| submit_error(&app, e))?;

    if req.stream {
        let queue_position = job.queue_position;
        let stream = event_stream(job, meta, req.include_usage);
        let mut resp = Sse::new(stream)
            .keep_alive(KeepAlive::new().interval(KEEP_ALIVE))
            .into_response();
        // Reverse proxies (nginx) would otherwise buffer the token stream.
        resp.headers_mut()
            .insert("x-accel-buffering", HeaderValue::from_static("no"));
        if let Some(position) = queue_position {
            resp.headers_mut()
                .insert("x-spule-queue-position", HeaderValue::from(position));
        }
        Ok(resp)
    } else {
        collect(job, meta).await
    }
}

async fn collect(mut job: JobHandle, meta: ResponseMeta) -> Result<Response, ApiError> {
    let mut message = MessageAssembler::default();
    while let Some(ev) = job.events.recv().await {
        match ev {
            EngineEvent::Prefilled { .. } | EngineEvent::Queued { .. } => {}
            EngineEvent::Output(o) => message.push(&o),
            EngineEvent::Finished { reason, usage } => {
                job.cancel.disarm();
                let body = openai::completion(&meta, message.message(), reason, &usage);
                return Ok(Json(body).into_response());
            }
            EngineEvent::Failed { kind, message } => {
                job.cancel.disarm();
                return Err(failure_error(kind, message));
            }
        }
    }
    Err(ApiError::internal("the engine stopped before the request finished"))
}

struct StreamState {
    job: JobHandle,
    meta: ResponseMeta,
    include_usage: bool,
    out: VecDeque<Event>,
    done: bool,
}

fn data_event(value: &Value) -> Event {
    Event::default().data(value.to_string())
}

fn done_event() -> Event {
    Event::default().data("[DONE]")
}

impl StreamState {
    fn push_delta(&mut self, event: &OutputEvent) {
        let chunk = openai::chunk(&self.meta, openai::delta(event), None);
        self.out.push_back(data_event(&chunk));
    }

    fn finish_with_error(&mut self, error: ApiError) {
        self.out.push_back(data_event(&error.body()));
        self.out.push_back(done_event());
        self.done = true;
        self.job.cancel.disarm();
    }

    /// Turns engine events into SSE events, merging adjacent text deltas.
    fn handle(&mut self, batch: Vec<EngineEvent>) {
        let mut pending: Option<OutputEvent> = None;
        for ev in batch {
            if self.done {
                break;
            }
            match ev {
                EngineEvent::Output(o) => {
                    if let Some(acc) = pending.as_mut() {
                        if openai::merge_events(acc, &o) {
                            continue;
                        }
                    }
                    if let Some(prev) = pending.replace(o) {
                        self.push_delta(&prev);
                    }
                }
                other => {
                    if let Some(prev) = pending.take() {
                        self.push_delta(&prev);
                    }
                    match other {
                        EngineEvent::Finished { reason, usage } => {
                            let mut last = openai::chunk(&self.meta, json!({}), Some(reason));
                            if self.include_usage {
                                self.out.push_back(data_event(&last));
                                let usage_chunk = openai::usage_chunk(&self.meta, &usage);
                                self.out.push_back(data_event(&usage_chunk));
                            } else {
                                last["timings"] = openai::timings_json(&usage);
                                self.out.push_back(data_event(&last));
                            }
                            self.out.push_back(done_event());
                            self.done = true;
                            self.job.cancel.disarm();
                        }
                        EngineEvent::Failed { kind, message } => {
                            self.finish_with_error(failure_error(kind, message));
                        }
                        // An SSE comment: clients skip it, people and tools can read it.
                        EngineEvent::Queued { position, eta_s } => {
                            self.out
                                .push_back(Event::default().comment(format!("queued position={position} eta_s={eta_s}")));
                        }
                        EngineEvent::Prefilled { .. } | EngineEvent::Output(_) => {}
                    }
                }
            }
        }
        if let Some(prev) = pending.take() {
            self.push_delta(&prev);
        }
    }
}

/// Most engine events folded into one batch, so a slow client still sees steady chunks.
const MAX_BATCH: usize = 256;

fn event_stream(
    job: JobHandle,
    meta: ResponseMeta,
    include_usage: bool,
) -> impl Stream<Item = Result<Event, Infallible>> {
    let mut out = VecDeque::new();
    out.push_back(data_event(&openai::role_chunk(&meta)));
    let state = StreamState {
        job,
        meta,
        include_usage,
        out,
        done: false,
    };
    futures_util::stream::unfold(state, |mut st| async move {
        loop {
            if let Some(ev) = st.out.pop_front() {
                return Some((Ok(ev), st));
            }
            if st.done {
                return None;
            }
            match st.job.events.recv().await {
                Some(first) => {
                    let mut batch = vec![first];
                    while batch.len() < MAX_BATCH {
                        match st.job.events.try_recv() {
                            Ok(ev) => batch.push(ev),
                            Err(_) => break,
                        }
                    }
                    st.handle(batch);
                }
                None => st.finish_with_error(ApiError::internal(
                    "the engine stopped before the request finished",
                )),
            }
        }
    })
}
