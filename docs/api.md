# HTTP API

By default the server listens on `http://127.0.0.1:8102`.

## Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/v1/chat/completions` | Non-streaming completion or SSE stream |
| `GET` | `/v1/models` | List the primary model and aliases |
| `GET` | `/v1/models/{model}` | Get one model or alias; unknown IDs return `model_not_found` |
| `GET` | `/health`, `/v1/health` | Readiness and engine/cache statistics |
| `GET` | `/v1/queue` | Active and waiting requests |

Health returns `200` with `"status":"ok"` when ready, `503` with `"status":"loading"` while loading, and `500` with `"status":"error"` after an engine failure. Ready responses include model, context, vision, active/queued counts, cache usage, and measured prefill/decode rates.

## Authentication and browser access

Configure `--api-key TOKEN` or `SPULE_API_KEY`, then send:

```bash
Authorization: Bearer TOKEN
```

Health endpoints remain public. Other endpoints return `401 invalid_api_key` for a missing or wrong token. Loopback servers reject non-loopback `Host` headers. Browser origins are limited to local pages unless `--allow-origin` adds an exact origin; `--allow-origin '*'` allows all origins. Violations return `403`.

## Chat completions

```bash
curl -N http://127.0.0.1:8102/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer TOKEN' \
  -d '{
    "messages": [{"role": "user", "content": "Explain speculative decoding."}],
    "max_completion_tokens": 256,
    "temperature": 0.7,
    "top_p": 0.95,
    "min_p": 0.005,
    "reasoning_effort": "high",
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

Omit the authorization header when no API key is configured.

### Request fields

| Field | Behavior |
|---|---|
| `messages` | Required, nonempty array. Roles: `system`, `developer` (normalized to `system`), `user`, `assistant`, and `tool` |
| `model` | Optional primary name or alias; an alias is preserved in response metadata |
| `max_completion_tokens`, `max_tokens` | Minimum `1`; `max_completion_tokens` takes precedence; omitted means all remaining context room |
| `stream` | Default `false` |
| `stream_options.include_usage` | Default `false`; adds a final SSE usage chunk |
| `temperature` | `0..=100`; `0` is greedy |
| `top_p`, `min_p` | `0..=1`; `top_p: 0` is normalized to top-k `1` |
| `top_k` | Nonnegative integer; a negative value disables top-k filtering |
| `repetition_penalty`, `repeat_penalty` | Positive, up to `100`; the first name takes precedence |
| `repeat_last_n`, `seed` | Optional nonnegative integer and integer seed; negative seeds retain their bit pattern |
| `stop` | String or string array; at most 16 nonempty sequences of at most 512 bytes each |
| `tools`, `tool_choice` | Function tools; choices are `none`, `auto`, `required`, or a named function |
| `reasoning_effort` | String of at most 32 ASCII letters, digits, `_`, or `-`, or `null` |
| `chat_template_kwargs` | Additional template variables; reserved message/token fields are removed |
| `service_tier` | `flex` selects background priority; other strings select interactive priority |

Only `n=1` is supported. `logprobs: true` and constrained `response_format` values are rejected; `{"type":"text"}` is accepted. Audio input is unsupported.

Fields omitted by the client use `generation_config.json`. If that file is missing or unreadable, the server logs a warning and requests without a temperature default to greedy decoding (`temperature: 0`).

### Image input

Vision models accept text and image content parts in **user** messages:

```json
{
  "messages": [{
    "role": "user",
    "content": [
      {"type": "text", "text": "What is shown here?"},
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBOR..."}}
    ]
  }]
}
```

Only base64 `data:image/...` URLs are accepted; remote and file URLs are disabled. PNG, JPEG, WebP, GIF, and BMP decoding is available. EXIF orientation is applied and alpha is composited over white. Limits per request: 32 images, 20 MiB decoded payload per image, 64 MP per image, 128 MP cumulative, and 16,384 pixels per source side. `--no-vision` or a model without vision rejects image parts.

### Response and streaming format

Non-streaming responses use `object: "chat.completion"` and contain one choice, `usage`, and `timings`. Assistant messages can contain `content`, `reasoning_content`, and `tool_calls`; tool arguments are JSON-encoded strings.

Streams use `object: "chat.completion.chunk"`:

1. An initial assistant role chunk.
2. Deltas for `content`, `reasoning_content`, or incremental `tool_calls`.
3. A finish chunk with `finish_reason`; without usage inclusion, it also carries timings.
4. With `stream_options.include_usage`, a separate final chunk with empty `choices`, `usage`, and `timings`.
5. `data: [DONE]`.

Usage includes prompt, completion, total, and cached tokens. Timings use llama.cpp-style `prompt_*` and `predicted_*` fields plus proposed/accepted MTP draft counts. If generation fails after streaming starts, the server sends an SSE error object followed by `[DONE]` because the HTTP `200` was already sent.

## Queueing and priority

`--max-active` requests share the GPU through step-level time-slicing; decode is not batched. Interactive requests receive three times the GPU share of background requests.

- Header: `x-spule-priority: background` (aliases `low`, `batch`) or `interactive` (aliases `normal`, `high`). The header overrides `service_tier`.
- Body: `"service_tier": "flex"` selects background priority.
- Queued streams receive `x-spule-queue-position` and SSE comments such as `: queued position=2 eta_s=30`.
- `GET /v1/queue` returns `active` entries with phase/progress and `waiting` entries with position, wait time, and estimated `eta_s`.

A full queue returns `503 queue_full` with `Retry-After`. Waiting longer than `--max-queue-wait` produces `queue_timeout`: as HTTP `503` for non-streaming requests or as an SSE error for streams. `--max-queue-wait 0` disables this timeout.

## Errors

Errors use OpenAI's shape:

```json
{
  "error": {
    "message": "description",
    "type": "invalid_request_error",
    "param": "messages",
    "code": "context_length_exceeded"
  }
}
```

| Status | Codes / meaning |
|---|---|
| `400` | Invalid request, `unsupported`, or `context_length_exceeded` |
| `401` | `invalid_api_key` |
| `403` | `permission_error` for origin or host policy |
| `404` | Unknown endpoint or `model_not_found` |
| `405` | Unsupported method |
| `408` | Request-body read timeout |
| `413` | Body exceeds `--max-body-mib` |
| `500` | `server_error` for engine/internal failures |
| `503` | `model_loading`, `queue_full`, `queue_timeout`, `out_of_memory`, `server_shutting_down`, or `server_busy` |

`503` chat-completions errors include `Retry-After`. `server_busy` can mean too many large request bodies or too many prompts being prepared concurrently.

See [Operation & troubleshooting](troubleshooting.md) for recovery steps and the [CLI reference](cli.md) for limits and defaults.
