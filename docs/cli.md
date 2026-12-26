# CLI reference

```bash
spule --help
spule <command> --help
```

The examples below use `/path/to/model` as the EXL3 checkpoint directory.

## Commands

| Command | Purpose |
|---|---|
| `spule inspect [--hip-selftest] [--model DIR]` | Print the CLI/core ABI versions and GPU/RDMA capabilities; optionally execute a HIP kernel and open a model |
| `spule serve --model DIR [options]` | Load a model and start the OpenAI-compatible HTTP server |
| `spule worker --model DIR [options]` | Run the rank-1 worker for two-node tensor parallelism |
| `spule bench --model DIR [options]` | Measure cold, warm, and repeated prompts through the serving path without HTTP |

## Engine options shared by `serve` and `bench`

| Option | Default | Description |
|---|---|---|
| `--model DIR` | required | EXL3 model directory; weights, tokenizer, and template can be split with `--tokenizer` |
| `--tokenizer DIR` | model directory | Separate directory containing `tokenizer.json`, `tokenizer_config.json`, the chat template, and `generation_config.json` |
| `--max-context N` | `32768` | Maximum context length in tokens; each session's KV cache grows on demand up to this limit |
| `--mtp-drafts N` | `3` | MTP draft tokens per decode step; `0` disables MTP |
| `--kv-fp16` | off | Use FP16 KV/indexer cache instead of the default FP8 format |
| `--no-vision` | off | Do not load the vision encoder, even if the model supports images |
| `--world-size N` | `1` | Tensor-parallel world size; only `1` and `2` are accepted |
| `--rdma-peer HOST:PORT` | none | Rank-0 TCP control address for `TP=2`; required with `--world-size 2` |
| `--rdma-rails N` | `0` | Number of RDMA rails; `0` auto-detects, valid values are `0`, `1`, and `2` |

With `--world-size 1`, `--rdma-peer` and nonzero `--rdma-rails` are rejected. With `--world-size 2`, the leader requires a nonempty host in `--rdma-peer`.

## `spule serve`

### Network and model identity

| Option | Default | Description |
|---|---|---|
| `--host ADDRESS` | `127.0.0.1` | HTTP bind address; a non-loopback address exposes the API to the network |
| `--port PORT` | `8102` | HTTP port |
| `--served-model-name ID` | derived from the model directory | Primary model ID returned by `/v1/models` |
| `--model-alias ID` | none | Additional model ID; repeatable, for example to keep a stable client-facing name across model changes |
| `--reasoning-effort VALUE` | template default | Default `reasoning_effort` for requests that omit it; the literal `null` passes JSON `null` to the template |
| `--api-key TOKEN` | `SPULE_API_KEY`, if set | Require this Bearer token on every endpoint except `/health` and `/v1/health` |
| `--allow-origin ORIGIN` | local web origins only | Additional allowed browser origin; repeatable, `*` allows any origin |
| `--max-body-mib N` | `32` | Largest accepted HTTP request body in MiB |
| `--quiet` | off | Suppress per-request log lines |

A non-loopback bind without an API key produces a warning. Use an API key and restrict network access when exposing the server.

### Prefix and disk cache

| Option | Default | Description |
|---|---|---|
| `--prefix-cache-slots N` | `8` | Number of in-memory session states; `0` disables the memory cache |
| `--prefix-cache-max-gb N` | `12` | GiB budget for saved states; `0` means no byte budget, but the slot limit still applies |
| `--memory-reserve-gb N` | `6` | GiB to leave available for the rest of the machine; older states are evicted below this reserve, except the most recently used one; `0` evicts only when an allocation fails |
| `--prefix-block N` | `4096` | Coarse snapshot interval in prompt tokens; `0` disables these snapshots |
| `--prefix-fine-block N` | `256` | Fine snapshot interval near the end of a prompt; `0` disables it and at least four cache slots are required |
| `--prefix-min-tokens N` | `128` | Minimum number of new prompt tokens worth a snapshot; automatically raised to twice the measured session-fork cost |
| `--disk-cache-dir DIR` | none | Persistent second-tier snapshot directory; the worker also needs its own directory with `TP=2` |
| `--disk-cache-max-gb N` | `32` | Positive GiB budget for the disk cache; least-recently-used states are removed first |

Use a separate disk-cache directory for each model. Snapshot files for other models in the selected directory are deleted. With `TP=2`, the memory reserve is monitored on the leader only; the worker is bounded by its own prefix-cache budget.

### Queueing and prefill

| Option | Default | Description |
|---|---|---|
| `--max-active N` | `4` | Requests computed concurrently with step-level time-slicing; accepted range `1..=64`; `1` serves requests one after another |
| `--queue N` | `16` | Waiting-request capacity; accepted range `0..=1024`; the engine enforces a minimum effective capacity of `1` |
| `--max-queue-wait SECONDS` | `300` | Maximum time a request may wait before `queue_timeout`; `0` disables the timeout |
| `--prefill-slice N` | `2048` for Flash, `4096` otherwise | Prompt tokens per prefill step; minimum `256`; other requests wait during a slice |

A prefill slice larger than the core chunk size is executed as several core chunks in one step. Interactive requests receive three times the GPU share of background requests. See [Queueing and priority](api.md#queueing-and-priority).

## `spule worker`

Start the worker before the rank-0 leader. The model weights and quantization must match the leader.

| Option | Default | Description |
|---|---|---|
| `--model DIR` | required | Model directory matching the leader |
| `--max-context N` | `32768` | Must match the leader |
| `--mtp-drafts N` | `3` | Must match the leader; `0` disables MTP |
| `--kv-fp16` | off | Must match the leader |
| `--no-vision` | off | Must match the leader |
| `--world-size N` | `2` | Must be `2` |
| `--rank N` | `1` | Must be `1` |
| `--rdma-peer [HOST]:PORT` | `:29500` | Worker TCP bind address; `:29500` listens on all interfaces, while `HOST:PORT` binds one address |
| `--rdma-rails N` | `0` | `0` auto-detects; valid values are `0`, `1`, and `2` |
| `--disk-cache-dir DIR` | none | This rank's snapshot directory; required when the leader uses a disk cache |

The worker control port has no authentication or encryption. Use it only on a trusted network. Both ranks must use the same build, model fingerprint, context, MTP, vision, and KV settings.

## `spule bench`

`bench` accepts all [shared engine options](#engine-options-shared-by-serve-and-bench), plus:

| Option | Default | Description |
|---|---|---|
| `--prompt-tokens N` | `8192` | Approximate synthetic prompt length in tokens |
| `--gen-tokens N` | `256` | Tokens to generate per case; end-of-sequence is ignored |
| `--reasoning-effort VALUE` | `low` | Reasoning effort passed to the chat template |

The command runs `cold`, `warm`, and `repeat` cases with greedy sampling. It uses the same template, tokenizer, engine thread, and prefix cache as `serve`, excluding HTTP and JSON overhead.

## Environment variables

| Variable | Scope | Description |
|---|---|---|
| `SPULE_API_KEY` | `serve` | Fallback Bearer token when `--api-key` is absent; an empty value is ignored |
| `SPULE_CORE_BUILD_DIR` | Rust build | Core build directory containing `spule_link_info.txt` and `libspule_core.a`; avoids automatic preset selection |
| `ROCM_PATH` | Rust build | ROCm prefix used to locate the core build when `SPULE_CORE_BUILD_DIR` is not set |
| `SPULE_PREFILL_CHUNK` | engine | Core prefill chunk size; default `8192`; positive values are rounded down to a multiple of 16 and clamped to `16..=16384` |
| `SPULE_KV_GRANULE` | engine/test | KV growth granule; default `8192`; positive values are clamped to `16..=1048576` |
| `SPULE_MTP_ADAPTIVE` | engine | Adaptive MTP depth, on by default; `0`, `false`, or `FALSE` disables it |
| `SPULE_COUPLED_SAMPLING` | engine | Coupled token/draft sampling, on by default; `0`, `false`, or `FALSE` selects the legacy method; set it identically on both TP ranks |
| `SPULE_TELEMETRY` | engine/diagnostics | Telemetry level; default `0`, positive values are clamped to `1..=2` |
| `SPULE_TEST_MODEL_DIR` | Rust tests | Enables tests against real model files in the specified directory |

Additional `SPULE_*` controls under `core/models/` and `core/engine/` are diagnostic, profiling, or test aids rather than a stable public configuration interface.

For model setup and two-node startup examples, see the [README quick start](../README.md#quick-start). For build-time variables and test commands, see [Development & testing](development.md).
