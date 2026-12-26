# Operation & troubleshooting

## First checks

```bash
# CLI/core ABI, GPU, RDMA, and HIP execution
spule inspect --hip-selftest

# Also open a checkpoint with the default engine configuration
spule inspect --model /path/to/model

# Server readiness and loaded model IDs
curl http://127.0.0.1:8102/health
curl http://127.0.0.1:8102/v1/models

# Active and waiting requests
curl http://127.0.0.1:8102/v1/queue
```

Add the configured `Authorization: Bearer TOKEN` header to non-health requests. Remove `--quiet` when per-request logs are needed.

## Startup and model loading

| Symptom | Cause and action |
|---|---|
| `bind HOST:PORT: ...` / `EADDRINUSE` | The HTTP address is already in use. Select another `--port` or stop the process using it. The listener is bound before model loading or RDMA handshakes begin. |
| Tokenizer or chat-template load error | Ensure `tokenizer.json` and a usable chat template are present. If serving files live elsewhere, pass their directory with `--tokenizer DIR`. |
| `no end-of-sequence token` | Configure `eos_token` in `tokenizer_config.json` or `eos_token_id` in `generation_config.json`. |
| `no readable generation_config.json` | This is a warning, not a load failure. Requests without a temperature become greedy. Add the checkpoint's generation config to restore its sampling defaults. |
| `model load failed` with an unsupported-model or manifest error | Check the EXL3 files, `params.json`/`config.json`, and `spule-model.json`. For Flash MTP, the merged EXL3 MTP file must be listed under `extra_sources` with the `mtp_layers.` prefix. |
| HIP probe or self-test failure | Verify the Strix Halo (`gfx1151`) ROCm installation and rebuild with the matching `rocm10` or `rocm7` preset. The release binary should use its embedded RPATH, not `LD_LIBRARY_PATH`. |

See [Development & testing](development.md#build-from-source) for build commands and the [README](../README.md#running-nemochonk-flash) for the ready-to-run Flash downloads.

## HTTP errors

| Response | What to check |
|---|---|
| `401 invalid_api_key` | Send the exact Bearer token configured by `--api-key` or `SPULE_API_KEY`. Health endpoints do not require it. |
| `403 permission_error` | For a browser origin, add its exact value with `--allow-origin`. On a loopback listener, use a loopback `Host` such as `localhost` or `127.0.0.1`. |
| `400 context_length_exceeded` | Shorten the prompt or raise `--max-context`, within the model's position-embedding limit. The prompt must leave room for generation. |
| `400 unsupported` for images | Use a vision-enabled model, remove `--no-vision`, and send a base64 `data:image/...` URL in a user message. Remote/file URLs and audio are unsupported. |
| `413` | Reduce the request body or raise `--max-body-mib`. Image payloads also have separate decoded-byte and pixel limits; see [HTTP API](api.md#image-input). |
| `503 model_loading` | Wait until `/health` returns `200`. |
| `503 queue_full` | Honor `Retry-After`, reduce client concurrency, or adjust `--queue` and `--max-active`. |
| `503 queue_timeout` / SSE `queue_timeout` | The request waited too long before starting. Raise `--max-queue-wait`, reduce load, or use background priority for batch work. `0` disables the timeout. |
| `503 server_busy` | Too many large bodies or prompt builds are in progress. Retry after the supplied delay and reduce concurrent uploads/preprocessing. |
| `503 out_of_memory` | Reduce context/cache memory, close other large applications, or use `TP=2`; see below. |
| `503 server_shutting_down` | Retry against a running server after shutdown completes. |

The JSON `error.message` contains the specific validation or engine detail. For streamed requests, failures after the initial `200` arrive as an SSE error object followed by `[DONE]`.

## Memory and prefix cache

- FP8 KV/indexer cache is the default. `--kv-fp16` increases its memory requirement.
- `--max-context` is a limit, not an immediate allocation: session state grows on demand. Lower limits still reduce the possible peak.
- Reduce `--prefix-cache-slots` or `--prefix-cache-max-gb` to retain fewer states. A long conversation can take more than 1 GiB.
- `warning: little free memory` means the reserve leaves room for few cached states. Adjust `--memory-reserve-gb` and the cache budget together rather than disabling the reserve blindly.
- With `TP=2`, the leader's `--memory-reserve-gb` watches only the leader machine; the worker is bounded by its prefix-cache budget.

### Disk-cache cautions

Use one `--disk-cache-dir` per model: other models' snapshot files in that directory are deleted. Both ranks need their own disk-cache directory for `TP=2`. Stop the leader first so in-memory entries can flush cleanly, then stop the worker. A new build can discard snapshots from the previous build on first start; this is expected cache invalidation, not a model-weight deletion.

## Two-node RDMA (`TP=2`)

1. Start the rank-1 worker first, then the rank-0 `serve` or `bench` leader. Stop the leader first during shutdown.
2. Use identical builds and matching model fingerprints, weights/quantization, `--max-context`, `--mtp-drafts`, `--kv-fp16`, and `--no-vision` settings on both nodes.
3. On the leader, `--rdma-peer` requires `HOST:PORT`. On the worker, `:29500` listens on all interfaces; `HOST:PORT` binds a specific address.
4. Keep the control port on a trusted network: it has no authentication or encryption.
5. If `ibv_get_device_list returned no RDMA devices` appears, check that both nodes expose the `usb4_rdma*` devices and use the same `dmabuf_verbs` mode. A mismatch is reported in the kernel log as `peer dmabuf_verbs=... does not match local ...`.

The udev/modprobe configuration and native framed-mode setup are in [USB4 RDMA driver setup](../README.md#usb4-rdma-driver-setup-tp2).

## Diagnostics

- `SPULE_TELEMETRY=1` or `SPULE_TELEMETRY=2` enables engine telemetry levels 1 or 2.
- `SPULE_PREFILL_TRACE=1` adds one stderr line per prefill with the AllReduce time split.
- `SPULE_MTP_ADAPTIVE=0` disables adaptive draft depth; `SPULE_COUPLED_SAMPLING=0` selects legacy coupled-sampling behavior for A/B comparisons. Set engine-wide sampling controls identically on both TP ranks.

These variables are diagnostic controls, not required for normal operation. See the [CLI environment reference](cli.md#environment-variables) for build and runtime settings.
