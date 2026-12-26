# Architecture

## Scope

spule is a standalone, EXL3-only inference engine for AMD Strix Halo (`gfx1151`, Wave32 UMA). It combines a C++20/HIP core with a thin Rust control plane and supports single-node inference (`TP=1`) and two-node USB4 RDMA tensor parallelism (`TP=2`).

The core has no Python, PyTorch, CUDA, GGUF, hipBLAS, or hipBLASLt runtime dependency. Rust does not access GPU pointers, streams, or RDMA handles directly.

## Components

```text
spule/
├── core/                      # Standalone C++20 + HIP engine
│   ├── include/spule_api.h    # Token-level C ABI
│   ├── loader/                # Safetensors mmap, HF config, EXL3 & expert-bank packer
│   ├── kernels/               # EXL3 MoE, embed, Q1S draft head, GDP, MQA/DSA, Vision
│   ├── dist/                  # NoOpComm (TP=1) & libibverbs RDMA/control RPC (TP=2)
│   ├── models/                # Model graph, vision tower, sampling, snapshot store
│   ├── engine/                # C ABI implementation
│   └── bench/                 # Standalone spule_core_bench CLI
├── app/                       # Rust workspace
│   └── crates/
│       ├── spule-ffi/         # Safe Rust bindings to spule_api.h
│       ├── spule-server/      # HTTP/SSE, templates, tokenizer, vision, prefix cache
│       └── spule-cli/         # spule serve | worker | bench | inspect
├── install.sh                 # Interactive Strix Halo installer
├── tools/exl3_quant/          # CPU/GPU EXL3 requantizer for Flash MTP
└── tests/                     # CPU, GPU, RDMA, and offline installer tests
```

## Responsibility boundary

The C ABI in [`core/include/spule_api.h`](../core/include/spule_api.h) is the boundary between the control plane and the engine:

- `core/` reads model weights and owns GPU, KV-cache, and RDMA state.
- `app/` handles HTTP, tokenization, chat templates, tool-call and reasoning parsing, image preprocessing, and prefix-cache scheduling.
- `spule-ffi/` exposes the C API as safe Rust bindings; engine state remains behind that boundary.

## Request path

1. `spule serve` accepts an OpenAI-compatible request and applies authentication, request-size, and queue limits.
2. The server resolves the model alias, renders the chat template, tokenizes the prompt, and prepares any images.
3. Prefix-cache lookup can restore an earlier session state before new prompt tokens are processed.
4. The Rust server passes token-level work through `spule-ffi` to the C++ engine.
5. The engine runs prefill and decode on HIP. With `TP=2`, collective operations use libibverbs RDMA.
6. The server converts output events into non-streaming JSON or SSE chunks, including optional usage and timing data.

Several requests share the GPU through step-level time-slicing. This is concurrency, not batched decode: throughput is shared between active requests.

## Model and state ownership

The loader mmaps EXL3 safetensors and packs expert banks on demand. The engine owns the model graph and session state; the server owns conversation-level scheduling and persistent snapshot policy.

The prefix cache has two tiers:

- In-memory snapshots provide fine-grained tail snapshots and post-decode reuse.
- An optional NVMe disk cache persists snapshots with CRC-32C verification. With `TP=2`, disk-cache state is synchronized across ranks.

See the [CLI reference](cli.md#prefix-and-disk-cache) for cache sizing and the [HTTP API](api.md#queueing-and-priority) for request scheduling.

## Tensor parallelism

`TP=1` uses the no-op communication backend. `TP=2` uses direct libibverbs collectives without Ray, RCCL, or Python. Decode AllReduces run as GPU-doorbell kernels inside HIP graphs, served by a CPU proxy thread.

Both ranks must run the same spule build and matching model, context, MTP, and vision settings. The handshake validates these settings and the model fingerprint. The worker control port has no authentication or encryption and must only be exposed on a trusted network.
