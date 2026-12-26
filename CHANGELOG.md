# Changelog

All notable changes to `spule` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Engine & Kernels (`core/`)
- **Low-bit routed experts:** The loader, the expert banks and the MoE kernels accept the EXL3 half rates `K=1.5/2.5/3.5` (mul1 codebook), and `K=1` now takes the fast paths. Experts of one bank may differ in rate: mixes up to `K=4` run in one dispatch per step on the decode, grouped and WMMA paths, wider mixes use the generic fallback. Dense layers, the head and embeddings stay at whole rates.
- **32-head Sparse MQA (`TP=1` on NemoChonk-Flash):** the WMMA prefill and split-KV decode attention kernels (FP16 and FP8 KV) now also serve 32 query heads, as two groups of 16, instead of falling back to the generic kernel. The 8- and 16-head kernels are unchanged.
- **Coupled sampling:** With `temperature > 0`, a token is drawn with noise that belongs to its position in the sequence, and its MTP draft is drawn from the draft head with the same noise instead of being the draft head's most likely token. A seed now gives the same tokens with and without MTP drafts (up to three per step), but other tokens than in earlier versions. More drafts are accepted, but each one costs time: thinking gets about 2 % faster on two nodes, code stays the same. `SPULE_COUPLED_SAMPLING=0` (on both nodes) goes back to the old method.
- **MTP drafts no longer change a text:** The attention and the routed experts use the same partial sums for one to four rows, so a token gets bit-identical logits no matter how many drafts (up to three) are verified with it. Before, greedy or seeded texts could differ with and without drafts.
- **Faster decode steps:** In attention layers the routed experts now run next to the attention instead of after it, and the last steps of a layer's routed branch (its AllReduce, norm and up-projection) run next to the shared expert. Attention `q/k/v` of up to four rows are one grouped launch. Texts can part from those of earlier versions, because some sums round differently.
- **Faster DSA indexer:** One WMMA kernel scores FP8 keys for any number of rows, and an exact top-k in one launch replaces the chain of ten. Prompt rows are scored in steps that stay inside the GPU's caches.
- **`TP=2`:** Both nodes need the same version. A pair of this and an earlier version refuses to connect.

### Fixed
- **Vision:** An image that found no memory no longer makes later GPU work fail with a stale out-of-memory error.
- **Loader:** An EXL3 token embedding whose size differs from `config.json` is refused instead of writing past its buffers.
- **`TP=2` worker:** It notices after about 30 s that the leader machine is gone (power loss, cable) and ends, and a stray connection to its port no longer ends the wait for the leader or gets an answer. Both nodes must now report the same model fingerprint.
- **Server:** Large request bodies share a memory budget (503 `server_busy` beyond it), one request may hold at most 1,000,000 JSON values, and large requests are parsed only a few at a time. An image URL with a multi-byte character near its start is answered with an error instead of a panic. A missing `generation_config.json` is reported at startup.
- **Installer:** Running the `curl | bash` command again updates and uses the existing clone. An API key in the service survives a re-run and moves to `~/.config/spule/env` (mode 0600). The worker service also restarts after a clean exit. An interrupted `--verify-model` no longer leaves the model marked complete.

### Documentation
- **README:** It starts with the two supported models and the quants to download: turboderp's `sc_4.12bpw` for NemoChonk-Nano and Mia-AiLab's quants for NemoChonk-Flash, `3.0bpw` for two machines and `1.75bpw` for one. Every number names the quant it was measured with.
- **NemoChonk-Flash setup:** One download per variant contains everything, including Vision, the EXL3 MTP layer, the chat template and the manifest. The steps to prepare a folder from the original files moved to the development guide.

## [0.1.0] - 2026-12-24

First tagged release of `spule` — standalone EXL3 inference engine for AMD Strix Halo (`gfx1151`, Wave32 UMA) with single-node (`TP=1`) and 2-node USB4 RDMA (`TP=2`) support.

### Engine & Kernels (`core/`)
- **Native EXL3 runtime (`K=1..8`):** Direct `mmap` safetensors loader, on-the-fly expert-bank packing, and zero-spill `gfx1151` Wave32 HIP kernels (verified on ROCm 10.1 and ROCm 7.2.4, zero `hipBLAS`/`hipBLASLt`/Python/GGUF runtime dependencies).
- **NemoChonk-Nano-95B-A7B (`TP=1` and `TP=2`):** Full hybrid trunk (32× Gated DeltaProduct, 8× Sparse MQA/DSA, 28× Latent MoE, 3-stream Hyper-Connections), 1M context, Pixtral Vision, and embedded MTP speculative decoding.
- **NemoChonk-Flash-422B-A24B (`TP=2`):** Mistral-native `mistral_large5` config/manifest dialect, 40× GDP + 12× Sparse MQA/DSA + 36× Latent MoE (512 experts, top-10), 256k context, Vision, and EXL3-requantized MTP3 (via `spule_exl3_quant`).
- **Memory & KV efficiency:** Native FP8 KV and DSA indexer caches (`~5.8 KiB/tok`), on-demand geometric KV growth (8,192-token granules), session buffer pooling, and in-prefill prefix snapshots.
- **Decoding & MTP:** Engine-owned shared HIP graphs, Q1S draft head (up to `D=6144`), adaptive MTP depth calibrated for `TP=1` and `TP=2`, device-side `min_p` filtering, and exact speculative sampling for `temperature > 0`.
- **2-node USB4 RDMA (`TP=2`):** Direct `libibverbs` collectives (`AllReduce`, `AllGather`, barrier), GPU-doorbell decode AllReduce inside HIP graphs, dual micro-batch prefill overlap, and `spule worker` control RPC.
- **Persistent disk snapshots:** CRC-32C-verified NVMe L2 session snapshots (`--disk-cache-dir`) synchronized across TP ranks.
- **Modular model implementation:** Split the NemoChonk runtime into focused translation units (`load`, `decode`, `prefill`, `mtp`, `state`, `vision`).

### Server, CLI & Tooling (`app/`, `tools/`, `install.sh`)
- **OpenAI-compatible HTTP/SSE server (`spule serve`):** `/v1/chat/completions`, `/v1/models`, `/v1/queue`, and `/health`; streaming tool calls, `reasoning_content`, `reasoning_effort`, base64 image inputs, `--model-alias`, client cancellation, and two-tier (RAM + NVMe) prefix caching.
- **Fair time-sliced concurrency:** Step-level time-slicing (`--max-active`, `--queue`, `--prefill-slice`, `--max-queue-wait`), priority classes (`x-spule-priority` / `service_tier: flex`), queue position SSE comments, and non-monotonic-safe virtual clock scheduling.
- **CLI & benchmarks:** `spule inspect`, `spule serve`, `spule worker`, `spule bench`, `spule_core_bench`, and `spule_exl3_quant` (CPU/GPU EXL3 requantizer for Flash MTP).
- **Interactive installer & CI:** `install.sh` for Ubuntu 24.04/26.04 Strix Halo (`TP=1` and `TP=2`) with 53 offline stubbed tests (`tests/installer/test_install.sh`), plus CPU-only GitHub Actions CI (`.github/workflows/ci.yml`) and `SPULE_CPU_ONLY=ON` CMake test mode.
