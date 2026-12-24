# Changelog

All notable changes to `spule` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Engine & Kernels (`core/`)
- **Low-bit routed experts:** The loader, the expert banks and the MoE kernels accept the EXL3 half rates `K=1.5/2.5/3.5` (mul1 codebook), and `K=1` now takes the fast paths. Experts of one bank may differ in rate: mixes up to `K=4` run in one dispatch per step on the decode, grouped and WMMA paths, wider mixes use the generic fallback. Dense layers, the head and embeddings stay at whole rates.
- **32-head Sparse MQA (`TP=1` on NemoChonk-Flash):** the WMMA prefill and split-KV decode attention kernels (FP16 and FP8 KV) now also serve 32 query heads, as two groups of 16, instead of falling back to the generic kernel. The 8- and 16-head kernels are unchanged.

### Documentation
- **NemoChonk-Flash on one machine:** The README describes the 1.75bpw quant on a single 128 GB node (`TP=1`), with settings and measured numbers.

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
