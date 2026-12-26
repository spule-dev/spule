<p align="center">
  <img src="docs/spule-banner.png" alt="spule" width="760">
</p>

<p align="center">
  <strong>Standalone EXL3 inference engine for AMD Strix Halo (<code>gfx1151</code>, RDNA 3.5 UMA)</strong><br>
  Single-node (<code>TP=1</code>) and 2-node USB4 RDMA tensor parallelism (<code>TP=2</code>) · C++20/HIP core + thin Rust OpenAI server
</p>

---

`spule` runs Hugging Face **EXL3** (`exllamav3` safetensors) checkpoints natively on AMD Strix Halo unified memory — with zero Python, PyTorch, CUDA, GGUF, or `hipBLAS` runtime dependencies.

It targets both **single-box setups (`TP=1`)** and **2-node clusters (`TP=2`)** connected over USB4 RDMA (`libibverbs` / [`donnerkeule`](https://github.com/neuhaus/donnerkeule)).

## Highlights

- **Native EXL3 (`K=1..8`):** Loads Hugging Face EXL3 safetensors directly via `mmap` with on-the-fly expert-bank packing and custom zero-spill `gfx1151` Wave32 HIP kernels (ROCm 10.1 & ROCm 7.2.4). Routed experts may also use the half rates `K=1.5/2.5/3.5` (mul1), and experts of one layer may differ in rate; mixes up to `K=4` take the fast paths.
- **NemoChonk-Nano-95B-A7B end-to-end:** Full hybrid trunk (32× Gated DeltaProduct + 8× Sparse MQA/DSA + 28× Latent MoE + 3-stream Hyper-Connections), **1M context**, **Pixtral Vision**, and **embedded MTP** speculative decoding.
- **NemoChonk-Flash-422B-A24B on two nodes:** The 422B Flash model (40× Gated DeltaProduct + 12× Sparse MQA/DSA, 36× Latent MoE with 512 experts / top-10) runs on `TP=2` with **256k context**, **Vision**, and **3-draft MTP** (requantized to EXL3 by spule's own `spule_exl3_quant`). A smaller 1.75bpw quant also runs on [one 128 GB machine](#flash-on-one-machine).
- **Native FP8 KV & on-demand growth:** FP8 KV + DSA indexer cache (`~5.8 KiB/tok` total across all 9 attention/MTP layers) grows dynamically in 8,192-token granules, keeping session forks around `~7 ms` even at `max_context=1048576`.
- **Fast sampled & greedy MTP:** Device-side `min_p` filtering and exact speculative sampling for `temperature > 0` (matching official model-card defaults without dropping MTP).
- **Adaptive MTP depth:** Each decode step picks its draft count from the draft confidence and a per-row verify cost table calibrated for `TP=1` and `TP=2`. On `TP=2` both ranks reach the same decision locally, without a per-draft broadcast.
- **Two-tier prefix cache:** In-memory snapshots (with fine-grained tail snapshots and zero-cost post-decode `take`) backed by an optional persistent NVMe disk cache (`--disk-cache-dir`, CRC-32C, synchronized across TP=2 ranks).
- **OpenAI-compatible server:** `spule serve` provides `/v1/chat/completions` (SSE streaming, tool calls, `reasoning_content`, `reasoning_effort`, base64 image inputs, client cancellation), `/v1/models`, and `/health`.
- **2-node USB4 RDMA (`TP=2`):** Direct `libibverbs` collectives (`AllReduce`, `AllGather`, barrier) without Ray, RCCL, or Python overhead. Decode AllReduces run as GPU-doorbell kernels inside HIP graphs, served by a CPU proxy thread.

## Supported models

| Model | Quant | Size / memory | Included | Model cards |
|---|---|---|---|---|
| **NemoChonk-Nano-95B-A7B-Preview** (95.2B total / 6.7B active) | EXL3 `sc_4.12bpw` (5-bit head, 6-bit vision) | ~49 GiB download. `TP=1`: 49.1 GiB weights + 4.1 GiB pool. `TP=2`: 25.5 GiB weights + 4.1 GiB pool per node | MTP, Pixtral Vision, 1M context | [mistralai (original)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · [turboderp (EXL3)](https://huggingface.co/turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3/tree/sc_4.12bpw) |
| **NemoChonk-Flash-422B-A24B-Preview** (422B total / 24B active) | EXL3 1.75bpw (Mia-AiLab preview quant) + spule EXL3 K4 MTP | ~101 GiB download + 17 GiB vision shard from the original. Runs on `TP=1` (see [Flash on one machine](#flash-on-one-machine)) and `TP=2`. The 3.0bpw quant (~160 GiB, `TP=2` only: 84.7 GiB weights + 7.3 GiB pool per node) is currently not publicly available | MTP (requantized, see [Running NemoChonk-Flash](#running-nemochonk-flash-tp2)), Vision, 256k context | [mistralai (original)](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) · [Mia-AiLab (EXL3)](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-1.75bpw) |

Key numbers for NemoChonk-Nano (`main` @ `461d7d7`, official sampling defaults `temperature=1.0`, `min_p=0.005`, `mtp_drafts=3`; greedy = `temperature=0.0`):

| Workload | `TP=1` TTFT | `TP=1` Decode | `TP=2` TTFT | `TP=2` Decode |
|---|---:|---:|---:|---:|
| Prose (short German chat, 512 tok) | `0.25 s` | `49.8 tok/s` | `0.17 s` | `73.1 tok/s` |
| Code (Python code gen, 768 tok) | `0.19 s` | `66.9 tok/s` | `0.14 s` | `81.2 tok/s` |
| Prefill, cold 25.6k document | `16.71 s` (`1,535 tok/s`) | `62.6 tok/s` | `12.94 s` (`1,982 tok/s`) | `84.5 tok/s` |
| **Average decode** (all 8 sampled workloads) | | **`60.2 tok/s`** | | **`81.5 tok/s`** |
| **Peak decode** (warm 25.6k, sampled / greedy) | `0.79 s` / `0.91 s` | `69.5` / `75.1 tok/s` | `0.42 s` / `0.40 s` | **`95.2` / `108.4 tok/s`** |

Key numbers for NemoChonk-Flash 3.0bpw (currently not publicly available) on `TP=2` (`main` @ `3654b81`, greedy `temperature=0.0`, `reasoning_effort=low`, `mtp_drafts=3`, `max_context=262144`):

| Workload | `TP=2` TTFT | `TP=2` Decode |
|---|---:|---:|
| `short_decode` (44 → 256) | `0.36 s` | `36.9 tok/s` |
| `code_gen` (61 → 384) | `0.42 s` | `37.4 tok/s` |
| `cold_8k` (6.4k) | `9.34 s` (`685 tok/s`) | `43.0 tok/s` |
| `cold_32k` (25.6k) | `37.67 s` (`681 tok/s`) | `40.7 tok/s` |
| `warm_32k` (25.3k cached) | `1.39 s` | `29.2 tok/s` |

With official sampling defaults (`temperature=1.0`, `min_p=0.005`, `reasoning_effort=high`), real-world chat/code decode runs around **~30–35 tok/s** (`31.0` short German chat, `34.8` Python code gen on `7671c7e`).

> **Flash is a preview.** The weights are Mia-AiLab's EXL3 preview quants of the Mistral preview model. With the 3.0bpw quant, in German (and likely other non-English) output we see occasional single words in another script (Thai, Hindi, Korean, Chinese) in long answers, also with stricter sampling; Nano does not show this. We believe it comes from the quantization (calibration data), not from spule: tokenizer, chat template and sampling defaults match the model card. Contributions of better quants are welcome.

All workloads, greedy numbers and memory details are under [Benchmarks](#benchmarks) below.

---

## Installation

### Quick install (recommended)

On an AMD Strix Halo machine running Ubuntu 26.04 (or 24.04), the interactive installer checks the hardware, explains every step, and asks before using `sudo` or downloading anything (run it as your normal user, not with `sudo`):

```bash
git clone https://github.com/spule-dev/spule.git
cd spule
./install.sh --dry-run   # only checks and shows what it would do
./install.sh
```

Or without cloning first (clones to `~/.local/src/spule` and continues from there):

```bash
curl -fsSL https://raw.githubusercontent.com/spule-dev/spule/main/install.sh | bash
```

What it does, skipping whatever is already in place:

- **ROCm & GPU setup:** installs ROCm if missing (10.1 on Ubuntu 26.04, 7.2.4 on 24.04; single-key GPG fingerprint check, no kernel driver), adds you to `render`/`video`, and configures the GTT kernel parameters (`amdgpu.gttsize`, `ttm.pages_limit`, `ttm.page_pool_size`, plus `kho=off` on Linux 7.x) via a GRUB drop-in.
- **Build & self-test:** builds `core/` and `app/`, installs `~/.local/bin/spule` (ROCm found via `RUNPATH`, no `LD_LIBRARY_PATH`), and runs `spule inspect --hip-selftest`.
- **Model & service:** downloads `NemoChonk-Nano-95B-A7B` `sc_4.12bpw` (~49 GiB, resumable, SHA-256 verified) and installs a `systemd --user` service sized for your RAM (`TP=1` needs 128 GB).
- **2-node USB4 RDMA (`TP=2`):** run `./install.sh --role leader --peer <node2>` on node 1 and `./install.sh --role worker` on node 2. It builds the pinned [`donnerkeule`](https://github.com/neuhaus/donnerkeule) driver (DKMS; reboot required), builds the `usb4_rdma` libibverbs provider from a checksum-verified `rdma-core` release (`61.0` on 26.04, `50.0` on 24.04), sets up `tbv0` (`10.77.0.1/24` / `.2/24` by default) and `spule-usb4-rdma.service` with matching `dmabuf_verbs=0`, and runs `spule_test_rdma`. Both nodes must use the same `--max-context`. `TP=2` requires Linux `>= 7.2` (on older kernels the installer prints a mainline upgrade guide).

Re-running is safe. Pass `--yes` together with `--role` for unattended runs, or `./install.sh --help` for all flags. Exit status `2` means the installer finished with manual follow-ups (reboot, re-login, or the peer node) listed at the end.

<details>
<summary><strong>Manual installation (build from source)</strong></summary>

### Requirements

- **Hardware / OS:** Linux x86-64 with AMD Strix Halo (`gfx1151`, RDNA 3.5 UMA)
- **Build tools:** CMake `>= 3.24`, Ninja, C++20 compiler, Rust stable toolchain (`rustup`)
- **ROCm:** ROCm 10.1 (`/opt/rocm/core-10.1`, recommended) or ROCm 7.2.4 (`/opt/rocm-7.2.4`)
- **Optional (for `TP=2`):** `libibverbs-dev` + USB4 RDMA kernel driver ([`donnerkeule`](https://github.com/neuhaus/donnerkeule) / `thunderbolt_ibverbs`)

On Ubuntu/Debian:

```bash
sudo apt install cmake ninja-build build-essential pkg-config libibverbs-dev
```

### 1. Clone and build the HIP core (`core/`)

Choose the preset matching your installed ROCm toolchain (`rocm10` or `rocm7`):

```bash
git clone https://github.com/spule-dev/spule.git
cd spule

# ROCm 10.1 (/opt/rocm/core-10.1):
cmake --preset rocm10
cmake --build --preset rocm10

# Or ROCm 7.2.4 (/opt/rocm-7.2.4):
# cmake --preset rocm7
# cmake --build --preset rocm7
```

> If your ROCm installation lives at a different prefix (e.g. `/opt/rocm`), configure directly without a preset:
> `cmake -S . -B build/custom -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm && cmake --build build/custom`

### 2. Build the Rust CLI & server (`app/`)

Point `SPULE_CORE_BUILD_DIR` at the C++ build directory from step 1. The binary embeds the ROCm `RUNPATH`, so no `LD_LIBRARY_PATH` is needed at runtime.

```bash
SPULE_CORE_BUILD_DIR=$PWD/build/rocm10 \
  cargo build --manifest-path app/Cargo.toml --release

# Verify GPU detection and HIP kernel execution:
./app/target/release/spule inspect --hip-selftest
```

Optionally install the binary onto your `PATH`:

```bash
install -Dm755 app/target/release/spule ~/.local/bin/spule
```

### 3. Download an EXL3 checkpoint

For example, `NemoChonk-Nano-95B-A7B-Preview` (`sc_4.12bpw`, ~49 GiB, includes MTP + Pixtral Vision):

```bash
hf download turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3 \
  --revision sc_4.12bpw \
  --local-dir /path/to/nemochonk-exl3
```

</details>

---

## Quick Start

### Single node (`TP=1`)

```bash
spule serve \
  --model /path/to/nemochonk-exl3 \
  --host 127.0.0.1 --port 8102 \
  --max-context 1048576 \
  --mtp-drafts 3 \
  --prefix-cache-slots 12 \
  --disk-cache-dir ~/.cache/spule/snapshots \
  --disk-cache-max-gb 32
```

Check readiness:

```bash
curl http://127.0.0.1:8102/health
```

### Two nodes (`TP=2` over USB4 RDMA)

Copy the same `spule` binary and model checkpoint to both nodes. Start the rank-1 worker on the second node **first**, then start the rank-0 leader on the first node:

```bash
# Node 2 (rank 1 worker):
spule worker \
  --model /path/to/nemochonk-exl3 \
  --max-context 1048576 \
  --mtp-drafts 3 \
  --rdma-peer :29500 \
  --disk-cache-dir ~/.cache/spule/snapshots

# Node 1 (rank 0 leader):
spule serve \
  --model /path/to/nemochonk-exl3 \
  --host 127.0.0.1 --port 8102 \
  --max-context 1048576 \
  --mtp-drafts 3 \
  --prefix-cache-slots 12 \
  --world-size 2 \
  --rdma-peer node2:29500 \
  --disk-cache-dir ~/.cache/spule/snapshots \
  --disk-cache-max-gb 64
```

> With `--world-size 2`, both nodes must run the same build and matching model/context/MTP/vision flags (validated at handshake). The worker port (29500) has no authentication and no encryption: use it only on a trusted network. `:29500` listens on every interface; `--rdma-peer <node-2-ip>:29500` on node 2 limits it to one, where `<node-2-ip>` is the IPv4 address under which the leader reaches node 2 (not that of the dummy device `tbv0`). Stop the leader first on shutdown so in-memory cache entries flush cleanly to disk. A new build discards the disk-cache snapshots of the previous one on first start.

#### USB4 RDMA driver setup (`TP=2`)

`TP=2` needs the [`donnerkeule`](https://github.com/neuhaus/donnerkeule) USB4 RDMA driver (`thunderbolt_ibverbs`) on both nodes; follow its README for installation and the dummy RoCE netdev (`tbv0` below). `spule` is measured in the driver's native framed mode (`dmabuf_verbs=0`, lower small-message latency).

Both nodes must load the module with the **same `dmabuf_verbs` value**. Otherwise the driver handshake fails: the kernel log shows `peer dmabuf_verbs=1 does not match local dmabuf_verbs=0`, followed by `native HELLO ... -110`, and `spule` reports `ibv_get_device_list returned no RDMA devices`.

A common cause is udev: as soon as the peer node offers its USB4 services, udev auto-loads `thunderbolt_ibverbs` with the default `dmabuf_verbs=1`, ahead of your own `modprobe`. To keep the mode under your control, on **both** nodes:

```bash
# Stop udev from auto-loading the module:
echo "blacklist thunderbolt_ibverbs" | sudo tee /etc/modprobe.d/thunderbolt-ibverbs-blacklist.conf

# Load it explicitly with the same options on both nodes (tbv0 = dummy RoCE netdev):
sudo modprobe thunderbolt_ibverbs roce_netdev=tbv0 dmabuf_verbs=0
```

Check that `ibv_devices` lists the `usb4_rdma*` devices on both nodes before starting the worker.

`./install.sh --role leader|worker` automates these steps: it writes the blacklist and module options to `/etc/modprobe.d/thunderbolt-ibverbs.conf` and installs `spule-usb4-rdma.service`, which creates `tbv0` at boot and loads the module with the configured `dmabuf_verbs` value (reloading it if udev loaded it with a different one).

---

### Running NemoChonk-Flash (`TP=2`)

The quant to download is 1.75bpw. It runs on two nodes as described here and on [one machine](#flash-on-one-machine), and needs a build newer than `v0.1.0`. The 3.0bpw quant from the benchmarks is currently not publicly available; if you have it, it needs both nodes (84.7 GiB weights + 7.3 GiB pool per node; 128 GB machines) and is set up the same way. The model directory combines these sources, identical on both nodes:

1. All files of [Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-1.75bpw](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-1.75bpw) (~101 GiB, includes `params.json`, `tekken.json` and the original-format MTP layer `model-mtp.safetensors` with MXFP4 experts and BF16 linears).
2. The vision shard `consolidated-00013-of-00013.safetensors` (~17 GiB) from [mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview).
3. `chat_template.jinja`, `generation_config.json` and `preprocessor_config.json` from [turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3](https://huggingface.co/turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3/tree/sc_4.12bpw) (revision `sc_4.12bpw`). The Flash repositories do not contain them; `spule` is tested with Nano's. Without the template `spule serve` does not start, without `generation_config.json` requests that set no temperature are answered greedily.
4. *(Optional, for MTP3)* The MTP layer requantized to EXL3 (experts K4, linears K6; `mtp_linear` stays F16 from `model-mtp.safetensors`) with `./build/rocm10/spule_exl3_quant` (built with `core/`). You can parallelize across both nodes with `--shard 0/2` and `--shard 1/2` (~18 min per node), or skip this step and run with `--mtp-drafts 0`:

```bash
# GPU encoder, resumable; check compares every unit against the source, merge writes the file spule loads
./build/rocm10/spule_exl3_quant gpu-self-test
./build/rocm10/spule_exl3_quant encode --src model-mtp.safetensors --out mtp-rq --gpu
./build/rocm10/spule_exl3_quant check  --src model-mtp.safetensors --out mtp-rq
./build/rocm10/spule_exl3_quant merge  --src model-mtp.safetensors --out mtp-rq --file model-mtp-exl3.safetensors
```

Then add a `spule-model.json` manifest next to the weights:

```json
{
  "dialect": "mistral_large5",
  "params": "params.json",
  "extra_sources": [
    { "file": "consolidated-00013-of-00013.safetensors",
      "include_prefixes": ["vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter."] },
    { "file": "model-mtp-exl3.safetensors",
      "include_prefixes": ["mtp_layers."] }
  ]
}
```

Without the MTP step, leave out the second entry; a file the manifest names must exist, also with `--mtp-drafts 0`:

```json
{
  "dialect": "mistral_large5",
  "params": "params.json",
  "extra_sources": [
    { "file": "consolidated-00013-of-00013.safetensors",
      "include_prefixes": ["vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter."] }
  ]
}
```

Start it like any `TP=2` model, with the context set to 256k:

```bash
# Node 2 (rank 1 worker):
spule worker --model /path/to/nemochonk-flash --max-context 262144 --mtp-drafts 3 \
  --rdma-peer :29500 --disk-cache-dir ~/.cache/spule/snapshots-flash

# Node 1 (rank 0 leader):
spule serve --model /path/to/nemochonk-flash --host 127.0.0.1 --port 8102 \
  --world-size 2 --rdma-peer node2:29500 --max-context 262144 --mtp-drafts 3 \
  --served-model-name nemochonk-flash --prefix-cache-slots 12 \
  --disk-cache-dir ~/.cache/spule/snapshots-flash --disk-cache-max-gb 64
```

Loading takes about 3 minutes from a warm page cache. To switch between Nano and Flash, stop the leader first, then the worker, and start the other model the same way (worker first). Use a separate `--disk-cache-dir` per model. `--model-alias <id>` adds a second model ID, so clients can keep one fixed name across a switch.

<a id="flash-on-one-machine"></a>

#### Flash on one 128 GB machine (`TP=1`, 1.75bpw)

[Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-1.75bpw](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-1.75bpw) (~101 GiB) stores the experts at 1 to 2.5 bits and fits on a single node. It needs a build newer than `v0.1.0`. Set up the model directory [as above](#running-nemochonk-flash-tp2). The MTP layer has the same weights in both quants, so an existing `model-mtp-exl3.safetensors` can be reused.

```bash
SPULE_PREFILL_CHUNK=2048 spule serve --model /path/to/nemochonk-flash-1.75 \
  --host 127.0.0.1 --port 8102 --served-model-name nemochonk-flash \
  --max-context 131072 --mtp-drafts 3 --prefix-cache-slots 4 \
  --max-active 4 --prefill-slice 2048
```

Measured on one node over HTTP (`main` @ `c930ded`, ROCm 10.1, greedy, Vision and MTP on, single runs, `--max-context 262144`):

| Workload | Prefill | Decode |
|---|---:|---:|
| Short coding question (453 tokens out) | `0.37 s` | `24.6 tok/s` |
| Image question (298 tokens in) | `1.8 s` | `23.2 tok/s` |
| 95k-token prompt (needle found) | `289 s` (`329 tok/s`) | `20.0 tok/s` |
| 4 requests at once, 6k to 8k tokens each | `342–353 tok/s`, first token after `82–85 s` | `19–22 tok/s` each |

- **Memory is tight:** 107 GiB in use after loading and 111 GiB at the peak of these runs, which left 8 GiB for everything else. Close other large programs first. Each context token takes about 8.6 KB per conversation. A full 256k context was not tested, so the command above stops at 128k.
- **Two nodes:** 1.75bpw also runs on `TP=2`. It is not faster there than 3.0bpw was, it only needs less memory.
- **Quality:** we did not compare the two quants. Expect more errors from 1.75bpw; in our samples, German text contained more stray English words.

<a id="benchmarks"></a>

<details>
<summary><strong>Benchmarks (NemoChonk-Nano-95B-A7B <code>sc_4.12bpw</code>, 1M context, Strix Halo <code>gfx1151</code>)</strong></summary>

Measured end-to-end over HTTP SSE on `main` @ `461d7d7` (M5.9) (`spule serve`, ROCm 10.1, `max_context=1048576`, `kv_fp8=true`, `mtp_drafts=3`, Vision enabled, 12 cache slots; `TP=2` with the driver in native framed mode). Single runs; sampled runs (`temperature=1.0`) vary by a few percent from run to run.

**M5.9 vs. M5.8 (`cc63317`), `TP=2`:** In a same-prompt A/B on one `TP=2` test server (live flags, both builds run alternately, two runs each), greedy decode improved by +1.7 % to +7.5 % (`warm_32k` 100.2 → 107.7 tok/s, `cold_8k` 94.5 → 98.2 tok/s), and the sampled 8-workload mean improved by +3.9 % (80.6 → 83.7 tok/s). TTFT and prefill are unchanged. No `TP=1` A/B was measured for M5.9.

#### Official model-card defaults (`temperature=1.0`, `top_p=1.0`, `min_p=0.005`, `reasoning_effort=high`)

| Workload | `TP=1` TTFT / PP | `TP=1` Decode | `TP=2` TTFT / PP | `TP=2` Decode |
|---|---:|---:|---:|---:|
| Short German chat (512 tok) | `0.25 s` | `49.8 tok/s` | `0.17 s` | `73.1 tok/s` |
| Python code gen (768 tok) | `0.19 s` | `66.9 tok/s` | `0.14 s` | `81.2 tok/s` |
| Cold 6.4k doc (needle) | `4.24 s` (`1,508 tok/s`) | `63.1 tok/s` | `3.60 s` (`1,777 tok/s`) | `88.7 tok/s` |
| Cold 25.6k doc (needle) | `16.71 s` (`1,535 tok/s`) | `62.6 tok/s` | `12.94 s` (`1,982 tok/s`) | `84.5 tok/s` |
| Warm 25.6k doc (25.3k cached) | `0.79 s` | `69.5 tok/s` | `0.42 s` | `95.2 tok/s` |
| Multi-turn agent chat (6.5k, cold → 2 tools) | `4.75 s` | `67.9 tok/s` | `3.65 s` | `89.2 tok/s` |
| Multi-turn chat after tool (warm `take`) | `0.25 s` | `50.6 tok/s` | `0.19 s` | `69.1 tok/s` |
| Multi-turn follow-up (warm `take`) | `0.20 s` | `51.4 tok/s` | `0.14 s` | `71.2 tok/s` |
| **Average across all 8 workloads** | | **`60.2 tok/s`** | | **`81.5 tok/s`** |

#### Greedy (`temperature=0.0`, `reasoning_effort=low`)

| Workload | `TP=1` TTFT / PP | `TP=1` Decode | `TP=2` TTFT / PP | `TP=2` Decode |
|---|---:|---:|---:|---:|
| `short_decode` (44 → 256) | `0.16 s` | `56.5 tok/s` | `0.11 s` | `86.8 tok/s` |
| `code_gen` (60 → 384) | `0.19 s` | `63.8 tok/s` | `0.14 s` | `77.0 tok/s` |
| `cold_8k` (6.4k) | `4.39 s` (`1,458 tok/s`) | `71.9 tok/s` | `3.57 s` (`1,792 tok/s`) | `98.5 tok/s` |
| `cold_32k` (25.6k) | `15.83 s` (`1,620 tok/s`) | `62.7 tok/s` | `13.00 s` (`1,973 tok/s`) | `90.5 tok/s` |
| `warm_32k` (25.3k cached) | `0.91 s` | `75.1 tok/s` | `0.40 s` | `108.4 tok/s` |
| `tool_call` (end-to-end) | `0.98 s` | — | `0.67 s` | — |

Memory footprint for `sc_4.12bpw` (including MTP + Pixtral Vision):
- **`TP=1`:** `49.1 GiB` weights + `4.1 GiB` workspace pool (`7.5 s` warm load)
- **`TP=2`:** `25.5 GiB` weights + `4.1 GiB` pool per node (`6.8 s` warm load)
- **Per-session KV/GDP state:** `~24 MiB` fixed GDP state + `~5.8 KiB/tok` FP8 KV/indexer (grows on demand; NVMe disk-cache saves a 25.6k session of `161 MiB` in `~41 ms`)

</details>

<details>
<summary><strong>Benchmarks (NemoChonk-Flash-422B-A24B EXL3 3.0bpw, currently not publicly available, <code>TP=2</code>, 256k context)</strong></summary>

Measured end-to-end over HTTP SSE (`spule serve`, ROCm 10.1, `max_context=262144`, `kv_fp8=true`, `mtp_drafts=3`, Vision enabled, 12 cache slots, driver in native framed mode). Single runs.

#### Greedy (`temperature=0.0`, `reasoning_effort=low`), `main` @ `3654b81`

| Workload | `TP=2` TTFT / PP | `TP=2` Decode |
|---|---:|---:|
| `short_decode` (44 → 256) | `0.36 s` | `36.9 tok/s` |
| `code_gen` (61 → 384) | `0.42 s` | `37.4 tok/s` |
| `cold_8k` (6.4k) | `9.34 s` (`685 tok/s`) | `43.0 tok/s` |
| `cold_32k` (25.6k) | `37.67 s` (`681 tok/s`) | `40.7 tok/s` |
| `warm_32k` (25.3k cached) | `1.39 s` | `29.2 tok/s` |
| `tool_call` (end-to-end) | ok | — |

#### Official model-card defaults (`temperature=1.0`, `top_p=1.0`, `min_p=0.005`, `reasoning_effort=high`)

On `7671c7e` (with the Q1S draft head): `31.0 tok/s` short German chat, `34.8 tok/s` Python code gen. Full breakdown from earlier build `56a4f25` (before Q1S `7671c7e`, +5–8 % MTP decode in core bench, and prefill snapshots in one call `3654b81`, cold 6.4k TTFT −1.8 s):

| Workload | `TP=2` TTFT | `TP=2` Decode |
|---|---:|---:|
| Short German chat | — | `27.5 tok/s` |
| Python code gen | — | `33.1 tok/s` |
| Cold 6.4k doc | `11.0 s` | — |
| Cold 25.6k doc | `39.2 s` | — |
| Warm 25.6k doc | `1.36 s` | — |
| Multi-turn agent chat (cold → 2 tools / after tool / follow-up) | `11.5 s` / `0.55 s` / `0.44 s` | — |

Memory per node: `84.7 GiB` weights + `7.3 GiB` workspace pool (rank 0); load about 160–200 s. Prefill on `TP=2` is bound by GPU compute and the per-layer AllReduce over USB4 (about 1.16 MB per token); with unequal nodes the slower one sets the pace.

</details>

<details>
<summary><strong>Architecture &amp; Directory Layout</strong></summary>

`spule` splits the system across a strict token-level C ABI (`core/include/spule_api.h`):

```text
spule/
├── core/                      # Standalone C++20 + HIP engine (builds without Rust)
│   ├── include/spule_api.h    # Token-level C ABI
│   ├── loader/                # Safetensors mmap, HF config, EXL3 & expert-bank packer
│   ├── kernels/               # strix-trellis, EXL3 MoE, embed, Q1s draft head, GDP, MQA/DSA, Vision, common ops
│   ├── dist/                  # NoOpComm (TP=1) & libibverbs RDMA comm / control RPC (TP=2)
│   ├── models/                # NemoChonk model graph, vision tower, fast sampling, snapshot store
│   ├── engine/                # C ABI implementation
│   └── bench/                 # Standalone spule_core_bench CLI
├── app/                       # Thin Rust workspace
│   └── crates/
│       ├── spule-ffi/         # Safe Rust bindings to spule_api.h
│       ├── spule-server/      # axum OpenAI HTTP/SSE server, minijinja templates, tokenizer, vision prep, prefix/disk cache
│       └── spule-cli/         # spule serve | worker | bench | inspect
├── install.sh                 # Interactive Strix Halo installer (TP=1 and TP=2)
├── tools/exl3_quant/          # GPU/CPU EXL3 requantizer for Flash MTP
└── tests/                     # CPU, GPU, RDMA, and offline installer tests
```

- **Strict FFI boundary:** Rust never touches GPU pointers, streams, or RDMA handles.
- **Single source of truth:** `core/` reads model weights and owns GPU/RDMA state; `app/` handles HTTP, tokenization, chat templates, tool-call/reasoning parsing, image preprocessing, and prefix-cache scheduling.

</details>

<details>
<summary><strong>CLI &amp; Server Reference</strong></summary>

#### Subcommands

- `spule inspect [--hip-selftest] [--model <dir>]` — check ABI version, GPU/RDMA capabilities, and optionally open a model.
- `spule serve --model <dir> [options]` — start the OpenAI-compatible HTTP server.
- `spule worker --model <dir> --rdma-peer :29500 [options]` — run the rank-1 RDMA worker for `TP=2` (`:29500` listens on every interface, `<ip>:29500` on one; the port is unauthenticated).
- `spule bench --model <dir> [options]` — run cold/warm/repeat benchmarks through the serving path without HTTP.

#### Common `spule serve` flags

| Flag | Default | Description |
|---|---:|---|
| `--host` / `--port` | `127.0.0.1` / `8102` | Bind address and port (loopback by default) |
| `--served-model-name` | derived from dir | Model ID returned by `/v1/models` |
| `--model-alias` | none | Extra model ID `/v1/models` also lists (repeatable), e.g. a fixed name clients keep when the model behind the server changes |
| `--max-context` | `32768` | Maximum context length (grows on demand up to this limit) |
| `--mtp-drafts` | `3` | MTP draft tokens per decode step (`0` disables MTP) |
| `--kv-fp16` | off (`FP8`) | Use FP16 KV/indexer cache instead of native FP8 |
| `--no-vision` | off | Skip loading the vision tower |
| `--prefix-cache-slots` | `8` | In-memory prefix-cache slots (`0` disables) |
| `--prefix-cache-max-gb` / `--memory-reserve-gb` | `12` / `6` | Most GiB the saved states may hold (`0`: no limit), and GiB to leave free for the rest of the machine: older states go (to disk, if enabled) when either is exceeded, all but the last used one. With `TP=2` the reserve watches the leader's machine only. A state of a long conversation takes over 1 GiB |
| `--prefix-block` / `--prefix-fine-block` | `4096` / `256` | Coarse and near-end snapshot block sizes |
| `--disk-cache-dir` / `--disk-cache-max-gb` | off / `32` | Persistent NVMe L2 prefix cache directory and GiB budget |
| `--max-active` | `4` | Requests computed at the same time, time-sliced step by step (`1` serves them one after the other) |
| `--queue` / `--max-queue-wait` | `16` / `300` | Requests that may wait beyond `--max-active`, and seconds one may wait before a `503 queue_timeout` (`0`: no limit) |
| `--prefill-slice` | `2048` (Flash), `4096` | Prompt tokens prefilled per step, alone or not (other requests stall for one slice; up to twice as long at the end of a prompt or before a snapshot point) |
| `--reasoning-effort` | template default | Default `reasoning_effort` when omitted by requests |
| `--world-size` / `--rdma-peer` / `--rdma-rails` | `1` / none / `0` | Enable `TP=2` over RDMA (`--world-size 2 --rdma-peer host:29500`) |
| `--api-key` / `--allow-origin` | none | Optional Bearer auth (or `SPULE_API_KEY` in the environment; the service set up by `install.sh` reads it from `~/.config/spule/env`) and CORS origins |

#### HTTP Endpoints

- `POST /v1/chat/completions` — streaming (`text/event-stream` with `usage` and `timings`) and non-streaming; supports `tools`, `reasoning_effort`, `reasoning_content`, `stop`, and `image_url` (`data:image/...;base64,...`, PNG/JPEG/WebP, EXIF orientation, RGBA-over-white compositing).
- `GET /v1/models` — lists the loaded model.
- `GET /health` — returns `200 {"status":"ok", ...}` when ready (including `active`, `queued`, `max_active`), `503 {"status":"loading"}` while loading.
- `GET /v1/queue` — the running requests (phase, progress) and the waiting ones (position, rough `eta_s`).

Several requests share the GPU by time-slicing: each step decodes one request or prefills one slice of a prompt, so a chat never waits for an agent's long generation to end (throughput is shared, not added; there is no batched decode). Requests sent with the header `x-spule-priority: background` (aliases `low`, `batch`; `interactive`, `normal` and `high` mean the default) or with `"service_tier": "flex"` get a third of the GPU share of interactive ones and queue behind them; any other `service_tier` counts as interactive. A streamed request that has to wait hears its position: the header `x-spule-queue-position` and SSE comments `: queued position=N eta_s=S` (a non-streamed one just waits). A full queue answers `503 queue_full` with an estimated `Retry-After`. A request that waits longer than `--max-queue-wait` fails with `queue_timeout`: a non-streamed one as `503` with `Retry-After`, a streamed one, whose `200` is already sent, as an SSE error event.

Sampling defaults (`temperature`, `top_p`, `min_p`, etc.) are loaded automatically from the checkpoint's `generation_config.json` when omitted by the client.

</details>

<details>
<summary><strong>Testing &amp; Verification</strong></summary>

```bash
# C++ / HIP tests
ctest --preset rocm10 --output-on-failure

# Rust unit, template, server, and FFI tests + Clippy
SPULE_CORE_BUILD_DIR=$PWD/build/rocm10 cargo test --manifest-path app/Cargo.toml
SPULE_CORE_BUILD_DIR=$PWD/build/rocm10 cargo clippy --manifest-path app/Cargo.toml --all-targets -- -D warnings

# Offline installer test suite (57 stubbed cases, touches nothing on host)
./tests/installer/test_install.sh

# Core model parity check (prefix fork + exact MTP verification)
./build/rocm10/spule_core_bench \
  --run-model /path/to/nemochonk-exl3 \
  --prompt-tokens "1,3,2048,4096,1234,5678,9012,3456,7890,2345,6789,1111,2222,3333,4444,5555" \
  --max-tokens 64 --mtp 3 --verify-mtp --test-fork
```

</details>

---

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for third-party attributions (`strix-trellis`, `strix-halo-engine-lab`, `exllamav3`, `donnerkeule`, `Oniguruma`).
