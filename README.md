<p align="center">
  <img src="docs/spule-banner.png" alt="spule" width="760">
</p>

<p align="center">
  <strong>Standalone EXL3 inference engine for AMD Strix Halo (<code>gfx1151</code>, RDNA 3.5 UMA)</strong><br>
  Single-node (<code>TP=1</code>) and 2-node USB4 RDMA tensor parallelism (<code>TP=2</code>) · C++20/HIP core + thin Rust OpenAI server
</p>

---

`spule` runs **EXL3** models natively on AMD Strix Halo, on **one machine (`TP=1`)** or on **two machines (`TP=2`)** connected over USB4. No Python, PyTorch, CUDA, GGUF, or `hipBLAS` at runtime.

## Supported models

Both models run on one or two 128 GB Strix Halo machines, with Vision and MTP speculative decoding. These are the quants to download:

| Model | Machines | Download | Size | Context | Setup |
|---|---|---|---:|---:|---|
| **NemoChonk-Nano-95B-A7B** | 1 or 2 | [turboderp, EXL3 `sc_4.12bpw`](https://huggingface.co/turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3/tree/sc_4.12bpw) | 49 GiB | 1M | [Quick start](#quick-start) (the installer can download it) |
| **NemoChonk-Flash-422B-A24B** | 2 | [Mia-AiLab, EXL3 `3.0bpw`](https://huggingface.co/BeebroxAI/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw) (hosted by BeebroxAI) | 161 GiB | 256k | [Running NemoChonk-Flash](#running-nemochonk-flash) |
| **NemoChonk-Flash-422B-A24B** | 1 | [Mia-AiLab, EXL3 `1.75bpw`](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-1.75bpw) | 101 GiB | 128k | [Running NemoChonk-Flash](#running-nemochonk-flash) |

Original models by Mistral AI: [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · [NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)

### Speed

**NemoChonk-Nano** (`sc_4.12bpw`, sampling defaults of the model card, 3 MTP drafts):

| Workload | One machine: first token | One machine: decode | Two machines: first token | Two machines: decode |
|---|---:|---:|---:|---:|
| Short German chat (512 tokens) | `0.25 s` | `49.8 tok/s` | `0.17 s` | `73.1 tok/s` |
| Python code (768 tokens) | `0.19 s` | `66.9 tok/s` | `0.14 s` | `81.2 tok/s` |
| New 25.6k-token document | `16.71 s` (`1,535 tok/s`) | `62.6 tok/s` | `12.94 s` (`1,982 tok/s`) | `84.5 tok/s` |
| Same document again (cached) | `0.79 s` | `69.5 tok/s` | `0.42 s` | `95.2 tok/s` |
| **Average of all 8 workloads** | | **`60.2 tok/s`** | | **`81.5 tok/s`** |

**NemoChonk-Flash** (greedy, 3 MTP drafts):

| Workload | One machine (`1.75bpw`) | Two machines (`3.0bpw`) |
|---|---:|---:|
| Decode, short coding question | `24.6 tok/s` | `37.4 tok/s` |
| Reading a long prompt | `329 tok/s` (95k tokens) | `681 tok/s` (25.6k tokens) |
| Decode after that prompt | `20.0 tok/s` | `40.7 tok/s` |

In a real coding-agent session on two machines (48 turns, up to 124k tokens of context), Flash wrote `34.9 tok/s` on average.

All workloads and the test conditions are under [Benchmarks](#benchmarks).

## Features

- **Native EXL3:** Loads EXL3 safetensors directly via `mmap`, including quants that mix bit rates between experts. Custom `gfx1151` Wave32 HIP kernels for ROCm 10.1 and ROCm 7.2.4.
- **MTP speculative decoding:** Up to 3 draft tokens per step, greedy or sampled. Each step picks its draft count from the draft confidence and the measured cost on one or two machines. Drafts do not change the text.
- **FP8 KV cache that grows on demand:** `~5.8 KiB` per token on Nano. Forking a session takes about 7 ms, even with 1M context configured.
- **Two-tier prefix cache:** Saved states in memory plus an optional NVMe disk cache (`--disk-cache-dir`), so a known prompt is not read again.
- **OpenAI-compatible server:** `/v1/chat/completions` with SSE streaming, tool calls, `reasoning_content`, `reasoning_effort`, base64 images and client cancellation, plus `/v1/models` and `/health`.
- **Two machines over USB4 RDMA:** Direct `libibverbs` collectives with the [`donnerkeule`](https://github.com/neuhaus/donnerkeule) driver, without Ray, RCCL, or Python.

## Documentation

- [CLI reference](docs/cli.md): commands, options, defaults, and environment variables
- [HTTP API](docs/api.md): requests, streaming, authentication, queues, and errors
- [Architecture](docs/architecture.md): Rust/C++ responsibilities and the C ABI
- [Operation & troubleshooting](docs/troubleshooting.md): diagnostics and recovery steps
- [Development & testing](docs/development.md): source builds, CPU/GPU tests, and parity checks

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

For a manual source build, see [Build from source](docs/development.md#build-from-source). The guide covers ROCm presets, the Rust CLI/server, checkpoint download, and self-tests.

---

## Quick Start

These commands run NemoChonk-Nano. For the 422B model see [Running NemoChonk-Flash](#running-nemochonk-flash).

Download the model (the installer can do this for you):

```bash
hf download turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3 --revision sc_4.12bpw \
  --local-dir ~/models/nemochonk-nano
```

### One machine (`TP=1`)

```bash
spule serve \
  --model ~/models/nemochonk-nano \
  --host 127.0.0.1 --port 8102 \
  --max-context 1048576 \
  --mtp-drafts 3 \
  --prefix-cache-slots 12 \
  --disk-cache-dir ~/.cache/spule/snapshots \
  --disk-cache-max-gb 32
```

Check that it is ready:

```bash
curl http://127.0.0.1:8102/health
```

### Two machines (`TP=2` over USB4 RDMA)

Both machines need the same `spule` binary and the same model folder. Start the worker on the second machine **first**, then the leader on the first machine:

```bash
# Machine 2 (worker, rank 1):
spule worker \
  --model ~/models/nemochonk-nano \
  --max-context 1048576 \
  --mtp-drafts 3 \
  --rdma-peer :29500 \
  --disk-cache-dir ~/.cache/spule/snapshots

# Machine 1 (leader, rank 0):
spule serve \
  --model ~/models/nemochonk-nano \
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

<a id="running-nemochonk-flash-tp2"></a>

## Running NemoChonk-Flash

NemoChonk-Flash-422B runs on two 128 GB machines with the `3.0bpw` quant, or on one with the smaller `1.75bpw` quant. Both are by Mia-AiLab. The setup differs only in the first download.

**1. Download** everything into one folder, in this order.

For **two machines**, start with [`3.0bpw`](https://huggingface.co/BeebroxAI/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw) (161 GiB, a copy of Mia-AiLab's files hosted by BeebroxAI; about 190 GiB of disk space per machine in total):

```bash
hf download BeebroxAI/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw \
  --local-dir ~/models/nemochonk-flash
```

For **one machine**, start with [`1.75bpw`](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-1.75bpw) (101 GiB; about 130 GiB of disk space in total). It needs `spule` built from `main`, as the installer does; release `v0.1.0` cannot load it:

```bash
hf download Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-1.75bpw \
  --local-dir ~/models/nemochonk-flash
```

Then, for both, add the vision weights from Mistral's original and the tokenizer and chat template files:

```bash
hf download mistralai/NemoChonk-Flash-422B-A24B-Preview \
  consolidated-00013-of-00013.safetensors \
  --local-dir ~/models/nemochonk-flash

hf download turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3 --revision sc_4.12bpw \
  chat_template.jinja generation_config.json preprocessor_config.json \
  tokenizer.json tokenizer_config.json \
  --local-dir ~/models/nemochonk-flash
```

**2. Convert the MTP layer to EXL3.** Run this once, in the `spule` source folder. It takes about 35 minutes and can be stopped and resumed. With ROCm 7.2.4, use `build/rocm7`:

```bash
M=~/models/nemochonk-flash
./build/rocm10/spule_exl3_quant encode --src $M/model-mtp.safetensors --out mtp-work --gpu
./build/rocm10/spule_exl3_quant check  --src $M/model-mtp.safetensors --out mtp-work
./build/rocm10/spule_exl3_quant merge  --src $M/model-mtp.safetensors --out mtp-work \
  --file $M/model-mtp-exl3.safetensors
```

**3. Save this as `spule-model.json`** in the model folder:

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

<a id="flash-on-one-machine"></a>

**4. Start on one machine** (`TP=1`, `1.75bpw`, 128k context):

```bash
SPULE_PREFILL_CHUNK=2048 spule serve --model ~/models/nemochonk-flash \
  --host 127.0.0.1 --port 8102 --served-model-name nemochonk-flash \
  --max-context 131072 --mtp-drafts 3 --prefix-cache-slots 4 \
  --max-active 4 --prefill-slice 2048
```

This uses 107 GiB after loading and up to 111 GiB under load, so close other large programs first.

**Or start on two machines** (`TP=2`, `3.0bpw`, 256k context). Copy the model folder to the second machine, then start the worker first:

```bash
# Machine 2 (worker, rank 1):
spule worker --model ~/models/nemochonk-flash --max-context 262144 --mtp-drafts 3 \
  --rdma-peer :29500 --disk-cache-dir ~/.cache/spule/snapshots-flash

# Machine 1 (leader, rank 0):
spule serve --model ~/models/nemochonk-flash --host 127.0.0.1 --port 8102 \
  --world-size 2 --rdma-peer node2:29500 --max-context 262144 --mtp-drafts 3 \
  --served-model-name nemochonk-flash --prefix-cache-slots 12 \
  --disk-cache-dir ~/.cache/spule/snapshots-flash --disk-cache-max-gb 64
```

**Quality:** `1.75bpw` is compressed much more than `3.0bpw`, so expect more errors from it. In long German answers, `3.0bpw` occasionally puts in a single word in another script, and `1.75bpw` more English words. Both model pages list the measured loss against the original.

**Switching between Nano and Flash:** Stop the leader first, then the worker, and start the other model. Use a separate `--disk-cache-dir` per model. With `--model-alias <id>` clients can keep one fixed model name.

---

## Benchmarks

<details>
<summary><strong>NemoChonk-Nano-95B-A7B <code>sc_4.12bpw</code>, one and two machines, 1M context</strong></summary>

Measured over HTTP with `spule serve` (`main` @ `461d7d7`, ROCm 10.1, `max_context=1048576`, FP8 KV, 3 MTP drafts, Vision enabled, 12 cache slots; `TP=2` with the driver in native framed mode). Single runs; sampled runs vary by a few percent.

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
<summary><strong>NemoChonk-Flash-422B-A24B <code>3.0bpw</code>, two machines, 256k context</strong></summary>

Measured over HTTP with `spule serve` (`main` @ `3654b81`, ROCm 10.1, `max_context=262144`, FP8 KV, 3 MTP drafts, Vision enabled, 12 cache slots, driver in native framed mode). Greedy (`temperature=0.0`, `reasoning_effort=low`), single runs:

| Workload | `TP=2` TTFT / PP | `TP=2` Decode |
|---|---:|---:|
| `short_decode` (44 → 256) | `0.36 s` | `36.9 tok/s` |
| `code_gen` (61 → 384) | `0.42 s` | `37.4 tok/s` |
| `cold_8k` (6.4k) | `9.34 s` (`685 tok/s`) | `43.0 tok/s` |
| `cold_32k` (25.6k) | `37.67 s` (`681 tok/s`) | `40.7 tok/s` |
| `warm_32k` (25.3k cached) | `1.39 s` | `29.2 tok/s` |

With the sampling defaults of the model card (`main` @ `7671c7e`): `31.0 tok/s` for a short German chat, `34.8 tok/s` for Python code.

**Real coding-agent session** (`main` @ `7d4bc29`, `max_context=524288`, 48 turns, 41,682 tokens written, context growing to 124k tokens): decode `34.9 tok/s` on average; new input of 3k to 12k tokens was read at `511–604 tok/s`.

Memory per machine: `84.7 GiB` weights + `7.3 GiB` workspace pool. Loading takes about 3 minutes.

</details>

<details>
<summary><strong>NemoChonk-Flash-422B-A24B <code>1.75bpw</code>, one machine</strong></summary>

Measured over HTTP with `spule serve` (`main` @ `c930ded`, ROCm 10.1, `max_context=262144`, greedy, 3 MTP drafts, Vision enabled), single runs:

| Workload | First token | Decode |
|---|---:|---:|
| Short coding question (453 tokens written) | `0.37 s` | `24.6 tok/s` |
| Image question (298-token prompt) | `1.8 s` | `23.2 tok/s` |
| 95k-token prompt with a hidden password (found) | `289 s` (`329 tok/s`) | `20.0 tok/s` |
| 4 requests at once, 6k to 8k tokens each | `82–85 s` | `19–22 tok/s` each |

Memory: `107 GiB` after loading, `111 GiB` at the peak of these runs. Each token of context takes about `8.6 KB` per conversation.

</details>

---

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for third-party attributions (`strix-trellis`, `strix-halo-engine-lab`, `exllamav3`, `donnerkeule`, `Oniguruma`).
