# Repository Guidelines (`spule`)

## Scope & Architecture
- Standalone, **EXL3-only** inference engine targeting **AMD Strix Halo (`gfx1151`, Wave32 UMA)** in Architecture Variant 2b: Rust control plane (`app/`) + C++20/HIP core (`core/`).
- Do not introduce CUDA, Metal, Vulkan, eGPU, GGUF, W4A4, NVFP4, Python runtime dependencies, `hipblas`, `hipblaslt`, or external engine dependencies into `core/`.

## Privacy, Anonymity & License Hygiene
- Keep commits anonymous: use `Mike <371089034+spule-dev@users.noreply.github.com>` as repo-local Git author.
- Never commit real names, personal usernames, machine hostnames, absolute local home paths, or scratch helper scripts/CSVs.
- Never commit machine-local library shims (e.g., `.xml2shim`) into `CMakePresets.json`.
- Maintain Apache-2.0 SPDX headers and preserve third-party MIT/Apache-2.0 §4(b) attributions in file headers and `NOTICE`.

## Kernel, Build & Verification Invariants
- Every `gfx1151` kernel in `core/` must compile with **0 VGPR/SGPR spills** and **0 B private scratch**.
- Keep both ROCm 10.1 and ROCm 7.2.4 CMake builds plus Rust `app/` (`cargo test`, `cargo build --release`) warning-free.
- The release `spule` binary must resolve `libamdhip64.so` via RPATH and pass `spule inspect --hip-selftest` **without** `LD_LIBRARY_PATH`.
- Run GPU tests and benchmarks sequentially (never overlapping) and verify real-model parity (`spule_core_bench --run-model ... --verify-mtp --test-fork`) before committing behavioral changes.

## Mandatory Milestone Code-Review Gate
- After completing each milestone, run a 3-angle read-only code review (**HIP Kernels**, **Runtime & Graphs**, **Loader, FFI & Hygiene**) and resolve P0/P1 findings in a dedicated fix pass with targeted regression tests before starting the next milestone.
