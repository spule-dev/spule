# spule

Standalone EXL3-only inference engine for AMD Strix Halo (`gfx1151`, RDNA 3.5 UMA), designed for both single-node execution and 2-node tensor parallelism (`TP=2`) over USB4 RDMA.

## Architecture

- **`core/` (C++20 + HIP):** Builds completely standalone without Rust. Owns safetensors mmap loading, EXL3/trellis kernels, model graphs, KV/recurrent caches, HIP graphs, and RDMA collectives.
- **`app/` (Rust workspace):** Thin control plane (`spule-ffi`, `spule-cli`) talking to `core/` exclusively across the frozen token-level C ABI in `core/include/spule_api.h`.

## Requirements

- CMake >= 3.24, Ninja, C++20 host compiler
- ROCm HIP toolchain targeting `gfx1151` (`/opt/rocm-7.2.4` default, `/opt/rocm/core-10.1` optional)
- Optional: `libibverbs-dev` for 2-node USB4 RDMA (`SPULE_ENABLE_RDMA=AUTO|ON|OFF`)
- Rust stable toolchain (for `app/`)

## Build

### Standalone Core (`rocm7` default preset)

```bash
cmake --preset rocm7
cmake --build --preset rocm7
ctest --preset rocm7 --output-on-failure
./build/rocm7/spule_core_bench --probe --hip-selftest
```

An optional `rocm10` preset targets `/opt/rocm/core-10.1`:

```bash
cmake --preset rocm10
cmake --build --preset rocm10
ctest --preset rocm10 --output-on-failure
```

### Rust Control Plane (`app/`)

Build `core/` first, then build and test the Rust workspace:

```bash
cargo test --manifest-path app/Cargo.toml
cargo build --manifest-path app/Cargo.toml --release
./app/target/release/spule inspect --hip-selftest
```

Override the C++ build directory with `SPULE_CORE_BUILD_DIR` if using a non-default preset (e.g. `SPULE_CORE_BUILD_DIR=$PWD/build/rocm10`).

## Status

Milestone 0 (foundation): frozen C ABI, standalone HIP/CMake core skeleton, `NoOpComm`, ABI contract tests, and Rust FFI/CLI stub.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
