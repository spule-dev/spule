# Development & testing

## Build from source

### Requirements

- Linux x86-64 with AMD Strix Halo (`gfx1151`, RDNA 3.5 UMA)
- CMake 3.24 or newer, Ninja, a C++20 compiler, and stable Rust (`rustup`)
- ROCm 10.1 (`/opt/rocm/core-10.1`, recommended) or ROCm 7.2.4 (`/opt/rocm-7.2.4`)
- Optional for `TP=2`: `libibverbs-dev` and the USB4 RDMA kernel driver from [donnerkeule](https://github.com/neuhaus/donnerkeule)

On Ubuntu/Debian, install the generic build dependencies with:

```bash
sudo apt install cmake ninja-build build-essential pkg-config libibverbs-dev
```

### 1. Build the HIP core

Choose the preset matching the installed ROCm toolchain:

```bash
# ROCm 10.1 (/opt/rocm/core-10.1)
cmake --preset rocm10
cmake --build --preset rocm10

# Or ROCm 7.2.4 (/opt/rocm-7.2.4)
cmake --preset rocm7
cmake --build --preset rocm7
```

For a ROCm installation at a different prefix, configure directly:

```bash
cmake -S . -B build/custom -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm
cmake --build build/custom
```

### 2. Build the Rust CLI and server

Point `SPULE_CORE_BUILD_DIR` at the C++ build directory. The binary embeds the ROCm `RUNPATH`; `LD_LIBRARY_PATH` is not needed at runtime.

```bash
SPULE_CORE_BUILD_DIR=$PWD/build/rocm10 \
  cargo build --manifest-path app/Cargo.toml --release

./app/target/release/spule inspect --hip-selftest
```

Optionally install the binary:

```bash
install -Dm755 app/target/release/spule ~/.local/bin/spule
```

### 3. Download an EXL3 checkpoint

```bash
hf download turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3 \
  --revision sc_4.12bpw \
  --local-dir /path/to/nemochonk-exl3
```

## Tests

### CPU-only C++ tests

These tests need neither ROCm nor a GPU and match the CPU CI job:

```bash
cmake -S . -B build/cpu -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSPULE_CPU_ONLY=ON
cmake --build build/cpu
ctest --test-dir build/cpu --output-on-failure
```

### Rust server tests without the core

```bash
cargo test --manifest-path app/Cargo.toml -p spule-server --locked
cargo clippy --manifest-path app/Cargo.toml \
  -p spule-server --all-targets --locked -- -D warnings
```

### Full Rust workspace with the core

```bash
SPULE_CORE_BUILD_DIR=$PWD/build/rocm10 \
  cargo test --manifest-path app/Cargo.toml
SPULE_CORE_BUILD_DIR=$PWD/build/rocm10 \
  cargo clippy --manifest-path app/Cargo.toml --all-targets -- -D warnings
```

### C++/HIP tests

```bash
ctest --preset rocm10 --output-on-failure
# Or: ctest --preset rocm7 --output-on-failure
```

### Offline installer tests

These tests use stubs and do not change the host:

```bash
bash -n install.sh tests/installer/test_install.sh
./tests/installer/test_install.sh
```

### Real-model parity

Run GPU tests and benchmarks sequentially, never concurrently. Before committing behavioral engine changes, verify real-model parity, prefix forks, and exact MTP verification:

```bash
./build/rocm10/spule_core_bench \
  --run-model /path/to/nemochonk-exl3 \
  --prompt-tokens "1,3,2048,4096,1234,5678,9012,3456,7890,2345,6789,1111,2222,3333,4444,5555" \
  --max-tokens 64 --mtp 3 --verify-mtp --test-fork
```

Every `gfx1151` kernel must compile with zero VGPR/SGPR spills and zero bytes of private scratch. Keep both ROCm presets and the Rust workspace warning-free. The release binary must resolve `libamdhip64.so` through its RPATH and pass `spule inspect --hip-selftest` without `LD_LIBRARY_PATH`.
