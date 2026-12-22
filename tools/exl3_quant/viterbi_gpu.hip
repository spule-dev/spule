// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0
//
// GPU tail-biting Viterbi for EXL3 tiles (mul1 codebook), bit-exact with TileEncoder in
// exl3_codec.cpp: the same float operations in the same order, the same tie-breaking (lowest
// predecessor, lowest end state), and the same two passes.
//
// One workgroup of 1024 threads encodes one tile at a time and walks the tile list with a stride
// of gridDim.x. Thread j owns the 64 states s = (h << (16-K)) | m, h < 2^K, m in
// [j·MP, (j+1)·MP), MP = 64 / 2^K, so the minimum over a middle m's predecessors is local to the
// thread. The minima go through LDS (2^(16-K) floats), and each thread then updates its states.
// Pass 1 needs only the best end state. Pass 2 writes each step's decisions (4 bits per middle
// for K <= 4, 8 bits otherwise) to a per-workgroup global workspace, and thread 0 traces back.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>

#include "exl3_gpu.hpp"
#include "trellis_device.hpp"

namespace spule::exl3q {
namespace {

constexpr int kThreads = 1024;
constexpr int kStatesPerThread = 65536 / kThreads;

template <int K>
struct Shape {
    static constexpr int T = 1 << K;                // predecessors of a middle
    static constexpr int M = 1 << (16 - K);         // middles
    static constexpr int MP = kStatesPerThread / T; // middles per thread
    static constexpr int DecBits = K <= 4 ? 4 : 8;  // bits per stored decision
    static constexpr size_t StepBytes = static_cast<size_t>(M) * DecBits / 8;
    static_assert(K >= 3 && K <= 6, "GPU encoder supports K = 3..6");
    static_assert(MP * T == kStatesPerThread, "state ownership");
};

__device__ __forceinline__ float cb_value(uint32_t s) { return strix_trellis::codebook_value(s, 2); }

// The codebook values of a thread's 64 states, two fp16 per register (exact: the codebook is
// fp16-rounded). pin() hides them from loop-invariant code motion, so the compiler converts them
// per use instead of holding 64 floats next to the 64 costs.
struct PackedCodebook {
    uint32_t v[kStatesPerThread / 2];
    __device__ __forceinline__ float operator[](int k) const {
        const uint32_t w = v[k >> 1];
        return __half2float(__ushort_as_half(static_cast<unsigned short>((k & 1) ? (w >> 16) : (w & 0xFFFFu))));
    }
    __device__ __forceinline__ void pin() {
#pragma unroll
        for (int q = 0; q < kStatesPerThread / 2; ++q) asm volatile("" : "+v"(v[q]));
    }
};

template <int K>
__device__ __forceinline__ void load_codebook(PackedCodebook& cb) {
    using S = Shape<K>;
    const int j = static_cast<int>(threadIdx.x);
#pragma unroll
    for (int k = 0; k < kStatesPerThread; k += 2) {
        uint32_t w = 0;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int h = (k + e) / S::MP, i = (k + e) % S::MP;
            const uint32_t s = (static_cast<uint32_t>(h) << (16 - K)) | static_cast<uint32_t>(j * S::MP + i);
            w |= static_cast<uint32_t>(__half_as_ushort(__float2half_rn(cb_value(s)))) << (16 * e);
        }
        cb.v[k >> 1] = w;
    }
}

__device__ __forceinline__ float sq_add(float base, float x, float c) {
#pragma clang fp contract(off)
    const float d = x - c;
    return base + d * d;
}

// cost[h * MP + i] is state (h << (16-K)) | (j*MP + i).
template <int K>
__device__ void viterbi_pass(const float* __restrict__ x, int fixed_mid, float (&cost)[kStatesPerThread],
                             PackedCodebook& cb, float* gmin, uint8_t* __restrict__ dec) {
    using S = Shape<K>;
    const int j = static_cast<int>(threadIdx.x);
    const float inf = __builtin_inff();
    {
        const float x0 = x[0];
#pragma unroll
        for (int h = 0; h < S::T; ++h) {
#pragma unroll
            for (int i = 0; i < S::MP; ++i) {
                const uint32_t s = (static_cast<uint32_t>(h) << (16 - K)) | static_cast<uint32_t>(j * S::MP + i);
                const bool ok = fixed_mid < 0 || static_cast<int>(s >> K) == fixed_mid;
                cost[h * S::MP + i] = ok ? sq_add(0.0f, x0, cb[h * S::MP + i]) : inf;
            }
        }
    }
    for (int p = 1; p < 256; ++p) {
        // Minimum over the predecessors of each owned middle (lowest h wins ties).
        uint32_t packed = 0;
#pragma unroll
        for (int i = 0; i < S::MP; ++i) {
            float best = cost[i];
            uint32_t bh = 0;
#pragma unroll
            for (int h = 1; h < S::T; ++h) {
                const float c = cost[h * S::MP + i];
                if (c < best) {
                    best = c;
                    bh = static_cast<uint32_t>(h);
                }
            }
            gmin[j * S::MP + i] = best;
            packed |= bh << (S::DecBits * i);
        }
        if (dec != nullptr) {
            uint8_t* row = dec + static_cast<size_t>(p) * S::StepBytes;
            constexpr int bytes = S::MP * S::DecBits / 8;
            if constexpr (bytes == 4) reinterpret_cast<uint32_t*>(row)[j] = packed;
            else if constexpr (bytes == 2) reinterpret_cast<uint16_t*>(row)[j] = static_cast<uint16_t>(packed);
            else reinterpret_cast<uint8_t*>(row)[j] = static_cast<uint8_t>(packed);
        }
        __syncthreads();
        cb.pin();
        const float xp = x[p];
#pragma unroll
        for (int h = 0; h < S::T; ++h) {
#pragma unroll
            for (int i = 0; i < S::MP; ++i) {
                const uint32_t m = static_cast<uint32_t>(j * S::MP + i);
                const uint32_t s = (static_cast<uint32_t>(h) << (16 - K)) | m;
                cost[h * S::MP + i] = sq_add(gmin[s >> K], xp, cb[h * S::MP + i]);
                // Bound the loads in flight (register pressure) to 16 states.
                if (((h * S::MP + i) & 15) == 15) __builtin_amdgcn_sched_barrier(0);
            }
        }
        __syncthreads();
    }
}

// Lowest-cost state over the block, ties to the lowest state index. Returns it in all threads.
__device__ void block_argmin(float c, uint32_t s, float* red_c, uint32_t* red_s, float& out_c, uint32_t& out_s) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        const float oc = __shfl_xor(c, off, 32);
        const uint32_t os = __shfl_xor(s, off, 32);
        if (oc < c || (oc == c && os < s)) {
            c = oc;
            s = os;
        }
    }
    if (lane == 0) {
        red_c[wave] = c;
        red_s[wave] = s;
    }
    __syncthreads();
    if (wave == 0) {
        c = red_c[lane];
        s = red_s[lane];
        for (int off = 16; off > 0; off >>= 1) {
            const float oc = __shfl_xor(c, off, 32);
            const uint32_t os = __shfl_xor(s, off, 32);
            if (oc < c || (oc == c && os < s)) {
                c = oc;
                s = os;
            }
        }
        if (lane == 0) {
            red_c[0] = c;
            red_s[0] = s;
        }
    }
    __syncthreads();
    out_c = red_c[0];
    out_s = red_s[0];
    __syncthreads();
}

template <int K>
__global__ __launch_bounds__(kThreads) void encode_tiles_kernel(const float* __restrict__ targets, int tiles,
                                                                 uint32_t* __restrict__ words, float* __restrict__ errs,
                                                                 uint8_t* __restrict__ workspace) {
    using S = Shape<K>;
    __shared__ float gmin[S::M];
    __shared__ float x[256];
    __shared__ uint16_t states[256];
    __shared__ float red_c[32];
    __shared__ uint32_t red_s[32];
    uint8_t* dec = workspace + static_cast<size_t>(blockIdx.x) * 256u * S::StepBytes;
    const int j = static_cast<int>(threadIdx.x);
    float cost[kStatesPerThread];
    PackedCodebook cb;
    load_codebook<K>(cb);

    for (int tile = static_cast<int>(blockIdx.x); tile < tiles; tile += static_cast<int>(gridDim.x)) {
        if (j < 256) x[j] = targets[static_cast<size_t>(tile) * 256u + static_cast<size_t>(j)];
        __syncthreads();

        // Pass 1: unconstrained, only the best end state is needed.
        viterbi_pass<K>(x, -1, cost, cb, gmin, nullptr);
        float bc = __builtin_inff();
        uint32_t bs = 0;
#pragma unroll
        for (int h = 0; h < S::T; ++h) {
#pragma unroll
            for (int i = 0; i < S::MP; ++i) {
                const uint32_t s = (static_cast<uint32_t>(h) << (16 - K)) | static_cast<uint32_t>(j * S::MP + i);
                const float c = cost[h * S::MP + i];
                if (c < bc || (c == bc && s < bs)) {
                    bc = c;
                    bs = s;
                }
            }
        }
        float end_c = 0.0f;
        uint32_t end_s = 0;
        block_argmin(bc, bs, red_c, red_s, end_c, end_s);
        const int fixed = static_cast<int>(end_s & static_cast<uint32_t>(S::M - 1));

        // Pass 2: start and end bound to the same middle bits; decisions to the workspace.
        viterbi_pass<K>(x, fixed, cost, cb, gmin, dec);
        if (j == fixed / S::MP) {
            const int fi = fixed - j * S::MP;
            float best = __builtin_inff();
            uint32_t bh = 0;
            // Constant indices only (a dynamic index would put cost[] in scratch memory).
#pragma unroll
            for (int i = 0; i < S::MP; ++i) {
                if (i != fi) continue;
#pragma unroll
                for (int h = 0; h < S::T; ++h) {
                    if (cost[h * S::MP + i] < best) {
                        best = cost[h * S::MP + i];
                        bh = static_cast<uint32_t>(h);
                    }
                }
            }
            red_c[0] = best;
            red_s[0] = (bh << (16 - K)) | static_cast<uint32_t>(fixed);
        }
        __syncthreads();  // also orders the workspace decisions before thread 0 reads them
        if (j == 0) {
            uint32_t st = red_s[0];
            states[255] = static_cast<uint16_t>(st);
            for (int p = 255; p > 0; --p) {
                const uint32_t m = st >> K;
                const uint8_t* row = dec + static_cast<size_t>(p) * S::StepBytes;
                uint32_t d;
                if constexpr (S::DecBits == 4) d = (row[m >> 1] >> ((m & 1u) * 4u)) & 15u;
                else d = row[m];
                st = (d << (16 - K)) | m;
                states[p - 1] = static_cast<uint16_t>(st);
            }
            errs[tile] = red_c[0];
        }
        __syncthreads();
        // Pack the bit stream: word w holds bits 32w..32w+31, bit b = bit (K-1-b%K) of state b/K.
        // jp is opaque, so the address arithmetic below is not hoisted out of the tile loop (it
        // would stay live in registers across both Viterbi passes).
        int jp = j;
        asm volatile("" : "+v"(jp));
        if (jp < 8 * K) {
            uint32_t w = 0;
            for (int q = 0; q < 32; ++q) {
                const int b = 32 * jp + q;
                const uint32_t bit = (static_cast<uint32_t>(states[b / K]) >> (K - 1 - b % K)) & 1u;
                w |= bit << (31 - q);
            }
            words[static_cast<size_t>(tile) * (8u * K) + static_cast<size_t>(jp)] = w;
        }
        __syncthreads();
    }
}

template <int K>
hipError_t resident_blocks(int& per_cu) {
    return hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu, encode_tiles_kernel<K>, kThreads, 0);
}

template <int K>
hipError_t launch(const float* targets, int tiles, uint32_t* words, float* errs, uint8_t* workspace, int blocks,
                  hipStream_t stream) {
    hipLaunchKernelGGL(encode_tiles_kernel<K>, dim3(static_cast<unsigned>(blocks)), dim3(kThreads), 0, stream,
                       targets, tiles, words, errs, workspace);
    return hipGetLastError();
}

}  // namespace

hipError_t gpu_resident_blocks(int K, int& per_cu) {
    switch (K) {
        case 3: return resident_blocks<3>(per_cu);
        case 4: return resident_blocks<4>(per_cu);
        case 5: return resident_blocks<5>(per_cu);
        case 6: return resident_blocks<6>(per_cu);
        default: return hipErrorInvalidValue;
    }
}

size_t gpu_workspace_bytes(int K, int blocks) {
    const size_t m = static_cast<size_t>(1) << (16 - K);
    const size_t bits = K <= 4 ? 4 : 8;
    return static_cast<size_t>(blocks) * 256u * m * bits / 8u;
}

hipError_t gpu_encode_tiles(int K, const float* targets, int tiles, uint32_t* words, float* errs, uint8_t* workspace,
                            int blocks, hipStream_t stream) {
    switch (K) {
        case 3: return launch<3>(targets, tiles, words, errs, workspace, blocks, stream);
        case 4: return launch<4>(targets, tiles, words, errs, workspace, blocks, stream);
        case 5: return launch<5>(targets, tiles, words, errs, workspace, blocks, stream);
        case 6: return launch<6>(targets, tiles, words, errs, workspace, blocks, stream);
        default: return hipErrorInvalidValue;
    }
}

namespace {

struct DeviceBuffers {
    float* targets = nullptr;
    uint32_t* words = nullptr;
    float* errs = nullptr;
    uint8_t* workspace = nullptr;
    ~DeviceBuffers() {
        (void)hipFree(targets);
        (void)hipFree(words);
        (void)hipFree(errs);
        (void)hipFree(workspace);
    }
};

bool check(hipError_t e, const char* what, std::string& err) {
    if (e == hipSuccess) return true;
    err = std::string(what) + ": " + hipGetErrorString(e);
    return false;
}

// Encode tiles given in position order on the GPU, in launches of bounded GPU duration (see
// kLaunchTargetMs). fixed_chunk > 0 forces that many tiles per launch (self-test only).
bool run_tiles(int K, const std::vector<float>& targets, int tiles, std::vector<uint32_t>& words,
               std::vector<float>& errs, std::string& err, int fixed_chunk = 0, GpuLaunchStats* stats = nullptr) {
    int dev = 0;
    hipDeviceProp_t prop{};
    if (!check(hipGetDevice(&dev), "hipGetDevice", err) || !check(hipGetDeviceProperties(&prop, dev), "props", err)) {
        return false;
    }
    // As many workgroups as can be resident (one 1024-thread group per WGP at 192 VGPRs), so the
    // decision workspace (blocks × 256 × StepBytes) stays as small as possible.
    int per_cu = 0;
    if (!check(gpu_resident_blocks(K, per_cu), "occupancy", err)) return false;
    const int resident = per_cu > 0 ? per_cu * prop.multiProcessorCount : prop.multiProcessorCount / 2;
    const int blocks = std::max(1, std::min(tiles, resident));
    const size_t wpt = 8u * static_cast<size_t>(K);
    DeviceBuffers d;
    if (!check(hipMalloc(&d.targets, targets.size() * sizeof(float)), "hipMalloc targets", err) ||
        !check(hipMalloc(&d.words, static_cast<size_t>(tiles) * wpt * sizeof(uint32_t)), "hipMalloc words", err) ||
        !check(hipMalloc(&d.errs, static_cast<size_t>(tiles) * sizeof(float)), "hipMalloc errs", err) ||
        !check(hipMalloc(&d.workspace, gpu_workspace_bytes(K, blocks)), "hipMalloc workspace", err) ||
        !check(hipMemcpy(d.targets, targets.data(), targets.size() * sizeof(float), hipMemcpyHostToDevice), "upload",
               err)) {
        return false;
    }
    // Launch time on the GPU (events), not wall time: a host paused by cpu-guard must not count.
    hipEvent_t ev0 = nullptr, ev1 = nullptr;
    if (!check(hipEventCreate(&ev0), "hipEventCreate", err) || !check(hipEventCreate(&ev1), "hipEventCreate", err)) {
        if (ev0) (void)hipEventDestroy(ev0);
        return false;
    }
    struct EventGuard {
        hipEvent_t a, b;
        ~EventGuard() {
            (void)hipEventDestroy(a);
            (void)hipEventDestroy(b);
        }
    } ev_guard{ev0, ev1};
    double ms_per_round = -1.0;  // unknown until the first launch (one tile per block) returns
    for (int done = 0; done < tiles;) {
        const int left = tiles - done;
        int n = 0;
        if (fixed_chunk > 0) n = std::min(fixed_chunk, left);
        else if (ms_per_round < 0.0) n = std::min(blocks, left);
        else n = gpu_tiles_per_launch(blocks, ms_per_round, kLaunchTargetMs, left);
        const int b = std::min(blocks, n);
        float ms_f = 0.0f;
        if (!check(hipEventRecord(ev0, nullptr), "hipEventRecord", err) ||
            !check(gpu_encode_tiles(K, d.targets + static_cast<size_t>(done) * 256u, n,
                                    d.words + static_cast<size_t>(done) * wpt, d.errs + done, d.workspace, b, nullptr),
                   "launch", err) ||
            !check(hipEventRecord(ev1, nullptr), "hipEventRecord", err) ||
            !check(hipEventSynchronize(ev1), "encode kernel", err) ||
            !check(hipEventElapsedTime(&ms_f, ev0, ev1), "hipEventElapsedTime", err)) {
            return false;
        }
        const double ms = static_cast<double>(ms_f);
        if (stats != nullptr) {
            ++stats->launches;
            stats->longest_ms = std::max(stats->longest_ms, ms);
        }
        if (ms > kLaunchLimitMs) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "encode launch of %d tiles took %.0f ms (limit %.0f ms); stopped", n, ms,
                          kLaunchLimitMs);
            err = buf;
            return false;
        }
        ms_per_round = ms / static_cast<double>((n + b - 1) / b);
        done += n;
    }
    words.resize(static_cast<size_t>(tiles) * wpt);
    errs.resize(static_cast<size_t>(tiles));
    return check(hipMemcpy(words.data(), d.words, words.size() * sizeof(uint32_t), hipMemcpyDeviceToHost), "download",
                 err) &&
           check(hipMemcpy(errs.data(), d.errs, errs.size() * sizeof(float), hipMemcpyDeviceToHost), "download", err);
}

}  // namespace

double encode_matrix_gpu(const Prepared& p, int K, std::vector<uint32_t>& words, std::string& err) {
    const int it = p.I / 16, nt = p.N / 16, tiles = it * nt;
    const TileMap& tm = tile_map();
    std::vector<float> targets(static_cast<size_t>(tiles) * 256u);
    for (int tile = 0; tile < tiles; ++tile) {
        const int ti = tile / nt, tn = tile % nt;
        for (int q = 0; q < 256; ++q) {
            targets[static_cast<size_t>(tile) * 256u + static_cast<size_t>(q)] =
                p.wq[static_cast<size_t>(ti * 16 + tm.r[q]) * p.N + tn * 16 + tm.c[q]];
        }
    }
    std::vector<float> errs;
    if (!run_tiles(K, targets, tiles, words, errs, err)) return -1.0;
    double tot = 0.0;
    for (float e : errs) tot += e;
    return tot / (static_cast<double>(p.I) * p.N);
}

bool gpu_self_test(int K, int tiles, std::string& report) {
    std::mt19937_64 rng(4321u + static_cast<unsigned>(K));
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<float> targets(static_cast<size_t>(tiles) * 256u);
    for (float& v : targets) v = gauss(rng);
    // Adaptive chunking first, then a fixed odd chunk size: both must give the CPU encoder's words.
    std::vector<uint32_t> gw, gw7;
    std::vector<float> ge, ge7;
    std::string err;
    GpuLaunchStats st, st7;
    if (!run_tiles(K, targets, tiles, gw, ge, err, 0, &st) || !run_tiles(K, targets, tiles, gw7, ge7, err, 7, &st7)) {
        report = err;
        return false;
    }
    TileEncoder enc(K);
    const size_t wpt = 8u * static_cast<size_t>(K);
    std::vector<uint32_t> cw(wpt);
    int mismatched = 0;
    double worst_err = 0.0;
    for (int t = 0; t < tiles; ++t) {
        const double e = enc.encode(&targets[static_cast<size_t>(t) * 256u], cw.data());
        bool same = true;
        for (size_t w = 0; w < wpt; ++w) {
            same = same && cw[w] == gw[static_cast<size_t>(t) * wpt + w] && cw[w] == gw7[static_cast<size_t>(t) * wpt + w];
        }
        if (!same) ++mismatched;
        worst_err = std::max({worst_err, std::fabs(e - static_cast<double>(ge[static_cast<size_t>(t)])),
                              std::fabs(e - static_cast<double>(ge7[static_cast<size_t>(t)]))});
    }
    char buf[224];
    std::snprintf(buf, sizeof(buf),
                  "K%d: %d/%d tiles differ from the CPU encoder, max |err diff| %.3g; %d+%d launches, longest %.1f ms",
                  K, mismatched, tiles, worst_err, st.launches, st7.launches, std::max(st.longest_ms, st7.longest_ms));
    report = buf;
    return mismatched == 0 && worst_err <= 1e-6;
}

}  // namespace spule::exl3q
