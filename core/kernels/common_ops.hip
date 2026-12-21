// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0
//
// Ported and adapted from nemochonk-gufo-extension (MIT License,
// Copyright (c) 2026 NemoChonk Gufo Extension Contributors).

#include "kernels/common_ops.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace spule::kernels {
namespace {

// Largest hidden size the float4 norm kernels serve: 4 float4 per thread up to 4096, 6 up to 6144.
constexpr int kVecNormMaxHidden = 6 * 1024;

__device__ __forceinline__ float wave32_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* s_wave) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const float w = wave32_sum(v);
    if (lane == 0) s_wave[wave] = w;
    __syncthreads();
    if (wave == 0) {
        const float x = (lane < 8) ? s_wave[lane] : 0.0f;
        const float total = wave32_sum(x);
        if (lane == 0) s_wave[0] = total;
    }
    __syncthreads();
    return s_wave[0];
}

// ---------------- Pure-HIP FP16 Linear (Wave32 Coalesced + 2x Chunked LDS) ----------------
// Multi-row path stages 512-float chunks (2x32 uint4 weight tiles) into bank-conflict-free LDS
// shared across all 4 waves while overlapping both uint4 weight loads ahead of __syncthreads(),
// halving barriers (24 -> 11 for in_dim=3072) and hiding DRAM latency behind LDS staging.
template <int TileT, int WavesPerBlock>
__launch_bounds__(WavesPerBlock * 32, 4) __global__
    void f16_linear_vec_kernel(const uint16_t* __restrict__ w_f16,
                               const float* __restrict__ x,
                               float* __restrict__ y,
                               int n_tokens,
                               int in_dim,
                               int out_dim,
                               bool add_to_y) {
    static_assert(TileT == 1 || TileT <= WavesPerBlock,
                  "LDS activation staging assumes TileT <= WavesPerBlock");
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * WavesPerBlock + wave;
    const int t0 = static_cast<int>(blockIdx.y) * TileT;
    if (t0 >= n_tokens) return;
    const bool active_row = (row < out_dim);

    const int in8 = in_dim >> 3;
    const auto* w8 = active_row
        ? reinterpret_cast<const uint4*>(w_f16 + static_cast<std::size_t>(row) * in_dim)
        : nullptr;

    float acc[TileT];
#pragma unroll
    for (int u = 0; u < TileT; ++u) {
        acc[u] = 0.0f;
    }

    if constexpr (TileT == 1) {
        if (!active_row) return;
        const auto* x4 = reinterpret_cast<const float4*>(
            x + static_cast<std::size_t>(t0) * in_dim);
        for (int i8 = lane; i8 < in8; i8 += 32) {
            const uint4 wv = w8[i8];
            __half2 wh0, wh1, wh2, wh3;
            std::memcpy(&wh0, &wv.x, 4);
            std::memcpy(&wh1, &wv.y, 4);
            std::memcpy(&wh2, &wv.z, 4);
            std::memcpy(&wh3, &wv.w, 4);
            const float2 wf0 = __half22float2(wh0);
            const float2 wf1 = __half22float2(wh1);
            const float2 wf2 = __half22float2(wh2);
            const float2 wf3 = __half22float2(wh3);
            const float4 xa = x4[i8 * 2 + 0];
            const float4 xb = x4[i8 * 2 + 1];
            float a = acc[0];
            a = fmaf(wf0.x, xa.x, a);
            a = fmaf(wf0.y, xa.y, a);
            a = fmaf(wf1.x, xa.z, a);
            a = fmaf(wf1.y, xa.w, a);
            a = fmaf(wf2.x, xb.x, a);
            a = fmaf(wf2.y, xb.y, a);
            a = fmaf(wf3.x, xb.z, a);
            a = fmaf(wf3.y, xb.w, a);
            acc[0] = a;
        }
    } else {
        // 2x chunked bank-conflict-free LDS staging (8 KiB at TileT=4 -> full occupancy).
        __shared__ float2 s_x[2][TileT][4][32];
        for (int base8 = 0; base8 < in8; base8 += 64) {
            const int i8_0 = base8 + lane;
            const int i8_1 = base8 + 32 + lane;
            const bool v0 = (i8_0 < in8);
            const bool v1 = (i8_1 < in8);

            // Issue both uint4 weight fetches BEFORE staging & barrier to hide DRAM latency.
            uint4 wv0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 wv1 = make_uint4(0u, 0u, 0u, 0u);
            if (active_row) {
                if (v0) wv0 = w8[i8_0];
                if (v1) wv1 = w8[i8_1];
            }

            if (wave < TileT) {
                const int t = t0 + wave;
                if (t < n_tokens) {
                    const auto* x4 = reinterpret_cast<const float4*>(
                        x + static_cast<std::size_t>(t) * in_dim);
                    if (v0) {
                        const float4 xa = x4[i8_0 * 2 + 0];
                        const float4 xb = x4[i8_0 * 2 + 1];
                        s_x[0][wave][0][lane] = make_float2(xa.x, xa.y);
                        s_x[0][wave][1][lane] = make_float2(xa.z, xa.w);
                        s_x[0][wave][2][lane] = make_float2(xb.x, xb.y);
                        s_x[0][wave][3][lane] = make_float2(xb.z, xb.w);
                    }
                    if (v1) {
                        const float4 xa = x4[i8_1 * 2 + 0];
                        const float4 xb = x4[i8_1 * 2 + 1];
                        s_x[1][wave][0][lane] = make_float2(xa.x, xa.y);
                        s_x[1][wave][1][lane] = make_float2(xa.z, xa.w);
                        s_x[1][wave][2][lane] = make_float2(xb.x, xb.y);
                        s_x[1][wave][3][lane] = make_float2(xb.z, xb.w);
                    }
                }
            }
            __syncthreads();

            if (active_row) {
                auto accum_chunk = [&](int ci, const uint4& wv) {
                    __half2 wh0, wh1, wh2, wh3;
                    std::memcpy(&wh0, &wv.x, 4);
                    std::memcpy(&wh1, &wv.y, 4);
                    std::memcpy(&wh2, &wv.z, 4);
                    std::memcpy(&wh3, &wv.w, 4);
                    const float2 wf0 = __half22float2(wh0);
                    const float2 wf1 = __half22float2(wh1);
                    const float2 wf2 = __half22float2(wh2);
                    const float2 wf3 = __half22float2(wh3);
#pragma unroll
                    for (int u = 0; u < TileT; ++u) {
                        if (t0 + u < n_tokens) {
                            const float2 x0 = s_x[ci][u][0][lane];
                            const float2 x1 = s_x[ci][u][1][lane];
                            const float2 x2 = s_x[ci][u][2][lane];
                            const float2 x3 = s_x[ci][u][3][lane];
                            float a = acc[u];
                            a = fmaf(wf0.x, x0.x, a);
                            a = fmaf(wf0.y, x0.y, a);
                            a = fmaf(wf1.x, x1.x, a);
                            a = fmaf(wf1.y, x1.y, a);
                            a = fmaf(wf2.x, x2.x, a);
                            a = fmaf(wf2.y, x2.y, a);
                            a = fmaf(wf3.x, x3.x, a);
                            a = fmaf(wf3.y, x3.y, a);
                            acc[u] = a;
                        }
                    }
                };
                if (v0) accum_chunk(0, wv0);
                if (v1) accum_chunk(1, wv1);
            }
            if (base8 + 64 < in8) {
                __syncthreads();
            }
        }
    }

    if (!active_row) return;
#pragma unroll
    for (int u = 0; u < TileT; ++u) {
        const float sum = wave32_sum(acc[u]);
        const int t = t0 + u;
        if (lane == 0 && t < n_tokens) {
            float* dst = y + static_cast<std::size_t>(t) * out_dim + row;
            *dst = add_to_y ? (*dst + sum) : sum;
        }
    }
}

// Block-cooperative (4 waves per output row) FP16 linear for narrow out_dim (<= 160),
// saturating all 40 CUs on gfx1151 without atomics. Supports single or dual split outputs.
template <int TileT, bool DualOut>
__launch_bounds__(128, 4) __global__
    void f16_linear_row_coop_kernel(const uint16_t* __restrict__ w_f16,
                                    const float* __restrict__ x,
                                    float* __restrict__ y_a,
                                    float* __restrict__ y_b,
                                    int n_tokens,
                                    int in_dim,
                                    int out_a,
                                    int out_b,
                                    bool add_to_y) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x);
    const int t0 = static_cast<int>(blockIdx.y) * TileT;
    const int total_out = DualOut ? (out_a + out_b) : out_a;
    if (row >= total_out || t0 >= n_tokens) return;

    const int in8 = in_dim >> 3;
    const auto* w8 = reinterpret_cast<const uint4*>(
        w_f16 + static_cast<std::size_t>(row) * in_dim);

    float acc[TileT];
#pragma unroll
    for (int u = 0; u < TileT; ++u) {
        acc[u] = 0.0f;
    }

    for (int i8 = tid; i8 < in8; i8 += 128) {
        const uint4 wv = w8[i8];
        __half2 wh0, wh1, wh2, wh3;
        std::memcpy(&wh0, &wv.x, 4);
        std::memcpy(&wh1, &wv.y, 4);
        std::memcpy(&wh2, &wv.z, 4);
        std::memcpy(&wh3, &wv.w, 4);
        const float2 wf0 = __half22float2(wh0);
        const float2 wf1 = __half22float2(wh1);
        const float2 wf2 = __half22float2(wh2);
        const float2 wf3 = __half22float2(wh3);

#pragma unroll
        for (int u = 0; u < TileT; ++u) {
            const int t = t0 + u;
            if (t < n_tokens) {
                const auto* x4 = reinterpret_cast<const float4*>(
                    x + static_cast<std::size_t>(t) * in_dim);
                const float4 xa = x4[i8 * 2 + 0];
                const float4 xb = x4[i8 * 2 + 1];
                float a = acc[u];
                a = fmaf(wf0.x, xa.x, a);
                a = fmaf(wf0.y, xa.y, a);
                a = fmaf(wf1.x, xa.z, a);
                a = fmaf(wf1.y, xa.w, a);
                a = fmaf(wf2.x, xb.x, a);
                a = fmaf(wf2.y, xb.y, a);
                a = fmaf(wf3.x, xb.z, a);
                a = fmaf(wf3.y, xb.w, a);
                acc[u] = a;
            }
        }
    }

    __shared__ float s_red[TileT][4];
#pragma unroll
    for (int u = 0; u < TileT; ++u) {
        const float wsum = wave32_sum(acc[u]);
        if (lane == 0) s_red[u][wave] = wsum;
    }
    __syncthreads();

    if (tid < TileT) {
        const int t = t0 + tid;
        if (t < n_tokens) {
            const float sum = s_red[tid][0] + s_red[tid][1] + s_red[tid][2] + s_red[tid][3];
            if constexpr (DualOut) {
                if (row < out_a) {
                    y_a[static_cast<std::size_t>(t) * out_a + row] = sum;
                } else {
                    y_b[static_cast<std::size_t>(t) * out_b + (row - out_a)] = sum;
                }
            } else {
                float* dst = y_a + static_cast<std::size_t>(t) * out_a + row;
                *dst = add_to_y ? (*dst + sum) : sum;
            }
        }
    }
}

__global__ void f16_linear_scalar_kernel(const uint16_t* __restrict__ w_f16,
                                         const float* __restrict__ x,
                                         float* __restrict__ y,
                                         int n_tokens,
                                         int in_dim,
                                         int out_dim,
                                         bool add_to_y) {
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave;
    const int t = static_cast<int>(blockIdx.y);
    if (row >= out_dim || t >= n_tokens) return;

    const auto* w_row = reinterpret_cast<const __half*>(
        w_f16 + static_cast<std::size_t>(row) * in_dim);
    const float* x_row = x + static_cast<std::size_t>(t) * in_dim;

    float acc = 0.0f;
    for (int k = lane; k < in_dim; k += 32) {
        acc = fmaf(__half2float(w_row[k]), x_row[k], acc);
    }
    const float sum = wave32_sum(acc);
    if (lane == 0) {
        float* dst = y + static_cast<std::size_t>(t) * out_dim + row;
        *dst = add_to_y ? (*dst + sum) : sum;
    }
}

using LinF16x16 = __attribute__((ext_vector_type(16))) _Float16;
using LinFloatx8 = __attribute__((ext_vector_type(8))) float;
using LinFrag = __attribute__((ext_vector_type(8), aligned(16))) std::uint32_t;

__device__ __forceinline__ LinFloatx8 lin_wmma_f16(LinFrag a, LinFrag b, LinFloatx8 c) {
#if defined(__HIP_DEVICE_COMPILE__) &&                                         \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) ||   \
     defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) ||   \
     defined(__gfx1152__) || defined(__gfx1153__))
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
        __builtin_bit_cast(LinF16x16, a), __builtin_bit_cast(LinF16x16, b), c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

bool is_rdna3_common_device() {
    static const bool cached = []() {
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess) return false;
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) return false;
        return std::strncmp(prop.gcnArchName, "gfx11", 5) == 0;
    }();
    return cached;
}

template <bool DualOut, int BM, int BN, int BK>
__launch_bounds__(2 * (BN / 32) * 32) __global__
    void f16_linear_wmma_kernel(const uint16_t* __restrict__ w_f16,
                                const float* __restrict__ x,
                                float* __restrict__ y_a,
                                float* __restrict__ y_b,
                                int n_tokens,
                                int in_dim,
                                int out_a,
                                int out_b,
                                bool add_to_y) {
    static_assert((BM == 64 && BN == 64 && BK == 32) || (BM == 32 && BN == 64 && BK == 64) ||
                      (BM == 32 && BN == 128 && BK == 64) || (BM == 64 && BN == 128 && BK == 64),
                  "unsupported f16_linear_wmma tile");
    constexpr int WM = BM / 2;                 // 16 or 32
    constexpr int WN = 32;
    constexpr int WAVES_M = 2;
    constexpr int WAVES_N = BN / WN;           // 2 or 4
    constexpr int THREADS = WAVES_M * WAVES_N * 32;  // 128 or 256
    constexpr int MT = WM / 16;                // 1 or 2
    constexpr int KT = BK / 16;                // 2 or 4
    constexpr int STRIDE = BK + 8;             // 40 or 72 halves (16 B aligned)
    constexpr int A_PER_T = (BM * (BK / 4)) / THREADS;  // 2 or 4
    constexpr int B_PER_T = (BN * (BK / 8)) / THREADS;  // 2 or 4
    constexpr int A_SHIFT = (BK == 64) ? 4 : 3;
    constexpr int A_MASK = (BK / 4) - 1;
    constexpr int B_SHIFT = (BK == 64) ? 3 : 2;
    constexpr int B_MASK = (BK / 8) - 1;
    constexpr int K_SHIFT = (BK == 64) ? 6 : 5;

    __shared__ alignas(16) _Float16 sA[BM][STRIDE];
    __shared__ alignas(16) _Float16 sB[BN][STRIDE];

    const int total_out = DualOut ? (out_a + out_b) : out_a;
    const int m0 = static_cast<int>(blockIdx.y) * BM;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wave_m = wave / WAVES_N;  // 0..1
    const int wave_n = wave % WAVES_N;  // 0..1 or 0..3
    const int l16 = lane & 15;
    const int half = lane >> 4;

    LinFloatx8 acc[MT][2] = {};
    float4 a_raw[A_PER_T];
    uint4 b_raw[B_PER_T];

    auto fetch = [&](int k0) {
#pragma unroll
        for (int i = 0; i < A_PER_T; ++i) {
            const int idx = tid + i * THREADS;
            const int r = idx >> A_SHIFT;
            const int c4 = (idx & A_MASK) << 2;
            const int t = m0 + r;
            a_raw[i] = (t < n_tokens)
                           ? *reinterpret_cast<const float4*>(
                                 x + static_cast<std::size_t>(t) * in_dim + k0 + c4)
                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int i = 0; i < B_PER_T; ++i) {
            const int idx = tid + i * THREADS;
            const int r = idx >> B_SHIFT;
            const int c8 = (idx & B_MASK) << 3;
            const int col = n0 + r;
            b_raw[i] = (col < total_out)
                           ? *reinterpret_cast<const uint4*>(
                                 w_f16 + static_cast<std::size_t>(col) * in_dim + k0 + c8)
                           : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto store = [&]() {
#pragma unroll
        for (int i = 0; i < A_PER_T; ++i) {
            const int idx = tid + i * THREADS;
            const int r = idx >> A_SHIFT;
            const int c4 = (idx & A_MASK) << 2;
            const float4 xv = a_raw[i];
            const _Float16 h4[4] = {static_cast<_Float16>(xv.x), static_cast<_Float16>(xv.y),
                                    static_cast<_Float16>(xv.z), static_cast<_Float16>(xv.w)};
            uint2 pk;
            std::memcpy(&pk, h4, 8);
            *reinterpret_cast<uint2*>(&sA[r][c4]) = pk;
        }
#pragma unroll
        for (int i = 0; i < B_PER_T; ++i) {
            const int idx = tid + i * THREADS;
            const int r = idx >> B_SHIFT;
            const int c8 = (idx & B_MASK) << 3;
            *reinterpret_cast<uint4*>(&sB[r][c8]) = b_raw[i];
        }
    };

    const int stages = in_dim >> K_SHIFT;
    if (stages > 0) fetch(0);
    for (int s = 0; s < stages; ++s) {
        store();
        __syncthreads();
        if (s + 1 < stages) fetch((s + 1) << K_SHIFT);

#pragma unroll 1
        for (int kk = 0; kk < KT; ++kk) {
            const LinFrag b0 = *reinterpret_cast<const LinFrag*>(&sB[wave_n * 32 + l16][kk * 16]);
            const LinFrag b1 =
                *reinterpret_cast<const LinFrag*>(&sB[wave_n * 32 + 16 + l16][kk * 16]);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const LinFrag a =
                    *reinterpret_cast<const LinFrag*>(&sA[wave_m * WM + mt * 16 + l16][kk * 16]);
                acc[mt][0] = lin_wmma_f16(a, b0, acc[mt][0]);
                acc[mt][1] = lin_wmma_f16(a, b1, acc[mt][1]);
            }
        }
        if (s + 1 < stages) __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col = n0 + wave_n * 32 + nt * 16 + l16;
            if (col < total_out) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int t = m0 + wave_m * WM + mt * 16 + 2 * r + half;
                    if (t < n_tokens) {
                        const float val = acc[mt][nt][r];
                        if constexpr (DualOut) {
                            if (col < out_a) {
                                y_a[static_cast<std::size_t>(t) * out_a + col] = val;
                            } else {
                                y_b[static_cast<std::size_t>(t) * out_b + (col - out_a)] = val;
                            }
                        } else {
                            float* dst = y_a + static_cast<std::size_t>(t) * out_a + col;
                            *dst = add_to_y ? (*dst + val) : val;
                        }
                    }
                }
            }
        }
    }
}

// ---------------- 3-Stream Hyper-Connections & Norms ----------------

__device__ __forceinline__ std::uint32_t f32_to_bf16_rne(float f) {
    std::uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (u >> 16) | 0x0040u;
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return u >> 16;
}

__device__ __forceinline__ uint2 f32x4_to_bf16x4(float4 v) {
    return make_uint2(f32_to_bf16_rne(v.x) | (f32_to_bf16_rne(v.y) << 16),
                      f32_to_bf16_rne(v.z) | (f32_to_bf16_rne(v.w) << 16));
}

__device__ __forceinline__ float4 bf16x4_to_f32x4(uint2 p) {
    return make_float4(__uint_as_float((p.x & 0xFFFFu) << 16),
                       __uint_as_float(p.x & 0xFFFF0000u),
                       __uint_as_float((p.y & 0xFFFFu) << 16),
                       __uint_as_float(p.y & 0xFFFF0000u));
}

__global__ void hc_init_streams_bf16_kernel(const float* __restrict__ x,
                                            std::uint16_t* __restrict__ streams_bf16,
                                            int n_tokens,
                                            int d) {
    const int t = static_cast<int>(blockIdx.x);
    const int i4 = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
    const int d4 = d >> 2;
    if (t >= n_tokens || i4 >= d4) return;
    const auto* src4 = reinterpret_cast<const float4*>(x + static_cast<std::size_t>(t) * d);
    const uint2 b = f32x4_to_bf16x4(src4[i4]);
    std::uint16_t* st = streams_bf16 + static_cast<std::size_t>(t) * 3 * d;
    reinterpret_cast<uint2*>(st)[i4] = b;
    reinterpret_cast<uint2*>(st + d)[i4] = b;
    reinterpret_cast<uint2*>(st + 2 * d)[i4] = b;
}

__global__ void hc_init_streams_kernel(const float* __restrict__ x,
                                       float* __restrict__ streams,
                                       int n_tokens,
                                       int d) {
    const int t = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= n_tokens || i >= d) return;
    const float v = x[static_cast<std::size_t>(t) * d + i];
    float* st = streams + static_cast<std::size_t>(t) * 3 * d;
    st[0 * d + i] = v;
    st[1 * d + i] = v;
    st[2 * d + i] = v;
}

// kVec float4 per thread: 4 up to D=4096, 6 up to D=6144 (NemoChonk-Flash D=5632).
template <int kVec = 4>
__global__ void hc_read_rmsnorm_kernel(const float* __restrict__ streams,
                                       const float* __restrict__ hc_w,
                                       const float* __restrict__ norm_w,
                                       float* __restrict__ out,
                                       int n_tokens,
                                       int d,
                                       float eps) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tokens) return;

    const float w0 = hc_w[0];
    const float w1 = hc_w[1];
    const float w2 = hc_w[2];
    const float* st = streams + static_cast<std::size_t>(t) * 3 * d;
    float* dst = out + static_cast<std::size_t>(t) * d;

    const bool aligned =
        (reinterpret_cast<std::uintptr_t>(st) & 15) == 0 &&
        (reinterpret_cast<std::uintptr_t>(norm_w) & 15) == 0 &&
        (reinterpret_cast<std::uintptr_t>(dst) & 15) == 0;
    if (aligned && (d & 3) == 0 && d <= kVec * 1024) {
        const int d4 = d >> 2;
        const auto* s0 = reinterpret_cast<const float4*>(st);
        const auto* s1 = reinterpret_cast<const float4*>(st + d);
        const auto* s2 = reinterpret_cast<const float4*>(st + 2 * d);
        const auto* nw = reinterpret_cast<const float4*>(norm_w);
        auto* dst4 = reinterpret_cast<float4*>(dst);

        float4 vals[kVec];
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
            const int i = static_cast<int>(threadIdx.x) + k * 256;
            if (i < d4) {
                const float4 a = s0[i];
                const float4 b = s1[i];
                const float4 c = s2[i];
                float4 v;
                v.x = fmaf(w2, c.x, fmaf(w1, b.x, w0 * a.x));
                v.y = fmaf(w2, c.y, fmaf(w1, b.y, w0 * a.y));
                v.z = fmaf(w2, c.z, fmaf(w1, b.z, w0 * a.z));
                v.w = fmaf(w2, c.w, fmaf(w1, b.w, w0 * a.w));
                vals[k] = v;
                ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
            }
        }
        __shared__ float s_wave[8];
        const float total = block_sum_256(ss, s_wave);
        const float inv_rms = rsqrtf(total / static_cast<float>(d) + eps);
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
            const int i = static_cast<int>(threadIdx.x) + k * 256;
            if (i < d4) {
                const float4 v = vals[k];
                const float4 w = nw[i];
                dst4[i] = make_float4(v.x * inv_rms * w.x,
                                      v.y * inv_rms * w.y,
                                      v.z * inv_rms * w.z,
                                      v.w * inv_rms * w.w);
            }
        }
        return;
    }

    float ss = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < d; i += static_cast<int>(blockDim.x)) {
        const float v = fmaf(w2, st[2 * d + i], fmaf(w1, st[d + i], w0 * st[i]));
        dst[i] = v;
        ss = fmaf(v, v, ss);
    }
    __shared__ float s_wave[8];
    const float total = block_sum_256(ss, s_wave);
    const float inv_rms = rsqrtf(total / static_cast<float>(d) + eps);
    for (int i = static_cast<int>(threadIdx.x); i < d; i += static_cast<int>(blockDim.x)) {
        dst[i] = dst[i] * inv_rms * norm_w[i];
    }
}

template <bool StreamsBf16, int kVec = 4>
__global__ void hc_read_rmsnorm_vec4_kernel(const void* __restrict__ streams_raw,
                                            const float* __restrict__ hc_w,
                                            const float* __restrict__ norm_w,
                                            float* __restrict__ out,
                                            int n_tokens,
                                            int d,
                                            float eps) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tokens) return;
    const float w0 = hc_w[0], w1 = hc_w[1], w2 = hc_w[2];
    const int d4 = d >> 2;
    const auto* nw = reinterpret_cast<const float4*>(norm_w);
    auto* dst4 = reinterpret_cast<float4*>(out + static_cast<std::size_t>(t) * d);

    float4 vals[kVec];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
        const int i = static_cast<int>(threadIdx.x) + k * 256;
        if (i < d4) {
            float4 a, b, c;
            if constexpr (StreamsBf16) {
                const auto* st = static_cast<const std::uint16_t*>(streams_raw) +
                                 static_cast<std::size_t>(t) * 3 * d;
                a = bf16x4_to_f32x4(reinterpret_cast<const uint2*>(st)[i]);
                b = bf16x4_to_f32x4(reinterpret_cast<const uint2*>(st + d)[i]);
                c = bf16x4_to_f32x4(reinterpret_cast<const uint2*>(st + 2 * d)[i]);
            } else {
                const auto* st =
                    static_cast<const float*>(streams_raw) + static_cast<std::size_t>(t) * 3 * d;
                a = reinterpret_cast<const float4*>(st)[i];
                b = reinterpret_cast<const float4*>(st + d)[i];
                c = reinterpret_cast<const float4*>(st + 2 * d)[i];
            }
            float4 v;
            v.x = fmaf(w2, c.x, fmaf(w1, b.x, w0 * a.x));
            v.y = fmaf(w2, c.y, fmaf(w1, b.y, w0 * a.y));
            v.z = fmaf(w2, c.z, fmaf(w1, b.z, w0 * a.z));
            v.w = fmaf(w2, c.w, fmaf(w1, b.w, w0 * a.w));
            vals[k] = v;
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
    }
    __shared__ float s_wave[8];
    const float inv_rms = rsqrtf(block_sum_256(ss, s_wave) / static_cast<float>(d) + eps);
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
        const int i = static_cast<int>(threadIdx.x) + k * 256;
        if (i < d4) {
            const float4 v = vals[k];
            const float4 w = nw[i];
            dst4[i] = make_float4(v.x * inv_rms * w.x,
                                  v.y * inv_rms * w.y,
                                  v.z * inv_rms * w.z,
                                  v.w * inv_rms * w.w);
        }
    }
}

template <bool StreamsBf16, int kVec = 4>
__global__ void hc_read_rmsnorm_pair_kernel(const void* __restrict__ streams_raw,
                                            const float* __restrict__ hc_w_a,
                                            const float* __restrict__ norm_w_a,
                                            float* __restrict__ out_a,
                                            const float* __restrict__ hc_w_b,
                                            const float* __restrict__ norm_w_b,
                                            float* __restrict__ out_b,
                                            int n_tokens,
                                            int d,
                                            float eps) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tokens) return;

    const float wa0 = hc_w_a[0], wa1 = hc_w_a[1], wa2 = hc_w_a[2];
    const float wb0 = hc_w_b[0], wb1 = hc_w_b[1], wb2 = hc_w_b[2];
    const int d4 = d >> 2;
    const auto* nwa = reinterpret_cast<const float4*>(norm_w_a);
    const auto* nwb = reinterpret_cast<const float4*>(norm_w_b);
    auto* dsta = reinterpret_cast<float4*>(out_a + static_cast<std::size_t>(t) * d);
    auto* dstb = reinterpret_cast<float4*>(out_b + static_cast<std::size_t>(t) * d);

    float4 va[kVec];
    float4 vb[kVec];
    float ssa = 0.0f;
    float ssb = 0.0f;
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
        const int i = static_cast<int>(threadIdx.x) + k * 256;
        if (i < d4) {
            float4 x0, x1, x2;
            if constexpr (StreamsBf16) {
                const auto* st = static_cast<const std::uint16_t*>(streams_raw) +
                                 static_cast<std::size_t>(t) * 3 * d;
                x0 = bf16x4_to_f32x4(reinterpret_cast<const uint2*>(st)[i]);
                x1 = bf16x4_to_f32x4(reinterpret_cast<const uint2*>(st + d)[i]);
                x2 = bf16x4_to_f32x4(reinterpret_cast<const uint2*>(st + 2 * d)[i]);
            } else {
                const auto* st =
                    static_cast<const float*>(streams_raw) + static_cast<std::size_t>(t) * 3 * d;
                x0 = reinterpret_cast<const float4*>(st)[i];
                x1 = reinterpret_cast<const float4*>(st + d)[i];
                x2 = reinterpret_cast<const float4*>(st + 2 * d)[i];
            }
            float4 a;
            a.x = fmaf(wa2, x2.x, fmaf(wa1, x1.x, wa0 * x0.x));
            a.y = fmaf(wa2, x2.y, fmaf(wa1, x1.y, wa0 * x0.y));
            a.z = fmaf(wa2, x2.z, fmaf(wa1, x1.z, wa0 * x0.z));
            a.w = fmaf(wa2, x2.w, fmaf(wa1, x1.w, wa0 * x0.w));
            float4 b;
            b.x = fmaf(wb2, x2.x, fmaf(wb1, x1.x, wb0 * x0.x));
            b.y = fmaf(wb2, x2.y, fmaf(wb1, x1.y, wb0 * x0.y));
            b.z = fmaf(wb2, x2.z, fmaf(wb1, x1.z, wb0 * x0.z));
            b.w = fmaf(wb2, x2.w, fmaf(wb1, x1.w, wb0 * x0.w));
            va[k] = a;
            vb[k] = b;
            ssa = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, ssa))));
            ssb = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, ssb))));
        }
    }
    __shared__ float s_wave_a[8];
    __shared__ float s_wave_b[8];
    const float inv_a = rsqrtf(block_sum_256(ssa, s_wave_a) / static_cast<float>(d) + eps);
    const float inv_b = rsqrtf(block_sum_256(ssb, s_wave_b) / static_cast<float>(d) + eps);
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
        const int i = static_cast<int>(threadIdx.x) + k * 256;
        if (i < d4) {
            const float4 a = va[k];
            const float4 b = vb[k];
            const float4 wa = nwa[i];
            const float4 wb = nwb[i];
            dsta[i] = make_float4(a.x * inv_a * wa.x,
                                  a.y * inv_a * wa.y,
                                  a.z * inv_a * wa.z,
                                  a.w * inv_a * wa.w);
            dstb[i] = make_float4(b.x * inv_b * wb.x,
                                  b.y * inv_b * wb.y,
                                  b.z * inv_b * wb.z,
                                  b.w * inv_b * wb.w);
        }
    }
}

__global__ void hc_write_vec4_kernel(float* __restrict__ streams,
                                     const float* __restrict__ mix,
                                     const float* __restrict__ hc_w,
                                     const float* __restrict__ update,
                                     int n_tokens,
                                     int d) {
    const int t = static_cast<int>(blockIdx.y);
    const int i4 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int d4 = d >> 2;
    if (t >= n_tokens || i4 >= d4) return;

    float* st = streams + static_cast<std::size_t>(t) * 3 * d;
    auto* st0 = reinterpret_cast<float4*>(st);
    auto* st1 = reinterpret_cast<float4*>(st + d);
    auto* st2 = reinterpret_cast<float4*>(st + 2 * d);
    const auto* upd =
        reinterpret_cast<const float4*>(update + static_cast<std::size_t>(t) * d);

    const float4 s0 = st0[i4];
    const float4 s1 = st1[i4];
    const float4 s2 = st2[i4];
    const float4 u = upd[i4];

    const float m00 = mix[0], m01 = mix[1], m02 = mix[2];
    const float m10 = mix[3], m11 = mix[4], m12 = mix[5];
    const float m20 = mix[6], m21 = mix[7], m22 = mix[8];
    const float w0 = hc_w[0], w1 = hc_w[1], w2 = hc_w[2];

    st0[i4] = make_float4(
        fmaf(w0, u.x, fmaf(m02, s2.x, fmaf(m01, s1.x, m00 * s0.x))),
        fmaf(w0, u.y, fmaf(m02, s2.y, fmaf(m01, s1.y, m00 * s0.y))),
        fmaf(w0, u.z, fmaf(m02, s2.z, fmaf(m01, s1.z, m00 * s0.z))),
        fmaf(w0, u.w, fmaf(m02, s2.w, fmaf(m01, s1.w, m00 * s0.w))));
    st1[i4] = make_float4(
        fmaf(w1, u.x, fmaf(m12, s2.x, fmaf(m11, s1.x, m10 * s0.x))),
        fmaf(w1, u.y, fmaf(m12, s2.y, fmaf(m11, s1.y, m10 * s0.y))),
        fmaf(w1, u.z, fmaf(m12, s2.z, fmaf(m11, s1.z, m10 * s0.z))),
        fmaf(w1, u.w, fmaf(m12, s2.w, fmaf(m11, s1.w, m10 * s0.w))));
    st2[i4] = make_float4(
        fmaf(w2, u.x, fmaf(m22, s2.x, fmaf(m21, s1.x, m20 * s0.x))),
        fmaf(w2, u.y, fmaf(m22, s2.y, fmaf(m21, s1.y, m20 * s0.y))),
        fmaf(w2, u.z, fmaf(m22, s2.z, fmaf(m21, s1.z, m20 * s0.z))),
        fmaf(w2, u.w, fmaf(m22, s2.w, fmaf(m21, s1.w, m20 * s0.w))));
}

__global__ void hc_write_kernel(float* __restrict__ streams,
                                const float* __restrict__ mix,
                                const float* __restrict__ hc_w,
                                const float* __restrict__ update,
                                int n_tokens,
                                int d) {
    const int t = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= n_tokens || i >= d) return;

    float* st = streams + static_cast<std::size_t>(t) * 3 * d;
    const float s0 = st[0 * d + i];
    const float s1 = st[1 * d + i];
    const float s2 = st[2 * d + i];
    const float u = update[static_cast<std::size_t>(t) * d + i];

    const float m00 = mix[0], m01 = mix[1], m02 = mix[2];
    const float m10 = mix[3], m11 = mix[4], m12 = mix[5];
    const float m20 = mix[6], m21 = mix[7], m22 = mix[8];
    const float w0 = hc_w[0], w1 = hc_w[1], w2 = hc_w[2];

    st[0 * d + i] = m00 * s0 + m01 * s1 + m02 * s2 + w0 * u;
    st[1 * d + i] = m10 * s0 + m11 * s1 + m12 * s2 + w1 * u;
    st[2 * d + i] = m20 * s0 + m21 * s1 + m22 * s2 + w2 * u;
}

template <bool StreamsBf16, int kVec = 4>
__global__ void hc_write_read_rmsnorm_kernel(void* __restrict__ streams_raw,
                                             const float* __restrict__ mix,
                                             const float* __restrict__ hc_write_w,
                                             const float* __restrict__ update,
                                             const float* __restrict__ hc_read_w,
                                             const float* __restrict__ norm_w,
                                             float* __restrict__ out,
                                             int n_tokens,
                                             int d,
                                             float eps) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tokens) return;

    const float m00 = mix[0], m01 = mix[1], m02 = mix[2];
    const float m10 = mix[3], m11 = mix[4], m12 = mix[5];
    const float m20 = mix[6], m21 = mix[7], m22 = mix[8];
    const float w0 = hc_write_w[0], w1 = hc_write_w[1], w2 = hc_write_w[2];
    const float r0 = hc_read_w[0], r1 = hc_read_w[1], r2 = hc_read_w[2];

    const int d4 = d >> 2;
    const auto* upd =
        reinterpret_cast<const float4*>(update + static_cast<std::size_t>(t) * d);
    const auto* nw = reinterpret_cast<const float4*>(norm_w);
    auto* dst4 = reinterpret_cast<float4*>(out + static_cast<std::size_t>(t) * d);

    float4 vals[kVec];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
        const int i = static_cast<int>(threadIdx.x) + k * 256;
        if (i < d4) {
            float4 s0, s1, s2;
            if constexpr (StreamsBf16) {
                auto* st =
                    static_cast<std::uint16_t*>(streams_raw) + static_cast<std::size_t>(t) * 3 * d;
                s0 = bf16x4_to_f32x4(reinterpret_cast<const uint2*>(st)[i]);
                s1 = bf16x4_to_f32x4(reinterpret_cast<const uint2*>(st + d)[i]);
                s2 = bf16x4_to_f32x4(reinterpret_cast<const uint2*>(st + 2 * d)[i]);
            } else {
                auto* st = static_cast<float*>(streams_raw) + static_cast<std::size_t>(t) * 3 * d;
                s0 = reinterpret_cast<const float4*>(st)[i];
                s1 = reinterpret_cast<const float4*>(st + d)[i];
                s2 = reinterpret_cast<const float4*>(st + 2 * d)[i];
            }
            const float4 u = upd[i];
            const float4 n0 = make_float4(
                fmaf(w0, u.x, fmaf(m02, s2.x, fmaf(m01, s1.x, m00 * s0.x))),
                fmaf(w0, u.y, fmaf(m02, s2.y, fmaf(m01, s1.y, m00 * s0.y))),
                fmaf(w0, u.z, fmaf(m02, s2.z, fmaf(m01, s1.z, m00 * s0.z))),
                fmaf(w0, u.w, fmaf(m02, s2.w, fmaf(m01, s1.w, m00 * s0.w))));
            const float4 n1 = make_float4(
                fmaf(w1, u.x, fmaf(m12, s2.x, fmaf(m11, s1.x, m10 * s0.x))),
                fmaf(w1, u.y, fmaf(m12, s2.y, fmaf(m11, s1.y, m10 * s0.y))),
                fmaf(w1, u.z, fmaf(m12, s2.z, fmaf(m11, s1.z, m10 * s0.z))),
                fmaf(w1, u.w, fmaf(m12, s2.w, fmaf(m11, s1.w, m10 * s0.w))));
            const float4 n2 = make_float4(
                fmaf(w2, u.x, fmaf(m22, s2.x, fmaf(m21, s1.x, m20 * s0.x))),
                fmaf(w2, u.y, fmaf(m22, s2.y, fmaf(m21, s1.y, m20 * s0.y))),
                fmaf(w2, u.z, fmaf(m22, s2.z, fmaf(m21, s1.z, m20 * s0.z))),
                fmaf(w2, u.w, fmaf(m22, s2.w, fmaf(m21, s1.w, m20 * s0.w))));
            if constexpr (StreamsBf16) {
                auto* st =
                    static_cast<std::uint16_t*>(streams_raw) + static_cast<std::size_t>(t) * 3 * d;
                reinterpret_cast<uint2*>(st)[i] = f32x4_to_bf16x4(n0);
                reinterpret_cast<uint2*>(st + d)[i] = f32x4_to_bf16x4(n1);
                reinterpret_cast<uint2*>(st + 2 * d)[i] = f32x4_to_bf16x4(n2);
            } else {
                auto* st = static_cast<float*>(streams_raw) + static_cast<std::size_t>(t) * 3 * d;
                reinterpret_cast<float4*>(st)[i] = n0;
                reinterpret_cast<float4*>(st + d)[i] = n1;
                reinterpret_cast<float4*>(st + 2 * d)[i] = n2;
            }
            float4 v;
            v.x = fmaf(r2, n2.x, fmaf(r1, n1.x, r0 * n0.x));
            v.y = fmaf(r2, n2.y, fmaf(r1, n1.y, r0 * n0.y));
            v.z = fmaf(r2, n2.z, fmaf(r1, n1.z, r0 * n0.z));
            v.w = fmaf(r2, n2.w, fmaf(r1, n1.w, r0 * n0.w));
            vals[k] = v;
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
    }
    __shared__ float s_wave[8];
    const float inv_rms = rsqrtf(block_sum_256(ss, s_wave) / static_cast<float>(d) + eps);
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
        const int i = static_cast<int>(threadIdx.x) + k * 256;
        if (i < d4) {
            const float4 v = vals[k];
            const float4 w = nw[i];
            dst4[i] = make_float4(v.x * inv_rms * w.x,
                                  v.y * inv_rms * w.y,
                                  v.z * inv_rms * w.z,
                                  v.w * inv_rms * w.w);
        }
    }
}

template <bool StreamsBf16, int kVec = 4>
__global__ void hc_write_read_rmsnorm_pair_kernel(
    void* __restrict__ streams_raw,
    const float* __restrict__ mix,
    const float* __restrict__ hc_write_w,
    const float* __restrict__ update,
    const float* __restrict__ hc_read_w_a,
    const float* __restrict__ norm_w_a,
    float* __restrict__ out_a,
    const float* __restrict__ hc_read_w_b,
    const float* __restrict__ norm_w_b,
    float* __restrict__ out_b,
    int n_tokens,
    int d,
    float eps) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tokens) return;

    const float m00 = mix[0], m01 = mix[1], m02 = mix[2];
    const float m10 = mix[3], m11 = mix[4], m12 = mix[5];
    const float m20 = mix[6], m21 = mix[7], m22 = mix[8];
    const float w0 = hc_write_w[0], w1 = hc_write_w[1], w2 = hc_write_w[2];
    const float ra0 = hc_read_w_a[0], ra1 = hc_read_w_a[1], ra2 = hc_read_w_a[2];
    const float rb0 = hc_read_w_b[0], rb1 = hc_read_w_b[1], rb2 = hc_read_w_b[2];

    const int d4 = d >> 2;
    const auto* upd =
        reinterpret_cast<const float4*>(update + static_cast<std::size_t>(t) * d);
    const auto* nwa = reinterpret_cast<const float4*>(norm_w_a);
    const auto* nwb = reinterpret_cast<const float4*>(norm_w_b);
    auto* dsta = reinterpret_cast<float4*>(out_a + static_cast<std::size_t>(t) * d);
    auto* dstb = reinterpret_cast<float4*>(out_b + static_cast<std::size_t>(t) * d);

    float4 va[kVec];
    float4 vb[kVec];
    float ssa = 0.0f;
    float ssb = 0.0f;
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
        const int i = static_cast<int>(threadIdx.x) + k * 256;
        if (i < d4) {
            float4 s0, s1, s2;
            if constexpr (StreamsBf16) {
                auto* st =
                    static_cast<std::uint16_t*>(streams_raw) + static_cast<std::size_t>(t) * 3 * d;
                s0 = bf16x4_to_f32x4(reinterpret_cast<const uint2*>(st)[i]);
                s1 = bf16x4_to_f32x4(reinterpret_cast<const uint2*>(st + d)[i]);
                s2 = bf16x4_to_f32x4(reinterpret_cast<const uint2*>(st + 2 * d)[i]);
            } else {
                auto* st = static_cast<float*>(streams_raw) + static_cast<std::size_t>(t) * 3 * d;
                s0 = reinterpret_cast<const float4*>(st)[i];
                s1 = reinterpret_cast<const float4*>(st + d)[i];
                s2 = reinterpret_cast<const float4*>(st + 2 * d)[i];
            }
            const float4 u = upd[i];
            const float4 n0 = make_float4(
                fmaf(w0, u.x, fmaf(m02, s2.x, fmaf(m01, s1.x, m00 * s0.x))),
                fmaf(w0, u.y, fmaf(m02, s2.y, fmaf(m01, s1.y, m00 * s0.y))),
                fmaf(w0, u.z, fmaf(m02, s2.z, fmaf(m01, s1.z, m00 * s0.z))),
                fmaf(w0, u.w, fmaf(m02, s2.w, fmaf(m01, s1.w, m00 * s0.w))));
            const float4 n1 = make_float4(
                fmaf(w1, u.x, fmaf(m12, s2.x, fmaf(m11, s1.x, m10 * s0.x))),
                fmaf(w1, u.y, fmaf(m12, s2.y, fmaf(m11, s1.y, m10 * s0.y))),
                fmaf(w1, u.z, fmaf(m12, s2.z, fmaf(m11, s1.z, m10 * s0.z))),
                fmaf(w1, u.w, fmaf(m12, s2.w, fmaf(m11, s1.w, m10 * s0.w))));
            const float4 n2 = make_float4(
                fmaf(w2, u.x, fmaf(m22, s2.x, fmaf(m21, s1.x, m20 * s0.x))),
                fmaf(w2, u.y, fmaf(m22, s2.y, fmaf(m21, s1.y, m20 * s0.y))),
                fmaf(w2, u.z, fmaf(m22, s2.z, fmaf(m21, s1.z, m20 * s0.z))),
                fmaf(w2, u.w, fmaf(m22, s2.w, fmaf(m21, s1.w, m20 * s0.w))));
            if constexpr (StreamsBf16) {
                auto* st =
                    static_cast<std::uint16_t*>(streams_raw) + static_cast<std::size_t>(t) * 3 * d;
                reinterpret_cast<uint2*>(st)[i] = f32x4_to_bf16x4(n0);
                reinterpret_cast<uint2*>(st + d)[i] = f32x4_to_bf16x4(n1);
                reinterpret_cast<uint2*>(st + 2 * d)[i] = f32x4_to_bf16x4(n2);
            } else {
                auto* st = static_cast<float*>(streams_raw) + static_cast<std::size_t>(t) * 3 * d;
                reinterpret_cast<float4*>(st)[i] = n0;
                reinterpret_cast<float4*>(st + d)[i] = n1;
                reinterpret_cast<float4*>(st + 2 * d)[i] = n2;
            }
            float4 a;
            a.x = fmaf(ra2, n2.x, fmaf(ra1, n1.x, ra0 * n0.x));
            a.y = fmaf(ra2, n2.y, fmaf(ra1, n1.y, ra0 * n0.y));
            a.z = fmaf(ra2, n2.z, fmaf(ra1, n1.z, ra0 * n0.z));
            a.w = fmaf(ra2, n2.w, fmaf(ra1, n1.w, ra0 * n0.w));
            float4 b;
            b.x = fmaf(rb2, n2.x, fmaf(rb1, n1.x, rb0 * n0.x));
            b.y = fmaf(rb2, n2.y, fmaf(rb1, n1.y, rb0 * n0.y));
            b.z = fmaf(rb2, n2.z, fmaf(rb1, n1.z, rb0 * n0.z));
            b.w = fmaf(rb2, n2.w, fmaf(rb1, n1.w, rb0 * n0.w));
            va[k] = a;
            vb[k] = b;
            ssa = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, ssa))));
            ssb = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, ssb))));
        }
    }
    __shared__ float s_wave_a[8];
    __shared__ float s_wave_b[8];
    const float inv_a = rsqrtf(block_sum_256(ssa, s_wave_a) / static_cast<float>(d) + eps);
    const float inv_b = rsqrtf(block_sum_256(ssb, s_wave_b) / static_cast<float>(d) + eps);
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
        const int i = static_cast<int>(threadIdx.x) + k * 256;
        if (i < d4) {
            const float4 a = va[k];
            const float4 b = vb[k];
            const float4 wa = nwa[i];
            const float4 wb = nwb[i];
            dsta[i] = make_float4(a.x * inv_a * wa.x,
                                  a.y * inv_a * wa.y,
                                  a.z * inv_a * wa.z,
                                  a.w * inv_a * wa.w);
            dstb[i] = make_float4(b.x * inv_b * wb.x,
                                  b.y * inv_b * wb.y,
                                  b.z * inv_b * wb.z,
                                  b.w * inv_b * wb.w);
        }
    }
}

// kVec float4 per thread: 4 up to D=4096, 6 up to D=6144 (NemoChonk-Flash D=5632).
template <int kVec = 4>
__global__ void rmsnorm_vec4_kernel(const float* x,
                                    const float* __restrict__ w,
                                    float* out,
                                    int n_tokens,
                                    int d,
                                    float eps) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tokens) return;
    const int d4 = d >> 2;
    const auto* src4 = reinterpret_cast<const float4*>(x + static_cast<std::size_t>(t) * d);
    const auto* w4 = reinterpret_cast<const float4*>(w);
    auto* dst4 = reinterpret_cast<float4*>(out + static_cast<std::size_t>(t) * d);

    float4 vals[kVec];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
        const int i = static_cast<int>(threadIdx.x) + k * 256;
        if (i < d4) {
            const float4 v = src4[i];
            vals[k] = v;
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
    }
    __shared__ float s_wave[8];
    const float inv_rms = rsqrtf(block_sum_256(ss, s_wave) / static_cast<float>(d) + eps);
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
        const int i = static_cast<int>(threadIdx.x) + k * 256;
        if (i < d4) {
            const float4 v = vals[k];
            const float4 nw = w4[i];
            dst4[i] = make_float4(v.x * inv_rms * nw.x,
                                  v.y * inv_rms * nw.y,
                                  v.z * inv_rms * nw.z,
                                  v.w * inv_rms * nw.w);
        }
    }
}

__global__ void rmsnorm_kernel(const float* x,
                               const float* __restrict__ w,
                               float* out,
                               int n_tokens,
                               int d,
                               float eps) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tokens) return;
    const float* src = x + static_cast<std::size_t>(t) * d;
    float* dst = out + static_cast<std::size_t>(t) * d;
    float ss = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < d; i += static_cast<int>(blockDim.x)) {
        const float v = src[i];
        ss = fmaf(v, v, ss);
    }
    __shared__ float s_wave[8];
    const float total = block_sum_256(ss, s_wave);
    const float inv_rms = rsqrtf(total / static_cast<float>(d) + eps);
    for (int i = static_cast<int>(threadIdx.x); i < d; i += static_cast<int>(blockDim.x)) {
        dst[i] = src[i] * inv_rms * w[i];
    }
}

__global__ void rmsnorm_slice_vec4_kernel(const float* __restrict__ x,
                                          const float* __restrict__ w,
                                          float* __restrict__ out,
                                          int n_tokens,
                                          int d,
                                          int slice_off,
                                          int slice_len,
                                          float eps) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tokens) return;
    const int d4 = d >> 2;
    const int off4 = slice_off >> 2;
    const int len4 = slice_len >> 2;
    const auto* src4 = reinterpret_cast<const float4*>(x + static_cast<std::size_t>(t) * d);
    const auto* w4 = reinterpret_cast<const float4*>(w + slice_off);
    auto* dst4 = reinterpret_cast<float4*>(out + static_cast<std::size_t>(t) * slice_len);

    float ss = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < d4; i += 256) {
        const float4 v = src4[i];
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    __shared__ float s_wave[8];
    const float inv_rms = rsqrtf(block_sum_256(ss, s_wave) / static_cast<float>(d) + eps);
    for (int j = static_cast<int>(threadIdx.x); j < len4; j += 256) {
        const float4 v = src4[off4 + j];
        const float4 nw = w4[j];
        dst4[j] = make_float4(v.x * inv_rms * nw.x,
                              v.y * inv_rms * nw.y,
                              v.z * inv_rms * nw.z,
                              v.w * inv_rms * nw.w);
    }
}

__global__ void rmsnorm_slice_kernel(const float* __restrict__ x,
                                     const float* __restrict__ w,
                                     float* __restrict__ out,
                                     int n_tokens,
                                     int d,
                                     int slice_off,
                                     int slice_len,
                                     float eps) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tokens) return;
    const float* src = x + static_cast<std::size_t>(t) * d;
    float* dst = out + static_cast<std::size_t>(t) * slice_len;
    float ss = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < d; i += static_cast<int>(blockDim.x)) {
        const float v = src[i];
        ss = fmaf(v, v, ss);
    }
    __shared__ float s_wave[8];
    const float inv_rms = rsqrtf(block_sum_256(ss, s_wave) / static_cast<float>(d) + eps);
    for (int j = static_cast<int>(threadIdx.x); j < slice_len; j += static_cast<int>(blockDim.x)) {
        const int idx = slice_off + j;
        dst[j] = src[idx] * inv_rms * w[idx];
    }
}

__global__ void layernorm_kernel(const float* x,
                                 const float* __restrict__ w,
                                 const float* __restrict__ b,
                                 float* out,
                                 int n_tokens,
                                 int d,
                                 float eps) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tokens) return;
    const float* src = x + static_cast<std::size_t>(t) * d;
    float* dst = out + static_cast<std::size_t>(t) * d;

    float sum = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < d; i += static_cast<int>(blockDim.x)) {
        sum += src[i];
    }
    __shared__ float s_wave_a[8];
    __shared__ float s_wave_b[8];
    const float mean = block_sum_256(sum, s_wave_a) / static_cast<float>(d);

    float var_sum = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < d; i += static_cast<int>(blockDim.x)) {
        const float diff = src[i] - mean;
        var_sum = fmaf(diff, diff, var_sum);
    }
    const float inv_std = rsqrtf(block_sum_256(var_sum, s_wave_b) / static_cast<float>(d) + eps);

    for (int i = static_cast<int>(threadIdx.x); i < d; i += static_cast<int>(blockDim.x)) {
        const float norm = (src[i] - mean) * inv_std;
        dst[i] = (b != nullptr) ? fmaf(norm, w[i], b[i]) : (norm * w[i]);
    }
}

// Mirrored by the relu^2 input prologue in kernels/trellis/src/gemv_fused.hip: keep both bit-identical.
__global__ void clamped_relu_sqr_vec4_kernel(const float4* x,
                                             float4* y,
                                             std::size_t n4,
                                             float clamp_limit) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n4) return;
    const float4 v = x[idx];
    auto act = [clamp_limit](float a) -> float {
        if (a <= 0.0f) return 0.0f;
        const float t = (clamp_limit > 0.0f) ? (clamp_limit * tanhf(a / clamp_limit)) : a;
        return t * t;
    };
    y[idx] = make_float4(act(v.x), act(v.y), act(v.z), act(v.w));
}

__global__ void clamped_relu_sqr_kernel(const float* x,
                                        float* y,
                                        std::size_t n,
                                        float clamp_limit) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float v = x[idx];
    if (v <= 0.0f) {
        y[idx] = 0.0f;
    } else {
        const float t = (clamp_limit > 0.0f) ? (clamp_limit * tanhf(v / clamp_limit)) : v;
        y[idx] = t * t;
    }
}

__global__ void add_f32_vec4_kernel(const float4* a,
                                    const float4* b,
                                    float4* out,
                                    std::size_t n4) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n4) return;
    const float4 av = a[idx];
    const float4 bv = b[idx];
    out[idx] = make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
}

__global__ void add_f32_kernel(const float* a,
                               const float* b,
                               float* out,
                               std::size_t n) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = a[idx] + b[idx];
}

__global__ void mtp_concat_norms_kernel(const float* __restrict__ e,
                                        const float* __restrict__ enorm_w,
                                        const float* __restrict__ h,
                                        const float* __restrict__ hnorm_w,
                                        float* __restrict__ out_2d,
                                        int n_tokens,
                                        int d,
                                        float eps) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tokens) return;
    const float* e_row = e + static_cast<std::size_t>(t) * d;
    const float* h_row = h + static_cast<std::size_t>(t) * d;
    float* dst = out_2d + static_cast<std::size_t>(t) * (2 * d);

    __shared__ float s_wave_a[8];
    __shared__ float s_wave_b[8];
    float sse = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < d; i += static_cast<int>(blockDim.x)) {
        const float v = e_row[i];
        sse = fmaf(v, v, sse);
    }
    const float inv_e = rsqrtf(block_sum_256(sse, s_wave_a) / static_cast<float>(d) + eps);
    for (int i = static_cast<int>(threadIdx.x); i < d; i += static_cast<int>(blockDim.x)) {
        dst[i] = e_row[i] * inv_e * enorm_w[i];
    }

    float ssh = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < d; i += static_cast<int>(blockDim.x)) {
        const float v = h_row[i];
        ssh = fmaf(v, v, ssh);
    }
    const float inv_h = rsqrtf(block_sum_256(ssh, s_wave_b) / static_cast<float>(d) + eps);
    for (int i = static_cast<int>(threadIdx.x); i < d; i += static_cast<int>(blockDim.x)) {
        dst[d + i] = h_row[i] * inv_h * hnorm_w[i];
    }
}

// ---------------- MoE Sigmoid Router + Top-K Selection ----------------
__launch_bounds__(256, 4) __global__
    void moe_route_topk_kernel(const float* __restrict__ logits,
                               const float* __restrict__ bias,
                               std::int32_t* __restrict__ topk_ids,
                               float* __restrict__ topk_weights,
                               int n_tokens,
                               int n_experts,
                               int top_k,
                               bool bias_on_logits,
                               bool norm_weights,
                               float weights_scale) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tokens) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const float* row = logits + static_cast<std::size_t>(t) * n_experts;

    __shared__ float s_prob[512];
    __shared__ float s_wv[8];
    __shared__ int s_we[8];
    __shared__ int s_wa[8];
    __shared__ int s_best_e;
    __shared__ int s_out_ids[32];
    __shared__ float s_out_w[32];

    bool avail0 = (tid < n_experts);
    bool avail1 = false;
    float sel0 = -INFINITY;
    float sel1 = -INFINITY;
    if (avail0) {
        const float lg = row[tid];
        const float pr = 1.0f / (1.0f + __expf(-lg));
        s_prob[tid] = pr;
        const float b = (bias != nullptr) ? bias[tid] : 0.0f;
        sel0 = (bias_on_logits ? lg : pr) + b;
    }
    const int e1 = tid + 256;
    if (e1 < n_experts) {
        avail1 = true;
        const float lg = row[e1];
        const float pr = 1.0f / (1.0f + __expf(-lg));
        s_prob[e1] = pr;
        const float b = (bias != nullptr) ? bias[e1] : 0.0f;
        sel1 = (bias_on_logits ? lg : pr) + b;
    }
    __syncthreads();

    float w_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        int ma = avail0 ? 1 : 0;
        float mv = sel0;
        int me = tid;
        if (avail1 && (!ma || sel1 > mv)) {
            ma = 1;
            mv = sel1;
            me = e1;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const int oa = __shfl_xor(ma, off, 32);
            const float ov = __shfl_xor(mv, off, 32);
            const int oe = __shfl_xor(me, off, 32);
            if ((oa > ma) || (oa == ma && (ov > mv || (ov == mv && oe < me)))) {
                ma = oa;
                mv = ov;
                me = oe;
            }
        }
        if (lane == 0) {
            s_wa[wave] = ma;
            s_wv[wave] = mv;
            s_we[wave] = me;
        }
        __syncthreads();

        if (tid == 0) {
            int ba = s_wa[0];
            float bv = s_wv[0];
            int be = s_we[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                if ((s_wa[w] > ba) || (s_wa[w] == ba && (s_wv[w] > bv || (s_wv[w] == bv && s_we[w] < be)))) {
                    ba = s_wa[w];
                    bv = s_wv[w];
                    be = s_we[w];
                }
            }
            s_best_e = (ba > 0) ? be : -1;
            s_out_ids[k] = (ba > 0) ? be : -1;
            const float pr = (ba > 0 && be >= 0 && be < n_experts) ? s_prob[be] : 0.0f;
            s_out_w[k] = pr;
            w_sum += pr;
        }
        __syncthreads();

        const int chosen = s_best_e;
        if (tid == chosen) {
            avail0 = false;
            sel0 = -INFINITY;
        }
        if (e1 == chosen) {
            avail1 = false;
            sel1 = -INFINITY;
        }
    }

    if (tid == 0) {
        std::int32_t* dst_ids = topk_ids + static_cast<std::size_t>(t) * top_k;
        float* dst_w = topk_weights + static_cast<std::size_t>(t) * top_k;
        const float mult =
            (norm_weights && w_sum > 0.0f) ? (weights_scale / w_sum) : weights_scale;
        for (int k = 0; k < top_k; ++k) {
            dst_ids[k] = s_out_ids[k];
            dst_w[k] = s_out_w[k] * mult;
        }
    }
}

// ---------------- Single-Pass GPU Argmax + Softmax Top-1 Confidence ----------------
__global__ void argmax_conf_stage1_kernel(const float* __restrict__ logits,
                                          int vocab_size,
                                          float* __restrict__ block_max,
                                          std::int32_t* __restrict__ block_idx,
                                          float* __restrict__ block_sum) {
    float m = -INFINITY;
    std::int32_t best = INT_MAX;
    float s = 0.0f;

    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
         i < vocab_size;
         i += stride) {
        const float v = logits[i];
        if (isnan(v)) continue;
        if (s == 0.0f || v > m) {
            s = (s == 0.0f) ? 1.0f : ((m == v) ? (s + 1.0f) : (s * __expf(m - v) + 1.0f));
            m = v;
            best = i;
        } else if (v == m) {
            s += 1.0f;
        } else {
            const float d = v - m;
            if (d > -20.0f) s += __expf(d);
        }
    }

    __shared__ float sm[256];
    __shared__ std::int32_t si[256];
    __shared__ float ss[256];
    sm[threadIdx.x] = m;
    si[threadIdx.x] = best;
    ss[threadIdx.x] = s;
    __syncthreads();

    for (unsigned off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            const float m2 = sm[threadIdx.x + off];
            const std::int32_t i2 = si[threadIdx.x + off];
            const float s2 = ss[threadIdx.x + off];
            float m1 = sm[threadIdx.x];
            std::int32_t i1 = si[threadIdx.x];
            float s1 = ss[threadIdx.x];
            if (s2 > 0.0f) {
                if (s1 == 0.0f || m2 > m1 || (m2 == m1 && i2 < i1)) {
                    const float sc = (s1 == 0.0f) ? 0.0f : ((m1 == m2) ? 1.0f : __expf(m1 - m2));
                    s1 = s2 + s1 * sc;
                    m1 = m2;
                    i1 = i2;
                } else {
                    const float sc = (m2 == m1) ? 1.0f : __expf(m2 - m1);
                    s1 = s1 + s2 * sc;
                }
            }
            sm[threadIdx.x] = m1;
            si[threadIdx.x] = i1;
            ss[threadIdx.x] = s1;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        block_max[blockIdx.x] = sm[0];
        block_idx[blockIdx.x] = si[0];
        block_sum[blockIdx.x] = ss[0];
    }
}

__global__ void argmax_conf_stage2_kernel(const float* __restrict__ block_max,
                                          const std::int32_t* __restrict__ block_idx,
                                          const float* __restrict__ block_sum,
                                          int n_blocks,
                                          std::int32_t* __restrict__ out_id,
                                          float* __restrict__ out_prob,
                                          float* __restrict__ out_max,
                                          float* __restrict__ out_sum) {
    __shared__ float sm[256];
    __shared__ std::int32_t si[256];
    __shared__ float ss[256];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < n_blocks) {
        sm[tid] = block_max[tid];
        si[tid] = block_idx[tid];
        ss[tid] = block_sum[tid];
    } else {
        sm[tid] = -INFINITY;
        si[tid] = INT_MAX;
        ss[tid] = 0.0f;
    }
    __syncthreads();

    for (unsigned off = 128; off > 0; off >>= 1) {
        if (tid < static_cast<int>(off)) {
            const float m2 = sm[tid + off];
            const std::int32_t i2 = si[tid + off];
            const float s2 = ss[tid + off];
            float m1 = sm[tid];
            std::int32_t i1 = si[tid];
            float s1 = ss[tid];
            if (s2 > 0.0f) {
                if (s1 == 0.0f || m2 > m1 || (m2 == m1 && i2 < i1)) {
                    const float sc = (s1 == 0.0f) ? 0.0f : ((m1 == m2) ? 1.0f : __expf(m1 - m2));
                    s1 = s2 + s1 * sc;
                    m1 = m2;
                    i1 = i2;
                } else {
                    const float sc = (m2 == m1) ? 1.0f : __expf(m2 - m1);
                    s1 = s1 + s2 * sc;
                }
            }
            sm[tid] = m1;
            si[tid] = i1;
            ss[tid] = s1;
        }
        __syncthreads();
    }
    if (tid == 0) {
        const bool valid = (ss[0] > 0.0f && si[0] != INT_MAX && !isnan(sm[0]));
        *out_id = valid ? si[0] : 0;
        *out_prob = (valid && isfinite(ss[0])) ? (1.0f / ss[0]) : 0.0f;
        if (out_max != nullptr) {
            *out_max = valid ? sm[0] : -INFINITY;
        }
        if (out_sum != nullptr) {
            *out_sum = (valid && isfinite(ss[0])) ? ss[0] : 0.0f;
        }
    }
}

// ---------------- min_p Sampling Candidates ----------------
// Grid (blocks, n_rows). Candidates are rare (min_p keeps the tokens within a few nats of the
// maximum), so each one takes a slot with a plain atomic on its row count.
__global__ __launch_bounds__(256) void min_p_candidates_kernel(const float* __restrict__ logits,
                                                               int vocab,
                                                               std::size_t row_stride,
                                                               MinPRows rows,
                                                               std::uint32_t id_base,
                                                               std::uint32_t cap,
                                                               MinPCand* __restrict__ out) {
    const int row = static_cast<int>(blockIdx.y);
    const float* lr = logits + static_cast<std::size_t>(row) * row_stride;
    const float thresh = rows.thresh[row];
    const int force = rows.force[row];
    MinPCand* blk = out + static_cast<std::size_t>(row) * (static_cast<std::size_t>(cap) + 1u);
    std::uint32_t* count = &blk[0].id;
    MinPCand* cands = blk + 1;

    // One atomic per wave: the kept lanes take consecutive slots in lane order. Every lane of a
    // wave runs the same iterations, so the ballot always covers the whole wave.
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const std::uint32_t lanes_below = (1u << lane) - 1u;
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int base = static_cast<int>(blockIdx.x * blockDim.x + (threadIdx.x & ~31u)); base < vocab;
         base += stride) {
        const int i = base + lane;
        float v = 0.0f;
        bool keep = false;
        if (i < vocab) {
            v = lr[i];
            keep = (!isnan(v) && v >= thresh) || i == force;
        }
        const std::uint32_t mask = static_cast<std::uint32_t>(__ballot(keep));
        if (mask == 0u) continue;
        const int leader = __ffs(mask) - 1;
        std::uint32_t first = 0u;
        if (lane == leader) first = atomicAdd(count, static_cast<std::uint32_t>(__popc(mask)));
        first = __shfl(first, leader, 32);
        if (keep) {
            const std::uint32_t slot = first + static_cast<std::uint32_t>(__popc(mask & lanes_below));
            if (slot < cap) {
                cands[slot] = MinPCand{id_base + static_cast<std::uint32_t>(i), v};
            }
        }
    }
}

bool ptr_aligned_16(const void* p) {
    return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

bool ranges_overlap(const void* p1, std::size_t n1, const void* p2, std::size_t n2) {
    if (!p1 || !p2 || n1 == 0u || n2 == 0u) return false;
    const auto a1 = reinterpret_cast<std::uintptr_t>(p1);
    const auto a2 = reinterpret_cast<std::uintptr_t>(p2);
    return a1 <= a2 ? (a2 - a1) < n1 : (a1 - a2) < n2;
}

// kVec float4 per thread: 4 up to D=4096, 6 up to D=6144 (NemoChonk-Flash D=5632).
template <int kVec = 4>
__global__ void add_rmsnorm_vec4_kernel(const float* a,
                                        const float* b,
                                        const float* __restrict__ w,
                                        float* out_sum,
                                        float* out_norm,
                                        int d,
                                        float eps) {
    __shared__ float s_wave[8];
    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int d4 = d >> 2;
    const auto* a4 = reinterpret_cast<const float4*>(a + static_cast<std::size_t>(tok) * d);
    const auto* b4 = reinterpret_cast<const float4*>(b + static_cast<std::size_t>(tok) * d);
    const auto* w4 = reinterpret_cast<const float4*>(w);
    auto* os4 = out_sum ? reinterpret_cast<float4*>(out_sum + static_cast<std::size_t>(tok) * d) : nullptr;
    auto* on4 = reinterpret_cast<float4*>(out_norm + static_cast<std::size_t>(tok) * d);

    float4 cache[kVec];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
        const int i4 = tid + k * 256;
        if (i4 < d4) {
            const float4 av = a4[i4];
            const float4 bv = b4[i4];
            const float4 s = make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
            cache[k] = s;
            if (os4) os4[i4] = s;
            ss = fmaf(s.x, s.x, ss);
            ss = fmaf(s.y, s.y, ss);
            ss = fmaf(s.z, s.z, ss);
            ss = fmaf(s.w, s.w, ss);
        }
    }
    const float total_ss = block_sum_256(ss, s_wave);
    const float inv = rsqrtf(total_ss / static_cast<float>(d) + eps);
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
        const int i4 = tid + k * 256;
        if (i4 < d4) {
            const float4 s = cache[k];
            const float4 wv = w4[i4];
            on4[i4] = make_float4(s.x * inv * wv.x, s.y * inv * wv.y,
                                  s.z * inv * wv.z, s.w * inv * wv.w);
        }
    }
}

__global__ void add_rmsnorm_kernel(const float* a,
                                   const float* b,
                                   const float* __restrict__ w,
                                   float* out_sum,
                                   float* out_norm,
                                   int d,
                                   float eps) {
    __shared__ float s_wave[8];
    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const float* ar = a + static_cast<std::size_t>(tok) * d;
    const float* br = b + static_cast<std::size_t>(tok) * d;
    float* osr = out_sum ? (out_sum + static_cast<std::size_t>(tok) * d) : nullptr;
    float* onr = out_norm + static_cast<std::size_t>(tok) * d;

    float ss = 0.0f;
    for (int i = tid; i < d; i += 256) {
        const float s = ar[i] + br[i];
        if (osr) osr[i] = s;
        ss = fmaf(s, s, ss);
    }
    const float total_ss = block_sum_256(ss, s_wave);
    const float inv = rsqrtf(total_ss / static_cast<float>(d) + eps);
    for (int i = tid; i < d; i += 256) {
        const float s = osr ? osr[i] : (ar[i] + br[i]);
        onr[i] = s * inv * w[i];
    }
}

// kVec float4 per thread: 4 up to D=4096, 6 up to D=6144 (NemoChonk-Flash D=5632).
template <int kVec = 4>
__global__ void mtp_post_attn_norms_vec4_kernel(const float* x,
                                                const float* upd,
                                                const float* __restrict__ ffn_w,
                                                const float* __restrict__ sh_w,
                                                float* out_res,
                                                float* out_ffn,
                                                float* out_sh,
                                                int d,
                                                float eps) {
    __shared__ float s_wave_r[8];
    __shared__ float s_wave_x[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int d4 = d >> 2;
    const auto* x4 = reinterpret_cast<const float4*>(x);
    const auto* u4 = reinterpret_cast<const float4*>(upd);
    const auto* fw4 = reinterpret_cast<const float4*>(ffn_w);
    const auto* sw4 = reinterpret_cast<const float4*>(sh_w);
    auto* or4 = reinterpret_cast<float4*>(out_res);
    auto* of4 = reinterpret_cast<float4*>(out_ffn);
    auto* os4 = reinterpret_cast<float4*>(out_sh);

    float4 cx[kVec];
    float4 cr[kVec];
    float ss_r = 0.0f;
    float ss_x = 0.0f;
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
        const int i4 = tid + k * 256;
        if (i4 < d4) {
            const float4 xv = x4[i4];
            const float4 uv = u4[i4];
            const float4 rv = make_float4(xv.x + uv.x, xv.y + uv.y, xv.z + uv.z, xv.w + uv.w);
            cx[k] = xv;
            cr[k] = rv;
            or4[i4] = rv;
            ss_r = fmaf(rv.x, rv.x, ss_r);
            ss_r = fmaf(rv.y, rv.y, ss_r);
            ss_r = fmaf(rv.z, rv.z, ss_r);
            ss_r = fmaf(rv.w, rv.w, ss_r);
            ss_x = fmaf(xv.x, xv.x, ss_x);
            ss_x = fmaf(xv.y, xv.y, ss_x);
            ss_x = fmaf(xv.z, xv.z, ss_x);
            ss_x = fmaf(xv.w, xv.w, ss_x);
        }
    }
    const float inv_r = rsqrtf(block_sum_256(ss_r, s_wave_r) / static_cast<float>(d) + eps);
    const float inv_x = rsqrtf(block_sum_256(ss_x, s_wave_x) / static_cast<float>(d) + eps);
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
        const int i4 = tid + k * 256;
        if (i4 < d4) {
            const float4 rv = cr[k];
            const float4 xv = cx[k];
            const float4 fw = fw4[i4];
            const float4 sw = sw4[i4];
            of4[i4] = make_float4(rv.x * inv_r * fw.x, rv.y * inv_r * fw.y,
                                  rv.z * inv_r * fw.z, rv.w * inv_r * fw.w);
            os4[i4] = make_float4(xv.x * inv_x * sw.x, xv.y * inv_x * sw.y,
                                  xv.z * inv_x * sw.z, xv.w * inv_x * sw.w);
        }
    }
}

__global__ void mtp_post_attn_norms_kernel(const float* x,
                                           const float* upd,
                                           const float* __restrict__ ffn_w,
                                           const float* __restrict__ sh_w,
                                           float* out_res,
                                           float* out_ffn,
                                           float* out_sh,
                                           int d,
                                           float eps) {
    __shared__ float s_wave_r[8];
    __shared__ float s_wave_x[8];
    const int tid = static_cast<int>(threadIdx.x);
    float ss_r = 0.0f;
    float ss_x = 0.0f;
    for (int i = tid; i < d; i += 256) {
        const float xv = x[i];
        const float rv = xv + upd[i];
        out_res[i] = rv;
        ss_r = fmaf(rv, rv, ss_r);
        ss_x = fmaf(xv, xv, ss_x);
    }
    const float inv_r = rsqrtf(block_sum_256(ss_r, s_wave_r) / static_cast<float>(d) + eps);
    const float inv_x = rsqrtf(block_sum_256(ss_x, s_wave_x) / static_cast<float>(d) + eps);
    for (int i = tid; i < d; i += 256) {
        out_ffn[i] = out_res[i] * inv_r * ffn_w[i];
        out_sh[i] = x[i] * inv_x * sh_w[i];
    }
}

}  // namespace

void compute_hc_params(const float read_logit[3],
                       const float write_logit[3],
                       const float retention_logit[3],
                       float max_forget,
                       float read_w[3],
                       float write_w[3],
                       float mix_3x3[9]) {
    for (int i = 0; i < 9; ++i) mix_3x3[i] = 0.0f;
    for (int i = 0; i < 3; ++i) {
        const float sr = 1.0f / (1.0f + std::exp(-read_logit[i]));
        const float sw = 1.0f / (1.0f + std::exp(-write_logit[i]));
        const float sneg = 1.0f / (1.0f + std::exp(retention_logit[i]));
        read_w[i] = sr;
        write_w[i] = 2.0f * sw;
        mix_3x3[i * 3 + i] = 1.0f - max_forget * sneg;
    }
}

bool launch_f16_linear(const uint16_t* d_w_f16,
                       const float* d_x,
                       float* d_y,
                       int n_tokens,
                       int in_dim,
                       int out_dim,
                       bool add_to_y,
                       hipStream_t stream) {
    if (n_tokens <= 0 || out_dim <= 0) return true;
    if (in_dim <= 0 || d_w_f16 == nullptr || d_x == nullptr || d_y == nullptr) {
        return false;
    }

    const bool can_vec =
        (in_dim & 7) == 0 && ptr_aligned_16(d_w_f16) && ptr_aligned_16(d_x);
    if (can_vec && n_tokens >= 16 && (in_dim & 31) == 0 && is_rdna3_common_device()) {
        if (n_tokens >= 256 && (in_dim & 63) == 0) {
            if (out_dim > 128) {
                const dim3 grid((out_dim + 127) / 128, (n_tokens + 63) / 64);
                hipLaunchKernelGGL((f16_linear_wmma_kernel<false, 64, 128, 64>),
                                   grid, dim3(256), 0, stream,
                                   d_w_f16, d_x, d_y, nullptr,
                                   n_tokens, in_dim, out_dim, 0, add_to_y);
                return hipGetLastError() == hipSuccess;
            }
            if (out_dim > 64) {
                const dim3 grid((out_dim + 127) / 128, (n_tokens + 31) / 32);
                hipLaunchKernelGGL((f16_linear_wmma_kernel<false, 32, 128, 64>),
                                   grid, dim3(256), 0, stream,
                                   d_w_f16, d_x, d_y, nullptr,
                                   n_tokens, in_dim, out_dim, 0, add_to_y);
                return hipGetLastError() == hipSuccess;
            }
            const dim3 grid((out_dim + 63) / 64, (n_tokens + 31) / 32);
            hipLaunchKernelGGL((f16_linear_wmma_kernel<false, 32, 64, 64>),
                               grid, dim3(128), 0, stream,
                               d_w_f16, d_x, d_y, nullptr,
                               n_tokens, in_dim, out_dim, 0, add_to_y);
            return hipGetLastError() == hipSuccess;
        }
        const dim3 grid((out_dim + 63) / 64, (n_tokens + 63) / 64);
        hipLaunchKernelGGL((f16_linear_wmma_kernel<false, 64, 64, 32>),
                           grid,
                           dim3(128),
                           0,
                           stream,
                           d_w_f16,
                           d_x,
                           d_y,
                           nullptr,
                           n_tokens,
                           in_dim,
                           out_dim,
                           0,
                           add_to_y);
        return hipGetLastError() == hipSuccess;
    }
    if (can_vec) {
        // Narrow outputs (<= 160 rows, e.g. decay/beta/idx_wk) saturate all 40 CUs via
        // 4-wave row-cooperative K-split without atomics.
        if (out_dim <= 160 && in_dim >= 512) {
            if (n_tokens == 1) {
                hipLaunchKernelGGL((f16_linear_row_coop_kernel<1, false>),
                                   dim3(out_dim, 1), dim3(128), 0, stream,
                                   d_w_f16, d_x, d_y, nullptr,
                                   n_tokens, in_dim, out_dim, 0, add_to_y);
            } else if (n_tokens == 2) {
                hipLaunchKernelGGL((f16_linear_row_coop_kernel<2, false>),
                                   dim3(out_dim, 1), dim3(128), 0, stream,
                                   d_w_f16, d_x, d_y, nullptr,
                                   n_tokens, in_dim, out_dim, 0, add_to_y);
            } else {
                const int blocks_y = (n_tokens + 3) / 4;
                hipLaunchKernelGGL((f16_linear_row_coop_kernel<4, false>),
                                   dim3(out_dim, blocks_y), dim3(128), 0, stream,
                                   d_w_f16, d_x, d_y, nullptr,
                                   n_tokens, in_dim, out_dim, 0, add_to_y);
            }
            return hipGetLastError() == hipSuccess;
        }

        constexpr int kWaves = 4;
        const int blocks_x = (out_dim + kWaves - 1) / kWaves;
        if (n_tokens == 1) {
            hipLaunchKernelGGL((f16_linear_vec_kernel<1, kWaves>),
                               dim3(blocks_x, 1),
                               dim3(kWaves * 32),
                               0,
                               stream,
                               d_w_f16,
                               d_x,
                               d_y,
                               n_tokens,
                               in_dim,
                               out_dim,
                               add_to_y);
        } else if (n_tokens == 2) {
            hipLaunchKernelGGL((f16_linear_vec_kernel<2, kWaves>),
                               dim3(blocks_x, 1),
                               dim3(kWaves * 32),
                               0,
                               stream,
                               d_w_f16,
                               d_x,
                               d_y,
                               n_tokens,
                               in_dim,
                               out_dim,
                               add_to_y);
        } else {
            const int blocks_y = (n_tokens + 3) / 4;
            hipLaunchKernelGGL((f16_linear_vec_kernel<4, kWaves>),
                               dim3(blocks_x, blocks_y),
                               dim3(kWaves * 32),
                               0,
                               stream,
                               d_w_f16,
                               d_x,
                               d_y,
                               n_tokens,
                               in_dim,
                               out_dim,
                               add_to_y);
        }
        return hipGetLastError() == hipSuccess;
    }

    const int blocks_x = (out_dim + 3) / 4;
    hipLaunchKernelGGL(f16_linear_scalar_kernel,
                       dim3(blocks_x, n_tokens),
                       dim3(128),
                       0,
                       stream,
                       d_w_f16,
                       d_x,
                       d_y,
                       n_tokens,
                       in_dim,
                       out_dim,
                       add_to_y);
    return hipGetLastError() == hipSuccess;
}

bool launch_f16_linear_dual(const uint16_t* d_w_ab_f16,
                            const float* d_x,
                            float* d_y_a,
                            float* d_y_b,
                            int n_tokens,
                            int in_dim,
                            int out_a,
                            int out_b,
                            hipStream_t stream) {
    if (n_tokens <= 0 || (out_a == 0 && out_b == 0)) return true;
    if (in_dim <= 0 || out_a <= 0 || out_b <= 0 ||
        out_a > std::numeric_limits<int>::max() - out_b ||
        !d_w_ab_f16 || !d_x || !d_y_a || !d_y_b) {
        return false;
    }
    const int total_out = out_a + out_b;
    const bool can_vec =
        (in_dim & 7) == 0 && ptr_aligned_16(d_w_ab_f16) && ptr_aligned_16(d_x);
    if (can_vec && n_tokens >= 16 && (in_dim & 31) == 0 && is_rdna3_common_device()) {
        if (n_tokens >= 256 && (in_dim & 63) == 0) {
            if (total_out > 128) {
                const dim3 grid((total_out + 127) / 128, (n_tokens + 63) / 64);
                hipLaunchKernelGGL((f16_linear_wmma_kernel<true, 64, 128, 64>),
                                   grid, dim3(256), 0, stream,
                                   d_w_ab_f16, d_x, d_y_a, d_y_b,
                                   n_tokens, in_dim, out_a, out_b, false);
                return hipGetLastError() == hipSuccess;
            }
            if (total_out > 64) {
                const dim3 grid((total_out + 127) / 128, (n_tokens + 31) / 32);
                hipLaunchKernelGGL((f16_linear_wmma_kernel<true, 32, 128, 64>),
                                   grid, dim3(256), 0, stream,
                                   d_w_ab_f16, d_x, d_y_a, d_y_b,
                                   n_tokens, in_dim, out_a, out_b, false);
                return hipGetLastError() == hipSuccess;
            }
            const dim3 grid((total_out + 63) / 64, (n_tokens + 31) / 32);
            hipLaunchKernelGGL((f16_linear_wmma_kernel<true, 32, 64, 64>),
                               grid, dim3(128), 0, stream,
                               d_w_ab_f16, d_x, d_y_a, d_y_b,
                               n_tokens, in_dim, out_a, out_b, false);
            return hipGetLastError() == hipSuccess;
        }
        const dim3 grid((total_out + 63) / 64, (n_tokens + 63) / 64);
        hipLaunchKernelGGL((f16_linear_wmma_kernel<true, 64, 64, 32>),
                           grid,
                           dim3(128),
                           0,
                           stream,
                           d_w_ab_f16,
                           d_x,
                           d_y_a,
                           d_y_b,
                           n_tokens,
                           in_dim,
                           out_a,
                           out_b,
                           false);
        return hipGetLastError() == hipSuccess;
    }
    if (can_vec && n_tokens < 16 && total_out <= 256 && in_dim >= 512) {
        if (n_tokens == 1) {
            hipLaunchKernelGGL((f16_linear_row_coop_kernel<1, true>),
                               dim3(total_out, 1), dim3(128), 0, stream,
                               d_w_ab_f16, d_x, d_y_a, d_y_b,
                               n_tokens, in_dim, out_a, out_b, false);
        } else if (n_tokens == 2) {
            hipLaunchKernelGGL((f16_linear_row_coop_kernel<2, true>),
                               dim3(total_out, 1), dim3(128), 0, stream,
                               d_w_ab_f16, d_x, d_y_a, d_y_b,
                               n_tokens, in_dim, out_a, out_b, false);
        } else {
            const int blocks_y = (n_tokens + 3) / 4;
            hipLaunchKernelGGL((f16_linear_row_coop_kernel<4, true>),
                               dim3(total_out, blocks_y), dim3(128), 0, stream,
                               d_w_ab_f16, d_x, d_y_a, d_y_b,
                               n_tokens, in_dim, out_a, out_b, false);
        }
        return hipGetLastError() == hipSuccess;
    }
    const uint16_t* d_w_b = d_w_ab_f16 + static_cast<std::size_t>(out_a) * in_dim;
    return launch_f16_linear(d_w_ab_f16, d_x, d_y_a, n_tokens, in_dim, out_a, false, stream) &&
           launch_f16_linear(d_w_b, d_x, d_y_b, n_tokens, in_dim, out_b, false, stream);
}

bool launch_hc_init_streams(const float* x,
                            float* streams,
                            int n_tokens,
                            int d,
                            hipStream_t stream) {
    if (n_tokens <= 0) return true;
    if (d <= 0) return false;
    hipLaunchKernelGGL(hc_init_streams_kernel,
                       dim3((d + 255) / 256, n_tokens),
                       dim3(256),
                       0,
                       stream,
                       x,
                       streams,
                       n_tokens,
                       d);
    return hipGetLastError() == hipSuccess;
}

bool launch_hc_read_rmsnorm(const float* streams,
                            const float* hc_w,
                            const float* norm_w,
                            float* out,
                            int n_tokens,
                            int d,
                            float eps,
                            hipStream_t stream) {
    if (n_tokens <= 0) return true;
    if (d <= 0) return false;
    // The 6-vector instance serves 4096 < d <= 6144 with the float4 path (NemoChonk-Flash D=5632).
    const auto kern = (d <= 4096) ? hc_read_rmsnorm_kernel<4> : hc_read_rmsnorm_kernel<6>;
    hipLaunchKernelGGL(kern,
                       dim3(n_tokens),
                       dim3(256),
                       0,
                       stream,
                       streams,
                       hc_w,
                       norm_w,
                       out,
                       n_tokens,
                       d,
                       eps);
    return hipGetLastError() == hipSuccess;
}

bool launch_hc_read_rmsnorm_pair(const float* streams,
                                 const float* hc_w_a,
                                 const float* norm_w_a,
                                 float* out_a,
                                 const float* hc_w_b,
                                 const float* norm_w_b,
                                 float* out_b,
                                 int n_tokens,
                                 int d,
                                 float eps,
                                 hipStream_t stream) {
    if (n_tokens <= 0) return true;
    if (d <= 0) return false;
    const bool aligned =
        ptr_aligned_16(streams) && ptr_aligned_16(norm_w_a) &&
        ptr_aligned_16(norm_w_b) && ptr_aligned_16(out_a) &&
        ptr_aligned_16(out_b);
    if (aligned && (d & 3) == 0 && d <= kVecNormMaxHidden) {
        const auto kern = (d <= 4096) ? hc_read_rmsnorm_pair_kernel<false> : hc_read_rmsnorm_pair_kernel<false, 6>;
        hipLaunchKernelGGL(kern,
                           dim3(n_tokens),
                           dim3(256),
                           0,
                           stream,
                           static_cast<const void*>(streams),
                           hc_w_a,
                           norm_w_a,
                           out_a,
                           hc_w_b,
                           norm_w_b,
                           out_b,
                           n_tokens,
                           d,
                           eps);
        return hipGetLastError() == hipSuccess;
    }
    return launch_hc_read_rmsnorm(streams, hc_w_a, norm_w_a, out_a, n_tokens, d, eps, stream) &&
           launch_hc_read_rmsnorm(streams, hc_w_b, norm_w_b, out_b, n_tokens, d, eps, stream);
}

bool launch_hc_write(float* streams,
                     const float* mix_3x3,
                     const float* hc_w,
                     const float* update,
                     int n_tokens,
                     int d,
                     hipStream_t stream) {
    if (n_tokens <= 0) return true;
    if (d <= 0) return false;
    if ((d & 3) == 0 && ptr_aligned_16(streams) && ptr_aligned_16(update)) {
        const int d4 = d >> 2;
        hipLaunchKernelGGL(hc_write_vec4_kernel,
                           dim3((d4 + 255) / 256, n_tokens),
                           dim3(256),
                           0,
                           stream,
                           streams,
                           mix_3x3,
                           hc_w,
                           update,
                           n_tokens,
                           d);
        return hipGetLastError() == hipSuccess;
    }
    hipLaunchKernelGGL(hc_write_kernel,
                       dim3((d + 255) / 256, n_tokens),
                       dim3(256),
                       0,
                       stream,
                       streams,
                       mix_3x3,
                       hc_w,
                       update,
                       n_tokens,
                       d);
    return hipGetLastError() == hipSuccess;
}

bool launch_hc_write_read_rmsnorm(float* streams,
                                  const float* mix_3x3,
                                  const float* hc_write_w,
                                  const float* update,
                                  const float* hc_read_w,
                                  const float* norm_w,
                                  float* out,
                                  int n_tokens,
                                  int d,
                                  float eps,
                                  hipStream_t stream) {
    if (n_tokens <= 0) return true;
    if (d <= 0) return false;
    const bool aligned =
        ptr_aligned_16(streams) && ptr_aligned_16(update) &&
        ptr_aligned_16(norm_w) && ptr_aligned_16(out);
    if (aligned && (d & 3) == 0 && d <= kVecNormMaxHidden) {
        const auto kern = (d <= 4096) ? hc_write_read_rmsnorm_kernel<false> : hc_write_read_rmsnorm_kernel<false, 6>;
        hipLaunchKernelGGL(kern,
                           dim3(n_tokens),
                           dim3(256),
                           0,
                           stream,
                           static_cast<void*>(streams),
                           mix_3x3,
                           hc_write_w,
                           update,
                           hc_read_w,
                           norm_w,
                           out,
                           n_tokens,
                           d,
                           eps);
        return hipGetLastError() == hipSuccess;
    }
    return launch_hc_write(streams, mix_3x3, hc_write_w, update, n_tokens, d, stream) &&
           launch_hc_read_rmsnorm(streams, hc_read_w, norm_w, out, n_tokens, d, eps, stream);
}

bool launch_hc_write_read_rmsnorm_pair(float* streams,
                                       const float* mix_3x3,
                                       const float* hc_write_w,
                                       const float* update,
                                       const float* hc_read_w_a,
                                       const float* norm_w_a,
                                       float* out_a,
                                       const float* hc_read_w_b,
                                       const float* norm_w_b,
                                       float* out_b,
                                       int n_tokens,
                                       int d,
                                       float eps,
                                       hipStream_t stream) {
    if (n_tokens <= 0) return true;
    if (d <= 0) return false;
    const bool aligned =
        ptr_aligned_16(streams) && ptr_aligned_16(update) &&
        ptr_aligned_16(norm_w_a) && ptr_aligned_16(norm_w_b) &&
        ptr_aligned_16(out_a) && ptr_aligned_16(out_b);
    if (aligned && (d & 3) == 0 && d <= kVecNormMaxHidden) {
        const auto kern = (d <= 4096) ? hc_write_read_rmsnorm_pair_kernel<false> : hc_write_read_rmsnorm_pair_kernel<false, 6>;
        hipLaunchKernelGGL(kern,
                           dim3(n_tokens),
                           dim3(256),
                           0,
                           stream,
                           static_cast<void*>(streams),
                           mix_3x3,
                           hc_write_w,
                           update,
                           hc_read_w_a,
                           norm_w_a,
                           out_a,
                           hc_read_w_b,
                           norm_w_b,
                           out_b,
                           n_tokens,
                           d,
                           eps);
        return hipGetLastError() == hipSuccess;
    }
    return launch_hc_write(streams, mix_3x3, hc_write_w, update, n_tokens, d, stream) &&
           launch_hc_read_rmsnorm_pair(streams, hc_read_w_a, norm_w_a, out_a,
                                       hc_read_w_b, norm_w_b, out_b, n_tokens, d, eps, stream);
}

bool launch_hc_init_streams_bf16(const float* x,
                                 uint16_t* streams_bf16,
                                 int n_tokens,
                                 int d,
                                 hipStream_t stream) {
    if (n_tokens <= 0) return true;
    if (d <= 0 || (d & 7) != 0 || d > kHcBf16MaxHidden || !ptr_aligned_16(x) || !ptr_aligned_16(streams_bf16)) {
        return false;
    }
    const int d4 = d >> 2;
    hipLaunchKernelGGL(hc_init_streams_bf16_kernel,
                       dim3(n_tokens, (d4 + 255) / 256),
                       dim3(256),
                       0,
                       stream,
                       x,
                       streams_bf16,
                       n_tokens,
                       d);
    return hipGetLastError() == hipSuccess;
}

bool launch_hc_read_rmsnorm_bf16(const uint16_t* streams_bf16,
                                 const float* hc_w,
                                 const float* norm_w,
                                 float* out,
                                 int n_tokens,
                                 int d,
                                 float eps,
                                 hipStream_t stream) {
    if (n_tokens <= 0) return true;
    if (d <= 0 || (d & 7) != 0 || d > kHcBf16MaxHidden || !hc_w || !ptr_aligned_16(streams_bf16) ||
        !ptr_aligned_16(norm_w) || !ptr_aligned_16(out)) {
        return false;
    }
    // Up to 4096 the 4-vector instance (unchanged); up to 6144 (NemoChonk-Flash D=5632) 6 per thread.
    const auto kern = (d <= 4096) ? hc_read_rmsnorm_vec4_kernel<true> : hc_read_rmsnorm_vec4_kernel<true, 6>;
    hipLaunchKernelGGL(kern,
                       dim3(n_tokens),
                       dim3(256),
                       0,
                       stream,
                       static_cast<const void*>(streams_bf16),
                       hc_w,
                       norm_w,
                       out,
                       n_tokens,
                       d,
                       eps);
    return hipGetLastError() == hipSuccess;
}

bool launch_hc_read_rmsnorm_pair_bf16(const uint16_t* streams_bf16,
                                      const float* hc_w_a,
                                      const float* norm_w_a,
                                      float* out_a,
                                      const float* hc_w_b,
                                      const float* norm_w_b,
                                      float* out_b,
                                      int n_tokens,
                                      int d,
                                      float eps,
                                      hipStream_t stream) {
    if (n_tokens <= 0) return true;
    if (d <= 0 || (d & 7) != 0 || d > kHcBf16MaxHidden || !hc_w_a || !hc_w_b ||
        !ptr_aligned_16(streams_bf16) ||
        !ptr_aligned_16(norm_w_a) || !ptr_aligned_16(norm_w_b) ||
        !ptr_aligned_16(out_a) || !ptr_aligned_16(out_b)) {
        return false;
    }
    // Up to 4096 the 4-vector instance (unchanged); up to 6144 (NemoChonk-Flash D=5632) 6 per thread.
    const auto kern = (d <= 4096) ? hc_read_rmsnorm_pair_kernel<true> : hc_read_rmsnorm_pair_kernel<true, 6>;
    hipLaunchKernelGGL(kern,
                       dim3(n_tokens),
                       dim3(256),
                       0,
                       stream,
                       static_cast<const void*>(streams_bf16),
                       hc_w_a,
                       norm_w_a,
                       out_a,
                       hc_w_b,
                       norm_w_b,
                       out_b,
                       n_tokens,
                       d,
                       eps);
    return hipGetLastError() == hipSuccess;
}

bool launch_hc_write_read_rmsnorm_bf16(uint16_t* streams_bf16,
                                       const float* mix_3x3,
                                       const float* hc_write_w,
                                       const float* update,
                                       const float* hc_read_w,
                                       const float* norm_w,
                                       float* out,
                                       int n_tokens,
                                       int d,
                                       float eps,
                                       hipStream_t stream) {
    if (n_tokens <= 0) return true;
    if (d <= 0 || (d & 7) != 0 || d > kHcBf16MaxHidden || !mix_3x3 || !hc_write_w || !hc_read_w ||
        !ptr_aligned_16(streams_bf16) ||
        !ptr_aligned_16(update) || !ptr_aligned_16(norm_w) || !ptr_aligned_16(out)) {
        return false;
    }
    // Up to 4096 the 4-vector instance (unchanged); up to 6144 (NemoChonk-Flash D=5632) 6 per thread.
    const auto kern = (d <= 4096) ? hc_write_read_rmsnorm_kernel<true> : hc_write_read_rmsnorm_kernel<true, 6>;
    hipLaunchKernelGGL(kern,
                       dim3(n_tokens),
                       dim3(256),
                       0,
                       stream,
                       static_cast<void*>(streams_bf16),
                       mix_3x3,
                       hc_write_w,
                       update,
                       hc_read_w,
                       norm_w,
                       out,
                       n_tokens,
                       d,
                       eps);
    return hipGetLastError() == hipSuccess;
}

bool launch_hc_write_read_rmsnorm_pair_bf16(uint16_t* streams_bf16,
                                            const float* mix_3x3,
                                            const float* hc_write_w,
                                            const float* update,
                                            const float* hc_read_w_a,
                                            const float* norm_w_a,
                                            float* out_a,
                                            const float* hc_read_w_b,
                                            const float* norm_w_b,
                                            float* out_b,
                                            int n_tokens,
                                            int d,
                                            float eps,
                                            hipStream_t stream) {
    if (n_tokens <= 0) return true;
    if (d <= 0 || (d & 7) != 0 || d > kHcBf16MaxHidden || !mix_3x3 || !hc_write_w ||
        !hc_read_w_a || !hc_read_w_b || !ptr_aligned_16(streams_bf16) ||
        !ptr_aligned_16(update) || !ptr_aligned_16(norm_w_a) || !ptr_aligned_16(norm_w_b) ||
        !ptr_aligned_16(out_a) || !ptr_aligned_16(out_b)) {
        return false;
    }
    // Up to 4096 the 4-vector instance (unchanged); up to 6144 (NemoChonk-Flash D=5632) 6 per thread.
    const auto kern = (d <= 4096) ? hc_write_read_rmsnorm_pair_kernel<true> : hc_write_read_rmsnorm_pair_kernel<true, 6>;
    hipLaunchKernelGGL(kern,
                       dim3(n_tokens),
                       dim3(256),
                       0,
                       stream,
                       static_cast<void*>(streams_bf16),
                       mix_3x3,
                       hc_write_w,
                       update,
                       hc_read_w_a,
                       norm_w_a,
                       out_a,
                       hc_read_w_b,
                       norm_w_b,
                       out_b,
                       n_tokens,
                       d,
                       eps);
    return hipGetLastError() == hipSuccess;
}

bool launch_rmsnorm(const float* x,
                    const float* w,
                    float* out,
                    int n_tokens,
                    int d,
                    float eps,
                    hipStream_t stream) {
    if (n_tokens <= 0) return true;
    if (d <= 0 || !x || !w || !out) return false;
    if ((d & 3) == 0 && d <= kVecNormMaxHidden &&
        ptr_aligned_16(x) && ptr_aligned_16(w) && ptr_aligned_16(out)) {
        const auto kern = (d <= 4096) ? rmsnorm_vec4_kernel<4> : rmsnorm_vec4_kernel<6>;
        hipLaunchKernelGGL(kern,
                           dim3(n_tokens),
                           dim3(256),
                           0,
                           stream,
                           x,
                           w,
                           out,
                           n_tokens,
                           d,
                           eps);
        return hipGetLastError() == hipSuccess;
    }
    hipLaunchKernelGGL(rmsnorm_kernel,
                       dim3(n_tokens),
                       dim3(256),
                       0,
                       stream,
                       x,
                       w,
                       out,
                       n_tokens,
                       d,
                       eps);
    return hipGetLastError() == hipSuccess;
}

bool launch_rmsnorm_slice(const float* x,
                          const float* w,
                          float* out,
                          int n_tokens,
                          int d,
                          int slice_off,
                          int slice_len,
                          float eps,
                          hipStream_t stream) {
    if (n_tokens <= 0) return true;
    if (d <= 0 || slice_off < 0 || slice_len < 0 || slice_off > d || slice_len > d - slice_off) {
        return false;
    }
    if (slice_len == 0) return true;
    if (!x || !w || !out) {
        return false;
    }
    if (slice_off == 0 && slice_len == d) {
        return launch_rmsnorm(x, w, out, n_tokens, d, eps, stream);
    }
    const std::size_t in_bytes = static_cast<std::size_t>(n_tokens) * d * sizeof(float);
    const std::size_t out_bytes = static_cast<std::size_t>(n_tokens) * slice_len * sizeof(float);
    const std::size_t w_bytes = static_cast<std::size_t>(d) * sizeof(float);
    if (ranges_overlap(out, out_bytes, x, in_bytes) ||
        ranges_overlap(out, out_bytes, w, w_bytes)) {
        return false;
    }
    if ((d & 3) == 0 && (slice_off & 3) == 0 && (slice_len & 3) == 0 &&
        ptr_aligned_16(x) && ptr_aligned_16(w) && ptr_aligned_16(out)) {
        hipLaunchKernelGGL(rmsnorm_slice_vec4_kernel,
                           dim3(n_tokens),
                           dim3(256),
                           0,
                           stream,
                           x,
                           w,
                           out,
                           n_tokens,
                           d,
                           slice_off,
                           slice_len,
                           eps);
        return hipGetLastError() == hipSuccess;
    }
    hipLaunchKernelGGL(rmsnorm_slice_kernel,
                       dim3(n_tokens),
                       dim3(256),
                       0,
                       stream,
                       x,
                       w,
                       out,
                       n_tokens,
                       d,
                       slice_off,
                       slice_len,
                       eps);
    return hipGetLastError() == hipSuccess;
}

bool launch_layernorm(const float* x,
                      const float* w,
                      const float* b,
                      float* out,
                      int n_tokens,
                      int d,
                      float eps,
                      hipStream_t stream) {
    if (n_tokens <= 0) return true;
    if (d <= 0) return false;
    hipLaunchKernelGGL(layernorm_kernel,
                       dim3(n_tokens),
                       dim3(256),
                       0,
                       stream,
                       x,
                       w,
                       b,
                       out,
                       n_tokens,
                       d,
                       eps);
    return hipGetLastError() == hipSuccess;
}

bool launch_clamped_relu_sqr(const float* x,
                             float* y,
                             std::size_t n,
                             float clamp_limit,
                             hipStream_t stream) {
    if (n == 0) return true;
    if (!x || !y) return false;
    if ((n & 3u) == 0u && ptr_aligned_16(x) && ptr_aligned_16(y)) {
        const std::size_t n4 = n >> 2;
        const std::size_t blocks = (n4 + 255u) / 256u;
        if (blocks > static_cast<std::size_t>(UINT_MAX)) return false;
        hipLaunchKernelGGL(clamped_relu_sqr_vec4_kernel,
                           dim3(static_cast<unsigned int>(blocks)),
                           dim3(256),
                           0,
                           stream,
                           reinterpret_cast<const float4*>(x),
                           reinterpret_cast<float4*>(y),
                           n4,
                           clamp_limit);
        return hipGetLastError() == hipSuccess;
    }
    const std::size_t blocks = (n + 255u) / 256u;
    if (blocks > static_cast<std::size_t>(UINT_MAX)) return false;
    hipLaunchKernelGGL(clamped_relu_sqr_kernel,
                       dim3(static_cast<unsigned int>(blocks)),
                       dim3(256),
                       0,
                       stream,
                       x,
                       y,
                       n,
                       clamp_limit);
    return hipGetLastError() == hipSuccess;
}

bool launch_add_f32(const float* a,
                    const float* b,
                    float* out,
                    std::size_t n,
                    hipStream_t stream) {
    if (n == 0) return true;
    if (!a || !b || !out) return false;
    if ((n & 3u) == 0u && ptr_aligned_16(a) && ptr_aligned_16(b) && ptr_aligned_16(out)) {
        const std::size_t n4 = n >> 2;
        const std::size_t blocks = (n4 + 255u) / 256u;
        if (blocks > static_cast<std::size_t>(UINT_MAX)) return false;
        hipLaunchKernelGGL(add_f32_vec4_kernel,
                           dim3(static_cast<unsigned int>(blocks)),
                           dim3(256),
                           0,
                           stream,
                           reinterpret_cast<const float4*>(a),
                           reinterpret_cast<const float4*>(b),
                           reinterpret_cast<float4*>(out),
                           n4);
        return hipGetLastError() == hipSuccess;
    }
    const std::size_t blocks = (n + 255u) / 256u;
    if (blocks > static_cast<std::size_t>(UINT_MAX)) return false;
    hipLaunchKernelGGL(add_f32_kernel,
                       dim3(static_cast<unsigned int>(blocks)),
                       dim3(256),
                       0,
                       stream,
                       a,
                       b,
                       out,
                       n);
    return hipGetLastError() == hipSuccess;
}

bool launch_add_rmsnorm(const float* a,
                        const float* b,
                        const float* w,
                        float* out_sum,
                        float* out_norm,
                        int n_tokens,
                        int d,
                        float eps,
                        hipStream_t stream) {
    if (n_tokens <= 0) return true;
    if (d <= 0 || !a || !b || !w || !out_norm) return false;
    const std::size_t span = static_cast<std::size_t>(n_tokens) * static_cast<std::size_t>(d) * sizeof(float);
    const std::size_t w_span = static_cast<std::size_t>(d) * sizeof(float);
    if (out_sum) {
        if (ranges_overlap(out_sum, span, out_norm, span) ||
            (out_sum != a && ranges_overlap(out_sum, span, a, span)) ||
            (out_sum != b && ranges_overlap(out_sum, span, b, span)) ||
            ranges_overlap(out_sum, span, w, w_span)) {
            return false;
        }
    }
    if ((out_norm != a && ranges_overlap(out_norm, span, a, span)) ||
        (out_norm != b && ranges_overlap(out_norm, span, b, span)) ||
        ranges_overlap(out_norm, span, w, w_span)) {
        return false;
    }
    const bool aligned = ptr_aligned_16(a) && ptr_aligned_16(b) && ptr_aligned_16(w) &&
                         ptr_aligned_16(out_norm) && (!out_sum || ptr_aligned_16(out_sum));
    if (aligned && (d & 3) == 0 && d <= kVecNormMaxHidden) {
        const auto kern = (d <= 4096) ? add_rmsnorm_vec4_kernel<4> : add_rmsnorm_vec4_kernel<6>;
        hipLaunchKernelGGL(kern,
                           dim3(n_tokens), dim3(256), 0, stream,
                           a, b, w, out_sum, out_norm, d, eps);
    } else {
        hipLaunchKernelGGL(add_rmsnorm_kernel,
                           dim3(n_tokens), dim3(256), 0, stream,
                           a, b, w, out_sum, out_norm, d, eps);
    }
    return hipGetLastError() == hipSuccess;
}

bool launch_mtp_post_attn_norms(const float* x,
                                const float* upd,
                                const float* ffn_norm_w,
                                const float* shortcut_norm_w,
                                float* out_res,
                                float* out_ffn,
                                float* out_shortcut,
                                int d,
                                float eps,
                                hipStream_t stream) {
    if (d <= 0 || !x || !upd || !ffn_norm_w || !shortcut_norm_w ||
        !out_res || !out_ffn || !out_shortcut) {
        return false;
    }
    const std::size_t span = static_cast<std::size_t>(d) * sizeof(float);
    if (ranges_overlap(out_res, span, out_ffn, span) ||
        ranges_overlap(out_res, span, out_shortcut, span) ||
        ranges_overlap(out_ffn, span, out_shortcut, span) ||
        ranges_overlap(out_res, span, x, span) ||
        ranges_overlap(out_ffn, span, x, span) ||
        ranges_overlap(out_shortcut, span, x, span) ||
        ranges_overlap(out_res, span, ffn_norm_w, span) ||
        ranges_overlap(out_ffn, span, ffn_norm_w, span) ||
        ranges_overlap(out_shortcut, span, ffn_norm_w, span) ||
        ranges_overlap(out_res, span, shortcut_norm_w, span) ||
        ranges_overlap(out_ffn, span, shortcut_norm_w, span) ||
        ranges_overlap(out_shortcut, span, shortcut_norm_w, span) ||
        (out_res != upd && ranges_overlap(out_res, span, upd, span)) ||
        ranges_overlap(out_ffn, span, upd, span) ||
        ranges_overlap(out_shortcut, span, upd, span)) {
        return false;
    }
    const bool aligned = ptr_aligned_16(x) && ptr_aligned_16(upd) &&
                         ptr_aligned_16(ffn_norm_w) && ptr_aligned_16(shortcut_norm_w) &&
                         ptr_aligned_16(out_res) && ptr_aligned_16(out_ffn) &&
                         ptr_aligned_16(out_shortcut);
    if (aligned && (d & 3) == 0 && d <= kVecNormMaxHidden) {
        const auto kern =
            (d <= 4096) ? mtp_post_attn_norms_vec4_kernel<4> : mtp_post_attn_norms_vec4_kernel<6>;
        hipLaunchKernelGGL(kern,
                           dim3(1), dim3(256), 0, stream,
                           x, upd, ffn_norm_w, shortcut_norm_w,
                           out_res, out_ffn, out_shortcut, d, eps);
    } else {
        hipLaunchKernelGGL(mtp_post_attn_norms_kernel,
                           dim3(1), dim3(256), 0, stream,
                           x, upd, ffn_norm_w, shortcut_norm_w,
                           out_res, out_ffn, out_shortcut, d, eps);
    }
    return hipGetLastError() == hipSuccess;
}

bool launch_mtp_concat_norms(const float* e,
                             const float* enorm_w,
                             const float* h,
                             const float* hnorm_w,
                             float* out_2d,
                             int n_tokens,
                             int d,
                             float eps,
                             hipStream_t stream) {
    if (n_tokens <= 0) return true;
    if (d <= 0) return false;
    hipLaunchKernelGGL(mtp_concat_norms_kernel,
                       dim3(n_tokens),
                       dim3(256),
                       0,
                       stream,
                       e,
                       enorm_w,
                       h,
                       hnorm_w,
                       out_2d,
                       n_tokens,
                       d,
                       eps);
    return hipGetLastError() == hipSuccess;
}

bool launch_moe_route_topk(const float* logits,
                           const float* exp_probs_b,
                           std::int32_t* topk_ids,
                           float* topk_weights,
                           int n_tokens,
                           int n_experts,
                           int top_k,
                           bool bias_on_logits,
                           bool norm_weights,
                           float weights_scale,
                           hipStream_t stream) {
    if (n_tokens <= 0) return true;
    if (n_experts <= 0 || n_experts > 512 || top_k <= 0 || top_k > 32 || top_k > n_experts) {
        return false;
    }
    hipLaunchKernelGGL(moe_route_topk_kernel,
                       dim3(n_tokens),
                       dim3(256),
                       0,
                       stream,
                       logits,
                       exp_probs_b,
                       topk_ids,
                       topk_weights,
                       n_tokens,
                       n_experts,
                       top_k,
                       bias_on_logits,
                       norm_weights,
                       weights_scale);
    return hipGetLastError() == hipSuccess;
}

bool launch_min_p_candidates(const float* logits,
                             int vocab,
                             std::size_t row_stride,
                             int n_rows,
                             const MinPRows& rows,
                             std::uint32_t id_base,
                             std::uint32_t cap,
                             MinPCand* out,
                             hipStream_t stream) {
    constexpr int kMaxBlocks = 64;
    if (!logits || !out || vocab <= 0 || n_rows <= 0 || n_rows > kMinPMaxRows || cap == 0u ||
        row_stride < static_cast<std::size_t>(vocab) ||
        vocab > std::numeric_limits<int>::max() - kMaxBlocks * 256 ||
        static_cast<std::uint64_t>(id_base) + static_cast<std::uint64_t>(vocab) >
            (std::uint64_t{1} << 32)) {
        return false;
    }
    const int blocks = std::min(kMaxBlocks, (vocab + 255) / 256);
    hipLaunchKernelGGL(min_p_candidates_kernel, dim3(blocks, n_rows), dim3(256), 0, stream,
                       logits, vocab, row_stride, rows, id_base, cap, out);
    return hipGetLastError() == hipSuccess;
}

bool launch_argmax_confidence(const float* logits,
                              int vocab_size,
                              const ArgmaxScratch& scratch,
                              hipStream_t stream) {
    if (vocab_size <= 0 || !logits || !scratch.block_max || !scratch.block_idx ||
        !scratch.block_sum || !scratch.out_id || !scratch.out_prob) {
        return false;
    }
    hipLaunchKernelGGL(argmax_conf_stage1_kernel,
                       dim3(ArgmaxScratch::kBlocks),
                       dim3(256),
                       0,
                       stream,
                       logits,
                       vocab_size,
                       scratch.block_max,
                       scratch.block_idx,
                       scratch.block_sum);
    if (hipGetLastError() != hipSuccess) return false;
    hipLaunchKernelGGL(argmax_conf_stage2_kernel,
                       dim3(1),
                       dim3(256),
                       0,
                       stream,
                       scratch.block_max,
                       scratch.block_idx,
                       scratch.block_sum,
                       ArgmaxScratch::kBlocks,
                       scratch.out_id,
                       scratch.out_prob,
                       scratch.out_max,
                       scratch.out_sum);
    return hipGetLastError() == hipSuccess;
}

}  // namespace spule::kernels
