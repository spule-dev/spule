// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0
//
// Ported and adapted from nemochonk-gufo-extension (MIT License,
// Copyright (c) 2026 NemoChonk Gufo Extension Contributors).

#include "kernels/mqa_indexer.hpp"
#include "kernels/fp8_scale.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace spule::kernels {
namespace {

constexpr int kMqaDim = 256;
constexpr int kMqaElemPerLane = kMqaDim / 32;  // 8
constexpr float kFp8E4m3Max = kFp8E4m3MaxValue;  // fp8_scale.hpp
constexpr float kFp8IdxAmaxFloor = 1e-10f;

__device__ __forceinline__ float wave32_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 32));
    }
    return v;
}

using IdxF16x16 = __attribute__((ext_vector_type(16))) _Float16;
using IdxFloatx8 = __attribute__((ext_vector_type(8))) float;

__device__ __forceinline__ IdxFloatx8 idx_wmma_f16(IdxF16x16 a, IdxF16x16 b, IdxFloatx8 c) {
#if defined(__HIP_DEVICE_COMPILE__) &&                                         \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) ||   \
     defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) ||   \
     defined(__gfx1152__) || defined(__gfx1153__))
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ IdxF16x16 load_f16x16(const _Float16* ptr) {
    IdxF16x16 v;
    const uint4 lo = *reinterpret_cast<const uint4*>(ptr);
    const uint4 hi = *reinterpret_cast<const uint4*>(ptr + 8);
    std::memcpy(&v, &lo, 16);
    std::memcpy(reinterpret_cast<char*>(&v) + 16, &hi, 16);
    return v;
}

__device__ __forceinline__ std::uint32_t device_perm(std::uint32_t a,
                                                     std::uint32_t b,
                                                     std::uint32_t sel) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(a, b, sel);
#else
    (void)a;
    (void)b;
    (void)sel;
    return 0u;
#endif
}

bool is_rdna3_idx_device() {
    static const bool cached = []() {
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess) return false;
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) return false;
        return std::strncmp(prop.gcnArchName, "gfx11", 5) == 0;
    }();
    return cached;
}

__device__ __forceinline__ std::uint32_t float_to_ordered_u32(float f) {
    const std::uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// ---------------- KV & Indexer Cache Append (FP16) ----------------

__global__ void kv_cache_append_fp16_kernel(const float* __restrict__ k_in,
                                            const float* __restrict__ v_in,
                                            __half* __restrict__ k_cache,
                                            __half* __restrict__ v_cache,
                                            int pos0,
                                            int n_tokens,
                                            int head_dim) {
    const int t = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= n_tokens || i >= head_dim) return;
    const std::size_t src_off = static_cast<std::size_t>(t) * head_dim + i;
    const std::size_t dst_off = static_cast<std::size_t>(pos0 + t) * head_dim + i;
    k_cache[dst_off] = __float2half(k_in[src_off]);
    v_cache[dst_off] = __float2half(v_in[src_off]);
}

__global__ void idx_cache_append_fp16_kernel(const float* __restrict__ k_idx,
                                             __half* __restrict__ idx_k_cache,
                                             int pos0,
                                             int n_tokens,
                                             int idx_dim) {
    const int t = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= n_tokens || i >= idx_dim) return;
    idx_k_cache[static_cast<std::size_t>(pos0 + t) * idx_dim + i] =
        __float2half(k_idx[static_cast<std::size_t>(t) * idx_dim + i]);
}

// ---------------- Lightning Indexer Scoring & Exact Radix Top-K ----------------

__launch_bounds__(256, 2) __global__
    void indexer_score_kernel(const float* __restrict__ q_idx,
                              const float* __restrict__ w_idx,
                              const __half* __restrict__ idx_k_cache,
                              float* __restrict__ scores,
                              int pos0,
                              int n_tokens,
                              int idx_heads,
                              int idx_dim,
                              int max_kv_len) {
    const int t = static_cast<int>(blockIdx.y);
    if (t >= n_tokens) return;
    const int valid_kv = pos0 + t + 1;
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int j = static_cast<int>(blockIdx.x) * 8 + wave;
    if (j >= max_kv_len) return;

    if (j >= valid_kv) {
        if (lane == 0) {
            scores[static_cast<std::size_t>(t) * max_kv_len + j] = -FLT_MAX;
        }
        return;
    }

    const float scale = rsqrtf(static_cast<float>(idx_heads * idx_dim));
    const __half* kj = idx_k_cache + static_cast<std::size_t>(j) * idx_dim;
    const float* qt = q_idx + static_cast<std::size_t>(t) * idx_heads * idx_dim;
    const float* wt = w_idx + static_cast<std::size_t>(t) * idx_heads;

    float kv[4];
    const int n_iters = idx_dim >> 5;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        kv[m] = (m < n_iters) ? __half2float(kj[m * 32 + lane]) : 0.0f;
    }

    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const float* qh = qt + h * idx_dim;
        float dot = 0.0f;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < n_iters) dot = fmaf(qh[m * 32 + lane], kv[m], dot);
        }
        dot = wave32_sum(dot);
        if (lane == 0) {
            total = fmaf(fmaxf(dot, 0.0f), wt[h] * scale, total);
        }
    }
    if (lane == 0) {
        scores[static_cast<std::size_t>(t) * max_kv_len + j] = total;
    }
}

template <int Keys, int Queries, int H = 4>
__global__ void query_key_tile_kernel(const float* q,
                                      const float* weights,
                                      const __half* cache,
                                      float* scores,
                                      int pos0,
                                      int n,
                                      int stride) {
    const int first = (static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x) / 32) * Keys;
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const int start = static_cast<int>(blockIdx.y) * Queries;
    if (first >= stride) return;
    const int end = min(pos0 + min(start + Queries, n), stride);
    float keys[Keys][4];
#pragma unroll
    for (int k = 0; k < Keys; ++k)
#pragma unroll
        for (int m = 0; m < 4; ++m)
            keys[k][m] = first + k < end
                             ? __half2float(cache[static_cast<std::size_t>(first + k) * 128u + m * 32 + lane])
                             : 0.f;
    const float scale = rsqrtf(static_cast<float>(H * 128));
#pragma unroll
    for (int u = 0; u < Queries; ++u) {
        const int t = start + u;
        if (t >= n) return;
        float total[Keys] = {};
#pragma unroll
        for (int h = 0; h < H; ++h) {
            float dots[Keys] = {};
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const float x = q[(static_cast<std::size_t>(t) * static_cast<unsigned>(H) + h) * 128u + m * 32 + lane];
#pragma unroll
                for (int k = 0; k < Keys; ++k)
                    dots[k] = fmaf(x, keys[k][m], dots[k]);
            }
#pragma unroll
            for (int k = 0; k < Keys; ++k) {
                const float dot = wave32_sum(dots[k]);
                total[k] = fmaf(fmaxf(dot, 0.f), weights[t * H + h] * scale, total[k]);
            }
        }
        if (!lane) {
#pragma unroll
            for (int k = 0; k < Keys; ++k)
                if (first + k < stride)
                    scores[static_cast<std::size_t>(t) * stride + first + k] =
                        first + k <= pos0 + t ? total[k] : -FLT_MAX;
        }
    }
}

template <int H = 4>
__launch_bounds__(128, 3) __global__
    void indexer_score_wmma_f16_kernel(const float* __restrict__ q,
                                       const float* __restrict__ weights,
                                       const __half* __restrict__ cache,
                                       float* __restrict__ scores,
                                       int pos0,
                                       int n,
                                       int stride) {
    const int k_base = static_cast<int>(blockIdx.x) * 32;
    const int q_base = static_cast<int>(blockIdx.y) * 32;
    if (k_base >= stride || q_base >= n) return;

    const int q_cnt = min(32, n - q_base);
    const int k_max_valid = min(pos0 + q_base + q_cnt, stride);

    const int tid = static_cast<int>(threadIdx.x);
    if (k_base >= k_max_valid) {
        const int k_cnt = min(32, stride - k_base);
        for (int idx = tid; idx < q_cnt * k_cnt; idx += 128) {
            const int u = idx / k_cnt;
            const int k = idx % k_cnt;
            scores[static_cast<std::size_t>(q_base + u) * stride + k_base + k] = -FLT_MAX;
        }
        return;
    }
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int l16 = lane & 15;
    const int half = lane >> 4;

    __shared__ alignas(16) _Float16 sK[32][136];
    __shared__ alignas(16) _Float16 sQ[32][136];

    for (int idx = tid; idx < 32 * 16; idx += 128) {
        const int k = idx >> 4;
        const int c8 = (idx & 15) << 3;
        const int gk = k_base + k;
        if (gk < k_max_valid) {
            *reinterpret_cast<uint4*>(&sK[k][c8]) = *reinterpret_cast<const uint4*>(
                cache + static_cast<std::size_t>(gk) * 128 + c8);
        } else {
            *reinterpret_cast<uint4*>(&sK[k][c8]) = make_uint4(0, 0, 0, 0);
        }
    }

    const float scale = rsqrtf(static_cast<float>(H * 128));
    IdxFloatx8 total = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int h = 0; h < H; ++h) {
        for (int idx = tid; idx < 32 * 32; idx += 128) {
            const int u = idx >> 5;
            const int c4 = (idx & 31) << 2;
            _Float16* dst = &sQ[u][c4];
            if (u < q_cnt) {
                const float4 qv = *reinterpret_cast<const float4*>(
                    q + (static_cast<std::size_t>(q_base + u) * H + h) * 128 + c4);
                dst[0] = static_cast<_Float16>(qv.x);
                dst[1] = static_cast<_Float16>(qv.y);
                dst[2] = static_cast<_Float16>(qv.z);
                dst[3] = static_cast<_Float16>(qv.w);
            } else {
                dst[0] = static_cast<_Float16>(0.f);
                dst[1] = static_cast<_Float16>(0.f);
                dst[2] = static_cast<_Float16>(0.f);
                dst[3] = static_cast<_Float16>(0.f);
            }
        }
        __syncthreads();

        IdxFloatx8 dot = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const _Float16* q_row = &sQ[wm * 16 + l16][0];
        const _Float16* k_row = &sK[wn * 16 + l16][0];
#pragma unroll 1
        for (int k0 = 0; k0 < 128; k0 += 16) {
            const IdxF16x16 a = load_f16x16(q_row + k0);
            const IdxF16x16 b = load_f16x16(k_row + k0);
            dot = idx_wmma_f16(a, b, dot);
        }

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int u = wm * 16 + 2 * r + half;
            if (u < q_cnt) {
                const float w = weights[(q_base + u) * H + h] * scale;
                total[r] = fmaf(fmaxf(dot[r], 0.f), w, total[r]);
            }
        }
        __syncthreads();
    }

    const int gk = k_base + wn * 16 + l16;
    if (gk < stride) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int u = wm * 16 + 2 * r + half;
            if (u < q_cnt) {
                const int t = q_base + u;
                scores[static_cast<std::size_t>(t) * stride + gk] =
                    (gk <= pos0 + t) ? total[r] : -FLT_MAX;
            }
        }
    }
}

__launch_bounds__(256, 2) __global__
    void indexer_radix_topk_kernel(const float* __restrict__ scores,
                                   std::int32_t* __restrict__ topk_indices,
                                   int pos0,
                                   int n_tokens,
                                   int top_k,
                                   int max_kv_len) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tokens) return;
    const int valid_kv = pos0 + t + 1;
    std::int32_t* dst = topk_indices + static_cast<std::size_t>(t) * top_k;

    if (valid_kv <= top_k) {
        for (int i = static_cast<int>(threadIdx.x); i < top_k; i += static_cast<int>(blockDim.x)) {
            dst[i] = (i < valid_kv) ? i : -1;
        }
        return;
    }

    const float* row = scores + static_cast<std::size_t>(t) * max_kv_len;
    __shared__ std::uint32_t s_hist[256];
    __shared__ std::uint32_t s_prefix;
    __shared__ std::uint32_t s_rem;

    if (threadIdx.x == 0) {
        s_prefix = 0u;
        s_rem = static_cast<std::uint32_t>(top_k);
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const std::uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        s_hist[threadIdx.x] = 0u;
        __syncthreads();

        const std::uint32_t prefix = s_prefix;
        for (int j = static_cast<int>(threadIdx.x); j < valid_kv; j += static_cast<int>(blockDim.x)) {
            const std::uint32_t key = float_to_ordered_u32(row[j]);
            if ((key & mask) == prefix) {
                const std::uint32_t bucket = (key >> shift) & 0xffu;
                atomicAdd(&s_hist[bucket], 1u);
            }
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            std::uint32_t rem = s_rem;
            std::uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const std::uint32_t c = s_hist[b];
                if (c >= rem) {
                    chosen = static_cast<std::uint32_t>(b);
                    break;
                }
                rem -= c;
            }
            s_prefix = prefix | (chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    const std::uint32_t threshold = s_prefix;
    std::uint32_t out_count = 0u;
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const std::uint32_t lane_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);

    for (int base = 0; base < valid_kv; base += 256) {
        const int j = base + static_cast<int>(threadIdx.x);
        const bool gt = (j < valid_kv) && (float_to_ordered_u32(row[j]) > threshold);
        const std::uint32_t mask = static_cast<std::uint32_t>(__ballot(gt));
        const std::uint32_t w_rank = static_cast<std::uint32_t>(__popc(mask & lane_mask));
        const std::uint32_t w_tot = static_cast<std::uint32_t>(__popc(mask));
        if (lane == 0) s_hist[wave] = w_tot;
        __syncthreads();

        std::uint32_t w_off = 0u;
        std::uint32_t blk_tot = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const std::uint32_t c = s_hist[w];
            if (w < wave) w_off += c;
            blk_tot += c;
        }
        if (gt) {
            const std::uint32_t pos = out_count + w_off + w_rank;
            if (pos < static_cast<std::uint32_t>(top_k)) dst[pos] = j;
        }
        out_count += blk_tot;
        __syncthreads();
    }

    for (int base = 0;
         base < valid_kv && out_count < static_cast<std::uint32_t>(top_k);
         base += 256) {
        const int j = base + static_cast<int>(threadIdx.x);
        const bool eq = (j < valid_kv) && (float_to_ordered_u32(row[j]) == threshold);
        const std::uint32_t mask = static_cast<std::uint32_t>(__ballot(eq));
        const std::uint32_t w_rank = static_cast<std::uint32_t>(__popc(mask & lane_mask));
        const std::uint32_t w_tot = static_cast<std::uint32_t>(__popc(mask));
        if (lane == 0) s_hist[wave] = w_tot;
        __syncthreads();

        std::uint32_t w_off = 0u;
        std::uint32_t blk_tot = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const std::uint32_t c = s_hist[w];
            if (w < wave) w_off += c;
            blk_tot += c;
        }
        if (eq) {
            const std::uint32_t pos = out_count + w_off + w_rank;
            if (pos < static_cast<std::uint32_t>(top_k)) dst[pos] = j;
        }
        out_count += blk_tot;
        __syncthreads();
    }
}

__global__ void radix_histogram_kernel(const float* scores,
                                       int stride,
                                       int pos0,
                                       RadixScratch* scratch,
                                       int shift) {
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int valid = pos0 + t + 1;
    auto& row = scratch[t];
    const unsigned prefix = shift == 24 ? 0u : row.prefix;
    const unsigned mask = shift == 24 ? 0u : ~0u << (shift + 8);
    __shared__ unsigned bins[256];
    bins[tid] = 0;
    __syncthreads();
    const int span = (valid + static_cast<int>(gridDim.x) - 1) / static_cast<int>(gridDim.x);
    const int start = static_cast<int>(blockIdx.x) * span;
    const int end = min(valid, start + span);
    for (int j = start + tid; j < end; j += 256) {
        const unsigned key = float_to_ordered_u32(scores[static_cast<std::size_t>(t) * stride + j]);
        if ((key & mask) == prefix) atomicAdd(&bins[(key >> shift) & 255], 1u);
    }
    __syncthreads();
    row.hist[blockIdx.x][tid] = bins[tid];
}

__global__ void radix_choose_kernel(RadixScratch* scratch,
                                    int blocks,
                                    int shift,
                                    unsigned top_k) {
    auto& row = scratch[blockIdx.x];
    const int tid = static_cast<int>(threadIdx.x);
    const int bucket = 255 - tid;
    const int wave = tid / 32;
    const int lane = tid % 32;
    unsigned count = 0;
    for (int b = 0; b < blocks; ++b) count += row.hist[b][bucket];
    unsigned inclusive = count;
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        unsigned v = __shfl_up(inclusive, delta, 32);
        if (lane >= delta) inclusive += v;
    }
    __shared__ unsigned totals[8];
    __shared__ unsigned rank, prefix;
    if (lane == 31) totals[wave] = inclusive;
    if (tid == 0) {
        rank = shift == 24 ? top_k : row.rank;
        prefix = shift == 24 ? 0u : row.prefix;
    }
    __syncthreads();
    for (int i = 0; i < wave; ++i) inclusive += totals[i];
    if (inclusive >= rank && inclusive - count < rank) {
        row.prefix = prefix | (static_cast<unsigned>(bucket) << shift);
        row.rank = rank - (inclusive - count);
    }
}

template <bool Write>
__global__ void radix_gather_kernel(const float* scores,
                                    int stride,
                                    int pos0,
                                    int top_k,
                                    RadixScratch* scratch,
                                    int* output) {
    const int t = static_cast<int>(blockIdx.y);
    const int valid = pos0 + t + 1;
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const int wave = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x) / 32;
    const int waves = static_cast<int>(gridDim.x) * 8;
    const int span = (valid + waves - 1) / waves;
    const int first = wave * span;
    const int end = min(valid, first + span);
    auto& row = scratch[t];
    const unsigned threshold = row.prefix;
    unsigned gt = 0, eq = 0;
    if constexpr (Write) {
        for (int i = lane; i < wave; i += 32) {
            gt += row.greater[i];
            eq += row.equal[i];
        }
#pragma unroll
        for (int delta = 16; delta; delta /= 2) {
            gt += __shfl_xor(gt, delta, 32);
            eq += __shfl_xor(eq, delta, 32);
        }
        eq += static_cast<unsigned>(top_k) - row.rank;
    }
    for (int base = first; base < end; base += 32) {
        const int j = base + lane;
        const unsigned key = j < end ? float_to_ordered_u32(scores[static_cast<std::size_t>(t) * stride + j]) : 0;
        const unsigned high = __ballot(j < end && key > threshold);
        const unsigned same = __ballot(j < end && key == threshold);
        if constexpr (Write) {
            const unsigned before = (1u << lane) - 1u;
            if (j < end && key >= threshold) {
                const unsigned dest = key > threshold ? gt + __popc(high & before)
                                                      : eq + __popc(same & before);
                if (dest < static_cast<unsigned>(top_k))
                    output[static_cast<std::size_t>(t) * top_k + dest] = j;
            }
        }
        gt += __popc(high);
        eq += __popc(same);
    }
    if constexpr (!Write) {
        if (!lane) {
            row.greater[wave] = gt;
            row.equal[wave] = eq;
        }
    }
}

// ---------------- MQA Attention (FP16 KV) ----------------

struct alignas(16) Half8 {
    __half x[8];
};

__launch_bounds__(256, 2) __global__
    void paired_mqa_kernel(const float* q,
                           const __half* k,
                           const __half* v,
                           const int* indices,
                           float* out,
                           int pos0,
                           int heads,
                           int top_k,
                           float scale) {
    const int t = static_cast<int>(blockIdx.y);
    const int wave = static_cast<int>(threadIdx.x) / 32;
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const std::size_t base = (static_cast<std::size_t>(t) * heads + 2 * static_cast<int>(blockIdx.x)) * kMqaDim;
    float query[2][8], acc[2][8] = {};
    float mx[2] = {-FLT_MAX, -FLT_MAX}, sum[2] = {};
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int d = 0; d < 8; ++d)
            query[h][d] = q[base + h * kMqaDim + lane * 8 + d] * scale;

    for (int i = wave; i < top_k; i += 8) {
        const int j = indices[static_cast<std::size_t>(t) * top_k + i];
        if (j < 0 || j > pos0 + t) continue;
        const std::size_t offset = static_cast<std::size_t>(j) * kMqaDim + lane * 8;
        Half8 key, value;
        __builtin_memcpy(&key, __builtin_assume_aligned(k + offset, 16), 16);
        __builtin_memcpy(&value, __builtin_assume_aligned(v + offset, 16), 16);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float dot = 0;
#pragma unroll
            for (int d = 0; d < 8; ++d)
                dot = fmaf(query[h][d], __half2float(key.x[d]), dot);
            const float score = wave32_sum(dot);
            const float next = fmaxf(mx[h], score);
            const float alpha = mx[h] == -FLT_MAX ? 0.f : __expf(mx[h] - next);
            const float p = __expf(score - next);
            sum[h] = fmaf(sum[h], alpha, p);
            mx[h] = next;
#pragma unroll
            for (int d = 0; d < 8; ++d)
                acc[h][d] = fmaf(acc[h][d], alpha, p * __half2float(value.x[d]));
        }
    }
    __shared__ float maxima[2][8], sums[2][8], partial[2][8][kMqaDim];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        if (!lane) {
            maxima[h][wave] = mx[h];
            sums[h][wave] = sum[h];
        }
#pragma unroll
        for (int d = 0; d < 8; ++d)
            partial[h][wave][d * 32 + lane] = acc[h][d];
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float peak = -FLT_MAX;
        for (int w = 0; w < 8; ++w) peak = fmaxf(peak, maxima[h][w]);
        float norm = 0, result = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float factor = sums[h][w] > 0 ? __expf(maxima[h][w] - peak) : 0.f;
            norm += sums[h][w] * factor;
            result = fmaf(partial[h][w][threadIdx.x], factor, result);
        }
        out[base + h * kMqaDim + lane * 8 + wave] = norm > 0 ? result * (1.f / norm) : 0.f;
    }
}

// kRowHeads: heads per row of q / out. With kRowHeads > kActiveHQ the kernel serves kActiveHQ
// neighbouring heads of a wider row; the launcher moves q and out to the first of them.
template <int kActiveHQ, int kRowHeads = kActiveHQ>
__launch_bounds__(128, 2) __global__
    void mqa_attention_wmma_f16_kernel(const float* __restrict__ q,
                                       const __half* __restrict__ k_cache,
                                       const __half* __restrict__ v_cache,
                                       const std::int32_t* __restrict__ topk_indices,
                                       float* __restrict__ out,
                                       int pos0,
                                       int n_tokens,
                                       int top_k,
                                       float scale) {
    static_assert(kActiveHQ == 16 || kActiveHQ == 8, "WMMA MQA supports 8 or 16 heads");
    static_assert(kRowHeads >= kActiveHQ && kRowHeads % kActiveHQ == 0);
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tokens) return;
    constexpr int kHQ = 16;
    constexpr int kHD = 256;
    constexpr int kBK = 64;
    constexpr int kQRow = 264;
    constexpr int kKRow = 136;
    constexpr int kVTRow = 72;
    constexpr int kPRow = 72;

    __shared__ alignas(16) _Float16 sh_q[kHQ * kQRow];
    __shared__ alignas(16) union {
        _Float16 k[kBK * kKRow];
        _Float16 vt[128 * kVTRow];
    } sh_kv;
    __shared__ alignas(16) _Float16 sh_p[kHQ * kPRow];
    __shared__ float sh_m[kHQ];
    __shared__ float sh_l[kHQ];
    __shared__ float sh_wm[kHQ][4];
    __shared__ float sh_wl[kHQ][4];
    __shared__ int sh_pos[kBK];
    __shared__ unsigned int sh_any[2];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int half = lane >> 4;
    const int k_loc = lane >> 3;
    const int d16 = lane & 7;

    const auto* q4 =
        reinterpret_cast<const float4*>(q + static_cast<std::size_t>(t) * kRowHeads * kHD);
    for (int i = tid; i < kHQ * (kHD / 4); i += 128) {
        const int h = i >> 6;
        const int d4 = i & 63;
        uint2 packed = make_uint2(0u, 0u);
        if (h < kActiveHQ) {
            const float4 v = q4[i];
            _Float16 h4[4] = {static_cast<_Float16>(v.x * scale),
                              static_cast<_Float16>(v.y * scale),
                              static_cast<_Float16>(v.z * scale),
                              static_cast<_Float16>(v.w * scale)};
            std::memcpy(&packed, h4, 8);
        }
        *reinterpret_cast<uint2*>(sh_q + h * kQRow + d4 * 4) = packed;
    }
    if (tid < kHQ) {
        sh_m[tid] = -FLT_MAX;
        sh_l[tid] = 0.0f;
    }
    __syncthreads();

    const int valid_kv = pos0 + t + 1;
    const bool sparse = (topk_indices != nullptr);
    const int n_keys = sparse ? top_k : valid_kv;
    const std::int32_t* idx_row =
        sparse ? (topk_indices + static_cast<std::size_t>(t) * top_k) : nullptr;

    IdxFloatx8 o_acc[4] = {};

    for (int k0 = 0; k0 < n_keys; k0 += kBK) {
        const int cnt = min(kBK, n_keys - k0);
        if (tid < kBK) {
            int p = -1;
            if (tid < cnt) {
                p = sparse ? idx_row[k0 + tid] : (k0 + tid);
                if (p < 0 || p >= valid_kv) p = -1;
            }
            sh_pos[tid] = p;
            const unsigned int ballot = static_cast<unsigned int>(__ballot(p >= 0));
            if (lane == 0) sh_any[wave] = ballot;
        }
        __syncthreads();
        if ((sh_any[0] | sh_any[1]) == 0u) {
            if (k0 + kBK < n_keys) __syncthreads();
            continue;
        }

        IdxFloatx8 s_acc = {};
        for (int kh = 0; kh < 2; ++kh) {
            if (kh > 0) __syncthreads();
#pragma unroll 1
            for (int kb = 0; kb < kBK; kb += 16) {
                const int ki = kb + wave * 4 + k_loc;
                const int p = sh_pos[ki];
                uint4 lo8 = make_uint4(0u, 0u, 0u, 0u);
                uint4 hi8 = make_uint4(0u, 0u, 0u, 0u);
                if (p >= 0) {
                    const auto* kp = reinterpret_cast<const uint4*>(
                        k_cache + static_cast<std::size_t>(p) * kHD + kh * 128 + d16 * 16);
                    lo8 = kp[0];
                    hi8 = kp[1];
                }
                _Float16* dst = sh_kv.k + ki * kKRow + d16 * 16;
                *reinterpret_cast<uint4*>(dst) = lo8;
                *reinterpret_cast<uint4*>(dst + 8) = hi8;
            }
            __syncthreads();

#pragma unroll 1
            for (int kc = 0; kc < 8; ++kc) {
                const IdxF16x16 qa = load_f16x16(sh_q + l16 * kQRow + kh * 128 + kc * 16);
                const IdxF16x16 kb_frag =
                    load_f16x16(sh_kv.k + (wave * 16 + l16) * kKRow + kc * 16);
                s_acc = idx_wmma_f16(qa, kb_frag, s_acc);
            }
        }

        const int ki = wave * 16 + l16;
        const bool key_valid = (sh_pos[ki] >= 0);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float sv = key_valid ? s_acc[r] : -FLT_MAX;
            s_acc[r] = sv;
            float wm = sv;
            wm = fmaxf(wm, __shfl_xor(wm, 1, 32));
            wm = fmaxf(wm, __shfl_xor(wm, 2, 32));
            wm = fmaxf(wm, __shfl_xor(wm, 4, 32));
            wm = fmaxf(wm, __shfl_xor(wm, 8, 32));
            if (l16 == 0) {
                sh_wm[2 * r + half][wave] = wm;
            }
        }
        __syncthreads();

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int h = 2 * r + half;
            const float tile_m = fmaxf(fmaxf(sh_wm[h][0], sh_wm[h][1]),
                                       fmaxf(sh_wm[h][2], sh_wm[h][3]));
            const float m_old = sh_m[h];
            const float m_new = fmaxf(m_old, tile_m);
            const bool has_any = (m_new > -FLT_MAX * 0.5f);
            const float p = (has_any && key_valid) ? __expf(s_acc[r] - m_new) : 0.0f;
            sh_p[h * kPRow + ki] = static_cast<_Float16>(p);
            float wl = p;
            wl += __shfl_xor(wl, 1, 32);
            wl += __shfl_xor(wl, 2, 32);
            wl += __shfl_xor(wl, 4, 32);
            wl += __shfl_xor(wl, 8, 32);
            if (l16 == 0) {
                sh_wl[h][wave] = wl;
            }
            if (k0 > 0 && r < (kActiveHQ / 2)) {
                const float alpha =
                    (has_any && m_old > -FLT_MAX * 0.5f) ? __expf(m_old - m_new) : 0.0f;
                o_acc[0][r] *= alpha;
                o_acc[1][r] *= alpha;
                o_acc[2][r] *= alpha;
                o_acc[3][r] *= alpha;
            }
        }
        __syncthreads();

        if (tid < kHQ) {
            const float tile_m = fmaxf(fmaxf(sh_wm[tid][0], sh_wm[tid][1]),
                                       fmaxf(sh_wm[tid][2], sh_wm[tid][3]));
            const float m_old = sh_m[tid];
            const float m_new = fmaxf(m_old, tile_m);
            const bool has_any = (m_new > -FLT_MAX * 0.5f);
            const float alpha =
                (has_any && m_old > -FLT_MAX * 0.5f) ? __expf(m_old - m_new) : 0.0f;
            const float tl = sh_wl[tid][0] + sh_wl[tid][1] + sh_wl[tid][2] + sh_wl[tid][3];
            sh_m[tid] = m_new;
            sh_l[tid] = fmaf(sh_l[tid], alpha, tl);
        }

        const int k_odd = k_loc & 1;
        for (int vh = 0; vh < 2; ++vh) {
            if (vh > 0) __syncthreads();
#pragma unroll 1
            for (int kb = 0; kb < kBK; kb += 16) {
                const int ki = kb + wave * 4 + k_loc;
                const int ki_even = ki & ~1;
                const int p = sh_pos[ki];
                std::uint32_t w[8] = {};
                if (p >= 0) {
                    const auto* vp = reinterpret_cast<const uint4*>(
                        v_cache + static_cast<std::size_t>(p) * kHD + vh * 128 + d16 * 16);
                    const uint4 v0 = vp[0];
                    const uint4 v1 = vp[1];
                    w[0] = v0.x;
                    w[1] = v0.y;
                    w[2] = v0.z;
                    w[3] = v0.w;
                    w[4] = v1.x;
                    w[5] = v1.y;
                    w[6] = v1.z;
                    w[7] = v1.w;
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int jr = (j + d16) & 7;
                    const std::uint32_t mine = w[jr];
                    const std::uint32_t other =
                        static_cast<std::uint32_t>(__shfl_xor(static_cast<int>(mine), 8, 32));
                    const std::uint32_t packed = k_odd ? device_perm(mine, other, 0x07060302u)
                                                       : device_perm(other, mine, 0x05040100u);
                    *reinterpret_cast<std::uint32_t*>(
                        sh_kv.vt + (d16 * 16 + jr * 2 + k_odd) * kVTRow + ki_even) = packed;
                }
            }
            __syncthreads();

#pragma unroll 1
            for (int kt = 0; kt < 4; ++kt) {
                const IdxF16x16 pa = load_f16x16(sh_p + l16 * kPRow + kt * 16);
                const IdxF16x16 vb0 =
                    load_f16x16(sh_kv.vt + (wave * 32 + l16) * kVTRow + kt * 16);
                const IdxF16x16 vb1 =
                    load_f16x16(sh_kv.vt + (wave * 32 + 16 + l16) * kVTRow + kt * 16);
                if (vh == 0) {
                    o_acc[0] = idx_wmma_f16(pa, vb0, o_acc[0]);
                    o_acc[1] = idx_wmma_f16(pa, vb1, o_acc[1]);
                } else {
                    o_acc[2] = idx_wmma_f16(pa, vb0, o_acc[2]);
                    o_acc[3] = idx_wmma_f16(pa, vb1, o_acc[3]);
                }
            }
        }
        if (k0 + kBK < n_keys) __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < (kActiveHQ / 2); ++r) {
        const int h = 2 * r + half;
        const float lv = sh_l[h];
        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
        const int cols[4] = {wave * 32 + l16, wave * 32 + 16 + l16,
                             128 + wave * 32 + l16, 128 + wave * 32 + 16 + l16};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            out[(static_cast<std::size_t>(t) * kRowHeads + h) * kHD + cols[u]] = o_acc[u][r] * inv_l;
        }
    }
}

// kRowHeads: heads per row of q and per scratch slot group. With kRowHeads > kHQ, grid z walks the
// groups of kHQ heads.
template <int kHQ, int kRowHeads = kHQ>
__launch_bounds__(256) __global__
    void mqa_attention_split_kv_kernel(const float* __restrict__ q,
                                       const __half* __restrict__ k_cache,
                                       const __half* __restrict__ v_cache,
                                       const std::int32_t* __restrict__ topk_indices,
                                       int pos0,
                                       int n_tokens,
                                       int top_k,
                                       int chunk_size,
                                       float scale,
                                       float* __restrict__ scratch) {
    static_assert(kHQ == 16 || kHQ == 8, "split-KV MQA supports 8 or 16 heads");
    static_assert(kRowHeads >= kHQ && kRowHeads % kHQ == 0 &&
                  kRowHeads <= MqaSplitScratch::kHeads);
    constexpr int kHD = 256;
    constexpr int kSub = 256 / kHQ;
    constexpr int kVecs = (kHD / 4) / kSub;
    constexpr int kTileK = 4;
    __shared__ float4 sh_k[kTileK][kHD / 4];
    __shared__ float4 sh_v[kTileK][kHD / 4];
    __shared__ int sh_pos[kTileK];

    const int c = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (t >= n_tokens) return;
    const int tid = static_cast<int>(threadIdx.x);
    int h = (kHQ == 16) ? (tid >> 4) : (tid >> 5);
    if constexpr (kRowHeads != kHQ) h += static_cast<int>(blockIdx.z) * kHQ;
    const int sub = tid & (kSub - 1);
    const int lb = tid >> 6;
    const int ld4 = tid & 63;

    const int valid_kv = pos0 + t + 1;
    const bool sparse = (topk_indices != nullptr);
    const int n_keys = sparse ? top_k : valid_kv;
    const int k0 = c * chunk_size;
    const int k1 = min(k0 + chunk_size, n_keys);

    const std::size_t slot_stride = static_cast<std::size_t>(kRowHeads) * (kHD + 2);
    float* out_slot =
        scratch +
        (static_cast<std::size_t>(t) * MqaSplitScratch::kMaxChunks + c) * slot_stride +
        static_cast<std::size_t>(h) * (kHD + 2);
    if (k0 >= k1) {
        if (sub == 0) {
            out_slot[kHD] = -FLT_MAX;
            out_slot[kHD + 1] = 0.0f;
        }
        return;
    }

    const auto* qh4 =
        reinterpret_cast<const float4*>(q + (static_cast<std::size_t>(t) * kRowHeads + h) * kHD);
    float4 qreg[kVecs];
    float4 oreg[kVecs];
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
        const float4 qv = qh4[j * kSub + sub];
        qreg[j] = make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);
        oreg[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float m = -FLT_MAX;
    float l = 0.0f;
    const std::int32_t* idx_row =
        sparse ? (topk_indices + static_cast<std::size_t>(t) * top_k) : nullptr;

    for (int ki0 = k0; ki0 < k1; ki0 += kTileK) {
        const int cnt = min(kTileK, k1 - ki0);
        if (lb < cnt) {
            int p = sparse ? idx_row[ki0 + lb] : (ki0 + lb);
            if (p < 0 || p >= valid_kv) p = -1;
            if (ld4 == 0) sh_pos[lb] = p;
            if (p >= 0) {
                const std::size_t off = static_cast<std::size_t>(p) * kHD + ld4 * 4;
                const uint2 k2 = *reinterpret_cast<const uint2*>(k_cache + off);
                const uint2 v2 = *reinterpret_cast<const uint2*>(v_cache + off);
                __half2 kh0, kh1, vh0, vh1;
                std::memcpy(&kh0, &k2.x, 4);
                std::memcpy(&kh1, &k2.y, 4);
                std::memcpy(&vh0, &v2.x, 4);
                std::memcpy(&vh1, &v2.y, 4);
                const float2 kf0 = __half22float2(kh0);
                const float2 kf1 = __half22float2(kh1);
                const float2 vf0 = __half22float2(vh0);
                const float2 vf1 = __half22float2(vh1);
                sh_k[lb][ld4] = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
                sh_v[lb][ld4] = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
            }
        }
        __syncthreads();

        for (int b = 0; b < cnt; ++b) {
            if (sh_pos[b] < 0) continue;
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < kVecs; ++j) {
                const float4 kv = sh_k[b][j * kSub + sub];
                dot = fmaf(qreg[j].x, kv.x, dot);
                dot = fmaf(qreg[j].y, kv.y, dot);
                dot = fmaf(qreg[j].z, kv.z, dot);
                dot = fmaf(qreg[j].w, kv.w, dot);
            }
            dot += __shfl_xor(dot, 1, 32);
            dot += __shfl_xor(dot, 2, 32);
            dot += __shfl_xor(dot, 4, 32);
            dot += __shfl_xor(dot, 8, 32);
            if constexpr (kSub == 32) {
                dot += __shfl_xor(dot, 16, 32);
            }

            const float nm = fmaxf(m, dot);
            const float alpha = (m == -FLT_MAX) ? 0.0f : __expf(m - nm);
            const float p = __expf(dot - nm);
            l = fmaf(l, alpha, p);
#pragma unroll
            for (int j = 0; j < kVecs; ++j) {
                const float4 vv = sh_v[b][j * kSub + sub];
                oreg[j].x = fmaf(p, vv.x, oreg[j].x * alpha);
                oreg[j].y = fmaf(p, vv.y, oreg[j].y * alpha);
                oreg[j].z = fmaf(p, vv.z, oreg[j].z * alpha);
                oreg[j].w = fmaf(p, vv.w, oreg[j].w * alpha);
            }
            m = nm;
        }
        if (ki0 + kTileK < k1) __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
        const int d0 = (j * kSub + sub) * 4;
        out_slot[d0 + 0] = oreg[j].x;
        out_slot[d0 + 1] = oreg[j].y;
        out_slot[d0 + 2] = oreg[j].z;
        out_slot[d0 + 3] = oreg[j].w;
    }
    if (sub == 0) {
        out_slot[kHD] = m;
        out_slot[kHD + 1] = l;
    }
}

template <int kHQ>
__launch_bounds__(256) __global__
    void mqa_attention_split_merge_kernel(const float* __restrict__ scratch,
                                          int n_chunks,
                                          float* __restrict__ out) {
    static_assert(kHQ == 32 || kHQ == 16 || kHQ == 8, "split-merge MQA supports 8, 16 or 32 heads");
    constexpr int kHD = 256;
    const int h = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    const std::size_t slot_stride = static_cast<std::size_t>(kHQ) * (kHD + 2);
    const float* base =
        scratch +
        static_cast<std::size_t>(t) * MqaSplitScratch::kMaxChunks * slot_stride +
        static_cast<std::size_t>(h) * (kHD + 2);

    float m = -FLT_MAX;
    for (int c = 0; c < n_chunks; ++c) {
        const float mc = base[static_cast<std::size_t>(c) * slot_stride + kHD];
        if (mc > m) m = mc;
    }
    float l = 0.0f;
    float acc = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const float* sl = base + static_cast<std::size_t>(c) * slot_stride;
        const float mc = sl[kHD];
        const float lc = sl[kHD + 1];
        if (lc > 0.0f) {
            const float w = expf(mc - m);
            l = fmaf(lc, w, l);
            acc = fmaf(sl[d], w, acc);
        }
    }
    out[(static_cast<std::size_t>(t) * kHQ + h) * kHD + d] = (l > 0.0f) ? (acc / l) : 0.0f;
}

__launch_bounds__(256, 2) __global__
    void mqa_attention_kernel(const float* __restrict__ q,
                              const __half* __restrict__ k_cache,
                              const __half* __restrict__ v_cache,
                              const std::int32_t* __restrict__ topk_indices,
                              float* __restrict__ out,
                              int pos0,
                              int n_tokens,
                              int n_heads,
                              int top_k,
                              float scale) {
    const int h = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (h >= n_heads || t >= n_tokens) return;

    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);

    const float* q_ptr = q + (static_cast<std::size_t>(t) * n_heads + h) * kMqaDim;

    float q_reg[kMqaElemPerLane];
    float o_reg[kMqaElemPerLane];
#pragma unroll
    for (int m = 0; m < kMqaElemPerLane; ++m) {
        q_reg[m] = q_ptr[m * 32 + lane] * scale;
        o_reg[m] = 0.0f;
    }

    const int valid_kv = pos0 + t + 1;
    const bool sparse = (topk_indices != nullptr);
    const int n_keys = sparse ? top_k : valid_kv;
    const std::int32_t* idx_row =
        sparse ? (topk_indices + static_cast<std::size_t>(t) * top_k) : nullptr;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;

    for (int idx = wave; idx < n_keys; idx += 8) {
        const int kv_pos = sparse ? idx_row[idx] : idx;
        if (kv_pos < 0 || kv_pos >= valid_kv) continue;

        const __half* k_ptr = k_cache + static_cast<std::size_t>(kv_pos) * kMqaDim;
        const __half* v_ptr = v_cache + static_cast<std::size_t>(kv_pos) * kMqaDim;

        float dot = 0.0f;
#pragma unroll
        for (int m = 0; m < kMqaElemPerLane; ++m) {
            dot = fmaf(q_reg[m], __half2float(k_ptr[m * 32 + lane]), dot);
        }
        const float score = wave32_sum(dot);

        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - m_new);
        const float p = __expf(score - m_new);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = m_new;

#pragma unroll
        for (int m = 0; m < kMqaElemPerLane; ++m) {
            o_reg[m] = fmaf(o_reg[m], alpha, p * __half2float(v_ptr[m * 32 + lane]));
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][kMqaDim];

    if (lane == 0) {
        s_m[wave] = m_max;
        s_l[wave] = l_sum;
    }
#pragma unroll
    for (int m = 0; m < kMqaElemPerLane; ++m) {
        s_o[wave][m * 32 + lane] = o_reg[m];
    }
    __syncthreads();

    float g_max = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        g_max = fmaxf(g_max, s_m[w]);
    }

    float g_l = 0.0f;
    float w_scale[8];
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        w_scale[w] =
            (s_l[w] > 0.0f && s_m[w] > -FLT_MAX * 0.5f) ? __expf(s_m[w] - g_max) : 0.0f;
        g_l += s_l[w] * w_scale[w];
    }

    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    const int d_idx = static_cast<int>(threadIdx.x);
    float o_final = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        o_final = fmaf(s_o[w][d_idx], w_scale[w], o_final);
    }
    out[(static_cast<std::size_t>(t) * n_heads + h) * kMqaDim + d_idx] = o_final * inv_l;
}

// ---------------- Native FP8 (E4M3 + UE8M0) KV & Indexer-K Cache ----------------

__device__ __forceinline__ void ue8m0_from_amax(float amax,
                                                float amax_floor,
                                                float* scale_out,
                                                float* qscale_out) {
    ue8m0_scale_from_amax(amax, amax_floor, scale_out, qscale_out);
}

__device__ __forceinline__ std::uint8_t f32_to_e4m3_byte(float x) {
    const float clamped = fminf(fmaxf(x, -kFp8E4m3Max), kFp8E4m3Max);
    const std::uint32_t u = __float_as_uint(clamped);
    const std::uint32_t sign = (u >> 24) & 0x80u;
    const std::uint32_t mag = u & 0x7FFFFFFFu;
    if (mag < 0x3C800000u) {
        return static_cast<std::uint8_t>(
            sign | static_cast<std::uint32_t>(rintf(__uint_as_float(mag) * 512.0f)));
    }
    const std::uint32_t rounded = (mag + 0x7FFFFu + ((mag >> 20) & 1u)) & 0xFFF00000u;
    return static_cast<std::uint8_t>(sign | ((rounded - (120u << 23)) >> 20));
}

__device__ __forceinline__ float e4m3_to_f32(std::uint32_t c) {
    const std::uint32_t mag = c & 0x7Fu;
    const std::uint32_t sign = (c & 0x80u) << 24;
    const std::uint32_t normal = (mag << 20) + (120u << 23);
    const std::uint32_t sub = __float_as_uint(static_cast<float>(mag) * 0.001953125f);
    return __uint_as_float(sign | ((mag >> 3) ? normal : sub));
}

__device__ __forceinline__ _Float16 e4m3_to_f16(std::uint32_t c) {
    static constexpr std::uint16_t kSub[8] = {
        0x0000u, 0x1800u, 0x1C00u, 0x1E00u, 0x2000u, 0x2100u, 0x2200u, 0x2300u};
    const std::uint32_t mag = c & 0x7Fu;
    const std::uint16_t bits = static_cast<std::uint16_t>(
        ((c & 0x80u) << 8) | (mag >= 8u ? ((mag << 7) + 0x2000u) : kSub[mag]));
    _Float16 h;
    std::memcpy(&h, &bits, 2);
    return h;
}

__device__ __forceinline__ std::uint32_t fp8_kv_scale_s2(float sc) {
#if !defined(__HIP_DEVICE_COMPILE__)
    (void)sc;
    return 0xFFFFFFFFu;
#else
    const std::uint32_t bits = __float_as_uint(sc);
    const std::uint32_t e = (bits >> 23) & 0xFFu;
    if (__builtin_expect((bits & 0x807FFFFFu) != 0u || e == 94u || e > 134u, 0)) {
        return 0xFFFFFFFFu;
    }
    const std::uint32_t h16 =
        (e >= 105u) ? ((e - 104u) << 10) : ((e >= 95u) ? (1u << (e - 95u)) : 0u);
    return h16 | (h16 << 16);
#endif
}

__device__ __forceinline__ uint2 decode_fp8x4_f16_fast(std::uint32_t b4, std::uint32_t s2_bits) {
#if defined(__HIP_DEVICE_COMPILE__)
    const std::uint32_t u0 = device_perm(0u, b4, 0x0C010C00u);
    const std::uint32_t u1 = device_perm(0u, b4, 0x0C030C02u);
    const std::uint32_t h0_bits = ((u0 << 8) & 0x80008000u) | ((u0 << 7) & 0x3F803F80u);
    const std::uint32_t h1_bits = ((u1 << 8) & 0x80008000u) | ((u1 << 7) & 0x3F803F80u);
    __half2 h0, h1, s2;
    std::memcpy(&h0, &h0_bits, 4);
    std::memcpy(&h1, &h1_bits, 4);
    std::memcpy(&s2, &s2_bits, 4);
    h0 = __hmul2(h0, s2);
    h1 = __hmul2(h1, s2);
    uint2 r;
    std::memcpy(&r.x, &h0, 4);
    std::memcpy(&r.y, &h1, 4);
    return r;
#else
    (void)b4;
    (void)s2_bits;
    return make_uint2(0u, 0u);
#endif
}

__device__ __forceinline__ uint2 decode_fp8x4_f16_slow(std::uint32_t b4, float sc) {
    const _Float16 h[4] = {
        static_cast<_Float16>(e4m3_to_f32(b4 & 0xFFu) * sc),
        static_cast<_Float16>(e4m3_to_f32((b4 >> 8) & 0xFFu) * sc),
        static_cast<_Float16>(e4m3_to_f32((b4 >> 16) & 0xFFu) * sc),
        static_cast<_Float16>(e4m3_to_f32(b4 >> 24) * sc)};
    uint2 r;
    std::memcpy(&r, h, 8);
    return r;
}

__launch_bounds__(128, 4) __global__
    void kv_cache_append_fp8_kernel(const float* __restrict__ k_in,
                                    const float* __restrict__ v_in,
                                    std::uint8_t* __restrict__ kv_cache,
                                    int pos0,
                                    int n_tokens) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tokens) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_wm[4];

    std::uint8_t* row = kv_cache + static_cast<std::size_t>(pos0 + t) * kFp8KvRowBytes;
    float* scales = reinterpret_cast<float*>(row + 512u);
    const float* srcs[2] = {k_in + static_cast<std::size_t>(t) * 256u,
                            v_in + static_cast<std::size_t>(t) * 256u};
    for (int part = 0; part < 2; ++part) {
        for (int g = 0; g < 2; ++g) {
            const float val = srcs[part][g * 128 + tid];
            const float wm = wave32_max(fabsf(val));
            if (lane == 0) s_wm[wave] = wm;
            __syncthreads();
            const float amax = fmaxf(fmaxf(s_wm[0], s_wm[1]), fmaxf(s_wm[2], s_wm[3]));
            float sc = 0.0f;
            float qsc = 0.0f;
            ue8m0_from_amax(amax, 0.0f, &sc, &qsc);
            row[part * 256 + g * 128 + tid] = f32_to_e4m3_byte(val * qsc);
            if (tid == 0) scales[part * 2 + g] = sc;
            __syncthreads();
        }
    }
}

__launch_bounds__(128, 4) __global__
    void idx_cache_append_fp8_kernel(const float* __restrict__ k_idx,
                                     std::uint8_t* __restrict__ idx_k_cache,
                                     int pos0,
                                     int n_tokens) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tokens) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_wm[4];

    const float val = k_idx[static_cast<std::size_t>(t) * 128u + tid];
    const float wm = wave32_max(fabsf(val));
    if (lane == 0) s_wm[wave] = wm;
    __syncthreads();
    const float amax = fmaxf(fmaxf(s_wm[0], s_wm[1]), fmaxf(s_wm[2], s_wm[3]));
    float sc = 0.0f;
    float qsc = 0.0f;
    ue8m0_from_amax(amax, kFp8IdxAmaxFloor, &sc, &qsc);
    std::uint8_t* row = idx_k_cache + static_cast<std::size_t>(pos0 + t) * kFp8IdxRowBytes;
    row[tid] = f32_to_e4m3_byte(val * qsc);
    if (tid == 0) *reinterpret_cast<float*>(row + 128u) = sc;
}

__launch_bounds__(256, 2) __global__
    void indexer_score_fp8_kernel(const float* __restrict__ q_idx,
                                  const float* __restrict__ w_idx,
                                  const std::uint8_t* __restrict__ idx_k_cache,
                                  float* __restrict__ scores,
                                  int pos0,
                                  int n_tokens,
                                  int idx_heads,
                                  int idx_dim,
                                  int max_kv_len) {
    const int t = static_cast<int>(blockIdx.y);
    if (t >= n_tokens) return;
    const int valid_kv = pos0 + t + 1;
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int j = static_cast<int>(blockIdx.x) * 8 + wave;
    if (j >= max_kv_len) return;

    if (j >= valid_kv) {
        if (lane == 0) {
            scores[static_cast<std::size_t>(t) * max_kv_len + j] = -FLT_MAX;
        }
        return;
    }

    const float scale = rsqrtf(static_cast<float>(idx_heads * idx_dim));
    const std::uint8_t* row = idx_k_cache + static_cast<std::size_t>(j) * kFp8IdxRowBytes;
    float ks = 0.0f;
    std::memcpy(&ks, row + 128u, sizeof(float));
    std::uint32_t k4 = 0u;
    std::memcpy(&k4, row + lane * 4, 4);
    const float kv0 = e4m3_to_f32(k4 & 0xFFu);
    const float kv1 = e4m3_to_f32((k4 >> 8) & 0xFFu);
    const float kv2 = e4m3_to_f32((k4 >> 16) & 0xFFu);
    const float kv3 = e4m3_to_f32(k4 >> 24);

    const float* qt = q_idx + static_cast<std::size_t>(t) * idx_heads * idx_dim;
    const float* wt = w_idx + static_cast<std::size_t>(t) * idx_heads;

    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        float4 qv;
        std::memcpy(&qv, qt + static_cast<std::size_t>(h) * idx_dim + lane * 4, sizeof(float4));
        float dot = fmaf(qv.x, kv0, fmaf(qv.y, kv1, fmaf(qv.z, kv2, qv.w * kv3)));
        dot = wave32_sum(dot);
        total = fmaf(fmaxf(dot, 0.0f), wt[h] * scale, total);
    }
    if (lane == 0) {
        scores[static_cast<std::size_t>(t) * max_kv_len + j] = total * ks;
    }
}

template <int Queries, int H = 4>
__launch_bounds__(256, 2) __global__
    void indexer_score_fp8_dec_kernel(const float* __restrict__ q,
                                      const float* __restrict__ weights,
                                      const std::uint8_t* __restrict__ keys_fp8,
                                      float* __restrict__ scores,
                                      int pos0,
                                      int n,
                                      int stride) {
    static_assert(H == 4 || H == 8, "indexer heads");
    constexpr int kHShift = (H == 4) ? 2 : 3;
    const int start = static_cast<int>(blockIdx.y) * Queries;
    const int nt = min(Queries, n - start);
    if (nt <= 0) return;

    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int n_tiles = (stride + 7) >> 3;
    const int per = (n_tiles + static_cast<int>(gridDim.x) - 1) / static_cast<int>(gridDim.x);
    const int t_lo = static_cast<int>(blockIdx.x) * per;
    if (t_lo >= n_tiles) return;
    const int t_hi = min(t_lo + per, n_tiles);

    const float scale = rsqrtf(static_cast<float>(H * 128));
    float4 qreg[H];
    float wreg[H];
    __shared__ float sh_q[Queries][H][128];
    __shared__ float sh_w[Queries][H];

    if constexpr (Queries == 1) {
#pragma unroll
        for (int h = 0; h < H; ++h) {
            qreg[h] = *reinterpret_cast<const float4*>(
                q + (static_cast<std::size_t>(start) * H + h) * 128 + lane * 4);
            wreg[h] = weights[static_cast<std::size_t>(start) * H + h] * scale;
        }
    } else {
        for (int i = static_cast<int>(threadIdx.x); i < nt * H * 32; i += 256) {
            const int u = i >> (kHShift + 5);
            const int h = (i >> 5) & (H - 1);
            const int l = i & 31;
            const float4 qv = *reinterpret_cast<const float4*>(
                q + (static_cast<std::size_t>(start + u) * H + h) * 128 + l * 4);
            *reinterpret_cast<float4*>(&sh_q[u][h][l * 4]) = qv;
        }
        if (static_cast<int>(threadIdx.x) < nt * H) {
            const int u = static_cast<int>(threadIdx.x) >> kHShift;
            const int h = static_cast<int>(threadIdx.x) & (H - 1);
            sh_w[u][h] = weights[static_cast<std::size_t>(start + u) * H + h] * scale;
        }
        __syncthreads();
    }

    for (int tile = t_lo; tile < t_hi; ++tile) {
        const int j = tile * 8 + wave;
        if (j >= stride) break;
        if (j >= pos0 + start + nt) {
            if (lane == 0) {
#pragma unroll
                for (int u = 0; u < Queries; ++u) {
                    if (u < nt) {
                        scores[static_cast<std::size_t>(start + u) * stride + j] = -FLT_MAX;
                    }
                }
            }
            continue;
        }

        const std::uint8_t* row = keys_fp8 + static_cast<std::size_t>(j) * kFp8IdxRowBytes;
        const float ks = *reinterpret_cast<const float*>(row + 128u);
        std::uint32_t k4 = 0u;
        std::memcpy(&k4, row + lane * 4, 4);
        const float kv0 = e4m3_to_f32(k4 & 0xFFu);
        const float kv1 = e4m3_to_f32((k4 >> 8) & 0xFFu);
        const float kv2 = e4m3_to_f32((k4 >> 16) & 0xFFu);
        const float kv3 = e4m3_to_f32(k4 >> 24);

#pragma unroll
        for (int u = 0; u < Queries; ++u) {
            if (u >= nt) break;
            const int t = start + u;
            if (j > pos0 + t) {
                if (lane == 0) {
                    scores[static_cast<std::size_t>(t) * stride + j] = -FLT_MAX;
                }
                continue;
            }
            float total = 0.0f;
#pragma unroll
            for (int h = 0; h < H; ++h) {
                float4 qv;
                float wh;
                if constexpr (Queries == 1) {
                    qv = qreg[h];
                    wh = wreg[h];
                } else {
                    qv = *reinterpret_cast<const float4*>(&sh_q[u][h][lane * 4]);
                    wh = sh_w[u][h];
                }
                float dot = fmaf(qv.x, kv0, fmaf(qv.y, kv1, fmaf(qv.z, kv2, qv.w * kv3)));
                dot = wave32_sum(dot);
                total = fmaf(fmaxf(dot, 0.0f), wh, total);
            }
            if (lane == 0) {
                scores[static_cast<std::size_t>(t) * stride + j] = total * ks;
            }
        }
    }
}

template <int H = 4>
__launch_bounds__(128, 3) __global__
    void indexer_score_wmma_fp8_kernel(const float* __restrict__ q,
                                       const float* __restrict__ weights,
                                       const std::uint8_t* __restrict__ keys_fp8,
                                       float* __restrict__ scores,
                                       int pos0,
                                       int n,
                                       int stride) {
    const int k_base = static_cast<int>(blockIdx.x) * 32;
    const int q_base = static_cast<int>(blockIdx.y) * 32;
    if (k_base >= stride || q_base >= n) return;

    const int q_cnt = min(32, n - q_base);
    const int k_max_valid = min(pos0 + q_base + q_cnt, stride);

    const int tid = static_cast<int>(threadIdx.x);
    if (k_base >= k_max_valid) {
        const int k_cnt = min(32, stride - k_base);
        for (int idx = tid; idx < q_cnt * k_cnt; idx += 128) {
            const int u = idx / k_cnt;
            const int k = idx % k_cnt;
            scores[static_cast<std::size_t>(q_base + u) * stride + k_base + k] = -FLT_MAX;
        }
        return;
    }
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int l16 = lane & 15;
    const int half = lane >> 4;

    __shared__ alignas(16) _Float16 sK[32][136];
    __shared__ alignas(16) _Float16 sQ[32][136];
    __shared__ float sKs[32];

    for (int k = wave; k < 32; k += 4) {
        const int gk = k_base + k;
        _Float16 h4[4];
        if (gk < k_max_valid) {
            const std::uint8_t* row = keys_fp8 + static_cast<std::size_t>(gk) * kFp8IdxRowBytes;
            std::uint32_t k4 = 0u;
            std::memcpy(&k4, row + lane * 4, 4);
            h4[0] = e4m3_to_f16(k4 & 0xFFu);
            h4[1] = e4m3_to_f16((k4 >> 8) & 0xFFu);
            h4[2] = e4m3_to_f16((k4 >> 16) & 0xFFu);
            h4[3] = e4m3_to_f16(k4 >> 24);
            if (lane == 0) sKs[k] = *reinterpret_cast<const float*>(row + 128u);
        } else {
            h4[0] = static_cast<_Float16>(0.0f);
            h4[1] = static_cast<_Float16>(0.0f);
            h4[2] = static_cast<_Float16>(0.0f);
            h4[3] = static_cast<_Float16>(0.0f);
            if (lane == 0) sKs[k] = 0.0f;
        }
        uint2 packed;
        std::memcpy(&packed, h4, 8);
        *reinterpret_cast<uint2*>(&sK[k][lane * 4]) = packed;
    }

    const float scale = rsqrtf(static_cast<float>(H * 128));
    IdxFloatx8 total = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int h = 0; h < H; ++h) {
        for (int idx = tid; idx < 32 * 32; idx += 128) {
            const int u = idx >> 5;
            const int c4 = (idx & 31) << 2;
            _Float16* dst = &sQ[u][c4];
            if (u < q_cnt) {
                const float4 qv = *reinterpret_cast<const float4*>(
                    q + (static_cast<std::size_t>(q_base + u) * H + h) * 128 + c4);
                dst[0] = static_cast<_Float16>(qv.x);
                dst[1] = static_cast<_Float16>(qv.y);
                dst[2] = static_cast<_Float16>(qv.z);
                dst[3] = static_cast<_Float16>(qv.w);
            } else {
                dst[0] = static_cast<_Float16>(0.f);
                dst[1] = static_cast<_Float16>(0.f);
                dst[2] = static_cast<_Float16>(0.f);
                dst[3] = static_cast<_Float16>(0.f);
            }
        }
        __syncthreads();

        IdxFloatx8 dot = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const _Float16* q_row = &sQ[wm * 16 + l16][0];
        const _Float16* k_row = &sK[wn * 16 + l16][0];
#pragma unroll 1
        for (int k0 = 0; k0 < 128; k0 += 16) {
            const IdxF16x16 a = load_f16x16(q_row + k0);
            const IdxF16x16 b = load_f16x16(k_row + k0);
            dot = idx_wmma_f16(a, b, dot);
        }

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int u = wm * 16 + 2 * r + half;
            if (u < q_cnt) {
                const float w = weights[(q_base + u) * H + h] * scale;
                total[r] = fmaf(fmaxf(dot[r], 0.f), w, total[r]);
            }
        }
        __syncthreads();
    }

    const int gk = k_base + wn * 16 + l16;
    if (gk < stride) {
        const float ks = sKs[wn * 16 + l16];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int u = wm * 16 + 2 * r + half;
            if (u < q_cnt) {
                const int t = q_base + u;
                scores[static_cast<std::size_t>(t) * stride + gk] =
                    (gk <= pos0 + t) ? (total[r] * ks) : -FLT_MAX;
            }
        }
    }
}

// kRowHeads: see mqa_attention_wmma_f16_kernel.
template <int kActiveHQ, int kRowHeads = kActiveHQ>
__launch_bounds__(256, 2) __global__
    void mqa_attention_wmma_fp8_kernel(const float* __restrict__ q,
                                       const std::uint8_t* __restrict__ kv_cache,
                                       const std::int32_t* __restrict__ topk_indices,
                                       float* __restrict__ out,
                                       int pos0,
                                       int n_tokens,
                                       int top_k,
                                       float scale) {
    static_assert(kActiveHQ == 16 || kActiveHQ == 8, "WMMA FP8 MQA supports 8 or 16 heads");
    static_assert(kRowHeads >= kActiveHQ && kRowHeads % kActiveHQ == 0);
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tokens) return;
    constexpr int kHQ = 16;
    constexpr int kHD = 256;
    constexpr int kBK = 64;
    constexpr int kQRow = 264;
    constexpr int kKRow = 136;
    constexpr int kVTRow = 72;
    constexpr int kPRow = 72;

    __shared__ alignas(16) _Float16 sh_q[kHQ * kQRow];
    __shared__ alignas(16) union {
        _Float16 k[kBK * kKRow];
        _Float16 vt[128 * kVTRow];
        float s_half[kHQ][kBK];
    } sh_kv;
    __shared__ alignas(16) _Float16 sh_p[kHQ * kPRow];
    __shared__ float sh_m[kHQ];
    __shared__ float sh_l[kHQ];
    __shared__ float sh_wm[kHQ][4];
    __shared__ float sh_wl[kHQ][4];
    __shared__ int sh_pos[kBK];
    __shared__ unsigned int sh_any[2];
    __shared__ std::uint32_t sh_s2[4][kBK];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;       // 0..7
    const int wave_k = wave >> 2;    // 0..1 (K-split for Q@K^T)
    const int wave_n = wave & 3;     // 0..3 (16 keys each)
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int half = lane >> 4;
    const int k_loc = lane >> 3;     // 0..3
    const int d16 = lane & 7;        // 0..7
    const int k_odd = k_loc & 1;

    const auto* q4 =
        reinterpret_cast<const float4*>(q + static_cast<std::size_t>(t) * kRowHeads * kHD);
    for (int i = tid; i < kHQ * (kHD / 4); i += 256) {
        const int h = i >> 6;
        const int d4 = i & 63;
        uint2 packed = make_uint2(0u, 0u);
        if (h < kActiveHQ) {
            const float4 v = q4[i];
            _Float16 h4[4] = {static_cast<_Float16>(v.x * scale),
                              static_cast<_Float16>(v.y * scale),
                              static_cast<_Float16>(v.z * scale),
                              static_cast<_Float16>(v.w * scale)};
            std::memcpy(&packed, h4, 8);
        }
        *reinterpret_cast<uint2*>(sh_q + h * kQRow + d4 * 4) = packed;
    }
    if (tid < kHQ) {
        sh_m[tid] = -FLT_MAX;
        sh_l[tid] = 0.0f;
    }
    __syncthreads();

    const int valid_kv = pos0 + t + 1;
    const bool sparse = (topk_indices != nullptr);
    const int n_keys = sparse ? top_k : valid_kv;
    const std::int32_t* idx_row =
        sparse ? (topk_indices + static_cast<std::size_t>(t) * top_k) : nullptr;

    IdxFloatx8 o_acc0 = {};
    IdxFloatx8 o_acc1 = {};

    for (int k0 = 0; k0 < n_keys; k0 += kBK) {
        const int cnt = min(kBK, n_keys - k0);
        if (tid < kBK) {
            int p = -1;
            if (tid < cnt) {
                p = sparse ? idx_row[k0 + tid] : (k0 + tid);
                if (p < 0 || p >= valid_kv) p = -1;
            }
            sh_pos[tid] = p;
            const unsigned int ballot = static_cast<unsigned int>(__ballot(p >= 0));
            if (lane == 0) sh_any[wave] = ballot;
            if (p >= 0) {
                const float4 sc = *reinterpret_cast<const float4*>(
                    kv_cache + static_cast<std::size_t>(p) * kFp8KvRowBytes + 512u);
                sh_s2[0][tid] = fp8_kv_scale_s2(sc.x);
                sh_s2[1][tid] = fp8_kv_scale_s2(sc.y);
                sh_s2[2][tid] = fp8_kv_scale_s2(sc.z);
                sh_s2[3][tid] = fp8_kv_scale_s2(sc.w);
            }
        }
        __syncthreads();
        if ((sh_any[0] | sh_any[1]) == 0u) {
            if (k0 + kBK < n_keys) __syncthreads();
            continue;
        }

        IdxFloatx8 s_acc = {};
        const int kc0 = wave_k * 4;
        const int kn_row = wave_n * 16 + l16;
        for (int kh = 0; kh < 2; ++kh) {
            if (kh > 0) __syncthreads();
#pragma unroll 1
            for (int kb = 0; kb < kBK; kb += 32) {
                const int ki = kb + wave * 4 + k_loc;
                const int p = sh_pos[ki];
                uint4 lo8 = make_uint4(0u, 0u, 0u, 0u);
                uint4 hi8 = make_uint4(0u, 0u, 0u, 0u);
                if (p >= 0) {
                    const std::uint8_t* row =
                        kv_cache + static_cast<std::size_t>(p) * kFp8KvRowBytes;
                    const uint4 k16 =
                        *reinterpret_cast<const uint4*>(row + kh * 128 + d16 * 16);
                    const std::uint32_t s2 = sh_s2[kh][ki];
                    if (__builtin_expect(s2 != 0xFFFFFFFFu, 1)) {
                        const uint2 a0 = decode_fp8x4_f16_fast(k16.x, s2);
                        const uint2 a1 = decode_fp8x4_f16_fast(k16.y, s2);
                        const uint2 a2 = decode_fp8x4_f16_fast(k16.z, s2);
                        const uint2 a3 = decode_fp8x4_f16_fast(k16.w, s2);
                        lo8 = make_uint4(a0.x, a0.y, a1.x, a1.y);
                        hi8 = make_uint4(a2.x, a2.y, a3.x, a3.y);
                    } else {
                        const float sk =
                            reinterpret_cast<const float*>(row + 512u)[kh];
                        const uint2 a0 = decode_fp8x4_f16_slow(k16.x, sk);
                        const uint2 a1 = decode_fp8x4_f16_slow(k16.y, sk);
                        const uint2 a2 = decode_fp8x4_f16_slow(k16.z, sk);
                        const uint2 a3 = decode_fp8x4_f16_slow(k16.w, sk);
                        lo8 = make_uint4(a0.x, a0.y, a1.x, a1.y);
                        hi8 = make_uint4(a2.x, a2.y, a3.x, a3.y);
                    }
                }
                _Float16* dst = sh_kv.k + ki * kKRow + d16 * 16;
                *reinterpret_cast<uint4*>(dst) = lo8;
                *reinterpret_cast<uint4*>(dst + 8) = hi8;
            }
            __syncthreads();

#pragma unroll 1
            for (int kc = 0; kc < 4; ++kc) {
                const IdxF16x16 qa =
                    load_f16x16(sh_q + l16 * kQRow + kh * 128 + (kc0 + kc) * 16);
                const IdxF16x16 kb_frag =
                    load_f16x16(sh_kv.k + kn_row * kKRow + (kc0 + kc) * 16);
                s_acc = idx_wmma_f16(qa, kb_frag, s_acc);
            }
        }
        __syncthreads();

        const int ki = wave_n * 16 + l16;
        if (wave_k == 1) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                sh_kv.s_half[2 * r + half][ki] = s_acc[r];
            }
        }
        __syncthreads();

        const bool key_valid = (sh_pos[ki] >= 0);
        if (wave_k == 0) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int h = 2 * r + half;
                const float sv = key_valid ? (s_acc[r] + sh_kv.s_half[h][ki]) : -FLT_MAX;
                s_acc[r] = sv;
                float wm = sv;
                wm = fmaxf(wm, __shfl_xor(wm, 1, 32));
                wm = fmaxf(wm, __shfl_xor(wm, 2, 32));
                wm = fmaxf(wm, __shfl_xor(wm, 4, 32));
                wm = fmaxf(wm, __shfl_xor(wm, 8, 32));
                if (l16 == 0) {
                    sh_wm[h][wave_n] = wm;
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int h = 2 * r + half;
            const float tile_m = fmaxf(fmaxf(sh_wm[h][0], sh_wm[h][1]),
                                       fmaxf(sh_wm[h][2], sh_wm[h][3]));
            const float m_old = sh_m[h];
            const float m_new = fmaxf(m_old, tile_m);
            const bool has_any = (m_new > -FLT_MAX * 0.5f);
            if (k0 > 0 && r < (kActiveHQ / 2)) {
                const float alpha =
                    (has_any && m_old > -FLT_MAX * 0.5f) ? __expf(m_old - m_new) : 0.0f;
                o_acc0[r] *= alpha;
                o_acc1[r] *= alpha;
            }
            if (wave_k == 0) {
                const float p = (has_any && key_valid) ? __expf(s_acc[r] - m_new) : 0.0f;
                sh_p[h * kPRow + ki] = static_cast<_Float16>(p);
                float wl = p;
                wl += __shfl_xor(wl, 1, 32);
                wl += __shfl_xor(wl, 2, 32);
                wl += __shfl_xor(wl, 4, 32);
                wl += __shfl_xor(wl, 8, 32);
                if (l16 == 0) {
                    sh_wl[h][wave_n] = wl;
                }
            }
        }
        __syncthreads();

        if (tid < kHQ) {
            const float tile_m = fmaxf(fmaxf(sh_wm[tid][0], sh_wm[tid][1]),
                                       fmaxf(sh_wm[tid][2], sh_wm[tid][3]));
            const float m_old = sh_m[tid];
            const float m_new = fmaxf(m_old, tile_m);
            const bool has_any = (m_new > -FLT_MAX * 0.5f);
            const float alpha =
                (has_any && m_old > -FLT_MAX * 0.5f) ? __expf(m_old - m_new) : 0.0f;
            const float tl = sh_wl[tid][0] + sh_wl[tid][1] + sh_wl[tid][2] + sh_wl[tid][3];
            sh_m[tid] = m_new;
            sh_l[tid] = fmaf(sh_l[tid], alpha, tl);
        }

        for (int vh = 0; vh < 2; ++vh) {
            if (vh > 0) __syncthreads();
#pragma unroll 1
            for (int kb = 0; kb < kBK; kb += 32) {
                const int ki_v = kb + wave * 4 + k_loc;
                const int ki_even = ki_v & ~1;
                const int p = sh_pos[ki_v];
                std::uint32_t w[8] = {};
                if (p >= 0) {
                    const std::uint8_t* row =
                        kv_cache + static_cast<std::size_t>(p) * kFp8KvRowBytes;
                    const uint4 v16 =
                        *reinterpret_cast<const uint4*>(row + 256 + vh * 128 + d16 * 16);
                    const std::uint32_t s2 = sh_s2[2 + vh][ki_v];
                    if (__builtin_expect(s2 != 0xFFFFFFFFu, 1)) {
                        const uint2 a0 = decode_fp8x4_f16_fast(v16.x, s2);
                        const uint2 a1 = decode_fp8x4_f16_fast(v16.y, s2);
                        const uint2 a2 = decode_fp8x4_f16_fast(v16.z, s2);
                        const uint2 a3 = decode_fp8x4_f16_fast(v16.w, s2);
                        w[0] = a0.x;
                        w[1] = a0.y;
                        w[2] = a1.x;
                        w[3] = a1.y;
                        w[4] = a2.x;
                        w[5] = a2.y;
                        w[6] = a3.x;
                        w[7] = a3.y;
                    } else {
                        const float sv =
                            reinterpret_cast<const float*>(row + 512u)[2 + vh];
                        const uint2 a0 = decode_fp8x4_f16_slow(v16.x, sv);
                        const uint2 a1 = decode_fp8x4_f16_slow(v16.y, sv);
                        const uint2 a2 = decode_fp8x4_f16_slow(v16.z, sv);
                        const uint2 a3 = decode_fp8x4_f16_slow(v16.w, sv);
                        w[0] = a0.x;
                        w[1] = a0.y;
                        w[2] = a1.x;
                        w[3] = a1.y;
                        w[4] = a2.x;
                        w[5] = a2.y;
                        w[6] = a3.x;
                        w[7] = a3.y;
                    }
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int jr = (j + d16) & 7;
                    const std::uint32_t mine = w[jr];
                    const std::uint32_t other =
                        static_cast<std::uint32_t>(__shfl_xor(static_cast<int>(mine), 8, 32));
                    const std::uint32_t packed = k_odd ? device_perm(mine, other, 0x07060302u)
                                                       : device_perm(other, mine, 0x05040100u);
                    *reinterpret_cast<std::uint32_t*>(
                        sh_kv.vt + (d16 * 16 + jr * 2 + k_odd) * kVTRow + ki_even) = packed;
                }
            }
            __syncthreads();

#pragma unroll 1
            for (int kt = 0; kt < 4; ++kt) {
                const IdxF16x16 pa = load_f16x16(sh_p + l16 * kPRow + kt * 16);
                const IdxF16x16 vb =
                    load_f16x16(sh_kv.vt + (wave * 16 + l16) * kVTRow + kt * 16);
                if (vh == 0) {
                    o_acc0 = idx_wmma_f16(pa, vb, o_acc0);
                } else {
                    o_acc1 = idx_wmma_f16(pa, vb, o_acc1);
                }
            }
        }
        if (k0 + kBK < n_keys) __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < (kActiveHQ / 2); ++r) {
        const int h = 2 * r + half;
        const float lv = sh_l[h];
        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
        const std::size_t out_row = (static_cast<std::size_t>(t) * kRowHeads + h) * kHD;
        out[out_row + (wave * 16 + l16)] = o_acc0[r] * inv_l;
        out[out_row + (128 + wave * 16 + l16)] = o_acc1[r] * inv_l;
    }
}

// kRowHeads: see mqa_attention_split_kv_kernel.
template <int kHQ, int kRowHeads = kHQ>
__launch_bounds__(256) __global__
    void mqa_attention_split_kv_fp8_kernel(const float* __restrict__ q,
                                           const std::uint8_t* __restrict__ kv_cache,
                                           const std::int32_t* __restrict__ topk_indices,
                                           int pos0,
                                           int n_tokens,
                                           int top_k,
                                           int chunk_size,
                                           float scale,
                                           float* __restrict__ scratch) {
    static_assert(kHQ == 16 || kHQ == 8, "split-KV FP8 MQA supports 8 or 16 heads");
    static_assert(kRowHeads >= kHQ && kRowHeads % kHQ == 0 &&
                  kRowHeads <= MqaSplitScratch::kHeads);
    constexpr int kHD = 256;
    constexpr int kSub = 256 / kHQ;
    constexpr int kVecs = (kHD / 4) / kSub;
    constexpr int kTileK = 4;
    __shared__ float4 sh_k[kTileK][kHD / 4];
    __shared__ float4 sh_v[kTileK][kHD / 4];
    __shared__ int sh_pos[kTileK];

    const int c = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (t >= n_tokens) return;
    const int tid = static_cast<int>(threadIdx.x);
    int h = (kHQ == 16) ? (tid >> 4) : (tid >> 5);
    if constexpr (kRowHeads != kHQ) h += static_cast<int>(blockIdx.z) * kHQ;
    const int sub = tid & (kSub - 1);
    const int lb = tid >> 6;
    const int ld4 = tid & 63;

    const int valid_kv = pos0 + t + 1;
    const bool sparse = (topk_indices != nullptr);
    const int n_keys = sparse ? top_k : valid_kv;
    const int k0 = c * chunk_size;
    const int k1 = min(k0 + chunk_size, n_keys);

    const std::size_t slot_stride = static_cast<std::size_t>(kRowHeads) * (kHD + 2);
    float* out_slot =
        scratch +
        (static_cast<std::size_t>(t) * MqaSplitScratch::kMaxChunks + c) * slot_stride +
        static_cast<std::size_t>(h) * (kHD + 2);
    if (k0 >= k1) {
        if (sub == 0) {
            out_slot[kHD] = -FLT_MAX;
            out_slot[kHD + 1] = 0.0f;
        }
        return;
    }

    const auto* qh4 =
        reinterpret_cast<const float4*>(q + (static_cast<std::size_t>(t) * kRowHeads + h) * kHD);
    float4 qreg[kVecs];
    float4 oreg[kVecs];
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
        const float4 qv = qh4[j * kSub + sub];
        qreg[j] = make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);
        oreg[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float m = -FLT_MAX;
    float l = 0.0f;
    const std::int32_t* idx_row =
        sparse ? (topk_indices + static_cast<std::size_t>(t) * top_k) : nullptr;

    for (int ki0 = k0; ki0 < k1; ki0 += kTileK) {
        const int cnt = min(kTileK, k1 - ki0);
        if (lb < cnt) {
            int p = sparse ? idx_row[ki0 + lb] : (ki0 + lb);
            if (p < 0 || p >= valid_kv) p = -1;
            if (ld4 == 0) sh_pos[lb] = p;
            if (p >= 0) {
                const std::uint8_t* row = kv_cache + static_cast<std::size_t>(p) * kFp8KvRowBytes;
                std::uint32_t k4 = 0u;
                std::uint32_t v4 = 0u;
                std::memcpy(&k4, row + ld4 * 4, 4);
                std::memcpy(&v4, row + 256u + ld4 * 4, 4);
                const float* sc = reinterpret_cast<const float*>(row + 512u);
                const int g = ld4 >> 5;
                const float sk = sc[g];
                const float sv = sc[2 + g];
                sh_k[lb][ld4] = make_float4(e4m3_to_f32(k4 & 0xFFu) * sk,
                                            e4m3_to_f32((k4 >> 8) & 0xFFu) * sk,
                                            e4m3_to_f32((k4 >> 16) & 0xFFu) * sk,
                                            e4m3_to_f32(k4 >> 24) * sk);
                sh_v[lb][ld4] = make_float4(e4m3_to_f32(v4 & 0xFFu) * sv,
                                            e4m3_to_f32((v4 >> 8) & 0xFFu) * sv,
                                            e4m3_to_f32((v4 >> 16) & 0xFFu) * sv,
                                            e4m3_to_f32(v4 >> 24) * sv);
            }
        }
        __syncthreads();

        for (int b = 0; b < cnt; ++b) {
            if (sh_pos[b] < 0) continue;
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < kVecs; ++j) {
                const float4 kv = sh_k[b][j * kSub + sub];
                dot = fmaf(qreg[j].x, kv.x, dot);
                dot = fmaf(qreg[j].y, kv.y, dot);
                dot = fmaf(qreg[j].z, kv.z, dot);
                dot = fmaf(qreg[j].w, kv.w, dot);
            }
            dot += __shfl_xor(dot, 1, 32);
            dot += __shfl_xor(dot, 2, 32);
            dot += __shfl_xor(dot, 4, 32);
            dot += __shfl_xor(dot, 8, 32);
            if constexpr (kSub == 32) {
                dot += __shfl_xor(dot, 16, 32);
            }

            const float nm = fmaxf(m, dot);
            const float alpha = (m == -FLT_MAX) ? 0.0f : __expf(m - nm);
            const float p = __expf(dot - nm);
            l = fmaf(l, alpha, p);
#pragma unroll
            for (int j = 0; j < kVecs; ++j) {
                const float4 vv = sh_v[b][j * kSub + sub];
                oreg[j].x = fmaf(p, vv.x, oreg[j].x * alpha);
                oreg[j].y = fmaf(p, vv.y, oreg[j].y * alpha);
                oreg[j].z = fmaf(p, vv.z, oreg[j].z * alpha);
                oreg[j].w = fmaf(p, vv.w, oreg[j].w * alpha);
            }
            m = nm;
        }
        if (ki0 + kTileK < k1) __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
        const int d0 = (j * kSub + sub) * 4;
        out_slot[d0 + 0] = oreg[j].x;
        out_slot[d0 + 1] = oreg[j].y;
        out_slot[d0 + 2] = oreg[j].z;
        out_slot[d0 + 3] = oreg[j].w;
    }
    if (sub == 0) {
        out_slot[kHD] = m;
        out_slot[kHD + 1] = l;
    }
}

__launch_bounds__(256, 2) __global__
    void mqa_attention_fp8_kernel(const float* __restrict__ q,
                                  const std::uint8_t* __restrict__ kv_cache,
                                  const std::int32_t* __restrict__ topk_indices,
                                  float* __restrict__ out,
                                  int pos0,
                                  int n_tokens,
                                  int n_heads,
                                  int top_k,
                                  float scale) {
    const int h = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (h >= n_heads || t >= n_tokens) return;

    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int g = lane >> 4;

    const float* q_ptr = q + (static_cast<std::size_t>(t) * n_heads + h) * kMqaDim;

    float q_reg[kMqaElemPerLane];
    float o_reg[kMqaElemPerLane];
#pragma unroll
    for (int m = 0; m < kMqaElemPerLane; ++m) {
        q_reg[m] = q_ptr[lane * 8 + m] * scale;
        o_reg[m] = 0.0f;
    }

    const int valid_kv = pos0 + t + 1;
    const bool sparse = (topk_indices != nullptr);
    const int n_keys = sparse ? top_k : valid_kv;
    const std::int32_t* idx_row =
        sparse ? (topk_indices + static_cast<std::size_t>(t) * top_k) : nullptr;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;

    for (int idx = wave; idx < n_keys; idx += 8) {
        const int kv_pos = sparse ? idx_row[idx] : idx;
        if (kv_pos < 0 || kv_pos >= valid_kv) continue;

        const std::uint8_t* row = kv_cache + static_cast<std::size_t>(kv_pos) * kFp8KvRowBytes;
        const float* sc = reinterpret_cast<const float*>(row + 512u);
        const float sk = sc[g];
        const float sv = sc[2 + g];
        uint2 k8, v8;
        std::memcpy(&k8, row + lane * 8, 8);
        std::memcpy(&v8, row + 256u + lane * 8, 8);

        float dot = 0.0f;
        dot = fmaf(q_reg[0], e4m3_to_f32(k8.x & 0xFFu), dot);
        dot = fmaf(q_reg[1], e4m3_to_f32((k8.x >> 8) & 0xFFu), dot);
        dot = fmaf(q_reg[2], e4m3_to_f32((k8.x >> 16) & 0xFFu), dot);
        dot = fmaf(q_reg[3], e4m3_to_f32(k8.x >> 24), dot);
        dot = fmaf(q_reg[4], e4m3_to_f32(k8.y & 0xFFu), dot);
        dot = fmaf(q_reg[5], e4m3_to_f32((k8.y >> 8) & 0xFFu), dot);
        dot = fmaf(q_reg[6], e4m3_to_f32((k8.y >> 16) & 0xFFu), dot);
        dot = fmaf(q_reg[7], e4m3_to_f32(k8.y >> 24), dot);
        const float score = wave32_sum(dot * sk);

        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - m_new);
        const float p = __expf(score - m_new);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = m_new;

        const float p_sv = p * sv;
        o_reg[0] = fmaf(o_reg[0], alpha, p_sv * e4m3_to_f32(v8.x & 0xFFu));
        o_reg[1] = fmaf(o_reg[1], alpha, p_sv * e4m3_to_f32((v8.x >> 8) & 0xFFu));
        o_reg[2] = fmaf(o_reg[2], alpha, p_sv * e4m3_to_f32((v8.x >> 16) & 0xFFu));
        o_reg[3] = fmaf(o_reg[3], alpha, p_sv * e4m3_to_f32(v8.x >> 24));
        o_reg[4] = fmaf(o_reg[4], alpha, p_sv * e4m3_to_f32(v8.y & 0xFFu));
        o_reg[5] = fmaf(o_reg[5], alpha, p_sv * e4m3_to_f32((v8.y >> 8) & 0xFFu));
        o_reg[6] = fmaf(o_reg[6], alpha, p_sv * e4m3_to_f32((v8.y >> 16) & 0xFFu));
        o_reg[7] = fmaf(o_reg[7], alpha, p_sv * e4m3_to_f32(v8.y >> 24));
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][kMqaDim];

    if (lane == 0) {
        s_m[wave] = m_max;
        s_l[wave] = l_sum;
    }
#pragma unroll
    for (int m = 0; m < kMqaElemPerLane; ++m) {
        s_o[wave][lane * 8 + m] = o_reg[m];
    }
    __syncthreads();

    float g_max = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        g_max = fmaxf(g_max, s_m[w]);
    }

    float g_l = 0.0f;
    float w_scale[8];
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        w_scale[w] =
            (s_l[w] > 0.0f && s_m[w] > -FLT_MAX * 0.5f) ? __expf(s_m[w] - g_max) : 0.0f;
        g_l += s_l[w] * w_scale[w];
    }

    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    const int d_idx = static_cast<int>(threadIdx.x);
    float o_final = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        o_final = fmaf(s_o[w][d_idx], w_scale[w], o_final);
    }
    out[(static_cast<std::size_t>(t) * n_heads + h) * kMqaDim + d_idx] = o_final * inv_l;
}

// Head counts with WMMA / split-KV kernels: 8 and 16 directly, 32 (NemoChonk-Flash at TP=1) as two
// groups of 16.
constexpr bool mqa_fast_heads(int n_heads) {
    return n_heads == 32 || n_heads == 16 || n_heads == 8;
}

// Calls launch(<heads per workgroup>, <heads per row>, args...) for a count mqa_fast_heads accepts.
template <typename Launch, typename... Args>
bool with_mqa_heads(int n_heads, const Launch& launch, Args... args) {
    using std::integral_constant;
    switch (n_heads) {
        case 32: return launch(integral_constant<int, 16>{}, integral_constant<int, 32>{}, args...);
        case 16: return launch(integral_constant<int, 16>{}, integral_constant<int, 16>{}, args...);
        case 8: return launch(integral_constant<int, 8>{}, integral_constant<int, 8>{}, args...);
        default: return false;
    }
}

}  // namespace

bool launch_kv_cache_append_fp16(const float* k_in,
                                 const float* v_in,
                                 std::uint16_t* k_cache,
                                 std::uint16_t* v_cache,
                                 int pos0,
                                 int n_tokens,
                                 int head_dim,
                                 hipStream_t stream) {
    if (n_tokens <= 0) return true;
    hipLaunchKernelGGL(kv_cache_append_fp16_kernel,
                       dim3((head_dim + 255) / 256, n_tokens),
                       dim3(256),
                       0,
                       stream,
                       k_in,
                       v_in,
                       reinterpret_cast<__half*>(k_cache),
                       reinterpret_cast<__half*>(v_cache),
                       pos0,
                       n_tokens,
                       head_dim);
    return hipGetLastError() == hipSuccess;
}

bool launch_kv_cache_append_fp8(const float* k_in,
                                const float* v_in,
                                std::uint8_t* kv_cache,
                                int pos0,
                                int n_tokens,
                                int head_dim,
                                hipStream_t stream) {
    if (n_tokens <= 0) return true;
    if (head_dim != kMqaDim) return false;
    hipLaunchKernelGGL(kv_cache_append_fp8_kernel,
                       dim3(n_tokens),
                       dim3(128),
                       0,
                       stream,
                       k_in,
                       v_in,
                       kv_cache,
                       pos0,
                       n_tokens);
    return hipGetLastError() == hipSuccess;
}

bool launch_idx_cache_append_fp16(const float* k_idx,
                                  std::uint16_t* idx_k_cache,
                                  int pos0,
                                  int n_tokens,
                                  int idx_dim,
                                  hipStream_t stream) {
    if (n_tokens <= 0) return true;
    hipLaunchKernelGGL(idx_cache_append_fp16_kernel,
                       dim3((idx_dim + 255) / 256, n_tokens),
                       dim3(256),
                       0,
                       stream,
                       k_idx,
                       reinterpret_cast<__half*>(idx_k_cache),
                       pos0,
                       n_tokens,
                       idx_dim);
    return hipGetLastError() == hipSuccess;
}

bool launch_idx_cache_append_fp8(const float* k_idx,
                                 std::uint8_t* idx_k_cache,
                                 int pos0,
                                 int n_tokens,
                                 int idx_dim,
                                 hipStream_t stream) {
    if (n_tokens <= 0) return true;
    if (idx_dim != 128) return false;
    hipLaunchKernelGGL(idx_cache_append_fp8_kernel,
                       dim3(n_tokens),
                       dim3(128),
                       0,
                       stream,
                       k_idx,
                       idx_k_cache,
                       pos0,
                       n_tokens);
    return hipGetLastError() == hipSuccess;
}

bool launch_indexer_scores(const float* q,
                           const float* weights,
                           const std::uint16_t* keys,
                           float* scores,
                           int pos0,
                           int n,
                           int heads,
                           int dim,
                           int stride,
                           hipStream_t stream,
                           bool tiled) {
    if (n <= 0) return true;
    if (dim <= 0 || dim > 128 || (dim & 31) != 0 || heads <= 0 || stride < pos0 + n) return false;
    const auto* cache = reinterpret_cast<const __half*>(keys);
    const int blocks = (stride + 7) / 8;
    // Tiled/WMMA fast paths: 4 heads (NemoChonk) and 8 heads (NemoChonk-Flash), dim 128.
    if (tiled && (heads == 4 || heads == 8) && dim == 128) {
        const bool h8 = heads == 8;
        if (n >= 5 && is_rdna3_idx_device() &&
            (reinterpret_cast<std::uintptr_t>(keys) & 15u) == 0u &&
            (reinterpret_cast<std::uintptr_t>(q) & 15u) == 0u) {
            const dim3 grid((stride + 31) / 32, (n + 31) / 32);
            hipLaunchKernelGGL((h8 ? indexer_score_wmma_f16_kernel<8> : indexer_score_wmma_f16_kernel<4>),
                               grid,
                               dim3(128),
                               0,
                               stream,
                               q,
                               weights,
                               cache,
                               scores,
                               pos0,
                               n,
                               stride);
            return hipGetLastError() == hipSuccess;
        }
        const int groups = (stride + 31) / 32;
        if (n == 1) {
            hipLaunchKernelGGL((h8 ? query_key_tile_kernel<4, 1, 8> : query_key_tile_kernel<4, 1, 4>),
                               dim3(groups),
                               dim3(256),
                               0,
                               stream,
                               q,
                               weights,
                               cache,
                               scores,
                               pos0,
                               n,
                               stride);
        } else if (n == 2) {
            hipLaunchKernelGGL((h8 ? query_key_tile_kernel<4, 2, 8> : query_key_tile_kernel<4, 2, 4>),
                               dim3(groups),
                               dim3(256),
                               0,
                               stream,
                               q,
                               weights,
                               cache,
                               scores,
                               pos0,
                               n,
                               stride);
        } else {
            hipLaunchKernelGGL((h8 ? query_key_tile_kernel<4, 4, 8> : query_key_tile_kernel<4, 4, 4>),
                               dim3(groups, (n + 3) / 4),
                               dim3(256),
                               0,
                               stream,
                               q,
                               weights,
                               cache,
                               scores,
                               pos0,
                               n,
                               stride);
        }
    } else {
        hipLaunchKernelGGL(indexer_score_kernel,
                           dim3(blocks, n),
                           dim3(256),
                           0,
                           stream,
                           q,
                           weights,
                           cache,
                           scores,
                           pos0,
                           n,
                           heads,
                           dim,
                           stride);
    }
    return hipGetLastError() == hipSuccess;
}

bool launch_indexer_scores_fp8(const float* q,
                               const float* weights,
                               const std::uint8_t* keys_fp8,
                               float* scores,
                               int pos0,
                               int n,
                               int heads,
                               int dim,
                               int stride,
                               hipStream_t stream,
                               bool tiled) {
    if (n <= 0) return true;
    if (dim != 128 || heads <= 0 || stride < pos0 + n) return false;
    if (tiled && (heads == 4 || heads == 8) && dim == 128 &&
        (reinterpret_cast<std::uintptr_t>(q) & 15u) == 0u) {
        const bool h8 = heads == 8;
        if (n >= 5 && is_rdna3_idx_device()) {
            const dim3 grid((stride + 31) / 32, (n + 31) / 32);
            hipLaunchKernelGGL((h8 ? indexer_score_wmma_fp8_kernel<8> : indexer_score_wmma_fp8_kernel<4>),
                               grid,
                               dim3(128),
                               0,
                               stream,
                               q,
                               weights,
                               keys_fp8,
                               scores,
                               pos0,
                               n,
                               stride);
            return hipGetLastError() == hipSuccess;
        }
        const int n_blocks = std::min((stride + 7) / 8, 160);
        if (n == 1) {
            hipLaunchKernelGGL((h8 ? indexer_score_fp8_dec_kernel<1, 8> : indexer_score_fp8_dec_kernel<1, 4>),
                               dim3(n_blocks, 1),
                               dim3(256),
                               0,
                               stream,
                               q,
                               weights,
                               keys_fp8,
                               scores,
                               pos0,
                               n,
                               stride);
        } else if (n == 2) {
            hipLaunchKernelGGL((h8 ? indexer_score_fp8_dec_kernel<2, 8> : indexer_score_fp8_dec_kernel<2, 4>),
                               dim3(n_blocks, 1),
                               dim3(256),
                               0,
                               stream,
                               q,
                               weights,
                               keys_fp8,
                               scores,
                               pos0,
                               n,
                               stride);
        } else {
            hipLaunchKernelGGL((h8 ? indexer_score_fp8_dec_kernel<4, 8> : indexer_score_fp8_dec_kernel<4, 4>),
                               dim3(n_blocks, (n + 3) / 4),
                               dim3(256),
                               0,
                               stream,
                               q,
                               weights,
                               keys_fp8,
                               scores,
                               pos0,
                               n,
                               stride);
        }
        return hipGetLastError() == hipSuccess;
    }
    const int blocks = (stride + 7) / 8;
    hipLaunchKernelGGL(indexer_score_fp8_kernel,
                       dim3(blocks, n),
                       dim3(256),
                       0,
                       stream,
                       q,
                       weights,
                       keys_fp8,
                       scores,
                       pos0,
                       n,
                       heads,
                       dim,
                       stride);
    return hipGetLastError() == hipSuccess;
}

bool launch_indexer_select(const float* scores,
                           std::int32_t* indices,
                           int pos0,
                           int n,
                           int top_k,
                           int stride,
                           hipStream_t stream,
                           RadixScratch* scratch) {
    if (n <= 0) return true;
    if (stride < pos0 + n || top_k <= 0) return false;
    if (!scratch || pos0 < 8192 || pos0 < top_k) {
        hipLaunchKernelGGL(indexer_radix_topk_kernel,
                           dim3(n),
                           dim3(256),
                           0,
                           stream,
                           scores,
                           indices,
                           pos0,
                           n,
                           top_k,
                           stride);
        return hipGetLastError() == hipSuccess;
    }
    const int blocks = std::clamp(80 / n, 4, RadixScratch::kBlocks);
    const dim3 grid(blocks, n);
    for (int shift = 24; shift >= 0; shift -= 8) {
        hipLaunchKernelGGL(radix_histogram_kernel,
                           grid,
                           dim3(256),
                           0,
                           stream,
                           scores,
                           stride,
                           pos0,
                           scratch,
                           shift);
        if (hipGetLastError() != hipSuccess) return false;
        hipLaunchKernelGGL(radix_choose_kernel,
                           dim3(n),
                           dim3(256),
                           0,
                           stream,
                           scratch,
                           blocks,
                           shift,
                           static_cast<unsigned>(top_k));
        if (hipGetLastError() != hipSuccess) return false;
    }
    hipLaunchKernelGGL(radix_gather_kernel<false>,
                       grid,
                       dim3(256),
                       0,
                       stream,
                       scores,
                       stride,
                       pos0,
                       top_k,
                       scratch,
                       indices);
    if (hipGetLastError() != hipSuccess) return false;
    hipLaunchKernelGGL(radix_gather_kernel<true>,
                       grid,
                       dim3(256),
                       0,
                       stream,
                       scores,
                       stride,
                       pos0,
                       top_k,
                       scratch,
                       indices);
    return hipGetLastError() == hipSuccess;
}

bool launch_indexer_topk(const float* q_idx,
                         const float* w_idx,
                         const std::uint16_t* idx_k_cache,
                         float* scores_scratch,
                         std::int32_t* topk_indices,
                         int pos0,
                         int n_tokens,
                         int idx_heads,
                         int idx_dim,
                         int top_k,
                         int max_kv_len,
                         hipStream_t stream) {
    return launch_indexer_scores(q_idx, w_idx, idx_k_cache, scores_scratch,
                                 pos0, n_tokens, idx_heads, idx_dim, max_kv_len,
                                 stream) &&
           launch_indexer_select(scores_scratch, topk_indices, pos0, n_tokens,
                                 top_k, max_kv_len, stream);
}

bool launch_mqa_attention(const float* q,
                          const std::uint16_t* k_cache,
                          const std::uint16_t* v_cache,
                          const std::int32_t* topk_indices,
                          float* out,
                          int pos0,
                          int n_tokens,
                          int n_heads,
                          int head_dim,
                          int top_k,
                          float scale,
                          hipStream_t stream,
                          bool paired,
                          MqaSplitScratch* split_scratch,
                          bool wmma_mqa) {
    if (n_tokens <= 0) return true;
    if (head_dim != kMqaDim || (topk_indices != nullptr && top_k <= 0)) return false;
    if (wmma_mqa && mqa_fast_heads(n_heads) && head_dim == 256 &&
        (reinterpret_cast<std::uintptr_t>(q) & 15u) == 0u &&
        (reinterpret_cast<std::uintptr_t>(k_cache) & 15u) == 0u &&
        (reinterpret_cast<std::uintptr_t>(v_cache) & 15u) == 0u) {
        auto launch_wmma = [&](auto hq_tag, auto row_tag) {
            constexpr int kHQ = decltype(hq_tag)::value;
            constexpr int kRow = decltype(row_tag)::value;
            // One dispatch per group of kHQ heads, so that each stays as short as the kHQ-head case.
            for (int h0 = 0; h0 < kRow; h0 += kHQ) {
                hipLaunchKernelGGL((mqa_attention_wmma_f16_kernel<kHQ, kRow>),
                                   dim3(n_tokens),
                                   dim3(128),
                                   0,
                                   stream,
                                   q + static_cast<std::size_t>(h0) * kMqaDim,
                                   reinterpret_cast<const __half*>(k_cache),
                                   reinterpret_cast<const __half*>(v_cache),
                                   topk_indices,
                                   out + static_cast<std::size_t>(h0) * kMqaDim,
                                   pos0,
                                   n_tokens,
                                   top_k,
                                   scale);
                if (hipGetLastError() != hipSuccess) return false;
            }
            return true;
        };
        auto launch_split = [&](auto hq_tag, auto row_tag, int n_chunks, int chunk_size) {
            constexpr int kHQ = decltype(hq_tag)::value;
            constexpr int kRow = decltype(row_tag)::value;
            hipLaunchKernelGGL((mqa_attention_split_kv_kernel<kHQ, kRow>),
                               dim3(n_chunks, n_tokens, kRow / kHQ),
                               dim3(256),
                               0,
                               stream,
                               q,
                               reinterpret_cast<const __half*>(k_cache),
                               reinterpret_cast<const __half*>(v_cache),
                               topk_indices,
                               pos0,
                               n_tokens,
                               top_k,
                               chunk_size,
                               scale,
                               split_scratch->buf);
            if (hipGetLastError() != hipSuccess) return false;
            hipLaunchKernelGGL(mqa_attention_split_merge_kernel<kRow>,
                               dim3(kRow, n_tokens),
                               dim3(256),
                               0,
                               stream,
                               split_scratch->buf,
                               n_chunks,
                               out);
            return hipGetLastError() == hipSuccess;
        };
        if (n_tokens > 8 && is_rdna3_idx_device()) {
            return with_mqa_heads(n_heads, launch_wmma);
        }
        if (n_tokens <= 8 && split_scratch != nullptr && split_scratch->buf != nullptr) {
            const int n_keys_max = (topk_indices != nullptr) ? top_k : (pos0 + n_tokens);
            if (n_keys_max >= 256 && n_keys_max <= MqaSplitScratch::kMaxChunks * 64) {
                const int chunk_size = (n_tokens <= 2) ? 64 : 128;
                const int n_chunks = (n_keys_max + chunk_size - 1) / chunk_size;
                return with_mqa_heads(n_heads, launch_split, n_chunks, chunk_size);
            }
            if (n_keys_max > 2048 && is_rdna3_idx_device()) {
                return with_mqa_heads(n_heads, launch_wmma);
            }
        }
    }
    if (paired && topk_indices && n_heads % 2 == 0 &&
        (reinterpret_cast<std::uintptr_t>(k_cache) & 15u) == 0u &&
        (reinterpret_cast<std::uintptr_t>(v_cache) & 15u) == 0u) {
        hipLaunchKernelGGL(paired_mqa_kernel,
                           dim3(n_heads / 2, n_tokens),
                           dim3(256),
                           0,
                           stream,
                           q,
                           reinterpret_cast<const __half*>(k_cache),
                           reinterpret_cast<const __half*>(v_cache),
                           topk_indices,
                           out,
                           pos0,
                           n_heads,
                           top_k,
                           scale);
        return hipGetLastError() == hipSuccess;
    }
    hipLaunchKernelGGL(mqa_attention_kernel,
                       dim3(n_heads, n_tokens),
                       dim3(256),
                       0,
                       stream,
                       q,
                       reinterpret_cast<const __half*>(k_cache),
                       reinterpret_cast<const __half*>(v_cache),
                       topk_indices,
                       out,
                       pos0,
                       n_tokens,
                       n_heads,
                       top_k,
                       scale);
    return hipGetLastError() == hipSuccess;
}

bool launch_mqa_attention_fp8(const float* q,
                              const std::uint8_t* kv_cache,
                              const std::int32_t* topk_indices,
                              float* out,
                              int pos0,
                              int n_tokens,
                              int n_heads,
                              int head_dim,
                              int top_k,
                              float scale,
                              hipStream_t stream,
                              MqaSplitScratch* split_scratch,
                              bool wmma_mqa) {
    if (n_tokens <= 0) return true;
    if (head_dim != kMqaDim || (topk_indices != nullptr && top_k <= 0) ||
        (reinterpret_cast<std::uintptr_t>(kv_cache) & 15u) != 0u) {
        return false;
    }
    if (wmma_mqa && mqa_fast_heads(n_heads) &&
        (reinterpret_cast<std::uintptr_t>(q) & 15u) == 0u) {
        auto launch_wmma = [&](auto hq_tag, auto row_tag) {
            constexpr int kHQ = decltype(hq_tag)::value;
            constexpr int kRow = decltype(row_tag)::value;
            // One dispatch per group of kHQ heads, so that each stays as short as the kHQ-head case.
            for (int h0 = 0; h0 < kRow; h0 += kHQ) {
                hipLaunchKernelGGL((mqa_attention_wmma_fp8_kernel<kHQ, kRow>),
                                   dim3(n_tokens),
                                   dim3(256),
                                   0,
                                   stream,
                                   q + static_cast<std::size_t>(h0) * kMqaDim,
                                   kv_cache,
                                   topk_indices,
                                   out + static_cast<std::size_t>(h0) * kMqaDim,
                                   pos0,
                                   n_tokens,
                                   top_k,
                                   scale);
                if (hipGetLastError() != hipSuccess) return false;
            }
            return true;
        };
        auto launch_split = [&](auto hq_tag, auto row_tag, int n_chunks, int chunk_size) {
            constexpr int kHQ = decltype(hq_tag)::value;
            constexpr int kRow = decltype(row_tag)::value;
            hipLaunchKernelGGL((mqa_attention_split_kv_fp8_kernel<kHQ, kRow>),
                               dim3(n_chunks, n_tokens, kRow / kHQ),
                               dim3(256),
                               0,
                               stream,
                               q,
                               kv_cache,
                               topk_indices,
                               pos0,
                               n_tokens,
                               top_k,
                               chunk_size,
                               scale,
                               split_scratch->buf);
            if (hipGetLastError() != hipSuccess) return false;
            hipLaunchKernelGGL(mqa_attention_split_merge_kernel<kRow>,
                               dim3(kRow, n_tokens),
                               dim3(256),
                               0,
                               stream,
                               split_scratch->buf,
                               n_chunks,
                               out);
            return hipGetLastError() == hipSuccess;
        };
        if (n_tokens > 8 && is_rdna3_idx_device()) {
            return with_mqa_heads(n_heads, launch_wmma);
        }
        if (n_tokens <= 8 && split_scratch != nullptr && split_scratch->buf != nullptr) {
            const int n_keys_max = (topk_indices != nullptr) ? top_k : (pos0 + n_tokens);
            if (n_keys_max >= 256 && n_keys_max <= MqaSplitScratch::kMaxChunks * 64) {
                const int chunk_size = (n_tokens <= 2) ? 64 : 128;
                const int n_chunks = (n_keys_max + chunk_size - 1) / chunk_size;
                return with_mqa_heads(n_heads, launch_split, n_chunks, chunk_size);
            }
            if (n_keys_max > 2048 && is_rdna3_idx_device()) {
                return with_mqa_heads(n_heads, launch_wmma);
            }
        }
    }
    hipLaunchKernelGGL(mqa_attention_fp8_kernel,
                       dim3(n_heads, n_tokens),
                       dim3(256),
                       0,
                       stream,
                       q,
                       kv_cache,
                       topk_indices,
                       out,
                       pos0,
                       n_tokens,
                       n_heads,
                       top_k,
                       scale);
    return hipGetLastError() == hipSuccess;
}

}  // namespace spule::kernels
