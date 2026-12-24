// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "kernels/exl3_moe.hpp"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "hadamard.hpp"
#include "packed_decoder.hpp"
#include "strix_trellis.h"
#include "trellis_device.hpp"
#include "trellis_optimized.hpp"

namespace spule::kernels {

namespace {

constexpr size_t kWsAlign = 256u;
constexpr uint32_t kMaxFastExperts = 2048u;
constexpr uint32_t kFallbackSliceTokens = 64u;

using Half2Vec = _Float16 __attribute__((ext_vector_type(2)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Frag = uint32_t __attribute__((ext_vector_type(8), aligned(16)));
using Float8 = float __attribute__((ext_vector_type(8)));
using U4 = uint32_t __attribute__((ext_vector_type(4)));

struct alignas(16) MoeTask {
    int32_t expert_id;
    int32_t start;
    int32_t count;
    int32_t pad;
};

inline size_t align_up_sz(size_t v, size_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
}

__device__ __forceinline__ float clamped_relu2(float v, float clamp_limit) {
    if (v <= 0.0f) {
        return 0.0f;
    }
    const float t = (clamp_limit > 0.0f) ? (clamp_limit * tanhf(v / clamp_limit)) : v;
    return t * t;
}

__device__ __forceinline__ uint32_t wave32_scan_inc(uint32_t v, int lane) {
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const uint32_t n = __shfl_up(v, d, 32);
        if (lane >= d) v += n;
    }
    return v;
}

__device__ __forceinline__ Half2Vec load_half2_pair(const _Float16* base, size_t pair_idx) {
    const auto* aligned = static_cast<const _Float16*>(__builtin_assume_aligned(base, 4));
    uint32_t v;
    __builtin_memcpy(&v, aligned + pair_idx * 2u, sizeof(v));
    return __builtin_bit_cast(Half2Vec, v);
}

// Rates are given in half bits (2 * K). kMixedRates kernels read the rate of each expert from its
// descriptor, so banks with several rates still run in one dispatch per step.
constexpr int kMixedRates = 0;
constexpr uint32_t kMaxMixedBitsX2 = 8u;  // widest rate the kMixedRates kernels carry

template <int BitsX2>
struct RateTag {
    static constexpr int kBitsX2 = BitsX2;
};

template <typename Rate>
using RateReader = strix_trellis::packed_decode::SaddrLaneX2<Rate::kBitsX2>;

// Calls fn(RateTag<...>) for the kernel's fixed rate, or for bits_x2 in a mixed kernel. bits_x2 must
// be the same for the whole workgroup: fn may contain barriers.
template <int BitsX2, typename Fn>
__device__ __forceinline__ void with_rate(uint32_t bits_x2, Fn&& fn) {
    if constexpr (BitsX2 != kMixedRates) {
        fn(RateTag<BitsX2>{});
    } else {
        static_assert(kMaxMixedBitsX2 == 8u, "add the wider rates to this switch");
        switch (__builtin_amdgcn_readfirstlane(static_cast<int>(bits_x2))) {
            case 2: fn(RateTag<2>{}); break;
            case 3: fn(RateTag<3>{}); break;
            case 4: fn(RateTag<4>{}); break;
            case 5: fn(RateTag<5>{}); break;
            case 6: fn(RateTag<6>{}); break;
            case 7: fn(RateTag<7>{}); break;
            case 8: fn(RateTag<8>{}); break;
            default: break;
        }
    }
}

// uint32 words per tile. Mixed kernels take it from the descriptor: one value per expert instead of
// one loop-invariant stride per rate, which would not fit into the SGPRs of the grouped kernels.
template <int BitsX2>
__device__ __forceinline__ size_t rate_tile_words(uint32_t bits_x2) {
    if constexpr (BitsX2 != kMixedRates) {
        return static_cast<size_t>(BitsX2) * 4u;
    } else {
        return static_cast<size_t>(bits_x2) * 4u;
    }
}

struct MoeWorkspace {
    _Float16* x_rot = nullptr;         // [R * I]
    float* raw_w1 = nullptr;           // [min(T, 64) * top_k * H] (fallback + Split-K w2 partials)
    _Float16* h_rot = nullptr;         // [R * H]
    float* out_routes = nullptr;       // [R * I] (also raw_w2 in fallback)
    int32_t* sorted_routes = nullptr;  // [R]
    MoeTask* tasks = nullptr;          // [R]
    uint32_t* num_tasks = nullptr;     // [4]
    size_t total_bytes = 0;
};

MoeWorkspace layout_workspace(
    void* base,
    uint32_t num_tokens,
    uint32_t top_k,
    uint32_t I,
    uint32_t H) noexcept {
    const size_t R = static_cast<size_t>(num_tokens) * top_k;
    const size_t raw_w1_routes =
        static_cast<size_t>(std::min<uint32_t>(num_tokens, kFallbackSliceTokens)) * top_k;
    size_t off = 0;
    uint8_t* ptr = static_cast<uint8_t*>(base);

    MoeWorkspace ws;
    ws.x_rot = ptr ? reinterpret_cast<_Float16*>(ptr + off) : nullptr;
    off = align_up_sz(off + R * I * sizeof(_Float16), kWsAlign);

    ws.raw_w1 = ptr ? reinterpret_cast<float*>(ptr + off) : nullptr;
    off = align_up_sz(off + raw_w1_routes * H * sizeof(float), kWsAlign);

    ws.h_rot = ptr ? reinterpret_cast<_Float16*>(ptr + off) : nullptr;
    off = align_up_sz(off + R * H * sizeof(_Float16), kWsAlign);

    ws.out_routes = ptr ? reinterpret_cast<float*>(ptr + off) : nullptr;
    off = align_up_sz(off + R * I * sizeof(float), kWsAlign);

    ws.sorted_routes = ptr ? reinterpret_cast<int32_t*>(ptr + off) : nullptr;
    off = align_up_sz(off + R * sizeof(int32_t), kWsAlign);

    ws.tasks = ptr ? reinterpret_cast<MoeTask*>(ptr + off) : nullptr;
    off = align_up_sz(off + R * sizeof(MoeTask), kWsAlign);

    ws.num_tasks = ptr ? reinterpret_cast<uint32_t*>(ptr + off) : nullptr;
    off = align_up_sz(off + 4u * sizeof(uint32_t), kWsAlign);

    ws.total_bytes = off;
    return ws;
}

// ---------------- Shared Prepare & Reduce Kernels ----------------

__global__ __launch_bounds__(128) void moe_prepare_input_kernel(
    const float* __restrict__ d_input,
    const int32_t* __restrict__ d_expert_ids,
    const loader::ExpertDescriptor* __restrict__ d_w1_desc,
    const uint16_t* __restrict__ d_w1_suh,
    _Float16* __restrict__ d_x_rot,
    uint32_t num_routes,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t I) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t blk = blockIdx.x;
    const uint32_t route = blockIdx.y * 4u + static_cast<uint32_t>(wave);
    if (route >= num_routes) return;

    const uint32_t tok = route / top_k;
    const int32_t e = d_expert_ids[route];
    const size_t out_base = static_cast<size_t>(route) * I + static_cast<size_t>(blk) * 128u;
    if (e < 0 || static_cast<uint32_t>(e) >= num_experts) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            d_x_rot[out_base + lane + 32 * j] = _Float16(0.0f);
        }
        return;
    }

    const loader::ExpertDescriptor desc = d_w1_desc[e];
    const size_t in_base = static_cast<size_t>(tok) * I + static_cast<size_t>(blk) * 128u;
    const size_t suh_base = static_cast<size_t>(desc.suh_elem_offset) + static_cast<size_t>(blk) * 128u;

    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = lane + 32 * j;
        v[j] = d_input[in_base + idx] * __half2float(__ushort_as_half(d_w1_suh[suh_base + idx]));
    }
    strix_trellis::hadamard128(v);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        d_x_rot[out_base + lane + 32 * j] = _Float16(v[j]);
    }
}

__global__ __launch_bounds__(128) void moe_prepare_input_shared_kernel(
    const float* __restrict__ d_input,
    const uint16_t* __restrict__ d_w1_suh,
    _Float16* __restrict__ d_x_rot,
    uint32_t num_tokens,
    uint32_t I) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t blk = blockIdx.x;
    const uint32_t tok = blockIdx.y * 4u + static_cast<uint32_t>(wave);
    if (tok >= num_tokens) return;

    const size_t base = static_cast<size_t>(tok) * I + static_cast<size_t>(blk) * 128u;
    const size_t suh_base = static_cast<size_t>(blk) * 128u;
    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = lane + 32 * j;
        v[j] = d_input[base + idx] * __half2float(__ushort_as_half(d_w1_suh[suh_base + idx]));
    }
    strix_trellis::hadamard128(v);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        d_x_rot[base + lane + 32 * j] = _Float16(v[j]);
    }
}

__global__ __launch_bounds__(128) void moe_prepare_input_sorted_kernel(
    const float* __restrict__ d_input,
    const int32_t* __restrict__ d_expert_ids,
    const int32_t* __restrict__ d_sorted_routes,
    const loader::ExpertDescriptor* __restrict__ d_w1_desc,
    const uint16_t* __restrict__ d_w1_suh,
    _Float16* __restrict__ d_x_rot,
    uint32_t num_routes,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t I) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t blk = blockIdx.x;
    const uint32_t s_pos = blockIdx.y * 4u + static_cast<uint32_t>(wave);
    if (s_pos >= num_routes) return;

    const int32_t orig_route = d_sorted_routes[s_pos];
    const size_t out_base = static_cast<size_t>(s_pos) * I + static_cast<size_t>(blk) * 128u;
    if (orig_route < 0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            d_x_rot[out_base + lane + 32 * j] = _Float16(0.0f);
        }
        return;
    }

    const int32_t e = d_expert_ids[orig_route];
    if (e < 0 || static_cast<uint32_t>(e) >= num_experts) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            d_x_rot[out_base + lane + 32 * j] = _Float16(0.0f);
        }
        return;
    }

    const uint32_t tok = static_cast<uint32_t>(orig_route) / top_k;
    const loader::ExpertDescriptor desc = d_w1_desc[e];
    const size_t in_base = static_cast<size_t>(tok) * I + static_cast<size_t>(blk) * 128u;
    const size_t suh_base = static_cast<size_t>(desc.suh_elem_offset) + static_cast<size_t>(blk) * 128u;

    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = lane + 32 * j;
        v[j] = d_input[in_base + idx] * __half2float(__ushort_as_half(d_w1_suh[suh_base + idx]));
    }
    strix_trellis::hadamard128(v);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        d_x_rot[out_base + lane + 32 * j] = _Float16(v[j]);
    }
}

__global__ __launch_bounds__(256) void moe_weighted_reduce_vec4_kernel(
    const float4* __restrict__ d_out_routes,
    const int32_t* __restrict__ d_expert_ids,
    const float* __restrict__ d_expert_weights,
    float4* __restrict__ d_output,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t I4,
    float routed_scale) {
    const uint32_t col4 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t tok = blockIdx.y;
    if (col4 >= I4) return;

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t slot = 0; slot < top_k; ++slot) {
        const uint32_t route = tok * top_k + slot;
        const int32_t e = d_expert_ids[route];
        const float wt = d_expert_weights[route] * routed_scale;
        if (wt == 0.0f || e < 0 || static_cast<uint32_t>(e) >= num_experts) {
            continue;
        }
        const float4 v = d_out_routes[static_cast<size_t>(route) * I4 + col4];
        acc.x = fmaf(v.x, wt, acc.x);
        acc.y = fmaf(v.y, wt, acc.y);
        acc.z = fmaf(v.z, wt, acc.z);
        acc.w = fmaf(v.w, wt, acc.w);
    }
    d_output[static_cast<size_t>(tok) * I4 + col4] = acc;
}

__global__ __launch_bounds__(256) void moe_weighted_reduce_kernel(
    const float* __restrict__ d_out_routes,
    const int32_t* __restrict__ d_expert_ids,
    const float* __restrict__ d_expert_weights,
    float* __restrict__ d_output,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t I,
    float routed_scale) {
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t tok = blockIdx.y;
    if (col >= I) return;

    float acc = 0.0f;
    for (uint32_t slot = 0; slot < top_k; ++slot) {
        const uint32_t route = tok * top_k + slot;
        const int32_t e = d_expert_ids[route];
        const float wt = d_expert_weights[route] * routed_scale;
        if (wt == 0.0f || e < 0 || static_cast<uint32_t>(e) >= num_experts) {
            continue;
        }
        acc = fmaf(d_out_routes[static_cast<size_t>(route) * I + col], wt, acc);
    }
    d_output[static_cast<size_t>(tok) * I + col] = acc;
}

// ---------------- Device-Side Bucket Sort (zero host sync) ----------------

__global__ __launch_bounds__(512) void moe_bucket_sort_kernel(
    const int32_t* __restrict__ d_expert_ids,
    uint32_t num_routes,
    uint32_t num_experts,
    uint32_t task_bm,
    int32_t* __restrict__ d_sorted_routes,
    MoeTask* __restrict__ d_tasks,
    uint32_t* __restrict__ d_num_tasks) {
    __shared__ uint32_t s_counts[kMaxFastExperts];
    __shared__ uint32_t s_offsets[kMaxFastExperts];
    __shared__ uint32_t s_wave_c[16];
    __shared__ uint32_t s_wave_t[16];

    const uint32_t tid = threadIdx.x;
    const int wave = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31);

    for (uint32_t e = tid; e < num_experts; e += 512u) {
        s_counts[e] = 0u;
    }
    __syncthreads();

    for (uint32_t r = tid; r < num_routes; r += 512u) {
        const int32_t e = d_expert_ids[r];
        if (e >= 0 && static_cast<uint32_t>(e) < num_experts) {
            atomicAdd(&s_counts[e], 1u);
        }
    }
    __syncthreads();

    uint32_t run_off = 0u;
    uint32_t run_task = 0u;
    for (uint32_t base = 0u; base < num_experts; base += 512u) {
        const uint32_t e = base + tid;
        const uint32_t c = (e < num_experts) ? s_counts[e] : 0u;
        const uint32_t nt = (c + task_bm - 1u) / task_bm;
        const uint32_t inc_c = wave32_scan_inc(c, lane);
        const uint32_t inc_t = wave32_scan_inc(nt, lane);
        if (lane == 31) {
            s_wave_c[wave] = inc_c;
            s_wave_t[wave] = inc_t;
        }
        __syncthreads();

        if (wave == 0) {
            const uint32_t wc = (lane < 16) ? s_wave_c[lane] : 0u;
            const uint32_t wt = (lane < 16) ? s_wave_t[lane] : 0u;
            const uint32_t sc = wave32_scan_inc(wc, lane);
            const uint32_t st = wave32_scan_inc(wt, lane);
            if (lane < 16) {
                s_wave_c[lane] = sc;
                s_wave_t[lane] = st;
            }
        }
        __syncthreads();

        const uint32_t w_off_c = (wave > 0) ? s_wave_c[wave - 1] : 0u;
        const uint32_t w_off_t = (wave > 0) ? s_wave_t[wave - 1] : 0u;
        if (e < num_experts) {
            const uint32_t e_off = run_off + w_off_c + inc_c - c;
            s_offsets[e] = e_off;
            const uint32_t t0 = run_task + w_off_t + inc_t - nt;
            for (uint32_t k = 0u; k < nt; ++k) {
                const uint32_t st = e_off + k * task_bm;
                const uint32_t cnt = min(task_bm, c - k * task_bm);
                d_tasks[t0 + k] = MoeTask{static_cast<int32_t>(e), static_cast<int32_t>(st),
                                          static_cast<int32_t>(cnt), 0};
            }
        }
        run_off += s_wave_c[15];
        run_task += s_wave_t[15];
        __syncthreads();
    }

    if (tid == 0u) {
        d_num_tasks[0] = run_task;
    }
    for (uint32_t e = tid; e < num_experts; e += 512u) {
        s_counts[e] = s_offsets[e];
    }
    for (uint32_t p = run_off + tid; p < num_routes; p += 512u) {
        d_sorted_routes[p] = -1;
    }
    __syncthreads();

    for (uint32_t r = tid; r < num_routes; r += 512u) {
        const int32_t e = d_expert_ids[r];
        if (e >= 0 && static_cast<uint32_t>(e) < num_experts) {
            const uint32_t pos = atomicAdd(&s_counts[e], 1u);
            d_sorted_routes[pos] = static_cast<int32_t>(r);
        }
    }
}

// 3-bucket deterministic device-side sort for large prefill batches: splits each expert's
// routes into tight BM=256 (129..256), BM=128 (65..128), and BM=64 (1..64) task queues with
// zero extra weight reads and zero host sync.
__global__ __launch_bounds__(512) void moe_bucket_sort_multi_kernel(
    const int32_t* __restrict__ d_expert_ids,
    uint32_t num_routes,
    uint32_t num_experts,
    int32_t* __restrict__ d_sorted_routes,
    MoeTask* __restrict__ d_tasks_256,
    MoeTask* __restrict__ d_tasks_128,
    MoeTask* __restrict__ d_tasks_64,
    uint32_t* __restrict__ d_num_tasks) {
    __shared__ uint32_t s_counts[kMaxFastExperts];
    __shared__ uint32_t s_offsets[kMaxFastExperts];
    __shared__ uint32_t s_wave_c[16];
    __shared__ uint32_t s_wave_256[16];
    __shared__ uint32_t s_wave_128[16];
    __shared__ uint32_t s_wave_64[16];

    const uint32_t tid = threadIdx.x;
    const int wave = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31);

    for (uint32_t e = tid; e < num_experts; e += 512u) {
        s_counts[e] = 0u;
    }
    __syncthreads();

    for (uint32_t r = tid; r < num_routes; r += 512u) {
        const int32_t e = d_expert_ids[r];
        if (e >= 0 && static_cast<uint32_t>(e) < num_experts) {
            atomicAdd(&s_counts[e], 1u);
        }
    }
    __syncthreads();

    uint32_t run_off = 0u;
    uint32_t run_256 = 0u;
    uint32_t run_128 = 0u;
    uint32_t run_64 = 0u;
    for (uint32_t base = 0u; base < num_experts; base += 512u) {
        const uint32_t e = base + tid;
        const uint32_t c = (e < num_experts) ? s_counts[e] : 0u;
        const uint32_t full256 = c >> 8;
        const uint32_t rem = c & 255u;
        const uint32_t n256 = full256 + ((rem > 128u) ? 1u : 0u);
        const uint32_t n128 = (rem > 64u && rem <= 128u) ? 1u : 0u;
        const uint32_t n64 = (rem > 0u && rem <= 64u) ? 1u : 0u;

        const uint32_t inc_c = wave32_scan_inc(c, lane);
        const uint32_t inc_256 = wave32_scan_inc(n256, lane);
        const uint32_t inc_128 = wave32_scan_inc(n128, lane);
        const uint32_t inc_64 = wave32_scan_inc(n64, lane);
        if (lane == 31) {
            s_wave_c[wave] = inc_c;
            s_wave_256[wave] = inc_256;
            s_wave_128[wave] = inc_128;
            s_wave_64[wave] = inc_64;
        }
        __syncthreads();

        if (wave == 0) {
            const uint32_t sc = wave32_scan_inc((lane < 16) ? s_wave_c[lane] : 0u, lane);
            const uint32_t s2 = wave32_scan_inc((lane < 16) ? s_wave_256[lane] : 0u, lane);
            const uint32_t s1 = wave32_scan_inc((lane < 16) ? s_wave_128[lane] : 0u, lane);
            const uint32_t s0 = wave32_scan_inc((lane < 16) ? s_wave_64[lane] : 0u, lane);
            if (lane < 16) {
                s_wave_c[lane] = sc;
                s_wave_256[lane] = s2;
                s_wave_128[lane] = s1;
                s_wave_64[lane] = s0;
            }
        }
        __syncthreads();

        const uint32_t w_c = (wave > 0) ? s_wave_c[wave - 1] : 0u;
        const uint32_t w_256 = (wave > 0) ? s_wave_256[wave - 1] : 0u;
        const uint32_t w_128 = (wave > 0) ? s_wave_128[wave - 1] : 0u;
        const uint32_t w_64 = (wave > 0) ? s_wave_64[wave - 1] : 0u;
        if (e < num_experts) {
            const uint32_t e_off = run_off + w_c + inc_c - c;
            s_offsets[e] = e_off;
            const uint32_t t2 = run_256 + w_256 + inc_256 - n256;
            for (uint32_t k = 0u; k < n256; ++k) {
                const uint32_t st = e_off + k * 256u;
                const uint32_t cnt = min(256u, c - k * 256u);
                d_tasks_256[t2 + k] = MoeTask{static_cast<int32_t>(e), static_cast<int32_t>(st),
                                              static_cast<int32_t>(cnt), 0};
            }
            if (n128 != 0u) {
                const uint32_t t1 = run_128 + w_128 + inc_128 - 1u;
                d_tasks_128[t1] = MoeTask{static_cast<int32_t>(e),
                                          static_cast<int32_t>(e_off + full256 * 256u),
                                          static_cast<int32_t>(rem), 0};
            }
            if (n64 != 0u) {
                const uint32_t t0 = run_64 + w_64 + inc_64 - 1u;
                d_tasks_64[t0] = MoeTask{static_cast<int32_t>(e),
                                         static_cast<int32_t>(e_off + full256 * 256u),
                                         static_cast<int32_t>(rem), 0};
            }
        }
        run_off += s_wave_c[15];
        run_256 += s_wave_256[15];
        run_128 += s_wave_128[15];
        run_64 += s_wave_64[15];
        __syncthreads();
    }

    if (tid == 0u) {
        d_num_tasks[0] = run_256;
        d_num_tasks[1] = run_128;
        d_num_tasks[2] = run_64;
    }
    for (uint32_t e = tid; e < num_experts; e += 512u) {
        s_counts[e] = s_offsets[e];
    }
    for (uint32_t p = run_off + tid; p < num_routes; p += 512u) {
        d_sorted_routes[p] = -1;
    }
    __syncthreads();

    for (uint32_t r = tid; r < num_routes; r += 512u) {
        const int32_t e = d_expert_ids[r];
        if (e >= 0 && static_cast<uint32_t>(e) < num_experts) {
            const uint32_t pos = atomicAdd(&s_counts[e], 1u);
            d_sorted_routes[pos] = static_cast<int32_t>(r);
        }
    }
}

// ---------------- Path A: Fused Single-Token Decode (T = 1) ----------------
// Pre-rotated x_rot is read via L1 cache (no redundant per-CTA H128 or s_x LDS).

template <int BitsX2>
__global__ __launch_bounds__(256) void moe_w1_fused_decode_kernel(
    const uint8_t* __restrict__ d_w1_trellis,
    const loader::ExpertDescriptor* __restrict__ d_w1_desc,
    const uint16_t* __restrict__ d_w1_svh,
    const loader::ExpertDescriptor* __restrict__ d_w2_desc,
    const uint16_t* __restrict__ d_w2_suh,
    const _Float16* __restrict__ d_x_rot,
    const int32_t* __restrict__ d_expert_ids,
    _Float16* __restrict__ d_h_rot,
    uint32_t num_experts,
    uint32_t I,
    uint32_t H,
    float clamp_scale,
    bool shared_suh_index) {
    const uint32_t route = blockIdx.y;
    const uint32_t col_blk = blockIdx.x;
    const uint32_t col_base = col_blk * 128u;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const int32_t e = d_expert_ids[route];
    if (e < 0 || static_cast<uint32_t>(e) >= num_experts) {
        if (wave == 0) {
            const size_t out_base = static_cast<size_t>(route) * H + col_base;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                d_h_rot[out_base + lane + 32 * j] = _Float16(0.0f);
            }
        }
        return;
    }

    __shared__ float s_y[128];
    __shared__ uint32_t s_act[384];

    const loader::ExpertDescriptor w1d = d_w1_desc[e];
    const int tile_n = __builtin_amdgcn_readfirstlane(static_cast<int>(col_blk) * 8 + wave);
    const int k_tiles = static_cast<int>(I / 16u);
    const int n_tiles = static_cast<int>(H / 16u);
    const _Float16* x_base =
        d_x_rot + (shared_suh_index ? 0u : static_cast<size_t>(route) * I);
    float sum0 = 0.0f;
    float sum1 = 0.0f;

    const size_t tile_words = rate_tile_words<BitsX2>(w1d.bits_x2);
    const size_t tile_stride = static_cast<size_t>(n_tiles) * tile_words;
    const uint32_t* cur_ptr =
        reinterpret_cast<const uint32_t*>(d_w1_trellis + w1d.trellis_byte_offset) +
        static_cast<size_t>(tile_n) * tile_words;
    with_rate<BitsX2>(w1d.bits_x2, [&](auto rate) __attribute__((always_inline)) {
        using Reader = RateReader<decltype(rate)>;
        auto next = Reader::issue(cur_ptr);
        for (int k_base = 0; k_base < k_tiles; k_base += 48) {
            const int chunk_tiles = min(48, k_tiles - k_base);
            const int chunk_pairs = chunk_tiles * 8;
            for (int p = tid; p < chunk_pairs; p += 256) {
                s_act[p] = __builtin_bit_cast(
                    uint32_t, load_half2_pair(x_base, static_cast<size_t>(k_base * 8 + p)));
            }
            __syncthreads();
            for (int kk = 0; kk < chunk_tiles; ++kk) {
                const int k = k_base + kk;
                const Reader tile(next);
                if (k + 1 < k_tiles) {
                    next = Reader::issue(cur_ptr + tile_stride);
                }
                __builtin_amdgcn_sched_barrier(0);
                const int lp = kk * 8 + (lane & 3);
                const Half2Vec act0 = __builtin_bit_cast(Half2Vec, s_act[lp]);
                const Half2Vec act1 = __builtin_bit_cast(Half2Vec, s_act[lp + 4]);
                const Half2Vec w0 = __builtin_bit_cast(
                    Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<0>(), tile.template state<1>()));
                const Half2Vec w1 = __builtin_bit_cast(
                    Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<2>(), tile.template state<3>()));
                const Half2Vec w2 = __builtin_bit_cast(
                    Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<4>(), tile.template state<5>()));
                const Half2Vec w3 = __builtin_bit_cast(
                    Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<6>(), tile.template state<7>()));
                sum0 = __builtin_amdgcn_fdot2(w0, act0, sum0, false);
                sum0 = __builtin_amdgcn_fdot2(w1, act1, sum0, false);
                sum1 = __builtin_amdgcn_fdot2(w2, act0, sum1, false);
                sum1 = __builtin_amdgcn_fdot2(w3, act1, sum1, false);
                cur_ptr += tile_stride;
            }
            if (k_base + 48 < k_tiles) {
                __syncthreads();
            }
        }
    });

    sum0 += __shfl_down(sum0, 2, 4);
    sum0 += __shfl_down(sum0, 1, 4);
    sum1 += __shfl_down(sum1, 2, 4);
    sum1 += __shfl_down(sum1, 1, 4);
    if (!(lane & 3)) {
        const int c0 = wave * 16 + (lane >> 2);
        s_y[c0] = sum0;
        s_y[c0 + 8] = sum1;
    }
    __syncthreads();

    if (wave == 0) {
        const loader::ExpertDescriptor w2d = d_w2_desc[e];
        const size_t svh_base = static_cast<size_t>(w1d.svh_elem_offset) + col_base;
        const size_t suh_base = static_cast<size_t>(w2d.suh_elem_offset) + col_base;
        const size_t out_base = static_cast<size_t>(route) * H + col_base;

        float v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = s_y[lane + 32 * j];
        }
        strix_trellis::hadamard128(v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j;
            const float act_in = v[j] * __half2float(__ushort_as_half(d_w1_svh[svh_base + idx]));
            const float act_out = clamped_relu2(act_in, clamp_scale);
            v[j] = act_out * __half2float(__ushort_as_half(d_w2_suh[suh_base + idx]));
        }
        strix_trellis::hadamard128(v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            d_h_rot[out_base + lane + 32 * j] = _Float16(v[j]);
        }
    }
}

template <int BitsX2>
__global__ __launch_bounds__(256) void moe_w2_fused_decode_kernel(
    const uint8_t* __restrict__ d_w2_trellis,
    const loader::ExpertDescriptor* __restrict__ d_w2_desc,
    const uint16_t* __restrict__ d_w2_svh,
    const _Float16* __restrict__ d_h_rot,
    const int32_t* __restrict__ d_expert_ids,
    float* __restrict__ d_out_routes,
    uint32_t num_experts,
    uint32_t H,
    uint32_t I) {
    const uint32_t route = blockIdx.y;
    const uint32_t col_blk = blockIdx.x;
    const uint32_t col_base = col_blk * 128u;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const int32_t e = d_expert_ids[route];
    if (e < 0 || static_cast<uint32_t>(e) >= num_experts) {
        if (wave == 0) {
            const size_t out_base = static_cast<size_t>(route) * I + col_base;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                d_out_routes[out_base + lane + 32 * j] = 0.0f;
            }
        }
        return;
    }

    __shared__ float s_y[128];

    const loader::ExpertDescriptor w2d = d_w2_desc[e];
    const int tile_n = __builtin_amdgcn_readfirstlane(static_cast<int>(col_blk) * 8 + wave);
    const int k_tiles = static_cast<int>(H / 16u);
    const int n_tiles = static_cast<int>(I / 16u);
    const _Float16* h_base = d_h_rot + static_cast<size_t>(route) * H;
    float sum0 = 0.0f;
    float sum1 = 0.0f;

    const size_t tile_words = rate_tile_words<BitsX2>(w2d.bits_x2);
    const size_t tile_stride = static_cast<size_t>(n_tiles) * tile_words;
    const uint32_t* cur_ptr =
        reinterpret_cast<const uint32_t*>(d_w2_trellis + w2d.trellis_byte_offset) +
        static_cast<size_t>(tile_n) * tile_words;
    with_rate<BitsX2>(w2d.bits_x2, [&](auto rate) __attribute__((always_inline)) {
        using Reader = RateReader<decltype(rate)>;
        auto next = Reader::issue(cur_ptr);
        for (int k = 0; k < k_tiles; ++k) {
            const Reader tile(next);
            const int u_off = k * 8 + (lane & 3);
            const Half2Vec act0 = load_half2_pair(h_base, static_cast<size_t>(u_off));
            const Half2Vec act1 = load_half2_pair(h_base, static_cast<size_t>(u_off + 4));
            if (k + 1 < k_tiles) {
                next = Reader::issue(cur_ptr + tile_stride);
            }
            __builtin_amdgcn_sched_barrier(0);
            const Half2Vec w0 = __builtin_bit_cast(
                Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<0>(), tile.template state<1>()));
            const Half2Vec w1 = __builtin_bit_cast(
                Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<2>(), tile.template state<3>()));
            const Half2Vec w2 = __builtin_bit_cast(
                Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<4>(), tile.template state<5>()));
            const Half2Vec w3 = __builtin_bit_cast(
                Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<6>(), tile.template state<7>()));
            sum0 = __builtin_amdgcn_fdot2(w0, act0, sum0, false);
            sum0 = __builtin_amdgcn_fdot2(w1, act1, sum0, false);
            sum1 = __builtin_amdgcn_fdot2(w2, act0, sum1, false);
            sum1 = __builtin_amdgcn_fdot2(w3, act1, sum1, false);
            cur_ptr += tile_stride;
        }
    });

    sum0 += __shfl_down(sum0, 2, 4);
    sum0 += __shfl_down(sum0, 1, 4);
    sum1 += __shfl_down(sum1, 2, 4);
    sum1 += __shfl_down(sum1, 1, 4);
    if (!(lane & 3)) {
        const int c0 = wave * 16 + (lane >> 2);
        s_y[c0] = sum0;
        s_y[c0 + 8] = sum1;
    }
    __syncthreads();

    if (wave == 0) {
        const size_t svh_base = static_cast<size_t>(w2d.svh_elem_offset) + col_base;
        const size_t out_base = static_cast<size_t>(route) * I + col_base;
        float v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = s_y[lane + 32 * j];
        }
        strix_trellis::hadamard128(v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j;
            d_out_routes[out_base + idx] =
                v[j] * __half2float(__ushort_as_half(d_w2_svh[svh_base + idx]));
        }
    }
}

template <int BitsX2>
__global__ __launch_bounds__(256) void moe_w2_split_decode_kernel(
    const uint8_t* __restrict__ d_w2_trellis,
    const loader::ExpertDescriptor* __restrict__ d_w2_desc,
    const _Float16* __restrict__ d_h_rot,
    const int32_t* __restrict__ d_expert_ids,
    float* __restrict__ d_partial,
    uint32_t num_experts,
    uint32_t num_routes,
    uint32_t H,
    uint32_t I) {
    const uint32_t route = blockIdx.y;
    const uint32_t col_blk = blockIdx.x;
    const uint32_t split = blockIdx.z;
    const uint32_t splits = gridDim.z;
    const uint32_t col_base = col_blk * 128u;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float* dst = d_partial +
                 (static_cast<size_t>(split) * num_routes + route) * I +
                 col_base + wave * 16 + (lane >> 2);
    const int32_t e = d_expert_ids[route];
    if (e < 0 || static_cast<uint32_t>(e) >= num_experts) {
        if (!(lane & 3)) {
            dst[0] = 0.0f;
            dst[8] = 0.0f;
        }
        return;
    }

    __shared__ uint32_t s_act[512];

    const loader::ExpertDescriptor w2d = d_w2_desc[e];
    const int tile_n = __builtin_amdgcn_readfirstlane(static_cast<int>(col_blk) * 8 + wave);
    const int k_tiles = static_cast<int>(H / 16u);
    const int n_tiles = static_cast<int>(I / 16u);
    const int k_begin = (k_tiles * static_cast<int>(split)) / static_cast<int>(splits);
    const int k_end = (k_tiles * static_cast<int>(split + 1u)) / static_cast<int>(splits);
    const _Float16* h_base = d_h_rot + static_cast<size_t>(route) * H;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    if (k_begin < k_end) {
        const size_t tile_words = rate_tile_words<BitsX2>(w2d.bits_x2);
        const size_t tile_stride = static_cast<size_t>(n_tiles) * tile_words;
        const uint32_t* cur_ptr =
            reinterpret_cast<const uint32_t*>(d_w2_trellis + w2d.trellis_byte_offset) +
            (static_cast<size_t>(k_begin) * n_tiles + static_cast<size_t>(tile_n)) * tile_words;
        with_rate<BitsX2>(w2d.bits_x2, [&](auto rate) __attribute__((always_inline)) {
            using Reader = RateReader<decltype(rate)>;
            auto next = Reader::issue(cur_ptr);
            for (int k_base = k_begin; k_base < k_end; k_base += 64) {
                const int chunk_tiles = min(64, k_end - k_base);
                const int chunk_pairs = chunk_tiles * 8;
                for (int p = tid; p < chunk_pairs; p += 256) {
                    s_act[p] = __builtin_bit_cast(
                        uint32_t, load_half2_pair(h_base, static_cast<size_t>(k_base * 8 + p)));
                }
                __syncthreads();
                for (int kk = 0; kk < chunk_tiles; ++kk) {
                    const int k = k_base + kk;
                    const Reader tile(next);
                    if (k + 1 < k_end) {
                        next = Reader::issue(cur_ptr + tile_stride);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    const int lp = kk * 8 + (lane & 3);
                    const Half2Vec act0 = __builtin_bit_cast(Half2Vec, s_act[lp]);
                    const Half2Vec act1 = __builtin_bit_cast(Half2Vec, s_act[lp + 4]);
                    const Half2Vec w0 = __builtin_bit_cast(
                        Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<0>(), tile.template state<1>()));
                    const Half2Vec w1 = __builtin_bit_cast(
                        Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<2>(), tile.template state<3>()));
                    const Half2Vec w2 = __builtin_bit_cast(
                        Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<4>(), tile.template state<5>()));
                    const Half2Vec w3 = __builtin_bit_cast(
                        Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<6>(), tile.template state<7>()));
                    sum0 = __builtin_amdgcn_fdot2(w0, act0, sum0, false);
                    sum0 = __builtin_amdgcn_fdot2(w1, act1, sum0, false);
                    sum1 = __builtin_amdgcn_fdot2(w2, act0, sum1, false);
                    sum1 = __builtin_amdgcn_fdot2(w3, act1, sum1, false);
                    cur_ptr += tile_stride;
                }
                if (k_base + 64 < k_end) {
                    __syncthreads();
                }
            }
        });
    }

    sum0 += __shfl_down(sum0, 2, 4);
    sum0 += __shfl_down(sum0, 1, 4);
    sum1 += __shfl_down(sum1, 2, 4);
    sum1 += __shfl_down(sum1, 1, 4);
    if (!(lane & 3)) {
        dst[0] = sum0;
        dst[8] = sum1;
    }
}

// Fused Split-K partial reduction + H128 + svh + weighted top-k reduction (zero extra passes).
__global__ __launch_bounds__(128) void moe_w2_split_reduce_kernel(
    const float* __restrict__ d_partial,
    const int32_t* __restrict__ d_expert_ids,
    const float* __restrict__ d_expert_weights,
    const loader::ExpertDescriptor* __restrict__ d_w2_desc,
    const uint16_t* __restrict__ d_w2_svh,
    float* __restrict__ d_output,
    uint32_t num_experts,
    uint32_t num_routes,
    uint32_t top_k,
    uint32_t I,
    uint32_t splits,
    float routed_scale) {
    const uint32_t blk = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    const uint32_t col_base = blk * 128u;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_acc[4][128];

    float acc[4] = {};
    for (uint32_t slot = static_cast<uint32_t>(wave); slot < top_k; slot += 4u) {
        const uint32_t route = tok * top_k + slot;
        const int32_t e = d_expert_ids[route];
        const float wt = d_expert_weights[route] * routed_scale;
        if (wt == 0.0f || e < 0 || static_cast<uint32_t>(e) >= num_experts) {
            continue;
        }
        float v[4] = {};
        for (uint32_t s = 0; s < splits; ++s) {
            const size_t p_base =
                (static_cast<size_t>(s) * num_routes + route) * I + col_base;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] += d_partial[p_base + lane + 32 * j];
            }
        }
        strix_trellis::hadamard128(v);
        const size_t svh_base =
            static_cast<size_t>(d_w2_desc[e].svh_elem_offset) + col_base;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j;
            acc[j] = fmaf(
                v[j] * __half2float(__ushort_as_half(d_w2_svh[svh_base + idx])), wt, acc[j]);
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        s_acc[wave][lane + 32 * j] = acc[j];
    }
    __syncthreads();

    if (wave == 0) {
        const size_t out_base = static_cast<size_t>(tok) * I + col_base;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j;
            d_output[out_base + idx] =
                s_acc[0][idx] + s_acc[1][idx] + s_acc[2][idx] + s_acc[3][idx];
        }
    }
}

// ---------------- Path B1: Grouped Multi-Token Decode (2 <= T <= 8, or low avg_rows) ----------------
// Grid-stride task loop reduces dead CTAs when num_tasks < max_tasks; LDS activation staging
// + dual-issue {0,2,1,3} dot ordering accelerates shared-expert (count > 1) routes.

template <int BitsX2, int MaxRows>
__global__ __launch_bounds__(256) void moe_w1_grouped_decode_kernel(
    const uint8_t* __restrict__ d_w1_trellis,
    const loader::ExpertDescriptor* __restrict__ d_w1_desc,
    const uint16_t* __restrict__ d_w1_svh,
    const loader::ExpertDescriptor* __restrict__ d_w2_desc,
    const uint16_t* __restrict__ d_w2_suh,
    const _Float16* __restrict__ d_x_rot,
    const int32_t* __restrict__ d_sorted_routes,
    const MoeTask* __restrict__ d_tasks,
    const uint32_t* __restrict__ d_num_tasks,
    _Float16* __restrict__ d_h_rot,
    uint32_t I,
    uint32_t H,
    uint32_t top_k,
    bool shared_suh_index,
    float clamp_scale) {
    static_assert(MaxRows <= 8, "parallel epilogue assumes MaxRows <= 8 waves");
    const uint32_t n_tasks = d_num_tasks[0];
    if (blockIdx.y >= n_tasks) return;

    const uint32_t col_blk = blockIdx.x;
    const uint32_t col_base = col_blk * 128u;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int tile_n = __builtin_amdgcn_readfirstlane(static_cast<int>(col_blk) * 8 + wave);
    const int k_tiles = static_cast<int>(I / 16u);
    const int n_tiles = static_cast<int>(H / 16u);

    constexpr int kChunkTiles = (MaxRows <= 4) ? 48 : 24;
    constexpr int kChunkPairs = kChunkTiles * 8;
    __shared__ float s_y[MaxRows][128];
    __shared__ uint32_t s_act[MaxRows][kChunkPairs];
    __shared__ int32_t s_x_row[MaxRows];

    for (uint32_t task_idx = blockIdx.y; task_idx < n_tasks; task_idx += gridDim.y) {
        const MoeTask task = d_tasks[task_idx];
        const int32_t e = task.expert_id;
        const int start = task.start;
        const int count = task.count;

        if (shared_suh_index) {
            if (tid < count) {
                const int32_t orig_r = d_sorted_routes[start + tid];
                s_x_row[tid] = (orig_r >= 0)
                                   ? static_cast<int32_t>(static_cast<uint32_t>(orig_r) / top_k)
                                   : 0;
            }
            __syncthreads();
        }

        const loader::ExpertDescriptor w1d = d_w1_desc[e];
        const loader::ExpertDescriptor w2d = d_w2_desc[e];
        const size_t svh_base = static_cast<size_t>(w1d.svh_elem_offset) + col_base;
        const size_t suh_base = static_cast<size_t>(w2d.suh_elem_offset) + col_base;

        const size_t tile_words = rate_tile_words<BitsX2>(w1d.bits_x2);
        const size_t tile_stride = static_cast<size_t>(n_tiles) * tile_words;
        const uint32_t* cur_ptr =
            reinterpret_cast<const uint32_t*>(d_w1_trellis + w1d.trellis_byte_offset) +
            static_cast<size_t>(tile_n) * tile_words;
        with_rate<BitsX2>(w1d.bits_x2, [&](auto rate) __attribute__((always_inline)) {
            using Reader = RateReader<decltype(rate)>;
            auto next = Reader::issue(cur_ptr);

            if (count == 1) {
                const size_t xr0 =
                    shared_suh_index ? static_cast<size_t>(s_x_row[0]) : static_cast<size_t>(start);
                const _Float16* x_row_0 = d_x_rot + xr0 * I;
                float s0 = 0.0f;
                float s1 = 0.0f;
                for (int k_base = 0; k_base < k_tiles; k_base += kChunkTiles) {
                    const int chunk_tiles = min(kChunkTiles, k_tiles - k_base);
                    const int chunk_pairs = chunk_tiles * 8;
                    for (int p = tid; p < chunk_pairs; p += 256) {
                        s_act[0][p] = __builtin_bit_cast(
                            uint32_t, load_half2_pair(x_row_0, static_cast<size_t>(k_base * 8 + p)));
                    }
                    __syncthreads();
                    for (int kk = 0; kk < chunk_tiles; ++kk) {
                        const int k = k_base + kk;
                        const Reader tile(next);
                        if (k + 1 < k_tiles) {
                            next = Reader::issue(cur_ptr + tile_stride);
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        const int lp = kk * 8 + (lane & 3);
                        const Half2Vec act0 = __builtin_bit_cast(Half2Vec, s_act[0][lp]);
                        const Half2Vec act1 = __builtin_bit_cast(Half2Vec, s_act[0][lp + 4]);
                        const Half2Vec w0 = __builtin_bit_cast(
                            Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<0>(), tile.template state<1>()));
                        const Half2Vec w1 = __builtin_bit_cast(
                            Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<2>(), tile.template state<3>()));
                        const Half2Vec w2 = __builtin_bit_cast(
                            Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<4>(), tile.template state<5>()));
                        const Half2Vec w3 = __builtin_bit_cast(
                            Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<6>(), tile.template state<7>()));
                        s0 = __builtin_amdgcn_fdot2(act0, w0, s0, false);
                        s1 = __builtin_amdgcn_fdot2(act0, w2, s1, false);
                        s0 = __builtin_amdgcn_fdot2(act1, w1, s0, false);
                        s1 = __builtin_amdgcn_fdot2(act1, w3, s1, false);
                        cur_ptr += tile_stride;
                    }
                    if (k_base + kChunkTiles < k_tiles) {
                        __syncthreads();
                    }
                }
                s0 += __shfl_down(s0, 2, 4);
                s0 += __shfl_down(s0, 1, 4);
                s1 += __shfl_down(s1, 2, 4);
                s1 += __shfl_down(s1, 1, 4);
                if (!(lane & 3)) {
                    const int c0 = wave * 16 + (lane >> 2);
                    s_y[0][c0] = s0;
                    s_y[0][c0 + 8] = s1;
                }
                __syncthreads();
                if (wave == 0) {
                    float v[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        v[j] = s_y[0][lane + 32 * j];
                    }
                    strix_trellis::hadamard128(v);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int idx = lane + 32 * j;
                        const float act_in =
                            v[j] * __half2float(__ushort_as_half(d_w1_svh[svh_base + idx]));
                        const float act_out = clamped_relu2(act_in, clamp_scale);
                        v[j] = act_out * __half2float(__ushort_as_half(d_w2_suh[suh_base + idx]));
                    }
                    strix_trellis::hadamard128(v);
                    const size_t out_base = static_cast<size_t>(start) * H + col_base;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        d_h_rot[out_base + lane + 32 * j] = _Float16(v[j]);
                    }
                }
            } else if (count == 2) {
                const size_t xr0 =
                    shared_suh_index ? static_cast<size_t>(s_x_row[0]) : static_cast<size_t>(start);
                const size_t xr1 =
                    shared_suh_index ? static_cast<size_t>(s_x_row[1]) : static_cast<size_t>(start + 1);
                const _Float16* x_row_0 = d_x_rot + xr0 * I;
                const _Float16* x_row_1 = d_x_rot + xr1 * I;
                float s0_0 = 0.0f, s1_0 = 0.0f;
                float s0_1 = 0.0f, s1_1 = 0.0f;
                for (int k_base = 0; k_base < k_tiles; k_base += kChunkTiles) {
                    const int chunk_tiles = min(kChunkTiles, k_tiles - k_base);
                    const int chunk_pairs = chunk_tiles * 8;
                    for (int p = tid; p < chunk_pairs; p += 256) {
                        s_act[0][p] = __builtin_bit_cast(
                            uint32_t, load_half2_pair(x_row_0, static_cast<size_t>(k_base * 8 + p)));
                        s_act[1][p] = __builtin_bit_cast(
                            uint32_t, load_half2_pair(x_row_1, static_cast<size_t>(k_base * 8 + p)));
                    }
                    __syncthreads();
                    for (int kk = 0; kk < chunk_tiles; ++kk) {
                        const int k = k_base + kk;
                        const Reader tile(next);
                        if (k + 1 < k_tiles) {
                            next = Reader::issue(cur_ptr + tile_stride);
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        const int lp = kk * 8 + (lane & 3);
                        const Half2Vec a0_0 = __builtin_bit_cast(Half2Vec, s_act[0][lp]);
                        const Half2Vec a1_0 = __builtin_bit_cast(Half2Vec, s_act[0][lp + 4]);
                        const Half2Vec a0_1 = __builtin_bit_cast(Half2Vec, s_act[1][lp]);
                        const Half2Vec a1_1 = __builtin_bit_cast(Half2Vec, s_act[1][lp + 4]);
                        const Half2Vec w0 = __builtin_bit_cast(
                            Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<0>(), tile.template state<1>()));
                        const Half2Vec w1 = __builtin_bit_cast(
                            Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<2>(), tile.template state<3>()));
                        const Half2Vec w2 = __builtin_bit_cast(
                            Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<4>(), tile.template state<5>()));
                        const Half2Vec w3 = __builtin_bit_cast(
                            Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<6>(), tile.template state<7>()));
                        s0_0 = __builtin_amdgcn_fdot2(a0_0, w0, s0_0, false);
                        s1_0 = __builtin_amdgcn_fdot2(a0_0, w2, s1_0, false);
                        s0_0 = __builtin_amdgcn_fdot2(a1_0, w1, s0_0, false);
                        s1_0 = __builtin_amdgcn_fdot2(a1_0, w3, s1_0, false);
                        s0_1 = __builtin_amdgcn_fdot2(a0_1, w0, s0_1, false);
                        s1_1 = __builtin_amdgcn_fdot2(a0_1, w2, s1_1, false);
                        s0_1 = __builtin_amdgcn_fdot2(a1_1, w1, s0_1, false);
                        s1_1 = __builtin_amdgcn_fdot2(a1_1, w3, s1_1, false);
                        cur_ptr += tile_stride;
                    }
                    if (k_base + kChunkTiles < k_tiles) {
                        __syncthreads();
                    }
                }
                s0_0 += __shfl_down(s0_0, 2, 4); s0_0 += __shfl_down(s0_0, 1, 4);
                s1_0 += __shfl_down(s1_0, 2, 4); s1_0 += __shfl_down(s1_0, 1, 4);
                s0_1 += __shfl_down(s0_1, 2, 4); s0_1 += __shfl_down(s0_1, 1, 4);
                s1_1 += __shfl_down(s1_1, 2, 4); s1_1 += __shfl_down(s1_1, 1, 4);
                if (!(lane & 3)) {
                    const int c0 = wave * 16 + (lane >> 2);
                    s_y[0][c0] = s0_0; s_y[0][c0 + 8] = s1_0;
                    s_y[1][c0] = s0_1; s_y[1][c0 + 8] = s1_1;
                }
                __syncthreads();
                if (wave < 2) {
                    const int u = wave;
                    float v[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        v[j] = s_y[u][lane + 32 * j];
                    }
                    strix_trellis::hadamard128(v);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int idx = lane + 32 * j;
                        const float act_in =
                            v[j] * __half2float(__ushort_as_half(d_w1_svh[svh_base + idx]));
                        const float act_out = clamped_relu2(act_in, clamp_scale);
                        v[j] = act_out * __half2float(__ushort_as_half(d_w2_suh[suh_base + idx]));
                    }
                    strix_trellis::hadamard128(v);
                    const size_t out_base = static_cast<size_t>(start + u) * H + col_base;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        d_h_rot[out_base + lane + 32 * j] = _Float16(v[j]);
                    }
                }
            } else {
                float sums[MaxRows][2] = {};
                for (int k_base = 0; k_base < k_tiles; k_base += kChunkTiles) {
                    const int chunk_tiles = min(kChunkTiles, k_tiles - k_base);
                    const int chunk_pairs = chunk_tiles * 8;
                    for (int u = 0; u < count; ++u) {
                        const size_t xr = shared_suh_index
                                              ? static_cast<size_t>(s_x_row[u])
                                              : static_cast<size_t>(start + u);
                        const _Float16* ar = d_x_rot + xr * I;
                        for (int p = tid; p < chunk_pairs; p += 256) {
                            s_act[u][p] = __builtin_bit_cast(
                                uint32_t, load_half2_pair(ar, static_cast<size_t>(k_base * 8 + p)));
                        }
                    }
                    __syncthreads();
                    for (int kk = 0; kk < chunk_tiles; ++kk) {
                        const int k = k_base + kk;
                        const Reader tile(next);
                        if (k + 1 < k_tiles) {
                            next = Reader::issue(cur_ptr + tile_stride);
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        const int lp = kk * 8 + (lane & 3);
                        const Half2Vec w0 = __builtin_bit_cast(
                            Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<0>(), tile.template state<1>()));
                        const Half2Vec w1 = __builtin_bit_cast(
                            Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<2>(), tile.template state<3>()));
                        const Half2Vec w2 = __builtin_bit_cast(
                            Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<4>(), tile.template state<5>()));
                        const Half2Vec w3 = __builtin_bit_cast(
                            Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<6>(), tile.template state<7>()));
                        #pragma unroll
                        for (int u = 0; u < MaxRows; ++u) {
                            if (u < count) {
                                const Half2Vec a0 = __builtin_bit_cast(Half2Vec, s_act[u][lp]);
                                const Half2Vec a1 = __builtin_bit_cast(Half2Vec, s_act[u][lp + 4]);
                                sums[u][0] = __builtin_amdgcn_fdot2(a0, w0, sums[u][0], false);
                                sums[u][1] = __builtin_amdgcn_fdot2(a0, w2, sums[u][1], false);
                                sums[u][0] = __builtin_amdgcn_fdot2(a1, w1, sums[u][0], false);
                                sums[u][1] = __builtin_amdgcn_fdot2(a1, w3, sums[u][1], false);
                            }
                        }
                        cur_ptr += tile_stride;
                    }
                    if (k_base + kChunkTiles < k_tiles) {
                        __syncthreads();
                    }
                }

                #pragma unroll
                for (int u = 0; u < MaxRows; ++u) {
                    if (u < count) {
                        float s0 = sums[u][0];
                        float s1 = sums[u][1];
                        s0 += __shfl_down(s0, 2, 4);
                        s0 += __shfl_down(s0, 1, 4);
                        s1 += __shfl_down(s1, 2, 4);
                        s1 += __shfl_down(s1, 1, 4);
                        if (!(lane & 3)) {
                            const int c0 = wave * 16 + (lane >> 2);
                            s_y[u][c0] = s0;
                            s_y[u][c0 + 8] = s1;
                        }
                    }
                }
                __syncthreads();

                if (wave < count) {
                    const int u = wave;
                    float v[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        v[j] = s_y[u][lane + 32 * j];
                    }
                    strix_trellis::hadamard128(v);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int idx = lane + 32 * j;
                        const float act_in =
                            v[j] * __half2float(__ushort_as_half(d_w1_svh[svh_base + idx]));
                        const float act_out = clamped_relu2(act_in, clamp_scale);
                        v[j] = act_out * __half2float(__ushort_as_half(d_w2_suh[suh_base + idx]));
                    }
                    strix_trellis::hadamard128(v);
                    const size_t out_base = static_cast<size_t>(start + u) * H + col_base;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        d_h_rot[out_base + lane + 32 * j] = _Float16(v[j]);
                    }
                }
            }
        });
        if (task_idx + gridDim.y < n_tasks) {
            __syncthreads();
        }
    }
}

template <int BitsX2, int MaxRows>
__global__ __launch_bounds__(256) void moe_w2_grouped_decode_kernel(
    const uint8_t* __restrict__ d_w2_trellis,
    const loader::ExpertDescriptor* __restrict__ d_w2_desc,
    const uint16_t* __restrict__ d_w2_svh,
    const _Float16* __restrict__ d_h_rot,
    const int32_t* __restrict__ d_sorted_routes,
    const MoeTask* __restrict__ d_tasks,
    const uint32_t* __restrict__ d_num_tasks,
    float* __restrict__ d_out_routes,
    uint32_t H,
    uint32_t I) {
    static_assert(MaxRows <= 8, "parallel epilogue assumes MaxRows <= 8 waves");
    const uint32_t n_tasks = d_num_tasks[0];
    if (blockIdx.y >= n_tasks) return;

    const uint32_t col_blk = blockIdx.x;
    const uint32_t col_base = col_blk * 128u;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int tile_n = __builtin_amdgcn_readfirstlane(static_cast<int>(col_blk) * 8 + wave);
    const int k_tiles = static_cast<int>(H / 16u);
    const int n_tiles = static_cast<int>(I / 16u);

    __shared__ float s_y[MaxRows][128];
    __shared__ uint32_t s_act[MaxRows][64];
    __shared__ int32_t s_routes[MaxRows];

    for (uint32_t task_idx = blockIdx.y; task_idx < n_tasks; task_idx += gridDim.y) {
        const MoeTask task = d_tasks[task_idx];
        const int32_t e = task.expert_id;
        const int start = task.start;
        const int count = task.count;

        if (tid < count) {
            s_routes[tid] = d_sorted_routes[start + tid];
        }

        const loader::ExpertDescriptor w2d = d_w2_desc[e];
        const size_t svh_base = static_cast<size_t>(w2d.svh_elem_offset) + col_base;
        const _Float16* h_base = d_h_rot + static_cast<size_t>(start) * H;

        const size_t tile_words = rate_tile_words<BitsX2>(w2d.bits_x2);
        const size_t tile_stride = static_cast<size_t>(n_tiles) * tile_words;
        const uint32_t* cur_ptr =
            reinterpret_cast<const uint32_t*>(d_w2_trellis + w2d.trellis_byte_offset) +
            static_cast<size_t>(tile_n) * tile_words;
        with_rate<BitsX2>(w2d.bits_x2, [&](auto rate) __attribute__((always_inline)) {
            using Reader = RateReader<decltype(rate)>;
            auto next = Reader::issue(cur_ptr);

            if (count == 1) {
                float s0 = 0.0f;
                float s1 = 0.0f;
                for (int k = 0; k < k_tiles; ++k) {
                    const Reader tile(next);
                    const int u_off = k * 8 + (lane & 3);
                    const Half2Vec act0 = load_half2_pair(h_base, static_cast<size_t>(u_off));
                    const Half2Vec act1 = load_half2_pair(h_base, static_cast<size_t>(u_off + 4));
                    if (k + 1 < k_tiles) {
                        next = Reader::issue(cur_ptr + tile_stride);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    const Half2Vec w0 = __builtin_bit_cast(
                        Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<0>(), tile.template state<1>()));
                    const Half2Vec w1 = __builtin_bit_cast(
                        Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<2>(), tile.template state<3>()));
                    const Half2Vec w2 = __builtin_bit_cast(
                        Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<4>(), tile.template state<5>()));
                    const Half2Vec w3 = __builtin_bit_cast(
                        Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<6>(), tile.template state<7>()));
                    s0 = __builtin_amdgcn_fdot2(act0, w0, s0, false);
                    s1 = __builtin_amdgcn_fdot2(act0, w2, s1, false);
                    s0 = __builtin_amdgcn_fdot2(act1, w1, s0, false);
                    s1 = __builtin_amdgcn_fdot2(act1, w3, s1, false);
                    cur_ptr += tile_stride;
                }
                s0 += __shfl_down(s0, 2, 4);
                s0 += __shfl_down(s0, 1, 4);
                s1 += __shfl_down(s1, 2, 4);
                s1 += __shfl_down(s1, 1, 4);
                if (!(lane & 3)) {
                    const int c0 = wave * 16 + (lane >> 2);
                    s_y[0][c0] = s0;
                    s_y[0][c0 + 8] = s1;
                }
                __syncthreads();
                if (wave == 0) {
                    float v[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        v[j] = s_y[0][lane + 32 * j];
                    }
                    strix_trellis::hadamard128(v);
                    const int orig_route = s_routes[0];
                    if (orig_route >= 0) {
                        const size_t out_base = static_cast<size_t>(orig_route) * I + col_base;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int idx = lane + 32 * j;
                            d_out_routes[out_base + idx] =
                                v[j] * __half2float(__ushort_as_half(d_w2_svh[svh_base + idx]));
                        }
                    }
                }
            } else if (count == 2) {
                const _Float16* h_row_0 = h_base;
                const _Float16* h_row_1 = h_base + H;
                float s0_0 = 0.0f, s1_0 = 0.0f;
                float s0_1 = 0.0f, s1_1 = 0.0f;
                for (int k_base = 0; k_base < k_tiles; k_base += 8) {
                    if (tid < 128) {
                        const int u = tid >> 6;
                        const int p = tid & 63;
                        const _Float16* hr = (u == 0) ? h_row_0 : h_row_1;
                        s_act[u][p] = (k_base + (p >> 3) < k_tiles)
                                          ? __builtin_bit_cast(uint32_t, load_half2_pair(hr, static_cast<size_t>(k_base * 8 + p)))
                                          : 0u;
                    }
                    __syncthreads();
                    for (int kk = 0; kk < 8 && k_base + kk < k_tiles; ++kk) {
                        const int k = k_base + kk;
                        const Reader tile(next);
                        if (k + 1 < k_tiles) {
                            next = Reader::issue(cur_ptr + tile_stride);
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        const int lp = kk * 8 + (lane & 3);
                        const Half2Vec a0_0 = __builtin_bit_cast(Half2Vec, s_act[0][lp]);
                        const Half2Vec a1_0 = __builtin_bit_cast(Half2Vec, s_act[0][lp + 4]);
                        const Half2Vec a0_1 = __builtin_bit_cast(Half2Vec, s_act[1][lp]);
                        const Half2Vec a1_1 = __builtin_bit_cast(Half2Vec, s_act[1][lp + 4]);
                        const Half2Vec w0 = __builtin_bit_cast(
                            Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<0>(), tile.template state<1>()));
                        const Half2Vec w1 = __builtin_bit_cast(
                            Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<2>(), tile.template state<3>()));
                        const Half2Vec w2 = __builtin_bit_cast(
                            Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<4>(), tile.template state<5>()));
                        const Half2Vec w3 = __builtin_bit_cast(
                            Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<6>(), tile.template state<7>()));
                        s0_0 = __builtin_amdgcn_fdot2(a0_0, w0, s0_0, false);
                        s1_0 = __builtin_amdgcn_fdot2(a0_0, w2, s1_0, false);
                        s0_0 = __builtin_amdgcn_fdot2(a1_0, w1, s0_0, false);
                        s1_0 = __builtin_amdgcn_fdot2(a1_0, w3, s1_0, false);
                        s0_1 = __builtin_amdgcn_fdot2(a0_1, w0, s0_1, false);
                        s1_1 = __builtin_amdgcn_fdot2(a0_1, w2, s1_1, false);
                        s0_1 = __builtin_amdgcn_fdot2(a1_1, w1, s0_1, false);
                        s1_1 = __builtin_amdgcn_fdot2(a1_1, w3, s1_1, false);
                        cur_ptr += tile_stride;
                    }
                    __syncthreads();
                }
                s0_0 += __shfl_down(s0_0, 2, 4); s0_0 += __shfl_down(s0_0, 1, 4);
                s1_0 += __shfl_down(s1_0, 2, 4); s1_0 += __shfl_down(s1_0, 1, 4);
                s0_1 += __shfl_down(s0_1, 2, 4); s0_1 += __shfl_down(s0_1, 1, 4);
                s1_1 += __shfl_down(s1_1, 2, 4); s1_1 += __shfl_down(s1_1, 1, 4);
                if (!(lane & 3)) {
                    const int c0 = wave * 16 + (lane >> 2);
                    s_y[0][c0] = s0_0; s_y[0][c0 + 8] = s1_0;
                    s_y[1][c0] = s0_1; s_y[1][c0 + 8] = s1_1;
                }
                __syncthreads();
                if (wave < 2) {
                    const int u = wave;
                    float v[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        v[j] = s_y[u][lane + 32 * j];
                    }
                    strix_trellis::hadamard128(v);
                    const int orig_route = s_routes[u];
                    if (orig_route >= 0) {
                        const size_t out_base = static_cast<size_t>(orig_route) * I + col_base;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int idx = lane + 32 * j;
                            d_out_routes[out_base + idx] =
                                v[j] * __half2float(__ushort_as_half(d_w2_svh[svh_base + idx]));
                        }
                    }
                }
            } else {
                float sums[MaxRows][2] = {};
                for (int k_base = 0; k_base < k_tiles; k_base += 8) {
                    const int total_pairs = count * 64;
                    for (int q = tid; q < total_pairs; q += 256) {
                        const int u = q >> 6;
                        const int p = q & 63;
                        const _Float16* hr = h_base + static_cast<size_t>(u) * H;
                        s_act[u][p] = (k_base + (p >> 3) < k_tiles)
                                          ? __builtin_bit_cast(uint32_t, load_half2_pair(hr, static_cast<size_t>(k_base * 8 + p)))
                                          : 0u;
                    }
                    __syncthreads();
                    for (int kk = 0; kk < 8 && k_base + kk < k_tiles; ++kk) {
                        const int k = k_base + kk;
                        const Reader tile(next);
                        if (k + 1 < k_tiles) {
                            next = Reader::issue(cur_ptr + tile_stride);
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        const int lp = kk * 8 + (lane & 3);
                        const Half2Vec w0 = __builtin_bit_cast(
                            Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<0>(), tile.template state<1>()));
                        const Half2Vec w1 = __builtin_bit_cast(
                            Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<2>(), tile.template state<3>()));
                        const Half2Vec w2 = __builtin_bit_cast(
                            Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<4>(), tile.template state<5>()));
                        const Half2Vec w3 = __builtin_bit_cast(
                            Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<6>(), tile.template state<7>()));
                        #pragma unroll
                        for (int u = 0; u < MaxRows; ++u) {
                            if (u < count) {
                                const Half2Vec a0 = __builtin_bit_cast(Half2Vec, s_act[u][lp]);
                                const Half2Vec a1 = __builtin_bit_cast(Half2Vec, s_act[u][lp + 4]);
                                sums[u][0] = __builtin_amdgcn_fdot2(a0, w0, sums[u][0], false);
                                sums[u][1] = __builtin_amdgcn_fdot2(a0, w2, sums[u][1], false);
                                sums[u][0] = __builtin_amdgcn_fdot2(a1, w1, sums[u][0], false);
                                sums[u][1] = __builtin_amdgcn_fdot2(a1, w3, sums[u][1], false);
                            }
                        }
                        cur_ptr += tile_stride;
                    }
                    __syncthreads();
                }

                #pragma unroll
                for (int u = 0; u < MaxRows; ++u) {
                    if (u < count) {
                        float s0 = sums[u][0];
                        float s1 = sums[u][1];
                        s0 += __shfl_down(s0, 2, 4);
                        s0 += __shfl_down(s0, 1, 4);
                        s1 += __shfl_down(s1, 2, 4);
                        s1 += __shfl_down(s1, 1, 4);
                        if (!(lane & 3)) {
                            const int c0 = wave * 16 + (lane >> 2);
                            s_y[u][c0] = s0;
                            s_y[u][c0 + 8] = s1;
                        }
                    }
                }
                __syncthreads();

                if (wave < count) {
                    const int u = wave;
                    float v[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        v[j] = s_y[u][lane + 32 * j];
                    }
                    strix_trellis::hadamard128(v);
                    const int orig_route = s_routes[u];
                    if (orig_route >= 0) {
                        const size_t out_base = static_cast<size_t>(orig_route) * I + col_base;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int idx = lane + 32 * j;
                            d_out_routes[out_base + idx] =
                                v[j] * __half2float(__ushort_as_half(d_w2_svh[svh_base + idx]));
                        }
                    }
                }
            }
        });
        if (task_idx + gridDim.y < n_tasks) {
            __syncthreads();
        }
    }
}

template <int BitsX2, int MaxRows>
__global__ __launch_bounds__(256) void moe_w2_grouped_split_decode_kernel(
    const uint8_t* __restrict__ d_w2_trellis,
    const loader::ExpertDescriptor* __restrict__ d_w2_desc,
    const _Float16* __restrict__ d_h_rot,
    const int32_t* __restrict__ d_sorted_routes,
    const MoeTask* __restrict__ d_tasks,
    const uint32_t* __restrict__ d_num_tasks,
    float* __restrict__ d_partial,
    uint32_t num_routes,
    uint32_t H,
    uint32_t I) {
    const uint32_t n_tasks = d_num_tasks[0];
    if (blockIdx.z >= n_tasks) return;

    const uint32_t col_blk = blockIdx.x;
    const uint32_t split = blockIdx.y;
    const uint32_t splits = gridDim.y;
    const uint32_t col_base = col_blk * 128u;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const int tile_n = __builtin_amdgcn_readfirstlane(static_cast<int>(col_blk) * 8 + wave);
    const int k_tiles = static_cast<int>(H / 16u);
    const int n_tiles = static_cast<int>(I / 16u);
    const int k_begin = (k_tiles * static_cast<int>(split)) / static_cast<int>(splits);
    const int k_end = (k_tiles * static_cast<int>(split + 1u)) / static_cast<int>(splits);
    const size_t split_base = static_cast<size_t>(split) * num_routes * I + col_base +
                              wave * 16 + (lane >> 2);

    constexpr int kChunkTiles = (MaxRows <= 4) ? 64 : 32;
    constexpr int kChunkPairs = kChunkTiles * 8;
    __shared__ uint32_t s_act[MaxRows][kChunkPairs];

    for (uint32_t task_idx = blockIdx.z; task_idx < n_tasks; task_idx += gridDim.z) {
        const MoeTask task = d_tasks[task_idx];
        const int32_t e = task.expert_id;
        const int start = task.start;
        const int count = task.count;

        const loader::ExpertDescriptor w2d = d_w2_desc[e];
        const _Float16* h_base = d_h_rot + static_cast<size_t>(start) * H;

        const size_t tile_words = rate_tile_words<BitsX2>(w2d.bits_x2);
        const size_t tile_stride = static_cast<size_t>(n_tiles) * tile_words;
        const uint32_t* cur_ptr =
            reinterpret_cast<const uint32_t*>(d_w2_trellis + w2d.trellis_byte_offset) +
            (static_cast<size_t>(k_begin) * n_tiles + static_cast<size_t>(tile_n)) * tile_words;
        with_rate<BitsX2>(w2d.bits_x2, [&](auto rate) __attribute__((always_inline)) {
            using Reader = RateReader<decltype(rate)>;
            if (count == 1) {
                float s0 = 0.0f;
                float s1 = 0.0f;
                if (k_begin < k_end) {
                    auto next = Reader::issue(cur_ptr);
                    for (int k_base = k_begin; k_base < k_end; k_base += kChunkTiles) {
                        const int chunk_tiles = min(kChunkTiles, k_end - k_base);
                        const int chunk_pairs = chunk_tiles * 8;
                        for (int p = tid; p < chunk_pairs; p += 256) {
                            s_act[0][p] = __builtin_bit_cast(
                                uint32_t, load_half2_pair(h_base, static_cast<size_t>(k_base * 8 + p)));
                        }
                        __syncthreads();
                        for (int kk = 0; kk < chunk_tiles; ++kk) {
                            const int k = k_base + kk;
                            const Reader tile(next);
                            if (k + 1 < k_end) {
                                next = Reader::issue(cur_ptr + tile_stride);
                            }
                            __builtin_amdgcn_sched_barrier(0);
                            const int lp = kk * 8 + (lane & 3);
                            const Half2Vec act0 = __builtin_bit_cast(Half2Vec, s_act[0][lp]);
                            const Half2Vec act1 = __builtin_bit_cast(Half2Vec, s_act[0][lp + 4]);
                            const Half2Vec w0 = __builtin_bit_cast(
                                Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<0>(), tile.template state<1>()));
                            const Half2Vec w1 = __builtin_bit_cast(
                                Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<2>(), tile.template state<3>()));
                            const Half2Vec w2 = __builtin_bit_cast(
                                Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<4>(), tile.template state<5>()));
                            const Half2Vec w3 = __builtin_bit_cast(
                                Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<6>(), tile.template state<7>()));
                            s0 = __builtin_amdgcn_fdot2(act0, w0, s0, false);
                            s1 = __builtin_amdgcn_fdot2(act0, w2, s1, false);
                            s0 = __builtin_amdgcn_fdot2(act1, w1, s0, false);
                            s1 = __builtin_amdgcn_fdot2(act1, w3, s1, false);
                            cur_ptr += tile_stride;
                        }
                        if (k_base + kChunkTiles < k_end) {
                            __syncthreads();
                        }
                    }
                }
                s0 += __shfl_down(s0, 2, 4);
                s0 += __shfl_down(s0, 1, 4);
                s1 += __shfl_down(s1, 2, 4);
                s1 += __shfl_down(s1, 1, 4);
                const int32_t orig_route = d_sorted_routes[start];
                if (!(lane & 3) && orig_route >= 0) {
                    float* dst = d_partial + split_base + static_cast<size_t>(orig_route) * I;
                    dst[0] = s0;
                    dst[8] = s1;
                }
            } else if (count == 2) {
                const _Float16* h_row_0 = h_base;
                const _Float16* h_row_1 = h_base + H;
                float s0_0 = 0.0f, s1_0 = 0.0f;
                float s0_1 = 0.0f, s1_1 = 0.0f;
                if (k_begin < k_end) {
                    auto next = Reader::issue(cur_ptr);
                    for (int k_base = k_begin; k_base < k_end; k_base += kChunkTiles) {
                        const int chunk_tiles = min(kChunkTiles, k_end - k_base);
                        const int chunk_pairs = chunk_tiles * 8;
                        for (int p = tid; p < chunk_pairs; p += 256) {
                            s_act[0][p] = __builtin_bit_cast(
                                uint32_t, load_half2_pair(h_row_0, static_cast<size_t>(k_base * 8 + p)));
                            s_act[1][p] = __builtin_bit_cast(
                                uint32_t, load_half2_pair(h_row_1, static_cast<size_t>(k_base * 8 + p)));
                        }
                        __syncthreads();
                        for (int kk = 0; kk < chunk_tiles; ++kk) {
                            const int k = k_base + kk;
                            const Reader tile(next);
                            if (k + 1 < k_end) {
                                next = Reader::issue(cur_ptr + tile_stride);
                            }
                            __builtin_amdgcn_sched_barrier(0);
                            const int lp = kk * 8 + (lane & 3);
                            const Half2Vec a0_0 = __builtin_bit_cast(Half2Vec, s_act[0][lp]);
                            const Half2Vec a1_0 = __builtin_bit_cast(Half2Vec, s_act[0][lp + 4]);
                            const Half2Vec a0_1 = __builtin_bit_cast(Half2Vec, s_act[1][lp]);
                            const Half2Vec a1_1 = __builtin_bit_cast(Half2Vec, s_act[1][lp + 4]);
                            const Half2Vec w0 = __builtin_bit_cast(
                                Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<0>(), tile.template state<1>()));
                            const Half2Vec w1 = __builtin_bit_cast(
                                Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<2>(), tile.template state<3>()));
                            const Half2Vec w2 = __builtin_bit_cast(
                                Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<4>(), tile.template state<5>()));
                            const Half2Vec w3 = __builtin_bit_cast(
                                Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<6>(), tile.template state<7>()));
                            s0_0 = __builtin_amdgcn_fdot2(a0_0, w0, s0_0, false);
                            s1_0 = __builtin_amdgcn_fdot2(a0_0, w2, s1_0, false);
                            s0_0 = __builtin_amdgcn_fdot2(a1_0, w1, s0_0, false);
                            s1_0 = __builtin_amdgcn_fdot2(a1_0, w3, s1_0, false);
                            s0_1 = __builtin_amdgcn_fdot2(a0_1, w0, s0_1, false);
                            s1_1 = __builtin_amdgcn_fdot2(a0_1, w2, s1_1, false);
                            s0_1 = __builtin_amdgcn_fdot2(a1_1, w1, s0_1, false);
                            s1_1 = __builtin_amdgcn_fdot2(a1_1, w3, s1_1, false);
                            cur_ptr += tile_stride;
                        }
                        if (k_base + kChunkTiles < k_end) {
                            __syncthreads();
                        }
                    }
                }
                s0_0 += __shfl_down(s0_0, 2, 4); s0_0 += __shfl_down(s0_0, 1, 4);
                s1_0 += __shfl_down(s1_0, 2, 4); s1_0 += __shfl_down(s1_0, 1, 4);
                s0_1 += __shfl_down(s0_1, 2, 4); s0_1 += __shfl_down(s0_1, 1, 4);
                s1_1 += __shfl_down(s1_1, 2, 4); s1_1 += __shfl_down(s1_1, 1, 4);
                if (!(lane & 3)) {
                    const int32_t r0 = d_sorted_routes[start];
                    if (r0 >= 0) {
                        float* dst = d_partial + split_base + static_cast<size_t>(r0) * I;
                        dst[0] = s0_0;
                        dst[8] = s1_0;
                    }
                    const int32_t r1 = d_sorted_routes[start + 1];
                    if (r1 >= 0) {
                        float* dst = d_partial + split_base + static_cast<size_t>(r1) * I;
                        dst[0] = s0_1;
                        dst[8] = s1_1;
                    }
                }
            } else {
                float sums[MaxRows][2] = {};
                if (k_begin < k_end) {
                    auto next = Reader::issue(cur_ptr);
                    for (int k_base = k_begin; k_base < k_end; k_base += kChunkTiles) {
                        const int chunk_tiles = min(kChunkTiles, k_end - k_base);
                        const int chunk_pairs = chunk_tiles * 8;
                        for (int u = 0; u < count; ++u) {
                            const _Float16* hr = h_base + static_cast<size_t>(u) * H;
                            for (int p = tid; p < chunk_pairs; p += 256) {
                                s_act[u][p] = __builtin_bit_cast(
                                    uint32_t, load_half2_pair(hr, static_cast<size_t>(k_base * 8 + p)));
                            }
                        }
                        __syncthreads();
                        for (int kk = 0; kk < chunk_tiles; ++kk) {
                            const int k = k_base + kk;
                            const Reader tile(next);
                            if (k + 1 < k_end) {
                                next = Reader::issue(cur_ptr + tile_stride);
                            }
                            __builtin_amdgcn_sched_barrier(0);
                            const int lp = kk * 8 + (lane & 3);
                            const Half2Vec w0 = __builtin_bit_cast(
                                Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<0>(), tile.template state<1>()));
                            const Half2Vec w1 = __builtin_bit_cast(
                                Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<2>(), tile.template state<3>()));
                            const Half2Vec w2 = __builtin_bit_cast(
                                Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<4>(), tile.template state<5>()));
                            const Half2Vec w3 = __builtin_bit_cast(
                                Half2Vec, strix_trellis::packed_decode::mul1_half2(tile.template state<6>(), tile.template state<7>()));
                            #pragma unroll
                            for (int u = 0; u < MaxRows; ++u) {
                                if (u < count) {
                                    const Half2Vec a0 = __builtin_bit_cast(Half2Vec, s_act[u][lp]);
                                    const Half2Vec a1 = __builtin_bit_cast(Half2Vec, s_act[u][lp + 4]);
                                    sums[u][0] = __builtin_amdgcn_fdot2(a0, w0, sums[u][0], false);
                                    sums[u][1] = __builtin_amdgcn_fdot2(a0, w2, sums[u][1], false);
                                    sums[u][0] = __builtin_amdgcn_fdot2(a1, w1, sums[u][0], false);
                                    sums[u][1] = __builtin_amdgcn_fdot2(a1, w3, sums[u][1], false);
                                }
                            }
                            cur_ptr += tile_stride;
                        }
                        if (k_base + kChunkTiles < k_end) {
                            __syncthreads();
                        }
                    }
                }

                #pragma unroll
                for (int u = 0; u < MaxRows; ++u) {
                    if (u < count) {
                        float s0 = sums[u][0];
                        float s1 = sums[u][1];
                        s0 += __shfl_down(s0, 2, 4);
                        s0 += __shfl_down(s0, 1, 4);
                        s1 += __shfl_down(s1, 2, 4);
                        s1 += __shfl_down(s1, 1, 4);
                        const int32_t orig_route = d_sorted_routes[start + u];
                        if (!(lane & 3) && orig_route >= 0) {
                            float* dst = d_partial + split_base + static_cast<size_t>(orig_route) * I;
                            dst[0] = s0;
                            dst[8] = s1;
                        }
                    }
                }
            }
        });
        if (task_idx + gridDim.z < n_tasks) {
            __syncthreads();
        }
    }
}

// ---------------- Path B2: 2D Wave-Tiled Grouped WMMA Prefill (BM=32/64/128/256) ----------------

template <int BM>
struct MoeWmmaGeom {
    static_assert(BM == 32 || BM == 64 || BM == 128 || BM == 256, "unsupported MoeWmmaGeom BM");
    static constexpr bool kSwizBk64 = (BM == 256);
    static constexpr int BN = 128;
    static constexpr int KT = kSwizBk64 ? 4 : 2;
    static constexpr int BK = 16 * KT;                       // 32 or 64
    static constexpr int STRIDE = kSwizBk64 ? BK : (BK + 8); // 40 (BK=32) or 64 (BK=64 swizzled)
    static constexpr int WM = (BM >= 128) ? 64 : 32;
    static constexpr int WN = 32;
    static constexpr int kWavesM = BM / WM;                  // 1 (32), 2 (64/128), 4 (256)
    static constexpr int kWavesN = BN / WN;                  // 4
    static constexpr int kWaves = kWavesM * kWavesN;         // 4 (32), 8 (64/128), 16 (256)
    static constexpr int kThreads = kWaves * 32;             // 128 (32), 256 (64/128), 512 (256)
    static constexpr int MT = WM / 16;                       // 2 (32/64), 4 (128/256)
    static constexpr int NT = WN / 16;                       // 2
    static constexpr int kAChunks = BM * (BK / 8);           // 128 / 256 / 512 / 2048
    static constexpr int kAPerThread = kAChunks / kThreads;  // 1 / 1 / 2 / 4
    static constexpr int kQTiles = (BN / 16) * KT;           // 16 / 16 / 16 / 32
    static constexpr int kQPerWave = kQTiles / kWaves;       // 4 / 2 / 2 / 2
    static constexpr int kStageHalves = (BM + BN) * STRIDE;  // 6400 / 7680 / 10240 / 24576
    static constexpr bool kSingleBuf = (BM >= 128);          // 21 KiB (BM=128) / 48 KiB (BM=256 BK=64)
    static constexpr int kLdsBufs = kSingleBuf ? 1 : 2;
    static constexpr int kStepWm = kWavesM;                  // full slice: 16 / 32 / 32 / 64 rows
    static constexpr int kEpiSlice = kStepWm * 16;           // 16 (32), 32 (64/128), 64 (256)
    static constexpr int kSlice = kWavesM * 16;              // 16 / 32 / 32 / 64
    static constexpr int FSTRIDE = BN + 4;                   // 132 floats
};

template <int BitsX2, bool FusedW1, int BM>
__global__ __launch_bounds__(MoeWmmaGeom<BM>::kThreads) void moe_grouped_wmma_kernel(
    const uint8_t* __restrict__ d_trellis,
    const loader::ExpertDescriptor* __restrict__ d_desc,
    const uint16_t* __restrict__ d_svh,
    const loader::ExpertDescriptor* __restrict__ d_w2_desc,
    const uint16_t* __restrict__ d_w2_suh,
    const _Float16* __restrict__ d_a,
    const int32_t* __restrict__ d_sorted_routes,
    const MoeTask* __restrict__ d_tasks,
    const uint32_t* __restrict__ d_num_tasks,
    void* __restrict__ d_out,
    uint32_t K_dim,
    uint32_t N_dim,
    uint32_t top_k,
    bool shared_suh_index,
    float clamp_scale) {
    const uint32_t n_tasks = d_num_tasks[0];
    const uint32_t task_idx = blockIdx.y;
    if (task_idx >= n_tasks) return;
    const MoeTask task = d_tasks[task_idx];
    const int32_t e = task.expert_id;
    const int start = task.start;
    const int count = task.count;

    using G = MoeWmmaGeom<BM>;
    static_assert(G::kWavesM % G::kStepWm == 0 &&
                      G::kEpiSlice * G::FSTRIDE * 4 <= G::kLdsBufs * G::kStageHalves * 2,
                  "epilogue staging exceeds LDS");

    __shared__ alignas(16) _Float16 lds[G::kLdsBufs * G::kStageHalves];
    __shared__ int s_row_idx[BM];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wave_m = wave / G::kWavesN;
    const int wave_n = wave % G::kWavesN;
    const int col_blk = static_cast<int>(blockIdx.x);
    const int first_col = col_blk * G::BN;
    const int tiles_n = static_cast<int>(N_dim / 16u);
    const int tiles_k = static_cast<int>(K_dim / 16u);
    const int stages = (tiles_k + G::KT - 1) / G::KT;

    if (tid < BM) {
        if (tid < count) {
            const int32_t orig_r = d_sorted_routes[start + tid];
            s_row_idx[tid] = (FusedW1 && shared_suh_index)
                                 ? ((orig_r >= 0)
                                        ? static_cast<int>(static_cast<uint32_t>(orig_r) / top_k)
                                        : 0)
                                 : (FusedW1 ? (start + tid) : orig_r);
        } else {
            s_row_idx[tid] = 0;
        }
    }
    __syncthreads();

    const loader::ExpertDescriptor desc = d_desc[e];
    const uint32_t* packed = reinterpret_cast<const uint32_t*>(d_trellis + desc.trellis_byte_offset);

    U4 a_reg[G::kAPerThread];

    Float8 acc[G::MT][G::NT] = {};
    auto load_swiz_frag = [](const U4* base_u4, int row, int kt) -> Frag {
        const int sw0 = (kt * 2) ^ (row & 7);
        const int sw1 = (kt * 2 + 1) ^ (row & 7);
        const U4 lo = base_u4[row * 8 + sw0];
        const U4 hi = base_u4[row * 8 + sw1];
        return Frag{lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]};
    };
    auto compute_stage = [&](int stage, int buffer) {
        const _Float16* as = lds + buffer * G::kStageHalves;
        const _Float16* bs = as + BM * G::STRIDE;
        const int k0 = stage * G::KT;
        #pragma unroll
        for (int kt = 0; kt < G::KT; ++kt) {
            if (k0 + kt < tiles_k) {
                Frag right[G::NT];
                #pragma unroll
                for (int nt = 0; nt < G::NT; ++nt) {
                    const int b_row = wave_n * G::WN + nt * 16 + (lane & 15);
                    if constexpr (G::kSwizBk64) {
                        right[nt] = load_swiz_frag(reinterpret_cast<const U4*>(bs), b_row, kt);
                    } else {
                        right[nt] = *reinterpret_cast<const Frag*>(
                            bs + b_row * G::STRIDE + kt * 16);
                    }
                }
                #pragma unroll
                for (int mt = 0; mt < G::MT; ++mt) {
                    if ((mt * G::kWavesM + wave_m) * 16 < count) {
                        const int a_row = (mt * G::kWavesM + wave_m) * 16 + (lane & 15);
                        const Frag left = [&]() -> Frag {
                            if constexpr (G::kSwizBk64) {
                                return load_swiz_frag(reinterpret_cast<const U4*>(as), a_row, kt);
                            } else {
                                return *reinterpret_cast<const Frag*>(
                                    as + a_row * G::STRIDE + kt * 16);
                            }
                        }();
                        #pragma unroll
                        for (int nt = 0; nt < G::NT; ++nt) {
                            acc[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                                __builtin_bit_cast(Half16, left),
                                __builtin_bit_cast(Half16, right[nt]),
                                acc[mt][nt]);
                        }
                    }
                }
            }
        }
    };

    const size_t tile_words = rate_tile_words<BitsX2>(desc.bits_x2);
    with_rate<BitsX2>(desc.bits_x2, [&](auto rate) __attribute__((always_inline)) {
        using Reader = RateReader<decltype(rate)>;
        typename Reader::Raw q_reg[G::kQPerWave];

        auto fetch = [&](int stage) {
            const int k0 = stage * G::KT;
            #pragma unroll
            for (int i = 0; i < G::kAPerThread; ++i) {
                const int chunk = tid + i * G::kThreads;
                const int r = G::kSwizBk64 ? (chunk >> 3) : (chunk >> 2);
                const int part = G::kSwizBk64 ? (chunk & 7) : (chunk & 3);
                const bool valid = (r < count) && (k0 + (part >> 1) < tiles_k);
                const int a_row = FusedW1 ? (shared_suh_index ? s_row_idx[r] : (start + r))
                                          : (start + r);
                a_reg[i] = valid ? *reinterpret_cast<const U4*>(
                                       d_a + static_cast<size_t>(a_row) * K_dim +
                                       static_cast<size_t>(k0) * 16u + part * 8)
                                 : U4{0u, 0u, 0u, 0u};
            }
            #pragma unroll
            for (int i = 0; i < G::kQPerWave; ++i) {
                const int t = wave + i * G::kWaves;
                const int kt = t >> 3;
                const int nt = t & 7;
                if (k0 + kt < tiles_k) {
                    q_reg[i] = Reader::issue(
                        packed + (static_cast<size_t>(k0 + kt) * tiles_n +
                                  (first_col / 16 + nt)) * tile_words);
                }
            }
        };

        auto store = [&](int stage, int buffer) {
            const int k0 = stage * G::KT;
            _Float16* as = lds + buffer * G::kStageHalves;
            _Float16* bs = as + BM * G::STRIDE;
            if constexpr (G::kSwizBk64) {
                U4* as_u4 = reinterpret_cast<U4*>(as);
                U4* bs_u4 = reinterpret_cast<U4*>(bs);
                #pragma unroll
                for (int i = 0; i < G::kAPerThread; ++i) {
                    const int chunk = tid + i * G::kThreads;
                    const int r = chunk >> 3;
                    const int part = chunk & 7;
                    as_u4[r * 8 + (part ^ (r & 7))] = a_reg[i];
                }
                #pragma unroll
                for (int i = 0; i < G::kQPerWave; ++i) {
                    const int t = wave + i * G::kWaves;
                    const int kt = t >> 3;
                    const int nt = t & 7;
                    if (k0 + kt < tiles_k) {
                        const Reader s(q_reg[i]);
                        const int r0 = lane & 3;
                        const int c0 = nt * 16 + (lane >> 2);
                        const int c1 = c0 + 8;
                        const int sw0 = (kt * 2) ^ (c0 & 7);
                        const int sw1 = (kt * 2 + 1) ^ (c0 & 7);
                        reinterpret_cast<uint32_t*>(&bs_u4[c0 * 8 + sw0])[r0] = __builtin_bit_cast(
                            uint32_t, strix_trellis::packed_decode::mul1_half2(
                                          s.template state<0>(), s.template state<1>()));
                        reinterpret_cast<uint32_t*>(&bs_u4[c0 * 8 + sw1])[r0] = __builtin_bit_cast(
                            uint32_t, strix_trellis::packed_decode::mul1_half2(
                                          s.template state<2>(), s.template state<3>()));
                        reinterpret_cast<uint32_t*>(&bs_u4[c1 * 8 + sw0])[r0] = __builtin_bit_cast(
                            uint32_t, strix_trellis::packed_decode::mul1_half2(
                                          s.template state<4>(), s.template state<5>()));
                        reinterpret_cast<uint32_t*>(&bs_u4[c1 * 8 + sw1])[r0] = __builtin_bit_cast(
                            uint32_t, strix_trellis::packed_decode::mul1_half2(
                                          s.template state<6>(), s.template state<7>()));
                    }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < G::kAPerThread; ++i) {
                    const int chunk = tid + i * G::kThreads;
                    const int r = chunk >> 2;
                    const int part = chunk & 3;
                    *reinterpret_cast<U4*>(as + r * G::STRIDE + part * 8) = a_reg[i];
                }
                #pragma unroll
                for (int i = 0; i < G::kQPerWave; ++i) {
                    const int t = wave + i * G::kWaves;
                    const int kt = t >> 3;
                    const int nt = t & 7;
                    if (k0 + kt < tiles_k) {
                        const Reader s(q_reg[i]);
                        const int r0 = 2 * (lane & 3);
                        const int c = lane >> 2;
                        _Float16* base = bs + (nt * 16 + c) * G::STRIDE + kt * 16 + r0;
                        *reinterpret_cast<uint32_t*>(base) = __builtin_bit_cast(
                            uint32_t, strix_trellis::packed_decode::mul1_half2(
                                          s.template state<0>(), s.template state<1>()));
                        *reinterpret_cast<uint32_t*>(base + 8) = __builtin_bit_cast(
                            uint32_t, strix_trellis::packed_decode::mul1_half2(
                                          s.template state<2>(), s.template state<3>()));
                        *reinterpret_cast<uint32_t*>(base + 8 * G::STRIDE) = __builtin_bit_cast(
                            uint32_t, strix_trellis::packed_decode::mul1_half2(
                                          s.template state<4>(), s.template state<5>()));
                        *reinterpret_cast<uint32_t*>(base + 8 * G::STRIDE + 8) = __builtin_bit_cast(
                            uint32_t, strix_trellis::packed_decode::mul1_half2(
                                          s.template state<6>(), s.template state<7>()));
                    }
                }
            }
        };

        if constexpr (G::kSingleBuf) {
            if (stages > 0) {
                fetch(0);
            }
            for (int stage = 0; stage < stages; ++stage) {
                store(stage, 0);
                __syncthreads();
                if (stage + 1 < stages) {
                    fetch(stage + 1);
                }
                compute_stage(stage, 0);
                __syncthreads();
            }
        } else {
            if (stages > 0) {
                fetch(0);
                store(0, 0);
                __syncthreads();
            }
            for (int stage = 0; stage < stages; ++stage) {
                const int buffer = stage & 1;
                if (stage + 1 < stages) {
                    fetch(stage + 1);
                }
                compute_stage(stage, buffer);
                if (stage + 1 < stages) {
                    store(stage + 1, buffer ^ 1);
                }
                __syncthreads();
            }
        }
    });

    float* f = reinterpret_cast<float*>(lds);
    const size_t svh_base = static_cast<size_t>(desc.svh_elem_offset) + first_col;
    const size_t suh_base = FusedW1
                                ? (static_cast<size_t>(d_w2_desc[e].suh_elem_offset) + first_col)
                                : 0u;

    #pragma unroll
    for (int mt = 0; mt < G::MT; ++mt) {
        #pragma unroll
        for (int wm0 = 0; wm0 < G::kWavesM; wm0 += G::kStepWm) {
            const int slice_row0 = (mt * G::kWavesM + wm0) * 16;
            if (slice_row0 < count) {
                if (wave_m >= wm0 && wave_m < wm0 + G::kStepWm) {
                    #pragma unroll
                    for (int nt = 0; nt < G::NT; ++nt) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            f[((wave_m - wm0) * 16 + 2 * j + (lane >> 4)) * G::FSTRIDE +
                              wave_n * G::WN + nt * 16 + (lane & 15)] = acc[mt][nt][j];
                        }
                    }
                }
                __syncthreads();

                for (int g = wave; g < G::kEpiSlice; g += G::kWaves) {
                    const int row_in_task = slice_row0 + g;
                    if (row_in_task < count) {
                        float v[4];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            v[j] = f[g * G::FSTRIDE + lane + 32 * j];
                        }
                        strix_trellis::hadamard128(v);
                        if constexpr (FusedW1) {
                            auto* dst = static_cast<_Float16*>(d_out) +
                                        static_cast<size_t>(start + row_in_task) * N_dim + first_col;
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const int idx = lane + 32 * j;
                                const float act_in =
                                    v[j] * __half2float(__ushort_as_half(d_svh[svh_base + idx]));
                                const float act_out = clamped_relu2(act_in, clamp_scale);
                                v[j] = act_out * __half2float(__ushort_as_half(d_w2_suh[suh_base + idx]));
                            }
                            strix_trellis::hadamard128(v);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                dst[lane + 32 * j] = _Float16(v[j]);
                            }
                        } else {
                            const int orig_route = s_row_idx[row_in_task];
                            if (orig_route >= 0) {
                                auto* dst = static_cast<float*>(d_out) +
                                            static_cast<size_t>(orig_route) * N_dim + first_col;
                                #pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const int idx = lane + 32 * j;
                                    dst[idx] = v[j] * __half2float(__ushort_as_half(d_svh[svh_base + idx]));
                                }
                            }
                        }
                    }
                }
                if (slice_row0 + G::kEpiSlice < count) {
                    __syncthreads();
                }
            }
        }
    }
}

// ---------------- Generic Fallback (mixed rates above K = 4 / non-mul1 / E > 2048) ----------------

template <int BitsX2, bool Mul1>
__device__ __forceinline__ void run_tile_matvec(
    const uint32_t* __restrict__ trellis_base,
    const _Float16* __restrict__ x_row,
    float* __restrict__ y_row,
    int tile_n,
    int I,
    int N,
    int codebook) {
    const int lane = threadIdx.x & 31;
    const int n_tiles = N / 16;
    const int k_tiles = I / 16;
    float sum0 = 0.0f;
    float sum1 = 0.0f;

    using Reader = std::conditional_t<BitsX2 % 2 == 0,
                                      strix_trellis::optimized::AlignedLane<(BitsX2 + 1) / 2, true>,
                                      strix_trellis::packed_decode::SaddrLaneX2<BitsX2>>;

    for (int k = 0; k < k_tiles; ++k) {
        const Reader tile(
            trellis_base + (static_cast<size_t>(k) * n_tiles + tile_n) * (BitsX2 * 4));

        Half2Vec act0;
        Half2Vec act1;
        const int channel = k * 16 + 2 * (lane & 3);
        __builtin_memcpy(&act0, x_row + channel, sizeof(Half2Vec));
        __builtin_memcpy(&act1, x_row + channel + 8, sizeof(Half2Vec));

        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            uint32_t a;
            uint32_t b;
            if (pair == 0) {
                a = tile.template state<0>();
                b = tile.template state<1>();
            } else if (pair == 1) {
                a = tile.template state<2>();
                b = tile.template state<3>();
            } else if (pair == 2) {
                a = tile.template state<4>();
                b = tile.template state<5>();
            } else {
                a = tile.template state<6>();
                b = tile.template state<7>();
            }
            Half2Vec w;
            if constexpr (Mul1) {
                const __half2 decoded = strix_trellis::optimized::mul1_half2(a, b);
                w = __builtin_bit_cast(Half2Vec, decoded);
            } else {
                w[0] = _Float16(strix_trellis::codebook_value(a, codebook));
                w[1] = _Float16(strix_trellis::codebook_value(b, codebook));
            }
            const Half2Vec act = (pair & 1) ? act1 : act0;
            if (pair < 2) {
                sum0 = __builtin_amdgcn_fdot2(w, act, sum0, false);
            } else {
                sum1 = __builtin_amdgcn_fdot2(w, act, sum1, false);
            }
        }
    }

    sum0 += __shfl_down(sum0, 2, 4);
    sum0 += __shfl_down(sum0, 1, 4);
    sum1 += __shfl_down(sum1, 2, 4);
    sum1 += __shfl_down(sum1, 1, 4);
    if (!(lane & 3)) {
        const int col0 = tile_n * 16 + (lane >> 2);
        y_row[col0] = sum0;
        y_row[col0 + 8] = sum1;
    }
}

template <int FixedBitsX2, bool FixedMul1>
__global__ __launch_bounds__(128) void moe_trellis_matvec_kernel(
    const uint8_t* __restrict__ d_trellis_bank,
    const loader::ExpertDescriptor* __restrict__ d_desc,
    const int32_t* __restrict__ d_expert_ids,
    const _Float16* __restrict__ d_x_rot,
    float* __restrict__ d_y_raw,
    uint32_t num_experts,
    uint32_t I,
    uint32_t N) {
    const int tile_n = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int n_tiles = static_cast<int>(N / 16u);
    if (tile_n >= n_tiles) {
        return;
    }
    const uint32_t route = blockIdx.y;
    const int32_t e = d_expert_ids[route];
    float* y_row = d_y_raw + static_cast<size_t>(route) * N;

    if (e < 0 || static_cast<uint32_t>(e) >= num_experts) {
        const int lane = threadIdx.x & 31;
        if (!(lane & 3)) {
            const int col0 = tile_n * 16 + (lane >> 2);
            y_row[col0] = 0.0f;
            y_row[col0 + 8] = 0.0f;
        }
        return;
    }

    const loader::ExpertDescriptor desc = d_desc[e];
    const auto* trellis = reinterpret_cast<const uint32_t*>(d_trellis_bank + desc.trellis_byte_offset);
    const _Float16* x_row = d_x_rot + static_cast<size_t>(route) * I;

    if constexpr (FixedBitsX2 > 0) {
        run_tile_matvec<FixedBitsX2, FixedMul1>(
            trellis, x_row, y_row, tile_n, static_cast<int>(I), static_cast<int>(N),
            static_cast<int>(desc.codebook));
    } else {
        const auto run = [&](auto rate) __attribute__((always_inline)) {
            constexpr int kX2 = decltype(rate)::kBitsX2;
            if (kX2 % 2 != 0 || desc.codebook == STRIX_CODEBOOK_MUL1) {
                run_tile_matvec<kX2, true>(
                    trellis, x_row, y_row, tile_n, static_cast<int>(I),
                    static_cast<int>(N), static_cast<int>(desc.codebook));
            } else if constexpr (kX2 % 2 == 0) {  // half rates are mul1 only
                run_tile_matvec<kX2, false>(
                    trellis, x_row, y_row, tile_n, static_cast<int>(I),
                    static_cast<int>(N), static_cast<int>(desc.codebook));
            }
        };
        switch (desc.bits_x2) {
            case 2: run(RateTag<2>{}); break;
            case 3: run(RateTag<3>{}); break;
            case 4: run(RateTag<4>{}); break;
            case 5: run(RateTag<5>{}); break;
            case 6: run(RateTag<6>{}); break;
            case 7: run(RateTag<7>{}); break;
            case 8: run(RateTag<8>{}); break;
            case 10: run(RateTag<10>{}); break;
            case 12: run(RateTag<12>{}); break;
            case 14: run(RateTag<14>{}); break;
            case 16: run(RateTag<16>{}); break;
            default: break;
        }
    }
}

__global__ __launch_bounds__(32) void moe_w1_act_prepare_w2_kernel(
    const float* __restrict__ d_raw_w1,
    const int32_t* __restrict__ d_expert_ids,
    const loader::ExpertDescriptor* __restrict__ d_w1_desc,
    const uint16_t* __restrict__ d_w1_svh,
    const loader::ExpertDescriptor* __restrict__ d_w2_desc,
    const uint16_t* __restrict__ d_w2_suh,
    _Float16* __restrict__ d_h_rot,
    uint32_t num_experts,
    uint32_t H,
    float clamp_scale) {
    const uint32_t blk = blockIdx.x;
    const uint32_t route = blockIdx.y;
    const int lane = threadIdx.x;

    const int32_t e = d_expert_ids[route];
    const size_t base = static_cast<size_t>(route) * H + static_cast<size_t>(blk) * 128u;
    if (e < 0 || static_cast<uint32_t>(e) >= num_experts) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            d_h_rot[base + lane + 32 * j] = _Float16(0.0f);
        }
        return;
    }

    const loader::ExpertDescriptor w1d = d_w1_desc[e];
    const loader::ExpertDescriptor w2d = d_w2_desc[e];
    const size_t svh_base = static_cast<size_t>(w1d.svh_elem_offset) + static_cast<size_t>(blk) * 128u;
    const size_t suh_base = static_cast<size_t>(w2d.suh_elem_offset) + static_cast<size_t>(blk) * 128u;

    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = d_raw_w1[base + lane + 32 * j];
    }
    strix_trellis::hadamard128(v);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = lane + 32 * j;
        const float act_in = v[j] * __half2float(__ushort_as_half(d_w1_svh[svh_base + idx]));
        const float act_out = clamped_relu2(act_in, clamp_scale);
        v[j] = act_out * __half2float(__ushort_as_half(d_w2_suh[suh_base + idx]));
    }
    strix_trellis::hadamard128(v);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        d_h_rot[base + lane + 32 * j] = _Float16(v[j]);
    }
}

__global__ __launch_bounds__(32) void moe_w2_finish_reduce_kernel(
    const float* __restrict__ d_raw_w2,
    const int32_t* __restrict__ d_expert_ids,
    const float* __restrict__ d_expert_weights,
    const loader::ExpertDescriptor* __restrict__ d_w2_desc,
    const uint16_t* __restrict__ d_w2_svh,
    float* __restrict__ d_output,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t I,
    float routed_scale) {
    const uint32_t blk = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    const int lane = threadIdx.x;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t slot = 0; slot < top_k; ++slot) {
        const uint32_t route = tok * top_k + slot;
        const int32_t e = d_expert_ids[route];
        const float wt = d_expert_weights[route] * routed_scale;
        if (wt == 0.0f || e < 0 || static_cast<uint32_t>(e) >= num_experts) {
            continue;
        }
        const loader::ExpertDescriptor w2d = d_w2_desc[e];
        const size_t raw_base = static_cast<size_t>(route) * I + static_cast<size_t>(blk) * 128u;
        const size_t svh_base = static_cast<size_t>(w2d.svh_elem_offset) + static_cast<size_t>(blk) * 128u;

        float v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = d_raw_w2[raw_base + lane + 32 * j];
        }
        strix_trellis::hadamard128(v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j;
            acc[j] += v[j] * __half2float(__ushort_as_half(d_w2_svh[svh_base + idx])) * wt;
        }
    }

    const size_t out_base = static_cast<size_t>(tok) * I + static_cast<size_t>(blk) * 128u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        d_output[out_base + lane + 32 * j] = acc[j];
    }
}

// ---------------- Host Dispatch Helpers ----------------

bool bank_all_mul1(const loader::ExpertBankGpu& bank) noexcept {
    for (const auto& d : bank.layout.descriptors) {
        if (d.codebook != static_cast<uint16_t>(STRIX_CODEBOOK_MUL1)) {
            return false;
        }
    }
    return true;
}

hipError_t launch_bank_matvec(
    const loader::ExpertBankGpu& bank,
    const int32_t* d_expert_ids,
    const _Float16* d_x_rot,
    float* d_y_raw,
    uint32_t num_routes,
    hipStream_t stream) {
    const uint32_t I = bank.layout.input_dim;
    const uint32_t N = bank.layout.output_dim;
    dim3 grid((N / 16u + 3u) / 4u, num_routes);
    dim3 block(128);

    if (bank.layout.uniform_bits) {
        const bool all_mul1 = bank_all_mul1(bank);
        #define RUN_UNIFORM(B)                                                                  \
            case B:                                                                             \
                if (all_mul1) {                                                                 \
                    moe_trellis_matvec_kernel<B, true><<<grid, block, 0, stream>>>(             \
                        bank.d_trellis, bank.d_descriptors, d_expert_ids, d_x_rot, d_y_raw,     \
                        bank.layout.num_experts, I, N);                                         \
                } else {                                                                        \
                    moe_trellis_matvec_kernel<B, false><<<grid, block, 0, stream>>>(            \
                        bank.d_trellis, bank.d_descriptors, d_expert_ids, d_x_rot, d_y_raw,     \
                        bank.layout.num_experts, I, N);                                         \
                }                                                                               \
                return hipGetLastError()
        #define RUN_UNIFORM_MUL1(B)                                                             \
            case B:                                                                             \
                if (!all_mul1) return hipErrorInvalidValue;                                     \
                moe_trellis_matvec_kernel<B, true><<<grid, block, 0, stream>>>(                 \
                    bank.d_trellis, bank.d_descriptors, d_expert_ids, d_x_rot, d_y_raw,         \
                    bank.layout.num_experts, I, N);                                             \
                return hipGetLastError()
        switch (bank.layout.min_bits_x2) {
            RUN_UNIFORM(2);
            RUN_UNIFORM_MUL1(3);
            RUN_UNIFORM(4);
            RUN_UNIFORM_MUL1(5);
            RUN_UNIFORM(6);
            RUN_UNIFORM_MUL1(7);
            RUN_UNIFORM(8);
            RUN_UNIFORM(10);
            RUN_UNIFORM(12);
            RUN_UNIFORM(14);
            RUN_UNIFORM(16);
            default:
                return hipErrorInvalidValue;
        }
        #undef RUN_UNIFORM_MUL1
        #undef RUN_UNIFORM
    }

    moe_trellis_matvec_kernel<0, false><<<grid, block, 0, stream>>>(
        bank.d_trellis, bank.d_descriptors, d_expert_ids, d_x_rot, d_y_raw,
        bank.layout.num_experts, I, N);
    return hipGetLastError();
}

template <int BitsX2>
hipError_t launch_w1_t1(const Exl3MoeParams& params, const MoeWorkspace& ws,
                        uint32_t I, uint32_t H, bool shared_suh, hipStream_t stream) {
    moe_w1_fused_decode_kernel<BitsX2><<<dim3(H / 128u, params.top_k), dim3(256), 0, stream>>>(
        params.w1_bank->d_trellis, params.w1_bank->d_descriptors,
        params.w1_bank->d_svh, params.w2_bank->d_descriptors, params.w2_bank->d_suh,
        ws.x_rot, params.d_expert_ids, ws.h_rot,
        params.w1_bank->layout.num_experts, I, H, params.act_clamp_scale, shared_suh);
    return hipGetLastError();
}

template <int BitsX2>
hipError_t launch_w2_t1(const Exl3MoeParams& params, const MoeWorkspace& ws,
                        uint32_t I, uint32_t H, hipStream_t stream) {
    moe_w2_fused_decode_kernel<BitsX2><<<dim3(I / 128u, params.top_k), dim3(256), 0, stream>>>(
        params.w2_bank->d_trellis, params.w2_bank->d_descriptors, params.w2_bank->d_svh,
        ws.h_rot, params.d_expert_ids, ws.out_routes,
        params.w1_bank->layout.num_experts, H, I);
    return hipGetLastError();
}

template <int BitsX2>
hipError_t launch_w2_t1_split(const Exl3MoeParams& params, const MoeWorkspace& ws,
                              uint32_t I, uint32_t H, uint32_t splits, hipStream_t stream) {
    moe_w2_split_decode_kernel<BitsX2><<<dim3(I / 128u, params.top_k, splits), dim3(256), 0, stream>>>(
        params.w2_bank->d_trellis, params.w2_bank->d_descriptors,
        ws.h_rot, params.d_expert_ids, ws.raw_w1,
        params.w1_bank->layout.num_experts, params.top_k, H, I);
    return hipGetLastError();
}

template <int BitsX2, int MaxRows>
hipError_t launch_w1_grouped_dec(const Exl3MoeParams& params, const MoeWorkspace& ws,
                                 uint32_t max_tasks, uint32_t I, uint32_t H,
                                 bool shared_suh, hipStream_t stream) {
    moe_w1_grouped_decode_kernel<BitsX2, MaxRows><<<dim3(H / 128u, max_tasks), dim3(256), 0, stream>>>(
        params.w1_bank->d_trellis, params.w1_bank->d_descriptors,
        params.w1_bank->d_svh, params.w2_bank->d_descriptors, params.w2_bank->d_suh,
        ws.x_rot, ws.sorted_routes, ws.tasks, ws.num_tasks, ws.h_rot,
        I, H, params.top_k, shared_suh, params.act_clamp_scale);
    return hipGetLastError();
}

template <int BitsX2, int MaxRows>
hipError_t launch_w2_grouped_dec(const Exl3MoeParams& params, const MoeWorkspace& ws,
                                 uint32_t max_tasks, uint32_t I, uint32_t H, hipStream_t stream) {
    moe_w2_grouped_decode_kernel<BitsX2, MaxRows><<<dim3(I / 128u, max_tasks), dim3(256), 0, stream>>>(
        params.w2_bank->d_trellis, params.w2_bank->d_descriptors, params.w2_bank->d_svh,
        ws.h_rot, ws.sorted_routes, ws.tasks, ws.num_tasks, ws.out_routes, H, I);
    return hipGetLastError();
}

template <int BitsX2, int MaxRows>
hipError_t launch_w2_grouped_split(const Exl3MoeParams& params, const MoeWorkspace& ws,
                                   uint32_t max_tasks, uint32_t num_routes,
                                   uint32_t I, uint32_t H, uint32_t splits, hipStream_t stream) {
    moe_w2_grouped_split_decode_kernel<BitsX2, MaxRows><<<
        dim3(I / 128u, splits, max_tasks), dim3(256), 0, stream>>>(
        params.w2_bank->d_trellis, params.w2_bank->d_descriptors,
        ws.h_rot, ws.sorted_routes, ws.tasks, ws.num_tasks, ws.raw_w1,
        num_routes, H, I);
    return hipGetLastError();
}

template <int BitsX2, bool FusedW1, int BM>
hipError_t launch_grouped_wmma(const Exl3MoeParams& params, const MoeWorkspace& ws,
                               const MoeTask* d_tasks, const uint32_t* d_num_tasks,
                               uint32_t grid_tasks,
                               uint32_t K_dim, uint32_t N_dim,
                               bool shared_suh_idx, hipStream_t stream) {
    if (grid_tasks == 0u) return hipSuccess;
    constexpr uint32_t kThreads = MoeWmmaGeom<BM>::kThreads;
    if constexpr (FusedW1) {
        moe_grouped_wmma_kernel<BitsX2, true, BM><<<
            dim3(N_dim / 128u, grid_tasks), dim3(kThreads), 0, stream>>>(
            params.w1_bank->d_trellis, params.w1_bank->d_descriptors, params.w1_bank->d_svh,
            params.w2_bank->d_descriptors, params.w2_bank->d_suh, ws.x_rot,
            ws.sorted_routes, d_tasks, d_num_tasks, ws.h_rot,
            K_dim, N_dim, params.top_k, shared_suh_idx, params.act_clamp_scale);
    } else {
        moe_grouped_wmma_kernel<BitsX2, false, BM><<<
            dim3(N_dim / 128u, grid_tasks), dim3(kThreads), 0, stream>>>(
            params.w2_bank->d_trellis, params.w2_bank->d_descriptors, params.w2_bank->d_svh,
            nullptr, nullptr, ws.h_rot,
            ws.sorted_routes, d_tasks, d_num_tasks, ws.out_routes,
            K_dim, N_dim, params.top_k, false, 0.0f);
    }
    return hipGetLastError();
}

// RATE is 2 * K of a uniform bank, or kMixedRates.
#define DISPATCH_RATE(RATE, FN, ...)                                \
    switch (RATE) {                                                 \
        case kMixedRates: rc = FN<kMixedRates>(__VA_ARGS__); break; \
        case 2: rc = FN<2>(__VA_ARGS__); break;                     \
        case 3: rc = FN<3>(__VA_ARGS__); break;                     \
        case 4: rc = FN<4>(__VA_ARGS__); break;                     \
        case 5: rc = FN<5>(__VA_ARGS__); break;                     \
        case 6: rc = FN<6>(__VA_ARGS__); break;                     \
        case 7: rc = FN<7>(__VA_ARGS__); break;                     \
        case 8: rc = FN<8>(__VA_ARGS__); break;                     \
        case 10: rc = FN<10>(__VA_ARGS__); break;                   \
        case 12: rc = FN<12>(__VA_ARGS__); break;                   \
        case 14: rc = FN<14>(__VA_ARGS__); break;                   \
        case 16: rc = FN<16>(__VA_ARGS__); break;                   \
        default: return hipErrorInvalidValue;                       \
    }

#define DISPATCH_RATE_ROWS(RATE, FN, MAXR, ...)                           \
    switch (RATE) {                                                       \
        case kMixedRates: rc = FN<kMixedRates, MAXR>(__VA_ARGS__); break; \
        case 2: rc = FN<2, MAXR>(__VA_ARGS__); break;                     \
        case 3: rc = FN<3, MAXR>(__VA_ARGS__); break;                     \
        case 4: rc = FN<4, MAXR>(__VA_ARGS__); break;                     \
        case 5: rc = FN<5, MAXR>(__VA_ARGS__); break;                     \
        case 6: rc = FN<6, MAXR>(__VA_ARGS__); break;                     \
        case 7: rc = FN<7, MAXR>(__VA_ARGS__); break;                     \
        case 8: rc = FN<8, MAXR>(__VA_ARGS__); break;                     \
        case 10: rc = FN<10, MAXR>(__VA_ARGS__); break;                   \
        case 12: rc = FN<12, MAXR>(__VA_ARGS__); break;                   \
        case 14: rc = FN<14, MAXR>(__VA_ARGS__); break;                   \
        case 16: rc = FN<16, MAXR>(__VA_ARGS__); break;                   \
        default: return hipErrorInvalidValue;                             \
    }

#define DISPATCH_RATE_WMMA(RATE, FUSED, BM, ...)                                                \
    switch (RATE) {                                                                             \
        case kMixedRates: rc = launch_grouped_wmma<kMixedRates, FUSED, BM>(__VA_ARGS__); break; \
        case 2: rc = launch_grouped_wmma<2, FUSED, BM>(__VA_ARGS__); break;                     \
        case 3: rc = launch_grouped_wmma<3, FUSED, BM>(__VA_ARGS__); break;                     \
        case 4: rc = launch_grouped_wmma<4, FUSED, BM>(__VA_ARGS__); break;                     \
        case 5: rc = launch_grouped_wmma<5, FUSED, BM>(__VA_ARGS__); break;                     \
        case 6: rc = launch_grouped_wmma<6, FUSED, BM>(__VA_ARGS__); break;                     \
        case 7: rc = launch_grouped_wmma<7, FUSED, BM>(__VA_ARGS__); break;                     \
        case 8: rc = launch_grouped_wmma<8, FUSED, BM>(__VA_ARGS__); break;                     \
        case 10: rc = launch_grouped_wmma<10, FUSED, BM>(__VA_ARGS__); break;                   \
        case 12: rc = launch_grouped_wmma<12, FUSED, BM>(__VA_ARGS__); break;                   \
        case 14: rc = launch_grouped_wmma<14, FUSED, BM>(__VA_ARGS__); break;                   \
        case 16: rc = launch_grouped_wmma<16, FUSED, BM>(__VA_ARGS__); break;                   \
        default: return hipErrorInvalidValue;                                                   \
    }

}  // namespace

size_t exl3_moe_workspace_bytes(
    uint32_t num_tokens,
    uint32_t top_k,
    uint32_t input_dim,
    uint32_t hidden_dim) {
    return layout_workspace(nullptr, num_tokens, top_k, input_dim, hidden_dim).total_bytes;
}

hipError_t launch_exl3_moe(
    const Exl3MoeParams& params,
    hipStream_t stream) {
    if (params.num_tokens == 0 || params.top_k == 0) {
        return hipSuccess;
    }
    if (!params.w1_bank || !params.w2_bank || !params.d_input || !params.d_expert_ids ||
        !params.d_expert_weights || !params.d_output || !params.d_workspace) {
        return hipErrorInvalidValue;
    }
    if (params.activation != MoeActivation::ClampedRelu2) {
        return hipErrorInvalidValue;
    }

    const auto& l1 = params.w1_bank->layout;
    const auto& l2 = params.w2_bank->layout;
    const uint32_t I = l1.input_dim;
    const uint32_t H = l1.output_dim;
    if (l1.num_experts == 0 || l1.num_experts != l2.num_experts ||
        I == 0 || H == 0 || l2.input_dim != H ||
        l2.output_dim != I || (I % 128u) != 0 || (H % 128u) != 0) {
        return hipErrorInvalidValue;
    }
    if ((reinterpret_cast<uintptr_t>(params.d_workspace) & 15u) != 0u) {
        return hipErrorInvalidValue;
    }
    if (static_cast<uint64_t>(params.num_tokens) * params.top_k >
        static_cast<uint64_t>(UINT32_MAX)) {
        return hipErrorInvalidValue;
    }

    const size_t need_ws = exl3_moe_workspace_bytes(params.num_tokens, params.top_k, I, H);
    if (params.workspace_bytes < need_ws) {
        return hipErrorInvalidValue;
    }

    const MoeWorkspace ws = layout_workspace(params.d_workspace, params.num_tokens, params.top_k, I, H);
    const uint32_t num_routes = params.num_tokens * params.top_k;
    // Uniform banks run kernels fixed to their rate, mixed banks up to K = 4 the kMixedRates kernels.
    const int rate1 = l1.uniform_bits ? static_cast<int>(l1.min_bits_x2) : kMixedRates;
    const int rate2 = l2.uniform_bits ? static_cast<int>(l2.min_bits_x2) : kMixedRates;
    const bool fast_ok = (l1.uniform_bits || l1.max_bits_x2 <= kMaxMixedBitsX2) &&
                         (l2.uniform_bits || l2.max_bits_x2 <= kMaxMixedBitsX2) &&
                         l1.num_experts <= kMaxFastExperts &&
                         bank_all_mul1(*params.w1_bank) &&
                         bank_all_mul1(*params.w2_bank);

    if (fast_ok) {
        const size_t raw_w1_cap_floats =
            static_cast<size_t>(std::min<uint32_t>(params.num_tokens, kFallbackSliceTokens)) *
            params.top_k * H;
        const bool shared_suh = l1.shared_suh;
        const uint32_t avg_rows = num_routes / l1.num_experts;
        const bool use_b1 = (params.num_tokens <= 8u) ||
                            (params.num_tokens <= 64u && avg_rows <= 2u);
        hipError_t rc = hipSuccess;

        if (params.num_tokens == 1u) {
            if (params.top_k > 65535u) return hipErrorInvalidValue;
            // Path A: Prepare input once (shared_suh fast path) + fused single-token decode + Split-K w2.
            if (shared_suh) {
                moe_prepare_input_shared_kernel<<<dim3(I / 128u, 1u), dim3(128), 0, stream>>>(
                    params.d_input, params.w1_bank->d_suh, ws.x_rot, 1u, I);
            } else {
                moe_prepare_input_kernel<<<
                    dim3(I / 128u, (num_routes + 3u) / 4u), dim3(128), 0, stream>>>(
                    params.d_input, params.d_expert_ids, params.w1_bank->d_descriptors,
                    params.w1_bank->d_suh, ws.x_rot, num_routes, l1.num_experts, params.top_k, I);
            }
            rc = hipGetLastError();
            if (rc != hipSuccess) return rc;
            DISPATCH_RATE(rate1, launch_w1_t1, params, ws, I, H, shared_suh, stream);
            if (rc != hipSuccess) return rc;

            const uint32_t w2_splits =
                (static_cast<size_t>(I / 128u) * params.top_k <= 128u && (H / 16u) >= 4u &&
                 4u * static_cast<size_t>(num_routes) * I <= raw_w1_cap_floats)
                    ? 4u
                    : 1u;
            if (w2_splits > 1u) {
                DISPATCH_RATE(rate2, launch_w2_t1_split, params, ws, I, H, w2_splits, stream);
                if (rc != hipSuccess) return rc;
                moe_w2_split_reduce_kernel<<<dim3(I / 128u, 1u), dim3(128), 0, stream>>>(
                    ws.raw_w1, params.d_expert_ids, params.d_expert_weights,
                    params.w2_bank->d_descriptors, params.w2_bank->d_svh, params.d_output,
                    l1.num_experts, num_routes, params.top_k, I, w2_splits, params.routed_scale);
                return hipGetLastError();
            }
            DISPATCH_RATE(rate2, launch_w2_t1, params, ws, I, H, stream);
            if (rc != hipSuccess) return rc;
        } else if (use_b1) {
            // Path B1: Device bucket sort + optional shared_suh + parallel-epilogue decode + Split-K w2.
            const bool use_r4 = (params.num_tokens <= 4u);
            const uint32_t task_bm = use_r4 ? 4u : 8u;
            moe_bucket_sort_kernel<<<dim3(1), dim3(512), 0, stream>>>(
                params.d_expert_ids, num_routes, l1.num_experts, task_bm,
                ws.sorted_routes, ws.tasks, ws.num_tasks);
            rc = hipGetLastError();
            if (rc != hipSuccess) return rc;

            if (shared_suh) {
                moe_prepare_input_shared_kernel<<<
                    dim3(I / 128u, (params.num_tokens + 3u) / 4u), dim3(128), 0, stream>>>(
                    params.d_input, params.w1_bank->d_suh, ws.x_rot, params.num_tokens, I);
            } else {
                moe_prepare_input_sorted_kernel<<<
                    dim3(I / 128u, (num_routes + 3u) / 4u), dim3(128), 0, stream>>>(
                    params.d_input, params.d_expert_ids, ws.sorted_routes,
                    params.w1_bank->d_descriptors, params.w1_bank->d_suh, ws.x_rot,
                    num_routes, l1.num_experts, params.top_k, I);
            }
            rc = hipGetLastError();
            if (rc != hipSuccess) return rc;

            const uint32_t max_tasks = std::min<uint32_t>(num_routes, l1.num_experts + (num_routes / task_bm));
            if (max_tasks > 65535u) return hipErrorInvalidValue;
            const uint32_t grid_tasks = use_r4 ? std::min<uint32_t>(max_tasks, 24u) : max_tasks;
            uint32_t w2_splits = 1u;
            if (params.num_tokens <= 4u) {
                if ((H / 16u) >= 4u &&
                    4u * static_cast<size_t>(num_routes) * I <= raw_w1_cap_floats) {
                    w2_splits = 4u;
                } else if ((H / 16u) >= 2u &&
                           2u * static_cast<size_t>(num_routes) * I <= raw_w1_cap_floats) {
                    w2_splits = 2u;
                }
            }

            if (use_r4) {
                DISPATCH_RATE_ROWS(rate1, launch_w1_grouped_dec, 4, params, ws, grid_tasks, I, H, shared_suh, stream);
                if (rc != hipSuccess) return rc;
                if (w2_splits > 1u) {
                    DISPATCH_RATE_ROWS(rate2, launch_w2_grouped_split, 4, params, ws, grid_tasks, num_routes, I, H, w2_splits, stream);
                } else {
                    DISPATCH_RATE_ROWS(rate2, launch_w2_grouped_dec, 4, params, ws, grid_tasks, I, H, stream);
                }
            } else {
                DISPATCH_RATE_ROWS(rate1, launch_w1_grouped_dec, 8, params, ws, grid_tasks, I, H, shared_suh, stream);
                if (rc != hipSuccess) return rc;
                DISPATCH_RATE_ROWS(rate2, launch_w2_grouped_dec, 8, params, ws, grid_tasks, I, H, stream);
            }
            if (rc != hipSuccess) return rc;
            if (w2_splits > 1u) {
                moe_w2_split_reduce_kernel<<<dim3(I / 128u, params.num_tokens), dim3(128), 0, stream>>>(
                    ws.raw_w1, params.d_expert_ids, params.d_expert_weights,
                    params.w2_bank->d_descriptors, params.w2_bank->d_svh, params.d_output,
                    l1.num_experts, num_routes, params.top_k, I, w2_splits, params.routed_scale);
                return hipGetLastError();
            }
        } else {
            // Path B2: Device bucket sort + 2D wave-tiled WMMA prefill (BM=32/64/128/256).
            const uint32_t cap_256 = std::min<uint32_t>(num_routes, l1.num_experts + (num_routes / 256u));
            const uint32_t cap_128 = std::min<uint32_t>(l1.num_experts, num_routes / 65u);
            const uint32_t cap_64 = std::min<uint32_t>(l1.num_experts, num_routes);
            const bool use_multi = (avg_rows >= 80u) &&
                                   (static_cast<uint64_t>(cap_256) + cap_128 + cap_64 <= num_routes) &&
                                   (cap_256 <= 65535u && cap_128 <= 65535u && cap_64 <= 65535u);
            if (use_multi) {
                MoeTask* t256 = ws.tasks;
                MoeTask* t128 = ws.tasks + cap_256;
                MoeTask* t64 = ws.tasks + cap_256 + cap_128;
                moe_bucket_sort_multi_kernel<<<dim3(1), dim3(512), 0, stream>>>(
                    params.d_expert_ids, num_routes, l1.num_experts,
                    ws.sorted_routes, t256, t128, t64, ws.num_tasks);
                rc = hipGetLastError();
                if (rc != hipSuccess) return rc;

                if (shared_suh) {
                    moe_prepare_input_shared_kernel<<<
                        dim3(I / 128u, (params.num_tokens + 3u) / 4u), dim3(128), 0, stream>>>(
                        params.d_input, params.w1_bank->d_suh, ws.x_rot, params.num_tokens, I);
                } else {
                    moe_prepare_input_sorted_kernel<<<
                        dim3(I / 128u, (num_routes + 3u) / 4u), dim3(128), 0, stream>>>(
                        params.d_input, params.d_expert_ids, ws.sorted_routes,
                        params.w1_bank->d_descriptors, params.w1_bank->d_suh, ws.x_rot,
                        num_routes, l1.num_experts, params.top_k, I);
                }
                rc = hipGetLastError();
                if (rc != hipSuccess) return rc;

                // Run smaller remainder buckets paired (w1+w2) while their h_rot (~10-25 MB) is
                // hot in the 32 MB MALL, then the dense BM=256 bucket.
                DISPATCH_RATE_WMMA(rate1, true, 64, params, ws, t64, ws.num_tasks + 2, cap_64, I, H, shared_suh, stream);
                if (rc != hipSuccess) return rc;
                DISPATCH_RATE_WMMA(rate2, false, 64, params, ws, t64, ws.num_tasks + 2, cap_64, H, I, false, stream);
                if (rc != hipSuccess) return rc;

                DISPATCH_RATE_WMMA(rate1, true, 128, params, ws, t128, ws.num_tasks + 1, cap_128, I, H, shared_suh, stream);
                if (rc != hipSuccess) return rc;
                DISPATCH_RATE_WMMA(rate2, false, 128, params, ws, t128, ws.num_tasks + 1, cap_128, H, I, false, stream);
                if (rc != hipSuccess) return rc;

                DISPATCH_RATE_WMMA(rate1, true, 256, params, ws, t256, ws.num_tasks, cap_256, I, H, shared_suh, stream);
                if (rc != hipSuccess) return rc;
                DISPATCH_RATE_WMMA(rate2, false, 256, params, ws, t256, ws.num_tasks, cap_256, H, I, false, stream);
                if (rc != hipSuccess) return rc;
            } else {
                const uint32_t task_bm = (avg_rows < 24u) ? 32u
                                       : ((avg_rows < 56u) ? 64u : 128u);
                moe_bucket_sort_kernel<<<dim3(1), dim3(512), 0, stream>>>(
                    params.d_expert_ids, num_routes, l1.num_experts, task_bm,
                    ws.sorted_routes, ws.tasks, ws.num_tasks);
                rc = hipGetLastError();
                if (rc != hipSuccess) return rc;

                if (shared_suh) {
                    moe_prepare_input_shared_kernel<<<
                        dim3(I / 128u, (params.num_tokens + 3u) / 4u), dim3(128), 0, stream>>>(
                        params.d_input, params.w1_bank->d_suh, ws.x_rot, params.num_tokens, I);
                } else {
                    moe_prepare_input_sorted_kernel<<<
                        dim3(I / 128u, (num_routes + 3u) / 4u), dim3(128), 0, stream>>>(
                        params.d_input, params.d_expert_ids, ws.sorted_routes,
                        params.w1_bank->d_descriptors, params.w1_bank->d_suh, ws.x_rot,
                        num_routes, l1.num_experts, params.top_k, I);
                }
                rc = hipGetLastError();
                if (rc != hipSuccess) return rc;

                const uint32_t max_tasks = std::min<uint32_t>(num_routes, l1.num_experts + (num_routes / task_bm));
                if (max_tasks > 65535u) return hipErrorInvalidValue;
                if (task_bm == 128u) {
                    DISPATCH_RATE_WMMA(rate1, true, 128, params, ws, ws.tasks, ws.num_tasks, max_tasks, I, H, shared_suh, stream);
                    if (rc != hipSuccess) return rc;
                    DISPATCH_RATE_WMMA(rate2, false, 128, params, ws, ws.tasks, ws.num_tasks, max_tasks, H, I, false, stream);
                } else if (task_bm == 64u) {
                    DISPATCH_RATE_WMMA(rate1, true, 64, params, ws, ws.tasks, ws.num_tasks, max_tasks, I, H, shared_suh, stream);
                    if (rc != hipSuccess) return rc;
                    DISPATCH_RATE_WMMA(rate2, false, 64, params, ws, ws.tasks, ws.num_tasks, max_tasks, H, I, false, stream);
                } else {
                    DISPATCH_RATE_WMMA(rate1, true, 32, params, ws, ws.tasks, ws.num_tasks, max_tasks, I, H, shared_suh, stream);
                    if (rc != hipSuccess) return rc;
                    DISPATCH_RATE_WMMA(rate2, false, 32, params, ws, ws.tasks, ws.num_tasks, max_tasks, H, I, false, stream);
                }
                if (rc != hipSuccess) return rc;
            }
        }

        const bool vec4_ok =
            (I & 3u) == 0u &&
            ((reinterpret_cast<uintptr_t>(ws.out_routes) |
              reinterpret_cast<uintptr_t>(params.d_output)) & 15u) == 0u;
        if (vec4_ok) {
            const uint32_t I4 = I >> 2;
            moe_weighted_reduce_vec4_kernel<<<
                dim3((I4 + 255u) / 256u, params.num_tokens), dim3(256), 0, stream>>>(
                reinterpret_cast<const float4*>(ws.out_routes),
                params.d_expert_ids, params.d_expert_weights,
                reinterpret_cast<float4*>(params.d_output),
                l1.num_experts, params.top_k, I4, params.routed_scale);
        } else {
            moe_weighted_reduce_kernel<<<dim3((I + 255u) / 256u, params.num_tokens), dim3(256), 0, stream>>>(
                ws.out_routes, params.d_expert_ids, params.d_expert_weights, params.d_output,
                l1.num_experts, params.top_k, I, params.routed_scale);
        }
        return hipGetLastError();
    }

    // Generic fallback for banks mixed above K = 4 / non-mul1 / E > 2048 (sliced to <=64 tokens for raw_w1).
    for (uint32_t tok0 = 0; tok0 < params.num_tokens; tok0 += kFallbackSliceTokens) {
        const uint32_t ct = std::min<uint32_t>(kFallbackSliceTokens, params.num_tokens - tok0);
        const uint32_t r0 = tok0 * params.top_k;
        const uint32_t cr = ct * params.top_k;

        moe_prepare_input_kernel<<<dim3(I / 128u, (cr + 3u) / 4u), dim3(128), 0, stream>>>(
            params.d_input + static_cast<size_t>(tok0) * I,
            params.d_expert_ids + r0,
            params.w1_bank->d_descriptors,
            params.w1_bank->d_suh,
            ws.x_rot,
            cr,
            l1.num_experts,
            params.top_k,
            I);
        hipError_t rc = hipGetLastError();
        if (rc != hipSuccess) return rc;

        rc = launch_bank_matvec(
            *params.w1_bank, params.d_expert_ids + r0, ws.x_rot, ws.raw_w1, cr, stream);
        if (rc != hipSuccess) return rc;

        moe_w1_act_prepare_w2_kernel<<<dim3(H / 128u, cr), dim3(32), 0, stream>>>(
            ws.raw_w1,
            params.d_expert_ids + r0,
            params.w1_bank->d_descriptors,
            params.w1_bank->d_svh,
            params.w2_bank->d_descriptors,
            params.w2_bank->d_suh,
            ws.h_rot,
            l1.num_experts,
            H,
            params.act_clamp_scale);
        rc = hipGetLastError();
        if (rc != hipSuccess) return rc;

        rc = launch_bank_matvec(
            *params.w2_bank, params.d_expert_ids + r0, ws.h_rot, ws.out_routes, cr, stream);
        if (rc != hipSuccess) return rc;

        moe_w2_finish_reduce_kernel<<<dim3(I / 128u, ct), dim3(32), 0, stream>>>(
            ws.out_routes,
            params.d_expert_ids + r0,
            params.d_expert_weights + r0,
            params.w2_bank->d_descriptors,
            params.w2_bank->d_svh,
            params.d_output + static_cast<size_t>(tok0) * I,
            l1.num_experts,
            params.top_k,
            I,
            params.routed_scale);
        rc = hipGetLastError();
        if (rc != hipSuccess) return rc;
    }
    return hipSuccess;
}

}  // namespace spule::kernels
