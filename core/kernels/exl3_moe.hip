// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "kernels/exl3_moe.hpp"

#include <hip/hip_fp16.h>

#include <cmath>
#include <cstdint>

#include "hadamard.hpp"
#include "strix_trellis.h"
#include "trellis_device.hpp"
#include "trellis_optimized.hpp"

namespace spule::kernels {

namespace {

constexpr size_t kWsAlign = 256u;

using Half2Vec = _Float16 __attribute__((ext_vector_type(2)));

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

struct MoeWorkspace {
    _Float16* x_rot = nullptr;   // [R * I]
    float* raw_w1 = nullptr;     // [R * H]
    _Float16* h_rot = nullptr;   // [R * H]
    float* raw_w2 = nullptr;     // [R * I]
    size_t total_bytes = 0;
};

MoeWorkspace layout_workspace(
    void* base,
    uint32_t num_tokens,
    uint32_t top_k,
    uint32_t I,
    uint32_t H) noexcept {
    const size_t R = static_cast<size_t>(num_tokens) * top_k;
    size_t off = 0;
    uint8_t* ptr = static_cast<uint8_t*>(base);

    MoeWorkspace ws;
    ws.x_rot = ptr ? reinterpret_cast<_Float16*>(ptr + off) : nullptr;
    off = align_up_sz(off + R * I * sizeof(_Float16), kWsAlign);

    ws.raw_w1 = ptr ? reinterpret_cast<float*>(ptr + off) : nullptr;
    off = align_up_sz(off + R * H * sizeof(float), kWsAlign);

    ws.h_rot = ptr ? reinterpret_cast<_Float16*>(ptr + off) : nullptr;
    off = align_up_sz(off + R * H * sizeof(_Float16), kWsAlign);

    ws.raw_w2 = ptr ? reinterpret_cast<float*>(ptr + off) : nullptr;
    off = align_up_sz(off + R * I * sizeof(float), kWsAlign);

    ws.total_bytes = off;
    return ws;
}

__global__ __launch_bounds__(32) void moe_prepare_input_kernel(
    const float* __restrict__ d_input,
    const int32_t* __restrict__ d_expert_ids,
    const loader::ExpertDescriptor* __restrict__ d_w1_desc,
    const uint16_t* __restrict__ d_w1_suh,
    _Float16* __restrict__ d_x_rot,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t I) {
    const uint32_t blk = blockIdx.x;
    const uint32_t route = blockIdx.y;
    const uint32_t tok = route / top_k;
    const int lane = threadIdx.x;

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

template <int Bits, bool Mul1>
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

    for (int k = 0; k < k_tiles; ++k) {
        strix_trellis::optimized::AlignedLane<Bits, true> tile(
            trellis_base + (static_cast<size_t>(k) * n_tiles + tile_n) * (Bits * 8));

        Half2Vec act0;
        Half2Vec act1;
        const int channel = k * 16 + 2 * (lane & 3);
        __builtin_memcpy(&act0, x_row + channel, sizeof(Half2Vec));
        __builtin_memcpy(&act1, x_row + channel + 8, sizeof(Half2Vec));

        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            uint32_t a;
            uint32_t b;
            if constexpr (true) {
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

template <int FixedBits, bool FixedMul1>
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

    if constexpr (FixedBits > 0) {
        run_tile_matvec<FixedBits, FixedMul1>(
            trellis, x_row, y_row, tile_n, static_cast<int>(I), static_cast<int>(N),
            static_cast<int>(desc.codebook));
    } else {
        #define DISPATCH_BITS(B)                                                               \
            case B:                                                                            \
                if (desc.codebook == STRIX_CODEBOOK_MUL1) {                                    \
                    run_tile_matvec<B, true>(                                                  \
                        trellis, x_row, y_row, tile_n, static_cast<int>(I),                    \
                        static_cast<int>(N), static_cast<int>(desc.codebook));                 \
                } else {                                                                       \
                    run_tile_matvec<B, false>(                                                 \
                        trellis, x_row, y_row, tile_n, static_cast<int>(I),                    \
                        static_cast<int>(N), static_cast<int>(desc.codebook));                 \
                }                                                                              \
                break
        switch (desc.bits) {
            DISPATCH_BITS(1);
            DISPATCH_BITS(2);
            DISPATCH_BITS(3);
            DISPATCH_BITS(4);
            DISPATCH_BITS(5);
            DISPATCH_BITS(6);
            DISPATCH_BITS(7);
            DISPATCH_BITS(8);
            default:
                break;
        }
        #undef DISPATCH_BITS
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
        switch (bank.layout.min_bits) {
            RUN_UNIFORM(1);
            RUN_UNIFORM(2);
            RUN_UNIFORM(3);
            RUN_UNIFORM(4);
            RUN_UNIFORM(5);
            RUN_UNIFORM(6);
            RUN_UNIFORM(7);
            RUN_UNIFORM(8);
            default:
                return hipErrorInvalidValue;
        }
        #undef RUN_UNIFORM
    }

    moe_trellis_matvec_kernel<0, false><<<grid, block, 0, stream>>>(
        bank.d_trellis, bank.d_descriptors, d_expert_ids, d_x_rot, d_y_raw,
        bank.layout.num_experts, I, N);
    return hipGetLastError();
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
    if (l1.num_experts == 0 || l1.num_experts != l2.num_experts || l2.input_dim != H ||
        l2.output_dim != I || (I % 128u) != 0 || (H % 128u) != 0) {
        return hipErrorInvalidValue;
    }

    const size_t need_ws = exl3_moe_workspace_bytes(params.num_tokens, params.top_k, I, H);
    if (params.workspace_bytes < need_ws) {
        return hipErrorInvalidValue;
    }

    const MoeWorkspace ws = layout_workspace(params.d_workspace, params.num_tokens, params.top_k, I, H);
    const uint32_t num_routes = params.num_tokens * params.top_k;

    moe_prepare_input_kernel<<<dim3(I / 128u, num_routes), dim3(32), 0, stream>>>(
        params.d_input,
        params.d_expert_ids,
        params.w1_bank->d_descriptors,
        params.w1_bank->d_suh,
        ws.x_rot,
        l1.num_experts,
        params.top_k,
        I);
    hipError_t rc = hipGetLastError();
    if (rc != hipSuccess) return rc;

    rc = launch_bank_matvec(
        *params.w1_bank, params.d_expert_ids, ws.x_rot, ws.raw_w1, num_routes, stream);
    if (rc != hipSuccess) return rc;

    moe_w1_act_prepare_w2_kernel<<<dim3(H / 128u, num_routes), dim3(32), 0, stream>>>(
        ws.raw_w1,
        params.d_expert_ids,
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
        *params.w2_bank, params.d_expert_ids, ws.h_rot, ws.raw_w2, num_routes, stream);
    if (rc != hipSuccess) return rc;

    moe_w2_finish_reduce_kernel<<<dim3(I / 128u, params.num_tokens), dim3(32), 0, stream>>>(
        ws.raw_w2,
        params.d_expert_ids,
        params.d_expert_weights,
        params.w2_bank->d_descriptors,
        params.w2_bank->d_svh,
        params.d_output,
        l1.num_experts,
        params.top_k,
        I,
        params.routed_scale);
    return hipGetLastError();
}

}  // namespace spule::kernels
