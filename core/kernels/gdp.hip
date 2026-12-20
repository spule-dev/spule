// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0
//
// Ported and adapted from nemochonk-gufo-extension (MIT License,
// Copyright (c) 2026 NemoChonk Gufo Extension Contributors).

#include "kernels/gdp.hpp"
#include "hadamard.hpp"
#include "trellis_device.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace spule::kernels {
namespace {

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus_f(float x) {
    return x > 20.0f ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float wave32_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ std::uint16_t float_to_bf16_rne(float f) {
    std::uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
    }
    const std::uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<std::uint16_t>(u >> 16);
}

__device__ __forceinline__ float bf16_to_float(std::uint16_t h) {
    return __uint_as_float(static_cast<std::uint32_t>(h) << 16);
}

using GdpBf16x16 = __attribute__((ext_vector_type(16))) short;
using GdpFloatx8 = __attribute__((ext_vector_type(8))) float;

__device__ __forceinline__ GdpFloatx8 gdp_wmma_bf16(GdpBf16x16 a, GdpBf16x16 b, GdpFloatx8 c) {
#if defined(__HIP_DEVICE_COMPILE__) &&                                         \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) ||   \
     defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) ||   \
     defined(__gfx1152__) || defined(__gfx1153__))
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ GdpBf16x16 load_bf16x16(const short* ptr) {
    GdpBf16x16 v;
    const uint4 lo = *reinterpret_cast<const uint4*>(ptr);
    const uint4 hi = *reinterpret_cast<const uint4*>(ptr + 8);
    std::memcpy(&v, &lo, 16);
    std::memcpy(reinterpret_cast<char*>(&v) + 16, &hi, 16);
    return v;
}

bool is_rdna3_gdp_device() {
    static const bool cached = []() {
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess) return false;
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) return false;
        return std::strncmp(prop.gcnArchName, "gfx11", 5) == 0;
    }();
    return cached;
}

template <typename InT>
__device__ __forceinline__ float load_gdp_in(const InT* p) {
    if constexpr (std::is_same_v<InT, std::uint16_t>) {
        return bf16_to_float(*p);
    } else {
        return *p;
    }
}

__launch_bounds__(32) __global__ void set_ptr_kernel(float** __restrict__ dst, float* val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *dst = val;
    }
}

// ---------------- GDP Conv1d (kernel=4) + SiLU ----------------
template <typename InT>
__global__ void gdp_conv1d_silu_kernel(const InT* __restrict__ q_in,
                                       const InT* __restrict__ k_in,
                                       const InT* __restrict__ v_in,
                                       const float* __restrict__ conv_w,
                                       float* __restrict__ conv_state,
                                       float* __restrict__ mixed_out,
                                       int n_tokens,
                                       int q_dim,
                                       int k_dim,
                                       int v_dim,
                                       int conv_k,
                                       bool update_state,
                                       float* __restrict__ step_conv_out,
                                       float* __restrict__ step_mixed_out,
                                       float* const* __restrict__ conv_state_base,
                                       std::size_t conv_state_offset) {
    const int channels = q_dim + k_dim + v_dim;
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= channels) return;

    float* st_ptr = (conv_state_base != nullptr) ? (*conv_state_base + conv_state_offset) : conv_state;

    const InT* src_base = nullptr;
    int src_stride = 0;
    int src_col = 0;
    if (c < q_dim) {
        src_base = q_in;
        src_stride = q_dim;
        src_col = c;
    } else if (c < q_dim + k_dim) {
        src_base = k_in;
        src_stride = k_dim;
        src_col = c - q_dim;
    } else {
        src_base = v_in;
        src_stride = v_dim;
        src_col = c - q_dim - k_dim;
    }

    const float* cw = conv_w + static_cast<std::size_t>(c) * conv_k;
    const float w0 = cw[0];
    const float w1 = cw[1];
    const float w2 = cw[2];
    const float w3 = cw[3];

    float h0 = st_ptr[0 * static_cast<std::size_t>(channels) + c];
    float h1 = st_ptr[1 * static_cast<std::size_t>(channels) + c];
    float h2 = st_ptr[2 * static_cast<std::size_t>(channels) + c];

    for (int t = 0; t < n_tokens; ++t) {
        const float x = load_gdp_in(src_base + static_cast<std::size_t>(t) * src_stride + src_col);
        const float acc = fmaf(w3, x, fmaf(w2, h2, fmaf(w1, h1, w0 * h0)));
        const float y = silu_f(acc);
        mixed_out[static_cast<std::size_t>(t) * channels + c] = y;
        if (step_mixed_out != nullptr && t >= 1 && t + 1 < n_tokens) {
            step_mixed_out[static_cast<std::size_t>(t - 1) * channels + c] = y;
        }
        h0 = h1;
        h1 = h2;
        h2 = x;
        if (step_conv_out != nullptr && (!update_state || t + 1 < n_tokens)) {
            float* st = step_conv_out + static_cast<std::size_t>(t) * 3u * channels;
            st[0 * static_cast<std::size_t>(channels) + c] = h0;
            st[1 * static_cast<std::size_t>(channels) + c] = h1;
            st[2 * static_cast<std::size_t>(channels) + c] = h2;
        }
    }

    if (update_state) {
        st_ptr[0 * static_cast<std::size_t>(channels) + c] = h0;
        st_ptr[1 * static_cast<std::size_t>(channels) + c] = h1;
        st_ptr[2 * static_cast<std::size_t>(channels) + c] = h2;
    }
}

// 2D token-tiled parallel Conv1d (kernel=4) + SiLU for prefill (n_tokens >= 64).
// Reads conv_state read-only for tile 0; bit-identical to gdp_conv1d_silu_kernel.
constexpr int kConvPrefillTileT = 64;

template <typename InT>
__launch_bounds__(256) __global__
    void gdp_conv1d_silu_prefill_kernel(const InT* __restrict__ q_in,
                                        const InT* __restrict__ k_in,
                                        const InT* __restrict__ v_in,
                                        const float* __restrict__ conv_w,
                                        const float* __restrict__ conv_state,
                                        float* __restrict__ mixed_out,
                                        int n_tokens,
                                        int q_dim,
                                        int k_dim,
                                        int v_dim,
                                        int conv_k) {
    const int channels = q_dim + k_dim + v_dim;
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int t0 = static_cast<int>(blockIdx.y) * kConvPrefillTileT;
    if (c >= channels || t0 >= n_tokens) return;

    const InT* src_base = nullptr;
    int src_stride = 0;
    int src_col = 0;
    if (c < q_dim) {
        src_base = q_in;
        src_stride = q_dim;
        src_col = c;
    } else if (c < q_dim + k_dim) {
        src_base = k_in;
        src_stride = k_dim;
        src_col = c - q_dim;
    } else {
        src_base = v_in;
        src_stride = v_dim;
        src_col = c - q_dim - k_dim;
    }

    const float* cw = conv_w + static_cast<std::size_t>(c) * conv_k;
    const float w0 = cw[0];
    const float w1 = cw[1];
    const float w2 = cw[2];
    const float w3 = cw[3];

    float h0, h1, h2;
    if (t0 == 0) {
        h0 = conv_state[0 * static_cast<std::size_t>(channels) + c];
        h1 = conv_state[1 * static_cast<std::size_t>(channels) + c];
        h2 = conv_state[2 * static_cast<std::size_t>(channels) + c];
    } else {
        h0 = load_gdp_in(src_base + static_cast<std::size_t>(t0 - 3) * src_stride + src_col);
        h1 = load_gdp_in(src_base + static_cast<std::size_t>(t0 - 2) * src_stride + src_col);
        h2 = load_gdp_in(src_base + static_cast<std::size_t>(t0 - 1) * src_stride + src_col);
    }

    const int t1 = min(n_tokens, t0 + kConvPrefillTileT);
    for (int t = t0; t < t1; ++t) {
        const float x = load_gdp_in(src_base + static_cast<std::size_t>(t) * src_stride + src_col);
        const float acc = fmaf(w3, x, fmaf(w2, h2, fmaf(w1, h1, w0 * h0)));
        mixed_out[static_cast<std::size_t>(t) * channels + c] = silu_f(acc);
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
}

template <typename InT>
__launch_bounds__(256) __global__
    void gdp_conv1d_update_state_kernel(const InT* __restrict__ q_in,
                                        const InT* __restrict__ k_in,
                                        const InT* __restrict__ v_in,
                                        float* __restrict__ conv_state,
                                        int n_tokens,
                                        int q_dim,
                                        int k_dim,
                                        int v_dim) {
    const int channels = q_dim + k_dim + v_dim;
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= channels) return;

    const InT* src_base = nullptr;
    int src_stride = 0;
    int src_col = 0;
    if (c < q_dim) {
        src_base = q_in;
        src_stride = q_dim;
        src_col = c;
    } else if (c < q_dim + k_dim) {
        src_base = k_in;
        src_stride = k_dim;
        src_col = c - q_dim;
    } else {
        src_base = v_in;
        src_stride = v_dim;
        src_col = c - q_dim - k_dim;
    }

    conv_state[0 * static_cast<std::size_t>(channels) + c] =
        load_gdp_in(src_base + static_cast<std::size_t>(n_tokens - 3) * src_stride + src_col);
    conv_state[1 * static_cast<std::size_t>(channels) + c] =
        load_gdp_in(src_base + static_cast<std::size_t>(n_tokens - 2) * src_stride + src_col);
    conv_state[2 * static_cast<std::size_t>(channels) + c] =
        load_gdp_in(src_base + static_cast<std::size_t>(n_tokens - 1) * src_stride + src_col);
}

// ---------------- GDP Register-Resident Householder Recurrence ----------------
// Uses HF [H, P, D] axis order for k, v, and beta.
constexpr int kGdpD = 128;
constexpr int kGdpColChunk = 8;

template <bool Vec4, int FixedP = 0>
__launch_bounds__(128, 4) __global__
    void gdp_recurrence_kernel(const float* __restrict__ mixed_qkv,
                               const float* __restrict__ alpha_proj,
                               const float* __restrict__ beta_proj,
                               const float* __restrict__ ssm_a,
                               const float* __restrict__ ssm_dt_b,
                               float* __restrict__ ssm_state,
                               float* __restrict__ out,
                               int n_tokens,
                               int n_heads,
                               int v_head_dim,
                               int n_householder,
                               float decay_min,
                               bool update_state,
                               float* __restrict__ step_ssm_out,
                               bool snapshot_first_only,
                               float* __restrict__ step_alpha_out,
                               float* __restrict__ step_beta_out,
                               float* const* __restrict__ ssm_state_base,
                               std::size_t ssm_state_offset) {
    const int hi = static_cast<int>(blockIdx.x);
    const int col_base = static_cast<int>(blockIdx.y) * kGdpColChunk;
    if (hi >= n_heads || col_base >= v_head_dim) return;

    const int tid = static_cast<int>(threadIdx.x);  // 0..127 = row i of d_state
    const int wave = tid >> 5;                      // 0..3
    const int lane = tid & 31;                      // 0..31

    const int eff_p = (FixedP > 0) ? FixedP : n_householder;
    const int q_dim = n_heads * kGdpD;
    const int k_dim = n_heads * eff_p * kGdpD;
    const int v_dim = n_heads * eff_p * v_head_dim;
    const int channels = q_dim + k_dim + v_dim;

    float s_row[kGdpColChunk];
    float* st_ptr = (ssm_state_base != nullptr) ? (*ssm_state_base + ssm_state_offset) : ssm_state;
    float* state_head =
        st_ptr + static_cast<std::size_t>(hi) * kGdpD * static_cast<std::size_t>(v_head_dim);
    const float* state_row_ptr =
        state_head + static_cast<std::size_t>(tid) * v_head_dim + col_base;
    if constexpr (Vec4) {
        const float4 v0 = *reinterpret_cast<const float4*>(state_row_ptr);
        const float4 v1 = *reinterpret_cast<const float4*>(state_row_ptr + 4);
        s_row[0] = v0.x;
        s_row[1] = v0.y;
        s_row[2] = v0.z;
        s_row[3] = v0.w;
        s_row[4] = v1.x;
        s_row[5] = v1.y;
        s_row[6] = v1.z;
        s_row[7] = v1.w;
    } else {
#pragma unroll
        for (int j = 0; j < kGdpColChunk; ++j) {
            s_row[j] = state_row_ptr[j];
        }
    }

    constexpr int kNormSlots = (FixedP > 0) ? (FixedP + 1) : 1;
    __shared__ float s_norm_red[2][kNormSlots][4];
    __shared__ float s_delta[kGdpColChunk];
    __shared__ float s_wave_red[4][kGdpColChunk + 1];

    const float a_val = ssm_a[hi];  // precomputed -expf(A_log[hi])
    const float dt_b_val = ssm_dt_b[hi];
    const float q_scale = rsqrtf(static_cast<float>(kGdpD));
    constexpr float kL2Eps = 1e-6f;

    if constexpr (FixedP > 0) {
        for (int t = 0; t < n_tokens; ++t) {
            const int tb = t & 1;
            const float* mix_t = mixed_qkv + static_cast<std::size_t>(t) * channels;
            const float alpha_raw = alpha_proj[static_cast<std::size_t>(t) * n_heads + hi];
            const std::size_t beta_base =
                static_cast<std::size_t>(t) * (n_heads * FixedP) +
                static_cast<std::size_t>(hi) * FixedP;

            if (step_alpha_out != nullptr && blockIdx.y == 0 && tid == 0 && t >= 1 &&
                t + 1 < n_tokens) {
                step_alpha_out[static_cast<std::size_t>(t - 1) * n_heads + hi] = alpha_raw;
            }
            if (step_beta_out != nullptr && blockIdx.y == 0 && t >= 1 && t + 1 < n_tokens &&
                tid < FixedP) {
                step_beta_out[static_cast<std::size_t>(t - 1) * (n_heads * FixedP) +
                              hi * FixedP + tid] = beta_proj[beta_base + tid];
            }

            // Load k[0..FixedP-1] and q ONCE and batch all (FixedP + 1) L2 norms into ONE barrier
            // (cuts 4 -> 1 norm barriers/token with zero duplicate global reads and zero s_v bloat).
            float k_raw[FixedP];
#pragma unroll
            for (int s = 0; s < FixedP; ++s) {
                const float kr = mix_t[q_dim + (hi * FixedP + s) * kGdpD + tid];
                k_raw[s] = kr;
                const float wk = wave32_sum(kr * kr);
                if (lane == 0) {
                    s_norm_red[tb][s][wave] = wk;
                }
            }
            const float q_raw = mix_t[hi * kGdpD + tid];
            const float wq = wave32_sum(q_raw * q_raw);
            if (lane == 0) {
                s_norm_red[tb][FixedP][wave] = wq;
            }
            float g = softplus_f(alpha_raw + dt_b_val) * a_val;
            if (decay_min < 0.0f) {
                g = fminf(fmaxf(g, decay_min), 0.0f);
            }
            const float decay = __expf(g);
            __syncthreads();

#pragma unroll
            for (int s = 0; s < FixedP; ++s) {
                const float k_val =
                    k_raw[s] *
                    rsqrtf((s_norm_red[tb][s][0] + s_norm_red[tb][s][1] +
                            s_norm_red[tb][s][2] + s_norm_red[tb][s][3]) + kL2Eps);
                const float beta = 1.0f / (1.0f + __expf(-beta_proj[beta_base + s]));
                if (s == 0) {
#pragma unroll
                    for (int j = 0; j < kGdpColChunk; ++j) {
                        s_row[j] *= decay;
                    }
                }
#pragma unroll
                for (int j = 0; j < kGdpColChunk; ++j) {
                    const float part = wave32_sum(s_row[j] * k_val);
                    if (lane == 0) s_wave_red[wave][j] = part;
                }
                __syncthreads();

                if (tid < kGdpColChunk) {
                    const float v_pred = s_wave_red[0][tid] + s_wave_red[1][tid] +
                                         s_wave_red[2][tid] + s_wave_red[3][tid];
                    const float v_val =
                        mix_t[q_dim + k_dim + (hi * FixedP + s) * v_head_dim + col_base + tid];
                    s_delta[tid] = beta * (v_val - v_pred);
                }
                __syncthreads();

#pragma unroll
                for (int j = 0; j < kGdpColChunk; ++j) {
                    s_row[j] = fmaf(k_val, s_delta[j], s_row[j]);
                }
            }

            const float q_val =
                q_raw *
                rsqrtf((s_norm_red[tb][FixedP][0] + s_norm_red[tb][FixedP][1] +
                        s_norm_red[tb][FixedP][2] + s_norm_red[tb][FixedP][3]) + kL2Eps) *
                q_scale;
#pragma unroll
            for (int j = 0; j < kGdpColChunk; ++j) {
                const float qpart = wave32_sum(s_row[j] * q_val);
                if (lane == 0) s_wave_red[wave][j] = qpart;
            }
            __syncthreads();

            if (tid < kGdpColChunk) {
                const float o_val = s_wave_red[0][tid] + s_wave_red[1][tid] +
                                    s_wave_red[2][tid] + s_wave_red[3][tid];
                out[static_cast<std::size_t>(t) * (n_heads * v_head_dim) + hi * v_head_dim +
                    col_base + tid] = o_val;
            }

            const bool save_this_step =
                step_ssm_out != nullptr &&
                (snapshot_first_only ? (t == 0 && (!update_state || n_tokens > 1))
                                     : (!update_state || t + 1 < n_tokens));
            if (save_this_step) {
                const std::size_t per_tok =
                    static_cast<std::size_t>(n_heads) * kGdpD * v_head_dim;
                float* dst_step = step_ssm_out + static_cast<std::size_t>(t) * per_tok +
                                  static_cast<std::size_t>(hi) * kGdpD * v_head_dim +
                                  static_cast<std::size_t>(tid) * v_head_dim + col_base;
                if constexpr (Vec4) {
                    *reinterpret_cast<float4*>(dst_step) =
                        make_float4(s_row[0], s_row[1], s_row[2], s_row[3]);
                    *reinterpret_cast<float4*>(dst_step + 4) =
                        make_float4(s_row[4], s_row[5], s_row[6], s_row[7]);
                } else {
#pragma unroll
                    for (int j = 0; j < kGdpColChunk; ++j) {
                        dst_step[j] = s_row[j];
                    }
                }
            }
        }
    } else {
        int norm_buf = 0;
        auto block_l2_inv = [&](float val) -> float {
            const int nb = norm_buf;
            norm_buf ^= 1;
            const float wsum = wave32_sum(val * val);
            if (lane == 0) s_norm_red[nb][0][wave] = wsum;
            __syncthreads();
            const float total =
                s_norm_red[nb][0][0] + s_norm_red[nb][0][1] +
                s_norm_red[nb][0][2] + s_norm_red[nb][0][3];
            return rsqrtf(total + kL2Eps);
        };

        for (int t = 0; t < n_tokens; ++t) {
            const float* mix_t = mixed_qkv + static_cast<std::size_t>(t) * channels;
            const float alpha_raw = alpha_proj[static_cast<std::size_t>(t) * n_heads + hi];
            if (step_alpha_out != nullptr && blockIdx.y == 0 && tid == 0 && t >= 1 && t + 1 < n_tokens) {
                step_alpha_out[static_cast<std::size_t>(t - 1) * n_heads + hi] = alpha_raw;
            }
            if (step_beta_out != nullptr && blockIdx.y == 0 && t >= 1 && t + 1 < n_tokens) {
                for (int s = tid; s < n_householder; s += 128) {
                    step_beta_out[static_cast<std::size_t>(t - 1) * (n_heads * n_householder) +
                                  hi * n_householder + s] =
                        beta_proj[static_cast<std::size_t>(t) * (n_heads * n_householder) +
                                  hi * n_householder + s];
                }
            }

            // Decay applied once per token before the Householder substeps.
            float g = softplus_f(alpha_raw + dt_b_val) * a_val;
            if (decay_min < 0.0f) {
                g = fminf(fmaxf(g, decay_min), 0.0f);
            }
            const float decay = __expf(g);

            for (int step = 0; step < n_householder; ++step) {
                const float k_raw = mix_t[q_dim + (hi * n_householder + step) * kGdpD + tid];
                const float k_val = k_raw * block_l2_inv(k_raw);

                const float beta_raw =
                    beta_proj[static_cast<std::size_t>(t) * (n_heads * n_householder) +
                              hi * n_householder + step];
                const float beta = 1.0f / (1.0f + __expf(-beta_raw));

                if (step == 0) {
#pragma unroll
                    for (int j = 0; j < kGdpColChunk; ++j) {
                        s_row[j] *= decay;
                    }
                }

#pragma unroll
                for (int j = 0; j < kGdpColChunk; ++j) {
                    const float part = wave32_sum(s_row[j] * k_val);
                    if (lane == 0) s_wave_red[wave][j] = part;
                }
                __syncthreads();

                if (tid < kGdpColChunk) {
                    const float v_pred = s_wave_red[0][tid] + s_wave_red[1][tid] +
                                         s_wave_red[2][tid] + s_wave_red[3][tid];
                    const float v_val =
                        mix_t[q_dim + k_dim + (hi * n_householder + step) * v_head_dim + col_base + tid];
                    s_delta[tid] = beta * (v_val - v_pred);
                }
                __syncthreads();

#pragma unroll
                for (int j = 0; j < kGdpColChunk; ++j) {
                    s_row[j] = fmaf(k_val, s_delta[j], s_row[j]);
                }
            }

            const float q_raw = mix_t[hi * kGdpD + tid];
            const float q_val = q_raw * block_l2_inv(q_raw) * q_scale;

#pragma unroll
            for (int j = 0; j < kGdpColChunk; ++j) {
                const float part = wave32_sum(s_row[j] * q_val);
                if (lane == 0) s_wave_red[wave][j] = part;
            }
            __syncthreads();

            if (tid < kGdpColChunk) {
                const float o_val = s_wave_red[0][tid] + s_wave_red[1][tid] +
                                    s_wave_red[2][tid] + s_wave_red[3][tid];
                out[static_cast<std::size_t>(t) * (n_heads * v_head_dim) + hi * v_head_dim +
                    col_base + tid] = o_val;
            }
            const bool save_this_step =
                step_ssm_out != nullptr &&
                (snapshot_first_only ? (t == 0 && (!update_state || n_tokens > 1))
                                     : (!update_state || t + 1 < n_tokens));
            if (save_this_step) {
                const std::size_t per_tok = static_cast<std::size_t>(n_heads) * kGdpD * v_head_dim;
                float* dst_step = step_ssm_out + static_cast<std::size_t>(t) * per_tok +
                                  static_cast<std::size_t>(hi) * kGdpD * v_head_dim +
                                  static_cast<std::size_t>(tid) * v_head_dim + col_base;
                if constexpr (Vec4) {
                    *reinterpret_cast<float4*>(dst_step) =
                        make_float4(s_row[0], s_row[1], s_row[2], s_row[3]);
                    *reinterpret_cast<float4*>(dst_step + 4) =
                        make_float4(s_row[4], s_row[5], s_row[6], s_row[7]);
                } else {
#pragma unroll
                    for (int j = 0; j < kGdpColChunk; ++j) {
                        dst_step[j] = s_row[j];
                    }
                }
            }
        }
    }

    if (update_state) {
        float* dst_row = state_head + static_cast<std::size_t>(tid) * v_head_dim + col_base;
        if constexpr (Vec4) {
            *reinterpret_cast<float4*>(dst_row) =
                make_float4(s_row[0], s_row[1], s_row[2], s_row[3]);
            *reinterpret_cast<float4*>(dst_row + 4) =
                make_float4(s_row[4], s_row[5], s_row[6], s_row[7]);
        } else {
#pragma unroll
            for (int j = 0; j < kGdpColChunk; ++j) {
                dst_row[j] = s_row[j];
            }
        }
    }
}

// ---------------- Chunkwise-Parallel WY + RDNA 3.5 WMMA GDP Prefill ----------------
// Phase 1: Prepare independent 16-token (48-substep) WY factors in parallel across
// (n_heads * n_chunks) blocks. Uses HF [H, P, D] axis order for k, v, and beta.
__launch_bounds__(128, 2) __global__
    void gdp_chunk_prepare_kernel(const float* __restrict__ mixed_qkv,
                                  const float* __restrict__ alpha_proj,
                                  const float* __restrict__ beta_proj,
                                  const float* __restrict__ ssm_a,
                                  const float* __restrict__ ssm_dt_b,
                                  GdpChunkScratch scratch,
                                  int n_tokens,
                                  int n_heads,
                                  int n_chunks,
                                  float decay_min) {
    constexpr int kC = GdpChunkScratch::kChunkTokens;  // 16
    constexpr int kB = GdpChunkScratch::kChunkSub;     // 48
    constexpr int kV = 64;
    constexpr float kL2Eps = 1e-6f;

    const int hi = static_cast<int>(blockIdx.x);
    const int ci = static_cast<int>(blockIdx.y);
    if (hi >= n_heads || ci >= n_chunks) return;

    const int tid = static_cast<int>(threadIdx.x);  // 0..127
    const int wave = tid >> 5;                      // 0..3
    const int lane = tid & 31;                      // 0..31
    const int l16 = lane & 15;                      // 0..15
    const int half = lane >> 4;                     // 0..1

    const int t0 = ci * kC;
    const int c_len = min(kC, n_tokens - t0);
    const int b_len = 3 * c_len;

    const int q_dim = n_heads * kGdpD;
    const int k_dim = n_heads * 3 * kGdpD;
    const int v_dim = n_heads * 3 * kV;
    const int channels = q_dim + k_dim + v_dim;

    const std::size_t chunk_id =
        static_cast<std::size_t>(hi) * static_cast<std::size_t>(n_chunks) +
        static_cast<std::size_t>(ci);
    float* u_out = scratch.u + chunk_id * (kB * kV);
    std::uint16_t* w_out = scratch.w + chunk_id * (kB * kGdpD);
    std::uint16_t* kt_out = scratch.k_t + chunk_id * (kGdpD * kB);
    std::uint16_t* qd_out = scratch.q_d + chunk_id * (kC * kGdpD);
    std::uint16_t* aqk_out = scratch.a_qk + chunk_id * (kC * kB);
    float* gend_out = scratch.g_end + chunk_id;

    // Total LDS = 29,504 B (< 32 KiB -> 2 WGs/CU on gfx1151).
    __shared__ alignas(16) short s_k[kB][kGdpD + 8];
    __shared__ alignas(16) short s_m[kB][kB + 8];
    __shared__ union {
        alignas(16) short q[kC][kGdpD + 8];
        alignas(16) short b_tile[64][kB + 8];
    } s_aux;
    __shared__ float s_t_diag[3][16][17];
    __shared__ float s_g[kB];
    __shared__ float s_g_exp[kB];
    __shared__ float s_gtok[kC];
    __shared__ float s_beta[kB];

    const float a_val = ssm_a[hi];  // precomputed -expf(A_log[hi])
    const float dt_b_val = ssm_dt_b[hi];
    const float q_scale = rsqrtf(static_cast<float>(kGdpD));

    // 1. Cumulative log-decay G[p] and beta[p].
    if (tid == 0) {
        float acc_g = 0.0f;
        for (int lt = 0; lt < c_len; ++lt) {
            float g = softplus_f(alpha_proj[static_cast<std::size_t>(t0 + lt) * n_heads + hi] +
                                 dt_b_val) *
                      a_val;
            if (decay_min < 0.0f) {
                g = fminf(fmaxf(g, decay_min), 0.0f);
            }
            acc_g += g;
            s_gtok[lt] = acc_g;
            s_g[3 * lt + 0] = acc_g;
            s_g[3 * lt + 1] = acc_g;
            s_g[3 * lt + 2] = acc_g;
        }
        for (int p = b_len; p < kB; ++p) {
            s_g[p] = acc_g;
        }
        *gend_out = acc_g;
    }
    if (tid < kB) {
        if (tid < b_len) {
            const int lt = tid / 3;
            const int step = tid % 3;
            const float beta_raw =
                beta_proj[static_cast<std::size_t>(t0 + lt) * (n_heads * 3) + hi * 3 + step];
            s_beta[tid] = 1.0f / (1.0f + __expf(-beta_raw));
        } else {
            s_beta[tid] = 0.0f;
        }
    }
    __syncthreads();

    const float g_end = s_gtok[c_len - 1];
    if (tid < kB) {
        s_g_exp[tid] = (tid < b_len) ? __expf(g_end - s_g[tid]) : 0.0f;
    }

    // 2. Load & L2-normalize all keys into s_k[p][d] (BF16) and queries into s_aux.q[lt][d].
    for (int p = wave; p < kB; p += 4) {
        short* dst = &s_k[p][lane * 4];
        if (p < b_len) {
            const int lt = p / 3;
            const int step = p % 3;
            const float* mix_t = mixed_qkv + static_cast<std::size_t>(t0 + lt) * channels;
            const float4 kv = *reinterpret_cast<const float4*>(
                mix_t + q_dim + (hi * 3 + step) * kGdpD + lane * 4);
            const float sq = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
            const float inv = rsqrtf(wave32_sum(sq) + kL2Eps);
            dst[0] = static_cast<short>(float_to_bf16_rne(kv.x * inv));
            dst[1] = static_cast<short>(float_to_bf16_rne(kv.y * inv));
            dst[2] = static_cast<short>(float_to_bf16_rne(kv.z * inv));
            dst[3] = static_cast<short>(float_to_bf16_rne(kv.w * inv));
        } else {
            dst[0] = 0;
            dst[1] = 0;
            dst[2] = 0;
            dst[3] = 0;
        }
    }
    for (int lt = wave; lt < kC; lt += 4) {
        short* dst = &s_aux.q[lt][lane * 4];
        std::uint16_t* qd_row = qd_out + lt * kGdpD + lane * 4;
        if (lt < c_len) {
            const float* mix_t = mixed_qkv + static_cast<std::size_t>(t0 + lt) * channels;
            const float4 qv = *reinterpret_cast<const float4*>(mix_t + hi * kGdpD + lane * 4);
            const float sq = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
            const float scale = rsqrtf(wave32_sum(sq) + kL2Eps) * q_scale;
            const float q0 = qv.x * scale;
            const float q1 = qv.y * scale;
            const float q2 = qv.z * scale;
            const float q3 = qv.w * scale;
            dst[0] = static_cast<short>(float_to_bf16_rne(q0));
            dst[1] = static_cast<short>(float_to_bf16_rne(q1));
            dst[2] = static_cast<short>(float_to_bf16_rne(q2));
            dst[3] = static_cast<short>(float_to_bf16_rne(q3));
            const float dec = __expf(s_gtok[lt]);
            qd_row[0] = float_to_bf16_rne(dec * q0);
            qd_row[1] = float_to_bf16_rne(dec * q1);
            qd_row[2] = float_to_bf16_rne(dec * q2);
            qd_row[3] = float_to_bf16_rne(dec * q3);
        } else {
            dst[0] = 0;
            dst[1] = 0;
            dst[2] = 0;
            dst[3] = 0;
            qd_row[0] = 0;
            qd_row[1] = 0;
            qd_row[2] = 0;
            qd_row[3] = 0;
        }
    }
    __syncthreads();

    // 2b. Write K_tilde^T [128, 48] (BF16).
    for (int idx = tid; idx < kGdpD * kB; idx += 128) {
        const int d = idx / kB;
        const int p = idx % kB;
        const float kv =
            (p < b_len)
                ? (s_g_exp[p] * bf16_to_float(static_cast<std::uint16_t>(s_k[p][d])))
                : 0.0f;
        kt_out[idx] = float_to_bf16_rne(kv);
    }

    // 3. WMMA A_qk [16, 48] = Q @ K^T.
    if (wave < 3) {
        const int r_base = wave * 16;
        GdpFloatx8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
        for (int k0 = 0; k0 < kGdpD; k0 += 16) {
            const GdpBf16x16 a = load_bf16x16(&s_aux.q[l16][k0]);
            const GdpBf16x16 b = load_bf16x16(&s_k[r_base + l16][k0]);
            acc = gdp_wmma_bf16(a, b, acc);
        }
        const int r_idx = r_base + l16;
        const float gr = s_g[r_idx];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lt = 2 * i + half;
            float val = 0.0f;
            if (lt < c_len && r_idx <= 3 * lt + 2) {
                val = __expf(s_gtok[lt] - gr) * acc[i];
            }
            aqk_out[lt * kB + r_idx] = float_to_bf16_rne(val);
        }
    }

    // 4. WMMA T = K @ K^T for the 6 lower-triangular 16x16 tiles.
    constexpr int kTileP[6] = {0, 1, 2, 1, 2, 2};
    constexpr int kTileR[6] = {0, 1, 2, 0, 1, 0};
    for (int ti = wave; ti < 6; ti += 4) {
        const int pb = kTileP[ti] * 16;
        const int rb = kTileR[ti] * 16;
        GdpFloatx8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
        for (int k0 = 0; k0 < kGdpD; k0 += 16) {
            const GdpBf16x16 a = load_bf16x16(&s_k[pb + l16][k0]);
            const GdpBf16x16 b = load_bf16x16(&s_k[rb + l16][k0]);
            acc = gdp_wmma_bf16(a, b, acc);
        }
        const int r = rb + l16;
        const float gr = s_g[r];
        if (pb == rb) {
            const int blk = pb >> 4;
            const int rl = r & 15;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int pl = 2 * i + half;
                const int p = pb + pl;
                if (rl < pl) {
                    const float tv =
                        (p < b_len) ? (s_beta[p] * __expf(s_g[p] - gr) * acc[i]) : 0.0f;
                    s_t_diag[blk][rl][pl] = tv;
                    s_t_diag[blk][pl][rl] = 0.0f;
                } else if (rl == pl) {
                    s_t_diag[blk][pl][rl] = 1.0f;
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int p = pb + 2 * i + half;
                const float tv =
                    (p < b_len) ? (s_beta[p] * __expf(s_g[p] - gr) * acc[i]) : 0.0f;
                s_m[p][r] = static_cast<short>(float_to_bf16_rne(tv));
            }
        }
    }
    __syncthreads();

    // 5a. Invert diagonal 16x16 blocks L00, L11, L22 in parallel.
    // Each lane only reads its own previously written column s_t_diag[blk][r][lane] and
    // the read-only upper triangle s_t_diag[blk][r][p] (r < p), so zero intra-loop barriers are needed.
    if (wave < 3 && lane < 16) {
        for (int p = lane + 1; p < 16; ++p) {
            float acc = 0.0f;
            for (int r = lane; r < p; ++r) {
                acc = fmaf(-s_t_diag[wave][r][p], s_t_diag[wave][r][lane], acc);
            }
            s_t_diag[wave][p][lane] = acc;
        }
    }
    __syncthreads();

    for (int idx = tid; idx < kB * kB; idx += 128) {
        const int p = idx / kB;
        const int r = idx % kB;
        const int bp = p >> 4;
        const int br = r >> 4;
        if (bp == br) {
            const float mv = (r <= p) ? s_t_diag[bp][p & 15][r & 15] : 0.0f;
            const short mh = static_cast<short>(float_to_bf16_rne(mv));
            s_m[p][r] = mh;
            if (bp < 2) {
                s_aux.b_tile[bp * 16 + (r & 15)][p & 15] = mh;
            }
        } else if (br > bp) {
            s_m[p][r] = 0;
        } else if (bp == 2 && br == 1) {
            // Preserve L21 before step 5b overwrites s_m[32..47][16..31] with -M21.
            s_aux.b_tile[16 + (p & 15)][32 + (r & 15)] = s_m[p][r];
        }
    }
    __syncthreads();

    // 5b. Off-diagonal block inversion via WMMA.
    GdpFloatx8 x20 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (wave == 0) {
        const GdpBf16x16 a = load_bf16x16(&s_m[16 + l16][0]);
        const GdpBf16x16 b = load_bf16x16(&s_aux.b_tile[l16][0]);
        GdpFloatx8 x10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        x10 = gdp_wmma_bf16(a, b, x10);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_aux.b_tile[l16][16 + 2 * i + half] = static_cast<short>(float_to_bf16_rne(x10[i]));
        }
    } else if (wave == 1) {
        const GdpBf16x16 a = load_bf16x16(&s_m[32 + l16][16]);
        const GdpBf16x16 b = load_bf16x16(&s_aux.b_tile[16 + l16][0]);
        GdpFloatx8 x21 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        x21 = gdp_wmma_bf16(a, b, x21);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_aux.b_tile[16 + l16][16 + 2 * i + half] =
                static_cast<short>(float_to_bf16_rne(x21[i]));
        }
    } else if (wave == 2) {
        const GdpBf16x16 a = load_bf16x16(&s_m[32 + l16][0]);
        const GdpBf16x16 b = load_bf16x16(&s_aux.b_tile[l16][0]);
        x20 = gdp_wmma_bf16(a, b, x20);
    }
    __syncthreads();

    if (wave == 0) {
        const GdpBf16x16 a = load_bf16x16(&s_m[16 + l16][16]);
        const GdpBf16x16 b = load_bf16x16(&s_aux.b_tile[l16][16]);
        GdpFloatx8 m10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        m10 = gdp_wmma_bf16(a, b, m10);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const short v = static_cast<short>(float_to_bf16_rne(-m10[i]));
            s_m[16 + 2 * i + half][l16] = v;
            s_aux.b_tile[l16][32 + 2 * i + half] = v;
        }
    } else if (wave == 1) {
        const GdpBf16x16 a = load_bf16x16(&s_m[32 + l16][32]);
        const GdpBf16x16 b = load_bf16x16(&s_aux.b_tile[16 + l16][16]);
        GdpFloatx8 m21 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        m21 = gdp_wmma_bf16(a, b, m21);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_m[32 + 2 * i + half][16 + l16] = static_cast<short>(float_to_bf16_rne(-m21[i]));
        }
    }
    __syncthreads();

    if (wave == 2) {
        const GdpBf16x16 a = load_bf16x16(&s_aux.b_tile[16 + l16][32]);
        const GdpBf16x16 b = load_bf16x16(&s_aux.b_tile[l16][32]);
        x20 = gdp_wmma_bf16(a, b, x20);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_aux.b_tile[16 + l16][32 + 2 * i + half] =
                static_cast<short>(float_to_bf16_rne(x20[i]));
        }
    }
    __syncthreads();
    if (wave == 2) {
        const GdpBf16x16 a = load_bf16x16(&s_m[32 + l16][32]);
        const GdpBf16x16 b = load_bf16x16(&s_aux.b_tile[16 + l16][32]);
        GdpFloatx8 m20 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        m20 = gdp_wmma_bf16(a, b, m20);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_m[32 + 2 * i + half][l16] = static_cast<short>(float_to_bf16_rne(-m20[i]));
        }
    }
    __syncthreads();

    if (tid < kB) {
        s_g[tid] = (tid < b_len) ? (s_beta[tid] * __expf(s_g[tid])) : 0.0f;
    }
    __syncthreads();

    // 6. WMMA W[48, 128] = M[48, 48] @ (diag(beta * exp(G)) * K)[48, 128] (64 cols/pass, balanced 3 tiles/wave).
    for (int d0 = 0; d0 < kGdpD; d0 += 64) {
        for (int idx = tid; idx < 64 * kB; idx += 128) {
            const int dc = idx / kB;
            const int r = idx % kB;
            const float kv =
                s_g[r] * bf16_to_float(static_cast<std::uint16_t>(s_k[r][d0 + dc]));
            s_aux.b_tile[dc][r] = static_cast<short>(float_to_bf16_rne(kv));
        }
        __syncthreads();

        for (int ti = wave; ti < 12; ti += 4) {
            const int mb = (ti >> 2) * 16;
            const int nb = (ti & 3) * 16;
            GdpFloatx8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const int k_max = mb + 16;
#pragma unroll 1
            for (int k0 = 0; k0 < k_max; k0 += 16) {
                const GdpBf16x16 a = load_bf16x16(&s_m[mb + l16][k0]);
                const GdpBf16x16 b = load_bf16x16(&s_aux.b_tile[nb + l16][k0]);
                acc = gdp_wmma_bf16(a, b, acc);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int p = mb + 2 * i + half;
                w_out[p * kGdpD + d0 + nb + l16] =
                    (p < b_len) ? float_to_bf16_rne(acc[i]) : 0;
            }
        }
        __syncthreads();
    }

    // 7. WMMA U[48, 64] = M[48, 48] @ (diag(beta) * V)[48, 64] (single 64-col pass, balanced 3 tiles/wave).
    for (int idx = tid; idx < kB * (kV / 4); idx += 128) {
        const int r = idx >> 4;
        const int vc = (idx & 15) << 2;
        float4 vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (r < b_len) {
            const int lt = r / 3;
            const int step = r % 3;
            const float* mix_t = mixed_qkv + static_cast<std::size_t>(t0 + lt) * channels;
            const float beta_r = s_beta[r];
            const float4 raw = *reinterpret_cast<const float4*>(
                mix_t + q_dim + k_dim + (hi * 3 + step) * kV + vc);
            vv = make_float4(beta_r * raw.x, beta_r * raw.y, beta_r * raw.z, beta_r * raw.w);
        }
        s_aux.b_tile[vc + 0][r] = static_cast<short>(float_to_bf16_rne(vv.x));
        s_aux.b_tile[vc + 1][r] = static_cast<short>(float_to_bf16_rne(vv.y));
        s_aux.b_tile[vc + 2][r] = static_cast<short>(float_to_bf16_rne(vv.z));
        s_aux.b_tile[vc + 3][r] = static_cast<short>(float_to_bf16_rne(vv.w));
    }
    __syncthreads();

    for (int ti = wave; ti < 12; ti += 4) {
        const int mb = (ti >> 2) * 16;
        const int nb = (ti & 3) * 16;
        GdpFloatx8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const int k_max = mb + 16;
#pragma unroll 1
        for (int k0 = 0; k0 < k_max; k0 += 16) {
            const GdpBf16x16 a = load_bf16x16(&s_m[mb + l16][k0]);
            const GdpBf16x16 b = load_bf16x16(&s_aux.b_tile[nb + l16][k0]);
            acc = gdp_wmma_bf16(a, b, acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int p = mb + 2 * i + half;
            u_out[p * kV + nb + l16] = (p < b_len) ? acc[i] : 0.0f;
        }
    }
}

// Phase 2: Sequential chunk propagation across n_chunks using RDNA 3.5 BF16 WMMA.
__launch_bounds__(128, 4) __global__
    void gdp_chunk_propagate_wmma_kernel(GdpChunkScratch scratch,
                                         float* __restrict__ ssm_state,
                                         float* __restrict__ out,
                                         int n_tokens,
                                         int n_heads,
                                         int n_chunks,
                                         bool update_state) {
    constexpr int kC = GdpChunkScratch::kChunkTokens;  // 16
    constexpr int kB = GdpChunkScratch::kChunkSub;     // 48
    constexpr int kV = 64;

    const int hi = static_cast<int>(blockIdx.x);
    const int col_base = static_cast<int>(blockIdx.y) * 16;
    if (hi >= n_heads || col_base >= kV) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int half = lane >> 4;

    __shared__ alignas(16) short s_ST[16][136];
    __shared__ alignas(16) short s_DT[16][56];

    float* state_head =
        ssm_state + static_cast<std::size_t>(hi) * kGdpD * static_cast<std::size_t>(kV);

    GdpFloatx8 s_acc[2];
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        const int d = wave * 32 + tile * 16 + l16;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int v_col = 2 * r + half;
            s_acc[tile][r] = state_head[static_cast<std::size_t>(d) * kV + col_base + v_col];
        }
    }

    const std::size_t head_chunk_base =
        static_cast<std::size_t>(hi) * static_cast<std::size_t>(n_chunks);

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int t0 = ci * kC;
        const int c_len = min(kC, n_tokens - t0);
        const int b_len = 3 * c_len;
        const std::size_t chunk_id = head_chunk_base + static_cast<std::size_t>(ci);

        const float* u_ptr = scratch.u + chunk_id * (kB * kV);
        const short* w_ptr = reinterpret_cast<const short*>(scratch.w + chunk_id * (kB * kGdpD));
        const short* kt_ptr = reinterpret_cast<const short*>(scratch.k_t + chunk_id * (kGdpD * kB));
        const short* qd_ptr = reinterpret_cast<const short*>(scratch.q_d + chunk_id * (kC * kGdpD));
        const short* aqk_ptr = reinterpret_cast<const short*>(scratch.a_qk + chunk_id * (kC * kB));
        const float decay_chunk = __expf(scratch.g_end[chunk_id]);

#pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
            const int d = wave * 32 + tile * 16 + l16;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int v_col = 2 * r + half;
                s_ST[v_col][d] = static_cast<short>(float_to_bf16_rne(s_acc[tile][r]));
            }
        }
        __syncthreads();

        GdpFloatx8 prod = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const short* a_row =
            (wave < 3) ? (w_ptr + (wave * 16 + l16) * kGdpD) : (qd_ptr + l16 * kGdpD);
#pragma unroll 1
        for (int k0 = 0; k0 < kGdpD; k0 += 16) {
            const GdpBf16x16 a_frag = load_bf16x16(a_row + k0);
            const GdpBf16x16 b_frag = load_bf16x16(&s_ST[l16][k0]);
            prod = gdp_wmma_bf16(a_frag, b_frag, prod);
        }

        if (wave < 3) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int p = wave * 16 + 2 * r + half;
                const float delta =
                    (p < b_len) ? (u_ptr[p * kV + col_base + l16] - prod[r]) : 0.0f;
                s_DT[l16][p] = static_cast<short>(float_to_bf16_rne(delta));
            }
        }
        __syncthreads();

        if (wave == 3) {
            const short* aqk_row = aqk_ptr + l16 * kB;
#pragma unroll 1
            for (int p0 = 0; p0 < kB; p0 += 16) {
                const GdpBf16x16 a_frag = load_bf16x16(aqk_row + p0);
                const GdpBf16x16 b_frag = load_bf16x16(&s_DT[l16][p0]);
                prod = gdp_wmma_bf16(a_frag, b_frag, prod);
            }
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int lt = 2 * r + half;
                if (lt < c_len) {
                    out[static_cast<std::size_t>(t0 + lt) * (n_heads * kV) + hi * kV +
                        col_base + l16] = prod[r];
                }
            }
        }

#pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                s_acc[tile][r] *= decay_chunk;
            }
        }
        const short* kt_row0 = kt_ptr + (wave * 32 + l16) * kB;
        const short* kt_row1 = kt_ptr + (wave * 32 + 16 + l16) * kB;
#pragma unroll 1
        for (int p0 = 0; p0 < kB; p0 += 16) {
            const GdpBf16x16 a_frag = load_bf16x16(&s_DT[l16][p0]);
            const GdpBf16x16 b0 = load_bf16x16(kt_row0 + p0);
            const GdpBf16x16 b1 = load_bf16x16(kt_row1 + p0);
            s_acc[0] = gdp_wmma_bf16(a_frag, b0, s_acc[0]);
            s_acc[1] = gdp_wmma_bf16(a_frag, b1, s_acc[1]);
        }
    }

    if (update_state) {
#pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
            const int d = wave * 32 + tile * 16 + l16;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int v_col = 2 * r + half;
                state_head[static_cast<std::size_t>(d) * kV + col_base + v_col] = s_acc[tile][r];
            }
        }
    }
}

// Fast 1-wave-per-head path for v_head_dim == 64 (0 LDS, 0 barriers, coalesced 32-lane loads).
// Mirrors the gated-rmsnorm input prologue in kernels/trellis/src/gemv_fused.hip (64-column heads):
// sums lo=0..31 and hi=32..63 via separate wave32_sum partials to stay bit-identical.
__launch_bounds__(128) __global__
    void gdp_gate_rmsnorm_64_kernel(float* __restrict__ out,
                                    const float* __restrict__ gate,
                                    const float* __restrict__ ssm_norm,
                                    int n_tokens,
                                    int n_heads,
                                    float eps) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const std::size_t ht =
        static_cast<std::size_t>(blockIdx.x) * 4u + static_cast<std::size_t>(wave);
    const std::size_t total =
        static_cast<std::size_t>(n_tokens) * static_cast<std::size_t>(n_heads);
    if (ht >= total) return;

    const int hi = static_cast<int>(ht % static_cast<std::size_t>(n_heads));
    const std::size_t base = ht * 64u;
    const int norm_base = hi * 64;

    const float v0 = out[base + lane] * silu_f(gate[base + lane]);
    const float v1 = out[base + lane + 32] * silu_f(gate[base + lane + 32]);
    const float s0 = wave32_sum(v0 * v0);
    const float s1 = wave32_sum(v1 * v1);
    const float inv_rms = rsqrtf((s0 + s1) / 64.0f + eps);
    out[base + lane] = v0 * inv_rms * ssm_norm[norm_base + lane];
    out[base + lane + 32] = v1 * inv_rms * ssm_norm[norm_base + lane + 32];
}

// Fused gate + per-head RMSNorm(64) + o_proj suh + Hadamard128 -> FP16.
// One wave handles one 128-column block (two adjacent 64-column heads); matches gemv_fused.hip
// kGateRmsNorm64 + strix_trellis input_transform bit-identically.
template <typename GateT>
__launch_bounds__(128) __global__
    void gdp_gate_rmsnorm_64_pretransform_kernel(const float* __restrict__ out,
                                                 const GateT* __restrict__ gate,
                                                 const float* __restrict__ ssm_norm,
                                                 const std::uint16_t* __restrict__ o_proj_suh,
                                                 _Float16* __restrict__ out_f16,
                                                 int n_tokens,
                                                 int dim,
                                                 float eps) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int groups_per_row = dim >> 7;
    const std::size_t wg =
        static_cast<std::size_t>(blockIdx.x) * 4u + static_cast<std::size_t>(wave);
    const std::size_t total =
        static_cast<std::size_t>(n_tokens) * static_cast<std::size_t>(groups_per_row);
    if (wg >= total) return;

    const int row = static_cast<int>(wg / static_cast<std::size_t>(groups_per_row));
    const int grp = static_cast<int>(wg % static_cast<std::size_t>(groups_per_row));
    const int col_base = grp * 128;
    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(dim);

    float xin[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = col_base + lane + 32 * j;
        const float g = load_gdp_in(gate + row_off + col);
        xin[j] = out[row_off + col] * silu_f(g);
    }
    const float s0 = wave32_sum(xin[0] * xin[0]);
    const float s1 = wave32_sum(xin[1] * xin[1]);
    const float s2 = wave32_sum(xin[2] * xin[2]);
    const float s3 = wave32_sum(xin[3] * xin[3]);
    const float inv_lo = rsqrtf((s0 + s1) / 64.0f + eps);
    const float inv_hi = rsqrtf((s2 + s3) / 64.0f + eps);

    float values[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = col_base + lane + 32 * j;
        const float normed = xin[j] * (j < 2 ? inv_lo : inv_hi) * ssm_norm[col];
        const float scaled = strix_trellis::materialize_fp32(
            normed * __half2float(__ushort_as_half(o_proj_suh[col])));
        values[j] = float(_Float16(scaled));
    }
    strix_trellis::hadamard128(values);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        out_f16[row_off + col_base + lane + 32 * j] = _Float16(values[j]);
    }
}

// ---------------- GDP Output Gate (SiLU) + Per-Head RMSNorm * ssm_norm ----------------
// Mirrored by the gated-rmsnorm input prologue in kernels/trellis/src/gemv_fused.hip (64-column heads):
// keep both bit-identical.
__global__ void gdp_gate_rmsnorm_kernel(float* __restrict__ out,
                                        const float* __restrict__ gate,
                                        const float* __restrict__ ssm_norm,
                                        int n_tokens,
                                        int n_heads,
                                        int v_head_dim,
                                        float eps) {
    const int hi = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (hi >= n_heads || t >= n_tokens) return;

    const int j = static_cast<int>(threadIdx.x);
    const std::size_t off =
        static_cast<std::size_t>(t) * (n_heads * v_head_dim) + hi * v_head_dim + j;

    float val = 0.0f;
    if (j < v_head_dim) {
        val = out[off] * silu_f(gate[off]);
    }

    __shared__ float s_wave[2];
    const float wsum = wave32_sum(val * val);
    if ((j & 31) == 0) s_wave[j >> 5] = wsum;
    __syncthreads();

    const float inv_rms = rsqrtf((s_wave[0] + s_wave[1]) / static_cast<float>(v_head_dim) + eps);
    if (j < v_head_dim) {
        out[off] = val * inv_rms * ssm_norm[hi * v_head_dim + j];
    }
}

template <typename InT>
bool launch_gdp_conv1d_silu_impl(const InT* q_in,
                                 const InT* k_in,
                                 const InT* v_in,
                                 const float* conv_w,
                                 float* conv_state,
                                 float* mixed_out,
                                 int n_tokens,
                                 int q_dim,
                                 int k_dim,
                                 int v_dim,
                                 int conv_k,
                                 bool update_state,
                                 hipStream_t stream,
                                 float* step_conv_out,
                                 float* step_mixed_out,
                                 float* const* conv_state_base,
                                 std::size_t conv_state_offset) {
    if (n_tokens <= 0) return true;
    if (conv_k != 4 || (conv_state == nullptr && conv_state_base == nullptr)) return false;
    const int channels = q_dim + k_dim + v_dim;
    const int blocks = (channels + 255) / 256;
    if (n_tokens >= kConvPrefillTileT && conv_state_base == nullptr &&
        step_conv_out == nullptr && step_mixed_out == nullptr) {
        const int blocks_y = (n_tokens + kConvPrefillTileT - 1) / kConvPrefillTileT;
        hipLaunchKernelGGL((gdp_conv1d_silu_prefill_kernel<InT>),
                           dim3(blocks, blocks_y),
                           dim3(256),
                           0,
                           stream,
                           q_in,
                           k_in,
                           v_in,
                           conv_w,
                           conv_state,
                           mixed_out,
                           n_tokens,
                           q_dim,
                           k_dim,
                           v_dim,
                           conv_k);
        if (hipGetLastError() != hipSuccess) return false;
        if (update_state) {
            hipLaunchKernelGGL((gdp_conv1d_update_state_kernel<InT>),
                               dim3(blocks),
                               dim3(256),
                               0,
                               stream,
                               q_in,
                               k_in,
                               v_in,
                               conv_state,
                               n_tokens,
                               q_dim,
                               k_dim,
                               v_dim);
        }
        return hipGetLastError() == hipSuccess;
    }
    hipLaunchKernelGGL((gdp_conv1d_silu_kernel<InT>),
                       dim3(blocks),
                       dim3(256),
                       0,
                       stream,
                       q_in,
                       k_in,
                       v_in,
                       conv_w,
                       conv_state,
                       mixed_out,
                       n_tokens,
                       q_dim,
                       k_dim,
                       v_dim,
                       conv_k,
                       update_state,
                       step_conv_out,
                       step_mixed_out,
                       conv_state_base,
                       conv_state_offset);
    return hipGetLastError() == hipSuccess;
}

}  // namespace

bool launch_set_ptr(float** dst, float* val, hipStream_t stream) {
    if (!dst) return false;
    if (val != nullptr && (reinterpret_cast<std::uintptr_t>(val) & 15u) != 0u) return false;
    hipLaunchKernelGGL(set_ptr_kernel, dim3(1), dim3(32), 0, stream, dst, val);
    return hipGetLastError() == hipSuccess;
}

bool launch_gdp_conv1d_silu(const float* q_in,
                            const float* k_in,
                            const float* v_in,
                            const float* conv_w,
                            float* conv_state,
                            float* mixed_out,
                            int n_tokens,
                            int q_dim,
                            int k_dim,
                            int v_dim,
                            int conv_k,
                            bool update_state,
                            hipStream_t stream,
                            float* step_conv_out,
                            float* step_mixed_out,
                            float* const* conv_state_base,
                            std::size_t conv_state_offset) {
    return launch_gdp_conv1d_silu_impl<float>(q_in, k_in, v_in, conv_w, conv_state, mixed_out,
                                              n_tokens, q_dim, k_dim, v_dim, conv_k, update_state,
                                              stream, step_conv_out, step_mixed_out,
                                              conv_state_base, conv_state_offset);
}

bool launch_gdp_conv1d_silu_bf16(const std::uint16_t* q_in,
                                 const std::uint16_t* k_in,
                                 const std::uint16_t* v_in,
                                 const float* conv_w,
                                 float* conv_state,
                                 float* mixed_out,
                                 int n_tokens,
                                 int q_dim,
                                 int k_dim,
                                 int v_dim,
                                 int conv_k,
                                 bool update_state,
                                 hipStream_t stream) {
    return launch_gdp_conv1d_silu_impl<std::uint16_t>(q_in, k_in, v_in, conv_w, conv_state,
                                                      mixed_out, n_tokens, q_dim, k_dim, v_dim,
                                                      conv_k, update_state, stream, nullptr,
                                                      nullptr, nullptr, 0);
}

bool launch_gdp_recurrence(const float* mixed_qkv,
                           const float* alpha_proj,
                           const float* beta_proj,
                           const float* ssm_a,
                           const float* ssm_dt_b,
                           float* ssm_state,
                           float* out,
                           int n_tokens,
                           int n_heads,
                           int d_state,
                           int v_head_dim,
                           int n_householder,
                           float decay_min,
                           bool update_state,
                           hipStream_t stream,
                           float* step_ssm_out,
                           const GdpChunkScratch* chunk_scratch,
                           bool snapshot_first_only,
                           float* step_alpha_out,
                           float* step_beta_out,
                           float* const* ssm_state_base,
                           std::size_t ssm_state_offset) {
    if (n_tokens <= 0) return true;
    if (d_state != kGdpD || (v_head_dim % kGdpColChunk) != 0 ||
        (ssm_state == nullptr && ssm_state_base == nullptr)) {
        return false;
    }
    const bool qkv_aligned = (reinterpret_cast<std::uintptr_t>(mixed_qkv) & 15u) == 0u;
    if (ssm_state_base == nullptr && chunk_scratch != nullptr && chunk_scratch->u != nullptr &&
        n_tokens >= GdpChunkScratch::kChunkTokens && step_ssm_out == nullptr &&
        step_alpha_out == nullptr && step_beta_out == nullptr &&
        n_householder == 3 && v_head_dim == 64 && qkv_aligned && is_rdna3_gdp_device()) {
        const int n_chunks =
            (n_tokens + GdpChunkScratch::kChunkTokens - 1) / GdpChunkScratch::kChunkTokens;
        if (n_chunks <= chunk_scratch->max_chunks) {
            hipLaunchKernelGGL(gdp_chunk_prepare_kernel,
                               dim3(n_heads, n_chunks),
                               dim3(128),
                               0,
                               stream,
                               mixed_qkv,
                               alpha_proj,
                               beta_proj,
                               ssm_a,
                               ssm_dt_b,
                               *chunk_scratch,
                               n_tokens,
                               n_heads,
                               n_chunks,
                               decay_min);
            if (hipGetLastError() != hipSuccess) return false;
            hipLaunchKernelGGL(gdp_chunk_propagate_wmma_kernel,
                               dim3(n_heads, 4),
                               dim3(128),
                               0,
                               stream,
                               *chunk_scratch,
                               ssm_state,
                               out,
                               n_tokens,
                               n_heads,
                               n_chunks,
                               update_state);
            return hipGetLastError() == hipSuccess;
        }
    }
    const dim3 grid(n_heads, v_head_dim / kGdpColChunk);
    const bool state_aligned = (ssm_state_base != nullptr)
        ? ((ssm_state_offset & 3u) == 0u)
        : ((reinterpret_cast<std::uintptr_t>(ssm_state) & 15u) == 0u);
    const bool vec4_ok =
        state_aligned &&
        (step_ssm_out == nullptr ||
         (reinterpret_cast<std::uintptr_t>(step_ssm_out) & 15u) == 0u);
    auto dispatch_rec = [&](auto vec4_tag) {
        constexpr bool kVec4 = decltype(vec4_tag)::value;
        if (n_householder == 3) {
            hipLaunchKernelGGL((gdp_recurrence_kernel<kVec4, 3>),
                               grid, dim3(128), 0, stream,
                               mixed_qkv, alpha_proj, beta_proj, ssm_a, ssm_dt_b,
                               ssm_state, out, n_tokens, n_heads, v_head_dim,
                               n_householder, decay_min, update_state, step_ssm_out,
                               snapshot_first_only, step_alpha_out, step_beta_out,
                               ssm_state_base, ssm_state_offset);
        } else if (n_householder == 2) {
            hipLaunchKernelGGL((gdp_recurrence_kernel<kVec4, 2>),
                               grid, dim3(128), 0, stream,
                               mixed_qkv, alpha_proj, beta_proj, ssm_a, ssm_dt_b,
                               ssm_state, out, n_tokens, n_heads, v_head_dim,
                               n_householder, decay_min, update_state, step_ssm_out,
                               snapshot_first_only, step_alpha_out, step_beta_out,
                               ssm_state_base, ssm_state_offset);
        } else {
            hipLaunchKernelGGL((gdp_recurrence_kernel<kVec4, 0>),
                               grid, dim3(128), 0, stream,
                               mixed_qkv, alpha_proj, beta_proj, ssm_a, ssm_dt_b,
                               ssm_state, out, n_tokens, n_heads, v_head_dim,
                               n_householder, decay_min, update_state, step_ssm_out,
                               snapshot_first_only, step_alpha_out, step_beta_out,
                               ssm_state_base, ssm_state_offset);
        }
    };
    if (vec4_ok) {
        dispatch_rec(std::true_type{});
    } else {
        dispatch_rec(std::false_type{});
    }
    return hipGetLastError() == hipSuccess;
}

bool launch_gdp_gate_rmsnorm(float* out,
                             const float* gate,
                             const float* ssm_norm,
                             int n_tokens,
                             int n_heads,
                             int v_head_dim,
                             float eps,
                             hipStream_t stream) {
    if (n_tokens <= 0) return true;
    if (v_head_dim > 64) return false;
    if (v_head_dim == 64) {
        const std::size_t total =
            static_cast<std::size_t>(n_tokens) * static_cast<std::size_t>(n_heads);
        const std::size_t blocks = (total + 3u) / 4u;
        if (blocks <= 2147483647u) {
            hipLaunchKernelGGL(gdp_gate_rmsnorm_64_kernel,
                               dim3(static_cast<unsigned int>(blocks)),
                               dim3(128),
                               0,
                               stream,
                               out,
                               gate,
                               ssm_norm,
                               n_tokens,
                               n_heads,
                               eps);
            return hipGetLastError() == hipSuccess;
        }
    }
    hipLaunchKernelGGL(gdp_gate_rmsnorm_kernel,
                       dim3(n_heads, n_tokens),
                       dim3(64),
                       0,
                       stream,
                       out,
                       gate,
                       ssm_norm,
                       n_tokens,
                       n_heads,
                       v_head_dim,
                       eps);
    return hipGetLastError() == hipSuccess;
}

bool launch_gdp_gate_rmsnorm_pretransform(const float* out,
                                          const void* gate,
                                          bool gate_bf16,
                                          const float* ssm_norm,
                                          const std::uint16_t* o_proj_suh,
                                          void* out_f16,
                                          int n_tokens,
                                          int n_heads,
                                          int v_head_dim,
                                          float eps,
                                          hipStream_t stream) {
    if (n_tokens <= 0) return true;
    if (!out || !gate || !ssm_norm || !o_proj_suh || !out_f16) return false;
    if (v_head_dim != 64 || n_heads <= 0 || (n_heads & 1) != 0) return false;
    if ((reinterpret_cast<std::uintptr_t>(out_f16) & 15u) != 0u) return false;
    const int dim = n_heads * 64;
    const std::size_t total_groups =
        static_cast<std::size_t>(n_tokens) * static_cast<std::size_t>(dim >> 7);
    const std::size_t blocks = (total_groups + 3u) / 4u;
    if (blocks > 2147483647u) return false;
    if (gate_bf16) {
        hipLaunchKernelGGL((gdp_gate_rmsnorm_64_pretransform_kernel<std::uint16_t>),
                           dim3(static_cast<unsigned int>(blocks)),
                           dim3(128),
                           0,
                           stream,
                           out,
                           static_cast<const std::uint16_t*>(gate),
                           ssm_norm,
                           o_proj_suh,
                           static_cast<_Float16*>(out_f16),
                           n_tokens,
                           dim,
                           eps);
    } else {
        hipLaunchKernelGGL((gdp_gate_rmsnorm_64_pretransform_kernel<float>),
                           dim3(static_cast<unsigned int>(blocks)),
                           dim3(128),
                           0,
                           stream,
                           out,
                           static_cast<const float*>(gate),
                           ssm_norm,
                           o_proj_suh,
                           static_cast<_Float16*>(out_f16),
                           n_tokens,
                           dim,
                           eps);
    }
    return hipGetLastError() == hipSuccess;
}

}  // namespace spule::kernels
