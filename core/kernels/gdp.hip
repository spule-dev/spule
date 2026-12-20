// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0
//
// Ported and adapted from nemochonk-gufo-extension (MIT License,
// Copyright (c) 2026 NemoChonk Gufo Extension Contributors).

#include "kernels/gdp.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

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

// ---------------- GDP Conv1d (kernel=4) + SiLU ----------------
__global__ void gdp_conv1d_silu_kernel(const float* __restrict__ q_in,
                                       const float* __restrict__ k_in,
                                       const float* __restrict__ v_in,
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
                                       float* __restrict__ step_mixed_out) {
    const int channels = q_dim + k_dim + v_dim;
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= channels) return;

    const float* src_base = nullptr;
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

    float h0 = conv_state[0 * static_cast<std::size_t>(channels) + c];
    float h1 = conv_state[1 * static_cast<std::size_t>(channels) + c];
    float h2 = conv_state[2 * static_cast<std::size_t>(channels) + c];

    for (int t = 0; t < n_tokens; ++t) {
        const float x = src_base[static_cast<std::size_t>(t) * src_stride + src_col];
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
        conv_state[0 * static_cast<std::size_t>(channels) + c] = h0;
        conv_state[1 * static_cast<std::size_t>(channels) + c] = h1;
        conv_state[2 * static_cast<std::size_t>(channels) + c] = h2;
    }
}

// ---------------- GDP Register-Resident Householder Recurrence ----------------
// Uses HF [H, P, D] axis order for k, v, and beta.
constexpr int kGdpD = 128;
constexpr int kGdpColChunk = 8;

template <bool Vec4>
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
                               float* __restrict__ step_beta_out) {
    const int hi = static_cast<int>(blockIdx.x);
    const int col_base = static_cast<int>(blockIdx.y) * kGdpColChunk;
    if (hi >= n_heads || col_base >= v_head_dim) return;

    const int tid = static_cast<int>(threadIdx.x);  // 0..127 = row i of d_state
    const int wave = tid >> 5;                      // 0..3
    const int lane = tid & 31;                      // 0..31

    const int q_dim = n_heads * kGdpD;
    const int k_dim = n_heads * n_householder * kGdpD;
    const int v_dim = n_heads * n_householder * v_head_dim;
    const int channels = q_dim + k_dim + v_dim;

    float s_row[kGdpColChunk];
    float* state_head =
        ssm_state + static_cast<std::size_t>(hi) * kGdpD * static_cast<std::size_t>(v_head_dim);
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

    __shared__ float s_norm_red[2][3][4];
    __shared__ float s_v[2][2][kGdpColChunk];
    __shared__ float s_wave_red[2][4][kGdpColChunk + 1];
    __shared__ float s_q_red[2][4][kGdpColChunk + 1];

    const float a_val = ssm_a[hi];  // precomputed -expf(A_log[hi])
    const float dt_b_val = ssm_dt_b[hi];
    const float q_scale = rsqrtf(static_cast<float>(kGdpD));
    constexpr float kL2Eps = 1e-6f;

    if (n_householder == 2 && n_tokens > 0) {
        struct TokStage {
            float k0_raw, k1_raw, q_raw;
            float decay, beta0, beta1;
        };
        auto stage_tok = [&](int t) -> TokStage {
            const int tb = t & 1;
            const float* mix_t = mixed_qkv + static_cast<std::size_t>(t) * channels;
            const float alpha_raw = alpha_proj[static_cast<std::size_t>(t) * n_heads + hi];
            const std::size_t beta_base =
                static_cast<std::size_t>(t) * (n_heads * 2) + static_cast<std::size_t>(hi) * 2;
            const float beta0_raw = beta_proj[beta_base + 0];
            const float beta1_raw = beta_proj[beta_base + 1];

            if (step_alpha_out != nullptr && blockIdx.y == 0 && tid == 0 && t >= 1 && t + 1 < n_tokens) {
                step_alpha_out[static_cast<std::size_t>(t - 1) * n_heads + hi] = alpha_raw;
            }
            if (step_beta_out != nullptr && blockIdx.y == 0 && t >= 1 && t + 1 < n_tokens) {
                if (tid == 0) {
                    step_beta_out[static_cast<std::size_t>(t - 1) * (n_heads * 2) + hi * 2 + 0] = beta0_raw;
                } else if (tid == 1) {
                    step_beta_out[static_cast<std::size_t>(t - 1) * (n_heads * 2) + hi * 2 + 1] = beta1_raw;
                }
            }

            const float k0_raw = mix_t[q_dim + (hi * 2 + 0) * kGdpD + tid];
            const float k1_raw = mix_t[q_dim + (hi * 2 + 1) * kGdpD + tid];
            const float q_raw = mix_t[hi * kGdpD + tid];
            if (tid < kGdpColChunk) {
                s_v[tb][0][tid] = mix_t[q_dim + k_dim + (hi * 2 + 0) * v_head_dim + col_base + tid];
                s_v[tb][1][tid] = mix_t[q_dim + k_dim + (hi * 2 + 1) * v_head_dim + col_base + tid];
            }

            const float wk0 = wave32_sum(k0_raw * k0_raw);
            const float wk1 = wave32_sum(k1_raw * k1_raw);
            const float wq = wave32_sum(q_raw * q_raw);
            if (lane == 0) {
                s_norm_red[tb][0][wave] = wk0;
                s_norm_red[tb][1][wave] = wk1;
                s_norm_red[tb][2][wave] = wq;
            }

            float g = softplus_f(alpha_raw + dt_b_val) * a_val;
            if (decay_min < 0.0f) {
                g = fminf(fmaxf(g, decay_min), 0.0f);
            }
            TokStage st;
            st.k0_raw = k0_raw;
            st.k1_raw = k1_raw;
            st.q_raw = q_raw;
            st.decay = __expf(g);
            st.beta0 = 1.0f / (1.0f + __expf(-beta0_raw));
            st.beta1 = 1.0f / (1.0f + __expf(-beta1_raw));
            return st;
        };

        TokStage cur = stage_tok(0);
        __syncthreads();
        for (int t = 0; t < n_tokens; ++t) {
            const int tb = t & 1;
            const float k0_inv = rsqrtf(
                (s_norm_red[tb][0][0] + s_norm_red[tb][0][1] +
                 s_norm_red[tb][0][2] + s_norm_red[tb][0][3]) + kL2Eps);
            const float k1_inv = rsqrtf(
                (s_norm_red[tb][1][0] + s_norm_red[tb][1][1] +
                 s_norm_red[tb][1][2] + s_norm_red[tb][1][3]) + kL2Eps);
            const float q_inv = rsqrtf(
                (s_norm_red[tb][2][0] + s_norm_red[tb][2][1] +
                 s_norm_red[tb][2][2] + s_norm_red[tb][2][3]) + kL2Eps);
            const float k0_val = cur.k0_raw * k0_inv;
            const float k1_val = cur.k1_raw * k1_inv;
            const float q_val = cur.q_raw * q_inv * q_scale;

            // Decay + Householder step 0 dot reduction
#pragma unroll
            for (int j = 0; j < kGdpColChunk; ++j) {
                s_row[j] *= cur.decay;
                const float part = wave32_sum(s_row[j] * k0_val);
                if (lane == 0) s_wave_red[0][wave][j] = part;
            }
            __syncthreads();

            // Householder step 0 rank-1 update + step 1 dot reduction (eliminates s_delta barrier)
#pragma unroll
            for (int j = 0; j < kGdpColChunk; ++j) {
                const float v_pred = s_wave_red[0][0][j] + s_wave_red[0][1][j] +
                                     s_wave_red[0][2][j] + s_wave_red[0][3][j];
                const float delta = cur.beta0 * (s_v[tb][0][j] - v_pred);
                s_row[j] = fmaf(k0_val, delta, s_row[j]);
                const float part = wave32_sum(s_row[j] * k1_val);
                if (lane == 0) s_wave_red[1][wave][j] = part;
            }
            __syncthreads();

            // Householder step 1 rank-1 update + q readout reduction
#pragma unroll
            for (int j = 0; j < kGdpColChunk; ++j) {
                const float v_pred = s_wave_red[1][0][j] + s_wave_red[1][1][j] +
                                     s_wave_red[1][2][j] + s_wave_red[1][3][j];
                const float delta = cur.beta1 * (s_v[tb][1][j] - v_pred);
                s_row[j] = fmaf(k1_val, delta, s_row[j]);
                const float qpart = wave32_sum(s_row[j] * q_val);
                if (lane == 0) s_q_red[tb][wave][j] = qpart;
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

            if (t + 1 < n_tokens) {
                cur = stage_tok(t + 1);
            }
            __syncthreads();

            if (tid < kGdpColChunk) {
                const float o_val = s_q_red[tb][0][tid] + s_q_red[tb][1][tid] +
                                    s_q_red[tb][2][tid] + s_q_red[tb][3][tid];
                out[static_cast<std::size_t>(t) * (n_heads * v_head_dim) + hi * v_head_dim +
                    col_base + tid] = o_val;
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
                    if (lane == 0) s_wave_red[0][wave][j] = part;
                }
                __syncthreads();

                if (tid < kGdpColChunk) {
                    const float v_pred = s_wave_red[0][0][tid] + s_wave_red[0][1][tid] +
                                         s_wave_red[0][2][tid] + s_wave_red[0][3][tid];
                    const float v_val =
                        mix_t[q_dim + k_dim + (hi * n_householder + step) * v_head_dim + col_base + tid];
                    s_v[0][0][tid] = beta * (v_val - v_pred);
                }
                __syncthreads();

#pragma unroll
                for (int j = 0; j < kGdpColChunk; ++j) {
                    s_row[j] = fmaf(k_val, s_v[0][0][j], s_row[j]);
                }
            }

            const float q_raw = mix_t[hi * kGdpD + tid];
            const float q_val = q_raw * block_l2_inv(q_raw) * q_scale;

#pragma unroll
            for (int j = 0; j < kGdpColChunk; ++j) {
                const float part = wave32_sum(s_row[j] * q_val);
                if (lane == 0) s_wave_red[0][wave][j] = part;
            }
            __syncthreads();

            if (tid < kGdpColChunk) {
                const float o_val = s_wave_red[0][0][tid] + s_wave_red[0][1][tid] +
                                    s_wave_red[0][2][tid] + s_wave_red[0][3][tid];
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

    // Total LDS = 32,640 B (< 32 KiB -> 2 WGs/CU on gfx1151).
    __shared__ alignas(16) short s_k[kB][kGdpD + 8];
    __shared__ float s_t[kB][kB + 1];
    __shared__ alignas(16) short s_m[kB][kB + 8];
    __shared__ union {
        alignas(16) short q[kC][kGdpD + 8];
        alignas(16) short b_tile[32][kB + 8];
    } s_aux;
    __shared__ float s_g[kB];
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
                ? (__expf(g_end - s_g[p]) * bf16_to_float(static_cast<std::uint16_t>(s_k[p][d])))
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
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int p = pb + 2 * i + half;
                if (r < p) {
                    const float tv =
                        (p < b_len) ? (s_beta[p] * __expf(s_g[p] - gr) * acc[i]) : 0.0f;
                    s_t[r][p] = tv;
                    s_t[p][r] = 0.0f;
                } else if (r == p) {
                    s_t[p][r] = 1.0f;
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int p = pb + 2 * i + half;
                const float tv =
                    (p < b_len) ? (s_beta[p] * __expf(s_g[p] - gr) * acc[i]) : 0.0f;
                s_t[p][r] = tv;
                s_m[p][r] = static_cast<short>(float_to_bf16_rne(tv));
            }
        }
    }
    __syncthreads();

    // 5a. Invert diagonal 16x16 blocks L00, L11, L22 in parallel.
    for (int p = 1; p < 16; ++p) {
        if (wave < 3 && lane < p) {
            const int base = wave * 16;
            float acc = 0.0f;
            for (int r = lane; r < p; ++r) {
                acc = fmaf(-s_t[base + r][base + p], s_t[base + r][base + lane], acc);
            }
            s_t[base + p][base + lane] = acc;
        }
        __syncthreads();
    }

    for (int idx = tid; idx < kB * kB; idx += 128) {
        const int p = idx / kB;
        const int r = idx % kB;
        const int bp = p >> 4;
        const int br = r >> 4;
        if (bp == br) {
            const float mv = (r <= p) ? s_t[p][r] : 0.0f;
            const short mh = static_cast<short>(float_to_bf16_rne(mv));
            s_m[p][r] = mh;
            if (bp < 2) {
                s_aux.b_tile[bp * 16 + (r & 15)][p & 15] = mh;
            }
        } else if (br > bp) {
            s_m[p][r] = 0;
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
        for (int i = 0; i < 8; ++i) {
            s_aux.b_tile[16 + 2 * i + half][32 + l16] =
                static_cast<short>(float_to_bf16_rne(s_t[32 + 2 * i + half][16 + l16]));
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

    // 6. WMMA W[48, 128] = M[48, 48] @ (diag(beta * exp(G)) * K)[48, 128].
    for (int d0 = 0; d0 < kGdpD; d0 += 32) {
        for (int idx = tid; idx < 32 * kB; idx += 128) {
            const int dc = idx / kB;
            const int r = idx % kB;
            const float kv =
                s_g[r] * bf16_to_float(static_cast<std::uint16_t>(s_k[r][d0 + dc]));
            s_aux.b_tile[dc][r] = static_cast<short>(float_to_bf16_rne(kv));
        }
        __syncthreads();

        for (int ti = wave; ti < 6; ti += 4) {
            const int mb = (ti >> 1) * 16;
            const int nb = (ti & 1) * 16;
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

    // 7. WMMA U[48, 64] = M[48, 48] @ (diag(beta) * V)[48, 64] (HF [H, P, Dv] layout).
    for (int v0 = 0; v0 < kV; v0 += 32) {
        for (int idx = tid; idx < 32 * kB; idx += 128) {
            const int vc = idx / kB;
            const int r = idx % kB;
            float vv = 0.0f;
            if (r < b_len) {
                const int lt = r / 3;
                const int step = r % 3;
                const float* mix_t = mixed_qkv + static_cast<std::size_t>(t0 + lt) * channels;
                vv = s_beta[r] * mix_t[q_dim + k_dim + (hi * 3 + step) * kV + v0 + vc];
            }
            s_aux.b_tile[vc][r] = static_cast<short>(float_to_bf16_rne(vv));
        }
        __syncthreads();

        for (int ti = wave; ti < 6; ti += 4) {
            const int mb = (ti >> 1) * 16;
            const int nb = (ti & 1) * 16;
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
                u_out[p * kV + v0 + nb + l16] = (p < b_len) ? acc[i] : 0.0f;
            }
        }
        __syncthreads();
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

}  // namespace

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
                            float* step_mixed_out) {
    if (n_tokens <= 0) return true;
    if (conv_k != 4) return false;
    const int channels = q_dim + k_dim + v_dim;
    const int blocks = (channels + 255) / 256;
    hipLaunchKernelGGL(gdp_conv1d_silu_kernel,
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
                       step_mixed_out);
    return hipGetLastError() == hipSuccess;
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
                           float* step_beta_out) {
    if (n_tokens <= 0) return true;
    if (d_state != kGdpD || (v_head_dim % kGdpColChunk) != 0) return false;
    const bool qkv_aligned = (reinterpret_cast<std::uintptr_t>(mixed_qkv) & 15u) == 0u;
    if (chunk_scratch != nullptr && chunk_scratch->u != nullptr &&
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
    const bool vec4_ok =
        ((reinterpret_cast<std::uintptr_t>(ssm_state) & 15u) == 0u) &&
        (step_ssm_out == nullptr ||
         (reinterpret_cast<std::uintptr_t>(step_ssm_out) & 15u) == 0u);
    if (vec4_ok) {
        hipLaunchKernelGGL((gdp_recurrence_kernel<true>),
                           grid,
                           dim3(128),
                           0,
                           stream,
                           mixed_qkv,
                           alpha_proj,
                           beta_proj,
                           ssm_a,
                           ssm_dt_b,
                           ssm_state,
                           out,
                           n_tokens,
                           n_heads,
                           v_head_dim,
                           n_householder,
                           decay_min,
                           update_state,
                           step_ssm_out,
                           snapshot_first_only,
                           step_alpha_out,
                           step_beta_out);
    } else {
        hipLaunchKernelGGL((gdp_recurrence_kernel<false>),
                           grid,
                           dim3(128),
                           0,
                           stream,
                           mixed_qkv,
                           alpha_proj,
                           beta_proj,
                           ssm_a,
                           ssm_dt_b,
                           ssm_state,
                           out,
                           n_tokens,
                           n_heads,
                           v_head_dim,
                           n_householder,
                           decay_min,
                           update_state,
                           step_ssm_out,
                           snapshot_first_only,
                           step_alpha_out,
                           step_beta_out);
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

}  // namespace spule::kernels
