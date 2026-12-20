// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "kernels/vision_ops.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace spule::kernels {
namespace {

using VisF16x16 = __attribute__((ext_vector_type(16))) _Float16;
using VisFloatx8 = __attribute__((ext_vector_type(8))) float;

__device__ __forceinline__ VisFloatx8 vis_wmma_f16(VisF16x16 a, VisF16x16 b, VisFloatx8 c) {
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

__device__ __forceinline__ VisF16x16 load_vis_f16x16(const _Float16* ptr) {
    VisF16x16 v;
    const uint4 lo = *reinterpret_cast<const uint4*>(ptr);
    const uint4 hi = *reinterpret_cast<const uint4*>(ptr + 8);
    std::memcpy(&v, &lo, 16);
    std::memcpy(reinterpret_cast<char*>(&v) + 16, &hi, 16);
    return v;
}

__device__ __forceinline__ float wave32_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

bool is_rdna3_vision_device() {
    static const bool cached = []() {
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess) return false;
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) return false;
        return std::strncmp(prop.gcnArchName, "gfx11", 5) == 0;
    }();
    return cached;
}

bool ranges_overlap(const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes) {
    if (!a || !b || a_bytes == 0 || b_bytes == 0) return false;
    const auto a0 = reinterpret_cast<std::uintptr_t>(a);
    const auto b0 = reinterpret_cast<std::uintptr_t>(b);
    if (a0 <= b0) {
        return static_cast<std::size_t>(b0 - a0) < a_bytes;
    }
    return static_cast<std::size_t>(a0 - b0) < b_bytes;
}

bool is_aligned(const void* ptr, std::size_t align) {
    return (reinterpret_cast<std::uintptr_t>(ptr) & (align - 1u)) == 0u;
}

bool checked_mul_sz(std::size_t a, std::size_t b, std::size_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<std::size_t>::max() / a) return false;
    out = a * b;
    return true;
}

bool checked_add_sz(std::size_t a, std::size_t b, std::size_t& out) noexcept {
    if (b > std::numeric_limits<std::size_t>::max() - a) return false;
    out = a + b;
    return true;
}

// ---------------- Patch RGB8 -> Normalized CHW im2col ----------------

__launch_bounds__(256) __global__
    void vision_patch_im2col_kernel(const std::uint8_t* __restrict__ rgb,
                                    float* __restrict__ patches,
                                    int width,
                                    int wp,
                                    int patch_size,
                                    int padded_patch_dim,
                                    int n_patches,
                                    float scale0,
                                    float scale1,
                                    float scale2,
                                    float bias0,
                                    float bias1,
                                    float bias2) {
    const int p = static_cast<int>(blockIdx.x);
    if (p >= n_patches) return;

    const int py = p / wp;
    const int px = p % wp;
    const int pp = patch_size * patch_size;
    const int raw_dim = 3 * pp;
    float* dst = patches + static_cast<std::size_t>(p) * padded_patch_dim;

    const float scales[3] = {scale0, scale1, scale2};
    const float biases[3] = {bias0, bias1, bias2};

    for (int idx = static_cast<int>(threadIdx.x); idx < padded_patch_dim; idx += 256) {
        if (idx < raw_dim) {
            const int c = idx / pp;
            const int rem = idx - c * pp;
            const int ky = rem / patch_size;
            const int kx = rem - ky * patch_size;
            const std::size_t y = static_cast<std::size_t>(py) * patch_size + ky;
            const std::size_t x = static_cast<std::size_t>(px) * patch_size + kx;
            const std::uint8_t px_u8 = rgb[(y * static_cast<std::size_t>(width) + x) * 3u + c];
            dst[idx] = fmaf(static_cast<float>(px_u8), scales[c], biases[c]);
        } else {
            dst[idx] = 0.0f;
        }
    }
}

// ---------------- Pixtral 2D Interleaved RoPE ----------------

__launch_bounds__(256) __global__
    void vision_2d_rope_kernel(float* __restrict__ q,
                               float* __restrict__ k,
                               int n_patches,
                               int wp,
                               int num_heads,
                               int head_dim,
                               float rope_theta) {
    const int p = static_cast<int>(blockIdx.x);
    const int half_dim = head_dim >> 1;
    const int j = static_cast<int>(threadIdx.x);
    if (p >= n_patches || j >= half_dim) return;

    const int quarter_dim = head_dim >> 2;
    const int py = p / wp;
    const int px = p % wp;

    int exp_num = 0;
    float coord = 0.0f;
    if (j < quarter_dim) {
        exp_num = 4 * j;
        coord = static_cast<float>(py);
    } else {
        exp_num = 4 * (j - quarter_dim) + 2;
        coord = static_cast<float>(px);
    }

    const float inv_freq =
        1.0f / powf(rope_theta, static_cast<float>(exp_num) / static_cast<float>(head_dim));
    const float angle = coord * inv_freq;
    float s = 0.0f;
    float c = 1.0f;
    sincosf(angle, &s, &c);

    const std::size_t patch_base =
        static_cast<std::size_t>(p) * static_cast<std::size_t>(num_heads) * head_dim;
    const int c0 = 2 * j;
    const int c1 = c0 + 1;

    for (int h = 0; h < num_heads; ++h) {
        const std::size_t off = patch_base + static_cast<std::size_t>(h) * head_dim;
        const float q0 = q[off + c0];
        const float q1 = q[off + c1];
        q[off + c0] = fmaf(q0, c, -q1 * s);
        q[off + c1] = fmaf(q0, s, q1 * c);

        const float k0 = k[off + c0];
        const float k1 = k[off + c1];
        k[off + c0] = fmaf(k0, c, -k1 * s);
        k[off + c1] = fmaf(k0, s, k1 * c);
    }
}

// ---------------- Bidirectional FlashAttention (WMMA head_dim == 128) ----------------
// BM = 64 queries/block (4 waves, 16 queries/wave), BN = 32 keys/tile, D = 128.
// Total LDS: sQ[64][136] (17 KiB) + union(sK[32][136], sVT[128][40]) (10 KiB)
//            + sP[64][40] (5 KiB) = 32 KiB -> 2 workgroups/CU on gfx1151.

__launch_bounds__(128) __global__
    void vision_flash_attn_wmma_128_kernel(const float* __restrict__ q,
                                           const float* __restrict__ k,
                                           const float* __restrict__ v,
                                           float* __restrict__ out,
                                           int n_patches,
                                           int num_heads,
                                           float scale) {
    constexpr int kBM = 64;
    constexpr int kBN = 32;
    constexpr int kHD = 128;
    constexpr int kQRow = 136;   // 16B-aligned padded stride (halves)
    constexpr int kKRow = 136;   // 16B-aligned padded stride (halves)
    constexpr int kVTRow = 40;   // 16B-aligned padded stride (halves)
    constexpr int kPRow = 40;    // 16B-aligned padded stride (halves)

    const int q_block = static_cast<int>(blockIdx.x) * kBM;
    const int h = static_cast<int>(blockIdx.y);
    if (q_block >= n_patches || h >= num_heads) return;

    __shared__ alignas(16) _Float16 sh_q[kBM * kQRow];
    __shared__ alignas(16) union {
        _Float16 k[kBN * kKRow];
        _Float16 vt[kHD * kVTRow];
    } sh_kv;
    __shared__ alignas(16) _Float16 sh_p[kBM * kPRow];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int l16 = lane & 15;   // 0..15
    const int half = lane >> 4;  // 0..1

    const std::size_t head_stride = static_cast<std::size_t>(num_heads) * kHD;
    const std::size_t head_off = static_cast<std::size_t>(h) * kHD;

    // Load Q tile [64, 128] once, pre-scaled by `scale`, into sh_q.
    for (int i = 0; i < 16; ++i) {
        const int idx = i * 128 + tid;
        const int qr = idx >> 5;       // 0..63
        const int d4 = idx & 31;       // 0..31
        const int qg = q_block + qr;
        uint2 packed = make_uint2(0u, 0u);
        if (qg < n_patches) {
            const float4 qv = *reinterpret_cast<const float4*>(
                q + static_cast<std::size_t>(qg) * head_stride + head_off + d4 * 4);
            const _Float16 h4[4] = {static_cast<_Float16>(qv.x * scale),
                                    static_cast<_Float16>(qv.y * scale),
                                    static_cast<_Float16>(qv.z * scale),
                                    static_cast<_Float16>(qv.w * scale)};
            std::memcpy(&packed, h4, 8);
        }
        *reinterpret_cast<uint2*>(sh_q + qr * kQRow + d4 * 4) = packed;
    }
    __syncthreads();

    VisFloatx8 o_acc[8] = {};
    float m_row[8];
    float l_row[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        m_row[r] = -FLT_MAX;
        l_row[r] = 0.0f;
    }

    for (int k0 = 0; k0 < n_patches; k0 += kBN) {
        // Load K tile [32, 128] into sh_kv.k.
        for (int i = 0; i < 8; ++i) {
            const int idx = i * 128 + tid;
            const int kr = idx >> 5;   // 0..31
            const int d4 = idx & 31;   // 0..31
            const int kg = k0 + kr;
            uint2 packed = make_uint2(0u, 0u);
            if (kg < n_patches) {
                const float4 kv = *reinterpret_cast<const float4*>(
                    k + static_cast<std::size_t>(kg) * head_stride + head_off + d4 * 4);
                const _Float16 h4[4] = {static_cast<_Float16>(kv.x),
                                        static_cast<_Float16>(kv.y),
                                        static_cast<_Float16>(kv.z),
                                        static_cast<_Float16>(kv.w)};
                std::memcpy(&packed, h4, 8);
            }
            *reinterpret_cast<uint2*>(sh_kv.k + kr * kKRow + d4 * 4) = packed;
        }
        __syncthreads();

        // Compute S = Q_wave [16, 128] @ K_tile^T [32, 128]^T -> [16, 32] (2 N-tiles).
        VisFloatx8 s0 = {};
        VisFloatx8 s1 = {};
#pragma unroll 1
        for (int kd = 0; kd < 8; ++kd) {
            const VisF16x16 qa = load_vis_f16x16(sh_q + (wave * 16 + l16) * kQRow + kd * 16);
            const VisF16x16 kb0 = load_vis_f16x16(sh_kv.k + l16 * kKRow + kd * 16);
            const VisF16x16 kb1 = load_vis_f16x16(sh_kv.k + (16 + l16) * kKRow + kd * 16);
            s0 = vis_wmma_f16(qa, kb0, s0);
            s1 = vis_wmma_f16(qa, kb1, s1);
        }

        // Per-wave online softmax over the 16 query rows owned by this wave.
        const bool valid0 = (k0 + l16 < n_patches);
        const bool valid1 = (k0 + 16 + l16 < n_patches);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float v0 = valid0 ? s0[r] : -FLT_MAX;
            const float v1 = valid1 ? s1[r] : -FLT_MAX;
            float tile_m = fmaxf(v0, v1);
            tile_m = fmaxf(tile_m, __shfl_xor(tile_m, 1, 32));
            tile_m = fmaxf(tile_m, __shfl_xor(tile_m, 2, 32));
            tile_m = fmaxf(tile_m, __shfl_xor(tile_m, 4, 32));
            tile_m = fmaxf(tile_m, __shfl_xor(tile_m, 8, 32));

            const float m_old = m_row[r];
            const float m_new = fmaxf(m_old, tile_m);
            const float p0 = valid0 ? __expf(v0 - m_new) : 0.0f;
            const float p1 = valid1 ? __expf(v1 - m_new) : 0.0f;

            float tile_l = p0 + p1;
            tile_l += __shfl_xor(tile_l, 1, 32);
            tile_l += __shfl_xor(tile_l, 2, 32);
            tile_l += __shfl_xor(tile_l, 4, 32);
            tile_l += __shfl_xor(tile_l, 8, 32);

            const float alpha = (k0 > 0) ? __expf(m_old - m_new) : 0.0f;
            m_row[r] = m_new;
            l_row[r] = fmaf(l_row[r], alpha, tile_l);

            if (k0 > 0) {
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    o_acc[dt][r] *= alpha;
                }
            }

            const int prow = wave * 16 + 2 * r + half;
            sh_p[prow * kPRow + l16] = static_cast<_Float16>(p0);
            sh_p[prow * kPRow + 16 + l16] = static_cast<_Float16>(p1);
        }
        __syncthreads();

        // Load V tile transposed into sh_kv.vt[128, 32].
        for (int i = 0; i < 8; ++i) {
            const int idx = i * 128 + tid;
            const int kr = idx >> 5;   // 0..31
            const int d4 = idx & 31;   // 0..31
            const int kg = k0 + kr;
            float4 vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (kg < n_patches) {
                vv = *reinterpret_cast<const float4*>(
                    v + static_cast<std::size_t>(kg) * head_stride + head_off + d4 * 4);
            }
            const int d0 = d4 * 4;
            sh_kv.vt[(d0 + 0) * kVTRow + kr] = static_cast<_Float16>(vv.x);
            sh_kv.vt[(d0 + 1) * kVTRow + kr] = static_cast<_Float16>(vv.y);
            sh_kv.vt[(d0 + 2) * kVTRow + kr] = static_cast<_Float16>(vv.z);
            sh_kv.vt[(d0 + 3) * kVTRow + kr] = static_cast<_Float16>(vv.w);
        }
        __syncthreads();

        // Accumulate O += P [16, 32] @ V [32, 128] via 2 K-steps x 8 D-tiles.
#pragma unroll 1
        for (int kt = 0; kt < 2; ++kt) {
            const VisF16x16 pa = load_vis_f16x16(sh_p + (wave * 16 + l16) * kPRow + kt * 16);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const VisF16x16 vb =
                    load_vis_f16x16(sh_kv.vt + (dt * 16 + l16) * kVTRow + kt * 16);
                o_acc[dt] = vis_wmma_f16(pa, vb, o_acc[dt]);
            }
        }
        if (k0 + kBN < n_patches) {
            __syncthreads();
        }
    }

    // Normalize and write Out[qg, h, 0..127].
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int qg = q_block + wave * 16 + 2 * r + half;
        if (qg < n_patches) {
            const float inv_l = (l_row[r] == 0.0f) ? 0.0f : (1.0f / l_row[r]);
            float* dst = out + static_cast<std::size_t>(qg) * head_stride + head_off;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                dst[dt * 16 + l16] = o_acc[dt][r] * inv_l;
            }
        }
    }
}

// General Wave32 FP32 FlashAttention fallback (head_dim <= 256, arbitrary alignment).
__launch_bounds__(128) __global__
    void vision_flash_attn_scalar_kernel(const float* __restrict__ q,
                                         const float* __restrict__ k,
                                         const float* __restrict__ v,
                                         float* __restrict__ out,
                                         int n_patches,
                                         int num_heads,
                                         int head_dim,
                                         float scale) {
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int qg = static_cast<int>(blockIdx.x) * 4 + wave;
    const int h = static_cast<int>(blockIdx.y);
    if (qg >= n_patches || h >= num_heads) return;

    const std::size_t head_stride = static_cast<std::size_t>(num_heads) * head_dim;
    const std::size_t head_off = static_cast<std::size_t>(h) * head_dim;

    float q_reg[8];
    float o_reg[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int d = m * 32 + lane;
        q_reg[m] = (d < head_dim)
                       ? (q[static_cast<std::size_t>(qg) * head_stride + head_off + d] * scale)
                       : 0.0f;
        o_reg[m] = 0.0f;
    }

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;

    for (int kg = 0; kg < n_patches; ++kg) {
        const std::size_t k_off = static_cast<std::size_t>(kg) * head_stride + head_off;
        float dot = 0.0f;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int d = m * 32 + lane;
            if (d < head_dim) {
                dot = fmaf(q_reg[m], k[k_off + d], dot);
            }
        }
        const float score = wave32_sum(dot);
        const float m_new = fmaxf(m_max, score);
        const float alpha = (kg > 0) ? __expf(m_max - m_new) : 0.0f;
        const float w = __expf(score - m_new);
        l_sum = fmaf(l_sum, alpha, w);
        m_max = m_new;

#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int d = m * 32 + lane;
            if (d < head_dim) {
                o_reg[m] = fmaf(o_reg[m], alpha, w * v[k_off + d]);
            }
        }
    }

    const float inv_l = (l_sum == 0.0f) ? 0.0f : (1.0f / l_sum);
    float* dst = out + static_cast<std::size_t>(qg) * head_stride + head_off;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int d = m * 32 + lane;
        if (d < head_dim) {
            dst[d] = o_reg[m] * inv_l;
        }
    }
}

// ---------------- SwiGLU (silu(a) * b) ----------------

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

// No __restrict__: API permits exact in-place aliases (out == a or out == b).
__launch_bounds__(256) __global__
    void silu_mul_vec4_kernel(const float4* a,
                              const float4* b,
                              float4* out,
                              std::size_t n4) {
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
    if (i >= n4) return;
    const float4 av = a[i];
    const float4 bv = b[i];
    out[i] = make_float4(silu_f32(av.x) * bv.x,
                         silu_f32(av.y) * bv.y,
                         silu_f32(av.z) * bv.z,
                         silu_f32(av.w) * bv.w);
}

__launch_bounds__(256) __global__
    void silu_mul_scalar_kernel(const float* a,
                                const float* b,
                                float* out,
                                std::size_t n) {
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
    if (i >= n) return;
    out[i] = silu_f32(a[i]) * b[i];
}

// ---------------- Channel-Major Spatial Unfold ----------------

__launch_bounds__(256) __global__
    void vision_spatial_unfold_2x2_vec4_kernel(const float* __restrict__ in,
                                               float4* __restrict__ out4,
                                               int wp,
                                               int hm,
                                               int wm,
                                               int dim) {
    const int m = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (m >= hm * wm || c >= dim) return;

    const int my = m / wm;
    const int mx = m % wm;
    const std::size_t row0 = static_cast<std::size_t>(2 * my) * wp + (2 * mx);
    const std::size_t row1 = static_cast<std::size_t>(2 * my + 1) * wp + (2 * mx);
    const std::size_t d_sz = static_cast<std::size_t>(dim);

    const float v00 = in[row0 * d_sz + c];
    const float v01 = in[(row0 + 1u) * d_sz + c];
    const float v10 = in[row1 * d_sz + c];
    const float v11 = in[(row1 + 1u) * d_sz + c];
    out4[static_cast<std::size_t>(m) * d_sz + c] = make_float4(v00, v01, v10, v11);
}

__launch_bounds__(256) __global__
    void vision_spatial_unfold_general_kernel(const float* __restrict__ in,
                                              float* __restrict__ out,
                                              int wp,
                                              int hm,
                                              int wm,
                                              int dim,
                                              int s) {
    const int m = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    const std::size_t n_merged = static_cast<std::size_t>(hm) * static_cast<std::size_t>(wm);
    if (static_cast<std::size_t>(m) >= n_merged || c >= dim) return;

    const int my = m / wm;
    const int mx = m % wm;
    const std::size_t s_sz = static_cast<std::size_t>(s);
    const std::size_t ss = s_sz * s_sz;
    const std::size_t d_sz = static_cast<std::size_t>(dim);
    float* dst = out + (static_cast<std::size_t>(m) * d_sz + static_cast<std::size_t>(c)) * ss;

    for (int ky = 0; ky < s; ++ky) {
        const std::size_t y_off =
            (static_cast<std::size_t>(my) * s_sz + static_cast<std::size_t>(ky)) *
                static_cast<std::size_t>(wp) +
            static_cast<std::size_t>(mx) * s_sz;
        for (int kx = 0; kx < s; ++kx) {
            dst[static_cast<std::size_t>(ky) * s_sz + static_cast<std::size_t>(kx)] =
                in[(y_off + static_cast<std::size_t>(kx)) * d_sz + static_cast<std::size_t>(c)];
        }
    }
}

// ---------------- PyTorch GELU (tanh approximation) ----------------

__device__ __forceinline__ float gelu_tanh_f32(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    const float x3 = x * x * x;
    const float inner = kSqrt2OverPi * fmaf(kCoeff, x3, x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

// No __restrict__: API permits exact in-place alias (out == x).
__launch_bounds__(256) __global__
    void gelu_tanh_vec4_kernel(const float4* x,
                               float4* out,
                               std::size_t n4) {
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
    if (i >= n4) return;
    const float4 xv = x[i];
    out[i] = make_float4(gelu_tanh_f32(xv.x),
                         gelu_tanh_f32(xv.y),
                         gelu_tanh_f32(xv.z),
                         gelu_tanh_f32(xv.w));
}

__launch_bounds__(256) __global__
    void gelu_tanh_scalar_kernel(const float* x,
                                 float* out,
                                 std::size_t n) {
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
    if (i >= n) return;
    out[i] = gelu_tanh_f32(x[i]);
}

// ---------------- Image Embedding Scatter into Prefill Chunk ----------------

__launch_bounds__(256) __global__
    void scatter_image_embeds_kernel(float* __restrict__ cur,
                                     const float* __restrict__ img_embeds,
                                     std::size_t chunk_off,
                                     int chunk_len,
                                     std::size_t image_token_offset,
                                     int hm,
                                     int wm,
                                     int hidden_size) {
    const std::size_t e = static_cast<std::size_t>(blockIdx.x);
    const std::size_t total_e = static_cast<std::size_t>(hm) * static_cast<std::size_t>(wm);
    if (e >= total_e) return;

    const std::size_t wm_sz = static_cast<std::size_t>(wm);
    const std::size_t r = e / wm_sz;
    const std::size_t c = e - r * wm_sz;
    const std::size_t prompt_pos = image_token_offset + r * (wm_sz + 1u) + c;
    if (prompt_pos < chunk_off ||
        prompt_pos - chunk_off >= static_cast<std::size_t>(chunk_len)) {
        return;
    }

    const std::size_t local_t = prompt_pos - chunk_off;
    float* dst = cur + local_t * static_cast<std::size_t>(hidden_size);
    const float* src = img_embeds + e * static_cast<std::size_t>(hidden_size);

    const bool use_vec4 = ((hidden_size & 3) == 0) &&
                          ((reinterpret_cast<std::uintptr_t>(dst) & 15u) == 0u) &&
                          ((reinterpret_cast<std::uintptr_t>(src) & 15u) == 0u);
    if (use_vec4) {
        const std::size_t h4 = static_cast<std::size_t>(hidden_size >> 2);
        auto* dst4 = reinterpret_cast<float4*>(dst);
        const auto* src4 = reinterpret_cast<const float4*>(src);
        for (std::size_t i = static_cast<std::size_t>(threadIdx.x); i < h4; i += 256u) {
            dst4[i] = src4[i];
        }
    } else {
        const std::size_t h_sz = static_cast<std::size_t>(hidden_size);
        for (std::size_t i = static_cast<std::size_t>(threadIdx.x); i < h_sz; i += 256u) {
            dst[i] = src[i];
        }
    }
}

}  // namespace

bool launch_vision_patch_im2col(const std::uint8_t* d_rgb,
                                float* d_patches,
                                int height,
                                int width,
                                int patch_size,
                                int padded_patch_dim,
                                const float mean[3],
                                const float std_dev[3],
                                hipStream_t stream) {
    if (!d_rgb || !d_patches || !mean || !std_dev) return false;
    if (height <= 0 || width <= 0 || patch_size <= 0 || padded_patch_dim <= 0) return false;
    if (padded_patch_dim > INT_MAX - 256) return false;
    if ((height % patch_size) != 0 || (width % patch_size) != 0) return false;

    std::size_t pp = 0, raw_dim = 0;
    if (!checked_mul_sz(static_cast<std::size_t>(patch_size), static_cast<std::size_t>(patch_size), pp) ||
        !checked_mul_sz(3u, pp, raw_dim) ||
        raw_dim > static_cast<std::size_t>(INT_MAX) ||
        static_cast<std::size_t>(padded_patch_dim) < raw_dim) {
        return false;
    }
    for (int c = 0; c < 3; ++c) {
        if (!std::isfinite(mean[c]) || !std::isfinite(std_dev[c]) || !(std_dev[c] > 0.0f)) {
            return false;
        }
    }

    const int hp = height / patch_size;
    const int wp = width / patch_size;
    std::size_t n_patches_sz = 0;
    if (!checked_mul_sz(static_cast<std::size_t>(hp), static_cast<std::size_t>(wp), n_patches_sz) ||
        n_patches_sz == 0u || n_patches_sz > static_cast<std::size_t>(INT_MAX)) {
        return false;
    }
    const int n_patches = static_cast<int>(n_patches_sz);

    std::size_t hw = 0, rgb_bytes = 0, out_floats = 0, out_bytes = 0;
    if (!checked_mul_sz(static_cast<std::size_t>(height), static_cast<std::size_t>(width), hw) ||
        !checked_mul_sz(hw, 3u, rgb_bytes) ||
        !checked_mul_sz(n_patches_sz, static_cast<std::size_t>(padded_patch_dim), out_floats) ||
        !checked_mul_sz(out_floats, sizeof(float), out_bytes)) {
        return false;
    }
    if (ranges_overlap(d_rgb, rgb_bytes, d_patches, out_bytes)) return false;

    const float s0 = 1.0f / (255.0f * std_dev[0]);
    const float s1 = 1.0f / (255.0f * std_dev[1]);
    const float s2 = 1.0f / (255.0f * std_dev[2]);
    const float b0 = -mean[0] / std_dev[0];
    const float b1 = -mean[1] / std_dev[1];
    const float b2 = -mean[2] / std_dev[2];
    if (!std::isfinite(s0) || !std::isfinite(s1) || !std::isfinite(s2) ||
        !std::isfinite(b0) || !std::isfinite(b1) || !std::isfinite(b2)) {
        return false;
    }

    hipLaunchKernelGGL(vision_patch_im2col_kernel,
                       dim3(static_cast<unsigned int>(n_patches)),
                       dim3(256u),
                       0,
                       stream,
                       d_rgb,
                       d_patches,
                       width,
                       wp,
                       patch_size,
                       padded_patch_dim,
                       n_patches,
                       s0,
                       s1,
                       s2,
                       b0,
                       b1,
                       b2);
    return hipGetLastError() == hipSuccess;
}

bool launch_vision_2d_rope(float* d_q,
                           float* d_k,
                           int hp,
                           int wp,
                           int num_heads,
                           int head_dim,
                           float rope_theta,
                           hipStream_t stream) {
    if (!d_q || !d_k) return false;
    if (hp <= 0 || wp <= 0 || num_heads <= 0) return false;
    if (head_dim < 4 || (head_dim & 3) != 0 || head_dim > 512) return false;
    if (!(rope_theta > 0.0f) || !std::isfinite(rope_theta)) return false;

    std::size_t n_patches_sz = 0, elems = 0, qk_bytes = 0;
    if (!checked_mul_sz(static_cast<std::size_t>(hp), static_cast<std::size_t>(wp), n_patches_sz) ||
        n_patches_sz == 0u || n_patches_sz > static_cast<std::size_t>(INT_MAX) ||
        !checked_mul_sz(n_patches_sz, static_cast<std::size_t>(num_heads), elems) ||
        !checked_mul_sz(elems, static_cast<std::size_t>(head_dim), elems) ||
        !checked_mul_sz(elems, sizeof(float), qk_bytes)) {
        return false;
    }
    if (ranges_overlap(d_q, qk_bytes, d_k, qk_bytes)) return false;

    const int n_patches = static_cast<int>(n_patches_sz);
    const int half_dim = head_dim >> 1;
    const unsigned int threads = static_cast<unsigned int>(((half_dim + 31) / 32) * 32);

    hipLaunchKernelGGL(vision_2d_rope_kernel,
                       dim3(static_cast<unsigned int>(n_patches)),
                       dim3(threads),
                       0,
                       stream,
                       d_q,
                       d_k,
                       n_patches,
                       wp,
                       num_heads,
                       head_dim,
                       rope_theta);
    return hipGetLastError() == hipSuccess;
}

bool launch_vision_flash_attn(const float* d_q,
                              const float* d_k,
                              const float* d_v,
                              float* d_out,
                              int n_patches,
                              int num_heads,
                              int head_dim,
                              float scale,
                              hipStream_t stream) {
    if (!d_q || !d_k || !d_v || !d_out) return false;
    if (n_patches <= 0 || n_patches > INT_MAX - 64) return false;
    if (num_heads <= 0 || num_heads > 65535 || head_dim <= 0 || head_dim > 256) return false;
    if (!std::isfinite(scale)) return false;

    std::size_t elems = 0, bytes = 0;
    if (!checked_mul_sz(static_cast<std::size_t>(n_patches), static_cast<std::size_t>(num_heads), elems) ||
        !checked_mul_sz(elems, static_cast<std::size_t>(head_dim), elems) ||
        !checked_mul_sz(elems, sizeof(float), bytes)) {
        return false;
    }
    if (ranges_overlap(d_out, bytes, d_q, bytes) || ranges_overlap(d_out, bytes, d_k, bytes) ||
        ranges_overlap(d_out, bytes, d_v, bytes)) {
        return false;
    }

    if (head_dim == 128 && is_rdna3_vision_device() && is_aligned(d_q, 16) &&
        is_aligned(d_k, 16) && is_aligned(d_v, 16) && is_aligned(d_out, 16)) {
        const unsigned int q_blocks = static_cast<unsigned int>((n_patches + 63) / 64);
        hipLaunchKernelGGL(vision_flash_attn_wmma_128_kernel,
                           dim3(q_blocks, static_cast<unsigned int>(num_heads)),
                           dim3(128u),
                           0,
                           stream,
                           d_q,
                           d_k,
                           d_v,
                           d_out,
                           n_patches,
                           num_heads,
                           scale);
        return hipGetLastError() == hipSuccess;
    }

    const unsigned int q_blocks = static_cast<unsigned int>((n_patches + 3) / 4);
    hipLaunchKernelGGL(vision_flash_attn_scalar_kernel,
                       dim3(q_blocks, static_cast<unsigned int>(num_heads)),
                       dim3(128u),
                       0,
                       stream,
                       d_q,
                       d_k,
                       d_v,
                       d_out,
                       n_patches,
                       num_heads,
                       head_dim,
                       scale);
    return hipGetLastError() == hipSuccess;
}

bool launch_silu_mul(const float* a,
                     const float* b,
                     float* out,
                     std::size_t n,
                     hipStream_t stream) {
    if (n == 0) return true;
    if (!a || !b || !out) return false;
    std::size_t bytes = 0;
    if (!checked_mul_sz(n, sizeof(float), bytes)) return false;
    if ((out != a && ranges_overlap(out, bytes, a, bytes)) ||
        (out != b && ranges_overlap(out, bytes, b, bytes))) {
        return false;
    }

    if ((n & 3u) == 0u && is_aligned(a, 16) && is_aligned(b, 16) && is_aligned(out, 16)) {
        const std::size_t n4 = n >> 2;
        const std::size_t blocks = (n4 - 1u) / 256u + 1u;
        if (blocks > static_cast<std::size_t>(UINT_MAX)) return false;
        hipLaunchKernelGGL(silu_mul_vec4_kernel,
                           dim3(static_cast<unsigned int>(blocks)),
                           dim3(256u),
                           0,
                           stream,
                           reinterpret_cast<const float4*>(a),
                           reinterpret_cast<const float4*>(b),
                           reinterpret_cast<float4*>(out),
                           n4);
        return hipGetLastError() == hipSuccess;
    }

    const std::size_t blocks = (n - 1u) / 256u + 1u;
    if (blocks > static_cast<std::size_t>(UINT_MAX)) return false;
    hipLaunchKernelGGL(silu_mul_scalar_kernel,
                       dim3(static_cast<unsigned int>(blocks)),
                       dim3(256u),
                       0,
                       stream,
                       a,
                       b,
                       out,
                       n);
    return hipGetLastError() == hipSuccess;
}

bool launch_vision_spatial_unfold(const float* d_in,
                                  float* d_out,
                                  int hp,
                                  int wp,
                                  int dim,
                                  int merge_size,
                                  hipStream_t stream) {
    if (!d_in || !d_out) return false;
    if (hp <= 0 || wp <= 0 || dim <= 0 || merge_size <= 0) return false;
    if (dim > INT_MAX - 255) return false;
    if ((hp % merge_size) != 0 || (wp % merge_size) != 0) return false;

    const int hm = hp / merge_size;
    const int wm = wp / merge_size;
    std::size_t n_merged_sz = 0, hp_wp = 0, elems = 0, bytes = 0;
    if (!checked_mul_sz(static_cast<std::size_t>(hm), static_cast<std::size_t>(wm), n_merged_sz) ||
        n_merged_sz == 0u || n_merged_sz > static_cast<std::size_t>(INT_MAX) ||
        !checked_mul_sz(static_cast<std::size_t>(hp), static_cast<std::size_t>(wp), hp_wp) ||
        !checked_mul_sz(hp_wp, static_cast<std::size_t>(dim), elems) ||
        !checked_mul_sz(elems, sizeof(float), bytes)) {
        return false;
    }
    if (ranges_overlap(d_in, bytes, d_out, bytes)) return false;

    const std::size_t grid_y_sz = (static_cast<std::size_t>(dim) + 255u) / 256u;
    if (grid_y_sz > 65535u) return false;
    const unsigned int grid_x = static_cast<unsigned int>(n_merged_sz);
    const unsigned int grid_y = static_cast<unsigned int>(grid_y_sz);

    if (merge_size == 2 && is_aligned(d_out, 16)) {
        hipLaunchKernelGGL(vision_spatial_unfold_2x2_vec4_kernel,
                           dim3(grid_x, grid_y),
                           dim3(256u),
                           0,
                           stream,
                           d_in,
                           reinterpret_cast<float4*>(d_out),
                           wp,
                           hm,
                           wm,
                           dim);
        return hipGetLastError() == hipSuccess;
    }

    hipLaunchKernelGGL(vision_spatial_unfold_general_kernel,
                       dim3(grid_x, grid_y),
                       dim3(256u),
                       0,
                       stream,
                       d_in,
                       d_out,
                       wp,
                       hm,
                       wm,
                       dim,
                       merge_size);
    return hipGetLastError() == hipSuccess;
}

bool launch_gelu_tanh(const float* x,
                      float* out,
                      std::size_t n,
                      hipStream_t stream) {
    if (n == 0) return true;
    if (!x || !out) return false;
    std::size_t bytes = 0;
    if (!checked_mul_sz(n, sizeof(float), bytes)) return false;
    if (out != x && ranges_overlap(out, bytes, x, bytes)) return false;

    if ((n & 3u) == 0u && is_aligned(x, 16) && is_aligned(out, 16)) {
        const std::size_t n4 = n >> 2;
        const std::size_t blocks = (n4 - 1u) / 256u + 1u;
        if (blocks > static_cast<std::size_t>(UINT_MAX)) return false;
        hipLaunchKernelGGL(gelu_tanh_vec4_kernel,
                           dim3(static_cast<unsigned int>(blocks)),
                           dim3(256u),
                           0,
                           stream,
                           reinterpret_cast<const float4*>(x),
                           reinterpret_cast<float4*>(out),
                           n4);
        return hipGetLastError() == hipSuccess;
    }

    const std::size_t blocks = (n - 1u) / 256u + 1u;
    if (blocks > static_cast<std::size_t>(UINT_MAX)) return false;
    hipLaunchKernelGGL(gelu_tanh_scalar_kernel,
                       dim3(static_cast<unsigned int>(blocks)),
                       dim3(256u),
                       0,
                       stream,
                       x,
                       out,
                       n);
    return hipGetLastError() == hipSuccess;
}

bool launch_scatter_image_embeds(float* d_cur,
                                 const float* d_img_embeds,
                                 std::size_t chunk_off,
                                 int chunk_len,
                                 std::size_t image_token_offset,
                                 int hm,
                                 int wm,
                                 int hidden_size,
                                 hipStream_t stream) {
    if (!d_cur || !d_img_embeds) return false;
    if (chunk_len <= 0 || hm <= 0 || wm <= 0 || hidden_size <= 0) return false;

    std::size_t n_embeds_sz = 0, img_span = 0, chunk_end = 0, img_end = 0;
    if (!checked_mul_sz(static_cast<std::size_t>(hm), static_cast<std::size_t>(wm), n_embeds_sz) ||
        n_embeds_sz == 0u || n_embeds_sz > static_cast<std::size_t>(UINT_MAX) ||
        !checked_mul_sz(static_cast<std::size_t>(hm), static_cast<std::size_t>(wm) + 1u, img_span) ||
        !checked_add_sz(chunk_off, static_cast<std::size_t>(chunk_len), chunk_end) ||
        !checked_add_sz(image_token_offset, img_span, img_end)) {
        return false;
    }
    if (img_end <= chunk_off || image_token_offset >= chunk_end) {
        return true;  // No intersection with this chunk.
    }

    std::size_t cur_elems = 0, cur_bytes = 0, emb_elems = 0, emb_bytes = 0;
    if (!checked_mul_sz(static_cast<std::size_t>(chunk_len), static_cast<std::size_t>(hidden_size), cur_elems) ||
        !checked_mul_sz(cur_elems, sizeof(float), cur_bytes) ||
        !checked_mul_sz(n_embeds_sz, static_cast<std::size_t>(hidden_size), emb_elems) ||
        !checked_mul_sz(emb_elems, sizeof(float), emb_bytes)) {
        return false;
    }
    if (ranges_overlap(d_cur, cur_bytes, d_img_embeds, emb_bytes)) return false;

    hipLaunchKernelGGL(scatter_image_embeds_kernel,
                       dim3(static_cast<unsigned int>(n_embeds_sz)),
                       dim3(256u),
                       0,
                       stream,
                       d_cur,
                       d_img_embeds,
                       chunk_off,
                       chunk_len,
                       image_token_offset,
                       hm,
                       wm,
                       hidden_size);
    return hipGetLastError() == hipSuccess;
}

}  // namespace spule::kernels
