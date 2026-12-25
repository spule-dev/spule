// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "kernels/exl3_q1s_head.hpp"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "backend.hpp"
#include "hadamard.hpp"
#include "packed_decoder.hpp"

namespace spule::kernels {

namespace {

using Half2Vec = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float wave32_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ Half2Vec load_half2_pair(const _Float16* base, size_t pair_idx) {
    const auto* aligned = static_cast<const _Float16*>(__builtin_assume_aligned(base, 4));
    uint32_t v;
    __builtin_memcpy(&v, aligned + pair_idx * 2u, sizeof(v));
    return __builtin_bit_cast(Half2Vec, v);
}

// Build Q1S sign-sketch + F32 mean-abs row scale for each 128-row output group.
// Effective matrix in the H128(x * suh) basis is W_eff = W_t @ H128 @ diag(svh).
template <int Bits>
__global__ __launch_bounds__(256) void q1s_build_kernel(
    const uint32_t* __restrict__ packed,
    const uint16_t* __restrict__ svh,
    uint32_t* __restrict__ d_q1s_bits,
    float* __restrict__ d_q1s_scales,
    int input,
    int output) {
    __shared__ float s_mat[32][132];

    const int grp = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int n_tiles = output / 16;
    const int k_blks = input / 32;
    const int col_base = grp * 128;

    float abs_sum = 0.0f;

    for (int kb = 0; kb < k_blks; ++kb) {
        const int k0 = kb * 2;
        // 8 waves decode 2 k16-tiles x 8 n16-tiles = 16 tiles (2 tiles/wave).
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int t = wave + i * 8;
            const int kt = t >> 3;
            const int nt = t & 7;
            const int tile_n = __builtin_amdgcn_readfirstlane(grp * 8 + nt);
            const uint32_t* tile_ptr =
                packed + (static_cast<size_t>(k0 + kt) * n_tiles + tile_n) * (Bits * 8);
            const strix_trellis::packed_decode::SaddrLane<Bits> tile(tile_ptr);

            const int r0 = 2 * (lane & 3);
            const int c0 = lane >> 2;
            const int rr = kt * 16;
            const int cc = nt * 16;

            const __half2 p0 = strix_trellis::packed_decode::mul1_half2(
                tile.template state<0>(), tile.template state<1>());
            const __half2 p1 = strix_trellis::packed_decode::mul1_half2(
                tile.template state<2>(), tile.template state<3>());
            const __half2 p2 = strix_trellis::packed_decode::mul1_half2(
                tile.template state<4>(), tile.template state<5>());
            const __half2 p3 = strix_trellis::packed_decode::mul1_half2(
                tile.template state<6>(), tile.template state<7>());

            const float2 f0 = __half22float2(p0);
            const float2 f1 = __half22float2(p1);
            const float2 f2 = __half22float2(p2);
            const float2 f3 = __half22float2(p3);

            s_mat[rr + r0][cc + c0] = f0.x;
            s_mat[rr + r0 + 1][cc + c0] = f0.y;
            s_mat[rr + r0 + 8][cc + c0] = f1.x;
            s_mat[rr + r0 + 9][cc + c0] = f1.y;
            s_mat[rr + r0][cc + c0 + 8] = f2.x;
            s_mat[rr + r0 + 1][cc + c0 + 8] = f2.y;
            s_mat[rr + r0 + 8][cc + c0 + 8] = f3.x;
            s_mat[rr + r0 + 9][cc + c0 + 8] = f3.y;
        }
        __syncthreads();

        // Apply H128 + svh across the 128 output columns for each of the 32 k rows.
        #pragma unroll
        for (int jrow = 0; jrow < 4; ++jrow) {
            const int kk = wave + jrow * 8;
            float v[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] = s_mat[kk][lane + 32 * j];
            }
            strix_trellis::hadamard128(v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = lane + 32 * j;
                s_mat[kk][idx] = v[j] * __half2float(__ushort_as_half(svh[col_base + idx]));
            }
        }
        __syncthreads();

        // Pack 32 sign bits per vocab row (threads 0..127 own the 128 rows of this group).
        if (tid < 128) {
            uint32_t mask = 0u;
            #pragma unroll
            for (int kk = 0; kk < 32; ++kk) {
                const float val = s_mat[kk][tid];
                if (val >= 0.0f) mask |= (1u << kk);
                abs_sum += fabsf(val);
            }
            d_q1s_bits[static_cast<size_t>(col_base + tid) * k_blks + kb] = mask;
        }
        __syncthreads();
    }

    if (tid < 128) {
        const float mean_abs = abs_sum / static_cast<float>(input);
        d_q1s_scales[col_base + tid] = mean_abs;
    }
}

__global__ __launch_bounds__(32) void q1s_prep_h_kernel(
    const float* __restrict__ d_h,
    const uint16_t* __restrict__ suh,
    float* __restrict__ d_h_rot_f32,
    _Float16* __restrict__ d_h_rot_f16,
    int input) {
    (void)input;
    const int blk = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const int base = blk * 128;

    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = base + lane + 32 * j;
        const float scaled = strix_trellis::materialize_fp32(
            d_h[c] * __half2float(__ushort_as_half(suh[c])));
        v[j] = static_cast<float>(_Float16(scaled));
    }
    strix_trellis::hadamard128(v);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = base + lane + 32 * j;
        d_h_rot_f32[c] = v[j];
        d_h_rot_f16[c] = _Float16(v[j]);
    }
}

// Direct 16-entry FP16 nibble-LUT sign-sketch scorer (eliminates anti-symmetric
// sign-flip/branching in inner loop while keeping identical LDS footprint and
// FP32 accumulation). Writes exact max Q1S score per 128-row output group.
template <int Passes, bool ExactPasses>
__global__ __launch_bounds__(256) void q1s_shortlist_kernel(
    const uint32_t* __restrict__ d_q1s_bits,
    const float* __restrict__ d_q1s_scales,
    const float* __restrict__ d_h_rot_f32,
    float* __restrict__ d_group_max,
    int input,
    int total_groups) {
    extern __shared__ _Float16 lut[];  // [Passes * 8][8][32][2] (0-conflict half2 per lane)

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int words_per_row = input >> 5;

    for (int t = tid; t < Passes * 256; t += 256) {
        const int p = t >> 8;
        const int k = (t >> 5) & 7;
        const int ln = t & 31;
        const int w = p * 32 + ln;
        float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
        if (ExactPasses || w < words_per_row) {
            const int c0 = w * 32 + k * 4;
            h0 = d_h_rot_f32[c0 + 0];
            h1 = d_h_rot_f32[c0 + 1];
            h2 = d_h_rot_f32[c0 + 2];
            h3 = d_h_rot_f32[c0 + 3];
        }
        const int pk = p * 8 + k;
        #pragma unroll
        for (int idx = 0; idx < 16; ++idx) {
            float s = (idx & 8) ? h3 : -h3;
            s += (idx & 1) ? h0 : -h0;
            s += (idx & 2) ? h1 : -h1;
            s += (idx & 4) ? h2 : -h2;
            lut[((pk * 8 + (idx >> 1)) * 32 + ln) * 2 + (idx & 1)] = _Float16(s);
        }
    }
    __syncthreads();

    const int total_waves = static_cast<int>(gridDim.x) * 8;
    const int global_wave = static_cast<int>(blockIdx.x) * 8 + wave;

    for (int g = global_wave; g < total_groups; g += total_waves) {
        const int r0 = g * 128;
        float s4[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            s4[j] = d_q1s_scales[r0 + lane + 32 * j];
        }
        const uint32_t* rp = d_q1s_bits + static_cast<size_t>(r0) * words_per_row;
        uint32_t cur_w[Passes];
        #pragma unroll
        for (int p = 0; p < Passes; ++p) {
            const int wi = p * 32 + lane;
            cur_w[p] = (ExactPasses || wi < words_per_row) ? rp[wi] : 0u;
        }

        float gmax = -INFINITY;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float my_scale = s4[q];
            for (int rr = 0; rr < 32; ++rr) {
                const int r = q * 32 + rr;
                uint32_t nxt_w[Passes];
                const uint32_t* rp_n = rp + words_per_row;
                if (r + 1 < 128) {
                    #pragma unroll
                    for (int p = 0; p < Passes; ++p) {
                        const int wi = p * 32 + lane;
                        nxt_w[p] = (ExactPasses || wi < words_per_row) ? rp_n[wi] : 0u;
                    }
                } else {
                    #pragma unroll
                    for (int p = 0; p < Passes; ++p) nxt_w[p] = 0u;
                }
                __builtin_amdgcn_sched_barrier(0);

                float acc = 0.0f;
                #pragma unroll
                for (int p = 0; p < Passes; ++p) {
                    if (ExactPasses || p * 32 + lane < words_per_row) {
                        const uint32_t bits = cur_w[p];
                        const _Float16* p_lut = lut + (p * 8 * 8 * 32 + lane) * 2;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const uint32_t nib = (bits >> (k * 4)) & 15u;
                            acc += static_cast<float>(p_lut[(k * 8 + (nib >> 1)) * 64 + (nib & 1)]);
                        }
                    }
                }
                const float dot = wave32_sum(acc);
                const float row_scale = __shfl(my_scale, rr, 32);
                if (lane == 0) {
                    const float sc = dot * row_scale;
                    if (sc > gmax) gmax = sc;
                }
                rp = rp_n;
                #pragma unroll
                for (int p = 0; p < Passes; ++p) cur_w[p] = nxt_w[p];
            }
        }
        if (lane == 0) {
            d_group_max[g] = gmax;
        }
    }
}

__device__ __forceinline__ uint32_t wave32_scan_inc_u32(uint32_t v, int lane) {
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const uint32_t n = __shfl_up(v, d, 32);
        if (lane >= d) v += n;
    }
    return v;
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
    if (isnan(v)) v = -INFINITY;
    if (v == 0.0f) v = 0.0f;  // normalize -0.0f to +0.0f
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
}

// Deterministic 4-pass 8-bit MSB radix-threshold top-n_top selection + n_bg evenly-spaced
// unused background groups (~36 barriers total instead of 1,008).
__global__ __launch_bounds__(256) void q1s_select_top_groups_kernel(
    const float* __restrict__ d_group_max,
    int32_t* __restrict__ d_top_groups,
    int total_groups,
    int n_top,
    int n_bg) {
    __shared__ uint32_t s_key[Exl3Q1sHead::kMaxGroups];
    __shared__ uint8_t s_used[Exl3Q1sHead::kMaxGroups];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wgt[8];
    __shared__ uint32_t s_weq[8];
    __shared__ uint32_t s_cut_bucket;
    __shared__ uint32_t s_cut_above;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    if (total_groups <= 0 || n_top <= 0) {
        return;
    }
    if (n_top >= total_groups) {
        for (int i = tid; i < total_groups; i += 256) {
            d_top_groups[i] = i;
        }
        for (int j = tid; j < n_bg; j += 256) {
            d_top_groups[n_top + j] = -1;
        }
        return;
    }

    for (int i = tid; i < total_groups; i += 256) {
        s_key[i] = float_to_ordered_u32(d_group_max[i]);
        s_used[i] = 0u;
    }
    __syncthreads();

    uint32_t prefix = 0u;
    uint32_t mask = 0u;
    uint32_t rem = static_cast<uint32_t>(n_top);

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
        s_hist[tid] = 0u;
        __syncthreads();

        for (int i = tid; i < total_groups; i += 256) {
            const uint32_t k = s_key[i];
            if ((k & mask) == prefix) {
                atomicAdd(&s_hist[(k >> shift) & 255u], 1u);
            }
        }
        __syncthreads();

        // Reverse inclusive scan (bucket 255 down to 0) across 256 threads.
        const uint32_t rb = static_cast<uint32_t>(255 - tid);
        const uint32_t c = s_hist[rb];
        const uint32_t w_inc = wave32_scan_inc_u32(c, lane);
        if (lane == 31) s_wgt[wave] = w_inc;
        __syncthreads();

        if (wave == 0) {
            const uint32_t wv = (lane < 8) ? s_wgt[lane] : 0u;
            const uint32_t ws = wave32_scan_inc_u32(wv, lane);
            if (lane < 8) s_wgt[lane] = ws;
        }
        __syncthreads();

        const uint32_t inc = ((wave > 0) ? s_wgt[wave - 1] : 0u) + w_inc;
        const uint32_t above = inc - c;
        if (above < rem && inc >= rem) {
            s_cut_bucket = rb;
            s_cut_above = above;
        }
        __syncthreads();

        rem -= s_cut_above;
        prefix |= (s_cut_bucket << shift);
        mask |= (255u << shift);
        __syncthreads();
    }

    const uint32_t thresh = prefix;
    const uint32_t need_eq = rem;
    const uint32_t eq_base_out = static_cast<uint32_t>(n_top) - need_eq;
    uint32_t run_gt = 0u;
    uint32_t run_eq = 0u;
    const uint32_t lane_mask = (1u << lane) - 1u;

    for (int base = 0; base < total_groups; base += 256) {
        const int i = base + tid;
        const bool in_range = (i < total_groups);
        const uint32_t k = in_range ? s_key[i] : 0u;
        const bool is_gt = in_range && (k > thresh);
        const bool is_eq = in_range && (k == thresh);

        const uint32_t m_gt = static_cast<uint32_t>(__ballot(is_gt));
        const uint32_t m_eq = static_cast<uint32_t>(__ballot(is_eq));
        if (lane == 0) {
            s_wgt[wave] = __popc(m_gt);
            s_weq[wave] = __popc(m_eq);
        }
        __syncthreads();

        if (wave == 0) {
            const uint32_t wg = (lane < 8) ? s_wgt[lane] : 0u;
            const uint32_t we = (lane < 8) ? s_weq[lane] : 0u;
            const uint32_t sg = wave32_scan_inc_u32(wg, lane);
            const uint32_t se = wave32_scan_inc_u32(we, lane);
            if (lane < 8) {
                s_wgt[lane] = sg;
                s_weq[lane] = se;
            }
        }
        __syncthreads();

        const uint32_t w_off_gt = (wave > 0) ? s_wgt[wave - 1] : 0u;
        const uint32_t w_off_eq = (wave > 0) ? s_weq[wave - 1] : 0u;
        if (is_gt) {
            const uint32_t pos = run_gt + w_off_gt + __popc(m_gt & lane_mask);
            d_top_groups[pos] = i;
            s_used[i] = 1u;
        } else if (is_eq) {
            const uint32_t pos = run_eq + w_off_eq + __popc(m_eq & lane_mask);
            if (pos < need_eq) {
                d_top_groups[eq_base_out + pos] = i;
                s_used[i] = 1u;
            }
        }
        run_gt += s_wgt[7];
        run_eq += s_weq[7];
        __syncthreads();
    }

    if (tid == 0 && n_bg > 0) {
        for (int j = 0; j < n_bg; ++j) {
            int g = (j * total_groups) / n_bg;
            for (int step = 0; step < total_groups && s_used[g]; ++step) {
                g = (g + 1 == total_groups) ? 0 : (g + 1);
            }
            if (!s_used[g]) {
                s_used[g] = 1u;
                d_top_groups[n_top + j] = g;
            } else {
                d_top_groups[n_top + j] = -1;
            }
        }
    }
}

// Exact EXL3 dot product + H128 + svh + online max/argmax/expsum per 128-row group. Also stores
// the group's 128 logits for q1s_top_cands_kernel.
template <int Bits>
__global__ __launch_bounds__(256) void q1s_rescore_exl3_groups_kernel(
    const uint32_t* __restrict__ packed,
    const uint16_t* __restrict__ svh,
    const _Float16* __restrict__ d_h_rot_f16,
    const int32_t* __restrict__ d_top_groups,
    float* __restrict__ d_blk_max,
    int32_t* __restrict__ d_blk_idx,
    float* __restrict__ d_blk_sum,
    float* __restrict__ d_grp_logits,
    int input,
    int output) {
    extern __shared__ __attribute__((aligned(16))) _Float16 s_x[];
    __shared__ float s_y[128];

    const int b = static_cast<int>(blockIdx.x);
    const int g = d_top_groups[b];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;

    if (g < 0 || g >= output / 128) {
        if (tid == 0) {
            d_blk_max[b] = -INFINITY;
            d_blk_idx[b] = INT_MAX;
            d_blk_sum[b] = 0.0f;
        }
        return;
    }

    const int input4 = input >> 3;  // uint4 holds 8 _Float16 values
    const auto* src4 = reinterpret_cast<const uint4*>(d_h_rot_f16);
    auto* dst4 = reinterpret_cast<uint4*>(s_x);
    for (int i = tid; i < input4; i += 256) {
        dst4[i] = src4[i];
    }
    __syncthreads();

    const int tile_n = __builtin_amdgcn_readfirstlane(g * 8 + wave);
    const int k_tiles = input / 16;
    const int n_tiles = output / 16;
    const size_t tile_stride = static_cast<size_t>(n_tiles) * (Bits * 8);
    const uint32_t* cur_ptr = packed + static_cast<size_t>(tile_n) * (Bits * 8);

    using Reader = strix_trellis::packed_decode::SaddrLane<Bits>;
    auto next = Reader::issue(cur_ptr);
    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (int k = 0; k < k_tiles; ++k) {
        const Reader tile(next);
        const int u_off = k * 8 + (lane & 3);
        const Half2Vec act0 = load_half2_pair(s_x, static_cast<size_t>(u_off));
        const Half2Vec act1 = load_half2_pair(s_x, static_cast<size_t>(u_off + 4));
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
        const int col_base = g * 128;
        float v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = s_y[lane + 32 * j];
        }
        strix_trellis::hadamard128(v);

        float mx = -INFINITY;
        int32_t mi = INT_MAX;
        float sm = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j;
            const float val = v[j] * __half2float(__ushort_as_half(svh[col_base + idx]));
            const int32_t id = col_base + idx;
            d_grp_logits[b * 128 + idx] = val;
            if (!isnan(val)) {
                if (sm == 0.0f || val > mx || (val == mx && id < mi)) {
                    const float sc = (sm == 0.0f) ? 0.0f : ((mx == val) ? 1.0f : __expf(mx - val));
                    sm = 1.0f + sm * sc;
                    mx = val;
                    mi = id;
                } else {
                    const float sc = (val == mx) ? 1.0f : __expf(val - mx);
                    sm += sc;
                }
            }
        }

        // Wave32 online reduction matching argmax_conf_stage1_kernel.
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float m2 = __shfl_down(mx, off, 32);
            const int32_t i2 = __shfl_down(mi, off, 32);
            const float s2 = __shfl_down(sm, off, 32);
            if (lane < off && s2 > 0.0f) {
                if (sm == 0.0f || m2 > mx || (m2 == mx && i2 < mi)) {
                    const float sc = (sm == 0.0f) ? 0.0f : ((mx == m2) ? 1.0f : __expf(mx - m2));
                    sm = s2 + sm * sc;
                    mx = m2;
                    mi = i2;
                } else {
                    const float sc = (m2 == mx) ? 1.0f : __expf(m2 - mx);
                    sm += s2 * sc;
                }
            }
        }
        if (lane == 0) {
            d_blk_max[b] = mx;
            d_blk_idx[b] = mi;
            d_blk_sum[b] = sm;
        }
    }
}

__global__ __launch_bounds__(128) void q1s_reduce_final_kernel(
    const float* __restrict__ d_blk_max,
    const int32_t* __restrict__ d_blk_idx,
    const float* __restrict__ d_blk_sum,
    int n_top,
    int n_bg,
    int total_groups,
    int32_t* __restrict__ d_out_id,
    float* __restrict__ d_out_prob,
    float* __restrict__ d_out_max,
    float* __restrict__ d_out_sum) {
    static_assert(Exl3Q1sHead::kRescoreGroups <= 128,
                  "q1s_reduce_final_kernel shared arrays support at most 128 rescored groups");
    __shared__ float sm[128];
    __shared__ int32_t si[128];
    __shared__ int32_t ssrc[128];
    __shared__ float s_top[128];
    __shared__ float s_bg[128];

    const int tid = static_cast<int>(threadIdx.x);
    const int n_total = n_top + n_bg;
    if (tid < n_total && d_blk_sum[tid] > 0.0f) {
        sm[tid] = d_blk_max[tid];
        si[tid] = d_blk_idx[tid];
        ssrc[tid] = tid;
    } else {
        sm[tid] = -INFINITY;
        si[tid] = INT_MAX;
        ssrc[tid] = -1;
    }
    __syncthreads();

    for (unsigned off = 64; off > 0; off >>= 1) {
        if (tid < static_cast<int>(off)) {
            const int32_t src2 = ssrc[tid + off];
            const int32_t src1 = ssrc[tid];
            if (src2 >= 0) {
                const float m2 = sm[tid + off];
                const int32_t i2 = si[tid + off];
                const float m1 = sm[tid];
                const int32_t i1 = si[tid];
                if (src1 < 0 || m2 > m1 || (m2 == m1 && i2 < i1)) {
                    sm[tid] = m2;
                    si[tid] = i2;
                    ssrc[tid] = src2;
                }
            }
        }
        __syncthreads();
    }

    const float gmax = sm[0];
    const int32_t gidx = si[0];
    const int32_t gsrc = ssrc[0];
    const bool g_from_bg = (gsrc >= n_top);

    float contrib = 0.0f;
    if (tid < n_total && gsrc >= 0 && d_blk_sum[tid] > 0.0f) {
        const float bm = d_blk_max[tid];
        const float sc = (bm == gmax) ? 1.0f : __expf(bm - gmax);
        contrib = d_blk_sum[tid] * sc;
    }
    s_top[tid] = (tid < n_top) ? contrib : 0.0f;
    s_bg[tid] = (tid >= n_top && tid < n_total) ? contrib : 0.0f;
    __syncthreads();

    for (unsigned off = 64; off > 0; off >>= 1) {
        if (tid < static_cast<int>(off)) {
            s_top[tid] += s_top[tid + off];
            s_bg[tid] += s_bg[tid + off];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float z_total = s_top[0];
        if (n_bg > 0) {
            const float bg_scale = static_cast<float>(total_groups - n_top) / static_cast<float>(n_bg);
            if (g_from_bg) {
                z_total += 1.0f + fmaxf(0.0f, s_bg[0] - 1.0f) * bg_scale;
            } else {
                z_total += s_bg[0] * bg_scale;
            }
        }
        const bool valid = (z_total > 0.0f && gidx != INT_MAX);
        *d_out_id = valid ? gidx : 0;
        *d_out_prob = (z_total > 0.0f && isfinite(z_total)) ? fminf(1.0f, 1.0f / z_total) : 0.0f;
        if (d_out_max != nullptr) {
            *d_out_max = valid ? gmax : -INFINITY;
        }
        if (d_out_sum != nullptr) {
            *d_out_sum = (z_total > 0.0f && isfinite(z_total)) ? z_total : 0.0f;
        }
    }
}

// Order of the draft candidates: descending logit, equal logits by ascending row. Row INT_MAX
// marks an empty slot and loses against everything.
__device__ __forceinline__ bool q1s_cand_better(float va, int32_t ia, float vb, int32_t ib) {
    return ia != INT_MAX && (ib == INT_MAX || va > vb || (va == vb && ia < ib));
}

// The kTopCands best rows of the rescored groups. All of them lie in the kTopCands groups with
// the largest maxima: a row of any other group is beaten by the maximum of each of those.
__global__ __launch_bounds__(256) void q1s_top_cands_kernel(
    const float* __restrict__ d_blk_max,
    const float* __restrict__ d_blk_sum,
    const int32_t* __restrict__ d_top_groups,
    const float* __restrict__ d_grp_logits,
    int n_groups,
    Q1sCand* __restrict__ d_out) {
    constexpr int kC = Exl3Q1sHead::kTopCands;
    constexpr int kRowsPerThread = kC * 128 / 256;
    static_assert(Exl3Q1sHead::kRescoreGroups <= 128 && kC % 2 == 0);
    __shared__ float s_max[128];
    __shared__ int32_t s_grp[128];  // row group of a block, INT_MAX if it has no logits
    __shared__ int32_t s_pick[kC];  // blocks by descending maximum, -1 if there are fewer
    __shared__ float s_v[kC][8];    // best remaining row of each wave, per round
    __shared__ int32_t s_i[kC][8];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    if (tid < 128) {
        const bool valid = tid < n_groups && d_blk_sum[tid] > 0.0f;
        s_max[tid] = valid ? d_blk_max[tid] : -INFINITY;
        s_grp[tid] = valid ? d_top_groups[tid] : INT_MAX;
    }
    if (tid < kC) s_pick[tid] = -1;
    __syncthreads();

    // The groups are distinct, so every valid block has its own rank.
    if (tid < 128 && s_grp[tid] != INT_MAX) {
        const float m = s_max[tid];
        const int32_t g = s_grp[tid];
        int rank = 0;
        for (int j = 0; j < 128; ++j) {
            rank += q1s_cand_better(s_max[j], s_grp[j], m, g) ? 1 : 0;
        }
        if (rank < kC) s_pick[rank] = tid;
    }
    __syncthreads();

    // Each thread holds one row of every second picked group.
    const int row = tid & 127;
    float v[kRowsPerThread];
    int32_t id[kRowsPerThread];
    #pragma unroll
    for (int i = 0; i < kRowsPerThread; ++i) {
        const int blk = s_pick[2 * i + (tid >> 7)];
        v[i] = -INFINITY;
        id[i] = INT_MAX;
        if (blk >= 0) {
            const float x = d_grp_logits[blk * 128 + row];
            if (!isnan(x)) {
                v[i] = x;
                id[i] = s_grp[blk] * 128 + row;
            }
        }
    }
    float best_v = -INFINITY;
    int32_t best_i = INT_MAX;
    auto find_best = [&]() {
        best_v = -INFINITY;
        best_i = INT_MAX;
        #pragma unroll
        for (int i = 0; i < kRowsPerThread; ++i) {
            if (q1s_cand_better(v[i], id[i], best_v, best_i)) {
                best_v = v[i];
                best_i = id[i];
            }
        }
    };
    find_best();

    for (int r = 0; r < kC; ++r) {
        float wv = best_v;
        int32_t wi = best_i;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float v2 = __shfl_down(wv, off, 32);
            const int32_t i2 = __shfl_down(wi, off, 32);
            if (lane < off && q1s_cand_better(v2, i2, wv, wi)) {
                wv = v2;
                wi = i2;
            }
        }
        if (lane == 0) {
            s_v[r][wave] = wv;
            s_i[r][wave] = wi;
        }
        __syncthreads();
        wv = s_v[r][0];
        wi = s_i[r][0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float v2 = s_v[r][w];
            const int32_t i2 = s_i[r][w];
            if (q1s_cand_better(v2, i2, wv, wi)) {
                wv = v2;
                wi = i2;
            }
        }
        if (tid == 0) d_out[r] = Q1sCand{wi == INT_MAX ? -1 : wi, wv};
        if (wi != INT_MAX && wi == best_i) {
            // This thread's row won the round: drop it.
            #pragma unroll
            for (int i = 0; i < kRowsPerThread; ++i) {
                if (id[i] == wi) id[i] = INT_MAX;
            }
            find_best();
        }
    }
}

template <typename T>
bool alloc_q1s_dev(T*& ptr, size_t count, uint64_t& counter, std::string& err, bool* out_oom) {
    ptr = nullptr;
    const size_t bytes = count * sizeof(T);
    const hipError_t rc = hipMalloc(&ptr, bytes);
    if (rc != hipSuccess) {
        if (out_oom && (rc == hipErrorOutOfMemory || rc == hipErrorMemoryAllocation)) {
            *out_oom = true;
        }
        err = std::string("q1s hipMalloc failed: ") + hipGetErrorString(rc);
        return false;
    }
    counter += bytes;
    return true;
}

}  // namespace

void Exl3Q1sHead::release() noexcept {
    if (d_q1s_bits) (void)hipFree(d_q1s_bits);
    if (d_q1s_scales) (void)hipFree(d_q1s_scales);
    if (d_h_rot_f16) (void)hipFree(d_h_rot_f16);
    if (d_h_rot_f32) (void)hipFree(d_h_rot_f32);
    if (d_group_max) (void)hipFree(d_group_max);
    if (d_top_groups) (void)hipFree(d_top_groups);
    if (d_blk_max) (void)hipFree(d_blk_max);
    if (d_blk_idx) (void)hipFree(d_blk_idx);
    if (d_blk_sum) (void)hipFree(d_blk_sum);
    if (d_grp_logits) (void)hipFree(d_grp_logits);
    if (d_top_cands) (void)hipFree(d_top_cands);
    d_q1s_bits = nullptr;
    d_q1s_scales = nullptr;
    d_h_rot_f16 = nullptr;
    d_h_rot_f32 = nullptr;
    d_group_max = nullptr;
    d_top_groups = nullptr;
    d_blk_max = nullptr;
    d_blk_idx = nullptr;
    d_blk_sum = nullptr;
    d_grp_logits = nullptr;
    d_top_cands = nullptr;
    trellis = nullptr;
    suh = nullptr;
    svh = nullptr;
    input = 0;
    output = 0;
    bits = 0;
    total_groups = 0;
    n_top = 0;
    n_bg = 0;
    n_groups = 0;
    q1s_bytes = 0;
    rescore_bytes = 0;
    scratch_bytes = 0;
}

bool build_exl3_q1s_head(strix_weights lm_head,
                         hipStream_t stream,
                         Exl3Q1sHead& out,
                         std::string& err,
                         bool* out_oom) {
    out.release();
    err.clear();
    if (out_oom) *out_oom = false;
    strix_trellis::DeviceWeights w{};
    if (!strix_trellis::get_device_weights(lm_head, w)) {
        return false;
    }
    const int total_groups = w.output / 128;
    const bool eligible =
        w.trellis && w.suh && w.svh && !w.bias &&
        w.codebook == static_cast<int>(STRIX_CODEBOOK_MUL1) &&
        w.bits >= 2 && w.bits <= 8 &&
        // Up to 6 shortlist passes (192 words): 48 KiB LUT, covers NemoChonk-Flash's D=5632.
        w.input >= 128 && w.input <= 6144 && (w.input % 128) == 0 &&
        w.output >= 128 && (w.output % 128) == 0 &&
        total_groups <= Exl3Q1sHead::kMaxGroups;
    if (!eligible) {
        return false;
    }

    const size_t q1s_bit_words = static_cast<size_t>(w.output) * static_cast<size_t>(w.input / 32);
    if (!alloc_q1s_dev(out.d_q1s_bits, q1s_bit_words, out.q1s_bytes, err, out_oom) ||
        !alloc_q1s_dev(out.d_q1s_scales, static_cast<size_t>(w.output), out.q1s_bytes, err, out_oom) ||
        !alloc_q1s_dev(out.d_h_rot_f16, static_cast<size_t>(w.input), out.scratch_bytes, err, out_oom) ||
        !alloc_q1s_dev(out.d_h_rot_f32, static_cast<size_t>(w.input), out.scratch_bytes, err, out_oom) ||
        !alloc_q1s_dev(out.d_group_max, static_cast<size_t>(total_groups), out.scratch_bytes, err, out_oom) ||
        !alloc_q1s_dev(out.d_top_groups, Exl3Q1sHead::kRescoreGroups, out.scratch_bytes, err, out_oom) ||
        !alloc_q1s_dev(out.d_blk_max, Exl3Q1sHead::kRescoreGroups, out.scratch_bytes, err, out_oom) ||
        !alloc_q1s_dev(out.d_blk_idx, Exl3Q1sHead::kRescoreGroups, out.scratch_bytes, err, out_oom) ||
        !alloc_q1s_dev(out.d_blk_sum, Exl3Q1sHead::kRescoreGroups, out.scratch_bytes, err, out_oom) ||
        !alloc_q1s_dev(out.d_grp_logits, static_cast<size_t>(Exl3Q1sHead::kRescoreGroups) * 128u,
                       out.scratch_bytes, err, out_oom) ||
        !alloc_q1s_dev(out.d_top_cands, Exl3Q1sHead::kTopCands, out.scratch_bytes, err, out_oom)) {
        out.release();
        return false;
    }

    const dim3 grid(static_cast<unsigned>(total_groups));
    const dim3 block(256);
    #define LAUNCH_Q1S_BUILD(B) \
        case B: q1s_build_kernel<B><<<grid, block, 0, stream>>>(w.trellis, w.svh, out.d_q1s_bits, out.d_q1s_scales, w.input, w.output); break
    switch (w.bits) {
        LAUNCH_Q1S_BUILD(2);
        LAUNCH_Q1S_BUILD(3);
        LAUNCH_Q1S_BUILD(4);
        LAUNCH_Q1S_BUILD(5);
        LAUNCH_Q1S_BUILD(6);
        LAUNCH_Q1S_BUILD(7);
        LAUNCH_Q1S_BUILD(8);
        default:
            out.release();
            err = "unsupported Q1S bit width";
            return false;
    }
    #undef LAUNCH_Q1S_BUILD

    hipError_t rc = hipGetLastError();
    if (rc == hipSuccess) rc = hipStreamSynchronize(stream);
    if (rc != hipSuccess) {
        if (out_oom && (rc == hipErrorOutOfMemory || rc == hipErrorMemoryAllocation)) {
            *out_oom = true;
        }
        out.release();
        err = std::string("q1s_build_kernel failed: ") + hipGetErrorString(rc);
        return false;
    }

    out.trellis = w.trellis;
    out.suh = w.suh;
    out.svh = w.svh;
    out.input = w.input;
    out.output = w.output;
    out.bits = w.bits;
    out.total_groups = total_groups;
    out.n_top = std::min(Exl3Q1sHead::kTopGroups, total_groups);
    out.n_bg = std::min(Exl3Q1sHead::kBgGroups, total_groups - out.n_top);
    out.n_groups = out.n_top + out.n_bg;
    const uint64_t group_trellis_bytes =
        static_cast<uint64_t>(w.input / 16) * 8u * static_cast<uint64_t>(w.bits * 8) * sizeof(uint32_t);
    out.rescore_bytes = static_cast<uint64_t>(out.n_groups) * (group_trellis_bytes + 128u * 2u);
    return true;
}

bool launch_exl3_q1s_draft_head(const Exl3Q1sHead& head,
                                const float* d_h,
                                int32_t* d_out_id,
                                float* d_out_prob,
                                hipStream_t stream,
                                float* d_out_max,
                                float* d_out_sum) {
    if (!head.ready() || !d_h || !d_out_id || !d_out_prob) {
        return false;
    }
    q1s_prep_h_kernel<<<dim3(static_cast<unsigned>(head.input / 128)), dim3(32), 0, stream>>>(
        d_h, head.suh, head.d_h_rot_f32, head.d_h_rot_f16, head.input);
    if (hipGetLastError() != hipSuccess) return false;

    const int words_per_row = head.input >> 5;
    const int passes = (words_per_row + 31) / 32;
    const bool exact_passes = (words_per_row == passes * 32);
    const int n_wgs = std::min(Exl3Q1sHead::kShortlistWgs, (head.total_groups + 7) / 8);
    const size_t lut_bytes = static_cast<size_t>(passes) * 8u * 16u * 32u * sizeof(_Float16);
    #define LAUNCH_Q1S_SHORTLIST(P) \
        case P: \
            if (exact_passes) { \
                q1s_shortlist_kernel<P, true><<<dim3(static_cast<unsigned>(n_wgs)), dim3(256), lut_bytes, stream>>>( \
                    head.d_q1s_bits, head.d_q1s_scales, head.d_h_rot_f32, head.d_group_max, \
                    head.input, head.total_groups); \
            } else { \
                q1s_shortlist_kernel<P, false><<<dim3(static_cast<unsigned>(n_wgs)), dim3(256), lut_bytes, stream>>>( \
                    head.d_q1s_bits, head.d_q1s_scales, head.d_h_rot_f32, head.d_group_max, \
                    head.input, head.total_groups); \
            } \
            break
    switch (passes) {
        LAUNCH_Q1S_SHORTLIST(1);
        LAUNCH_Q1S_SHORTLIST(2);
        LAUNCH_Q1S_SHORTLIST(3);
        LAUNCH_Q1S_SHORTLIST(4);
        LAUNCH_Q1S_SHORTLIST(5);
        LAUNCH_Q1S_SHORTLIST(6);
        default:
            return false;
    }
    #undef LAUNCH_Q1S_SHORTLIST
    if (hipGetLastError() != hipSuccess) return false;

    q1s_select_top_groups_kernel<<<dim3(1), dim3(256), 0, stream>>>(
        head.d_group_max, head.d_top_groups, head.total_groups, head.n_top, head.n_bg);
    if (hipGetLastError() != hipSuccess) return false;

    const size_t sx_bytes = static_cast<size_t>(head.input) * sizeof(_Float16);
    const dim3 rgrid(static_cast<unsigned>(head.n_groups));
    const dim3 rblock(256);
    #define LAUNCH_Q1S_RESCORE(B) \
        case B: q1s_rescore_exl3_groups_kernel<B><<<rgrid, rblock, sx_bytes, stream>>>( \
            head.trellis, head.svh, head.d_h_rot_f16, head.d_top_groups, \
            head.d_blk_max, head.d_blk_idx, head.d_blk_sum, head.d_grp_logits, \
            head.input, head.output); break
    switch (head.bits) {
        LAUNCH_Q1S_RESCORE(2);
        LAUNCH_Q1S_RESCORE(3);
        LAUNCH_Q1S_RESCORE(4);
        LAUNCH_Q1S_RESCORE(5);
        LAUNCH_Q1S_RESCORE(6);
        LAUNCH_Q1S_RESCORE(7);
        LAUNCH_Q1S_RESCORE(8);
        default:
            return false;
    }
    #undef LAUNCH_Q1S_RESCORE
    if (hipGetLastError() != hipSuccess) return false;

    q1s_reduce_final_kernel<<<dim3(1), dim3(128), 0, stream>>>(
        head.d_blk_max, head.d_blk_idx, head.d_blk_sum,
        head.n_top, head.n_bg, head.total_groups, d_out_id, d_out_prob, d_out_max, d_out_sum);
    return hipGetLastError() == hipSuccess;
}

bool launch_exl3_q1s_top_cands(const Exl3Q1sHead& head, hipStream_t stream) {
    if (!head.ready()) return false;
    q1s_top_cands_kernel<<<dim3(1), dim3(256), 0, stream>>>(
        head.d_blk_max, head.d_blk_sum, head.d_top_groups, head.d_grp_logits, head.n_groups,
        head.d_top_cands);
    return hipGetLastError() == hipSuccess;
}

}  // namespace spule::kernels
