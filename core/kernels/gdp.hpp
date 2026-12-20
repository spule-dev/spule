// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_KERNELS_GDP_HPP
#define SPULE_KERNELS_GDP_HPP

#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime.h>

namespace spule::kernels {

// Workspace for chunkwise-parallel GDP prefill recurrence (C_tok = 16, B = 48).
struct GdpChunkScratch {
    static constexpr int kChunkTokens = 16;
    static constexpr int kChunkSub = 48;  // 3 * kChunkTokens
    float* u{nullptr};             // [n_heads * max_chunks, 48, 64] F32
    std::uint16_t* w{nullptr};     // [n_heads * max_chunks, 48, 128] BF16
    std::uint16_t* k_t{nullptr};   // [n_heads * max_chunks, 128, 48] BF16 (K_tilde^T)
    std::uint16_t* q_d{nullptr};   // [n_heads * max_chunks, 16, 128] BF16 (Q_dec)
    std::uint16_t* a_qk{nullptr};  // [n_heads * max_chunks, 16, 48] BF16
    float* g_end{nullptr};         // [n_heads * max_chunks] F32
    int max_chunks{0};
};

// Sets *dst = val asynchronously on stream (1-thread GPU write, zero host-stack hazard).
// Used to rebind shared engine-owned HIP graphs to a session's contiguous GDP state blob.
// Precondition: when val != nullptr, val must be 16-byte aligned (required for indirect float4
// access in launch_gdp_recurrence).
bool launch_set_ptr(float** dst, float* val, hipStream_t stream);

// Concatenates q [N, q_dim], k [N, k_dim], v [N, v_dim] -> channels = q_dim+k_dim+v_dim,
// runs depthwise causal Conv1d (conv_k == 4) with conv_state [3, channels], updates
// conv_state in-place when update_state == true, and applies SiLU -> mixed_out [N, channels].
// conv_w: [channels, 4] F32 (contiguous per channel).
// If step_conv_out != nullptr, saves post-token conv_state[t, 3, channels] for rollback
// (skipping t == n_tokens - 1 when update_state == true, since conv_state already holds it).
// If step_mixed_out != nullptr and n_tokens > 2, saves post-conv mixed_out for replay
// tokens t in [1, n_tokens - 2] at layout [n_tokens - 2, channels].
// If conv_state_base != nullptr, resolves conv_state at execution time as
// (*conv_state_base) + conv_state_offset (offset in float elements) and bypasses the 2D tiled
// prefill path. At least one of conv_state or conv_state_base must be non-null.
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
                            float* step_conv_out = nullptr,
                            float* step_mixed_out = nullptr,
                            float* const* conv_state_base = nullptr,
                            std::size_t conv_state_offset = 0);

// Prefill BF16-input variant of launch_gdp_conv1d_silu (q/k/v stored as uint16_t BF16).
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
                                 hipStream_t stream);

// Register-resident Householder Gated DeltaProduct recurrence (d_state == 128).
// Uses HuggingFace axis order (head before Householder):
//   q:         [n_tokens, n_heads, d_state]
//   k:         [n_tokens, n_heads, n_householder, d_state]
//   v:         [n_tokens, n_heads, n_householder, v_head_dim]
//   beta_proj: [n_tokens, n_heads, n_householder]
//   alpha_proj:[n_tokens, n_heads]
//   ssm_a:     [n_heads] — IMPORTANT: must be precomputed as -expf(A_log[hi]) at load time!
//   ssm_dt_b:  [n_heads] (dt_bias)
//   ssm_state: [n_heads, d_state, v_head_dim] F32
//   out:       [n_tokens, n_heads, v_head_dim] F32
// If decay_min < 0.0f, clamps log-decay g to [decay_min, 0.0f].
// If step_ssm_out != nullptr, saves post-token ssm_state[t, H, D, V] for O(1) rollback
// (skipping t == n_tokens - 1 when update_state == true, since ssm_state already holds it).
// If snapshot_first_only == true (with step_ssm_out != nullptr), saves only the post-t=0
// snapshot [H, D, V] and, when n_tokens > 2, optionally records step_alpha_out [n_tokens-2, H]
// and step_beta_out [n_tokens-2, H, P] for tokens t in [1, n_tokens - 2] so rollback can replay.
// If chunk_scratch != nullptr and n_tokens >= 16 (with step_ssm_out/step_alpha_out/step_beta_out
// all nullptr, n_householder == 3, v_head_dim == 64 on gfx11*), uses chunkwise-parallel WY + WMMA.
// If ssm_state_base != nullptr, resolves ssm_state at execution time as
// (*ssm_state_base) + ssm_state_offset (offset in float elements; *ssm_state_base must be
// 16-byte aligned when (ssm_state_offset & 3) == 0) and bypasses chunkwise-parallel WY.
// At least one of ssm_state or ssm_state_base must be non-null.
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
                           float* step_ssm_out = nullptr,
                           const GdpChunkScratch* chunk_scratch = nullptr,
                           bool snapshot_first_only = false,
                           float* step_alpha_out = nullptr,
                           float* step_beta_out = nullptr,
                           float* const* ssm_state_base = nullptr,
                           std::size_t ssm_state_offset = 0);

// Fused: out = out * silu(gate), then per-head RMSNorm(v_head_dim, eps) * ssm_norm[H, V].
bool launch_gdp_gate_rmsnorm(float* out,
                             const float* gate,
                             const float* ssm_norm,
                             int n_tokens,
                             int n_heads,
                             int v_head_dim,
                             float eps,
                             hipStream_t stream);

// Fused prefill prologue for o_proj: reads FP32 out [n_tokens, H*64] and FP32 or BF16 gate,
// applies out * silu(gate) -> per-head RMSNorm(64, eps) * ssm_norm -> * o_proj_suh -> hadamard128
// and writes pre-transformed FP16 directly to out_f16 [n_tokens, H*64] (requires v_head_dim == 64
// and even n_heads). Bit-identical to gdp_gate_rmsnorm + strix_trellis input_transform.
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
                                          hipStream_t stream);

}  // namespace spule::kernels

#endif  // SPULE_KERNELS_GDP_HPP
