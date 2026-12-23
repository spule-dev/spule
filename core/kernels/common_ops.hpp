// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_KERNELS_COMMON_OPS_HPP
#define SPULE_KERNELS_COMMON_OPS_HPP

#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime.h>

namespace spule::kernels {

// Host helper converting WideResidual logit triplets into read/write weights
// and diagonal 3x3 retention mix matrix:
//   read_w[i]  = sigmoid(read_logit[i])
//   write_w[i] = 2 * sigmoid(write_logit[i])
//   gamma[i]   = 1 - max_forget * sigmoid(-retention_logit[i])
//   mix_3x3    = diag(gamma[0], gamma[1], gamma[2])
void compute_hc_params(const float read_logit[3],
                       const float write_logit[3],
                       const float retention_logit[3],
                       float max_forget,
                       float read_w[3],
                       float write_w[3],
                       float mix_3x3[9]);

// Pure-HIP FP16-weight x FP32-activation linear layer:
//   d_w_f16: [out_dim, in_dim] row-major IEEE FP16
//   d_x:     [n_tokens, in_dim] row-major FP32
//   d_y:     [n_tokens, out_dim] row-major FP32
// If add_to_y is true, accumulates into d_y. Uses Wave32 coalesced uint4/float4
// loads with FP32 fmaf accumulation and a scalar tail fallback.
bool launch_f16_linear(const uint16_t* d_w_f16,
                       const float* d_x,
                       float* d_y,
                       int n_tokens,
                       int in_dim,
                       int out_dim,
                       bool add_to_y,
                       hipStream_t stream);

// Fused dual-output FP16 linear sharing d_x and contiguous [out_a + out_b, in_dim] weights:
//   d_y_a[t, 0..out_a-1] = d_x[t] @ d_w_ab[0..out_a-1]^T
//   d_y_b[t, 0..out_b-1] = d_x[t] @ d_w_ab[out_a..out_a+out_b-1]^T
bool launch_f16_linear_dual(const uint16_t* d_w_ab_f16,
                            const float* d_x,
                            float* d_y_a,
                            float* d_y_b,
                            int n_tokens,
                            int in_dim,
                            int out_a,
                            int out_b,
                            hipStream_t stream);

// ---------------- 3-Stream Hyper-Connections & Norms ----------------

// Replicates x [n_tokens, d] into streams [n_tokens, 3, d].
bool launch_hc_init_streams(const float* x,
                            float* streams,
                            int n_tokens,
                            int d,
                            hipStream_t stream);

// Fused: s[t, d] = sum_{k=0..2} hc_w[k] * streams[t, k, d], then RMSNorm -> out[t, d].
bool launch_hc_read_rmsnorm(const float* streams,
                            const float* hc_w,
                            const float* norm_w,
                            float* out,
                            int n_tokens,
                            int d,
                            float eps,
                            hipStream_t stream);

// Fused dual read+RMSNorm: reads streams[t, 0..2, d] once for two branches.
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
                                 hipStream_t stream);

// In-place: streams[t, i, d] = sum_j mix[i*3+j]*streams[t, j, d] + hc_w[i]*update[t, d].
bool launch_hc_write(float* streams,
                     const float* mix_3x3,
                     const float* hc_w,
                     const float* update,
                     int n_tokens,
                     int d,
                     hipStream_t stream);

// Fused HcWrite + HcReadRmsNorm without DRAM round-trip.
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
                                  hipStream_t stream);

// Fused HcWrite + HcReadRmsNormPair for MoE layer boundaries.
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
                                       hipStream_t stream);

// Widest hidden size of the BF16 hyper-connection stream kernels (256 threads x 6 float4).
inline constexpr int kHcBf16MaxHidden = 6144;

// BF16 wide-residual stream variants (residual_in_fp32=false) for prefill bandwidth reduction.
// All HC mixing, writing, reading, and RMSNorm stay in FP32 registers; only streams [n_tokens, 3, d]
// are stored in BF16 (half the DRAM traffic). Requires (d & 7) == 0, d <= kHcBf16MaxHidden, 16B alignment.
bool launch_hc_init_streams_bf16(const float* x,
                                 uint16_t* streams_bf16,
                                 int n_tokens,
                                 int d,
                                 hipStream_t stream);
bool launch_hc_read_rmsnorm_bf16(const uint16_t* streams_bf16,
                                 const float* hc_w,
                                 const float* norm_w,
                                 float* out,
                                 int n_tokens,
                                 int d,
                                 float eps,
                                 hipStream_t stream);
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
                                      hipStream_t stream);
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
                                       hipStream_t stream);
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
                                            hipStream_t stream);

// Standard RMSNorm: out[t, d] = x[t, d] * rsqrt(mean(x^2) + eps) * w[d].
bool launch_rmsnorm(const float* x,
                    const float* w,
                    float* out,
                    int n_tokens,
                    int d,
                    float eps,
                    hipStream_t stream);

// Full-vector RMSNorm over [n_tokens, d] writing only contiguous slice
// [slice_off .. slice_off + slice_len) into out[n_tokens, slice_len].
bool launch_rmsnorm_slice(const float* x,
                          const float* w,
                          float* out,
                          int n_tokens,
                          int d,
                          int slice_off,
                          int slice_len,
                          float eps,
                          hipStream_t stream);

// Standard LayerNorm (with weight + optional bias): out = (x - mean) * rsqrt(var + eps) * w + b.
bool launch_layernorm(const float* x,
                      const float* w,
                      const float* b,
                      float* out,
                      int n_tokens,
                      int d,
                      float eps,
                      hipStream_t stream);

// Elementwise Clamped Squared ReLU: y = (max(0, clamp_limit * tanh(x / clamp_limit)))^2.
bool launch_clamped_relu_sqr(const float* x,
                             float* y,
                             std::size_t n,
                             float clamp_limit,
                             hipStream_t stream);

// Elementwise residual add: out[i] = a[i] + b[i].
bool launch_add_f32(const float* a,
                    const float* b,
                    float* out,
                    std::size_t n,
                    hipStream_t stream);

// Fused residual add + RMSNorm: s = a + b; optional out_sum = s; out_norm = rmsnorm(s, w).
// Exact in-place aliases (out_sum == a/b, out_norm == a/b) are supported;
// out_sum overlapping out_norm, partial non-identical overlaps with a/b, or
// outputs overlapping w are rejected (returns false).
bool launch_add_rmsnorm(const float* a,
                        const float* b,
                        const float* w,
                        float* out_sum,
                        float* out_norm,
                        int n_tokens,
                        int d,
                        float eps,
                        hipStream_t stream);

// Fused MTP post-attention norms (n_tokens == 1):
//   out_res = x + upd; out_ffn = rmsnorm(out_res, ffn_norm_w); out_shortcut = rmsnorm(x, shortcut_norm_w).
// Outputs {out_res, out_ffn, out_shortcut} must be mutually disjoint and must
// not overlap {x, ffn_norm_w, shortcut_norm_w}; exact alias out_res == upd is
// allowed, while out_ffn/out_shortcut overlapping upd or partial overlaps are
// rejected (returns false).
bool launch_mtp_post_attn_norms(const float* x,
                                const float* upd,
                                const float* ffn_norm_w,
                                const float* shortcut_norm_w,
                                float* out_res,
                                float* out_ffn,
                                float* out_shortcut,
                                int d,
                                float eps,
                                hipStream_t stream);

// Concatenates pre_fc_norm_embedding(e) [N, D] and pre_fc_norm_hidden(h) [N, D] -> out [N, 2*D].
bool launch_mtp_concat_norms(const float* e,
                             const float* enorm_w,
                             const float* h,
                             const float* hnorm_w,
                             float* out_2d,
                             int n_tokens,
                             int d,
                             float eps,
                             hipStream_t stream);

// Sigmoid router with optional bias in logit or score space, Top-K selection,
// optional renormalization, and weights_scale multiplier.
// logits: [n_tokens, n_experts] F32, exp_probs_b: [n_experts] F32 (nullable).
// Outputs: topk_ids [n_tokens, top_k] int32, topk_weights [n_tokens, top_k] F32.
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
                           hipStream_t stream);

// Single-pass GPU argmax + top-1 softmax probability over logits [vocab_size].
struct ArgmaxScratch {
    static constexpr int kBlocks = 256;
    float* block_max{nullptr};       // [kBlocks]
    std::int32_t* block_idx{nullptr};  // [kBlocks]
    float* block_sum{nullptr};       // [kBlocks]
    std::int32_t* out_id{nullptr};   // [1]
    float* out_prob{nullptr};        // [1]
    float* out_max{nullptr};         // optional [1] max logit (for TP>1 merge)
    float* out_sum{nullptr};         // optional [1] sum(exp(v - max)) (for TP>1 merge)
};

bool launch_argmax_confidence(const float* logits,
                              int vocab_size,
                              const ArgmaxScratch& scratch,
                              hipStream_t stream);

// One min_p sampling candidate: global token ID and raw logit. In the output of
// launch_min_p_candidates, entry 0 of each row block holds the row's candidate count in `id`.
struct MinPCand {
    std::uint32_t id;
    float logit;
};

constexpr int kMinPMaxRows = 8;

// Per-row filter of launch_min_p_candidates.
struct MinPRows {
    float thresh[kMinPMaxRows];        // keep entries with logit >= thresh (never NaN)
    std::int32_t force[kMinPMaxRows];  // local index that is always kept (the arg-max), or -1
};

// For each of n_rows rows of logits (row_stride floats apart, vocab entries each), writes every
// entry with logit >= rows.thresh[r], or index == rows.force[r], as {id_base + index, logit}
// into out[r * (cap + 1) + 1 ...], in no particular order, and the number of such entries into
// out[r * (cap + 1)].id. The count may exceed cap; only the first cap entries are written.
// The count entries must be zero on entry. A force index outside [0, vocab) keeps nothing extra;
// id_base + vocab must not exceed 2^32.
bool launch_min_p_candidates(const float* logits,
                             int vocab,
                             std::size_t row_stride,
                             int n_rows,
                             const MinPRows& rows,
                             std::uint32_t id_base,
                             std::uint32_t cap,
                             MinPCand* out,
                             hipStream_t stream);

}  // namespace spule::kernels

#endif  // SPULE_KERNELS_COMMON_OPS_HPP
