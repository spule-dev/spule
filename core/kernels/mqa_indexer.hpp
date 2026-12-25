// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_KERNELS_MQA_INDEXER_HPP
#define SPULE_KERNELS_MQA_INDEXER_HPP

#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime.h>

namespace spule::kernels {

// Native FP8 (E4M3 + UE8M0) KV & Lightning Indexer-K row layouts.
constexpr std::size_t kFp8KvRowBytes = 528;   // 256B K + 256B V (E4M3) + 16B float4 UE8M0 scales
constexpr std::size_t kFp8IdxRowBytes = 132;  // 128B K_idx (E4M3) + 4B float UE8M0 scale

// Decode attention over up to kMaxTokens rows: partial sums over kChunkKeys keys each, then a merge.
// The chunks have one size for every number of rows and keys: other chunks round differently, and a
// token's logits would depend on how many MTP drafts are verified with it.
struct MqaSplitScratch {
    static constexpr int kMaxTokens = 8;
    static constexpr int kMaxChunks = 32;
    static constexpr int kChunkKeys = 64;
    static constexpr int kHeads = 32;  // widest row (NemoChonk-Flash at TP=1)
    static constexpr int kHeadDim = 256;
    float* buf{nullptr};
    static constexpr std::size_t Elems() noexcept {
        return static_cast<std::size_t>(kMaxTokens) * kMaxChunks * kHeads * (kHeadDim + 2);
    }
};

// Appends K/V [n_tokens, head_dim] F32 into FP16 cache [max_ctx, head_dim].
bool launch_kv_cache_append_fp16(const float* k_in,
                                 const float* v_in,
                                 std::uint16_t* k_cache,
                                 std::uint16_t* v_cache,
                                 int pos0,
                                 int n_tokens,
                                 int head_dim,
                                 hipStream_t stream);

// Appends K/V [n_tokens, 256] F32 into FP8 cache (528 B/tok).
bool launch_kv_cache_append_fp8(const float* k_in,
                                const float* v_in,
                                std::uint8_t* kv_cache,
                                int pos0,
                                int n_tokens,
                                int head_dim,
                                hipStream_t stream);

// Appends Indexer K [n_tokens, idx_dim] F32 into FP16 cache [max_ctx, idx_dim].
bool launch_idx_cache_append_fp16(const float* k_idx,
                                  std::uint16_t* idx_k_cache,
                                  int pos0,
                                  int n_tokens,
                                  int idx_dim,
                                  hipStream_t stream);

// Appends Indexer K [n_tokens, 128] F32 into FP8 cache (132 B/tok).
bool launch_idx_cache_append_fp8(const float* k_idx,
                                 std::uint8_t* idx_k_cache,
                                 int pos0,
                                 int n_tokens,
                                 int idx_dim,
                                 hipStream_t stream);

// Lightning Indexer scores (applies rsqrtf(heads * dim) scaling internally; pass weights unscaled).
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
                           bool tiled = false);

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
                               bool tiled = false);

// Exact top-k per row: the positions above the top_k-th score in index order, then positions equal to
// it in index order. Rows with pos0 + t + 1 <= top_k get all their positions, then -1.
bool launch_indexer_select(const float* scores,
                           std::int32_t* indices,
                           int pos0,
                           int n,
                           int top_k,
                           int stride,
                           hipStream_t stream);

// Convenience wrapper: launch_indexer_scores + launch_indexer_select (FP16 keys).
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
                         hipStream_t stream);

// Multi-Query Attention (n_kv_heads=1, head_dim=256, NoPE). Any n_heads; the WMMA and split-KV paths
// (wmma_mqa) cover 8, 16 and 32.
// topk_indices == nullptr: dense causal over [0 .. pos0 + t].
// topk_indices != nullptr: sparse over topk_indices[t, 0..top_k-1] (ignoring < 0 or >= pos0+t+1).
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
                          bool paired = false,
                          MqaSplitScratch* split_scratch = nullptr,
                          bool wmma_mqa = false);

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
                              MqaSplitScratch* split_scratch = nullptr,
                              bool wmma_mqa = false);

}  // namespace spule::kernels

#endif  // SPULE_KERNELS_MQA_INDEXER_HPP
