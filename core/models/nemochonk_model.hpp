// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_MODELS_NEMOCHONK_MODEL_HPP
#define SPULE_MODELS_NEMOCHONK_MODEL_HPP

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "kernels/common_ops.hpp"
#include "kernels/exl3_embed.hpp"
#include "kernels/gdp.hpp"
#include "kernels/mqa_indexer.hpp"
#include "loader/expert_bank_packer.hpp"
#include "loader/hf_config.hpp"
#include "spule_api.h"
#include "strix_trellis.h"

namespace spule::models {

struct MqaLayerWeights {
    strix_weights q_proj = nullptr;
    strix_weights k_proj = nullptr;
    strix_weights v_proj = nullptr;
    strix_weights o_proj = nullptr;
    float* idx_q_in_norm_w = nullptr;
    float* idx_q_in_norm_b = nullptr;
    float* idx_k_norm_w = nullptr;
    float* idx_k_norm_b = nullptr;
    uint16_t* idx_wq_b_f16 = nullptr;
    uint16_t* idx_wk_f16 = nullptr;
    uint16_t* idx_wproj_f16 = nullptr;
};

struct GdpLayerWeights {
    strix_weights q_proj = nullptr;
    strix_weights k_proj = nullptr;
    strix_weights v_proj = nullptr;
    strix_weights o_gate_proj = nullptr;
    strix_weights o_proj = nullptr;
    uint16_t* decay_proj_f16 = nullptr;
    uint16_t* beta_proj_f16 = nullptr;
    float* conv1d_w = nullptr;   // [channels, 4] F32
    float* ssm_a = nullptr;      // [n_heads] F32 (-expf(A_log))
    float* dt_bias = nullptr;    // [n_heads] F32
    float* o_norm = nullptr;     // [n_heads * v_head_dim] F32
};

struct MoeLayerWeights {
    float* shortcut_read_w = nullptr;    // [3] F32 (trunk only)
    float* shortcut_pre_norm = nullptr;  // [D] F32
    uint16_t* gate_f16 = nullptr;        // [E, D] F16
    float* router_biases = nullptr;      // [E] F32
    float* routed_norm = nullptr;        // [latent_dim] F32
    strix_weights routed_down = nullptr;
    strix_weights routed_up = nullptr;
    strix_weights shared_w1 = nullptr;
    strix_weights shared_w2 = nullptr;
    loader::ExpertBankGpu w1_bank;
    loader::ExpertBankGpu w2_bank;
};

struct TrunkLayer {
    loader::LayerSpec spec;
    int gdp_slot = -1;
    int mqa_slot = -1;

    float* attn_read_w = nullptr;   // [3]
    float* attn_write_w = nullptr;  // [3]
    float* attn_mix = nullptr;      // [9]
    float* attn_norm = nullptr;     // [D]

    GdpLayerWeights gdp;
    MqaLayerWeights mqa;

    float* ffn_read_w = nullptr;   // [3]
    float* ffn_write_w = nullptr;  // [3]
    float* ffn_mix = nullptr;      // [9]
    float* ffn_norm = nullptr;     // [D]
    strix_weights dense_w1 = nullptr;
    strix_weights dense_w2 = nullptr;
    MoeLayerWeights moe;
};

struct MtpWeights {
    bool present = false;
    float* pre_fc_norm_embed = nullptr;  // [D]
    float* pre_fc_norm_hidden = nullptr; // [D]
    strix_weights fc = nullptr;          // [2*D -> D]
    float* attn_norm = nullptr;          // [D]
    MqaLayerWeights mqa;
    float* ffn_norm = nullptr;           // [D]
    bool is_moe = false;
    strix_weights dense_w1 = nullptr;
    strix_weights dense_w2 = nullptr;
    MoeLayerWeights moe;
    float* final_norm = nullptr;         // [D]
};

struct MqaCacheBuf {
    uint8_t* kv_fp8 = nullptr;     // [max_ctx, 528]
    uint8_t* idx_fp8 = nullptr;    // [max_ctx, 132]
    uint16_t* k_fp16 = nullptr;    // [max_ctx, head_dim]
    uint16_t* v_fp16 = nullptr;    // [max_ctx, head_dim]
    uint16_t* idx_fp16 = nullptr;  // [max_ctx, idx_dim]
};

struct NemoChonkSession {
    std::vector<float*> gdp_conv_state;  // [n_gdp][3 * channels]
    std::vector<float*> gdp_ssm_state;   // [n_gdp][n_heads * d_state * v_head_dim]
    std::vector<MqaCacheBuf> mqa_cache;  // [n_mqa]
    MqaCacheBuf mtp_cache;

    float* d_last_hidden = nullptr;  // [D]
    float* d_last_logits = nullptr;  // [vocab_size]

    uint32_t max_context = 0;
    uint32_t pos = 0;
    uint32_t mtp_pos = 0;
    bool kv_fp8 = true;
    bool has_mtp = false;
    bool has_pending_logits = false;
    bool has_pending_token = false;
    uint32_t pending_token = 0;
    uint64_t rng_state = 0x9E3779B97F4A7C15ull;
    std::vector<uint32_t> recent_tokens;

    ~NemoChonkSession();
};

class NemoChonkEngine {
public:
    static constexpr int kMaxPrefillChunk = 128;
    static constexpr int kMaxVerifyTokens = 8;

    NemoChonkEngine() = default;
    ~NemoChonkEngine();

    NemoChonkEngine(const NemoChonkEngine&) = delete;
    NemoChonkEngine& operator=(const NemoChonkEngine&) = delete;

    SpuleStatus load(const SpuleEngineConfig& cfg, std::string& err);

    const loader::HfModelConfig& config() const noexcept { return cfg_; }
    uint32_t max_context() const noexcept { return max_context_; }
    uint64_t weight_bytes() const noexcept { return weight_bytes_; }
    uint64_t pool_bytes() const noexcept { return pool_bytes_; }
    bool has_mtp() const noexcept { return mtp_.present; }
    bool kv_fp8() const noexcept { return kv_fp8_; }
    uint32_t mtp_drafts() const noexcept { return mtp_drafts_; }

    SpuleStatus create_session(std::unique_ptr<NemoChonkSession>& out, std::string& err);
    SpuleStatus fork_session(const NemoChonkSession& src,
                             std::unique_ptr<NemoChonkSession>& out,
                             std::string& err);
    SpuleStatus reset_session(NemoChonkSession& session, std::string& err);

    SpuleStatus prefill(NemoChonkSession& session,
                        const uint32_t* tokens,
                        size_t n_tokens,
                        uint8_t* cancel,
                        SpuleDecodeStats* stats,
                        std::string& err);

    SpuleStatus decode_step(NemoChonkSession& session,
                            const SpuleSamplingParams& params,
                            uint32_t* out_tokens,
                            uint32_t max_out,
                            uint32_t* n_out,
                            uint8_t* cancel,
                            SpuleDecodeStats* stats,
                            std::string& err);

private:
    bool alloc_scratch(std::string& err);
    bool ensure_strix_ws(size_t need_bytes, std::string& err);
    bool ensure_idx_scores_cap(size_t need_floats, std::string& err);

    bool run_dense_exl3(strix_weights w,
                        const float* d_in,
                        float* d_out,
                        int rows,
                        int in_dim,
                        int out_dim,
                        std::string& err);

    bool run_mqa_block(const MqaLayerWeights& w,
                       const float* d_x,
                       const MqaCacheBuf& cache,
                       float* d_out,
                       int pos0,
                       int n_tokens,
                       bool cache_only,
                       std::string& err);

    bool run_moe_block(const MoeLayerWeights& w,
                       const float* d_shared_in,
                       const float* d_shortcut_in,
                       float* d_out,
                       int n_tokens,
                       std::string& err);

    bool forward_trunk_chunk(NemoChonkSession& session,
                             const uint32_t* host_tokens,
                             int n_tokens,
                             bool compute_logits,
                             bool all_logits,
                             bool record_gdp_steps,
                             float* d_logits_out,
                             float* d_hidden_out,
                             std::string& err);

    bool restore_gdp_step(NemoChonkSession& session, int step_idx, std::string& err);

    bool forward_mtp_cache_only(NemoChonkSession& session,
                                const uint32_t* host_tokens,
                                int n_tokens,
                                const float* d_h_in,
                                std::string& err);

    bool forward_mtp_greedy(NemoChonkSession& session,
                            uint32_t token,
                            const float* d_h_in,
                            float* d_h_out,
                            uint32_t* out_token,
                            std::string& err);

    bool sample_logits(NemoChonkSession& session,
                       const float* d_logits,
                       const SpuleSamplingParams& params,
                       uint32_t* out_token,
                       std::string& err);

    bool argmax_gpu(const float* d_logits, uint32_t* out_token, std::string& err);

    template <typename T>
    bool alloc_dev(T*& ptr, size_t count, bool track_weight, std::string& err);

    bool alloc_mqa_cache(MqaCacheBuf& c, std::string& err);
    void free_mqa_cache(MqaCacheBuf& c) noexcept;

    loader::HfModelConfig cfg_;
    uint32_t max_context_ = 4096;
    uint32_t n_gdp_ = 0;
    uint32_t n_mqa_ = 0;
    uint32_t gdp_channels_ = 0;
    uint32_t mtp_drafts_ = 0;
    bool kv_fp8_ = true;
    uint64_t weight_bytes_ = 0;
    uint64_t pool_bytes_ = 0;

    hipStream_t stream_ = nullptr;
    strix_context strix_ctx_ = nullptr;
    kernels::Exl3EmbedGpu embed_;
    float* d_final_read_w_ = nullptr;
    float* d_final_norm_ = nullptr;
    strix_weights lm_head_ = nullptr;
    std::vector<TrunkLayer> layers_;
    MtpWeights mtp_;

    std::vector<void*> owned_weight_allocs_;
    std::vector<strix_weights> owned_strix_weights_;
    std::vector<void*> owned_scratch_allocs_;

    // Reusable scratch buffers
    uint32_t* d_tokens_ = nullptr;
    float* d_streams_ = nullptr;
    float* d_cur_ = nullptr;
    float* d_upd_ = nullptr;
    float* d_shortcut_ = nullptr;
    float* d_shared_out_ = nullptr;
    float* d_tmp_d_ = nullptr;

    // GDP scratch
    float* d_q_ = nullptr;
    float* d_k_ = nullptr;
    float* d_v_ = nullptr;
    float* d_gate_ = nullptr;
    float* d_alpha_ = nullptr;
    float* d_beta_ = nullptr;
    float* d_gdp_mixed_ = nullptr;
    float* d_gdp_out_ = nullptr;
    kernels::GdpChunkScratch gdp_chunk_scratch_{};

    // MQA + DSA scratch
    float* d_mqa_q_ = nullptr;
    float* d_mqa_k_ = nullptr;
    float* d_mqa_v_ = nullptr;
    float* d_mqa_out_ = nullptr;
    float* d_idx_q_ = nullptr;
    float* d_idx_k_ = nullptr;
    float* d_idx_w_ = nullptr;
    int32_t* d_topk_idx_ = nullptr;
    float* d_idx_scores_ = nullptr;
    size_t idx_scores_cap_floats_ = 0;
    kernels::MqaSplitScratch mqa_split_scratch_{};
    kernels::RadixScratch* d_radix_scratch_ = nullptr;

    // FFN / MoE scratch
    float* d_ffn_mid_ = nullptr;
    float* d_router_logits_ = nullptr;
    int32_t* d_moe_ids_ = nullptr;
    float* d_moe_w_ = nullptr;
    float* d_latent_in_ = nullptr;
    float* d_latent_out_ = nullptr;
    void* d_moe_ws_ = nullptr;
    size_t moe_ws_bytes_ = 0;

    // strix-trellis dynamic workspace
    void* d_strix_ws_ = nullptr;
    size_t strix_ws_bytes_ = 0;

    // Logits & argmax
    float* d_logits_ = nullptr;
    kernels::ArgmaxScratch argmax_scratch_{};

    // MTP scratch
    float* d_mtp_concat_ = nullptr;
    float* d_mtp_x_ = nullptr;
    float* d_mtp_res_ = nullptr;
    float* d_mtp_h_a_ = nullptr;
    float* d_mtp_h_b_ = nullptr;
    float* d_chunk_h_ = nullptr;
    float* d_step_conv_ = nullptr;
    float* d_step_ssm_ = nullptr;
};

}  // namespace spule::models

#endif  // SPULE_MODELS_NEMOCHONK_MODEL_HPP
