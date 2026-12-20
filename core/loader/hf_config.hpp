// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_LOADER_HF_CONFIG_HPP
#define SPULE_LOADER_HF_CONFIG_HPP

#include <cstdint>
#include <string>
#include <vector>

namespace spule::loader {

struct QuantizationConfig {
    bool present = false;
    std::string quant_method;
    std::string version;
    std::string codebook;
    std::string out_scales;
    double bits = 0.0;
    int head_bits = 0;
    int vision_bits = 0;
    int mtp_bits = 0;
};

struct HfModelConfig {
    std::string model_type;
    std::vector<std::string> architectures;
    uint32_t vocab_size = 0;
    uint32_t hidden_size = 0;
    uint32_t max_position_embeddings = 0;
    uint32_t num_hidden_layers = 0;
    bool tie_word_embeddings = false;
    bool unemb_logits_in_fp32 = false;
    double rms_norm_eps = 1e-5;
    double squared_relu_tanh_clamp_scale = 16.0;
    uint32_t bos_token_id = 1;
    uint32_t eos_token_id = 2;
    uint32_t pad_token_id = 11;

    // Hybrid / NemoChonk trunk parameters
    std::string hybrid_layer_pattern;
    uint32_t num_attention_heads = 0;
    uint32_t num_key_value_heads = 0;
    uint32_t head_dim = 0;
    uint32_t intermediate_size = 0;

    // GDP parameters
    uint32_t num_qk_heads = 0;
    uint32_t num_v_heads = 0;
    uint32_t qk_head_dim = 0;
    uint32_t v_head_dim = 0;
    uint32_t num_householder = 0;
    uint32_t conv_kernel_size = 0;
    double gdp_decay_lower_bound = 0.0;  // 0.0 when null/unbounded; clamp when < 0.0

    // DSA / Lightning Indexer parameters
    uint32_t dsa_n_heads = 0;
    uint32_t dsa_head_dim = 0;
    uint32_t dsa_topk = 0;
    double dsa_norm_eps = 1e-6;

    // MoE parameters
    uint32_t num_routed_experts = 0;
    uint32_t num_experts_per_tok = 0;
    uint32_t moe_expert_latent_dim = 0;
    uint32_t moe_expert_hidden_dim = 0;
    bool moe_expert_latent_rms_norm = false;
    double moe_routed_scale = 1.0;
    std::string moe_router_bias_space;
    bool moe_shortcut_pos1 = false;

    // Wide residual / Hyper-Connections
    uint32_t wide_residual_num_streams = 1;
    double wide_residual_max_forget = 0.0;

    // MTP parameters
    uint32_t mtp_depth = 0;
    uint32_t mtp_num_hidden_layers = 0;
    bool mtp_is_moe = false;
    bool mtp_shortcut_moe = false;
    std::string mtp_norm_strategy;
    uint32_t mtp_dsa_topk = 0;

    // Vision tower parameters
    bool has_vision = false;
    uint32_t vision_hidden_size = 0;
    uint32_t vision_intermediate_size = 0;
    uint32_t vision_num_layers = 0;
    uint32_t vision_num_heads = 0;
    uint32_t vision_head_dim = 0;
    uint32_t vision_patch_size = 0;
    uint32_t vision_image_size = 0;
    uint32_t spatial_merge_size = 0;
    uint32_t image_token_id = 10;
    uint32_t image_break_token_id = 12;
    uint32_t image_end_token_id = 13;
    double vision_rope_theta = 10000.0;
    double vision_rms_norm_eps = 1e-5;
    bool add_pre_mm_projector_layer_norm = true;
    bool adapter_bias = false;
    float vision_image_mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    float vision_image_std[3] = {0.26862954f, 0.26130258f, 0.27577711f};

    QuantizationConfig quant;
};

enum class MixerType : uint8_t {
    Gdp = 0,
    SparseMqa = 1,
};

enum class FfnType : uint8_t {
    None = 0,
    Dense = 1,
    Moe = 2,
};

struct LayerSpec {
    uint32_t layer_idx = 0;
    MixerType mixer = MixerType::Gdp;
    FfnType ffn = FfnType::None;
};

bool parse_hybrid_layer_pattern(
    const std::string& pattern,
    std::vector<LayerSpec>& out,
    std::string& err);

bool load_hf_config(const std::string& model_dir, HfModelConfig& out, std::string& err);

}  // namespace spule::loader

#endif  // SPULE_LOADER_HF_CONFIG_HPP
