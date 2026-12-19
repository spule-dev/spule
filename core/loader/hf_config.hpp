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
    uint32_t vision_patch_size = 0;
    uint32_t vision_image_size = 0;
    uint32_t spatial_merge_size = 0;

    QuantizationConfig quant;
};

bool load_hf_config(const std::string& model_dir, HfModelConfig& out, std::string& err);

}  // namespace spule::loader

#endif  // SPULE_LOADER_HF_CONFIG_HPP
