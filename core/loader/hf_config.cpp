// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "loader/hf_config.hpp"

#include <cmath>
#include <filesystem>
#include <limits>

#include "loader/json_lite.hpp"
#include "loader/model_manifest.hpp"

namespace spule::loader {

namespace {

uint32_t clamp_u32(int64_t x) noexcept {
    if (x <= 0) return 0u;
    if (x > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        return std::numeric_limits<uint32_t>::max();
    }
    return static_cast<uint32_t>(x);
}

uint32_t get_u32_either(
    const JsonValue& primary,
    const JsonValue& fallback,
    std::string_view key,
    uint32_t def = 0) noexcept {
    if (const JsonValue* v = primary.get(key); v && v->is_number()) {
        return clamp_u32(v->as_int(static_cast<int64_t>(def)));
    }
    if (const JsonValue* v = fallback.get(key); v && v->is_number()) {
        return clamp_u32(v->as_int(static_cast<int64_t>(def)));
    }
    return def;
}

uint32_t get_nonneg_u32_either(
    const JsonValue& primary,
    const JsonValue& fallback,
    std::string_view key,
    uint32_t def = 0) noexcept {
    if (const JsonValue* v = primary.get(key); v && v->is_number()) {
        const int64_t raw = v->as_int(-1);
        if (raw >= 0) {
            return (raw > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()))
                       ? std::numeric_limits<uint32_t>::max()
                       : static_cast<uint32_t>(raw);
        }
    }
    if (const JsonValue* v = fallback.get(key); v && v->is_number()) {
        const int64_t raw = v->as_int(-1);
        if (raw >= 0) {
            return (raw > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()))
                       ? std::numeric_limits<uint32_t>::max()
                       : static_cast<uint32_t>(raw);
        }
    }
    return def;
}

double get_f64_either(
    const JsonValue& primary,
    const JsonValue& fallback,
    std::string_view key,
    double def = 0.0) noexcept {
    if (const JsonValue* v = primary.get(key); v && v->is_number()) {
        return v->as_double(def);
    }
    if (const JsonValue* v = fallback.get(key); v && v->is_number()) {
        return v->as_double(def);
    }
    return def;
}

bool get_bool_either(
    const JsonValue& primary,
    const JsonValue& fallback,
    std::string_view key,
    bool def = false) noexcept {
    if (const JsonValue* v = primary.get(key); v && v->is_bool()) {
        return v->as_bool(def);
    }
    if (const JsonValue* v = fallback.get(key); v && v->is_bool()) {
        return v->as_bool(def);
    }
    return def;
}

std::string get_str_either(
    const JsonValue& primary,
    const JsonValue& fallback,
    std::string_view key,
    std::string def = {}) {
    if (const JsonValue* v = primary.get(key); v && v->is_string()) {
        return v->as_string();
    }
    if (const JsonValue* v = fallback.get(key); v && v->is_string()) {
        return v->as_string();
    }
    return def;
}

void parse_quant_object(const JsonValue& q, QuantizationConfig& out) {
    out.present = true;
    out.quant_method = q.get_string("quant_method", out.quant_method);
    out.version = q.get_string("version", out.version);
    out.codebook = q.get_string("codebook", out.codebook);
    out.out_scales = q.get_string("out_scales", out.out_scales);
    out.bits = q.get_double("bits", out.bits);
    out.head_bits = static_cast<int>(q.get_int("head_bits", out.head_bits));
    out.vision_bits = static_cast<int>(q.get_int("vision_bits", out.vision_bits));
    out.mtp_bits = static_cast<int>(q.get_int("mtp_bits", out.mtp_bits));
}

}  // namespace

namespace detail {

bool apply_preprocessor_config(const std::filesystem::path& root, HfModelConfig& out, std::string& err) {
    namespace fs = std::filesystem;
    // Optional preprocessor_config.json overrides CLIP default normalization stats
    // and longest_edge if present (matches Rust modeldir.rs precedence).
    const fs::path pp_path = root / "preprocessor_config.json";
    std::error_code pp_ec;
    if (fs::is_regular_file(pp_path, pp_ec) && !pp_ec) {
        JsonValue pp;
        if (!parse_json_file(pp_path.string(), pp, err)) {
            return false;
        }
        if (!pp.is_object()) {
            err = "preprocessor_config.json root must be a JSON object";
            return false;
        }
        auto parse_rgb = [&](const JsonValue* arr, const char* key, float dst[3]) -> bool {
            if (!arr || arr->is_null()) return true;
            if (!arr->is_array() || arr->as_array().size() != 3) {
                err = std::string("preprocessor_config.json: ") + key +
                      " must be an array of 3 numbers";
                return false;
            }
            const auto& items = arr->as_array();
            float tmp[3]{};
            for (size_t i = 0; i < 3; ++i) {
                if (!items[i].is_number()) {
                    err = std::string("preprocessor_config.json: ") + key +
                          " element must be a number";
                    return false;
                }
                const float f = static_cast<float>(items[i].as_double(0.0));
                if (!std::isfinite(f)) {
                    err = std::string("preprocessor_config.json: ") + key +
                          " element must be finite";
                    return false;
                }
                tmp[i] = f;
            }
            for (size_t i = 0; i < 3; ++i) dst[i] = tmp[i];
            return true;
        };
        if (!parse_rgb(pp.get("image_mean"), "image_mean", out.vision_image_mean) ||
            !parse_rgb(pp.get("image_std"), "image_std", out.vision_image_std)) {
            return false;
        }
        if (const JsonValue* sz = pp.get("size"); sz && sz->is_object()) {
            const uint32_t le = clamp_u32(sz->get_int("longest_edge", 0));
            if (le > 0) {
                out.vision_image_size = le;
            }
        }
    }
    return true;
}

}  // namespace detail

bool parse_hybrid_layer_pattern(
    const std::string& pattern,
    std::vector<LayerSpec>& out,
    std::string& err) {
    out.clear();
    if (pattern.empty()) {
        err = "hybrid_layer_pattern is empty";
        return false;
    }
    for (size_t i = 0; i < pattern.size(); ++i) {
        const char ch = pattern[i];
        if (ch == 'M' || ch == '*') {
            LayerSpec spec;
            spec.layer_idx = static_cast<uint32_t>(out.size());
            spec.mixer = (ch == 'M') ? MixerType::Gdp : MixerType::SparseMqa;
            spec.ffn = FfnType::None;
            out.push_back(spec);
        } else if (ch == '-' || ch == 'E') {
            if (out.empty()) {
                err = "FFN token at position " + std::to_string(i) +
                      " in hybrid_layer_pattern has no preceding mixer";
                return false;
            }
            if (out.back().ffn != FfnType::None) {
                err = "back-to-back FFN tokens at position " + std::to_string(i) +
                      " in hybrid_layer_pattern";
                return false;
            }
            out.back().ffn = (ch == '-') ? FfnType::Dense : FfnType::Moe;
        } else {
            err = std::string("unknown token '") + ch + "' in hybrid_layer_pattern";
            return false;
        }
    }
    return true;
}

bool load_hf_config(const std::string& model_dir, HfModelConfig& out, std::string& err) {
    namespace fs = std::filesystem;
    out = HfModelConfig{};

    const fs::path root(model_dir);
    const fs::path cfg_path = root / "config.json";
    std::error_code ec;
    if (!fs::is_regular_file(cfg_path, ec) || ec) {
        err = "missing config.json in " + model_dir;
        return false;
    }

    JsonValue cfg;
    if (!parse_json_file(cfg_path.string(), cfg, err)) {
        return false;
    }
    if (!cfg.is_object()) {
        err = "config.json root must be a JSON object";
        return false;
    }

    ModelManifest manifest;
    if (!load_model_manifest(model_dir, manifest, err)) {
        return false;
    }
    const std::string cfg_model_type = cfg.get_string("model_type");
    if (manifest.dialect == "nemochonk" && cfg_model_type == "mistral_large5") {
        err = "spule-model.json selects dialect nemochonk but config.json model_type is \"mistral_large5\"";
        return false;
    }
    if (manifest.dialect == "mistral_large5" || cfg_model_type == "mistral_large5") {
        if (cfg_model_type != "mistral_large5") {
            err = "spule-model.json selects dialect mistral_large5 but config.json model_type is \"" +
                  cfg_model_type + "\"";
            return false;
        }
        return detail::parse_mistral_large5(root, cfg, manifest.params_file, out, err);
    }
    if (!manifest.params_file.empty() || !manifest.extra_sources.empty()) {
        err = "spule-model.json: params and extra_sources are only supported for dialect mistral_large5";
        return false;
    }

    const JsonValue* text_ptr = cfg.get("text_config");
    const JsonValue& text = (text_ptr && text_ptr->is_object()) ? *text_ptr : cfg;

    out.model_type = cfg.get_string("model_type", text.get_string("model_type"));
    if (const JsonValue* archs = cfg.get("architectures"); archs && archs->is_array()) {
        for (const auto& item : archs->as_array()) {
            if (item.is_string()) {
                out.architectures.push_back(item.as_string());
            }
        }
    }

    out.vocab_size = get_u32_either(text, cfg, "vocab_size", 0);
    out.hidden_size = get_u32_either(text, cfg, "hidden_size", 0);
    out.max_position_embeddings = get_u32_either(text, cfg, "max_position_embeddings", 0);
    out.num_hidden_layers = get_u32_either(text, cfg, "num_hidden_layers", 0);
    out.tie_word_embeddings = get_bool_either(text, cfg, "tie_word_embeddings", false);
    out.unemb_logits_in_fp32 = get_bool_either(text, cfg, "unemb_logits_in_fp32", false);
    out.rms_norm_eps = get_f64_either(text, cfg, "rms_norm_eps", 1e-5);
    out.squared_relu_tanh_clamp_scale =
        get_f64_either(text, cfg, "squared_relu_tanh_clamp_scale", 16.0);
    out.bos_token_id = get_u32_either(text, cfg, "bos_token_id", 1);
    out.eos_token_id = get_u32_either(text, cfg, "eos_token_id", 2);
    out.pad_token_id = get_u32_either(text, cfg, "pad_token_id", 11);

    out.hybrid_layer_pattern = get_str_either(text, cfg, "hybrid_layer_pattern");
    out.num_attention_heads = get_u32_either(text, cfg, "num_attention_heads", 0);
    out.num_key_value_heads = get_u32_either(text, cfg, "num_key_value_heads", 0);
    out.head_dim = get_u32_either(text, cfg, "head_dim", 0);
    out.intermediate_size = get_u32_either(text, cfg, "intermediate_size", 0);

    out.num_qk_heads = get_u32_either(text, cfg, "gdp_n_qk_heads", 0);
    if (out.num_qk_heads == 0) {
        out.num_qk_heads = get_u32_either(text, cfg, "gdp_num_qk_heads", 0);
    }
    if (out.num_qk_heads == 0) {
        out.num_qk_heads = get_u32_either(text, cfg, "num_qk_heads", 0);
    }
    out.num_v_heads = get_u32_either(text, cfg, "gdp_n_v_heads", 0);
    if (out.num_v_heads == 0) {
        out.num_v_heads = get_u32_either(text, cfg, "gdp_num_v_heads", 0);
    }
    if (out.num_v_heads == 0) {
        out.num_v_heads = get_u32_either(text, cfg, "num_v_heads", 0);
    }
    out.qk_head_dim = get_u32_either(text, cfg, "gdp_qk_head_dim", 0);
    if (out.qk_head_dim == 0) {
        out.qk_head_dim = get_u32_either(text, cfg, "qk_head_dim", 0);
    }
    out.v_head_dim = get_u32_either(text, cfg, "gdp_v_head_dim", 0);
    if (out.v_head_dim == 0) {
        out.v_head_dim = get_u32_either(text, cfg, "v_head_dim", 0);
    }
    out.num_householder = get_u32_either(text, cfg, "gdp_num_householder", 0);
    if (out.num_householder == 0) {
        out.num_householder = get_u32_either(text, cfg, "num_householder", 0);
    }
    out.conv_kernel_size = get_u32_either(text, cfg, "gdp_conv_kernel_size", 0);
    if (out.conv_kernel_size == 0) {
        out.conv_kernel_size = get_u32_either(text, cfg, "conv_kernel_size", 0);
    }
    out.gdp_decay_lower_bound = get_f64_either(text, cfg, "gdp_decay_lower_bound", 0.0);

    out.dsa_n_heads = get_u32_either(text, cfg, "dsa_n_heads", 0);
    out.dsa_head_dim = get_u32_either(text, cfg, "dsa_head_dim", 0);
    out.dsa_topk = get_u32_either(text, cfg, "dsa_topk", 0);
    out.dsa_norm_eps = get_f64_either(text, cfg, "dsa_norm_eps", 1e-6);

    out.num_routed_experts = get_u32_either(text, cfg, "moe_num_experts", 0);
    if (out.num_routed_experts == 0) {
        out.num_routed_experts = get_u32_either(text, cfg, "num_routed_experts", 0);
    }
    if (out.num_routed_experts == 0) {
        out.num_routed_experts = get_u32_either(text, cfg, "n_routed_experts", 0);
    }
    if (out.num_routed_experts == 0) {
        out.num_routed_experts = get_u32_either(text, cfg, "num_local_experts", 0);
    }
    out.num_experts_per_tok = get_u32_either(text, cfg, "moe_num_experts_per_tok", 0);
    if (out.num_experts_per_tok == 0) {
        out.num_experts_per_tok = get_u32_either(text, cfg, "num_experts_per_tok", 0);
    }
    if (out.num_hidden_layers == 0 && !out.hybrid_layer_pattern.empty()) {
        uint32_t mixers = 0;
        for (char ch : out.hybrid_layer_pattern) {
            if (ch == 'M' || ch == '*') ++mixers;
        }
        out.num_hidden_layers = mixers;
    }
    out.moe_expert_latent_dim = get_u32_either(text, cfg, "moe_expert_latent_dim", 0);
    out.moe_expert_hidden_dim = get_u32_either(text, cfg, "moe_expert_hidden_dim", 0);
    out.moe_expert_latent_rms_norm = get_bool_either(text, cfg, "moe_expert_latent_rms_norm", false);
    out.moe_routed_scale = get_f64_either(text, cfg, "moe_routed_scale", 1.0);
    out.moe_router_bias_space = get_str_either(text, cfg, "moe_router_bias_space");
    out.moe_shortcut_pos1 = get_bool_either(text, cfg, "moe_shortcut_pos1", false);

    out.wide_residual_num_streams = get_u32_either(text, cfg, "wide_residual_num_streams", 1);
    out.wide_residual_max_forget = get_f64_either(text, cfg, "wide_residual_max_forget", 0.0);

    out.mtp_depth = get_u32_either(text, cfg, "mtp_depth", 0);
    out.mtp_num_hidden_layers = get_u32_either(text, cfg, "mtp_num_hidden_layers", 0);
    out.mtp_is_moe = get_bool_either(text, cfg, "mtp_is_moe", false);
    out.mtp_shortcut_moe = get_bool_either(text, cfg, "mtp_shortcut_moe", false);
    out.mtp_norm_strategy = get_str_either(text, cfg, "mtp_norm_strategy");
    out.mtp_dsa_topk = get_u32_either(text, cfg, "mtp_dsa_topk", 0);

    if (const JsonValue* vis = cfg.get("vision_config"); vis && vis->is_object()) {
        out.has_vision = true;
        out.vision_hidden_size = clamp_u32(vis->get_int("hidden_size", 0));
        out.vision_intermediate_size = clamp_u32(vis->get_int("intermediate_size", 0));
        out.vision_num_layers = clamp_u32(vis->get_int("num_hidden_layers", 0));
        out.vision_num_heads = clamp_u32(vis->get_int("num_attention_heads", 0));
        out.vision_head_dim = clamp_u32(vis->get_int("head_dim", 0));
        if (out.vision_head_dim == 0 && out.vision_num_heads > 0) {
            out.vision_head_dim = out.vision_hidden_size / out.vision_num_heads;
        }
        out.vision_patch_size = clamp_u32(vis->get_int("patch_size", 0));
        out.vision_image_size = clamp_u32(vis->get_int("image_size", 0));
        out.spatial_merge_size = clamp_u32(
            vis->get_int("spatial_merge_size", cfg.get_int("spatial_merge_size", 0)));
        out.image_token_id = get_nonneg_u32_either(cfg, *vis, "image_token_id", 10);
        out.image_break_token_id = get_nonneg_u32_either(cfg, *vis, "image_break_token_id", 12);
        out.image_end_token_id = get_nonneg_u32_either(cfg, *vis, "image_end_token_id", 13);
        out.vision_rope_theta = vis->get_double("rope_theta", 10000.0);
        out.vision_rms_norm_eps = vis->get_double("rms_norm_eps", 1e-5);
        out.add_pre_mm_projector_layer_norm =
            get_bool_either(cfg, *vis, "add_pre_mm_projector_layer_norm", true);
        out.adapter_bias = get_bool_either(cfg, *vis, "adapter_bias", false);

        if (!detail::apply_preprocessor_config(root, out, err)) {
            return false;
        }
    }

    if (const JsonValue* qc = cfg.get("quantization_config"); qc && qc->is_object()) {
        parse_quant_object(*qc, out.quant);
    }

    // Only parse standalone quantization_config.json when config.json omits it.
    // Some EXL3 checkpoints embed a huge tensor_storage map (tens of MB) there.
    if (!out.quant.present) {
        const fs::path qc_path = root / "quantization_config.json";
        std::error_code qc_ec;
        if (fs::is_regular_file(qc_path, qc_ec) && !qc_ec) {
            JsonValue qc_file;
            if (!parse_json_file(qc_path.string(), qc_file, err)) {
                return false;
            }
            if (!qc_file.is_object()) {
                err = "quantization_config.json root must be a JSON object";
                return false;
            }
            parse_quant_object(qc_file, out.quant);
        }
    }

    return true;
}

}  // namespace spule::loader
