// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0
//
// Strict parser for the Mistral-native config dialect (model_type "mistral_large5", NemoChonk-Flash).
// config.json carries the HF-style keys, params.json the Mistral-native ones; both are read, every
// value that appears in both must agree, and semantic flags that exist only in params.json are taken
// from there. A missing key, a wrong type or an unsupported value is an error: this dialect never
// falls back to a default, because a silently defaulted flag (routed scale 1.0, latent norm off, ...)
// yields a model that runs and produces plausible nonsense.

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "loader/hf_config.hpp"
#include "loader/json_lite.hpp"

namespace spule::loader::detail {

namespace {

class Reader {
public:
    Reader(const JsonValue& root, std::string where, std::string& err)
        : root_(root), where_(std::move(where)), err_(err) {}

    // Dotted path lookup ("moe.routed_scale"); nullptr when any step is missing.
    const JsonValue* at(std::string_view path) const noexcept {
        const JsonValue* cur = &root_;
        while (!path.empty()) {
            const size_t dot = path.find('.');
            const std::string_view key = path.substr(0, dot);
            cur = cur->get(key);
            if (cur == nullptr) return nullptr;
            if (dot == std::string_view::npos) break;
            path.remove_prefix(dot + 1);
        }
        return cur;
    }

    bool fail(std::string_view key, std::string_view what) const {
        err_ = where_ + ": " + std::string(key) + " " + std::string(what);
        return false;
    }

    const JsonValue* need(std::string_view key) const {
        const JsonValue* v = at(key);
        if (v == nullptr) {
            (void)fail(key, "is missing");
        }
        return v;
    }

    bool u32(std::string_view key, uint32_t& out) const {
        const JsonValue* v = need(key);
        if (v == nullptr) return false;
        if (!v->is_number()) return fail(key, "must be a number");
        const double d = v->as_double(-1.0);
        if (!std::isfinite(d) || d < 0.0 || d > 4294967295.0 || std::floor(d) != d) {
            return fail(key, "must be a non-negative integer");
        }
        out = static_cast<uint32_t>(d);
        return true;
    }

    bool f64(std::string_view key, double& out) const {
        const JsonValue* v = need(key);
        if (v == nullptr) return false;
        if (!v->is_number() || !std::isfinite(v->as_double(0.0))) return fail(key, "must be a finite number");
        out = v->as_double(0.0);
        return true;
    }

    bool boolean(std::string_view key, bool& out) const {
        const JsonValue* v = need(key);
        if (v == nullptr) return false;
        if (!v->is_bool()) return fail(key, "must be a boolean");
        out = v->as_bool(false);
        return true;
    }

    bool str(std::string_view key, std::string& out) const {
        const JsonValue* v = need(key);
        if (v == nullptr) return false;
        if (!v->is_string()) return fail(key, "must be a string");
        out = v->as_string();
        return true;
    }

    // The key must be present and null (an unsupported optional feature left off).
    bool null(std::string_view key) const {
        const JsonValue* v = need(key);
        if (v == nullptr) return false;
        if (!v->is_null()) return fail(key, "must be null (feature not supported)");
        return true;
    }

    bool expect_str(std::string_view key, std::string_view want) const {
        std::string got;
        if (!str(key, got)) return false;
        if (got != want) return fail(key, "is \"" + got + "\", only \"" + std::string(want) + "\" is supported");
        return true;
    }

    bool expect_u32(std::string_view key, uint32_t want) const {
        uint32_t got = 0;
        if (!u32(key, got)) return false;
        if (got != want) {
            return fail(key, "is " + std::to_string(got) + ", only " + std::to_string(want) + " is supported");
        }
        return true;
    }

    bool expect_bool(std::string_view key, bool want) const {
        bool got = false;
        if (!boolean(key, got)) return false;
        if (got != want) return fail(key, std::string("must be ") + (want ? "true" : "false"));
        return true;
    }

    const std::string& where() const noexcept { return where_; }

private:
    const JsonValue& root_;
    std::string where_;
    std::string& err_;
};

bool same_u32(const Reader& p, std::string_view pkey, uint32_t cfg_val, std::string_view ckey, std::string& err) {
    uint32_t v = 0;
    if (!p.u32(pkey, v)) return false;
    if (v != cfg_val) {
        err = "params.json " + std::string(pkey) + " = " + std::to_string(v) + " contradicts config.json " +
              std::string(ckey) + " = " + std::to_string(cfg_val);
        return false;
    }
    return true;
}

bool same_f64(const Reader& p, std::string_view pkey, double cfg_val, std::string_view ckey, std::string& err) {
    double v = 0.0;
    if (!p.f64(pkey, v)) return false;
    const double tol = 1e-9 * std::max(1.0, std::fabs(cfg_val));
    if (std::fabs(v - cfg_val) > tol) {
        err = "params.json " + std::string(pkey) + " = " + std::to_string(v) + " contradicts config.json " +
              std::string(ckey) + " = " + std::to_string(cfg_val);
        return false;
    }
    return true;
}

bool same_bool(const Reader& p, std::string_view pkey, bool cfg_val, std::string_view ckey, std::string& err) {
    bool v = false;
    if (!p.boolean(pkey, v)) return false;
    if (v != cfg_val) {
        err = "params.json " + std::string(pkey) + " contradicts config.json " + std::string(ckey);
        return false;
    }
    return true;
}

bool same_str(const Reader& p, std::string_view pkey, const std::string& cfg_val, std::string_view ckey,
              std::string& err) {
    std::string v;
    if (!p.str(pkey, v)) return false;
    if (v != cfg_val) {
        err = "params.json " + std::string(pkey) + " = \"" + v + "\" contradicts config.json " + std::string(ckey) +
              " = \"" + cfg_val + "\"";
        return false;
    }
    return true;
}

}  // namespace

bool parse_mistral_large5(const std::filesystem::path& root,
                          const JsonValue& cfg_json,
                          const std::string& params_file,
                          HfModelConfig& out,
                          std::string& err) {
    namespace fs = std::filesystem;
    const fs::path params_path = root / (params_file.empty() ? std::string("params.json") : params_file);
    std::error_code ec;
    if (!fs::is_regular_file(params_path, ec) || ec) {
        err = "mistral_large5 needs params.json next to config.json (missing " + params_path.filename().string() + ")";
        return false;
    }
    JsonValue params_json;
    if (!parse_json_file(params_path.string(), params_json, err)) return false;
    if (!params_json.is_object()) {
        err = "params.json root must be a JSON object";
        return false;
    }

    const Reader c(cfg_json, "config.json", err);
    const Reader p(params_json, "params.json", err);
    HfModelConfig o;
    o.dialect = ConfigDialect::MistralLarge5;
    o.model_type = "mistral_large5";
    if (const JsonValue* archs = cfg_json.get("architectures"); archs && archs->is_array()) {
        for (const auto& item : archs->as_array()) {
            if (item.is_string()) o.architectures.push_back(item.as_string());
        }
    }

    // ---- config.json, required keys ------------------------------------------------------------
    uint32_t n_shared = 0, n_streams = 0;
    std::string router_space;
    if (!c.u32("hidden_size", o.hidden_size) || !c.u32("vocab_size", o.vocab_size) ||
        !c.u32("max_position_embeddings", o.max_position_embeddings) || !c.f64("rms_norm_eps", o.rms_norm_eps) ||
        !c.expect_bool("tie_word_embeddings", false) || !c.str("hybrid_layer_pattern", o.hybrid_layer_pattern) ||
        !c.u32("intermediate_size", o.intermediate_size) ||
        !c.f64("activation_tanh_clamp_scale", o.squared_relu_tanh_clamp_scale) ||
        !c.u32("num_attention_heads", o.num_attention_heads) || !c.u32("num_key_value_heads", o.num_key_value_heads) ||
        !c.u32("head_dim", o.head_dim) || !c.u32("index_topk", o.dsa_topk) || !c.u32("index_n_heads", o.dsa_n_heads) ||
        !c.u32("index_head_dim", o.dsa_head_dim) || !c.f64("indexer_norm_eps", o.dsa_norm_eps) ||
        !c.boolean("dsa_fp8_indexer", o.dsa_fp8_indexer) || !c.boolean("dsa_fp8_kv_cache", o.dsa_fp8_kv_cache) ||
        !c.u32("linear_num_key_heads", o.num_qk_heads) || !c.u32("linear_num_value_heads", o.num_v_heads) ||
        !c.u32("linear_key_head_dim", o.qk_head_dim) || !c.u32("linear_value_head_dim", o.v_head_dim) ||
        !c.u32("linear_conv_kernel_dim", o.conv_kernel_size) || !c.u32("linear_num_householder", o.num_householder) ||
        !c.f64("linear_decay_lower_bound", o.gdp_decay_lower_bound) ||
        !c.u32("n_routed_experts", o.num_routed_experts) || !c.u32("num_experts_per_tok", o.num_experts_per_tok) ||
        !c.u32("moe_intermediate_size", o.moe_expert_hidden_dim) || !c.u32("moe_latent_size", o.moe_expert_latent_dim) ||
        !c.u32("n_shared_experts", n_shared) || !c.f64("routed_scaling_factor", o.moe_routed_scale) ||
        !c.str("router_bias_space", router_space) || !c.expect_bool("use_load_balancing_bias", true) ||
        !c.boolean("shortcut_moe_pos1", o.moe_shortcut_pos1) || !c.u32("num_residual_streams", n_streams) ||
        !c.f64("wide_residual_max_forget", o.wide_residual_max_forget) || !c.u32("bos_token_id", o.bos_token_id) ||
        !c.u32("eos_token_id", o.eos_token_id) || !c.u32("pad_token_id", o.pad_token_id)) {
        return false;
    }
    {
        std::vector<LayerSpec> specs;
        if (!parse_hybrid_layer_pattern(o.hybrid_layer_pattern, specs, err)) {
            err = "config.json: " + err;
            return false;
        }
    }
    for (const auto& [name, v] :
         {std::pair<const char*, uint32_t>{"hidden_size", o.hidden_size}, {"vocab_size", o.vocab_size},
          {"intermediate_size", o.intermediate_size}, {"num_attention_heads", o.num_attention_heads},
          {"num_key_value_heads", o.num_key_value_heads}, {"head_dim", o.head_dim}, {"index_topk", o.dsa_topk},
          {"index_n_heads", o.dsa_n_heads}, {"index_head_dim", o.dsa_head_dim},
          {"linear_num_key_heads", o.num_qk_heads}, {"linear_num_value_heads", o.num_v_heads},
          {"linear_key_head_dim", o.qk_head_dim}, {"linear_value_head_dim", o.v_head_dim},
          {"linear_conv_kernel_dim", o.conv_kernel_size}, {"linear_num_householder", o.num_householder},
          {"n_routed_experts", o.num_routed_experts}, {"num_experts_per_tok", o.num_experts_per_tok},
          {"moe_intermediate_size", o.moe_expert_hidden_dim}, {"moe_latent_size", o.moe_expert_latent_dim},
          {"num_residual_streams", n_streams}}) {
        if (v == 0u) {
            err = std::string("config.json: ") + name + " must be > 0";
            return false;
        }
    }
    if (o.num_experts_per_tok > o.num_routed_experts) {
        err = "config.json: num_experts_per_tok exceeds n_routed_experts";
        return false;
    }
    if (router_space != "logit" && router_space != "score") {
        err = "config.json: router_bias_space must be \"logit\" or \"score\", got \"" + router_space + "\"";
        return false;
    }
    if (n_shared != 1u) {
        err = "config.json: n_shared_experts = " + std::to_string(n_shared) + ", only 1 is supported";
        return false;
    }
    if (o.gdp_decay_lower_bound > 0.0) {
        err = "config.json: linear_decay_lower_bound must be <= 0 (log space)";
        return false;
    }
    o.moe_router_bias_space = router_space;
    o.moe_num_shared_experts = n_shared;
    o.wide_residual_num_streams = n_streams;
    o.dsa_fp8_specified = true;

    // dsa_sharing: one entry per pattern position, "full" exactly at the sparse-MQA positions.
    const JsonValue* sharing = c.need("dsa_sharing");
    if (sharing == nullptr) return false;
    if (!sharing->is_array() || sharing->as_array().size() != o.hybrid_layer_pattern.size()) {
        err = "config.json: dsa_sharing must be an array with one entry per hybrid_layer_pattern position";
        return false;
    }
    o.dsa_sharing_modes.assign(o.hybrid_layer_pattern.size(), 'O');
    for (size_t i = 0; i < o.hybrid_layer_pattern.size(); ++i) {
        const JsonValue& e = sharing->as_array()[i];
        const char ch = o.hybrid_layer_pattern[i];
        if (!e.is_string()) {
            err = "config.json: dsa_sharing[" + std::to_string(i) + "] must be a string";
            return false;
        }
        const std::string& mode = e.as_string();
        if (mode == "shared") {
            err = "config.json: dsa_sharing[" + std::to_string(i) +
                  "] = \"shared\" (indexer top-k reuse) is not supported";
            return false;
        }
        if (mode != "full" && mode != "off") {
            err = "config.json: dsa_sharing[" + std::to_string(i) + "] = \"" + mode + "\" is unknown";
            return false;
        }
        if ((ch == '*') != (mode == "full")) {
            err = "config.json: dsa_sharing[" + std::to_string(i) + "] = \"" + mode + "\" does not match pattern '" +
                  std::string(1, ch) + "' (\"full\" exactly at '*')";
            return false;
        }
        o.dsa_sharing_modes[i] = (mode == "full") ? 'F' : 'O';
    }

    // quantization_config (EXL3 only).
    if (c.need("quantization_config") == nullptr) return false;
    o.quant.present = true;
    uint32_t head_bits = 0;
    if (!c.expect_str("quantization_config.quant_method", "exl3") ||
        !c.str("quantization_config.version", o.quant.version) ||
        !c.f64("quantization_config.avg_bits", o.quant.bits) || !c.u32("quantization_config.head_bits", head_bits) ||
        !c.str("quantization_config.codebook", o.quant.codebook)) {
        return false;
    }
    o.quant.quant_method = "exl3";
    o.quant.head_bits = static_cast<int>(head_bits);
    if (const JsonValue* os = c.at("quantization_config.out_scales"); os && os->is_string()) {
        o.quant.out_scales = os->as_string();
    }

    // MTP (nested object in config.json).
    uint32_t mtp_depth_top = 0;
    if (!c.u32("mtp_depth", mtp_depth_top) || !c.u32("mtp.n_layers", o.mtp_num_hidden_layers) ||
        !c.u32("mtp.depth", o.mtp_depth) || !c.boolean("mtp.is_moe", o.mtp_is_moe) ||
        !c.str("mtp.norm_strategy", o.mtp_norm_strategy) || !c.u32("mtp.dsa.topk", o.mtp_dsa_topk) ||
        !c.u32("mtp.dsa.n_heads", o.mtp_dsa_n_heads) || !c.u32("mtp.dsa.head_dim", o.mtp_dsa_head_dim) ||
        !c.boolean("mtp.dsa.fp8_kv_cache", o.mtp_fp8_kv_cache)) {
        return false;
    }
    if (mtp_depth_top != o.mtp_depth) {
        err = "config.json: mtp_depth and mtp.depth disagree";
        return false;
    }
    // The engine runs the MTP indexer with the trunk's indexer shape.
    if (o.mtp_dsa_n_heads != o.dsa_n_heads || o.mtp_dsa_head_dim != o.dsa_head_dim) {
        err = "config.json: mtp.dsa n_heads/head_dim differ from index_n_heads/index_head_dim (unsupported)";
        return false;
    }
    // The Flash MTP layer has no shortcut MoE (no shortcut_moe_* tensors under mtp_layers.*).
    o.mtp_shortcut_moe = false;

    // ---- params.json: must agree with config.json ------------------------------------------------
    if (!same_u32(p, "dim", o.hidden_size, "hidden_size", err) ||
        !same_u32(p, "vocab_size", o.vocab_size, "vocab_size", err) ||
        !same_u32(p, "max_position_embeddings", o.max_position_embeddings, "max_position_embeddings", err) ||
        !same_u32(p, "n_heads", o.num_attention_heads, "num_attention_heads", err) ||
        !same_u32(p, "n_kv_heads", o.num_key_value_heads, "num_key_value_heads", err) ||
        !same_u32(p, "head_dim", o.head_dim, "head_dim", err) ||
        !same_u32(p, "hidden_dim", o.intermediate_size, "intermediate_size", err) ||
        !same_u32(p, "n_layers", static_cast<uint32_t>(o.hybrid_layer_pattern.size()), "hybrid_layer_pattern length",
                  err) ||
        !same_f64(p, "norm_eps", o.rms_norm_eps, "rms_norm_eps", err) ||
        !same_bool(p, "tied_embeddings", false, "tie_word_embeddings", err) ||
        !same_str(p, "hybrid_layer_pattern", o.hybrid_layer_pattern, "hybrid_layer_pattern", err) ||
        !same_u32(p, "dsa.topk", o.dsa_topk, "index_topk", err) ||
        !same_u32(p, "dsa.n_heads", o.dsa_n_heads, "index_n_heads", err) ||
        !same_u32(p, "dsa.head_dim", o.dsa_head_dim, "index_head_dim", err) ||
        !same_f64(p, "dsa.norm_eps", o.dsa_norm_eps, "indexer_norm_eps", err) ||
        !same_bool(p, "dsa.fp8_indexer", o.dsa_fp8_indexer, "dsa_fp8_indexer", err) ||
        !same_bool(p, "dsa.fp8_kv_cache", o.dsa_fp8_kv_cache, "dsa_fp8_kv_cache", err) ||
        !same_u32(p, "moe.num_experts", o.num_routed_experts, "n_routed_experts", err) ||
        !same_u32(p, "moe.num_experts_per_tok", o.num_experts_per_tok, "num_experts_per_tok", err) ||
        !same_f64(p, "moe.routed_scale", o.moe_routed_scale, "routed_scaling_factor", err) ||
        !same_u32(p, "moe.expert_hidden_dim", o.moe_expert_hidden_dim, "moe_intermediate_size", err) ||
        !same_u32(p, "moe.expert_latent_dim", o.moe_expert_latent_dim, "moe_latent_size", err) ||
        !same_u32(p, "moe.num_shared_experts", n_shared, "n_shared_experts", err) ||
        !same_bool(p, "moe.shortcut_moe_pos1", o.moe_shortcut_pos1, "shortcut_moe_pos1", err) ||
        !same_bool(p, "moe.use_load_balancing_bias", true, "use_load_balancing_bias", err) ||
        !same_str(p, "moe.router_bias_space", router_space, "router_bias_space", err) ||
        !same_u32(p, "gdp.n_qk_heads", o.num_qk_heads, "linear_num_key_heads", err) ||
        !same_u32(p, "gdp.n_v_heads", o.num_v_heads, "linear_num_value_heads", err) ||
        !same_u32(p, "gdp.qk_head_dim", o.qk_head_dim, "linear_key_head_dim", err) ||
        !same_u32(p, "gdp.v_head_dim", o.v_head_dim, "linear_value_head_dim", err) ||
        !same_u32(p, "gdp.conv_kernel_size", o.conv_kernel_size, "linear_conv_kernel_dim", err) ||
        !same_u32(p, "gdp.num_householder", o.num_householder, "linear_num_householder", err) ||
        !same_f64(p, "gdp.decay.lower_bound", o.gdp_decay_lower_bound, "linear_decay_lower_bound", err) ||
        !same_u32(p, "residual.wide_residual.num_residuals", n_streams, "num_residual_streams", err) ||
        !same_f64(p, "residual.wide_residual.retention.max_forget", o.wide_residual_max_forget,
                  "wide_residual_max_forget", err) ||
        !same_f64(p, "squared_relu_tanh_clamp_scale", o.squared_relu_tanh_clamp_scale, "activation_tanh_clamp_scale",
                  err) ||
        !same_u32(p, "mtp.n_layers", o.mtp_num_hidden_layers, "mtp.n_layers", err) ||
        !same_u32(p, "mtp.depth", o.mtp_depth, "mtp.depth", err) ||
        !same_bool(p, "mtp.is_moe", o.mtp_is_moe, "mtp.is_moe", err) ||
        !same_str(p, "mtp.norm_strategy", o.mtp_norm_strategy, "mtp.norm_strategy", err) ||
        !same_u32(p, "mtp.dsa.topk", o.mtp_dsa_topk, "mtp.dsa.topk", err) ||
        !same_u32(p, "mtp.dsa.n_heads", o.mtp_dsa_n_heads, "mtp.dsa.n_heads", err) ||
        !same_u32(p, "mtp.dsa.head_dim", o.mtp_dsa_head_dim, "mtp.dsa.head_dim", err) ||
        !same_bool(p, "mtp.dsa.fp8_kv_cache", o.mtp_fp8_kv_cache, "mtp.dsa.fp8_kv_cache", err)) {
        return false;
    }
    // dsa.sharing is a comma-separated string in params.json.
    std::string sharing_csv;
    if (!p.str("dsa.sharing", sharing_csv)) return false;
    {
        std::string expect;
        for (size_t i = 0; i < o.dsa_sharing_modes.size(); ++i) {
            if (i) expect += ',';
            expect += (o.dsa_sharing_modes[i] == 'F') ? "full" : "off";
        }
        if (sharing_csv != expect) {
            err = "params.json dsa.sharing contradicts config.json dsa_sharing";
            return false;
        }
    }

    // ---- params.json only: semantic flags -------------------------------------------------------
    if (!p.boolean("moe.expert_latent_rms_norm", o.moe_expert_latent_rms_norm) ||
        !p.boolean("unemb_logits_in_fp32", o.unemb_logits_in_fp32) ||
        !p.str("moe.renorm_strategy", o.moe_renorm_strategy)) {
        return false;
    }
    // Values the engine implements; anything else is a different model, not a tuning knob.
    if (!p.expect_str("moe.renorm_strategy", "NORMALIZED_SIGMOID") || !p.expect_str("ffn_type", "squared_relu") ||
        !p.expect_str("gdp.output_gate", "mamba2") || !p.expect_str("gdp.decay.activation", "softplus") ||
        !p.expect_u32("moe.num_expert_groups", 1) || !p.expect_u32("moe.num_expert_groups_per_tok", 1) ||
        !p.expect_u32("moe.route_every_n", 1) || !p.expect_u32("moe.first_k_dense_replace", 0) ||
        !p.expect_u32("dsa.rope_head_dim", 0) || !p.expect_bool("dsa.match_nope", true) ||
        !p.expect_bool("dsa.ssmax_scaling", false) || !p.expect_str("nope", "nope") ||
        !p.expect_bool("ssmax_scaling", false) || !p.expect_bool("lerope", false) ||
        !p.expect_bool("residual.wide_residual.wide_embedding", false) || !p.null("residual.residual_discount") ||
        !p.null("yarn") || !p.null("kv_sharing") || !p.null("ragged_attention") || !p.null("q_lora_rank") ||
        !p.null("softmax_tanh_gating") || !p.null("llama_4_scaling") || !p.null("kv_lora_rank") ||
        !p.null("qk_rope_head_dim") || !p.expect_u32("mtp.dsa.rope_head_dim", 0) || !p.null("mtp.dsa.sharing") ||
        !p.expect_str("mtp.nope", "nope") || !p.null("mtp.dspark") ||
        !p.null("mtp.ragged_attention") || !p.expect_str("mtp.target_activation_layers", "-1")) {
        return false;
    }
    if (o.mtp_norm_strategy != "megatron") {
        err = "mtp.norm_strategy \"" + o.mtp_norm_strategy + "\" is not supported (only \"megatron\")";
        return false;
    }

    // ---- vision (params.json vision_encoder) ------------------------------------------------------
    if (const JsonValue* vis = params_json.get("vision_encoder"); vis && !vis->is_null()) {
        if (!vis->is_object()) {
            err = "params.json: vision_encoder must be an object";
            return false;
        }
        const Reader v(*vis, "params.json vision_encoder", err);
        uint32_t channels = 0;
        if (!v.u32("hidden_size", o.vision_hidden_size) || !v.u32("intermediate_size", o.vision_intermediate_size) ||
            !v.u32("num_hidden_layers", o.vision_num_layers) || !v.u32("num_attention_heads", o.vision_num_heads) ||
            !v.u32("patch_size", o.vision_patch_size) || !v.u32("image_size", o.vision_image_size) ||
            !v.u32("spatial_merge_size", o.spatial_merge_size) || !v.u32("image_token_id", o.image_token_id) ||
            !v.u32("image_break_token_id", o.image_break_token_id) ||
            !v.u32("image_end_token_id", o.image_end_token_id) || !v.f64("rope_theta", o.vision_rope_theta) ||
            !v.boolean("add_pre_mm_projector_layer_norm", o.add_pre_mm_projector_layer_norm) ||
            !v.boolean("adapter_bias", o.adapter_bias) || !v.u32("num_channels", channels) ||
            !v.expect_str("mm_projector_id", "patch_merge") ||
            !v.expect_bool("projector_gelu_tanh_approximate", true)) {
            return false;
        }
        if (channels != 3u || o.vision_num_heads == 0 || o.vision_hidden_size % o.vision_num_heads != 0) {
            err = "params.json vision_encoder: unsupported geometry";
            return false;
        }
        o.vision_head_dim = o.vision_hidden_size / o.vision_num_heads;
        o.has_vision = true;
    }

    // num_hidden_layers counts mixer blocks, as in the NemoChonk dialect.
    uint32_t mixers = 0;
    for (char ch : o.hybrid_layer_pattern) {
        if (ch == 'M' || ch == '*') ++mixers;
    }
    o.num_hidden_layers = mixers;

    if (o.has_vision && !apply_preprocessor_config(root, o, err)) return false;
    out = std::move(o);
    return true;
}

}  // namespace spule::loader::detail
