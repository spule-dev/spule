// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0
//
// CPU-only tests for the Mistral-native (NemoChonk-Flash) loader path: the strict mistral_large5
// config dialect, spule-model.json, the physical -> logical tensor name map, extra sources with a
// prefix whitelist, and the GDP conv concatenation. All fixtures are synthetic and tiny.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>

#include "dist/tp_control.hpp"
#include "loader/exl3_loader.hpp"
#include "loader/hf_config.hpp"
#include "loader/model_archive.hpp"
#include "loader/model_manifest.hpp"
#include "loader/safetensors_mmap.hpp"
#include "loader/tensor_name_map.hpp"

#define SPULE_CHECK(expr)                                                         \
    do {                                                                          \
        if (!(expr)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            return 1;                                                             \
        }                                                                         \
    } while (0)

namespace {

namespace fs = std::filesystem;
using spule::loader::ArchiveOpenOptions;
using spule::loader::ConfigDialect;
using spule::loader::HfModelConfig;
using spule::loader::ModelManifest;
using spule::loader::SafetensorsArchive;
using spule::loader::TensorNameMap;
using spule::loader::TensorView;

// Positions: 0 M, 1 -, 2 M, 3 *, 4 E, 5 M, 6 E  ->  blocks 0 (pos 0, dense FFN at 1), 1 (pos 2, no FFN),
// 2 (pos 3, MoE at 4), 3 (pos 5, MoE at 6).
constexpr const char* kPattern = "M-M*EME";

struct SynthTensor {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

void write_text_file(const fs::path& path, const std::string& content) {
    std::ofstream os(path, std::ios::binary);
    os.write(content.data(), static_cast<std::streamsize>(content.size()));
}

bool write_safetensors(const fs::path& path, const std::vector<SynthTensor>& tensors) {
    std::ostringstream hdr;
    hdr << "{\"__metadata__\":{\"format\":\"pt\"}";
    uint64_t offset = 0;
    for (const auto& t : tensors) {
        hdr << ",\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) {
            if (i > 0) hdr << ",";
            hdr << t.shape[i];
        }
        hdr << "],\"data_offsets\":[" << offset << "," << offset + t.bytes.size() << "]}";
        offset += t.bytes.size();
    }
    hdr << "}";
    const std::string h = hdr.str();
    std::ofstream os(path, std::ios::binary);
    if (!os) return false;
    uint8_t len[8];
    for (int i = 0; i < 8; ++i) len[i] = static_cast<uint8_t>((h.size() >> (8 * i)) & 0xFFu);
    os.write(reinterpret_cast<const char*>(len), 8);
    os.write(h.data(), static_cast<std::streamsize>(h.size()));
    for (const auto& t : tensors) {
        os.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
    }
    return os.good();
}

SynthTensor bf16(const std::string& name, std::vector<int64_t> shape, uint8_t fill) {
    size_t n = 1;
    for (int64_t d : shape) n *= static_cast<size_t>(d);
    return {name, "BF16", std::move(shape), std::vector<uint8_t>(n * 2, fill)};
}

std::string replace_once(std::string s, const std::string& from, const std::string& to) {
    const size_t at = s.find(from);
    if (at == std::string::npos) {
        std::fprintf(stderr, "fixture edit not found: %s\n", from.c_str());
        std::abort();
    }
    s.replace(at, from.size(), to);
    return s;
}

std::string base_config() {
    return R"({
  "architectures": ["MistralLarge5ForCausalLM"], "model_type": "mistral_large5",
  "hidden_size": 256, "vocab_size": 1024, "rms_norm_eps": 1e-05, "tie_word_embeddings": false,
  "max_position_embeddings": 4096, "hybrid_layer_pattern": "M-M*EME", "intermediate_size": 512,
  "activation_tanh_clamp_scale": 16.0, "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 64,
  "index_topk": 64, "index_n_heads": 2, "index_head_dim": 32, "indexer_norm_eps": 1e-06,
  "dsa_fp8_indexer": true, "dsa_fp8_kv_cache": true,
  "dsa_sharing": ["off", "off", "off", "full", "off", "off", "off"],
  "linear_num_key_heads": 4, "linear_num_value_heads": 4, "linear_key_head_dim": 32, "linear_value_head_dim": 16,
  "linear_conv_kernel_dim": 4, "linear_num_householder": 3, "linear_decay_lower_bound": -20.0,
  "n_routed_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 128, "moe_latent_size": 64,
  "n_shared_experts": 1, "routed_scaling_factor": 3.16, "router_bias_space": "logit",
  "use_load_balancing_bias": true, "shortcut_moe_pos1": true, "num_residual_streams": 3,
  "wide_residual_max_forget": 0.1, "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 11,
  "quantization_config": {"quant_method": "exl3", "version": "1.7.1", "avg_bits": 3.06, "head_bits": 6,
                          "out_scales": "auto", "codebook": "mul1"},
  "num_nextn_predict_layers": 1, "mtp_depth": 3,
  "mtp": {"n_layers": 1, "depth": 3, "norm_strategy": "megatron", "is_moe": true,
          "dsa": {"topk": 64, "n_heads": 2, "head_dim": 32, "fp8_kv_cache": false}}
})";
}

std::string base_params() {
    return R"({
  "dim": 256, "n_layers": 7, "head_dim": 64, "hidden_dim": 512, "n_heads": 4, "n_kv_heads": 1,
  "rope_theta": 10000.0, "norm_eps": 1e-05, "vocab_size": 1024, "tied_embeddings": false,
  "max_position_embeddings": 4096, "ragged_attention": null, "nope": "nope", "softmax_tanh_gating": null,
  "llama_4_scaling": null, "q_lora_rank": null, "qk_rope_head_dim": null, "kv_lora_rank": null,
  "ssmax_scaling": false, "lerope": false,
  "dsa": {"topk": 64, "n_heads": 2, "head_dim": 32, "rope_head_dim": 0, "match_nope": true,
          "ssmax_scaling": false, "norm_eps": 1e-06, "sharing": "off,off,off,full,off,off,off",
          "fp8_indexer": true, "fp8_kv_cache": true},
  "yarn": null, "kv_sharing": null,
  "moe": {"route_every_n": 1, "first_k_dense_replace": 0, "num_experts": 8, "num_experts_per_tok": 2,
          "num_expert_groups": 1, "num_expert_groups_per_tok": 1, "routed_scale": 3.16,
          "expert_hidden_dim": 128, "num_shared_experts": 1, "expert_latent_dim": 64,
          "expert_latent_rms_norm": true, "shortcut_moe_pos1": true, "renorm_strategy": "NORMALIZED_SIGMOID",
          "use_load_balancing_bias": true, "router_bias_space": "logit"},
  "vision_encoder": {"image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13,
          "intermediate_size": 192, "num_hidden_layers": 2, "num_attention_heads": 4,
          "mm_projector_id": "patch_merge", "spatial_merge_size": 2, "hidden_size": 128, "num_channels": 3,
          "image_size": 224, "patch_size": 14, "rope_theta": 10000.0, "add_pre_mm_projector_layer_norm": true,
          "adapter_bias": false, "projector_gelu_tanh_approximate": true},
  "mtp": {"n_layers": 1, "depth": 3, "ragged_attention": null, "target_activation_layers": "-1",
          "norm_strategy": "megatron", "dspark": null, "is_moe": true, "nope": "nope",
          "dsa": {"topk": 64, "n_heads": 2, "head_dim": 32, "rope_head_dim": 0, "sharing": null,
                  "fp8_kv_cache": false}},
  "hybrid_layer_pattern": "M-M*EME", "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
  "unemb_logits_in_fp32": true,
  "gdp": {"n_qk_heads": 4, "n_v_heads": 4, "qk_head_dim": 32, "v_head_dim": 16, "conv_kernel_size": 4,
          "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": -20.0},
          "num_householder": 3},
  "residual": {"residual_discount": null,
               "wide_residual": {"num_residuals": 3, "wide_embedding": false,
                                 "retention": {"max_forget": 0.1}}}
})";
}

struct Dir {
    fs::path path;
    explicit Dir(const std::string& leaf)
        : path(fs::temp_directory_path() / (leaf + "_" + std::to_string(static_cast<long>(::getpid())))) {
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~Dir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

bool load_with(const Dir& d, const std::string& cfg, const std::string& params, HfModelConfig& out,
               std::string& err) {
    write_text_file(d.path / "config.json", cfg);
    write_text_file(d.path / "params.json", params);
    err.clear();
    return spule::loader::load_hf_config(d.path.string(), out, err);
}

int test_config_dialect() {
    Dir d("spule_m7_flash_cfg");
    HfModelConfig cfg;
    std::string err;
    SPULE_CHECK(load_with(d, base_config(), base_params(), cfg, err));
    SPULE_CHECK(cfg.dialect == ConfigDialect::MistralLarge5);
    SPULE_CHECK(cfg.model_type == "mistral_large5");
    SPULE_CHECK(cfg.num_hidden_layers == 4);
    SPULE_CHECK(cfg.dsa_sharing_modes == "OOOFOOO");
    SPULE_CHECK(cfg.dsa_fp8_specified && cfg.dsa_fp8_indexer && cfg.dsa_fp8_kv_cache);
    SPULE_CHECK(cfg.moe_routed_scale > 3.159 && cfg.moe_routed_scale < 3.161);
    SPULE_CHECK(cfg.moe_expert_latent_dim == 64 && cfg.moe_expert_hidden_dim == 128);
    SPULE_CHECK(cfg.moe_expert_latent_rms_norm);
    SPULE_CHECK(cfg.moe_renorm_strategy == "NORMALIZED_SIGMOID");
    SPULE_CHECK(cfg.num_routed_experts == 8 && cfg.num_experts_per_tok == 2);
    SPULE_CHECK(cfg.wide_residual_num_streams == 3);
    SPULE_CHECK(cfg.mtp_depth == 3 && cfg.mtp_is_moe && !cfg.mtp_shortcut_moe && !cfg.mtp_fp8_kv_cache);
    SPULE_CHECK(cfg.quant.present && cfg.quant.quant_method == "exl3" && cfg.quant.head_bits == 6);
    SPULE_CHECK(cfg.has_vision && cfg.vision_head_dim == 32 && cfg.vision_num_layers == 2);
    SPULE_CHECK(cfg.unemb_logits_in_fp32);

    // Missing key: the error names it.
    SPULE_CHECK(!load_with(d, replace_once(base_config(), "\"index_topk\": 64,", ""), base_params(), cfg, err));
    SPULE_CHECK(err.find("index_topk") != std::string::npos);
    // Wrong type.
    SPULE_CHECK(!load_with(d, replace_once(base_config(), "\"head_dim\": 64,", "\"head_dim\": \"64\","),
                           base_params(), cfg, err));
    SPULE_CHECK(err.find("head_dim") != std::string::npos);
    // dsa_sharing must say "full" exactly at '*'.
    SPULE_CHECK(!load_with(d,
                           replace_once(base_config(), R"(["off", "off", "off", "full")",
                                        R"(["off", "off", "full", "off")"),
                           base_params(), cfg, err));
    SPULE_CHECK(err.find("dsa_sharing") != std::string::npos);
    // "shared" (top-k reuse) is rejected explicitly.
    SPULE_CHECK(!load_with(d, replace_once(base_config(), R"("full", "off", "off", "off"])",
                                           R"("shared", "off", "off", "off"])"),
                           base_params(), cfg, err));
    // params.json contradicting config.json.
    SPULE_CHECK(!load_with(d, base_config(), replace_once(base_params(), "\"routed_scale\": 3.16", "\"routed_scale\": 1.0"),
                           cfg, err));
    SPULE_CHECK(err.find("contradicts") != std::string::npos);
    SPULE_CHECK(!load_with(d, base_config(),
                           replace_once(base_params(), "\"sharing\": \"off,off,off,full", "\"sharing\": \"off,off,full,off"),
                           cfg, err));
    // Unsupported semantics in params.json only.
    SPULE_CHECK(!load_with(d, base_config(),
                           replace_once(base_params(), "\"NORMALIZED_SIGMOID\"", "\"SOFTMAX\""), cfg, err));
    SPULE_CHECK(err.find("renorm_strategy") != std::string::npos);
    SPULE_CHECK(!load_with(d, base_config(),
                           replace_once(base_params(), "\"expert_latent_rms_norm\": true,", ""), cfg, err));
    SPULE_CHECK(err.find("expert_latent_rms_norm") != std::string::npos);
    // Bad pattern token and zero dimensions fail in the parser already.
    SPULE_CHECK(!load_with(d, replace_once(base_config(), "\"hybrid_layer_pattern\": \"M-M*EME\"",
                                           "\"hybrid_layer_pattern\": \"M-M*EMX\""),
                           base_params(), cfg, err));
    SPULE_CHECK(err.find("hybrid_layer_pattern") != std::string::npos);
    SPULE_CHECK(!load_with(d, replace_once(base_config(), "\"moe_latent_size\": 64", "\"moe_latent_size\": 0"),
                           base_params(), cfg, err));
    SPULE_CHECK(err.find("moe_latent_size") != std::string::npos);
    // params.json is required for this dialect.
    std::error_code ec;
    fs::remove(d.path / "params.json", ec);
    write_text_file(d.path / "config.json", base_config());
    SPULE_CHECK(!spule::loader::load_hf_config(d.path.string(), cfg, err));
    SPULE_CHECK(err.find("params.json") != std::string::npos);
    return 0;
}

int test_manifest() {
    Dir d("spule_m7_flash_manifest");
    ModelManifest m;
    std::string err;
    SPULE_CHECK(spule::loader::load_model_manifest(d.path.string(), m, err));
    SPULE_CHECK(!m.present);

    write_text_file(d.path / "spule-model.json", R"({"dialect": "mistral_large5", "params": "p.json",
        "extra_sources": [{"file": "vision.safetensors", "include_prefixes": ["vision_encoder.", "patch_merger."]}]})");
    SPULE_CHECK(spule::loader::load_model_manifest(d.path.string(), m, err));
    SPULE_CHECK(m.present && m.dialect == "mistral_large5" && m.params_file == "p.json");
    SPULE_CHECK(m.extra_sources.size() == 1 && m.extra_sources[0].include_prefixes.size() == 2);

    write_text_file(d.path / "spule-model.json", R"({"dialect": "mistral_large5", "bogus": 1})");
    SPULE_CHECK(!spule::loader::load_model_manifest(d.path.string(), m, err));
    write_text_file(d.path / "spule-model.json",
                    R"({"extra_sources": [{"file": "../x.safetensors", "include_prefixes": ["a."]}]})");
    SPULE_CHECK(!spule::loader::load_model_manifest(d.path.string(), m, err));
    write_text_file(d.path / "spule-model.json", R"({"extra_sources": [{"file": "x.safetensors"}]})");
    SPULE_CHECK(!spule::loader::load_model_manifest(d.path.string(), m, err));
    SPULE_CHECK(!spule::loader::is_safe_relative_path("/abs"));
    SPULE_CHECK(spule::loader::is_safe_relative_path("sub/file.safetensors"));

    // Manifest dialect must agree with config.json.
    write_text_file(d.path / "spule-model.json", R"({"dialect": "mistral_large5"})");
    write_text_file(d.path / "config.json", R"({"model_type": "nemochonk", "hidden_size": 8})");
    HfModelConfig cfg;
    SPULE_CHECK(!spule::loader::load_hf_config(d.path.string(), cfg, err));
    SPULE_CHECK(err.find("model_type") != std::string::npos);
    // A nemochonk manifest next to a mistral_large5 config, and extra sources for nemochonk, are errors.
    write_text_file(d.path / "spule-model.json", R"({"dialect": "nemochonk"})");
    write_text_file(d.path / "config.json", R"({"model_type": "mistral_large5"})");
    SPULE_CHECK(!spule::loader::load_hf_config(d.path.string(), cfg, err));
    write_text_file(d.path / "spule-model.json",
                    R"({"extra_sources": [{"file": "x.safetensors", "include_prefixes": ["a."]}]})");
    write_text_file(d.path / "config.json", R"({"model_type": "nemochonk", "hidden_size": 8})");
    SPULE_CHECK(!spule::loader::load_hf_config(d.path.string(), cfg, err));
    SPULE_CHECK(err.find("extra_sources") != std::string::npos);
    return 0;
}

bool mapped(const TensorNameMap& m, const std::string& phys, const std::string& want) {
    std::string out, err;
    if (!m.map(phys, out, err)) {
        std::fprintf(stderr, "  unexpected map failure: %s\n", err.c_str());
        return false;
    }
    if (out != want) {
        std::fprintf(stderr, "  %s -> %s, want %s\n", phys.c_str(), out.c_str(), want.c_str());
        return false;
    }
    return true;
}

bool rejected(const TensorNameMap& m, const std::string& phys) {
    std::string out, err;
    return !m.map(phys, out, err) && err.find(phys) != std::string::npos;
}

int test_name_map() {
    TensorNameMap m;
    std::string err;
    SPULE_CHECK(!m.active());
    SPULE_CHECK(mapped(m, "anything.weight", "anything.weight"));
    SPULE_CHECK(!TensorNameMap::mistral_large5("-M", m, err));
    SPULE_CHECK(!TensorNameMap::mistral_large5("MX", m, err));
    SPULE_CHECK(!TensorNameMap::mistral_large5("M-E", m, err));
    SPULE_CHECK(TensorNameMap::mistral_large5(kPattern, m, err));
    SPULE_CHECK(m.active() && m.num_blocks() == 4);
    const std::string L = "model.language_model.layers.";

    // Mixers at their own position.
    SPULE_CHECK(mapped(m, "layers.0.attention.wq.trellis", L + "0.mixer.q_proj.trellis"));
    SPULE_CHECK(mapped(m, "layers.0.attention.wo.suh", L + "0.mixer.o_proj.suh"));
    SPULE_CHECK(mapped(m, "layers.0.attention.wo_gate.trellis", L + "0.mixer.o_gate_proj.trellis"));
    SPULE_CHECK(mapped(m, "layers.0.attention.decay.A_log", L + "0.mixer.A_log"));
    SPULE_CHECK(mapped(m, "layers.0.attention.w_beta.weight", L + "0.mixer.beta_proj.weight"));
    SPULE_CHECK(mapped(m, "layers.0.attention.q_conv1d.weight", L + "0.mixer.q_conv1d.weight"));
    SPULE_CHECK(mapped(m, "layers.0.attention_connection.writer.discount.retention_logit",
                       L + "0.attention_connection.writer.retention_logit"));
    SPULE_CHECK(mapped(m, "layers.2.attention_norm.weight", L + "1.attention_norm.weight"));
    SPULE_CHECK(mapped(m, "layers.3.attention.indexer.wq_b.trellis", L + "2.mixer.indexer_wq_b.trellis"));
    SPULE_CHECK(mapped(m, "layers.3.attention.indexer.k_norm.weight", L + "2.mixer.indexer_k_norm.weight"));
    // Dense FFN under its own position, same block as the preceding mixer.
    SPULE_CHECK(mapped(m, "layers.1.ffn.ffn.w1.trellis", L + "0.ffn.w1.trellis"));
    SPULE_CHECK(mapped(m, "layers.1.ffn_norm.weight", L + "0.ffn_norm.weight"));
    // MoE under the mixer position.
    SPULE_CHECK(mapped(m, "layers.3.experts.7.w2.trellis", L + "2.ffn.experts.7.w2.trellis"));
    SPULE_CHECK(mapped(m, "layers.3.gate.weight", L + "2.ffn.gate.weight"));
    SPULE_CHECK(mapped(m, "layers.3.router_biases", L + "2.ffn.router_biases"));
    SPULE_CHECK(mapped(m, "layers.5.shared_experts.w1.trellis", L + "3.ffn.shared_w1.trellis"));
    SPULE_CHECK(mapped(m, "layers.5.ffn_connection.writer.discount.retention_logit",
                       L + "3.ffn_connection.writer.retention_logit"));
    // Trunk, MTP and vision.
    SPULE_CHECK(mapped(m, "tok_embeddings.weight", "model.language_model.embed_tokens.weight"));
    SPULE_CHECK(mapped(m, "norm.weight", "model.language_model.norm.weight"));
    SPULE_CHECK(mapped(m, "output.trellis", "lm_head.trellis"));
    SPULE_CHECK(mapped(m, "mtp_norm_e.weight", "mtp.pre_fc_norm_embedding.weight"));
    SPULE_CHECK(mapped(m, "mtp_norm.weight", "mtp.norm.weight"));
    SPULE_CHECK(mapped(m, "mtp_layers.0.attention.wq.weight", "mtp.layers.0.mixer.q_proj.weight"));
    SPULE_CHECK(mapped(m, "mtp_layers.0.experts.3.w1.weight", "mtp.layers.0.ffn.experts.3.w1.weight"));
    SPULE_CHECK(mapped(m, "vision_encoder.transformer.layers.1.attention.wq.weight",
                       "model.vision_tower.layers.1.attention.q_proj.weight"));
    SPULE_CHECK(mapped(m, "patch_merger.merging_layer.weight", "model.multi_modal_projector.patch_merger.weight"));

    // Strictness.
    SPULE_CHECK(rejected(m, "layers.4.gate.weight"));                    // 'E' position holds nothing
    SPULE_CHECK(rejected(m, "layers.2.gate.weight"));                    // no MoE after position 2
    SPULE_CHECK(rejected(m, "layers.3.attention.w_beta.weight"));        // GDP part at an MQA position
    SPULE_CHECK(rejected(m, "layers.0.attention.indexer.wk.weight"));    // indexer at a GDP position
    SPULE_CHECK(rejected(m, "layers.7.attention.wq.trellis"));           // beyond the pattern
    SPULE_CHECK(rejected(m, "layers.01.attention.wq.trellis"));          // leading zero
    SPULE_CHECK(rejected(m, "layers.0.attention.wqx.trellis"));          // prefix only
    SPULE_CHECK(rejected(m, "layers.3.experts.x.w1.trellis"));
    SPULE_CHECK(rejected(m, "layers.3.experts.1.w3.trellis"));
    SPULE_CHECK(rejected(m, "layers.3.experts.07.w1.trellis"));
    SPULE_CHECK(mapped(m, "layers.3.experts.0.w1.trellis", L + "2.ffn.experts.0.w1.trellis"));
    SPULE_CHECK(rejected(m, "normx.weight"));
    SPULE_CHECK(rejected(m, "mtp_layers.0.attention.q_conv1d.weight"));
    SPULE_CHECK(rejected(m, "something_else.weight"));
    return 0;
}

int test_archive() {
    Dir d("spule_m7_flash_archive");
    TensorNameMap names;
    std::string err;
    SPULE_CHECK(TensorNameMap::mistral_large5(kPattern, names, err));

    // Conv parts [C, K] with distinct fill bytes so the concatenation order is visible.
    std::vector<SynthTensor> main_shard = {
        bf16("layers.0.attention.q_conv1d.weight", {4, 4}, 0x11),
        bf16("layers.0.attention.k_conv1d.weight", {4, 4}, 0x22),
        bf16("layers.0.attention.v_conv1d.weight", {2, 4}, 0x33),
        bf16("layers.0.attention_norm.weight", {8}, 0x44),
        bf16("tok_embeddings.weight", {16, 8}, 0x55),
    };
    SPULE_CHECK(write_safetensors(d.path / "model.safetensors", main_shard));
    SPULE_CHECK(write_safetensors(d.path / "vision.safetensors",
                                  {bf16("vision_encoder.ln_pre.weight", {8}, 0x66),
                                   bf16("tok_embeddings.weight", {16, 8}, 0x77),  // excluded by the whitelist
                                   bf16("unrelated.weight", {4}, 0x01)}));

    ArchiveOpenOptions opts;
    opts.names = &names;
    opts.extra_sources.push_back({(d.path / "vision.safetensors").string(), {"vision_encoder."}});
    SafetensorsArchive ar;
    SPULE_CHECK(ar.open(d.path.string(), opts, err));
    SPULE_CHECK(ar.tensors().size() == 4);
    const TensorView* conv = ar.find("model.language_model.layers.0.mixer.conv1d.weight");
    SPULE_CHECK(conv != nullptr);
    SPULE_CHECK(conv->shape.size() == 3 && conv->shape[0] == 10 && conv->shape[1] == 1 && conv->shape[2] == 4);
    SPULE_CHECK(conv->nbytes == 10u * 4u * 2u);
    SPULE_CHECK(conv->shard_index == TensorView::kSynthesizedShard);
    SPULE_CHECK(conv->data[0] == 0x11 && conv->data[32] == 0x22 && conv->data[64] == 0x33);
    SPULE_CHECK(ar.find("model.language_model.layers.0.mixer.q_conv1d.weight") == nullptr);
    const TensorView* emb = ar.find("model.language_model.embed_tokens.weight");
    SPULE_CHECK(emb != nullptr && emb->data[0] == 0x55);
    SPULE_CHECK(ar.find("model.vision_tower.ln_pre.weight") != nullptr);
    // Releasing pages keeps the data readable (it faults back in from the file).
    SPULE_CHECK(ar.release_pages_with_prefix("model.language_model.") == emb->nbytes + 16u);
    SPULE_CHECK(emb->data[0] == 0x55 && emb->data[emb->nbytes - 1] == 0x55);
    ar.close();

    // A whitelist that admits a name the main shards already hold is a collision.
    opts.extra_sources[0].include_prefixes = {"vision_encoder.", "tok_embeddings."};
    SPULE_CHECK(!ar.open(d.path.string(), opts, err));
    SPULE_CHECK(err.find("embed_tokens") != std::string::npos);
    // A whitelist that admits nothing is a configuration error.
    opts.extra_sources[0].include_prefixes = {"patch_merger."};
    SPULE_CHECK(!ar.open(d.path.string(), opts, err));
    // A whitelisted name the map does not know is an error, not silently skipped.
    opts.extra_sources[0].include_prefixes = {"unrelated."};
    SPULE_CHECK(!ar.open(d.path.string(), opts, err));
    SPULE_CHECK(err.find("unrelated.weight") != std::string::npos);

    // Incomplete conv triple.
    SPULE_CHECK(write_safetensors(d.path / "model.safetensors",
                                  {bf16("layers.0.attention.q_conv1d.weight", {4, 4}, 0x11),
                                   bf16("layers.0.attention.k_conv1d.weight", {4, 4}, 0x22)}));
    opts.extra_sources.clear();
    SPULE_CHECK(!ar.open(d.path.string(), opts, err));
    SPULE_CHECK(err.find("conv") != std::string::npos);
    // A k/v conv part without its q part is a mapping gap too.
    SPULE_CHECK(write_safetensors(d.path / "model.safetensors",
                                  {bf16("layers.0.attention.k_conv1d.weight", {4, 4}, 0x22)}));
    SPULE_CHECK(!ar.open(d.path.string(), opts, err));
    SPULE_CHECK(err.find("k_conv1d") != std::string::npos);

    // Without a name map the archive is unchanged (identity, no conv synthesis).
    SPULE_CHECK(ar.open(d.path.string(), err));
    SPULE_CHECK(ar.find("layers.0.attention.k_conv1d.weight") != nullptr);
    return 0;
}

// The M7.5 requant writes the Flash MTP linears as EXL3 under their physical names into a separate
// file that the manifest adds as an extra source. The BF16 / MXFP4 originals stay in the checkpoint:
// the archive must map both, the inventory must see the EXL3 linear, and the weight budget must
// count only the EXL3 version.
int test_mtp_exl3_source() {
    Dir d("spule_m7_flash_mtp");
    TensorNameMap names;
    std::string err;
    SPULE_CHECK(TensorNameMap::mistral_large5(kPattern, names, err));
    // The checkpoint: fc stays BF16 (loaded unquantized), the expert and wq_b sources are
    // replaced by the EXL3 requant in the extra source.
    const SynthTensor fc_bf16 = bf16("mtp_linear.weight", {128, 256}, 0x11);  // [out, in]
    const SynthTensor norm = bf16("mtp_norm.weight", {128}, 0x22);
    const SynthTensor w1_src = bf16("mtp_layers.0.experts.0.w1.weight", {256, 128}, 0x33);
    const SynthTensor w2_src = bf16("mtp_layers.0.experts.0.w2.weight", {128, 256}, 0x44);
    const SynthTensor wqb_src = bf16("mtp_layers.0.attention.indexer.wq_b.weight", {128, 256}, 0x55);
    SPULE_CHECK(write_safetensors(d.path / "model.safetensors", {fc_bf16, norm, w1_src, w2_src, wqb_src}));
    // y = x W with input I, output N, K = 4: trellis [I/16, N/16, 16 K] I16.
    const uint32_t marker = 0x83DCD12Du;  // STRIX_EXL3_MARKER_MUL1
    std::vector<uint8_t> mb(4);
    std::memcpy(mb.data(), &marker, 4);
    std::vector<SynthTensor> exl3;
    auto unit = [&](const std::string& base, uint32_t in, uint32_t out) {
        exl3.push_back({base + ".trellis", "I16", {in / 16u, out / 16u, 64},
                        std::vector<uint8_t>(static_cast<size_t>(in / 16u) * (out / 16u) * 64u * 2u, 0x5A)});
        exl3.push_back({base + ".suh", "F16", {in}, std::vector<uint8_t>(in * 2u, 0x3C)});
        exl3.push_back({base + ".svh", "F16", {out}, std::vector<uint8_t>(out * 2u, 0x3C)});
        exl3.push_back({base + ".mul1", "I32", {}, mb});
    };
    unit("mtp_layers.0.experts.0.w1", 128, 256);
    unit("mtp_layers.0.experts.0.w2", 256, 128);
    unit("mtp_layers.0.attention.indexer.wq_b", 256, 128);
    SPULE_CHECK(write_safetensors(d.path / "model-mtp-exl3.safetensors", exl3));

    ArchiveOpenOptions opts;
    opts.names = &names;
    opts.extra_sources.push_back({(d.path / "model-mtp-exl3.safetensors").string(), {"mtp_layers."}});
    SafetensorsArchive ar;
    SPULE_CHECK(ar.open(d.path.string(), opts, err));
    SPULE_CHECK(ar.find("mtp.fc.weight") != nullptr);
    SPULE_CHECK(ar.find("mtp.fc.trellis") == nullptr);
    SPULE_CHECK(ar.find("mtp.layers.0.ffn.experts.0.w1.trellis") != nullptr);  // the load marker
    SPULE_CHECK(ar.find("mtp.layers.0.ffn.experts.0.w2.mul1") != nullptr);
    SPULE_CHECK(ar.find("mtp.layers.0.mixer.indexer_wq_b.trellis") != nullptr);
    SPULE_CHECK(spule::loader::superseded_by_exl3(ar, "mtp.layers.0.ffn.experts.0.w1.weight"));
    SPULE_CHECK(spule::loader::superseded_by_exl3(ar, "mtp.layers.0.mixer.indexer_wq_b.weight"));
    SPULE_CHECK(!spule::loader::superseded_by_exl3(ar, "mtp.fc.weight"));
    SPULE_CHECK(!spule::loader::superseded_by_exl3(ar, "mtp.norm.weight"));

    spule::loader::Exl3ModelInventory inv;
    SPULE_CHECK(spule::loader::build_exl3_inventory(ar, inv, err));
    bool found = false;
    for (const auto& l : inv.dense_linears) {
        SPULE_CHECK(l.prefix != "mtp.fc");
        if (l.prefix != "mtp.layers.0.mixer.indexer_wq_b") continue;
        found = l.input_dim == 256u && l.output_dim == 128u && l.bits_x2 == 8u && l.codebook == STRIX_CODEBOOK_MUL1;
    }
    SPULE_CHECK(found);

    // MTP budget: the EXL3 units plus the BF16 fc and norm; the superseded sources do not count.
    uint64_t exl3_bytes = 0;
    for (const auto& t : exl3) exl3_bytes += t.bytes.size();
    const auto b = spule::loader::estimate_weight_budget(ar, 1u, true, false);
    SPULE_CHECK(b.mtp_bytes == exl3_bytes + fc_bf16.bytes.size() + norm.bytes.size());
    const auto b_off = spule::loader::estimate_weight_budget(ar, 1u, false, false);
    SPULE_CHECK(b_off.per_rank_bytes == 0u);
    return 0;
}

// The TP=2 handshake fingerprint must change when only one node sets a knob that changes the
// collective sequence (SPULE_DUMP_DIR) or the replicated numerics (SPULE_FUSED_BOTH_LDS64), so
// the ranks refuse to pair instead of hanging or diverging. The dump path itself is node-local.
int test_tp_fingerprint_env() {
    SpuleEngineConfig cfg{};
    spule::loader::HfModelConfig mcfg;
    unsetenv("SPULE_DUMP_DIR");
    unsetenv("SPULE_FUSED_BOTH_LDS64");
    const uint64_t base = spule::dist::compute_tp_model_fingerprint(cfg, mcfg);
    SPULE_CHECK(base == spule::dist::compute_tp_model_fingerprint(cfg, mcfg));
    setenv("SPULE_DUMP_DIR", "/nodeA/dumps", 1);
    const uint64_t dump_a = spule::dist::compute_tp_model_fingerprint(cfg, mcfg);
    setenv("SPULE_DUMP_DIR", "/nodeB/other", 1);
    const uint64_t dump_b = spule::dist::compute_tp_model_fingerprint(cfg, mcfg);
    SPULE_CHECK(dump_a != base);
    SPULE_CHECK(dump_a == dump_b);
    unsetenv("SPULE_DUMP_DIR");
    setenv("SPULE_NO_GDP_GROUP", "1", 1);
    SPULE_CHECK(base != spule::dist::compute_tp_model_fingerprint(cfg, mcfg));
    unsetenv("SPULE_NO_GDP_GROUP");
    // Hashed as resolved: NemoChonk defaults to off, so "0" pairs with unset; "1" pairs with "true".
    setenv("SPULE_FUSED_BOTH_LDS64", "0", 1);
    const uint64_t lds0 = spule::dist::compute_tp_model_fingerprint(cfg, mcfg);
    setenv("SPULE_FUSED_BOTH_LDS64", "1", 1);
    const uint64_t lds1 = spule::dist::compute_tp_model_fingerprint(cfg, mcfg);
    setenv("SPULE_FUSED_BOTH_LDS64", "true", 1);
    const uint64_t lds_true = spule::dist::compute_tp_model_fingerprint(cfg, mcfg);
    SPULE_CHECK(lds0 == base && lds1 != base && lds_true == lds1);
    // Flash defaults to on: unset pairs with "1".
    spule::loader::HfModelConfig flash = mcfg;
    flash.dialect = spule::loader::ConfigDialect::MistralLarge5;
    const uint64_t flash_on = spule::dist::compute_tp_model_fingerprint(cfg, flash);
    unsetenv("SPULE_FUSED_BOTH_LDS64");
    SPULE_CHECK(flash_on == spule::dist::compute_tp_model_fingerprint(cfg, flash));
    unsetenv("SPULE_FUSED_BOTH_LDS64");
    SPULE_CHECK(base == spule::dist::compute_tp_model_fingerprint(cfg, mcfg));
    return 0;
}

}  // namespace

int main() {
    if (int rc = test_config_dialect(); rc != 0) return rc;
    if (int rc = test_manifest(); rc != 0) return rc;
    if (int rc = test_name_map(); rc != 0) return rc;
    if (int rc = test_archive(); rc != 0) return rc;
    if (int rc = test_mtp_exl3_source(); rc != 0) return rc;
    if (int rc = test_tp_fingerprint_env(); rc != 0) return rc;
    std::printf("flash_dialect: all checks passed\n");
    return 0;
}
