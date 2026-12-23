// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "loader/model_archive.hpp"

#include <filesystem>
#include <string_view>
#include <unordered_set>

#include "loader/model_manifest.hpp"
#include "loader/tensor_name_map.hpp"

namespace spule::loader {

bool open_model_archive(const std::string& model_dir,
                        const HfModelConfig& cfg,
                        SafetensorsArchive& archive,
                        std::string& err) {
    if (cfg.dialect != ConfigDialect::MistralLarge5) {
        return archive.open(model_dir, err);
    }
    ModelManifest manifest;
    if (!load_model_manifest(model_dir, manifest, err)) {
        return false;
    }
    TensorNameMap names;
    if (!TensorNameMap::mistral_large5(cfg.hybrid_layer_pattern, names, err)) {
        return false;
    }
    ArchiveOpenOptions opts;
    opts.names = &names;
    for (const ManifestExtraSource& src : manifest.extra_sources) {
        opts.extra_sources.push_back(
            {(std::filesystem::path(model_dir) / src.file).string(), src.include_prefixes});
    }
    return archive.open(model_dir, opts, err);
}

namespace {

bool starts_with(const std::string& s, std::string_view p) noexcept {
    return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
}

constexpr uint64_t kReplicateBelowBytes = 1ull << 20;

}  // namespace

namespace {

bool strip_suffix(const std::string& name, std::string_view suffix, std::string& base) {
    if (name.size() <= suffix.size() || name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) {
        return false;
    }
    base = name.substr(0, name.size() - suffix.size());
    return true;
}

}  // namespace

bool superseded_by_exl3(const SafetensorsArchive& archive, const std::string& name) {
    std::string base;
    if (!strip_suffix(name, ".weight_scale", base) && !strip_suffix(name, ".weight", base)) return false;
    return archive.find(base + ".trellis") != nullptr;
}

WeightBudget estimate_weight_budget(const SafetensorsArchive& archive,
                                    uint32_t tp_size,
                                    bool include_mtp,
                                    bool include_vision) {
    WeightBudget b;
    const uint64_t tp = tp_size == 0 ? 1u : tp_size;
    for (const TensorView& t : archive.tensors()) {
        const bool vision = starts_with(t.name, "model.vision_tower.") ||
                            starts_with(t.name, "model.multi_modal_projector.");
        const bool mtp = starts_with(t.name, "mtp.");
        // A requantized MTP linear (M7.5) supersedes its BF16 / MXFP4 source, which stays in the
        // checkpoint but is never loaded.
        if (mtp && superseded_by_exl3(archive, t.name)) continue;
        const bool embed = starts_with(t.name, "model.language_model.embed_tokens.");
        const bool experts = !mtp && t.name.find(".ffn.experts.") != std::string::npos;
        if (vision) b.vision_bytes += t.nbytes;
        else if (mtp) b.mtp_bytes += t.nbytes;
        else if (embed) b.embed_bytes += t.nbytes;
        else if (experts) b.experts_bytes += t.nbytes;
        else b.trunk_bytes += t.nbytes;
        ++b.tensor_count;
        if ((vision && !include_vision) || (mtp && !include_mtp)) continue;
        // The vision tower is replicated on every rank (EXL3 or F16 alike).
        if (embed || vision || t.nbytes < kReplicateBelowBytes) b.replicated_bytes += t.nbytes;
        else b.sharded_bytes += t.nbytes;
    }
    b.per_rank_bytes = b.replicated_bytes + (b.sharded_bytes + tp - 1u) / tp;
    return b;
}

bool check_flash_roles(const SafetensorsArchive& archive,
                       const HfModelConfig& cfg,
                       std::vector<std::string>& problems) {
    problems.clear();
    std::unordered_set<std::string> full;   // exact logical names
    std::unordered_set<std::string> bases;  // multi-part tensors: <base>.<one component>
    auto need = [&](const std::string& name) {
        full.insert(name);
        if (archive.find(name) == nullptr) problems.push_back("missing " + name);
    };
    auto need_exl3 = [&](const std::string& base) {
        bases.insert(base);
        for (const char* part : {".trellis", ".suh", ".svh"}) {
            if (archive.find(base + part) == nullptr) problems.push_back("missing " + base + part);
        }
    };
    auto need_mxfp4 = [&](const std::string& base) {
        bases.insert(base);
        for (const char* part : {".weight", ".weight_scale"}) {
            if (archive.find(base + part) == nullptr) problems.push_back("missing " + base + part);
        }
    };
    // An MTP linear ships as BF16; after the M7.5 requant its EXL3 parts sit next to it.
    auto need_mtp_linear = [&](const std::string& base) {
        need(base + ".weight");
        if (archive.find(base + ".trellis") != nullptr) need_exl3(base);
    };
    auto need_connection = [&](const std::string& pfx) {
        need(pfx + ".reader.read_logit");
        need(pfx + ".writer.retention_logit");
        need(pfx + ".writer.write_logit");
    };
    auto need_indexer = [&](const std::string& m, bool exl3_wq_b) {
        if (exl3_wq_b) need_exl3(m + "indexer_wq_b");
        else need(m + "indexer_wq_b.weight");
        need(m + "indexer_wk.weight");
        need(m + "indexer_weights_proj.weight");
        for (const char* n : {"indexer_q_input_norm", "indexer_k_norm"}) {
            need(m + n + ".weight");
            need(m + n + ".bias");
        }
    };

    std::vector<LayerSpec> specs;
    std::string err;
    if (!parse_hybrid_layer_pattern(cfg.hybrid_layer_pattern, specs, err)) {
        problems.push_back(err);
        return false;
    }
    for (size_t il = 0; il < specs.size(); ++il) {
        const std::string pfx = "model.language_model.layers." + std::to_string(il) + ".";
        const std::string m = pfx + "mixer.";
        need(pfx + "attention_norm.weight");
        need_connection(pfx + "attention_connection");
        for (const char* p : {"q_proj", "k_proj", "v_proj", "o_proj"}) need_exl3(m + p);
        if (specs[il].mixer == MixerType::Gdp) {
            need_exl3(m + "o_gate_proj");
            need(m + "o_norm.weight");
            need(m + "A_log");
            need(m + "dt_bias");
            need(m + "beta_proj.weight");
            need(m + "decay_proj.weight");
            need(m + "conv1d.weight");
        } else {
            need_indexer(m, true);
        }
        if (specs[il].ffn == FfnType::None) continue;
        need(pfx + "ffn_norm.weight");
        need_connection(pfx + "ffn_connection");
        const std::string f = pfx + "ffn.";
        if (specs[il].ffn == FfnType::Dense) {
            need_exl3(f + "w1");
            need_exl3(f + "w2");
            continue;
        }
        need(f + "gate.weight");
        need(f + "router_biases");
        need(f + "routed_expert_norm.weight");
        need_exl3(f + "routed_expert_up_proj");
        need_exl3(f + "routed_expert_down_proj");
        need_exl3(f + "shared_w1");
        need_exl3(f + "shared_w2");
        if (cfg.moe_shortcut_pos1) {
            need(f + "shortcut_moe_pre_norm.weight");
            need(f + "shortcut_moe_reader.read_logit");
        }
        for (uint32_t e = 0; e < cfg.num_routed_experts; ++e) {
            need_exl3(f + "experts." + std::to_string(e) + ".w1");
            need_exl3(f + "experts." + std::to_string(e) + ".w2");
        }
    }
    need("model.language_model.embed_tokens.weight");
    need("model.language_model.norm.weight");
    need("model.language_model.wide_residual_readout.read_logit");
    need_exl3("lm_head");

    if (cfg.mtp_num_hidden_layers > 0) {
        need_mtp_linear("mtp.fc");
        need("mtp.pre_fc_norm_embedding.weight");
        need("mtp.pre_fc_norm_hidden.weight");
        need("mtp.norm.weight");
        for (uint32_t l = 0; l < cfg.mtp_num_hidden_layers; ++l) {
            const std::string pfx = "mtp.layers." + std::to_string(l) + ".";
            const std::string m = pfx + "mixer.";
            need(pfx + "attention_norm.weight");
            for (const char* p : {"q_proj", "k_proj", "v_proj", "o_proj"}) need_mtp_linear(m + p);
            need_indexer(m, false);
            if (archive.find(m + "indexer_wq_b.trellis") != nullptr) need_exl3(m + "indexer_wq_b");
            need(pfx + "ffn_norm.weight");
            const std::string f = pfx + "ffn.";
            need(f + "gate.weight");
            need(f + "router_biases");
            need(f + "routed_expert_norm.weight");
            for (const char* p : {"routed_expert_up_proj", "routed_expert_down_proj", "shared_w1", "shared_w2"}) {
                need_mtp_linear(f + p);
            }
            for (uint32_t e = 0; e < cfg.num_routed_experts; ++e) {
                for (const char* w : {".w1", ".w2"}) {
                    const std::string base = f + "experts." + std::to_string(e) + w;
                    need_mxfp4(base);
                    if (archive.find(base + ".trellis") != nullptr) need_exl3(base);
                }
            }
        }
    }

    if (cfg.has_vision) {
        const std::string v = "model.vision_tower.";
        need(v + "ln_pre.weight");
        need(v + "patch_conv.weight");
        for (uint32_t l = 0; l < cfg.vision_num_layers; ++l) {
            const std::string pfx = v + "layers." + std::to_string(l) + ".";
            for (const char* p : {"attention.q_proj", "attention.k_proj", "attention.v_proj", "attention.o_proj",
                                  "attention_norm", "ffn_norm", "feed_forward.w1", "feed_forward.w2",
                                  "feed_forward.w3"}) {
                need(pfx + p + ".weight");
            }
        }
        const std::string pr = "model.multi_modal_projector.";
        need(pr + "patch_merger.weight");
        if (cfg.add_pre_mm_projector_layer_norm) need(pr + "pre_mm_projector_norm.weight");
        need(pr + "w_in.weight");
        need(pr + "w_out.weight");
    }

    // Every tensor of the archive must belong to one of the roles above.
    size_t unexpected = 0;
    for (const TensorView& t : archive.tensors()) {
        if (full.count(t.name) > 0) continue;
        const size_t dot = t.name.rfind('.');
        if (dot != std::string::npos && bases.count(t.name.substr(0, dot)) > 0) continue;
        if (++unexpected <= 32) problems.push_back("unexpected " + t.name);
    }
    if (unexpected > 32) {
        problems.push_back("... and " + std::to_string(unexpected - 32) + " more unexpected tensors");
    }
    return problems.empty();
}

}  // namespace spule::loader
