// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "loader/tensor_name_map.hpp"

#include <array>
#include <cctype>
#include <utility>

namespace spule::loader {

namespace {

struct Rule {
    std::string_view physical;  // component path, matched up to a '.' or the end of the name
    std::string_view logical;
};

// Mixer part of a block (GDP at 'M', sparse MQA at '*', and the MTP layer).
constexpr std::array<Rule, 22> kMixerRules{{
    {"attention.wq", "mixer.q_proj"},
    {"attention.wk", "mixer.k_proj"},
    {"attention.wv", "mixer.v_proj"},
    {"attention.wo_gate", "mixer.o_gate_proj"},
    {"attention.wo", "mixer.o_proj"},
    {"attention.o_norm", "mixer.o_norm"},
    {"attention.decay.A_log", "mixer.A_log"},
    {"attention.decay.dt_bias", "mixer.dt_bias"},
    {"attention.w_beta", "mixer.beta_proj"},
    {"attention.w_decay", "mixer.decay_proj"},
    {"attention.q_conv1d", "mixer.q_conv1d"},
    {"attention.k_conv1d", "mixer.k_conv1d"},
    {"attention.v_conv1d", "mixer.v_conv1d"},
    {"attention.indexer.wq_b", "mixer.indexer_wq_b"},
    {"attention.indexer.wk", "mixer.indexer_wk"},
    {"attention.indexer.weights_proj", "mixer.indexer_weights_proj"},
    {"attention.indexer.q_input_norm", "mixer.indexer_q_input_norm"},
    {"attention.indexer.k_norm", "mixer.indexer_k_norm"},
    {"attention_norm", "attention_norm"},
    {"attention_connection.writer.discount.retention_logit", "attention_connection.writer.retention_logit"},
    {"attention_connection.writer.write_logit", "attention_connection.writer.write_logit"},
    {"attention_connection.reader.read_logit", "attention_connection.reader.read_logit"},
}};

// MoE FFN of a block (stored under the mixer's position).
constexpr std::array<Rule, 10> kMoeRules{{
    {"experts", "ffn.experts"},
    {"gate", "ffn.gate"},
    {"router_biases", "ffn.router_biases"},
    {"routed_expert_up_proj", "ffn.routed_expert_up_proj"},
    {"routed_expert_down_proj", "ffn.routed_expert_down_proj"},
    {"routed_expert_norm", "ffn.routed_expert_norm"},
    {"shared_experts.w1", "ffn.shared_w1"},
    {"shared_experts.w2", "ffn.shared_w2"},
    {"shortcut_moe_pre_norm", "ffn.shortcut_moe_pre_norm"},
    {"shortcut_moe_reader", "ffn.shortcut_moe_reader"},
}};

// Dense FFN (stored under its own '-' position).
constexpr std::array<Rule, 2> kDenseRules{{
    {"ffn.ffn.w1", "ffn.w1"},
    {"ffn.ffn.w2", "ffn.w2"},
}};

// Norm and residual-stream connection of any FFN.
constexpr std::array<Rule, 4> kFfnCommonRules{{
    {"ffn_norm", "ffn_norm"},
    {"ffn_connection.writer.discount.retention_logit", "ffn_connection.writer.retention_logit"},
    {"ffn_connection.writer.write_logit", "ffn_connection.writer.write_logit"},
    {"ffn_connection.reader.read_logit", "ffn_connection.reader.read_logit"},
}};

// Whole-name prefixes outside the layer stack (trunk head, MTP head, vision).
constexpr std::array<Rule, 14> kTopRules{{
    {"tok_embeddings", "model.language_model.embed_tokens"},
    {"norm", "model.language_model.norm"},
    {"output", "lm_head"},
    {"wide_residual_readout", "model.language_model.wide_residual_readout"},
    {"mtp_linear", "mtp.fc"},
    {"mtp_norm_e", "mtp.pre_fc_norm_embedding"},
    {"mtp_norm_h", "mtp.pre_fc_norm_hidden"},
    {"mtp_norm", "mtp.norm"},
    {"vision_encoder.ln_pre", "model.vision_tower.ln_pre"},
    {"vision_encoder.patch_conv", "model.vision_tower.patch_conv"},
    {"patch_merger.merging_layer", "model.multi_modal_projector.patch_merger"},
    {"pre_mm_projector_norm", "model.multi_modal_projector.pre_mm_projector_norm"},
    {"vision_language_adapter.w_in", "model.multi_modal_projector.w_in"},
    {"vision_language_adapter.w_out", "model.multi_modal_projector.w_out"},
}};

// Vision transformer layer parts.
constexpr std::array<Rule, 9> kVisionLayerRules{{
    {"attention.wq", "attention.q_proj"},
    {"attention.wk", "attention.k_proj"},
    {"attention.wv", "attention.v_proj"},
    {"attention.wo", "attention.o_proj"},
    {"attention_norm", "attention_norm"},
    {"ffn_norm", "ffn_norm"},
    {"feed_forward.w1", "feed_forward.w1"},
    {"feed_forward.w2", "feed_forward.w2"},
    {"feed_forward.w3", "feed_forward.w3"},
}};

// The tail after a matched component: a dotted suffix of plain identifiers (".weight", ".trellis",
// ".bias", ".weight_scale", ...). An empty tail is accepted for bare tensors such as router_biases.
bool valid_tail(std::string_view tail) noexcept {
    if (tail.empty()) return true;
    if (tail.front() != '.' || tail.size() < 2) return false;
    for (size_t i = 1; i < tail.size(); ++i) {
        const char c = tail[i];
        const bool ok = std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.';
        if (!ok || (c == '.' && tail[i - 1] == '.')) return false;
    }
    return tail.back() != '.';
}

// Expert tails are ".<id>.w1<tail>" or ".<id>.w2<tail>".
bool valid_expert_tail(std::string_view tail) noexcept {
    if (tail.size() < 4 || tail.front() != '.') return false;
    size_t i = 1;
    while (i < tail.size() && std::isdigit(static_cast<unsigned char>(tail[i]))) ++i;
    if (i == 1 || i >= tail.size() || tail[i] != '.') return false;
    if (i > 2 && tail[1] == '0') return false;  // no leading zeros, as for layer indices
    const std::string_view proj = tail.substr(i + 1, 2);
    if (proj != "w1" && proj != "w2") return false;
    return valid_tail(tail.substr(i + 3));
}

template <size_t N>
bool apply_rules(const std::array<Rule, N>& rules, std::string_view rest, std::string& out_rel) {
    for (const Rule& r : rules) {
        if (rest.size() < r.physical.size() ||
            rest.compare(0, r.physical.size(), r.physical) != 0) {
            continue;
        }
        const std::string_view tail = rest.substr(r.physical.size());
        if (!tail.empty() && tail.front() != '.') continue;  // "wo" must not match "wo_gate"
        const bool ok = (r.physical == "experts") ? valid_expert_tail(tail) : valid_tail(tail);
        if (!ok) return false;
        out_rel.assign(r.logical);
        out_rel.append(tail);
        return true;
    }
    return false;
}

bool parse_index(std::string_view s, size_t& pos, uint32_t& out) noexcept {
    const size_t start = pos;
    uint64_t v = 0;
    while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) {
        v = v * 10u + static_cast<uint64_t>(s[pos] - '0');
        if (v > 1000000u) return false;
        ++pos;
    }
    if (pos == start || pos >= s.size() || s[pos] != '.') return false;
    if (pos - start > 1 && s[start] == '0') return false;  // no leading zeros
    ++pos;
    out = static_cast<uint32_t>(v);
    return true;
}

}  // namespace

bool TensorNameMap::mistral_large5(const std::string& pattern, TensorNameMap& out, std::string& err) {
    out = TensorNameMap{};
    if (pattern.empty()) {
        err = "mistral_large5 name map: empty hybrid_layer_pattern";
        return false;
    }
    out.block_of_pos_.assign(pattern.size(), -1);
    int32_t block = -1;
    bool ffn_seen = false;
    for (size_t p = 0; p < pattern.size(); ++p) {
        const char c = pattern[p];
        if (c == 'M' || c == '*') {
            ++block;
            ffn_seen = false;
            out.block_of_pos_[p] = block;
        } else if (c == '-' || c == 'E') {
            if (block < 0 || ffn_seen) {
                err = "mistral_large5 name map: FFN without its own mixer at position " + std::to_string(p);
                return false;
            }
            ffn_seen = true;
            out.block_of_pos_[p] = (c == '-') ? block : -1;
        } else {
            err = std::string("mistral_large5 name map: unknown pattern token '") + c + "'";
            return false;
        }
    }
    out.pattern_ = pattern;
    out.num_blocks_ = static_cast<uint32_t>(block + 1);
    out.active_ = true;
    return true;
}

bool TensorNameMap::map_layer(uint32_t pos, std::string_view rest, std::string& logical) const {
    if (pos >= pattern_.size() || block_of_pos_[pos] < 0) return false;
    const char c = pattern_[pos];
    const bool moe_follows = (pos + 1 < pattern_.size()) && pattern_[pos + 1] == 'E';
    std::string rel;
    bool ok = false;
    if (c == 'M' || c == '*') {
        ok = apply_rules(kMixerRules, rest, rel);
        if (ok) {
            // GDP-only parts must not appear at an MQA position and vice versa.
            const bool gdp_part = rel.rfind("mixer.o_gate_proj", 0) == 0 || rel.rfind("mixer.o_norm", 0) == 0 ||
                                  rel.rfind("mixer.A_log", 0) == 0 || rel.rfind("mixer.dt_bias", 0) == 0 ||
                                  rel.rfind("mixer.beta_proj", 0) == 0 || rel.rfind("mixer.decay_proj", 0) == 0 ||
                                  rel.find("_conv1d") != std::string::npos;
            const bool mqa_part = rel.rfind("mixer.indexer_", 0) == 0;
            if ((c == '*' && gdp_part) || (c == 'M' && mqa_part)) return false;
        } else if (moe_follows) {
            ok = apply_rules(kMoeRules, rest, rel) || apply_rules(kFfnCommonRules, rest, rel);
        }
    } else if (c == '-') {
        ok = apply_rules(kDenseRules, rest, rel) || apply_rules(kFfnCommonRules, rest, rel);
    }
    if (!ok) return false;
    logical = "model.language_model.layers." + std::to_string(block_of_pos_[pos]) + "." + rel;
    return true;
}

bool TensorNameMap::map(std::string_view physical, std::string& logical, std::string& err) const {
    if (!active_) {
        logical.assign(physical);
        return true;
    }
    auto fail = [&]() {
        err = "mistral_large5: no mapping for tensor '" + std::string(physical) + "'";
        return false;
    };
    constexpr std::string_view kLayers = "layers.";
    constexpr std::string_view kMtpLayers = "mtp_layers.";
    constexpr std::string_view kVisionLayers = "vision_encoder.transformer.layers.";
    if (physical.rfind(kLayers, 0) == 0) {
        size_t pos = kLayers.size();
        uint32_t p = 0;
        if (!parse_index(physical, pos, p)) return fail();
        if (!map_layer(p, physical.substr(pos), logical)) return fail();
        return true;
    }
    if (physical.rfind(kMtpLayers, 0) == 0) {
        size_t pos = kMtpLayers.size();
        uint32_t l = 0;
        if (!parse_index(physical, pos, l)) return fail();
        const std::string_view rest = physical.substr(pos);
        std::string rel;
        bool ok = apply_rules(kMixerRules, rest, rel);
        if (ok && (rel.find("_conv1d") != std::string::npos || rel.rfind("mixer.o_gate_proj", 0) == 0 ||
                   rel.rfind("mixer.A_log", 0) == 0 || rel.rfind("mixer.dt_bias", 0) == 0 ||
                   rel.rfind("mixer.beta_proj", 0) == 0 || rel.rfind("mixer.decay_proj", 0) == 0 ||
                   rel.rfind("mixer.o_norm", 0) == 0)) {
            return fail();  // the MTP layer has a sparse-MQA mixer only
        }
        if (!ok) ok = apply_rules(kMoeRules, rest, rel) || apply_rules(kFfnCommonRules, rest, rel);
        if (!ok) return fail();
        logical = "mtp.layers." + std::to_string(l) + "." + rel;
        return true;
    }
    if (physical.rfind(kVisionLayers, 0) == 0) {
        size_t pos = kVisionLayers.size();
        uint32_t l = 0;
        if (!parse_index(physical, pos, l)) return fail();
        std::string rel;
        if (!apply_rules(kVisionLayerRules, physical.substr(pos), rel)) return fail();
        logical = "model.vision_tower.layers." + std::to_string(l) + "." + rel;
        return true;
    }
    std::string rel;
    if (!apply_rules(kTopRules, physical, rel)) return fail();
    logical = std::move(rel);
    return true;
}

}  // namespace spule::loader
