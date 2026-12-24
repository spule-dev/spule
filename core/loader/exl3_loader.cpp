// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "loader/exl3_loader.hpp"

#include "loader/staged_upload.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <unordered_map>

namespace spule::loader {

namespace {

constexpr std::string_view kSuffixTrellis = ".trellis";
constexpr std::string_view kSuffixSuh = ".suh";
constexpr std::string_view kSuffixSvh = ".svh";
constexpr std::string_view kSuffixMul1 = ".mul1";
constexpr std::string_view kSuffixMcg = ".mcg";
constexpr std::string_view kSuffixSigns = ".signs";
constexpr std::string_view kSuffixBias = ".bias";

bool ends_with(std::string_view s, std::string_view suffix) noexcept {
    return s.size() >= suffix.size() &&
           s.substr(s.size() - suffix.size()) == suffix;
}

bool is_reserved_exl3_suffix(std::string_view name) noexcept {
    return ends_with(name, kSuffixTrellis) || ends_with(name, kSuffixSuh) ||
           ends_with(name, kSuffixSvh) || ends_with(name, kSuffixMul1) ||
           ends_with(name, kSuffixMcg) || ends_with(name, kSuffixSigns);
}

uint32_t read_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

float fp16_to_f32(uint16_t bits) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(bits) >> 15) & 1u;
    const uint32_t exp = (static_cast<uint32_t>(bits) >> 10) & 0x1Fu;
    const uint32_t frac = static_cast<uint32_t>(bits) & 0x3FFu;
    float val = 0.0f;
    if (exp == 0) {
        val = std::ldexp(static_cast<float>(frac), -24);
    } else if (exp == 31) {
        val = frac ? std::numeric_limits<float>::quiet_NaN()
                   : std::numeric_limits<float>::infinity();
    } else {
        val = std::ldexp(1.0f + static_cast<float>(frac) / 1024.0f, static_cast<int>(exp) - 15);
    }
    return sign ? -val : val;
}

float bf16_to_f32(uint16_t bits) noexcept {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Parses "<layer_prefix>.experts.<digits>.<proj_name>"
bool parse_expert_prefix(
    std::string_view prefix,
    std::string& layer_prefix,
    uint32_t& expert_id,
    std::string& proj_name) {
    constexpr std::string_view kMarker = ".experts.";
    const size_t pos = prefix.rfind(kMarker);
    if (pos == std::string_view::npos) {
        return false;
    }
    const std::string_view after = prefix.substr(pos + kMarker.size());
    const size_t dot = after.find('.');
    if (dot == std::string_view::npos || dot == 0 || dot + 1 >= after.size()) {
        return false;
    }
    const std::string_view id_str = after.substr(0, dot);
    uint64_t id = 0;
    for (char c : id_str) {
        if (c < '0' || c > '9') {
            return false;
        }
        id = id * 10u + static_cast<uint64_t>(c - '0');
        if (id > 65535u) {
            return false;
        }
    }
    layer_prefix = std::string(prefix.substr(0, pos));
    expert_id = static_cast<uint32_t>(id);
    proj_name = std::string(after.substr(dot + 1));
    return true;
}

bool decode_linear_spec(
    const SafetensorsArchive& archive,
    const std::unordered_map<std::string_view, size_t>& name_to_idx,
    std::vector<uint8_t>& consumed,
    std::string_view prefix,
    const TensorView& trellis,
    const TensorView& suh,
    const TensorView& svh,
    Exl3LinearSpec& spec,
    std::string& err) {
    if (trellis.dtype != DType::I16 && trellis.dtype != DType::U16) {
        err = "EXL3 trellis must be I16/U16: " + trellis.name;
        return false;
    }
    if (trellis.shape.size() != 3 || trellis.shape[0] <= 0 || trellis.shape[1] <= 0 ||
        trellis.shape[2] <= 0 || (trellis.shape[2] % 8) != 0) {
        err = "EXL3 trellis has invalid shape: " + trellis.name;
        return false;
    }

    const uint64_t input_dim = static_cast<uint64_t>(trellis.shape[0]) * 16u;
    const uint64_t output_dim = static_cast<uint64_t>(trellis.shape[1]) * 16u;
    // A 16x16 tile holds 16 * K uint16 words. Half rates exist for K = 1.5, 2.5 and 3.5 only.
    const uint64_t bits_x2 = static_cast<uint64_t>(trellis.shape[2]) / 8u;

    if (bits_x2 < 2 || bits_x2 > 16 || ((bits_x2 & 1u) != 0 && bits_x2 > 7)) {
        err = "EXL3 trellis bits out of supported range [1..8, 1.5, 2.5, 3.5]: " + trellis.name +
              " (2K=" + std::to_string(bits_x2) + ")";
        return false;
    }
    if (input_dim > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        output_dim > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        err = "EXL3 linear dimensions exceed INT32_MAX: " + std::string(prefix);
        return false;
    }
    if ((input_dim % 128u) != 0 || (output_dim % 128u) != 0) {
        err = "EXL3 linear dimensions must be multiples of 128: " + std::string(prefix);
        return false;
    }
    if (suh.dtype != DType::F16 || suh.shape.size() != 1 ||
        static_cast<uint64_t>(suh.shape[0]) != input_dim) {
        err = "EXL3 suh dtype/shape mismatch: " + suh.name;
        return false;
    }
    if (svh.dtype != DType::F16 || svh.shape.size() != 1 ||
        static_cast<uint64_t>(svh.shape[0]) != output_dim) {
        err = "EXL3 svh dtype/shape mismatch: " + svh.name;
        return false;
    }

    spec = Exl3LinearSpec{};
    spec.prefix = std::string(prefix);
    spec.input_dim = static_cast<uint32_t>(input_dim);
    spec.output_dim = static_cast<uint32_t>(output_dim);
    spec.bits_x2 = static_cast<uint16_t>(bits_x2);
    spec.trellis = &trellis;
    spec.suh = &suh;
    spec.svh = &svh;

    const std::string mul1_name = std::string(prefix) + std::string(kSuffixMul1);
    const std::string mcg_name = std::string(prefix) + std::string(kSuffixMcg);
    const std::string bias_name = std::string(prefix) + std::string(kSuffixBias);

    const bool has_mul1 = (name_to_idx.find(mul1_name) != name_to_idx.end());
    const bool has_mcg = (name_to_idx.find(mcg_name) != name_to_idx.end());
    if (has_mul1 && has_mcg) {
        err = "EXL3 linear has both .mul1 and .mcg markers: " + std::string(prefix);
        return false;
    }

    if (has_mul1) {
        const size_t idx = name_to_idx.at(mul1_name);
        const TensorView& tv = archive.tensors()[idx];
        if ((tv.dtype != DType::I32 && tv.dtype != DType::U32) || tv.nbytes != 4) {
            err = "EXL3 .mul1 marker must be scalar I32/U32: " + tv.name;
            return false;
        }
        const uint32_t marker = read_le32(tv.data);
        if (marker != STRIX_EXL3_MARKER_MUL1) {
            err = "EXL3 .mul1 marker value mismatch: " + tv.name;
            return false;
        }
        spec.codebook = STRIX_CODEBOOK_MUL1;
        spec.marker = STRIX_EXL3_MARKER_MUL1;
        consumed[idx] = 1;
    } else if (has_mcg) {
        const size_t idx = name_to_idx.at(mcg_name);
        const TensorView& tv = archive.tensors()[idx];
        if ((tv.dtype != DType::I32 && tv.dtype != DType::U32) || tv.nbytes != 4) {
            err = "EXL3 .mcg marker must be scalar I32/U32: " + tv.name;
            return false;
        }
        const uint32_t marker = read_le32(tv.data);
        if (marker != STRIX_EXL3_MARKER_MCG) {
            err = "EXL3 .mcg marker value mismatch: " + tv.name;
            return false;
        }
        spec.codebook = STRIX_CODEBOOK_MCG;
        spec.marker = STRIX_EXL3_MARKER_MCG;
        consumed[idx] = 1;
    } else {
        spec.codebook = STRIX_CODEBOOK_3INST;
        spec.marker = STRIX_EXL3_MARKER_3INST;
    }
    if ((spec.bits_x2 & 1u) != 0u && spec.codebook != STRIX_CODEBOOK_MUL1) {
        err = "half-integer EXL3 bitrates need the mul1 codebook: " + std::string(prefix);
        return false;
    }

    if (auto it = name_to_idx.find(bias_name); it != name_to_idx.end()) {
        const TensorView& bv = archive.tensors()[it->second];
        if (bv.shape.size() != 1 || static_cast<uint64_t>(bv.shape[0]) != output_dim) {
            err = "EXL3 bias shape mismatch: " + bv.name;
            return false;
        }
        if (bv.dtype != DType::F32 && bv.dtype != DType::F16 && bv.dtype != DType::BF16) {
            err = "EXL3 bias dtype unsupported: " + bv.name;
            return false;
        }
        spec.bias = &bv;
        consumed[it->second] = 1;
    }

    return true;
}

}  // namespace

bool build_exl3_inventory(
    const SafetensorsArchive& archive,
    Exl3ModelInventory& out,
    std::string& err) {
    out = Exl3ModelInventory{};
    const auto& tensors = archive.tensors();
    out.total_tensors = tensors.size();

    std::unordered_map<std::string_view, size_t> name_to_idx;
    name_to_idx.reserve(tensors.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
        name_to_idx.emplace(tensors[i].name, i);
    }

    std::vector<uint8_t> consumed(tensors.size(), 0);
    std::map<std::pair<std::string, std::string>, std::vector<std::pair<uint32_t, Exl3LinearSpec>>>
        grouped_experts;

    for (size_t i = 0; i < tensors.size(); ++i) {
        const TensorView& tv = tensors[i];
        if (!ends_with(tv.name, kSuffixTrellis)) {
            continue;
        }
        const std::string_view prefix(tv.name.data(), tv.name.size() - kSuffixTrellis.size());
        const std::string suh_name = std::string(prefix) + std::string(kSuffixSuh);
        const std::string svh_name = std::string(prefix) + std::string(kSuffixSvh);
        const std::string signs_name = std::string(prefix) + std::string(kSuffixSigns);

        auto it_suh = name_to_idx.find(suh_name);
        auto it_svh = name_to_idx.find(svh_name);
        auto it_signs = name_to_idx.find(signs_name);

        if (it_suh != name_to_idx.end() && it_svh != name_to_idx.end()) {
            Exl3LinearSpec spec;
            if (!decode_linear_spec(
                    archive,
                    name_to_idx,
                    consumed,
                    prefix,
                    tv,
                    tensors[it_suh->second],
                    tensors[it_svh->second],
                    spec,
                    err)) {
                return false;
            }
            consumed[i] = 1;
            consumed[it_suh->second] = 1;
            consumed[it_svh->second] = 1;

            std::string layer_prefix;
            uint32_t expert_id = 0;
            std::string proj_name;
            if (parse_expert_prefix(prefix, layer_prefix, expert_id, proj_name)) {
                grouped_experts[{std::move(layer_prefix), std::move(proj_name)}].emplace_back(
                    expert_id, std::move(spec));
            } else {
                if ((spec.bits_x2 & 1u) != 0u) {
                    err = "half-integer EXL3 bitrates are supported for routed experts only: " + spec.prefix;
                    return false;
                }
                out.dense_linears.push_back(std::move(spec));
            }
        } else if (it_signs != name_to_idx.end()) {
            const TensorView& sv = tensors[it_signs->second];
            if ((tv.dtype != DType::I16 && tv.dtype != DType::U16) || tv.shape.size() != 2 ||
                tv.shape[0] <= 0 || tv.shape[1] <= 0) {
                err = "quantized embedding trellis invalid: " + tv.name;
                return false;
            }
            if (sv.dtype != DType::F16 || sv.shape.size() != 2 ||
                sv.shape[0] <= 0 || sv.shape[1] <= 0) {
                err = "quantized embedding signs invalid (must be 2D F16): " + sv.name;
                return false;
            }
            const int64_t groups = sv.shape[0];
            const int64_t group_size = sv.shape[1];
            if (group_size != 32 && group_size != 64 && group_size != 128 && group_size != 256) {
                err = "quantized embedding unsupported group_size: " + sv.name;
                return false;
            }
            if (tv.shape[0] > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) ||
                groups > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) ||
                groups > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) / group_size) {
                err = "quantized embedding dimensions exceed uint32_t: " + tv.name;
                return false;
            }
            if ((tv.shape[1] % groups) != 0) {
                err = "quantized embedding trellis width not divisible by signs groups: " + tv.name;
                return false;
            }
            const int64_t stride_i16 = tv.shape[1] / groups;
            if (stride_i16 <= 1 || ((stride_i16 - 1) * 16) % group_size != 0) {
                err = "quantized embedding invalid stride_i16: " + tv.name;
                return false;
            }
            const int64_t bits_i64 = ((stride_i16 - 1) * 16) / group_size;
            if (bits_i64 < 1 || bits_i64 > 8) {
                err = "quantized embedding bits out of supported range [1..8]: " + tv.name;
                return false;
            }

            const std::string mul1_name = std::string(prefix) + std::string(kSuffixMul1);
            const std::string mcg_name = std::string(prefix) + std::string(kSuffixMcg);
            const bool has_mul1 = (name_to_idx.find(mul1_name) != name_to_idx.end());
            const bool has_mcg = (name_to_idx.find(mcg_name) != name_to_idx.end());
            if (has_mul1 && has_mcg) {
                err = "quantized embedding has both .mul1 and .mcg markers: " + std::string(prefix);
                return false;
            }
            if (has_mcg) {
                err = "quantized embedding only supports mul1 codebook: " + std::string(prefix);
                return false;
            }
            if (has_mul1) {
                const size_t midx = name_to_idx.at(mul1_name);
                const TensorView& mv = tensors[midx];
                if ((mv.dtype != DType::I32 && mv.dtype != DType::U32) || mv.nbytes != 4 ||
                    read_le32(mv.data) != STRIX_EXL3_MARKER_MUL1) {
                    err = "quantized embedding .mul1 marker invalid: " + mv.name;
                    return false;
                }
                consumed[midx] = 1;
            }

            Exl3EmbedSpec es;
            es.prefix = std::string(prefix);
            es.vocab_size = static_cast<uint32_t>(tv.shape[0]);
            es.groups = static_cast<uint32_t>(groups);
            es.group_size = static_cast<uint32_t>(group_size);
            es.hidden_size = static_cast<uint32_t>(groups * group_size);
            es.stride_i16 = static_cast<uint32_t>(stride_i16);
            es.bits = static_cast<uint32_t>(bits_i64);
            es.codebook = STRIX_CODEBOOK_MUL1;
            es.trellis = &tv;
            es.signs = &sv;
            out.embeddings.push_back(std::move(es));

            consumed[i] = 1;
            consumed[it_signs->second] = 1;
        } else {
            err = "orphaned EXL3 trellis tensor (missing suh/svh or signs): " + tv.name;
            return false;
        }
    }

    // Finalize expert groups in dense [0..num_experts-1] order.
    out.expert_groups.reserve(grouped_experts.size());
    for (auto& [key, entries] : grouped_experts) {
        std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });
        Exl3ExpertGroupSpec group;
        group.layer_prefix = key.first;
        group.proj_name = key.second;
        group.num_experts = static_cast<uint32_t>(entries.size());
        group.experts.reserve(entries.size());
        for (size_t idx = 0; idx < entries.size(); ++idx) {
            if (entries[idx].first != idx) {
                err = "non-contiguous expert IDs in " + group.layer_prefix + ".experts.*." +
                      group.proj_name + " (expected " + std::to_string(idx) + ", got " +
                      std::to_string(entries[idx].first) + ")";
                return false;
            }
            group.experts.push_back(std::move(entries[idx].second));
        }
        out.expert_groups.push_back(std::move(group));
    }

    // Collect companion tensors and fail on any orphaned EXL3 metadata suffixes.
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (consumed[i]) {
            continue;
        }
        if (is_reserved_exl3_suffix(tensors[i].name)) {
            err = "orphaned EXL3 auxiliary tensor: " + tensors[i].name;
            return false;
        }
        out.companions.push_back(CompanionTensorSpec{&tensors[i]});
    }

    return true;
}

bool validate_exl3_embed(
    const Exl3EmbedSpec& spec,
    uint32_t vocab_size,
    uint32_t hidden_size,
    std::string& err) {
    if (spec.vocab_size != vocab_size || spec.hidden_size != hidden_size) {
        err = "quantized embedding " + spec.prefix + " is [" + std::to_string(spec.vocab_size) + ", " +
              std::to_string(spec.hidden_size) + "], but config.json expects [" +
              std::to_string(vocab_size) + ", " + std::to_string(hidden_size) + "]";
        return false;
    }
    return true;
}

bool prepare_dense_exl3_linear(
    strix_context ctx,
    const Exl3LinearSpec& spec,
    hipStream_t stream,
    strix_weights* out,
    std::string& err,
    const ShardSpec& shard) {
    if (!ctx || !out || !spec.trellis || !spec.suh || !spec.svh ||
        !spec.trellis->data || !spec.suh->data || !spec.svh->data) {
        err = "invalid arguments to prepare_dense_exl3_linear";
        return false;
    }
    if (shard.world_size == 0u || shard.rank >= shard.world_size ||
        (shard.mode != ShardMode::Replicated && shard.mode != ShardMode::ColumnParallel &&
         shard.mode != ShardMode::RowParallel)) {
        err = "invalid shard spec for " + spec.prefix;
        return false;
    }
    if (spec.input_dim == 0u || spec.output_dim == 0u ||
        spec.input_dim > static_cast<uint32_t>(INT32_MAX) ||
        spec.output_dim > static_cast<uint32_t>(INT32_MAX) ||
        (spec.input_dim % 128u) != 0u || (spec.output_dim % 128u) != 0u ||
        spec.bits_x2 < 2u || spec.bits_x2 > 16u) {
        err = "invalid EXL3 dimensions or bits for " + spec.prefix;
        return false;
    }
    if ((spec.bits_x2 & 1u) != 0u) {
        err = "half-integer EXL3 bitrates are supported for routed experts only: " + spec.prefix;
        return false;
    }
    const uint64_t exp_suh_bytes = static_cast<uint64_t>(spec.input_dim) * sizeof(uint16_t);
    const uint64_t exp_svh_bytes = static_cast<uint64_t>(spec.output_dim) * sizeof(uint16_t);
    const uint64_t exp_trellis_bytes =
        static_cast<uint64_t>(spec.input_dim / 16u) *
        static_cast<uint64_t>(spec.output_dim / 16u) *
        static_cast<uint64_t>(spec.bits_x2) * 8u * sizeof(uint16_t);
    if (spec.suh->nbytes != exp_suh_bytes || spec.svh->nbytes != exp_svh_bytes ||
        spec.trellis->nbytes != exp_trellis_bytes) {
        err = "EXL3 tensor byte size mismatch for " + spec.prefix;
        return false;
    }
    if (spec.bias != nullptr) {
        if (!spec.bias->data) {
            err = "EXL3 bias tensor has null data for " + spec.prefix;
            return false;
        }
        size_t bias_elem_bytes = 0u;
        if (spec.bias->dtype == DType::F32) {
            bias_elem_bytes = sizeof(float);
        } else if (spec.bias->dtype == DType::F16 || spec.bias->dtype == DType::BF16) {
            bias_elem_bytes = sizeof(uint16_t);
        } else {
            err = "unsupported EXL3 bias dtype for " + spec.prefix;
            return false;
        }
        const uint64_t exp_bias_bytes = static_cast<uint64_t>(spec.output_dim) * bias_elem_bytes;
        if (spec.bias->nbytes != exp_bias_bytes) {
            err = "EXL3 bias byte size mismatch for " + spec.prefix;
            return false;
        }
    }

    const bool do_shard = (shard.world_size > 1u && shard.mode != ShardMode::Replicated);
    uint32_t local_in = spec.input_dim;
    uint32_t local_out = spec.output_dim;
    std::vector<uint8_t> trellis_buf;
    const uint8_t* trellis_ptr = spec.trellis->data;
    uint64_t trellis_bytes = static_cast<uint64_t>(spec.trellis->nbytes);
    const uint8_t* suh_ptr = spec.suh->data;
    uint64_t suh_bytes = static_cast<uint64_t>(spec.suh->nbytes);
    const uint8_t* svh_ptr = spec.svh->data;
    uint64_t svh_bytes = static_cast<uint64_t>(spec.svh->nbytes);
    size_t bias_offset_elems = 0u;
    bool include_bias = (spec.bias != nullptr);

    if (do_shard && shard.mode == ShardMode::RowParallel) {
        if ((spec.input_dim % shard.world_size) != 0u) {
            err = "RowParallel input_dim not divisible by world_size for " + spec.prefix;
            return false;
        }
        local_in = spec.input_dim / shard.world_size;
        if ((local_in % 128u) != 0u) {
            err = "RowParallel local input_dim must be a multiple of 128 for " + spec.prefix;
            return false;
        }
        if ((spec.trellis->nbytes % shard.world_size) != 0u) {
            err = "RowParallel trellis byte size not divisible by world_size for " + spec.prefix;
            return false;
        }
        trellis_bytes = static_cast<uint64_t>(spec.trellis->nbytes / shard.world_size);
        trellis_ptr = spec.trellis->data + static_cast<size_t>(shard.rank) * trellis_bytes;
        suh_bytes = static_cast<uint64_t>(local_in) * sizeof(uint16_t);
        suh_ptr = spec.suh->data + static_cast<size_t>(shard.rank) * suh_bytes;
        include_bias = (spec.bias != nullptr && shard.rank == 0u);
    } else if (do_shard && shard.mode == ShardMode::ColumnParallel) {
        if ((spec.output_dim % shard.world_size) != 0u) {
            err = "ColumnParallel output_dim not divisible by world_size for " + spec.prefix;
            return false;
        }
        local_out = spec.output_dim / shard.world_size;
        if ((local_out % 128u) != 0u) {
            err = "ColumnParallel local output_dim must be a multiple of 128 for " + spec.prefix;
            return false;
        }
        const size_t n_ti = static_cast<size_t>(spec.input_dim) / 16u;
        const size_t full_row_bytes =
            static_cast<size_t>(spec.output_dim / 16u) * static_cast<size_t>(spec.bits_x2 * 8u) *
            sizeof(uint16_t);
        const size_t local_row_bytes =
            static_cast<size_t>(local_out / 16u) * static_cast<size_t>(spec.bits_x2 * 8u) *
            sizeof(uint16_t);
        if (spec.trellis->nbytes != n_ti * full_row_bytes) {
            err = "ColumnParallel trellis byte size mismatch for " + spec.prefix;
            return false;
        }
        trellis_bytes = static_cast<uint64_t>(n_ti) * static_cast<uint64_t>(local_row_bytes);
        trellis_buf.resize(static_cast<size_t>(trellis_bytes));
        const size_t col_byte_off = static_cast<size_t>(shard.rank) * local_row_bytes;
        // Read whole row groups (sequential, ≤ 64 MiB at a time) and keep this rank's columns.
        const size_t rows_per_read = std::max<size_t>(1u, (size_t{64} << 20) / full_row_bytes);
        std::vector<uint8_t> rows_buf(std::min(n_ti, rows_per_read) * full_row_bytes);
        for (size_t t0 = 0; t0 < n_ti; t0 += rows_per_read) {
            const size_t nr = std::min(rows_per_read, n_ti - t0);
            if (!read_mapped(rows_buf.data(), spec.trellis->data + t0 * full_row_bytes, nr * full_row_bytes, err)) {
                err = spec.prefix + ": " + err;
                return false;
            }
            for (size_t ti = 0; ti < nr; ++ti) {
                std::memcpy(trellis_buf.data() + (t0 + ti) * local_row_bytes,
                            rows_buf.data() + ti * full_row_bytes + col_byte_off, local_row_bytes);
            }
        }
        trellis_ptr = trellis_buf.data();
        svh_bytes = static_cast<uint64_t>(local_out) * sizeof(uint16_t);
        svh_ptr = spec.svh->data + static_cast<size_t>(shard.rank) * svh_bytes;
        bias_offset_elems = static_cast<size_t>(shard.rank) * static_cast<size_t>(local_out);
    }

    std::vector<float> bias_f32;
    strix_host_region bias_region{};
    if (include_bias && spec.bias != nullptr) {
        if (spec.bias->dtype == DType::F32) {
            bias_region.data = spec.bias->data + bias_offset_elems * sizeof(float);
            bias_region.bytes = static_cast<uint64_t>(local_out) * sizeof(float);
        } else {
            const size_t n = local_out;
            bias_f32.resize(n);
            for (size_t i = 0; i < n; ++i) {
                uint16_t bits = 0;
                std::memcpy(&bits, spec.bias->data + (bias_offset_elems + i) * 2u, 2u);
                bias_f32[i] = (spec.bias->dtype == DType::F16) ? fp16_to_f32(bits)
                                                               : bf16_to_f32(bits);
            }
            bias_region.data = bias_f32.data();
            bias_region.bytes = static_cast<uint64_t>(bias_f32.size() * sizeof(float));
        }
    }

    // Hand the runtime pinned copies of the parts, not the mapped checkpoint: HIP would pin the
    // mapped pages for the upload and the loader could not drop them afterwards (staged_upload.hpp).
    // strix_weights_prepare_parts synchronizes before it returns, so the scratch can be reused.
    {
        const uint64_t staged = trellis_bytes + suh_bytes + svh_bytes + bias_region.bytes;
        auto* pin = static_cast<uint8_t*>(staged_uploader().pinned_scratch(static_cast<size_t>(staged), err));
        if (pin == nullptr) return false;
        // read_mapped: pread() out of the checkpoint file, memcpy for host buffers built above.
        if (!read_mapped(pin, trellis_ptr, static_cast<size_t>(trellis_bytes), err) ||
            !read_mapped(pin + trellis_bytes, suh_ptr, static_cast<size_t>(suh_bytes), err) ||
            !read_mapped(pin + trellis_bytes + suh_bytes, svh_ptr, static_cast<size_t>(svh_bytes), err)) {
            err = spec.prefix + ": " + err;
            return false;
        }
        trellis_ptr = pin;
        suh_ptr = pin + trellis_bytes;
        svh_ptr = pin + trellis_bytes + suh_bytes;
        if (bias_region.bytes > 0) {
            uint8_t* b = pin + trellis_bytes + suh_bytes + svh_bytes;
            if (!read_mapped(b, bias_region.data, static_cast<size_t>(bias_region.bytes), err)) {
                err = spec.prefix + ": " + err;
                return false;
            }
            bias_region.data = b;
        }
    }

    strix_exl3_parts_desc desc{};
    desc.struct_size = sizeof(desc);
    desc.abi_version = STRIX_TRELLIS_ABI_VERSION;
    desc.transport_version = STRIX_TRELLIS_TRANSPORT_VERSION;
    desc.bits_x2 = spec.bits_x2;
    desc.rows = local_out;
    desc.columns = local_in;
    desc.codebook = spec.codebook;
    desc.marker = spec.marker;
    desc.trellis = {trellis_ptr, trellis_bytes};
    desc.suh = {suh_ptr, suh_bytes};
    desc.svh = {svh_ptr, svh_bytes};
    desc.bias = bias_region;

    strix_stream st{};
    st.struct_size = sizeof(st);
    st.abi_version = STRIX_TRELLIS_ABI_VERSION;
    st.hip_stream = static_cast<void*>(stream);

    const strix_status rc = strix_weights_prepare_parts(ctx, &desc, &st, out);
    if (rc != STRIX_SUCCESS) {
        err = "strix_weights_prepare_parts failed for " + spec.prefix + ": " +
              strix_status_string(rc);
        return false;
    }
    if (!trellis_buf.empty() || !bias_f32.empty()) {
        // Ensure async H2D copies from temporary host buffers finish before vector destruction.
        if (hipStreamSynchronize(stream) != hipSuccess) {
            (void)strix_weights_destroy(*out);
            *out = nullptr;
            err = "hipStreamSynchronize failed after sharded prepare for " + spec.prefix;
            return false;
        }
    }
    return true;
}

}  // namespace spule::loader
