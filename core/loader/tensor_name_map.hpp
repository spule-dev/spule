// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_LOADER_TENSOR_NAME_MAP_HPP
#define SPULE_LOADER_TENSOR_NAME_MAP_HPP

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace spule::loader {

// Maps checkpoint-native tensor names to the logical names the engine looks up (the HF NemoChonk
// layout: model.language_model.layers.<block>.mixer.q_proj, ...). The default map is the identity.
//
// Mistral-native checkpoints (NemoChonk-Flash) index layers by hybrid-pattern position: mixer
// weights under the mixer's position, MoE weights under the preceding mixer's position, dense FFN
// weights under their own position. The map turns positions into blocks (one mixer plus its FFN)
// and renames every component. It is strict: a name no rule accepts is an error, so a mapping
// gap fails loudly at open instead of leaving a tensor unused.
//
// GDP convolutions come as separate q/k/v tensors; they map to mixer.{q,k,v}_conv1d.weight and the
// archive concatenates them into the logical mixer.conv1d.weight (see SafetensorsArchive).
class TensorNameMap {
public:
    TensorNameMap() = default;

    static bool mistral_large5(const std::string& hybrid_layer_pattern, TensorNameMap& out, std::string& err);

    bool active() const noexcept { return active_; }

    // physical -> logical. Identity when inactive. Returns false with err for an unmapped name.
    bool map(std::string_view physical, std::string& logical, std::string& err) const;

    // Number of mixer blocks of the pattern (0 when inactive).
    uint32_t num_blocks() const noexcept { return num_blocks_; }

private:
    bool map_layer(uint32_t pos, std::string_view rest, std::string& logical) const;

    bool active_ = false;
    std::string pattern_;
    std::vector<int32_t> block_of_pos_;  // block index per position, -1 for an 'E' position
    uint32_t num_blocks_ = 0;
};

}  // namespace spule::loader

#endif  // SPULE_LOADER_TENSOR_NAME_MAP_HPP
