// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_LOADER_MODEL_ARCHIVE_HPP
#define SPULE_LOADER_MODEL_ARCHIVE_HPP

#include <cstdint>
#include <string>
#include <vector>

#include "loader/hf_config.hpp"
#include "loader/safetensors_mmap.hpp"

namespace spule::loader {

// Opens the model's safetensors for the parsed config: for the Mistral-native dialect with the
// physical -> logical name map and the extra sources named by spule-model.json; otherwise as before.
bool open_model_archive(const std::string& model_dir,
                        const HfModelConfig& cfg,
                        SafetensorsArchive& archive,
                        std::string& err);

// Rough per-rank weight footprint, from tensor sizes alone (no layout padding, no runtime buffers).
// Large tensors are assumed split across ranks, small ones (norms, biases, scales) and the token
// embedding replicated. Large tensors the engine replicates (single-KV-head k/v projections, routed
// down projections) are counted as split too, so this is a lower bound for the early out-of-memory
// check, not an exact count.
struct WeightBudget {
    uint64_t trunk_bytes = 0;     // everything outside the groups below
    uint64_t experts_bytes = 0;   // routed experts of the trunk
    uint64_t embed_bytes = 0;     // token embedding (replicated)
    uint64_t mtp_bytes = 0;
    uint64_t vision_bytes = 0;
    uint64_t replicated_bytes = 0;
    uint64_t sharded_bytes = 0;
    uint64_t per_rank_bytes = 0;  // replicated + sharded / tp_size, over the included groups
    uint64_t tensor_count = 0;
};

// True for X.weight / X.weight_scale when X.trellis exists: the requantized EXL3 linear replaces it.
bool superseded_by_exl3(const SafetensorsArchive& archive, const std::string& name);

WeightBudget estimate_weight_budget(const SafetensorsArchive& archive,
                                    uint32_t tp_size,
                                    bool include_mtp,
                                    bool include_vision);

// Checks that every block, the MTP head and the vision tower of a Mistral-native checkpoint have the
// logical tensors their role needs (after renaming), with all experts present. Returns false and
// lists what is missing. Used by --inspect-model as the end-to-end check of the name map.
bool check_flash_roles(const SafetensorsArchive& archive,
                       const HfModelConfig& cfg,
                       std::vector<std::string>& problems);

}  // namespace spule::loader

#endif  // SPULE_LOADER_MODEL_ARCHIVE_HPP
