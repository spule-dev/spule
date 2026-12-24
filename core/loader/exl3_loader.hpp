// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_LOADER_EXL3_LOADER_HPP
#define SPULE_LOADER_EXL3_LOADER_HPP

#include <cstdint>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "loader/safetensors_mmap.hpp"
#include "strix_trellis.h"

namespace spule::loader {

enum class ShardMode : uint8_t {
    Replicated = 0,
    ColumnParallel = 1,  // split output_dim N across world_size
    RowParallel = 2,     // split input_dim I across world_size
};

struct ShardSpec {
    ShardMode mode = ShardMode::Replicated;
    uint32_t rank = 0;
    uint32_t world_size = 1;
};

struct Exl3LinearSpec {
    std::string prefix;
    uint32_t input_dim = 0;   // I (columns)
    uint32_t output_dim = 0;  // N (rows)
    // 2 * K: K = 1..8, or a half rate K = 1.5 / 2.5 / 3.5 (mul1 codebook, routed experts only).
    uint16_t bits_x2 = 0;
    strix_codebook codebook = STRIX_CODEBOOK_3INST;
    uint32_t marker = STRIX_EXL3_MARKER_3INST;
    const TensorView* trellis = nullptr;
    const TensorView* suh = nullptr;
    const TensorView* svh = nullptr;
    const TensorView* bias = nullptr;  // optional
};

struct Exl3ExpertGroupSpec {
    std::string layer_prefix;
    std::string proj_name;
    uint32_t num_experts = 0;
    std::vector<Exl3LinearSpec> experts;  // indexed by expert_id [0..num_experts-1]
};

struct Exl3EmbedSpec {
    std::string prefix;
    uint32_t vocab_size = 0;
    uint32_t hidden_size = 0;
    uint32_t groups = 0;
    uint32_t group_size = 0;
    uint32_t stride_i16 = 0;
    uint32_t bits = 0;
    strix_codebook codebook = STRIX_CODEBOOK_MUL1;
    const TensorView* trellis = nullptr;
    const TensorView* signs = nullptr;
};

struct CompanionTensorSpec {
    const TensorView* tensor = nullptr;
};

struct Exl3ModelInventory {
    size_t total_tensors = 0;
    std::vector<Exl3LinearSpec> dense_linears;
    std::vector<Exl3ExpertGroupSpec> expert_groups;
    std::vector<Exl3EmbedSpec> embeddings;
    std::vector<CompanionTensorSpec> companions;
};

bool build_exl3_inventory(
    const SafetensorsArchive& archive,
    Exl3ModelInventory& out,
    std::string& err);

// The EXL3 token embedding must have the vocabulary and width config.json names: the lookup
// kernel writes `hidden_size` floats per token into buffers sized from the config.
bool validate_exl3_embed(
    const Exl3EmbedSpec& spec,
    uint32_t vocab_size,
    uint32_t hidden_size,
    std::string& err);

bool prepare_dense_exl3_linear(
    strix_context ctx,
    const Exl3LinearSpec& spec,
    hipStream_t stream,
    strix_weights* out,
    std::string& err,
    const ShardSpec& shard = {});

}  // namespace spule::loader

#endif  // SPULE_LOADER_EXL3_LOADER_HPP
