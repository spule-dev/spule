// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_KERNELS_EXL3_MOE_HPP
#define SPULE_KERNELS_EXL3_MOE_HPP

#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime.h>

#include "loader/expert_bank_packer.hpp"

namespace spule::kernels {

enum class MoeActivation : uint32_t {
    ClampedRelu2 = 0,
};

struct Exl3MoeParams {
    const loader::ExpertBankGpu* w1_bank = nullptr;  // [I -> H]
    const loader::ExpertBankGpu* w2_bank = nullptr;  // [H -> I]
    const float* d_input = nullptr;                  // [T, I]
    const int32_t* d_expert_ids = nullptr;           // [T, top_k]
    const float* d_expert_weights = nullptr;         // [T, top_k]
    float* d_output = nullptr;                       // [T, I]
    void* d_workspace = nullptr;
    size_t workspace_bytes = 0;
    uint32_t num_tokens = 0;
    uint32_t top_k = 0;
    MoeActivation activation = MoeActivation::ClampedRelu2;
    float act_clamp_scale = 16.0f;
    float routed_scale = 1.0f;
};

size_t exl3_moe_workspace_bytes(
    uint32_t num_tokens,
    uint32_t top_k,
    uint32_t input_dim,
    uint32_t hidden_dim);

hipError_t launch_exl3_moe(
    const Exl3MoeParams& params,
    hipStream_t stream);

}  // namespace spule::kernels

#endif  // SPULE_KERNELS_EXL3_MOE_HPP
