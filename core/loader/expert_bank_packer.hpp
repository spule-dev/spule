// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_LOADER_EXPERT_BANK_PACKER_HPP
#define SPULE_LOADER_EXPERT_BANK_PACKER_HPP

#include <cstdint>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "loader/exl3_loader.hpp"

namespace spule::loader {

struct alignas(16) ExpertDescriptor {
    uint64_t trellis_byte_offset = 0;
    uint32_t suh_elem_offset = 0;
    uint32_t svh_elem_offset = 0;
    uint16_t bits_x2 = 0;  // 2 * K; odd values are the half rates (mul1)
    uint16_t codebook = 0;
    uint32_t reserved = 0;
};

struct ExpertBankLayout {
    uint32_t num_experts = 0;
    uint32_t input_dim = 0;
    uint32_t output_dim = 0;
    uint64_t total_trellis_bytes = 0;
    uint64_t total_suh_bytes = 0;
    uint64_t total_svh_bytes = 0;
    bool shared_suh = false;
    bool uniform_bits = true;
    uint16_t min_bits_x2 = 0;
    uint16_t max_bits_x2 = 0;
    std::vector<ExpertDescriptor> descriptors;
};

struct ExpertBankGpu {
    ExpertBankLayout layout;
    uint8_t* d_trellis = nullptr;
    uint16_t* d_suh = nullptr;
    uint16_t* d_svh = nullptr;
    ExpertDescriptor* d_descriptors = nullptr;

    ExpertBankGpu() = default;
    ~ExpertBankGpu();

    ExpertBankGpu(const ExpertBankGpu&) = delete;
    ExpertBankGpu& operator=(const ExpertBankGpu&) = delete;
    ExpertBankGpu(ExpertBankGpu&& other) noexcept;
    ExpertBankGpu& operator=(ExpertBankGpu&& other) noexcept;

    void release() noexcept;
};

bool compute_expert_bank_layout(
    const Exl3ExpertGroupSpec& group,
    ExpertBankLayout& out,
    std::string& err,
    const ShardSpec& shard = {});

bool pack_expert_bank_to_gpu(
    const Exl3ExpertGroupSpec& group,
    hipStream_t stream,
    ExpertBankGpu& out,
    std::string& err,
    const ShardSpec& shard = {});

}  // namespace spule::loader

#endif  // SPULE_LOADER_EXPERT_BANK_PACKER_HPP
