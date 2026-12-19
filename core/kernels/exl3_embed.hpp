// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_KERNELS_EXL3_EMBED_HPP
#define SPULE_KERNELS_EXL3_EMBED_HPP

#include <cstdint>
#include <string>

#include <hip/hip_runtime.h>

#include "loader/exl3_loader.hpp"

namespace spule::kernels {

struct Exl3EmbedGpu {
    uint16_t* d_trellis = nullptr;  // [vocab_size, groups * stride_i16]
    uint16_t* d_signs = nullptr;    // [groups, group_size] (FP16)
    uint32_t vocab_size = 0;
    uint32_t hidden_size = 0;
    uint32_t groups = 0;
    uint32_t group_size = 0;
    uint32_t stride_i16 = 0;
    uint32_t bits = 0;

    Exl3EmbedGpu() = default;
    ~Exl3EmbedGpu();

    Exl3EmbedGpu(const Exl3EmbedGpu&) = delete;
    Exl3EmbedGpu& operator=(const Exl3EmbedGpu&) = delete;
    Exl3EmbedGpu(Exl3EmbedGpu&& other) noexcept;
    Exl3EmbedGpu& operator=(Exl3EmbedGpu&& other) noexcept;

    void release() noexcept;
};

bool upload_exl3_embed(
    const loader::Exl3EmbedSpec& spec,
    hipStream_t stream,
    Exl3EmbedGpu& out,
    std::string& err);

hipError_t launch_exl3_embed_lookup(
    const Exl3EmbedGpu& embed,
    const uint32_t* d_token_ids,
    uint32_t n_tokens,
    float* d_out,
    hipStream_t stream);

}  // namespace spule::kernels

#endif  // SPULE_KERNELS_EXL3_EMBED_HPP
