// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_KERNELS_EXL3_EMBED_HPP
#define SPULE_KERNELS_EXL3_EMBED_HPP

#include <cstdint>
#include <string>

#include <hip/hip_runtime.h>

#include "loader/exl3_loader.hpp"

namespace spule::kernels {

// Token embedding on the device: EXL3 (trellis + signs, NemoChonk Nano) or plain BF16 rows
// (NemoChonk-Flash). launch_exl3_embed_lookup serves both, so call sites do not care which.
struct Exl3EmbedGpu {
    uint16_t* d_trellis = nullptr;  // [vocab_size, groups * stride_i16]
    uint16_t* d_signs = nullptr;    // [groups, group_size] (FP16)
    uint16_t* d_bf16 = nullptr;     // [vocab_size, hidden_size] BF16, set instead of trellis/signs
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

// Shape/dtype/size check of a BF16 [vocab_size, hidden_size] embedding (hidden_size % 8 == 0).
bool validate_bf16_embed(const loader::TensorView& table, uint32_t vocab_size, uint32_t hidden_size,
                         std::string& err);

// BF16 [vocab_size, hidden_size] embedding (hidden_size % 8 == 0). Token ids out of range read as
// zeros, as in the EXL3 path. A table that fails validation leaves `out` untouched.
bool upload_bf16_embed(
    const loader::TensorView& table,
    uint32_t vocab_size,
    uint32_t hidden_size,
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
