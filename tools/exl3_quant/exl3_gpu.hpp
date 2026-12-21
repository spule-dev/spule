// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0
//
// GPU tile encoder (viterbi_gpu.hip). targets: [tiles][256] floats in tile-position order;
// words: [tiles][8K]; errs: [tiles] squared error per tile. workspace: gpu_workspace_bytes(K, blocks).
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "exl3_codec.hpp"

namespace spule::exl3q {

size_t gpu_workspace_bytes(int K, int blocks);
hipError_t gpu_resident_blocks(int K, int& per_cu);
hipError_t gpu_encode_tiles(int K, const float* targets, int tiles, uint32_t* words, float* errs, uint8_t* workspace,
                            int blocks, hipStream_t stream);

// encode_matrix() on the GPU: same result words (bit-exact), same MSE per weight. Returns a
// negative value and sets err on a HIP error.
double encode_matrix_gpu(const Prepared& p, int K, std::vector<uint32_t>& words, std::string& err);

// Encode `tiles` random Gaussian tiles on the CPU and the GPU and compare the words.
bool gpu_self_test(int K, int tiles, std::string& report);

}  // namespace spule::exl3q
