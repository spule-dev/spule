// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0
//
// GPU tile encoder (viterbi_gpu.hip). targets: [tiles][256] floats in tile-position order;
// words: [tiles][8K]; errs: [tiles] squared error per tile. workspace: gpu_workspace_bytes(K, blocks).
#pragma once

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "exl3_codec.hpp"

namespace spule::exl3q {

// One kernel launch must stay far below amdgpu's lockup timeout: on this APU compute shares the
// gfx ring with the desktop, and a multi-second dispatch resets the GPU (and can take the node
// down). The encoder therefore launches a unit's tiles in chunks: the first launch encodes one
// tile per block and is timed, the later ones hold as many whole rounds of `blocks` tiles as fit
// into kLaunchTargetMs. That sizing is the protection; kLaunchLimitMs is only checked after a
// launch has finished and stops the encode when the timing estimate was badly off.
constexpr double kLaunchTargetMs = 200.0;
constexpr double kLaunchLimitMs = 1000.0;

// Tiles for the next launch: whole rounds of `blocks` tiles that fit into target_ms at
// ms_per_round (at least one round), capped at tiles_left.
inline int gpu_tiles_per_launch(int blocks, double ms_per_round, double target_ms, int tiles_left) {
    const double r = ms_per_round > 0.0 ? target_ms / ms_per_round : 1.0;
    const long long rounds = std::max<long long>(1, static_cast<long long>(std::min(r, 1e6)));
    const long long n = rounds * static_cast<long long>(std::max(1, blocks));
    return static_cast<int>(std::min<long long>(n, std::max(0, tiles_left)));
}

struct GpuLaunchStats {
    int launches = 0;
    double longest_ms = 0.0;
};

size_t gpu_workspace_bytes(int K, int blocks);
hipError_t gpu_resident_blocks(int K, int& per_cu);
hipError_t gpu_encode_tiles(int K, const float* targets, int tiles, uint32_t* words, float* errs, uint8_t* workspace,
                            int blocks, hipStream_t stream);

// encode_matrix() on the GPU: same result words (bit-exact), same MSE per weight. Returns a
// negative value and sets err on a HIP error.
double encode_matrix_gpu(const Prepared& p, int K, std::vector<uint32_t>& words, std::string& err);

// Encode `tiles` random Gaussian tiles on the CPU and the GPU and compare the words, once with the
// adaptive chunking and once with a fixed odd chunk size (offsets and partial rounds).
bool gpu_self_test(int K, int tiles, std::string& report);

}  // namespace spule::exl3q
