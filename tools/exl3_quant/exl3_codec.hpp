// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0
//
// EXL3 encoder pieces (CPU reference). The format follows what spule's trellis decoder reads
// (core/kernels/trellis/src/host_reference.hpp): a linear y = x·W, W[I, N], is stored as
//   W ≈ D(suh) · H_I · Wq · H_N · D(svh),
// H a block Hadamard-128 (orthonormal), Wq in 16×16 tiles whose 256 values are mul1 codebook
// entries of the 16-bit states of a tail-biting bit-shift trellis (K bits per step).
// The encoder follows the QTIP / EXL3 scheme: incoherence processing, then a Viterbi search per
// tile for the bit stream whose decoded values are closest (MSE) to the target tile. EXL3 format,
// mul1 codebook and trellis: turboderp-org/exllamav3 (MIT), see NOTICE; this is an independent
// implementation of that scheme.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace spule::exl3q {

constexpr uint32_t kMul1Multiplier = 0x83DCD12Du;  // stored as the I32 `.mul1` tensor

// Codebook value (fp16-rounded, as float) of every 16-bit state.
const std::vector<float>& mul1_codebook();

// Tile position p ↔ (row r, column c) of the 16×16 tile (the decoder's layout).
struct TileMap {
    uint8_t r[256];
    uint8_t c[256];
    TileMap();
};
const TileMap& tile_map();

// State p of a tile's circular bit stream: the 16 bits ending at bit (p + 1)·K.
uint32_t tile_state(const uint32_t* words, int K, int pos);
// tile_state() against the decoder's bit-loop reference (host_state) for every position.
bool tile_state_matches_reference(const uint32_t* words, int K);

// Tail-biting Viterbi for one tile. target[p] is the value wanted at position p. Writes the
// tile's 8·K words and returns the squared error sum over the 256 positions.
class TileEncoder {
public:
    explicit TileEncoder(int K);
    double encode(const float* target, uint32_t* words);
    int K() const { return K_; }

private:
    double pass(const float* target, int fixed_mid, uint16_t* states);
    int K_;
    int M_;  // 2^(16-K) middles
    std::vector<float> cost_, next_, gmin_;
    std::vector<uint8_t> dec_;
};

// Incoherence processing of W[I, N] (row-major): fp16 scales and the rotated target Wq[I, N]
// such that D(suh) H Wq H D(svh) = W up to float rounding.
struct Prepared {
    int I = 0, N = 0;
    std::vector<uint16_t> suh, svh;  // fp16 bits
    std::vector<float> wq;           // rotated, normalized target
};
bool prepare(const std::vector<float>& W, int I, int N, uint64_t seed, double alpha, Prepared& out,
             std::string& err);

// Ŵ[I, N] from scales and the decoded Wq.
void reconstruct(const Prepared& p, const std::vector<float>& wq_hat, std::vector<float>& W_hat);

// Decode an encoded trellis [I/16, N/16, 8K words] into Wq[I, N].
void decode_trellis(const uint32_t* words, int I, int N, int K, std::vector<float>& wq);

// Encode all tiles of p.wq with `threads` workers. words: [I/16][N/16][8K]. Returns the MSE per
// weight of Wq (the normalized domain), or a non-finite value if a tile had no valid path.
double encode_matrix(const Prepared& p, int K, int threads, std::vector<uint32_t>& words);

// Helpers.
void hadamard128(double* v);
uint16_t f32_to_f16(float f);
float f16_to_f32(uint16_t h);
float bf16_to_f32(uint16_t b);
float mxfp4_value(uint8_t nibble);  // E2M1
uint64_t name_seed(const std::string& name);

}  // namespace spule::exl3q
