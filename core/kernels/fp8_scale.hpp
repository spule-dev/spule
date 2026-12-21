// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_KERNELS_FP8_SCALE_HPP
#define SPULE_KERNELS_FP8_SCALE_HPP

#include <cstdint>

// Shared by the FP8 KV / indexer-K cache kernels and their CPU test, so the scale rounding the GPU
// uses is the one the test checks against the reference formula.
#if defined(__HIP__) || defined(__HIPCC__)
#define SPULE_FP8_SCALE_HD __host__ __device__
#else
#define SPULE_FP8_SCALE_HD
#endif

namespace spule::kernels {

inline constexpr float kFp8E4m3MaxValue = 448.0f;

// Power-of-two (UE8M0) scale for E4M3 quantization: the smallest 2^e >= max(amax, floor) / 448,
// computed by rounding the float up to the next exponent (identical to 2^ceil(log2(x)) for normal
// x, and to the bit-level reference for subnormal x and 0). qscale is 1/scale, or 0 for scale 0.
SPULE_FP8_SCALE_HD inline void ue8m0_scale_from_amax(float amax, float amax_floor, float* scale, float* qscale) {
#if defined(__HIP_DEVICE_COMPILE__)
    const float a = fmaxf(amax, amax_floor);
#else
    const float a = (amax > amax_floor) ? amax : amax_floor;  // like fmaxf: a NaN amax yields the floor
#endif
    const float raw = a * (1.0f / kFp8E4m3MaxValue);
    std::uint32_t bits = 0;
    __builtin_memcpy(&bits, &raw, sizeof(bits));
    bits = (bits + 0x007FFFFFu) & 0x7F800000u;
    float sc = 0.0f;
    __builtin_memcpy(&sc, &bits, sizeof(sc));
    *scale = sc;
    *qscale = (sc == 0.0f) ? 0.0f : (1.0f / sc);
}

}  // namespace spule::kernels

#undef SPULE_FP8_SCALE_HD

#endif  // SPULE_KERNELS_FP8_SCALE_HPP
