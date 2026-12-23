// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0
//
// The UE8M0 scale rounding of the FP8 KV / indexer-K caches (kernels/fp8_scale.hpp, used by the GPU
// kernels) against the reference definition used for DSA FP8 quantization:
//   scale = 2^(exponent(x) - 127 + (mantissa(x) != 0)),  x = max(amax, floor) * (1 / 448)
// i.e. 2^ceil(log2(x)) for normal x, evaluated bit-wise so subnormal x and 0 are defined too.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>

#include "kernels/fp8_scale.hpp"

namespace {

float from_bits(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint32_t to_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

// Reference: fast_log2_ceil + fast_pow2 on the float bits (sign ignored: amax >= 0).
float reference_scale(float amax, float amax_floor) {
    const float a = std::fmax(amax, amax_floor);
    const float x = a * (1.0f / 448.0f);
    const uint32_t bits = to_bits(x);
    const int exp_x = static_cast<int>((bits >> 23) & 0xFFu);
    const int log2_ceil = exp_x - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
    const int biased = log2_ceil + 127;
    if (biased <= 0) return 0.0f;
    if (biased >= 255) return INFINITY;
    return from_bits(static_cast<uint32_t>(biased) << 23);
}

}  // namespace

int main() {
    using spule::kernels::ue8m0_scale_from_amax;
    int checked = 0;
    for (float amax_floor : {0.0f, 1e-10f, 1e-4f}) {
        // Every exponent with a spread of mantissas, including exact powers of two and the values
        // just above and below them.
        for (uint32_t e = 0; e < 255u; ++e) {
            for (uint32_t m : {0u, 1u, 2u, 0x3FFFFFu, 0x400000u, 0x400001u, 0x7FFFFEu, 0x7FFFFFu, 0x123457u}) {
                const float amax = from_bits((e << 23) | m);
                const float want = reference_scale(amax, amax_floor);
                if (std::isinf(want)) continue;  // above the E8M0 range, never produced by real activations
                float sc = -1.0f, qsc = -1.0f;
                ue8m0_scale_from_amax(amax, amax_floor, &sc, &qsc);
                if (to_bits(sc) != to_bits(want)) {
                    std::fprintf(stderr, "FAIL amax=%a floor=%g: scale %a, reference %a\n",
                                 static_cast<double>(amax), static_cast<double>(amax_floor),
                                 static_cast<double>(sc), static_cast<double>(want));
                    return 1;
                }
                const float want_q = (want == 0.0f) ? 0.0f : 1.0f / want;
                if (to_bits(qsc) != to_bits(want_q)) {
                    std::fprintf(stderr, "FAIL qscale amax=%a\n", static_cast<double>(amax));
                    return 1;
                }
                ++checked;
            }
        }
    }
    // Zero and NaN amax take the floor, as fmaxf does on the GPU.
    float sc = -1.0f, qsc = -1.0f;
    ue8m0_scale_from_amax(0.0f, 0.0f, &sc, &qsc);
    if (sc != 0.0f || qsc != 0.0f) return 1;
    ue8m0_scale_from_amax(NAN, 1e-4f, &sc, &qsc);
    if (to_bits(sc) != to_bits(reference_scale(1e-4f, 0.0f))) return 1;
    // Exact power of two stays put: amax = 448 * 2^-3 -> scale 2^-3.
    ue8m0_scale_from_amax(56.0f, 0.0f, &sc, &qsc);
    if (sc != 0.125f || qsc != 8.0f) return 1;
    std::printf("fp8_scale: %d values bit-identical to the reference\n", checked);
    return 0;
}
