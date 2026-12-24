// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

// Ring layout of EXL3 tiles for every bitrate, half rates included. The golden hashes were computed
// with the NumPy reference of turboderp-org/exllamav3 (tests/testlib/trellis.py, unpack()), so this
// test pins host_state_x2() to an implementation outside this repository.

#include <cstdint>
#include <cstdio>
#include <vector>

#include "host_reference.hpp"

namespace {

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

struct Golden {
    int bits_x2;
    uint64_t fnv;  // FNV-1a over the 256 windows, one 16-bit window per step
};

}  // namespace

int main() {
    constexpr Golden kGolden[] = {
        {2, 0xcbca7bb179f87ff4ull},  {3, 0x32d9927c1ca1ae0eull},  {4, 0xf3ba47958c5e3ddeull},
        {5, 0xafcdc74972dcba87ull},  {6, 0xb01493a30afcbd6full},  {7, 0xa3a611113f6c7cfeull},
        {8, 0x8002e6100629bcb5ull},  {10, 0x1e6462acfba79fbbull}, {12, 0xcab527222a54268dull},
        {14, 0x019d73b8ab1d80a5ull}, {16, 0xc23926040d1c005eull},
    };
    int fails = 0;
    for (const Golden& g : kGolden) {
        uint64_t rng = 0x1234567800000000ull + static_cast<uint64_t>(g.bits_x2);
        std::vector<uint32_t> words(static_cast<size_t>(4 * g.bits_x2));
        for (auto& w : words) w = static_cast<uint32_t>(splitmix64(rng));

        uint64_t h = 0xcbf29ce484222325ull;
        bool chained = true;
        for (int pos = 0; pos < 256; ++pos) {
            const uint32_t s = host_state_x2(words.data(), g.bits_x2, pos);
            h = (h ^ s) * 0x100000001b3ull;
            // Tail-biting: the window's top bits are the previous window's low bits.
            const uint32_t prev = host_state_x2(words.data(), g.bits_x2, (pos + 255) % 256);
            const int step = (pos + 1) * g.bits_x2 / 2 - pos * g.bits_x2 / 2;
            chained = chained && (s >> step) == (prev & ((1u << (16 - step)) - 1u));
            if (g.bits_x2 % 2 == 0) {
                chained = chained && s == host_state(words.data(), g.bits_x2 / 2, pos);
            }
        }
        const bool ok = chained && h == g.fnv;
        std::printf("%s trellis ring K=%g\n", ok ? "PASS" : "FAIL", 0.5 * g.bits_x2);
        fails += ok ? 0 : 1;
    }
    return fails == 0 ? 0 : 1;
}
