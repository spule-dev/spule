// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0
//
// Host-side policy of the fused_both GEMV LDS budget (kernels/trellis/src/fused_both_policy.hpp):
// the 48 KiB default and the opt-in 64 KiB budget at NemoChonk-Flash's hidden size D=5632.

#include <cstdint>
#include <cstdio>

#include "fused_both_policy.hpp"

namespace {

int failures = 0;

void expect(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

}  // namespace

int main() {
    using namespace strix_trellis;
    // LDS need at D=5632: 11 264 B of FP16 input cache + 2 048 B static per row.
    expect(fused_both_dynamic_bytes(5632, 4) == 45056u, "dynamic bytes 5632 x 4");
    expect(fused_both_lds_fits(5632, 3), "5632 x 3 fits 48 KiB");
    expect(!fused_both_lds_fits(5632, 4), "5632 x 4 does not fit 48 KiB");
    expect(fused_both_lds_fits(5632, 4, kFusedBothLdsWide), "5632 x 4 fits 64 KiB");
    expect(fused_both_lds_fits(3072, 4), "3072 x 4 fits 48 KiB (NemoChonk unchanged)");
    expect(!fused_both_lds_fits(8192, 4, kFusedBothLdsWide), "8192 x 4 exceeds even 64 KiB");
    expect(fused_both_lds_fits(8192, 3, kFusedBothLdsWide) && !fused_both_lds_fits(8192, 3),
           "8192 x 3 needs the wide budget");

    // Resource probe: the wide budget needs 64 KiB available and enough dynamic LDS per image.
    const size_t st4 = fused_both_static_bytes(4);
    expect(fused_both_image_limits(1024, st4, 0, int(65536 - st4), 65536, st4, kFusedBothLdsWide),
           "wide image ok");
    expect(fused_both_image_limits(1024, st4, 0, int(49152 - st4), 65536, st4) &&
               !fused_both_image_limits(1024, st4, 0, int(49152 - st4), 65536, st4, kFusedBothLdsWide),
           "48 KiB dynamic limit passes base only");
    expect(!fused_both_image_limits(1024, st4, 0, int(65536 - st4), 49152, st4, kFusedBothLdsWide),
           "48 KiB device refuses the wide budget");
    expect(!fused_both_image_limits(1024, st4, 16, int(65536 - st4), 65536, st4, kFusedBothLdsWide),
           "scratch refuses");

    // Layout for GDP k_proj per rank at TP=2 (5632 -> 7680, K5), 4 rows.
    alignas(16) static uint32_t packed[4];
    alignas(16) static float x[4], y[4];
    alignas(16) static uint16_t suh[8], svh[8];
    FusedBothLayout lay{};
    expect(!fused_both_layout(5632, 7680, 5, 2, 4, false, true, packed, x, suh, svh, nullptr, y, lay),
           "layout 5632 x 4 refused at 48 KiB");
    expect(fused_both_layout(5632, 7680, 5, 2, 4, false, true, packed, x, suh, svh, nullptr, y, lay,
                             kFusedBothLdsWide) &&
               lay.blocks == 60u && lay.dynamic_bytes == 45056u && lay.static_bytes == 8192u,
           "layout 5632 x 4 at 64 KiB");
    expect(!fused_both_layout(5632, 7680, 5, 2, 5, false, true, packed, x, suh, svh, nullptr, y, lay,
                              kFusedBothLdsWide),
           "rows 5 stay refused");
    if (failures != 0) return 1;
    std::printf("fused_both_policy: ok\n");
    return 0;
}
