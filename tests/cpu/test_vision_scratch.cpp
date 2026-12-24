// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

// Running out of memory for the vision scratch is recoverable: the server frees a saved state
// and prefills again. HIP keeps the failed hipMalloc as its last error until someone reads it,
// and every kernel launcher ends in `hipGetLastError() == hipSuccess`, so an error left behind
// makes the next launch look failed and poisons the engine.
//
// This binary replaces the few HIP calls involved with fakes (its own definitions win over the
// shared library), so it never touches a GPU.

#include "models/nemochonk_vision.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
int g_fail_at = 0;  // the n-th hipMalloc from now fails (0: none)
hipError_t g_last_error = hipSuccess;
int g_live = 0;
}  // namespace

extern "C" {
hipError_t hipMalloc(void** ptr, size_t size) {
    if (g_fail_at > 0 && --g_fail_at == 0) {
        *ptr = nullptr;
        g_last_error = hipErrorOutOfMemory;
        return hipErrorOutOfMemory;
    }
    *ptr = std::malloc(size);
    ++g_live;
    return hipSuccess;
}
hipError_t hipFree(void* ptr) {
    if (ptr != nullptr) --g_live;
    std::free(ptr);
    return hipSuccess;
}
hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
hipError_t hipGetLastError(void) {
    const hipError_t e = g_last_error;
    g_last_error = hipSuccess;
    return e;
}
const char* hipGetErrorString(hipError_t) { return "fake"; }
}

namespace spule::models {
struct VisionScratchTest {
    static SpuleStatus acquire(NemoChonkVisionTower& t, size_t rgb_bytes, size_t n_patches, size_t floats) {
        NemoChonkVisionTower::ScratchView v;
        std::string err;
        const SpuleStatus st = t.acquire_scratch(rgb_bytes, n_patches, floats, floats, nullptr, v, err);
        if (st == SPULE_OK && v.temporary) {
            (void)hipFree(v.d_rgb);
            (void)hipFree(v.d_hidden);
        }
        return st;
    }
};
}  // namespace spule::models

int main() {
    using spule::models::NemoChonkVisionTower;
    using spule::models::VisionScratchTest;
    int failures = 0;
    const size_t small = 1024u;
    const size_t large = NemoChonkVisionTower::kStickyMaxPatches + 1u;
    for (const size_t patches : {small, large}) {
        for (int nth = 1; nth <= 2; ++nth) {  // the RGB buffer, then the activation buffer
            {
                NemoChonkVisionTower tower;
                g_fail_at = nth;
                const SpuleStatus st = VisionScratchTest::acquire(tower, 4096u, patches, 256u);
                const hipError_t left = hipGetLastError();  // what the next kernel launch checks
                if (st != SPULE_ERR_OUT_OF_MEMORY || left != hipSuccess) {
                    std::fprintf(stderr, "FAIL patches=%zu hipMalloc #%d: status=%d, last error left behind=%d\n",
                                 patches, nth, static_cast<int>(st), static_cast<int>(left));
                    ++failures;
                }
                // With memory again, the same call works.
                if (VisionScratchTest::acquire(tower, 4096u, patches, 256u) != SPULE_OK) {
                    std::fprintf(stderr, "FAIL patches=%zu: retry\n", patches);
                    ++failures;
                }
            }
            if (g_live != 0) {
                std::fprintf(stderr, "FAIL patches=%zu hipMalloc #%d: %d allocations leaked\n", patches, nth, g_live);
                ++failures;
                g_live = 0;
            }
        }
    }
    if (failures == 0) std::printf("vision_scratch: PASS\n");
    return failures == 0 ? 0 : 1;
}
