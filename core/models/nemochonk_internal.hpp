// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_MODELS_NEMOCHONK_INTERNAL_HPP
#define SPULE_MODELS_NEMOCHONK_INTERNAL_HPP

#include "models/nemochonk_model.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace spule::models {
namespace detail {

inline constexpr size_t kMaxRecentTokens = 2048u;

inline bool is_stop_token(const SpuleSamplingParams& p, uint32_t tok) noexcept {
    const uint32_t n = std::min<uint32_t>(p.n_stop_tokens, SPULE_MAX_STOP_TOKENS);
    for (uint32_t i = 0; i < n; ++i) {
        if (p.stop_tokens[i] == tok) return true;
    }
    return false;
}

inline bool is_cancelled(uint8_t* cancel) noexcept {
    if (cancel == nullptr) return false;
    return std::atomic_ref<uint8_t>(*cancel).load(std::memory_order_relaxed) != 0;
}

inline double ms_between(
    std::chrono::steady_clock::time_point t0,
    std::chrono::steady_clock::time_point t1) noexcept {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

struct AuxJoinGuard {
    hipStream_t main_stream = nullptr;
    hipStream_t aux_stream = nullptr;
    hipEvent_t ev_join = nullptr;
    bool active = false;
    bool join_recorded = false;

    void mark_recorded() noexcept { join_recorded = true; }
    void disarm() noexcept { active = false; }

    ~AuxJoinGuard() noexcept {
        if (!active) return;
        if (!join_recorded && aux_stream && ev_join) {
            (void)hipEventRecord(ev_join, aux_stream);
        }
        if (main_stream && ev_join) {
            (void)hipStreamWaitEvent(main_stream, ev_join, 0);
        }
    }
};

struct CaptureGuard {
    hipStream_t s = nullptr;
    bool* capturing = nullptr;
    bool* poisoned = nullptr;
    bool active = false;

    ~CaptureGuard() noexcept {
        if (!active) return;
        hipGraph_t g = nullptr;
        const hipError_t rc = hipStreamEndCapture(s, &g);
        if (g) (void)hipGraphDestroy(g);
        if (capturing) *capturing = false;
        if ((rc != hipSuccess || !g) && poisoned) {
            *poisoned = true;
        }
    }
};

}  // namespace detail

template <typename T>
inline bool NemoChonkEngine::alloc_dev(T*& ptr, size_t count, bool track_weight, std::string& err) {
    ptr = nullptr;
    if (count == 0) return true;
    if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
        err = "device allocation byte-size overflow";
        return false;
    }
    const size_t bytes = count * sizeof(T);
    void* raw = nullptr;
    const hipError_t rc = hipMalloc(&raw, bytes);
    if (rc != hipSuccess) {
        err = std::string("hipMalloc failed (") + std::to_string(bytes) +
              " B): " + hipGetErrorString(rc);
        return false;
    }
    ptr = static_cast<T*>(raw);
    if (track_weight) {
        owned_weight_allocs_.push_back(raw);
        weight_bytes_ += bytes;
    } else {
        owned_scratch_allocs_.push_back(raw);
        pool_bytes_ += bytes;
    }
    return true;
}

}  // namespace spule::models

#endif  // SPULE_MODELS_NEMOCHONK_INTERNAL_HPP
