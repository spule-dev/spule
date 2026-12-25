// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_KERNELS_EXL3_Q1S_HEAD_HPP
#define SPULE_KERNELS_EXL3_Q1S_HEAD_HPP

#include <cstdint>
#include <string>

#include <hip/hip_runtime.h>

#include "strix_trellis.h"

namespace spule::kernels {

// One draft candidate: a row of the lm_head and its exact logit. id is -1 in unused entries.
struct Q1sCand {
    int32_t id;
    float logit;
};

// Lossless MTP draft lm_head accelerator:
// Builds a 128-byte-aligned 1-bit sign-sketch (Q1S bits + separate F32 mean-abs
// row scales) once at load from an existing EXL3 mul1 lm_head (zero duplication
// of trellis weights). At draft time runs a direct 16-entry FP16 4-bit nibble-LUT
// shortlist with exact per-128-row-group max scoring (zero wave truncation),
// selects the top-112 groups (14,336 rows) plus 8 evenly-spaced background
// groups (1,024 rows) for unbiased tail-mass probability calibration, and
// rescores all 120 groups EXACTLY against the original EXL3 lm_head + H128 + svh.
// Target verify remains full exact EXL3 lm_head, so drafting is 100% lossless.
struct Exl3Q1sHead {
    static constexpr int kShortlistWgs = 80;
    static constexpr int kMaxGroups = 4096;
    static constexpr int kTopGroups = 112;
    static constexpr int kBgGroups = 8;
    static constexpr int kRescoreGroups = kTopGroups + kBgGroups;  // 120 (3 x 40 CUs)
    static constexpr int kTopCands = 32;

    // Non-owning view into lm_head's device buffers.
    const uint32_t* trellis = nullptr;
    const uint16_t* suh = nullptr;
    const uint16_t* svh = nullptr;
    int input = 0;
    int output = 0;
    int bits = 0;
    int total_groups = 0;
    int n_top = 0;
    int n_bg = 0;
    int n_groups = 0;

    // Owned GPU buffers.
    uint32_t* d_q1s_bits = nullptr;
    float* d_q1s_scales = nullptr;
    _Float16* d_h_rot_f16 = nullptr;
    float* d_h_rot_f32 = nullptr;
    float* d_group_max = nullptr;
    int32_t* d_top_groups = nullptr;
    float* d_blk_max = nullptr;
    int32_t* d_blk_idx = nullptr;
    float* d_blk_sum = nullptr;
    float* d_grp_logits = nullptr;   // [kRescoreGroups * 128] exact logits of the rescored rows
    Q1sCand* d_top_cands = nullptr;  // [kTopCands], see launch_exl3_q1s_top_cands

    uint64_t q1s_bytes = 0;
    uint64_t rescore_bytes = 0;
    uint64_t scratch_bytes = 0;

    bool ready() const noexcept { return d_q1s_bits != nullptr && d_q1s_scales != nullptr && trellis != nullptr; }
    uint64_t approx_read_bytes() const noexcept { return q1s_bytes + rescore_bytes; }

    void release() noexcept;
    ~Exl3Q1sHead() { release(); }

    Exl3Q1sHead() = default;
    Exl3Q1sHead(const Exl3Q1sHead&) = delete;
    Exl3Q1sHead& operator=(const Exl3Q1sHead&) = delete;
};

// Returns true and populates `out` if lm_head is eligible (mul1, K=2..8, no bias,
// 128 <= input <= 4096, input/output multiples of 128). `out` stores non-owning,
// non-retaining pointers into `lm_head`'s device buffers, so `lm_head` must
// remain alive and valid for the entire lifetime of `out`. If ineligible, sets
// out.release() and returns false with empty `err` (and `*out_oom == false`).
// On HIP/OOM error returns false with non-empty `err`; if `out_oom != nullptr`,
// sets `*out_oom = true` on out-of-memory failures.
bool build_exl3_q1s_head(strix_weights lm_head,
                         hipStream_t stream,
                         Exl3Q1sHead& out,
                         std::string& err,
                         bool* out_oom = nullptr);

// Graph-capturable draft-head forward pass: computes approximate-shortlisted,
// exactly-rescored argmax token ID and softmax top-1 probability over the
// 120 rescored groups (top-112 + 8 background).
bool launch_exl3_q1s_draft_head(const Exl3Q1sHead& head,
                                const float* d_h,
                                int32_t* d_out_id,
                                float* d_out_prob,
                                hipStream_t stream,
                                float* d_out_max = nullptr,
                                float* d_out_sum = nullptr);

// After launch_exl3_q1s_draft_head on the same stream: writes the kTopCands best rows of the groups
// it rescored to head.d_top_cands, by descending logit (equal logits: smaller row first).
bool launch_exl3_q1s_top_cands(const Exl3Q1sHead& head, hipStream_t stream);

}  // namespace spule::kernels

#endif  // SPULE_KERNELS_EXL3_Q1S_HEAD_HPP
