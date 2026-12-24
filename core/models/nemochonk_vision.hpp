// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_MODELS_NEMOCHONK_VISION_HPP
#define SPULE_MODELS_NEMOCHONK_VISION_HPP

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "loader/exl3_loader.hpp"
#include "loader/hf_config.hpp"
#include "spule_api.h"
#include "strix_trellis.h"

namespace spule::models {

// A vision linear: EXL3 (strix) in EXL3 checkpoints, or an unquantized checkpoint's BF16/F16
// weight held as F16 [out, in] and run through the F16 WMMA GEMM. Exactly one is set.
struct VisionLinear {
    strix_weights exl3 = nullptr;
    uint16_t* f16 = nullptr;
};

struct VisionLayerWeights {
    float* attn_norm_w = nullptr;  // [D_v]
    VisionLinear q_proj;           // [D_v -> D_v]
    VisionLinear k_proj;           // [D_v -> D_v]
    VisionLinear v_proj;           // [D_v -> D_v]
    VisionLinear o_proj;           // [D_v -> D_v]
    float* ffn_norm_w = nullptr;   // [D_v]
    VisionLinear w1;               // [D_v -> I_v]
    VisionLinear w2;               // [I_v -> D_v]
    VisionLinear w3;               // [D_v -> I_v]
};

struct VisionDenseCallbacks {
    std::function<bool(strix_weights, const float*, float*, int, int, int, std::string&)> single;
    std::function<bool(const strix_weights*, float* const*, const int*, int, const float*, int, int, std::string&)> batch;
};

// Replicated Pixtral vision encoder + channel-major 2x2 PatchMerger + MLP projector
// for NemoChonkForConditionalGeneration.
class NemoChonkVisionTower {
public:
    static constexpr int kVisionGemmChunk = 2048;
    static constexpr size_t kStickyMaxPatches = 4096u;

    NemoChonkVisionTower() = default;
    ~NemoChonkVisionTower();

    NemoChonkVisionTower(const NemoChonkVisionTower&) = delete;
    NemoChonkVisionTower& operator=(const NemoChonkVisionTower&) = delete;

    SpuleStatus load(const loader::HfModelConfig& cfg,
                     const loader::Exl3ModelInventory& inv,
                     strix_context strix_ctx,
                     hipStream_t stream,
                     uint64_t& weight_bytes_out,
                     std::string& err);

    void release() noexcept;

    [[nodiscard]] bool loaded() const noexcept { return loaded_; }
    [[nodiscard]] uint32_t patch_size() const noexcept { return patch_size_; }
    [[nodiscard]] uint32_t spatial_merge_size() const noexcept { return spatial_merge_size_; }
    [[nodiscard]] uint32_t max_image_size() const noexcept { return max_image_size_; }
    [[nodiscard]] uint32_t text_hidden_size() const noexcept { return text_hidden_size_; }
    [[nodiscard]] uint64_t scratch_bytes() const noexcept {
        return sticky_rgb_bytes_ + sticky_act_bytes_;
    }

    // Number of linears held as F16 (unquantized checkpoint) rather than EXL3.
    [[nodiscard]] uint32_t f16_linear_count() const noexcept { return f16_linears_; }

    // Computes max strix workspace required by all vision EXL3 projections across
    // decode/prefill chunk row counts so the engine can pre-size d_strix_ws_ before
    // decode plans freeze its capacity.
    bool query_max_workspace_bytes(strix_context strix_ctx,
                                   size_t& max_ws,
                                   std::string& err) const;

    // Encodes one pre-resized RGB8 image into d_embeds_out [(H/(P*S))*(W/(P*S)), text_hidden_size].
    // Validates image dimensions before touching GPU state.
    // Single-stream contract: callers must use the same stream across calls and keep
    // `img.rgb_bytes` alive until `stream` completes.
    SpuleStatus encode_image(const SpuleImageInput& img,
                             float* d_embeds_out,
                             const VisionDenseCallbacks& dense,
                             hipStream_t stream,
                             std::string& err);

private:
    friend struct VisionScratchTest;  // tests/cpu/test_vision_scratch.cpp

    struct ScratchView {
        uint8_t* d_rgb = nullptr;
        float* d_hidden = nullptr;
        float* d_norm = nullptr;
        float* d_work = nullptr;
        bool temporary = false;
    };

    SpuleStatus acquire_scratch(size_t rgb_bytes,
                                size_t n_patches,
                                size_t hidden_floats,
                                size_t work_floats,
                                hipStream_t stream,
                                ScratchView& out,
                                std::string& err);

    bool loaded_ = false;
    uint32_t f16_linears_ = 0;
    uint32_t hidden_size_ = 0;
    uint32_t intermediate_size_ = 0;
    uint32_t num_layers_ = 0;
    uint32_t num_heads_ = 0;
    uint32_t head_dim_ = 0;
    uint32_t patch_size_ = 0;
    uint32_t padded_patch_dim_ = 0;
    uint32_t max_image_size_ = 0;
    uint32_t spatial_merge_size_ = 0;
    uint32_t text_hidden_size_ = 0;
    float rope_theta_ = 10000.0f;
    float rms_norm_eps_ = 1e-5f;
    float image_mean_[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    float image_std_[3] = {0.26862954f, 0.26130258f, 0.27577711f};

    uint16_t* d_patch_conv_f16_ = nullptr;    // [D_v, padded_patch_dim_]
    float* d_ln_pre_w_ = nullptr;             // [D_v]
    std::vector<VisionLayerWeights> layers_;
    float* d_pre_mm_norm_w_ = nullptr;        // [D_v] (nullable if disabled)
    uint16_t* d_patch_merger_f16_ = nullptr;  // [D_v, D_v * s * s]
    VisionLinear proj_w_in_;                  // [D_v -> D_text]
    VisionLinear proj_w_out_;                 // [D_text -> D_text]

    std::vector<void*> owned_allocs_;
    std::vector<strix_weights> owned_strix_;

    // Lazy reusable scratch up to kStickyMaxPatches.
    uint8_t* sticky_d_rgb_ = nullptr;
    size_t sticky_rgb_bytes_ = 0;
    float* sticky_d_act_ = nullptr;
    size_t sticky_act_bytes_ = 0;
};

}  // namespace spule::models

#endif  // SPULE_MODELS_NEMOCHONK_VISION_HPP
