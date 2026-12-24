// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "models/nemochonk_vision.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>

#include "kernels/common_ops.hpp"
#include "kernels/vision_ops.hpp"

namespace spule::models {
namespace {

constexpr size_t kAlignFloats = 64u;  // 256 bytes

size_t align_up(size_t n, size_t a) noexcept {
    if (n > std::numeric_limits<size_t>::max() - (a - 1u)) {
        return std::numeric_limits<size_t>::max();
    }
    return ((n + a - 1u) / a) * a;
}

bool checked_mul_sz(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

bool checked_add_sz(size_t a, size_t b, size_t& out) noexcept {
    if (b > std::numeric_limits<size_t>::max() - a) return false;
    out = a + b;
    return true;
}

float fp16_to_f32(uint16_t bits) noexcept {
    _Float16 h;
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
}

uint16_t f32_to_fp16(float val) noexcept {
    const _Float16 h = static_cast<_Float16>(val);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float bf16_to_f32(uint16_t bits) noexcept {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

bool decode_view_to_f32(const loader::TensorView& tv, std::vector<float>& out, std::string& err) {
    size_t n = 1;
    for (int64_t d : tv.shape) {
        if (d < 0) {
            err = "negative tensor dimension in " + tv.name;
            return false;
        }
        if (d > 0 && n > std::numeric_limits<size_t>::max() / static_cast<size_t>(d)) {
            err = "tensor element count overflow in " + tv.name;
            return false;
        }
        n *= static_cast<size_t>(d);
    }
    out.resize(n);
    if (tv.dtype == loader::DType::F32) {
        if (tv.nbytes != n * sizeof(float)) {
            err = "F32 byte size mismatch for " + tv.name;
            return false;
        }
        std::memcpy(out.data(), tv.data, n * sizeof(float));
        return true;
    }
    if (tv.dtype == loader::DType::F16) {
        if (tv.nbytes != n * sizeof(uint16_t)) {
            err = "F16 byte size mismatch for " + tv.name;
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            uint16_t bits = 0;
            std::memcpy(&bits, tv.data + i * 2u, 2u);
            out[i] = fp16_to_f32(bits);
        }
        return true;
    }
    if (tv.dtype == loader::DType::BF16) {
        if (tv.nbytes != n * sizeof(uint16_t)) {
            err = "BF16 byte size mismatch for " + tv.name;
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            uint16_t bits = 0;
            std::memcpy(&bits, tv.data + i * 2u, 2u);
            out[i] = bf16_to_f32(bits);
        }
        return true;
    }
    err = "unsupported dtype for F32 conversion: " + tv.name;
    return false;
}

// y[rows, out] = x[rows, in] · Wᵀ through the EXL3 callback or the F16 WMMA GEMM.
bool run_linear(const VisionLinear& w, const float* x, float* y, int rows, int in, int out,
                const VisionDenseCallbacks& dense, hipStream_t stream, std::string& err) {
    if (w.f16 != nullptr) {
        if (!kernels::launch_f16_linear(w.f16, x, y, rows, in, out, false, stream)) {
            err = "vision F16 linear failed (" + std::to_string(in) + " -> " + std::to_string(out) + ")";
            return false;
        }
        return true;
    }
    return dense.single(w.exl3, x, y, rows, in, out, err);
}

// Several linears over the same input: one batched EXL3 call when all are EXL3, else one call each.
bool run_linear_batch(const VisionLinear* ws, float* const* outs, const int* odims, int n, const float* x,
                      int rows, int in, const VisionDenseCallbacks& dense, hipStream_t stream, std::string& err) {
    constexpr int kMaxBatch = 4;
    bool all_exl3 = n <= kMaxBatch;
    for (int i = 0; i < n && all_exl3; ++i) all_exl3 = ws[i].exl3 != nullptr;
    if (all_exl3) {
        strix_weights handles[kMaxBatch] = {};
        for (int i = 0; i < n; ++i) handles[i] = ws[i].exl3;
        return dense.batch(handles, outs, odims, n, x, rows, in, err);
    }
    for (int i = 0; i < n; ++i) {
        if (!run_linear(ws[i], x, outs[i], rows, in, odims[i], dense, stream, err)) return false;
    }
    return true;
}

}  // namespace

NemoChonkVisionTower::~NemoChonkVisionTower() {
    release();
}

void NemoChonkVisionTower::release() noexcept {
    if (sticky_d_rgb_) {
        (void)hipFree(sticky_d_rgb_);
        sticky_d_rgb_ = nullptr;
    }
    sticky_rgb_bytes_ = 0;
    if (sticky_d_act_) {
        (void)hipFree(sticky_d_act_);
        sticky_d_act_ = nullptr;
    }
    sticky_act_bytes_ = 0;

    for (void* p : owned_allocs_) {
        if (p) (void)hipFree(p);
    }
    owned_allocs_.clear();
    for (strix_weights w : owned_strix_) {
        if (w) (void)strix_weights_destroy(w);
    }
    owned_strix_.clear();
    layers_.clear();
    d_patch_conv_f16_ = nullptr;
    d_ln_pre_w_ = nullptr;
    d_pre_mm_norm_w_ = nullptr;
    d_patch_merger_f16_ = nullptr;
    proj_w_in_ = {};
    proj_w_out_ = {};
    f16_linears_ = 0;
    loaded_ = false;
}

SpuleStatus NemoChonkVisionTower::load(const loader::HfModelConfig& cfg,
                                       const loader::Exl3ModelInventory& inv,
                                       strix_context strix_ctx,
                                       hipStream_t stream,
                                       uint64_t& weight_bytes_out,
                                       std::string& err) {
    if (loaded_) {
        (void)hipStreamSynchronize(stream);
    }
    release();
    if (!cfg.has_vision) {
        err = "model config does not define vision_config";
        return SPULE_ERR_UNSUPPORTED_MODEL;
    }
    if (!strix_ctx) {
        err = "null strix_context for vision tower load";
        return SPULE_ERR_INVALID_ARG;
    }

    if (cfg.vision_hidden_size == 0u || cfg.vision_intermediate_size == 0u ||
        cfg.vision_num_layers == 0u || cfg.vision_num_heads == 0u ||
        cfg.vision_head_dim == 0u || cfg.vision_patch_size == 0u ||
        cfg.spatial_merge_size == 0u || cfg.vision_image_size == 0u ||
        cfg.hidden_size == 0u) {
        err = "incomplete vision_config dimensions";
        return SPULE_ERR_UNSUPPORTED_MODEL;
    }
    if (cfg.vision_head_dim < 4u || (cfg.vision_head_dim & 3u) != 0u ||
        cfg.vision_head_dim > 256u || cfg.vision_num_heads > 65535u ||
        cfg.vision_patch_size > 256u || cfg.spatial_merge_size > 16u ||
        cfg.vision_image_size > 16384u) {
        err = "unsupported vision_config geometry bounds";
        return SPULE_ERR_UNSUPPORTED_MODEL;
    }
    if (static_cast<uint64_t>(cfg.vision_num_heads) * cfg.vision_head_dim !=
        cfg.vision_hidden_size) {
        err = "vision_num_heads * vision_head_dim != vision_hidden_size";
        return SPULE_ERR_UNSUPPORTED_MODEL;
    }
    const uint64_t eff_patch =
        static_cast<uint64_t>(cfg.vision_patch_size) * cfg.spatial_merge_size;
    if (eff_patch == 0u || cfg.vision_image_size < eff_patch) {
        err = "vision_image_size smaller than effective patch size";
        return SPULE_ERR_UNSUPPORTED_MODEL;
    }
    const uint64_t merger_in_u64 = static_cast<uint64_t>(cfg.vision_hidden_size) *
                                   cfg.spatial_merge_size * cfg.spatial_merge_size;
    if (merger_in_u64 > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        err = "vision patch_merger input dimension exceeds INT_MAX";
        return SPULE_ERR_UNSUPPORTED_MODEL;
    }
    if (cfg.adapter_bias) {
        err = "vision adapter_bias=true is not supported yet";
        return SPULE_ERR_UNSUPPORTED_MODEL;
    }

    const float rope_f = static_cast<float>(cfg.vision_rope_theta);
    const float eps_f = static_cast<float>(cfg.vision_rms_norm_eps);
    if (!std::isfinite(rope_f) || !(rope_f > 0.0f) ||
        !std::isfinite(eps_f) || !(eps_f > 0.0f)) {
        err = "invalid vision rope_theta or rms_norm_eps";
        return SPULE_ERR_UNSUPPORTED_MODEL;
    }
    for (int c = 0; c < 3; ++c) {
        const float m = cfg.vision_image_mean[c];
        const float s = cfg.vision_image_std[c];
        if (!std::isfinite(m) || !std::isfinite(s) || !(s > 0.0f) ||
            !std::isfinite(1.0f / (255.0f * s)) || !std::isfinite(-m / s)) {
            err = "invalid vision image_mean or image_std";
            return SPULE_ERR_UNSUPPORTED_MODEL;
        }
    }

    hidden_size_ = cfg.vision_hidden_size;
    intermediate_size_ = cfg.vision_intermediate_size;
    num_layers_ = cfg.vision_num_layers;
    num_heads_ = cfg.vision_num_heads;
    head_dim_ = cfg.vision_head_dim;
    patch_size_ = cfg.vision_patch_size;
    const uint32_t raw_patch_dim = 3u * patch_size_ * patch_size_;
    padded_patch_dim_ = static_cast<uint32_t>(align_up(raw_patch_dim, 64u));
    max_image_size_ = cfg.vision_image_size;
    spatial_merge_size_ = cfg.spatial_merge_size;
    text_hidden_size_ = cfg.hidden_size;
    rope_theta_ = rope_f;
    rms_norm_eps_ = eps_f;
    for (int c = 0; c < 3; ++c) {
        image_mean_[c] = cfg.vision_image_mean[c];
        image_std_[c] = cfg.vision_image_std[c];
    }

    std::unordered_map<std::string, const loader::Exl3LinearSpec*> dense_map;
    dense_map.reserve(inv.dense_linears.size());
    for (const auto& d : inv.dense_linears) {
        dense_map[d.prefix] = &d;
    }
    std::unordered_map<std::string, const loader::TensorView*> comp_map;
    comp_map.reserve(inv.companions.size());
    for (const auto& c : inv.companions) {
        comp_map[c.tensor->name] = c.tensor;
    }

    uint64_t loaded_bytes = 0;
    auto fail = [&](SpuleStatus st) {
        (void)hipStreamSynchronize(stream);
        release();
        return st;
    };

    auto alloc_dev = [&](auto*& ptr, size_t count) -> SpuleStatus {
        using Elem = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
        if (count > std::numeric_limits<size_t>::max() / sizeof(Elem)) {
            err = "vision GPU allocation byte overflow";
            return SPULE_ERR_OUT_OF_MEMORY;
        }
        const size_t bytes = count * sizeof(Elem);
        void* raw = nullptr;
        const hipError_t rc = hipMalloc(&raw, bytes);
        if (rc != hipSuccess) {
            err = std::string("hipMalloc failed for vision weight (") + std::to_string(bytes) +
                  " B): " + hipGetErrorString(rc);
            return SPULE_ERR_OUT_OF_MEMORY;
        }
        ptr = static_cast<Elem*>(raw);
        owned_allocs_.push_back(raw);
        loaded_bytes += static_cast<uint64_t>(bytes);
        return SPULE_OK;
    };

    auto upload_f32_vec = [&](const std::string& name, size_t expected_len, float*& d_out) -> SpuleStatus {
        auto it = comp_map.find(name);
        if (it == comp_map.end()) {
            err = "missing vision tensor: " + name;
            return SPULE_ERR_IO;
        }
        std::vector<float> host;
        if (!decode_view_to_f32(*it->second, host, err)) {
            return SPULE_ERR_IO;
        }
        if (host.size() != expected_len) {
            err = "vision tensor size mismatch for " + name + " (expected " +
                  std::to_string(expected_len) + ", got " + std::to_string(host.size()) + ")";
            return SPULE_ERR_IO;
        }
        const SpuleStatus ast = alloc_dev(d_out, expected_len);
        if (ast != SPULE_OK) return ast;
        if (hipMemcpyAsync(d_out, host.data(), expected_len * sizeof(float),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            err = "H2D copy failed for " + name;
            return SPULE_ERR_HIP;
        }
        return SPULE_OK;
    };

    auto upload_f16_mat = [&](const std::string& name,
                              size_t rows,
                              size_t cols,
                              size_t padded_cols,
                              bool is_conv4d,
                              uint16_t*& d_out) -> SpuleStatus {
        auto it = comp_map.find(name);
        if (it == comp_map.end()) {
            err = "missing vision F16 tensor: " + name;
            return SPULE_ERR_IO;
        }
        const loader::TensorView& tv = *it->second;
        bool shape_ok = false;
        if (is_conv4d && tv.shape.size() == 4) {
            shape_ok = (tv.shape[0] == static_cast<int64_t>(rows) &&
                        tv.shape[1] == 3 &&
                        tv.shape[2] == static_cast<int64_t>(patch_size_) &&
                        tv.shape[3] == static_cast<int64_t>(patch_size_));
        } else if (tv.shape.size() == 2) {
            shape_ok = (tv.shape[0] == static_cast<int64_t>(rows) &&
                        tv.shape[1] == static_cast<int64_t>(cols));
        }
        if (!shape_ok) {
            err = "vision F16 tensor shape mismatch for " + name;
            return SPULE_ERR_IO;
        }
        size_t total_elems = 0, padded_elems = 0;
        if (!checked_mul_sz(rows, cols, total_elems) ||
            !checked_mul_sz(rows, padded_cols, padded_elems)) {
            err = "vision F16 tensor size overflow for " + name;
            return SPULE_ERR_OUT_OF_MEMORY;
        }

        const SpuleStatus ast = alloc_dev(d_out, padded_elems);
        if (ast != SPULE_OK) return ast;

        if (tv.dtype == loader::DType::F16 && padded_cols == cols) {
            if (tv.nbytes != total_elems * sizeof(uint16_t)) {
                err = "F16 byte size mismatch for " + name;
                return SPULE_ERR_IO;
            }
            if (hipMemcpyAsync(d_out, tv.data, tv.nbytes, hipMemcpyHostToDevice, stream) !=
                    hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                err = "H2D copy failed for " + name;
                return SPULE_ERR_HIP;
            }
            return SPULE_OK;
        }

        std::vector<uint16_t> host_f16(padded_elems, 0u);
        if (tv.dtype == loader::DType::F16) {
            if (tv.nbytes != total_elems * sizeof(uint16_t)) {
                err = "F16 byte size mismatch for " + name;
                return SPULE_ERR_IO;
            }
            for (size_t r = 0; r < rows; ++r) {
                std::memcpy(host_f16.data() + r * padded_cols,
                            tv.data + r * cols * sizeof(uint16_t),
                            cols * sizeof(uint16_t));
            }
        } else {
            std::vector<float> host_f32;
            if (!decode_view_to_f32(tv, host_f32, err) || host_f32.size() != rows * cols) {
                return SPULE_ERR_IO;
            }
            for (size_t r = 0; r < rows; ++r) {
                for (size_t c = 0; c < cols; ++c) {
                    const float v = host_f32[r * cols + c];
                    // A BF16 value beyond the F16 range would become inf; refuse instead.
                    if (!std::isfinite(v) || std::fabs(v) > 65504.0f) {
                        err = "vision tensor " + name + " has a value outside the F16 range";
                        return SPULE_ERR_UNSUPPORTED_MODEL;
                    }
                    host_f16[r * padded_cols + c] = f32_to_fp16(v);
                }
            }
        }

        if (hipMemcpyAsync(d_out, host_f16.data(), host_f16.size() * sizeof(uint16_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            err = "H2D copy failed for padded F16 " + name;
            return SPULE_ERR_HIP;
        }
        return SPULE_OK;
    };

    auto load_exl3 = [&](const std::string& prefix,
                         uint32_t exp_in,
                         uint32_t exp_out,
                         strix_weights& dst) -> SpuleStatus {
        auto it = dense_map.find(prefix);
        if (it == dense_map.end()) {
            err = "missing vision EXL3 linear: " + prefix;
            return SPULE_ERR_IO;
        }
        const loader::Exl3LinearSpec& spec = *it->second;
        if (spec.input_dim != exp_in || spec.output_dim != exp_out) {
            err = "vision EXL3 linear shape mismatch for " + prefix + " (expected " +
                  std::to_string(exp_in) + "->" + std::to_string(exp_out) + ", got " +
                  std::to_string(spec.input_dim) + "->" + std::to_string(spec.output_dim) + ")";
            return SPULE_ERR_IO;
        }
        loader::ShardSpec shard{};
        shard.mode = loader::ShardMode::Replicated;
        shard.rank = 0;
        shard.world_size = 1;
        if (!loader::prepare_dense_exl3_linear(strix_ctx, spec, stream, &dst, err, shard)) {
            return SPULE_ERR_HIP;
        }
        owned_strix_.push_back(dst);
        loaded_bytes += static_cast<uint64_t>(spec.trellis->nbytes + spec.suh->nbytes +
                                              spec.svh->nbytes);
        if (spec.bias) {
            loaded_bytes += static_cast<uint64_t>(spec.output_dim) * sizeof(float);
        }
        return SPULE_OK;
    };

    // EXL3 checkpoints carry each vision linear as an EXL3 linear; unquantized ones (Flash) as a
    // BF16/F16 [out, in] weight, uploaded as F16.
    auto load_linear = [&](const std::string& prefix,
                           uint32_t exp_in,
                           uint32_t exp_out,
                           VisionLinear& dst) -> SpuleStatus {
        if (dense_map.count(prefix) != 0u) return load_exl3(prefix, exp_in, exp_out, dst.exl3);
        if (comp_map.count(prefix + ".weight") != 0u) {
            const SpuleStatus fst = upload_f16_mat(prefix + ".weight", exp_out, exp_in, exp_in, false, dst.f16);
            if (fst == SPULE_OK) ++f16_linears_;
            return fst;
        }
        err = "missing vision linear: " + prefix + " (neither EXL3 nor .weight)";
        return SPULE_ERR_IO;
    };

    // 1. Patch embedding conv + ln_pre
    SpuleStatus st = upload_f16_mat("model.vision_tower.patch_conv.weight",
                                    hidden_size_, raw_patch_dim, padded_patch_dim_, true,
                                    d_patch_conv_f16_);
    if (st != SPULE_OK) return fail(st);

    st = upload_f32_vec("model.vision_tower.ln_pre.weight", hidden_size_, d_ln_pre_w_);
    if (st != SPULE_OK) return fail(st);

    // 2. Vision transformer layers
    layers_.resize(num_layers_);
    for (uint32_t i = 0; i < num_layers_; ++i) {
        const std::string pfx = "model.vision_tower.layers." + std::to_string(i);
        VisionLayerWeights& L = layers_[i];
        if ((st = upload_f32_vec(pfx + ".attention_norm.weight", hidden_size_, L.attn_norm_w)) != SPULE_OK ||
            (st = load_linear(pfx + ".attention.q_proj", hidden_size_, hidden_size_, L.q_proj)) != SPULE_OK ||
            (st = load_linear(pfx + ".attention.k_proj", hidden_size_, hidden_size_, L.k_proj)) != SPULE_OK ||
            (st = load_linear(pfx + ".attention.v_proj", hidden_size_, hidden_size_, L.v_proj)) != SPULE_OK ||
            (st = load_linear(pfx + ".attention.o_proj", hidden_size_, hidden_size_, L.o_proj)) != SPULE_OK ||
            (st = upload_f32_vec(pfx + ".ffn_norm.weight", hidden_size_, L.ffn_norm_w)) != SPULE_OK ||
            (st = load_linear(pfx + ".feed_forward.w1", hidden_size_, intermediate_size_, L.w1)) != SPULE_OK ||
            (st = load_linear(pfx + ".feed_forward.w2", intermediate_size_, hidden_size_, L.w2)) != SPULE_OK ||
            (st = load_linear(pfx + ".feed_forward.w3", hidden_size_, intermediate_size_, L.w3)) != SPULE_OK) {
            return fail(st);
        }
    }

    // 3. Multi-modal projector (pre-norm + 2x2 channel-major patch_merger + w_in + GELU + w_out)
    if (cfg.add_pre_mm_projector_layer_norm) {
        st = upload_f32_vec("model.multi_modal_projector.pre_mm_projector_norm.weight",
                            hidden_size_, d_pre_mm_norm_w_);
        if (st != SPULE_OK) return fail(st);
    }
    const size_t merger_in =
        static_cast<size_t>(hidden_size_) * spatial_merge_size_ * spatial_merge_size_;
    st = upload_f16_mat("model.multi_modal_projector.patch_merger.weight",
                        hidden_size_, merger_in, merger_in, false, d_patch_merger_f16_);
    if (st != SPULE_OK) return fail(st);

    st = load_linear("model.multi_modal_projector.w_in", hidden_size_, text_hidden_size_, proj_w_in_);
    if (st != SPULE_OK) return fail(st);

    st = load_linear("model.multi_modal_projector.w_out", text_hidden_size_, text_hidden_size_, proj_w_out_);
    if (st != SPULE_OK) return fail(st);

    if (hipStreamSynchronize(stream) != hipSuccess) {
        err = "hipStreamSynchronize failed after vision tower load";
        return fail(SPULE_ERR_HIP);
    }

    weight_bytes_out += loaded_bytes;
    loaded_ = true;
    return SPULE_OK;
}

bool NemoChonkVisionTower::query_max_workspace_bytes(strix_context strix_ctx,
                                                     size_t& max_ws,
                                                     std::string& err) const {
    if (!loaded_) return true;
    if (!strix_ctx) {
        err = "null strix_context in vision query_max_workspace_bytes";
        return false;
    }
    const int row_probes[] = {1, 4, 8, 63, 255, kVisionGemmChunk};
    auto query_one = [&](const VisionLinear& vl, uint32_t in_dim, uint32_t out_dim) -> bool {
        const strix_weights w = vl.exl3;
        if (!w) return true;  // F16 linears need no strix workspace
        for (int rows : row_probes) {
            const uint64_t in_bytes = static_cast<uint64_t>(rows) * in_dim * sizeof(float);
            const uint64_t out_bytes = static_cast<uint64_t>(rows) * out_dim * sizeof(float);
            const uintptr_t in_addr = 4096u;
            const uintptr_t out_addr =
                in_addr + ((static_cast<uintptr_t>(in_bytes) + 255u) & ~uintptr_t(255u));
            strix_matmul_desc desc{};
            strix_matmul_desc_init(&desc);
            desc.weights = w;
            desc.alpha = 1.0f;
            desc.beta = 0.0f;
            desc.input.data = reinterpret_cast<void*>(in_addr);
            desc.input.buffer_bytes = in_bytes;
            desc.input.rank = 2;
            desc.input.shape[0] = static_cast<uint64_t>(rows);
            desc.input.shape[1] = static_cast<uint64_t>(in_dim);
            desc.input.strides[0] = static_cast<uint64_t>(in_dim);
            desc.input.strides[1] = 1;
            desc.output.data = reinterpret_cast<void*>(out_addr);
            desc.output.buffer_bytes = out_bytes;
            desc.output.rank = 2;
            desc.output.shape[0] = static_cast<uint64_t>(rows);
            desc.output.shape[1] = static_cast<uint64_t>(out_dim);
            desc.output.strides[0] = static_cast<uint64_t>(out_dim);
            desc.output.strides[1] = 1;
            uint64_t need = 0;
            const strix_status rc = strix_matmul_workspace_bytes(strix_ctx, &desc, &need);
            if (rc != STRIX_SUCCESS) {
                err = std::string("vision strix_matmul_workspace_bytes failed: ") +
                      strix_status_string(rc);
                return false;
            }
            if (need > max_ws) max_ws = static_cast<size_t>(need);
        }
        return true;
    };

    for (const VisionLayerWeights& L : layers_) {
        if (!query_one(L.q_proj, hidden_size_, hidden_size_) ||
            !query_one(L.k_proj, hidden_size_, hidden_size_) ||
            !query_one(L.v_proj, hidden_size_, hidden_size_) ||
            !query_one(L.o_proj, hidden_size_, hidden_size_) ||
            !query_one(L.w1, hidden_size_, intermediate_size_) ||
            !query_one(L.w2, intermediate_size_, hidden_size_) ||
            !query_one(L.w3, hidden_size_, intermediate_size_)) {
            return false;
        }
    }
    if (!query_one(proj_w_in_, hidden_size_, text_hidden_size_) ||
        !query_one(proj_w_out_, text_hidden_size_, text_hidden_size_)) {
        return false;
    }
    return true;
}

SpuleStatus NemoChonkVisionTower::acquire_scratch(size_t rgb_bytes,
                                                  size_t n_patches,
                                                  size_t hidden_floats,
                                                  size_t work_floats,
                                                  hipStream_t stream,
                                                  ScratchView& out,
                                                  std::string& err) {
    out = ScratchView{};
    const size_t h_aligned = align_up(hidden_floats, kAlignFloats);
    const size_t w_aligned = align_up(work_floats, kAlignFloats);
    size_t two_h = 0, total_act_floats = 0, act_bytes = 0;
    if (h_aligned == std::numeric_limits<size_t>::max() ||
        w_aligned == std::numeric_limits<size_t>::max() ||
        !checked_mul_sz(2u, h_aligned, two_h) ||
        !checked_add_sz(two_h, w_aligned, total_act_floats) ||
        !checked_mul_sz(total_act_floats, sizeof(float), act_bytes)) {
        err = "vision scratch size overflow";
        return SPULE_ERR_OUT_OF_MEMORY;
    }

    if (n_patches <= kStickyMaxPatches) {
        if (rgb_bytes > sticky_rgb_bytes_) {
            if (sticky_d_rgb_) {
                if (hipStreamSynchronize(stream) != hipSuccess) {
                    err = "hipStreamSynchronize failed before vision RGB scratch resize";
                    return SPULE_ERR_HIP;
                }
                (void)hipFree(sticky_d_rgb_);
                sticky_d_rgb_ = nullptr;
                sticky_rgb_bytes_ = 0;
            }
            void* p = nullptr;
            const hipError_t rc = hipMalloc(&p, rgb_bytes);
            if (rc != hipSuccess) {
                (void)hipGetLastError();  // keep the launch checks from seeing this error
                err = std::string("hipMalloc failed for vision RGB buffer: ") +
                      hipGetErrorString(rc);
                return SPULE_ERR_OUT_OF_MEMORY;
            }
            sticky_d_rgb_ = static_cast<uint8_t*>(p);
            sticky_rgb_bytes_ = rgb_bytes;
        }
        if (act_bytes > sticky_act_bytes_) {
            if (sticky_d_act_) {
                if (hipStreamSynchronize(stream) != hipSuccess) {
                    err = "hipStreamSynchronize failed before vision activation scratch resize";
                    return SPULE_ERR_HIP;
                }
                (void)hipFree(sticky_d_act_);
                sticky_d_act_ = nullptr;
                sticky_act_bytes_ = 0;
            }
            void* p = nullptr;
            const hipError_t rc = hipMalloc(&p, act_bytes);
            if (rc != hipSuccess) {
                (void)hipGetLastError();  // keep the launch checks from seeing this error
                err = std::string("hipMalloc failed for vision activation buffer: ") +
                      hipGetErrorString(rc);
                return SPULE_ERR_OUT_OF_MEMORY;
            }
            sticky_d_act_ = static_cast<float*>(p);
            sticky_act_bytes_ = act_bytes;
        }
        out.d_rgb = sticky_d_rgb_;
        out.d_hidden = sticky_d_act_;
        out.d_norm = sticky_d_act_ + h_aligned;
        out.d_work = sticky_d_act_ + 2u * h_aligned;
        out.temporary = false;
        return SPULE_OK;
    }

    // Large image (> kStickyMaxPatches): allocate ephemeral buffers and release after encode.
    void* raw_rgb = nullptr;
    void* raw_act = nullptr;
    hipError_t rc = hipMalloc(&raw_rgb, rgb_bytes);
    if (rc != hipSuccess) {
        (void)hipGetLastError();  // keep the launch checks from seeing this error
        err = std::string("hipMalloc failed for large vision RGB buffer: ") +
              hipGetErrorString(rc);
        return SPULE_ERR_OUT_OF_MEMORY;
    }
    rc = hipMalloc(&raw_act, act_bytes);
    if (rc != hipSuccess) {
        (void)hipFree(raw_rgb);
        (void)hipGetLastError();  // keep the launch checks from seeing this error
        err = std::string("hipMalloc failed for large vision activation buffer: ") +
              hipGetErrorString(rc);
        return SPULE_ERR_OUT_OF_MEMORY;
    }
    out.d_rgb = static_cast<uint8_t*>(raw_rgb);
    out.d_hidden = static_cast<float*>(raw_act);
    out.d_norm = out.d_hidden + h_aligned;
    out.d_work = out.d_hidden + 2u * h_aligned;
    out.temporary = true;
    return SPULE_OK;
}

SpuleStatus NemoChonkVisionTower::encode_image(const SpuleImageInput& img,
                                               float* d_embeds_out,
                                               const VisionDenseCallbacks& dense,
                                               hipStream_t stream,
                                               std::string& err) {
    if (!loaded_) {
        err = "vision tower is not loaded";
        return SPULE_ERR_NOT_IMPLEMENTED;
    }
    if (!img.rgb_bytes || !d_embeds_out || !dense.single || !dense.batch) {
        err = "invalid arguments to vision encode_image";
        return SPULE_ERR_INVALID_ARG;
    }
    const uint32_t eff_patch = patch_size_ * spatial_merge_size_;
    if (img.width == 0u || img.height == 0u ||
        img.width > max_image_size_ || img.height > max_image_size_ ||
        (img.width % eff_patch) != 0u || (img.height % eff_patch) != 0u) {
        err = "image dimensions must be non-zero multiples of " + std::to_string(eff_patch) +
              " and <= " + std::to_string(max_image_size_);
        return SPULE_ERR_INVALID_ARG;
    }

    const int H = static_cast<int>(img.height);
    const int W = static_cast<int>(img.width);
    const int P = static_cast<int>(patch_size_);
    const int S = static_cast<int>(spatial_merge_size_);
    const int Hp = H / P;
    const int Wp = W / P;
    const int Np = Hp * Wp;
    const int Hm = Hp / S;
    const int Wm = Wp / S;
    const int Nm = Hm * Wm;
    const int Dv = static_cast<int>(hidden_size_);
    const int Iv = static_cast<int>(intermediate_size_);
    const int Dt = static_cast<int>(text_hidden_size_);

    const size_t rgb_bytes = static_cast<size_t>(H) * static_cast<size_t>(W) * 3u;
    const size_t hidden_floats = static_cast<size_t>(Np) * static_cast<size_t>(Dv);
    const size_t patch_stride = align_up(hidden_floats, kAlignFloats);
    const int mlp_chunk = std::min(Np, kVisionGemmChunk);
    const size_t w1_stride = align_up(static_cast<size_t>(mlp_chunk) * Iv, kAlignFloats);
    const size_t ffn_out_stride = align_up(static_cast<size_t>(mlp_chunk) * Dv, kAlignFloats);
    const size_t unfold_stride = align_up(static_cast<size_t>(Np) * Dv, kAlignFloats);
    const size_t merged_stride = align_up(static_cast<size_t>(Nm) * Dv, kAlignFloats);
    const size_t mid_stride = align_up(static_cast<size_t>(Nm) * Dt, kAlignFloats);
    const size_t im2col_floats =
        align_up(static_cast<size_t>(Np) * padded_patch_dim_, kAlignFloats);

    const size_t work_floats = std::max({
        im2col_floats,
        4u * patch_stride,
        2u * w1_stride + ffn_out_stride,
        unfold_stride + merged_stride + mid_stride,
    });

    ScratchView scratch;
    const SpuleStatus sst =
        acquire_scratch(rgb_bytes, static_cast<size_t>(Np), hidden_floats, work_floats,
                        stream, scratch, err);
    if (sst != SPULE_OK) return sst;

    struct TempScratchGuard {
        ScratchView& sv;
        hipStream_t s;
        ~TempScratchGuard() noexcept {
            if (!sv.temporary) return;
            (void)hipStreamSynchronize(s);
            if (sv.d_rgb) (void)hipFree(sv.d_rgb);
            if (sv.d_hidden) (void)hipFree(sv.d_hidden);
        }
    } temp_guard{scratch, stream};

    // 1. Copy RGB8 H2D, normalize + im2col, run patch_conv (padded F16 linear), apply ln_pre.
    if (hipMemcpyAsync(scratch.d_rgb, img.rgb_bytes, rgb_bytes, hipMemcpyHostToDevice, stream) !=
        hipSuccess) {
        err = "vision RGB H2D copy failed";
        return SPULE_ERR_HIP;
    }
    if (!kernels::launch_vision_patch_im2col(scratch.d_rgb, scratch.d_work, H, W, P,
                                             static_cast<int>(padded_patch_dim_),
                                             image_mean_, image_std_, stream)) {
        err = "launch_vision_patch_im2col failed";
        return SPULE_ERR_HIP;
    }
    if (!kernels::launch_f16_linear(d_patch_conv_f16_, scratch.d_work, scratch.d_hidden,
                                    Np, static_cast<int>(padded_patch_dim_), Dv, false, stream)) {
        err = "vision patch_conv linear failed";
        return SPULE_ERR_HIP;
    }
    if (!kernels::launch_rmsnorm(scratch.d_hidden, d_ln_pre_w_, scratch.d_hidden,
                                 Np, Dv, rms_norm_eps_, stream)) {
        err = "vision ln_pre failed";
        return SPULE_ERR_HIP;
    }
    if (!layers_.empty()) {
        if (!kernels::launch_rmsnorm(scratch.d_hidden, layers_[0].attn_norm_w, scratch.d_norm,
                                     Np, Dv, rms_norm_eps_, stream)) {
            err = "vision layer 0 attention_norm failed";
            return SPULE_ERR_HIP;
        }
    }

    // 2. Run 30 Pixtral vision transformer layers.
    float* d_q = scratch.d_work + 0u * patch_stride;
    float* d_k = scratch.d_work + 1u * patch_stride;
    float* d_v = scratch.d_work + 2u * patch_stride;
    float* d_attn_out = scratch.d_work + 3u * patch_stride;

    float* d_w1 = scratch.d_work;
    float* d_w3 = scratch.d_work + w1_stride;
    float* d_ffn_out = scratch.d_work + 2u * w1_stride;

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));

    for (uint32_t il = 0; il < num_layers_; ++il) {
        const VisionLayerWeights& L = layers_[il];

        // Q, K, V projections (batched input transform, chunked to cap strix workspace).
        const VisionLinear qkv_ws[3] = {L.q_proj, L.k_proj, L.v_proj};
        const int qkv_odims[3] = {Dv, Dv, Dv};
        for (int r0 = 0; r0 < Np; r0 += kVisionGemmChunk) {
            const int rc = std::min(kVisionGemmChunk, Np - r0);
            const size_t row_off = static_cast<size_t>(r0) * Dv;
            float* outs[3] = {d_q + row_off, d_k + row_off, d_v + row_off};
            if (!run_linear_batch(qkv_ws, outs, qkv_odims, 3, scratch.d_norm + row_off, rc, Dv, dense, stream, err)) {
                return SPULE_ERR_HIP;
            }
        }

        // 2D interleaved RoPE + full bidirectional FlashAttention over all Np patches.
        if (!kernels::launch_vision_2d_rope(d_q, d_k, Hp, Wp,
                                            static_cast<int>(num_heads_),
                                            static_cast<int>(head_dim_),
                                            rope_theta_, stream)) {
            err = "vision 2D RoPE failed at layer " + std::to_string(il);
            return SPULE_ERR_HIP;
        }
        if (!kernels::launch_vision_flash_attn(d_q, d_k, d_v, d_attn_out,
                                               Np, static_cast<int>(num_heads_),
                                               static_cast<int>(head_dim_),
                                               attn_scale, stream)) {
            err = "vision flash attention failed at layer " + std::to_string(il);
            return SPULE_ERR_HIP;
        }

        // O projection into d_q (now unused and disjoint from d_attn_out), then residual + FFN norm.
        for (int r0 = 0; r0 < Np; r0 += kVisionGemmChunk) {
            const int rc = std::min(kVisionGemmChunk, Np - r0);
            const size_t row_off = static_cast<size_t>(r0) * Dv;
            if (!run_linear(L.o_proj, d_attn_out + row_off, d_q + row_off, rc, Dv, Dv, dense, stream, err)) {
                return SPULE_ERR_HIP;
            }
        }
        if (!kernels::launch_add_rmsnorm(scratch.d_hidden, d_q, L.ffn_norm_w,
                                         scratch.d_hidden, scratch.d_norm,
                                         Np, Dv, rms_norm_eps_, stream)) {
            err = "vision attention residual + ffn_norm failed at layer " + std::to_string(il);
            return SPULE_ERR_HIP;
        }

        // SwiGLU FFN in chunks of <= kVisionGemmChunk, fusing residual add + next norm.
        const float* next_norm_w =
            (il + 1u < num_layers_) ? layers_[il + 1u].attn_norm_w : d_pre_mm_norm_w_;
        const VisionLinear mlp_ws[2] = {L.w1, L.w3};
        const int mlp_odims[2] = {Iv, Iv};
        float* mlp_outs[2] = {d_w1, d_w3};
        for (int r0 = 0; r0 < Np; r0 += mlp_chunk) {
            const int rc = std::min(mlp_chunk, Np - r0);
            const size_t row_off = static_cast<size_t>(r0) * Dv;
            if (!run_linear_batch(mlp_ws, mlp_outs, mlp_odims, 2,
                                  scratch.d_norm + row_off, rc, Dv, dense, stream, err)) {
                return SPULE_ERR_HIP;
            }
            if (!kernels::launch_silu_mul(d_w1, d_w3, d_w1,
                                          static_cast<size_t>(rc) * Iv, stream)) {
                err = "vision silu_mul failed at layer " + std::to_string(il);
                return SPULE_ERR_HIP;
            }
            if (!run_linear(L.w2, d_w1, d_ffn_out, rc, Iv, Dv, dense, stream, err)) {
                return SPULE_ERR_HIP;
            }
            if (next_norm_w != nullptr) {
                if (!kernels::launch_add_rmsnorm(scratch.d_hidden + row_off, d_ffn_out,
                                                 next_norm_w,
                                                 scratch.d_hidden + row_off,
                                                 scratch.d_norm + row_off,
                                                 rc, Dv, rms_norm_eps_, stream)) {
                    err = "vision FFN residual + next_norm failed at layer " + std::to_string(il);
                    return SPULE_ERR_HIP;
                }
            } else {
                if (!kernels::launch_add_f32(scratch.d_hidden + row_off, d_ffn_out,
                                             scratch.d_hidden + row_off,
                                             static_cast<size_t>(rc) * Dv, stream)) {
                    err = "vision FFN residual add failed at layer " + std::to_string(il);
                    return SPULE_ERR_HIP;
                }
            }
        }
    }

    // 3. Multi-modal projector: channel-major spatial unfold -> patch_merger -> w_in -> GELU -> w_out.
    const float* d_proj_in = (d_pre_mm_norm_w_ != nullptr && !layers_.empty())
                                 ? scratch.d_norm
                                 : scratch.d_hidden;
    if (d_pre_mm_norm_w_ != nullptr && layers_.empty()) {
        if (!kernels::launch_rmsnorm(scratch.d_hidden, d_pre_mm_norm_w_, scratch.d_norm,
                                     Np, Dv, rms_norm_eps_, stream)) {
            err = "vision pre_mm_projector_norm failed";
            return SPULE_ERR_HIP;
        }
        d_proj_in = scratch.d_norm;
    }

    float* d_unfold = scratch.d_work;
    float* d_merged = d_unfold + unfold_stride;
    float* d_mid = d_merged + merged_stride;

    if (!kernels::launch_vision_spatial_unfold(d_proj_in, d_unfold, Hp, Wp, Dv, S, stream)) {
        err = "vision spatial_unfold failed";
        return SPULE_ERR_HIP;
    }
    const int merger_in = Dv * S * S;
    if (!kernels::launch_f16_linear(d_patch_merger_f16_, d_unfold, d_merged,
                                    Nm, merger_in, Dv, false, stream)) {
        err = "vision patch_merger linear failed";
        return SPULE_ERR_HIP;
    }
    for (int r0 = 0; r0 < Nm; r0 += kVisionGemmChunk) {
        const int rc = std::min(kVisionGemmChunk, Nm - r0);
        if (!run_linear(proj_w_in_,
                        d_merged + static_cast<size_t>(r0) * Dv,
                        d_mid + static_cast<size_t>(r0) * Dt,
                        rc, Dv, Dt, dense, stream, err)) {
            return SPULE_ERR_HIP;
        }
    }
    if (!kernels::launch_gelu_tanh(d_mid, d_mid, static_cast<size_t>(Nm) * Dt, stream)) {
        err = "vision projector gelu_tanh failed";
        return SPULE_ERR_HIP;
    }
    for (int r0 = 0; r0 < Nm; r0 += kVisionGemmChunk) {
        const int rc = std::min(kVisionGemmChunk, Nm - r0);
        if (!run_linear(proj_w_out_,
                        d_mid + static_cast<size_t>(r0) * Dt,
                        d_embeds_out + static_cast<size_t>(r0) * Dt,
                        rc, Dt, Dt, dense, stream, err)) {
            return SPULE_ERR_HIP;
        }
    }

    return SPULE_OK;
}

}  // namespace spule::models
