// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "models/nemochonk_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "backend.hpp"
#include "kernels/exl3_moe.hpp"

namespace spule::models {
using namespace detail;

bool NemoChonkEngine::run_idx_q_proj(const MqaLayerWeights& w, int rows, hipStream_t s,
                                     std::string& err) {
    const int D = static_cast<int>(cfg_.hidden_size);
    const int out = static_cast<int>(cfg_.dsa_n_heads * cfg_.dsa_head_dim);
    if (w.idx_wq_b) {
        return run_dense_exl3(w.idx_wq_b, d_tmp_d_, d_idx_q_, rows, D, out, err);
    }
    if (!kernels::launch_f16_linear(w.idx_wq_b_f16, d_tmp_d_, d_idx_q_, rows, D, out, false, s)) {
        err = "indexer q projection (F16) failed";
        return false;
    }
    return true;
}

bool NemoChonkEngine::run_mtp_fc(int rows, std::string& err) {
    const int in_dim = static_cast<int>(local_mtp_fc_in_);
    const int out_dim = static_cast<int>(cfg_.hidden_size);
    if (mtp_.fc_f16 == nullptr) return run_dense_exl3(mtp_.fc, d_mtp_concat_, d_mtp_x_, rows, in_dim, out_dim, err);
    if (!kernels::launch_f16_linear(mtp_.fc_f16, d_mtp_concat_, d_mtp_x_, rows, in_dim, out_dim, false, stream_)) {
        err = "MTP fc (F16) launch failed";
        return false;
    }
    return true;
}

bool NemoChonkEngine::run_dense_exl3(
    strix_weights w,
    const float* d_in,
    float* d_out,
    int rows,
    int in_dim,
    int out_dim,
    std::string& err,
    bool allow_plan,
    float beta,
    bool on_aux) {
    const bool add_out = (beta != 0.0f);
    const bool use_aux = on_aux && aux_stream_enabled();
    hipStream_t target_stream = use_aux ? aux_stream_ : stream_;
    if (allow_plan && rows >= 1 && rows <= kMaxVerifyTokens && (beta == 0.0f || beta == 1.0f)) {
        const LinearPlanKey key{w, d_in, d_out, rows, add_out, use_aux};
        auto it = linear_plans_.find(key);
        if (it == linear_plans_.end()) {
            if (capturing_graph_) {
                err = "missing pre-created strix_linear_plan during HIP graph capture";
                return false;
            }
            strix_matmul_desc desc{};
            strix_matmul_desc_init(&desc);
            desc.weights = w;
            desc.alpha = 1.0f;
            desc.beta = beta;

            desc.input.data = const_cast<float*>(d_in);
            desc.input.buffer_bytes = static_cast<uint64_t>(rows) * in_dim * sizeof(float);
            desc.input.rank = 2;
            desc.input.shape[0] = static_cast<uint64_t>(rows);
            desc.input.shape[1] = static_cast<uint64_t>(in_dim);
            desc.input.strides[0] = static_cast<uint64_t>(in_dim);
            desc.input.strides[1] = 1;

            desc.output.data = d_out;
            desc.output.buffer_bytes = static_cast<uint64_t>(rows) * out_dim * sizeof(float);
            desc.output.rank = 2;
            desc.output.shape[0] = static_cast<uint64_t>(rows);
            desc.output.shape[1] = static_cast<uint64_t>(out_dim);
            desc.output.strides[0] = static_cast<uint64_t>(out_dim);
            desc.output.strides[1] = 1;

            uint64_t need_ws = 0;
            strix_status rc = strix_matmul_workspace_bytes(strix_ctx_, &desc, &need_ws);
            if (rc != STRIX_SUCCESS) {
                err = std::string("strix_matmul_workspace_bytes failed: ") + strix_status_string(rc);
                return false;
            }
            if (use_aux) {
                if (need_ws > strix_ws_aux_bytes_) {
                    err = "aux strix workspace insufficient";
                    return false;
                }
                desc.workspace = d_strix_ws_aux_;
                desc.workspace_bytes = strix_ws_aux_bytes_;
            } else {
                if (!ensure_strix_ws(static_cast<size_t>(need_ws), err)) return false;
                desc.workspace = d_strix_ws_;
                desc.workspace_bytes = strix_ws_bytes_;
            }

            strix_stream st{};
            st.struct_size = sizeof(st);
            st.abi_version = STRIX_TRELLIS_ABI_VERSION;
            st.hip_stream = static_cast<void*>(target_stream);

            strix_linear_plan plan = nullptr;
            const uint32_t op = (rows <= 8) ? STRIX_OPERATION_GEMV : STRIX_OPERATION_GEMM;
            rc = strix_linear_plan_create(strix_ctx_, &desc, &st, op, &plan);
            if (rc != STRIX_SUCCESS) {
                err = std::string("strix_linear_plan_create failed: ") + strix_status_string(rc);
                return false;
            }
            it = linear_plans_.emplace(key, plan).first;
        }
        const strix_status rc = strix_linear_plan_submit(it->second);
        if (rc != STRIX_SUCCESS) {
            err = std::string("strix_linear_plan_submit failed: ") + strix_status_string(rc);
            return false;
        }
        return true;
    }

    strix_matmul_desc desc{};
    strix_matmul_desc_init(&desc);
    desc.weights = w;
    desc.alpha = 1.0f;
    desc.beta = beta;

    desc.input.data = const_cast<float*>(d_in);
    desc.input.buffer_bytes = static_cast<uint64_t>(rows) * in_dim * sizeof(float);
    desc.input.rank = 2;
    desc.input.shape[0] = static_cast<uint64_t>(rows);
    desc.input.shape[1] = static_cast<uint64_t>(in_dim);
    desc.input.strides[0] = static_cast<uint64_t>(in_dim);
    desc.input.strides[1] = 1;

    desc.output.data = d_out;
    desc.output.buffer_bytes = static_cast<uint64_t>(rows) * out_dim * sizeof(float);
    desc.output.rank = 2;
    desc.output.shape[0] = static_cast<uint64_t>(rows);
    desc.output.shape[1] = static_cast<uint64_t>(out_dim);
    desc.output.strides[0] = static_cast<uint64_t>(out_dim);
    desc.output.strides[1] = 1;

    uint64_t need_ws = 0;
    strix_status rc = strix_matmul_workspace_bytes(strix_ctx_, &desc, &need_ws);
    if (rc != STRIX_SUCCESS) {
        err = std::string("strix_matmul_workspace_bytes failed: ") + strix_status_string(rc);
        return false;
    }
    if (use_aux) {
        if (need_ws > strix_ws_aux_bytes_) {
            err = "aux strix workspace insufficient";
            return false;
        }
        desc.workspace = d_strix_ws_aux_;
        desc.workspace_bytes = strix_ws_aux_bytes_;
    } else {
        if (!ensure_strix_ws(static_cast<size_t>(need_ws), err)) return false;
        desc.workspace = d_strix_ws_;
        desc.workspace_bytes = strix_ws_bytes_;
    }

    strix_stream st{};
    st.struct_size = sizeof(st);
    st.abi_version = STRIX_TRELLIS_ABI_VERSION;
    st.hip_stream = static_cast<void*>(target_stream);

    rc = (rows <= 8) ? strix_gemv(strix_ctx_, &desc, &st)
                     : strix_gemm(strix_ctx_, &desc, &st);
    if (rc != STRIX_SUCCESS) {
        err = std::string("strix matmul failed: ") + strix_status_string(rc);
        return false;
    }
    return true;
}

bool NemoChonkEngine::ensure_prologue_counters(strix_weights w, int rows, std::string& err) {
    if (!w || rows < 1 || rows > 4) return true;
    strix_trellis::DeviceWeights dw{};
    if (!strix_trellis::get_device_weights(w, dw) ||
        !strix_trellis::linear_prologue_eligible(dw, rows)) {
        return true;
    }
    auto& slots = prologue_counters_[w];
    if (slots[static_cast<size_t>(rows)]) return true;
    if (capturing_graph_) {
        err = "prologue counters must be created before HIP graph capture";
        return false;
    }
    const size_t words = strix_trellis::linear_completion_counters(dw, rows, false);
    if (words == 0) return true;
    void* p = nullptr;
    hipError_t rc = hipMalloc(&p, words * sizeof(uint32_t));
    if (rc == hipSuccess) rc = hipMemsetAsync(p, 0, words * sizeof(uint32_t), stream_);
    if (rc == hipSuccess) rc = hipStreamSynchronize(stream_);
    if (rc != hipSuccess) {
        if (p) (void)hipFree(p);
        err = std::string("prologue counter allocation failed: ") + hipGetErrorString(rc);
        return false;
    }
    slots[static_cast<size_t>(rows)] = static_cast<uint32_t*>(p);
    pool_bytes_ += words * sizeof(uint32_t);
    return true;
}

bool NemoChonkEngine::prologue_ready(strix_weights w, int rows, int in_dim, int out_dim,
                                     bool on_aux) const {
    if (!use_prologue_fusion_ || !w || rows < 1 || rows > 4) return false;
    const auto it = prologue_counters_.find(w);
    if (it == prologue_counters_.end() || !it->second[static_cast<size_t>(rows)]) return false;
    strix_trellis::DeviceWeights dw{};
    if (!strix_trellis::get_device_weights(w, dw) || dw.input != in_dim || dw.output != out_dim) {
        return false;
    }
    const bool use_aux = on_aux && aux_stream_enabled();
    const void* ws = use_aux ? d_strix_ws_aux_ : d_strix_ws_;
    const size_t ws_bytes = use_aux ? strix_ws_aux_bytes_ : strix_ws_bytes_;
    const size_t need = strix_trellis::linear_workspace_bytes(dw, rows);
    return ws && need != SIZE_MAX && need <= ws_bytes;
}

bool NemoChonkEngine::run_dense_prologue(strix_weights w,
                                         const float* d_in,
                                         float* d_out,
                                         int rows,
                                         int in_dim,
                                         int out_dim,
                                         const DensePrologue& pro,
                                         bool on_aux,
                                         bool& launched,
                                         std::string& err) {
    launched = false;
    if (!prologue_ready(w, rows, in_dim, out_dim, on_aux)) return true;
    strix_trellis::DeviceWeights dw{};
    if (!strix_trellis::get_device_weights(w, dw)) return true;
    const bool use_aux = on_aux && aux_stream_enabled();
    void* ws = use_aux ? d_strix_ws_aux_ : d_strix_ws_;
    uint32_t* counters = prologue_counters_.find(w)->second[static_cast<size_t>(rows)];
    strix_trellis::FusedInputPrologue p{};
    p.kind = pro.kind;
    p.clamp = pro.clamp;
    p.gate = pro.gate;
    p.norm = pro.norm;
    p.eps = pro.eps;
    const hipError_t rc = strix_trellis::launch_linear_completed_prologue(
        dw, d_in, d_out, rows, ws, counters, use_aux ? aux_stream_ : stream_, 1.0f, 0.0f, p);
    if (rc == hipErrorNotSupported) return true;
    if (rc != hipSuccess) {
        err = std::string("fused prologue GEMV failed: ") + hipGetErrorString(rc);
        return false;
    }
    launched = true;
    return true;
}

bool NemoChonkEngine::run_fused_ffn_pair(strix_weights w1,
                                         strix_weights w2,
                                         const float* d_in,
                                         float* d_out,
                                         int n_tokens,
                                         int in_dim,
                                         int mid_dim,
                                         int out_dim,
                                         float clamp_scale,
                                         float beta,
                                         std::string& err) {
    if (n_tokens >= 256 && d_strix_ws_ && d_ffn_mid_) {
        strix_trellis::DeviceWeights dw1{}, dw2{};
        if (strix_trellis::get_device_weights(w1, dw1) &&
            strix_trellis::get_device_weights(w2, dw2) &&
            dw1.input == in_dim && dw1.output == mid_dim &&
            dw2.input == mid_dim && dw2.output == out_dim &&
            strix_trellis::linear_fused_w1_relu2_eligible(dw1, dw2, n_tokens)) {
            const size_t need1 = strix_trellis::linear_workspace_bytes(dw1, n_tokens);
            const size_t need2 = strix_trellis::linear_workspace_bytes(dw2, n_tokens);
            if (need1 != SIZE_MAX && need2 != SIZE_MAX &&
                need1 <= strix_ws_bytes_ && need2 <= strix_ws_bytes_) {
                hipError_t rc = strix_trellis::launch_linear_fused_w1_relu2(
                    dw1, dw2, d_in, d_ffn_mid_, n_tokens, clamp_scale, d_strix_ws_, stream_);
                if (rc == hipSuccess) {
                    rc = strix_trellis::launch_linear_pretransformed(
                        dw2, d_ffn_mid_, d_out, n_tokens, d_strix_ws_, stream_, 1.0f, beta);
                    if (rc != hipSuccess) {
                        err = std::string("launch_linear_pretransformed failed: ") +
                              hipGetErrorString(rc);
                        return false;
                    }
                    return true;
                }
                if (rc != hipErrorNotSupported) {
                    err = std::string("launch_linear_fused_w1_relu2 failed: ") +
                          hipGetErrorString(rc);
                    return false;
                }
            }
        }
    }
    if (!run_dense_exl3(w1, d_in, d_ffn_mid_, n_tokens, in_dim, mid_dim, err)) {
        return false;
    }
    if (!kernels::launch_clamped_relu_sqr(
            d_ffn_mid_, d_ffn_mid_, static_cast<size_t>(n_tokens) * mid_dim,
            clamp_scale, stream_)) {
        err = "FFN clamped_relu_sqr failed";
        return false;
    }
    return run_dense_exl3(w2, d_ffn_mid_, d_out, n_tokens, mid_dim, out_dim, err, true, beta);
}

bool NemoChonkEngine::run_dense_exl3_batch(const strix_weights* ws,
                                           float* const* outs,
                                           const int* out_dims,
                                           int count,
                                           const float* d_in,
                                           int n_tokens,
                                           int in_dim,
                                           std::string& err,
                                           bool* out_is_bf16,
                                           bool allow_plan) {
    if (out_is_bf16) *out_is_bf16 = false;
    if (count >= 2 && count <= 4 && n_tokens >= 256 && d_strix_ws_ && (in_dim % 128) == 0) {
        const size_t stride = (static_cast<size_t>(n_tokens) * in_dim * 2u + 255u) & ~size_t(255u);
        if (stride * static_cast<size_t>(count) <= strix_ws_bytes_) {
            strix_trellis::DeviceWeights dw[4]{};
            const uint16_t* suhs[4]{};
            void* tmp_f16[4]{};
            bool ok_batch = true;
            bool ok_bf16 = (out_is_bf16 != nullptr);
            for (int i = 0; i < count; ++i) {
                if (!strix_trellis::get_device_weights(ws[i], dw[i]) ||
                    dw[i].input != in_dim || dw[i].output != out_dims[i] ||
                    !strix_trellis::linear_pretransformed_no_partial(dw[i], n_tokens)) {
                    ok_batch = false;
                    break;
                }
                if (ok_bf16 && !strix_trellis::linear_pretransformed_bf16_eligible(dw[i], n_tokens)) {
                    ok_bf16 = false;
                }
                suhs[i] = dw[i].suh;
                tmp_f16[i] = static_cast<char*>(d_strix_ws_) + static_cast<size_t>(i) * stride;
            }
            if (ok_batch) {
                hipError_t rc = strix_trellis::launch_input_transform_multi(
                    d_in, suhs, tmp_f16, count, in_dim, n_tokens, stream_);
                if (rc != hipSuccess) {
                    err = std::string("launch_input_transform_multi failed: ") +
                          hipGetErrorString(rc);
                    return false;
                }
                for (int i = 0; i < count; ++i) {
                    if (ok_bf16) {
                        rc = strix_trellis::launch_linear_pretransformed_bf16(
                            dw[i], tmp_f16[i], reinterpret_cast<uint16_t*>(outs[i]),
                            n_tokens, stream_, 1.0f);
                    } else {
                        rc = strix_trellis::launch_linear_pretransformed(
                            dw[i], tmp_f16[i], outs[i], n_tokens, d_strix_ws_, stream_, 1.0f, 0.0f);
                    }
                    if (rc != hipSuccess) {
                        err = std::string("launch_linear_pretransformed batch failed: ") +
                              hipGetErrorString(rc);
                        return false;
                    }
                }
                if (out_is_bf16) *out_is_bf16 = ok_bf16;
                return true;
            }
        }
    }
    for (int i = 0; i < count; ++i) {
        if (!run_dense_exl3(ws[i], d_in, outs[i], n_tokens, in_dim, out_dims[i], err, allow_plan)) {
            return false;
        }
    }
    return true;
}

bool NemoChonkEngine::launch_dense_group(const strix_weights* ws, float* const* outs,
                                         const int* out_dims, int count, const float* d_in,
                                         int in_dim, int n_tokens, bool& launched,
                                         std::string& err) {
    constexpr int kMaxGroup = 4;
    launched = false;
    if (!use_dense_group_ || count < 2 || count > kMaxGroup || n_tokens < 1 || n_tokens > 4) return true;
    strix_trellis::DeviceWeights dw[kMaxGroup]{};
    const strix_trellis::DeviceWeights* wp[kMaxGroup]{};
    // The grouped kernel trusts its operands: the shapes must match the scratch buffers they
    // write, and the outputs must not alias.
    for (int i = 0; i < count; ++i) {
        if (!strix_trellis::get_device_weights(ws[i], dw[i]) || dw[i].input != in_dim ||
            dw[i].output != out_dims[i] || !outs[i]) {
            return true;
        }
        for (int j = 0; j < i; ++j) {
            if (outs[j] == outs[i]) return true;
        }
        wp[i] = &dw[i];
    }
    if (!strix_trellis::fused_both_group_eligible(wp, outs, count, d_in, n_tokens)) return true;
    const hipError_t rc = strix_trellis::launch_fused_both_group(wp, outs, count, d_in, n_tokens, stream_);
    if (rc != hipSuccess) {
        err = std::string("grouped projection failed: ") + hipGetErrorString(rc);
        return false;
    }
    launched = true;
    return true;
}

bool NemoChonkEngine::all_reduce_pair_checked(float* a,
                                              size_t na,
                                              float* b,
                                              size_t nb,
                                              const char* tag,
                                              std::string& err,
                                              bool on_aux) {
    if (tp_size_ <= 1u || (na == 0u && nb == 0u)) return true;
    hipStream_t s = on_aux ? aux_stream_ : stream_;
    if (!on_aux) prof_begin(PROF_RDMA);
    const SpuleStatus st =
        comm_->all_reduce_f32_pair(a, na, b, nb, rdma_wire_bf16_, static_cast<void*>(s));
    if (!on_aux) prof_end();
    if (st != SPULE_OK) {
        err = std::string("all_reduce_f32_pair failed at ") + tag +
              " (status=" + std::to_string(static_cast<int>(st)) + ")";
        return false;
    }
    return true;
}

bool NemoChonkEngine::routed_moe_on_aux(const TrunkLayer& L, int n_tokens) const noexcept {
    return aux_stream_enabled() && L.spec.ffn == loader::FfnType::Moe && n_tokens >= 1 &&
           n_tokens <= kMaxVerifyTokens;
}

bool NemoChonkEngine::launch_routed_up(const MoeLayerWeights& w, int n_tokens, float* d_out, float beta,
                                       bool on_aux, std::string& err) {
    const int D = static_cast<int>(cfg_.hidden_size);
    const int routed_up_in = static_cast<int>(local_routed_up_in_);
    const float* routed_src = d_latent_out_;
    if (tp_size_ > 1u) {
        if (!kernels::launch_rmsnorm_slice(
                d_latent_out_, w.routed_norm, d_latent_shard_, n_tokens,
                static_cast<int>(cfg_.moe_expert_latent_dim),
                static_cast<int>(tp_rank_ * local_routed_up_in_), routed_up_in,
                static_cast<float>(cfg_.rms_norm_eps), on_aux ? aux_stream_ : stream_)) {
            err = "TP routed_expert_norm slice failed";
            return false;
        }
        routed_src = d_latent_shard_;
    }
    return run_dense_exl3(w.routed_up, routed_src, d_out, n_tokens, routed_up_in, D, err, true, beta, on_aux);
}

bool NemoChonkEngine::launch_routed_tail(const MoeLayerWeights& w, int n_tokens, std::string& err) {
    if (tp_size_ > 1u) {
        // Both ranks must run their AllReduces in the same order and one at a time, so the latent
        // sum waits for the one behind the mixer.
        if (hipStreamWaitEvent(aux_stream_, ev_mixer_sent_, 0) != hipSuccess) {
            err = "routed tail: waiting for the mixer AllReduce failed";
            return false;
        }
        if (!all_reduce_pair_checked(d_latent_out_,
                                     static_cast<size_t>(n_tokens) * cfg_.moe_expert_latent_dim,
                                     nullptr, 0u, "trunk_moe_latent", err, true)) {
            return false;
        }
    }
    if (!launch_routed_up(w, n_tokens, d_routed_up_, 0.0f, true, err)) return false;
    if (hipEventRecord(ev_join_, aux_stream_) != hipSuccess) {
        err = "routed tail: join record failed";
        return false;
    }
    return true;
}

bool NemoChonkEngine::run_trunk_layer_post_mixer(size_t il, int n_tokens, std::string& err,
                                                 bool routed_on_aux, bool* aux_joined,
                                                 bool routed_ready, PostMixerPart part) {
    const TrunkLayer& L = layers_[il];
    const int D = static_cast<int>(cfg_.hidden_size);
    const float rms_eps = static_cast<float>(cfg_.rms_norm_eps);
    const float clamp_scale = static_cast<float>(cfg_.squared_relu_tanh_clamp_scale);

    auto write_and_prep_next = [&](const float* mix, const float* write_w, size_t next_il) -> bool {
        if (next_il < layers_.size()) {
            const TrunkLayer& Ln = layers_[next_il];
            const bool ok = (Ln.spec.ffn == loader::FfnType::Moe)
                ? kernels::launch_hc_write_read_rmsnorm_pair(
                      d_streams_, mix, write_w, d_upd_,
                      Ln.attn_read_w, Ln.attn_norm, d_cur_,
                      Ln.moe.shortcut_read_w, Ln.moe.shortcut_pre_norm, d_shortcut_,
                      n_tokens, D, rms_eps, stream_)
                : kernels::launch_hc_write_read_rmsnorm(
                      d_streams_, mix, write_w, d_upd_,
                      Ln.attn_read_w, Ln.attn_norm, d_cur_,
                      n_tokens, D, rms_eps, stream_);
            if (!ok) {
                err = "HC write+read_next failed at layer " + std::to_string(next_il);
                return false;
            }
            return true;
        }
        if (!kernels::launch_hc_write_read_rmsnorm(
                d_streams_, mix, write_w, d_upd_,
                d_final_read_w_, d_final_norm_, d_cur_,
                n_tokens, D, rms_eps, stream_)) {
            err = "final HC write+readout+norm failed";
            return false;
        }
        return true;
    };

    if (part != PostMixerPart::kAll && !routed_on_aux) {
        err = "only a layer with its routed experts on the aux stream can be cut at the join";
        return false;
    }
    if (L.spec.ffn == loader::FfnType::None) {
        prof_begin(PROF_EMBED_HC);
        const bool ok = write_and_prep_next(L.attn_mix, L.attn_write_w, il + 1);
        prof_end();
        return ok;
    }

    if (part != PostMixerPart::kAfterJoin) {
        if (routed_on_aux && tp_size_ > 1u && hipEventRecord(ev_mixer_sent_, stream_) != hipSuccess) {
            err = "recording the end of the mixer AllReduce failed";
            return false;
        }
        prof_begin(PROF_EMBED_HC);
        const bool ok = kernels::launch_hc_write_read_rmsnorm(
            d_streams_, L.attn_mix, L.attn_write_w, d_upd_,
            L.ffn_read_w, L.ffn_norm, d_cur_, n_tokens, D, rms_eps, stream_);
        prof_end();
        if (!ok) {
            err = "HC attn_write+ffn_read failed at layer " + std::to_string(il);
            return false;
        }
        // Behind the first kernel after the AllReduce, not before it: the first successor of a graph
        // node keeps its queue, and stream_ is the one that has to stay on it.
        if (routed_on_aux && !launch_routed_tail(L.moe, n_tokens, err)) return false;
    }

    if (L.spec.ffn == loader::FfnType::Dense) {
        prof_begin(PROF_DENSE_FFN);
        const int n_ff = static_cast<int>(local_n_ff_);
        if (!run_dense_exl3(L.dense_w1, d_cur_, d_ffn_mid_, n_tokens, D, n_ff, err)) {
            prof_end();
            return false;
        }
        if (!kernels::launch_clamped_relu_sqr(
                d_ffn_mid_, d_ffn_mid_, static_cast<size_t>(n_tokens) * n_ff,
                clamp_scale, stream_)) {
            prof_end();
            err = "dense FFN clamped_relu_sqr failed";
            return false;
        }
        if (!run_dense_exl3(L.dense_w2, d_ffn_mid_, d_upd_, n_tokens, n_ff, D, err)) {
            prof_end();
            return false;
        }
        prof_end();
        if (!all_reduce_pair_checked(d_upd_, static_cast<size_t>(n_tokens) * D,
                                     nullptr, 0u, "trunk_dense_ffn", err)) {
            return false;
        }
    } else if (routed_on_aux || routed_ready) {
        if (part != PostMixerPart::kAfterJoin) {
            const int moe_h = static_cast<int>(local_moe_h_);
            DensePrologue relu_pro{};
            relu_pro.kind = strix_trellis::FusedInputPrologue::kReluSqr;
            relu_pro.clamp = clamp_scale;
            bool w2_fused = false;
            prof_begin(PROF_MOE_ROUTER_SHARED);
            const bool shared_ok =
                run_dense_exl3(L.moe.shared_w1, d_cur_, d_ffn_mid_, n_tokens, D, moe_h, err) &&
                run_dense_prologue(L.moe.shared_w2, d_ffn_mid_, d_upd_, n_tokens, moe_h, D, relu_pro,
                                   false, w2_fused, err) &&
                (w2_fused ||
                 (kernels::launch_clamped_relu_sqr(
                      d_ffn_mid_, d_ffn_mid_, static_cast<size_t>(n_tokens) * moe_h, clamp_scale,
                      stream_) &&
                  run_dense_exl3(L.moe.shared_w2, d_ffn_mid_, d_upd_, n_tokens, moe_h, D, err)));
            prof_end();
            if (!shared_ok) {
                if (err.empty()) err = "MoE shared expert failed";
                return false;
            }
            if (routed_on_aux) {
                if (hipStreamWaitEvent(stream_, ev_join_, 0) != hipSuccess) {
                    err = "MoE aux-stream join failed";
                    return false;
                }
                if (aux_joined) *aux_joined = true;
            }
        }
        if (part == PostMixerPart::kUntilJoin) return true;
        prof_begin(PROF_MOE_ROUTER_SHARED);
        const bool sum_ok =
            routed_on_aux ? kernels::launch_add_f32(d_upd_, d_routed_up_, d_upd_,
                                                    static_cast<size_t>(n_tokens) * D, stream_)
                          : launch_routed_up(L.moe, n_tokens, d_upd_, 1.0f, false, err);
        prof_end();
        if (!sum_ok) {
            if (err.empty()) err = "adding the routed experts to the shared expert failed";
            return false;
        }
        if (!all_reduce_pair_checked(d_upd_, static_cast<size_t>(n_tokens) * D,
                                     nullptr, 0u, "trunk_moe_out", err)) {
            return false;
        }
    } else {
        if (!run_moe_block(L.moe, d_cur_, d_shortcut_, d_upd_, n_tokens, err, L.moe_slot)) {
            return false;
        }
    }

    prof_begin(PROF_EMBED_HC);
    const bool ok = write_and_prep_next(L.ffn_mix, L.ffn_write_w, il + 1);
    prof_end();
    return ok;
}

bool NemoChonkEngine::run_trunk_segment(
    NemoChonkSession* session,
    size_t seg_idx,
    int n_tokens,
    bool compute_logits,
    bool all_logits,
    bool record_gdp_steps,
    float* d_logits_out,
    float* d_hidden_out,
    std::string& err) {
    const int D = static_cast<int>(cfg_.hidden_size);
    const int H_gdp = static_cast<int>(local_gdp_heads_);
    const int P = static_cast<int>(cfg_.num_householder);
    const int d_state = static_cast<int>(cfg_.qk_head_dim);
    const int v_hd = static_cast<int>(cfg_.v_head_dim);
    const int q_dim = H_gdp * d_state;
    const int k_dim = H_gdp * P * d_state;
    const int v_dim = H_gdp * P * v_hd;
    const int g_dim = H_gdp * v_hd;
    const float rms_eps = static_cast<float>(cfg_.rms_norm_eps);
    const float decay_min = static_cast<float>(cfg_.gdp_decay_lower_bound);
    const size_t conv_step_stride =
        static_cast<size_t>(kMaxVerifyTokens) * (cfg_.conv_kernel_size - 1u) * gdp_channels_;
    const size_t ssm_step_stride = static_cast<size_t>(H_gdp) * d_state * v_hd;
    const size_t replay_toks = static_cast<size_t>(kMaxVerifyTokens - 2);
    const size_t mixed_step_stride = replay_toks * gdp_channels_;
    const size_t alpha_step_stride = replay_toks * H_gdp;
    const size_t beta_step_stride = replay_toks * H_gdp * P;

    size_t start_il = 0;
    if (seg_idx == 0) {
        prof_begin(PROF_EMBED_HC);
        const hipError_t emb_rc = kernels::launch_exl3_embed_lookup(
            embed_, d_tokens_, static_cast<uint32_t>(n_tokens), d_cur_, stream_);
        if (emb_rc != hipSuccess) {
            prof_end();
            err = std::string("launch_exl3_embed_lookup failed: ") + hipGetErrorString(emb_rc);
            return false;
        }
        if (!kernels::launch_hc_init_streams(d_cur_, d_streams_, n_tokens, D, stream_)) {
            prof_end();
            err = "launch_hc_init_streams failed";
            return false;
        }
        if (!layers_.empty()) {
            const TrunkLayer& L0 = layers_[0];
            const bool ok = (L0.spec.ffn == loader::FfnType::Moe)
                ? kernels::launch_hc_read_rmsnorm_pair(
                      d_streams_, L0.attn_read_w, L0.attn_norm, d_cur_,
                      L0.moe.shortcut_read_w, L0.moe.shortcut_pre_norm, d_shortcut_,
                      n_tokens, D, rms_eps, stream_)
                : kernels::launch_hc_read_rmsnorm(
                      d_streams_, L0.attn_read_w, L0.attn_norm, d_cur_,
                      n_tokens, D, rms_eps, stream_);
            if (!ok) {
                prof_end();
                err = "layer 0 HC read failed";
                return false;
            }
        }
        prof_end();
        start_il = 0;
    } else {
        const size_t prev_mqa = mqa_layer_indices_[seg_idx - 1];
        const bool joined = routed_moe_on_aux(layers_[prev_mqa], n_tokens);  // launch_mqa_moe_layer
        if (!run_trunk_layer_post_mixer(prev_mqa, n_tokens, err, joined, nullptr, false,
                                        joined ? PostMixerPart::kAfterJoin : PostMixerPart::kAll)) {
            return false;
        }
        start_il = prev_mqa + 1;
    }

    const size_t end_il = (seg_idx < mqa_layer_indices_.size())
        ? mqa_layer_indices_[seg_idx]
        : layers_.size();

    if (record_gdp_steps &&
        (n_tokens > kMaxVerifyTokens || !d_step_conv_ || !d_step_ssm_ ||
         (n_tokens > 2 && (!d_step_mixed_ || !d_step_alpha_ || !d_step_beta_)))) {
        err = "record_gdp_steps invalid n_tokens or unallocated rollback buffers";
        return false;
    }
    for (size_t il = start_il; il < end_il; ++il) {
        const TrunkLayer& L = layers_[il];
        const bool parallel_moe = routed_moe_on_aux(L, n_tokens);
        const bool gdp_aux = aux_stream_enabled() && !parallel_moe && n_tokens >= 1 &&
                             n_tokens <= kMaxVerifyTokens;

        AuxJoinGuard aux_guard{stream_, aux_stream_, ev_join_, false, false};
        if (parallel_moe) {
            // NemoChonk routed MoE reads pre-mixer d_shortcut_ (independent of GDP).
            // Overlap it on aux_stream_ with GDP + AllReduce + HC + shared expert on stream_; the
            // post-mixer part launches its last steps and the join.
            if (hipEventRecord(ev_fork_, stream_) != hipSuccess ||
                hipStreamWaitEvent(aux_stream_, ev_fork_, 0) != hipSuccess) {
                err = "GDP+MoE aux-stream fork failed";
                return false;
            }
            aux_guard.active = true;
            if (!launch_moe_routed_branch(L.moe, d_shortcut_, n_tokens, L.moe_slot, true, err,
                                          tp_size_ == 1u)) {
                return false;
            }
        }

        prof_begin(PROF_GDP_DENSE);
        const strix_weights gdp_ws[4] = {L.gdp.q_proj, L.gdp.k_proj, L.gdp.v_proj, L.gdp.o_gate_proj};
        float* const gdp_outs[4] = {d_q_, d_k_, d_v_, d_gate_};
        const int gdp_dims[4] = {q_dim, k_dim, v_dim, g_dim};
        bool gdp_grouped = false;
        if (!launch_dense_group(gdp_ws, gdp_outs, gdp_dims, 4, d_cur_, D, n_tokens, gdp_grouped, err)) {
            prof_end();
            return false;
        }
        if (gdp_grouped) {
            // q/k/v/o_gate already ran as one grouped launch on stream_.
            if (!kernels::launch_f16_linear_dual(L.gdp.decay_beta_f16, d_cur_, d_alpha_, d_beta_,
                                                 n_tokens, D, H_gdp, H_gdp * P, stream_)) {
                prof_end();
                err = "GDP decay/beta projections failed";
                return false;
            }
        } else if (gdp_aux) {
            if (hipEventRecord(ev_fork_, stream_) != hipSuccess ||
                hipStreamWaitEvent(aux_stream_, ev_fork_, 0) != hipSuccess) {
                prof_end();
                err = "GDP aux-stream fork failed";
                return false;
            }
            aux_guard.active = true;
            // Phase 1: q_proj + k_proj on aux_stream_ || v_proj + decay_beta on stream_.
            // Phase 2: o_gate_proj on aux_stream_ || conv1d_silu + gdp_recurrence on stream_.
            if (!run_dense_exl3(L.gdp.q_proj, d_cur_, d_q_, n_tokens, D, q_dim, err, true, 0.0f, true) ||
                !run_dense_exl3(L.gdp.k_proj, d_cur_, d_k_, n_tokens, D, k_dim, err, true, 0.0f, true)) {
                prof_end();
                return false;
            }
            if (hipEventRecord(ev_q_ready_, aux_stream_) != hipSuccess) {
                prof_end();
                err = "GDP aux-stream q_ready record failed";
                return false;
            }
            if (!run_dense_exl3(L.gdp.o_gate_proj, d_cur_, d_gate_, n_tokens, D, g_dim, err, true, 0.0f, true) ||
                hipEventRecord(ev_join_, aux_stream_) != hipSuccess) {
                prof_end();
                if (err.empty()) err = "GDP aux o_gate_proj failed";
                return false;
            }
            aux_guard.mark_recorded();
            if (!run_dense_exl3(L.gdp.v_proj, d_cur_, d_v_, n_tokens, D, v_dim, err) ||
                !kernels::launch_f16_linear_dual(L.gdp.decay_beta_f16, d_cur_, d_alpha_, d_beta_,
                                                 n_tokens, D, H_gdp, H_gdp * P, stream_)) {
                prof_end();
                if (err.empty()) err = "GDP v/decay_beta projections failed";
                return false;
            }
            if (hipStreamWaitEvent(stream_, ev_q_ready_, 0) != hipSuccess) {
                prof_end();
                err = "GDP aux-stream q_ready wait failed";
                return false;
            }
        } else {
            if (!run_dense_exl3(L.gdp.q_proj, d_cur_, d_q_, n_tokens, D, q_dim, err) ||
                !run_dense_exl3(L.gdp.k_proj, d_cur_, d_k_, n_tokens, D, k_dim, err) ||
                !run_dense_exl3(L.gdp.v_proj, d_cur_, d_v_, n_tokens, D, v_dim, err) ||
                !run_dense_exl3(L.gdp.o_gate_proj, d_cur_, d_gate_, n_tokens, D, g_dim, err)) {
                prof_end();
                return false;
            }
            if (!kernels::launch_f16_linear_dual(L.gdp.decay_beta_f16, d_cur_, d_alpha_, d_beta_,
                                                 n_tokens, D, H_gdp, H_gdp * P, stream_)) {
                prof_end();
                err = "GDP decay/beta projections failed";
                return false;
            }
        }
        prof_end();

        float* step_conv_ptr = record_gdp_steps
            ? (d_step_conv_ + static_cast<size_t>(L.gdp_slot) * conv_step_stride)
            : nullptr;
        float* step_ssm_ptr = record_gdp_steps
            ? (d_step_ssm_ + static_cast<size_t>(L.gdp_slot) * ssm_step_stride)
            : nullptr;
        float* step_mixed_ptr = (record_gdp_steps && n_tokens > 2)
            ? (d_step_mixed_ + static_cast<size_t>(L.gdp_slot) * mixed_step_stride)
            : nullptr;
        float* step_alpha_ptr = (record_gdp_steps && n_tokens > 2)
            ? (d_step_alpha_ + static_cast<size_t>(L.gdp_slot) * alpha_step_stride)
            : nullptr;
        float* step_beta_ptr = (record_gdp_steps && n_tokens > 2)
            ? (d_step_beta_ + static_cast<size_t>(L.gdp_slot) * beta_step_stride)
            : nullptr;
        prof_begin(PROF_GDP_REC);
        const bool indirect_gdp = (session == nullptr);
        float* conv_direct = indirect_gdp ? nullptr : session->gdp_conv_state[L.gdp_slot];
        float* ssm_direct = indirect_gdp ? nullptr : session->gdp_ssm_state[L.gdp_slot];
        float* const* blob_base = indirect_gdp ? d_active_gdp_blob_ : nullptr;
        const size_t conv_off =
            indirect_gdp ? (static_cast<size_t>(L.gdp_slot) * gdp_conv_stride_floats_) : 0u;
        const size_t ssm_off =
            indirect_gdp ? (gdp_ssm_base_floats_ + static_cast<size_t>(L.gdp_slot) * gdp_ssm_stride_floats_) : 0u;
        if (!kernels::launch_gdp_conv1d_silu(
                d_q_, d_k_, d_v_, L.gdp.conv1d_w,
                conv_direct, d_gdp_mixed_,
                n_tokens, q_dim, k_dim, v_dim, static_cast<int>(cfg_.conv_kernel_size),
                true, stream_, step_conv_ptr, step_mixed_ptr, blob_base, conv_off) ||
            !kernels::launch_gdp_recurrence(
                d_gdp_mixed_, d_alpha_, d_beta_, L.gdp.ssm_a, L.gdp.dt_bias,
                ssm_direct, d_gdp_out_,
                n_tokens, H_gdp, d_state, v_hd, P, decay_min,
                true, stream_, step_ssm_ptr,
                record_gdp_steps ? nullptr : &gdp_chunk_scratch_,
                record_gdp_steps, step_alpha_ptr, step_beta_ptr, blob_base, ssm_off)) {
            prof_end();
            err = "GDP conv/recurrence failed at layer " + std::to_string(il);
            return false;
        }
        if (gdp_aux && !gdp_grouped) {
            if (hipStreamWaitEvent(stream_, ev_join_, 0) != hipSuccess) {
                prof_end();
                err = "GDP aux-stream o_gate join failed";
                return false;
            }
            aux_guard.disarm();
        }
        // gate_rmsnorm is folded into the o_proj input stage when that path is ready
        // (bit-identical); otherwise it runs here, as before.
        const bool o_try_fused = v_hd == 64 && H_gdp * v_hd == g_dim &&
                                 prologue_ready(L.gdp.o_proj, n_tokens, g_dim, D, false);
        if (!o_try_fused && !kernels::launch_gdp_gate_rmsnorm(
                                d_gdp_out_, d_gate_, L.gdp.o_norm,
                                n_tokens, H_gdp, v_hd, rms_eps, stream_)) {
            prof_end();
            err = "GDP gate_rmsnorm failed at layer " + std::to_string(il);
            return false;
        }
        prof_end();

        prof_begin(PROF_GDP_DENSE);
        bool o_fused = false;
        if (o_try_fused) {
            DensePrologue gate_pro{};
            gate_pro.kind = strix_trellis::FusedInputPrologue::kGateRmsNorm64;
            gate_pro.gate = d_gate_;
            gate_pro.norm = L.gdp.o_norm;
            gate_pro.eps = rms_eps;
            if (!run_dense_prologue(L.gdp.o_proj, d_gdp_out_, d_upd_, n_tokens, g_dim, D, gate_pro,
                                    false, o_fused, err)) {
                prof_end();
                return false;
            }
            if (!o_fused && !kernels::launch_gdp_gate_rmsnorm(
                                d_gdp_out_, d_gate_, L.gdp.o_norm,
                                n_tokens, H_gdp, v_hd, rms_eps, stream_)) {
                prof_end();
                err = "GDP gate_rmsnorm failed at layer " + std::to_string(il);
                return false;
            }
        }
        if (!o_fused && !run_dense_exl3(L.gdp.o_proj, d_gdp_out_, d_upd_, n_tokens, g_dim, D, err)) {
            prof_end();
            return false;
        }
        prof_end();

        bool aux_joined = false;
        bool post_ok = false;
        // With the routed experts on aux_stream_ (parallel_moe) that stream keeps running across this
        // AllReduce, HC write/read and the shared expert (late join). Without aux_stream_
        // (serial/profile) TP=2 reduces d_upd_ and d_latent_out_ together instead.
        if (tp_size_ > 1u && L.spec.ffn == loader::FfnType::Moe && !parallel_moe) {
            if (!launch_moe_routed_branch(L.moe, d_shortcut_, n_tokens, L.moe_slot, false, err,
                                          false)) {
                return false;
            }
            const size_t latent = static_cast<size_t>(cfg_.moe_expert_latent_dim);
            if (!all_reduce_pair_checked(d_upd_, static_cast<size_t>(n_tokens) * D,
                                         d_latent_out_, static_cast<size_t>(n_tokens) * latent,
                                         "trunk_gdp_moe_pair", err)) {
                return false;
            }
            post_ok = run_trunk_layer_post_mixer(il, n_tokens, err, false, nullptr, true);
        } else {
            if (!all_reduce_pair_checked(d_upd_, static_cast<size_t>(n_tokens) * D,
                                         nullptr, 0u, "trunk_gdp_o_proj", err)) {
                return false;
            }
            post_ok = run_trunk_layer_post_mixer(il, n_tokens, err, parallel_moe, &aux_joined);
        }
        if (aux_joined) aux_guard.disarm();
        if (!post_ok) return false;
    }

    if (seg_idx == mqa_layer_indices_.size()) {
        float* last_h_dst = (session != nullptr) ? session->d_last_hidden : d_active_last_hidden_;
        if (hipMemcpyAsync(last_h_dst,
                           d_cur_ + static_cast<size_t>(n_tokens - 1) * D,
                           static_cast<size_t>(D) * sizeof(float),
                           hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
            err = "failed to save d_last_hidden";
            return false;
        }
        if (d_hidden_out != nullptr) {
            if (hipMemcpyAsync(d_hidden_out, d_cur_,
                               static_cast<size_t>(n_tokens) * D * sizeof(float),
                               hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
                err = "failed to copy d_hidden_out";
                return false;
            }
        }
        if (compute_logits && d_logits_out != nullptr) {
            prof_begin(PROF_LM_HEAD);
            const int n_out = all_logits ? n_tokens : 1;
            const float* h_src = all_logits
                ? d_cur_
                : (d_cur_ + static_cast<size_t>(n_tokens - 1) * D);
            const bool allow_lm_plan = (session == nullptr) || (d_logits_out != session->d_last_logits);
            const bool ok = run_dense_exl3(lm_head_, h_src, d_logits_out,
                                           n_out, D, static_cast<int>(local_vocab_), err,
                                           allow_lm_plan);
            prof_end();
            if (!ok) return false;
        }
    }
    return true;
}

bool NemoChonkEngine::ensure_decode_plans(int n_tokens, bool all_logits, std::string& err) {
    if (n_tokens < 1 || n_tokens > kMaxVerifyTokens) {
        err = "ensure_decode_plans n_tokens out of range";
        return false;
    }
    const int D = static_cast<int>(cfg_.hidden_size);
    const int H_gdp = static_cast<int>(local_gdp_heads_);
    const int P = static_cast<int>(cfg_.num_householder);
    const int d_state = static_cast<int>(cfg_.qk_head_dim);
    const int v_hd = static_cast<int>(cfg_.v_head_dim);
    const int q_dim = H_gdp * d_state;
    const int k_dim = H_gdp * P * d_state;
    const int v_dim = H_gdp * P * v_hd;
    const int g_dim = H_gdp * v_hd;
    const int q_mqa = static_cast<int>(local_mqa_heads_) * static_cast<int>(cfg_.head_dim);
    const int kv_mqa = static_cast<int>(cfg_.num_key_value_heads) * static_cast<int>(cfg_.head_dim);
    const int n_ff = static_cast<int>(local_n_ff_);
    const int latent = static_cast<int>(cfg_.moe_expert_latent_dim);
    const int routed_up_in = static_cast<int>(local_routed_up_in_);
    const float* routed_up_src = (tp_size_ > 1u) ? d_latent_shard_ : d_latent_out_;
    const int moe_h = static_cast<int>(local_moe_h_);
    const int vocab = static_cast<int>(local_vocab_);
    const int mtp_fc_in = static_cast<int>(local_mtp_fc_in_);

    auto ensure_plan = [&](strix_weights w, const float* d_in, float* d_out,
                           int rows, int in_dim, int out_dim, float beta = 0.0f,
                           bool on_aux = false) -> bool {
        if (!w) return true;
        const bool use_aux = on_aux && aux_stream_enabled();
        const LinearPlanKey key{w, d_in, d_out, rows, beta != 0.0f, use_aux};
        if (linear_plans_.find(key) != linear_plans_.end()) return true;
        strix_matmul_desc desc{};
        strix_matmul_desc_init(&desc);
        desc.weights = w;
        desc.alpha = 1.0f;
        desc.beta = beta;
        desc.input.data = const_cast<float*>(d_in);
        desc.input.buffer_bytes = static_cast<uint64_t>(rows) * in_dim * sizeof(float);
        desc.input.rank = 2;
        desc.input.shape[0] = static_cast<uint64_t>(rows);
        desc.input.shape[1] = static_cast<uint64_t>(in_dim);
        desc.input.strides[0] = static_cast<uint64_t>(in_dim);
        desc.input.strides[1] = 1;
        desc.output.data = d_out;
        desc.output.buffer_bytes = static_cast<uint64_t>(rows) * out_dim * sizeof(float);
        desc.output.rank = 2;
        desc.output.shape[0] = static_cast<uint64_t>(rows);
        desc.output.shape[1] = static_cast<uint64_t>(out_dim);
        desc.output.strides[0] = static_cast<uint64_t>(out_dim);
        desc.output.strides[1] = 1;
        uint64_t need_ws = 0;
        strix_status rc = strix_matmul_workspace_bytes(strix_ctx_, &desc, &need_ws);
        if (rc != STRIX_SUCCESS) {
            err = std::string("strix_matmul_workspace_bytes failed: ") + strix_status_string(rc);
            return false;
        }
        if (use_aux) {
            if (need_ws > strix_ws_aux_bytes_) {
                err = "aux strix workspace insufficient in ensure_decode_plans";
                return false;
            }
            desc.workspace = d_strix_ws_aux_;
            desc.workspace_bytes = strix_ws_aux_bytes_;
        } else {
            if (!ensure_strix_ws(static_cast<size_t>(need_ws), err)) return false;
            desc.workspace = d_strix_ws_;
            desc.workspace_bytes = strix_ws_bytes_;
        }
        strix_stream st{};
        st.struct_size = sizeof(st);
        st.abi_version = STRIX_TRELLIS_ABI_VERSION;
        st.hip_stream = static_cast<void*>(use_aux ? aux_stream_ : stream_);
        strix_linear_plan plan = nullptr;
        rc = strix_linear_plan_create(strix_ctx_, &desc, &st, STRIX_OPERATION_GEMV, &plan);
        if (rc != STRIX_SUCCESS) {
            err = std::string("strix_linear_plan_create failed: ") + strix_status_string(rc);
            return false;
        }
        linear_plans_.emplace(key, plan);
        return true;
    };

    const bool aux_ok = aux_stream_enabled();
    for (const auto& L : layers_) {
        const bool routed_on_aux = routed_moe_on_aux(L, n_tokens);
        const bool gdp_aux = aux_ok && L.spec.mixer == loader::MixerType::Gdp && !routed_on_aux;
        if (L.spec.mixer == loader::MixerType::Gdp) {
            if (!ensure_plan(L.gdp.q_proj, d_cur_, d_q_, n_tokens, D, q_dim, 0.0f, gdp_aux) ||
                !ensure_plan(L.gdp.k_proj, d_cur_, d_k_, n_tokens, D, k_dim, 0.0f, gdp_aux) ||
                !ensure_plan(L.gdp.v_proj, d_cur_, d_v_, n_tokens, D, v_dim) ||
                !ensure_plan(L.gdp.o_gate_proj, d_cur_, d_gate_, n_tokens, D, g_dim, 0.0f, gdp_aux) ||
                !ensure_plan(L.gdp.o_proj, d_gdp_out_, d_upd_, n_tokens, g_dim, D)) {
                return false;
            }
        } else {
            if (!ensure_plan(L.mqa.q_proj, d_cur_, d_mqa_q_, n_tokens, D, q_mqa) ||
                !ensure_plan(L.mqa.k_proj, d_cur_, d_mqa_k_, n_tokens, D, kv_mqa) ||
                !ensure_plan(L.mqa.v_proj, d_cur_, d_mqa_v_, n_tokens, D, kv_mqa) ||
                !ensure_plan(L.mqa.o_proj, d_mqa_out_, d_upd_, n_tokens, q_mqa, D) ||
                !ensure_plan(L.mqa.idx_wq_b, d_tmp_d_, d_idx_q_, n_tokens, D, static_cast<int>(cfg_.dsa_n_heads * cfg_.dsa_head_dim))) {
                return false;
            }
        }
        if (L.spec.ffn == loader::FfnType::Dense) {
            if (!ensure_plan(L.dense_w1, d_cur_, d_ffn_mid_, n_tokens, D, n_ff) ||
                !ensure_plan(L.dense_w2, d_ffn_mid_, d_upd_, n_tokens, n_ff, D)) {
                return false;
            }
        } else if (L.spec.ffn == loader::FfnType::Moe) {
            // Without the aux stream: TP>1 GDP layers have the routed branch ready before the shared
            // expert (routed_ready), everything else goes through run_moe_block.
            const bool routed_ready =
                !routed_on_aux && tp_size_ > 1u && L.spec.mixer == loader::MixerType::Gdp;
            const float shared_w2_beta = (routed_on_aux || routed_ready) ? 0.0f : 1.0f;
            if (!ensure_plan(L.moe.routed_down, d_shortcut_, d_latent_in_, n_tokens, D, latent, 0.0f,
                             routed_on_aux) ||
                !ensure_plan(L.moe.routed_up, routed_up_src, routed_on_aux ? d_routed_up_ : d_upd_, n_tokens,
                             routed_up_in, D, routed_ready ? 1.0f : 0.0f, routed_on_aux) ||
                !ensure_plan(L.moe.shared_w1, d_cur_, d_ffn_mid_, n_tokens, D, moe_h) ||
                !ensure_plan(L.moe.shared_w2, d_ffn_mid_, d_upd_, n_tokens, moe_h, D, shared_w2_beta)) {
                return false;
            }
        }
    }
    if (use_prologue_fusion_ && n_tokens <= 4) {
        const bool gate_fusable = v_hd == 64 && H_gdp * v_hd == g_dim;
        for (const auto& L : layers_) {
            if (gate_fusable && L.spec.mixer == loader::MixerType::Gdp &&
                !ensure_prologue_counters(L.gdp.o_proj, n_tokens, err)) {
                return false;
            }
            const bool shared_beta0 =
                aux_ok || (tp_size_ > 1u && L.spec.mixer == loader::MixerType::Gdp);
            if (shared_beta0 && L.spec.ffn == loader::FfnType::Moe &&
                !ensure_prologue_counters(L.moe.shared_w2, n_tokens, err)) {
                return false;
            }
        }
    }
    const int n_out = all_logits ? n_tokens : 1;
    const float* h_src = all_logits ? d_cur_ : (d_cur_ + static_cast<size_t>(n_tokens - 1) * D);
    if (!ensure_plan(lm_head_, h_src, d_logits_, n_out, D, vocab)) {
        return false;
    }
    if (n_tokens == 1 && mtp_.present) {
        if (!ensure_plan(mtp_.fc, d_mtp_concat_, d_mtp_x_, 1, mtp_fc_in, D) ||
            !ensure_plan(mtp_.mqa.q_proj, d_cur_, d_mqa_q_, 1, D, q_mqa, 0.0f, aux_ok) ||
            !ensure_plan(mtp_.mqa.k_proj, d_cur_, d_mqa_k_, 1, D, kv_mqa) ||
            !ensure_plan(mtp_.mqa.v_proj, d_cur_, d_mqa_v_, 1, D, kv_mqa) ||
            !ensure_plan(mtp_.mqa.o_proj, d_mqa_out_, d_upd_, 1, q_mqa, D) ||
            !ensure_plan(mtp_.mqa.idx_wq_b, d_tmp_d_, d_idx_q_, 1, D,
                         static_cast<int>(cfg_.dsa_n_heads * cfg_.dsa_head_dim))) {
            return false;
        }
        if (mtp_.is_moe) {
            const float* mtp_routed_in = mtp_.moe_on_ffn_input ? d_cur_ : d_shortcut_;
            if (!ensure_plan(mtp_.moe.routed_down, mtp_routed_in, d_latent_in_, 1, D, latent) ||
                !ensure_plan(mtp_.moe.routed_up, routed_up_src, d_upd_, 1, routed_up_in, D, aux_ok ? 1.0f : 0.0f) ||
                !ensure_plan(mtp_.moe.shared_w1, d_cur_, d_ffn_mid_, 1, D, moe_h, 0.0f, aux_ok) ||
                !ensure_plan(mtp_.moe.shared_w2, d_ffn_mid_, d_upd_, 1, moe_h, D, aux_ok ? 0.0f : 1.0f, aux_ok)) {
                return false;
            }
            if (use_prologue_fusion_ && aux_ok &&
                !ensure_prologue_counters(mtp_.moe.shared_w2, 1, err)) {
                return false;
            }
        } else {
            if (!ensure_plan(mtp_.dense_w1, d_cur_, d_ffn_mid_, 1, D, n_ff) ||
                !ensure_plan(mtp_.dense_w2, d_ffn_mid_, d_upd_, 1, n_ff, D)) {
                return false;
            }
        }
        if (!q1s_head_.ready()) {
            if (!ensure_plan(lm_head_, d_mtp_h_a_, d_logits_, 1, D, vocab) ||
                !ensure_plan(lm_head_, d_mtp_h_b_, d_logits_, 1, D, vocab)) {
                return false;
            }
        }
    } else if (n_tokens >= 2 && mtp_.present &&
               n_tokens <= static_cast<int>(
                   std::min<uint32_t>(mtp_drafts_, static_cast<uint32_t>(kMaxVerifyTokens - 1)))) {
        if (!ensure_plan(mtp_.fc, d_mtp_concat_, d_mtp_x_, n_tokens, mtp_fc_in, D) ||
            !ensure_plan(mtp_.mqa.k_proj, d_cur_, d_mqa_k_, n_tokens, D, kv_mqa) ||
            !ensure_plan(mtp_.mqa.v_proj, d_cur_, d_mqa_v_, n_tokens, D, kv_mqa)) {
            return false;
        }
    }
    return true;
}

bool NemoChonkEngine::ensure_trunk_graphs(
    int n_tokens,
    bool all_logits,
    bool record_gdp_steps,
    std::string& err) {
    if (n_tokens < 1 || n_tokens > kMaxVerifyTokens) {
        err = "ensure_trunk_graphs n_tokens out of range";
        return false;
    }
    SessionGraphSet& gs = trunk_graphs_[n_tokens - 1];
    if (gs.ready) return true;

    if (!ensure_decode_plans(n_tokens, all_logits, err)) {
        return false;
    }

    auto cleanup_segs = [&]() {
        for (auto& ex : gs.segs) {
            if (ex) (void)hipGraphExecDestroy(ex);
            ex = nullptr;
        }
        gs.segs.clear();
    };
    cleanup_segs();
    const size_t n_segs = mqa_layer_indices_.size() + 1u;
    gs.segs.assign(n_segs, nullptr);
    float* d_hidden_out = (all_logits && record_gdp_steps) ? d_chunk_h_ : nullptr;
    struct SegsCleanupGuard {
        decltype(cleanup_segs)& fn;
        bool active = true;
        ~SegsCleanupGuard() noexcept {
            if (active) fn();
        }
    } segs_guard{cleanup_segs, true};
    for (size_t s = 0; s < n_segs; ++s) {
        if (hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal) != hipSuccess) {
            err = "hipStreamBeginCapture failed for trunk segment " + std::to_string(s);
            return false;
        }
        CaptureGuard cg{stream_, &capturing_graph_, &engine_poisoned_, true};
        capturing_graph_ = true;
        const bool ok = run_trunk_segment(
            nullptr, s, n_tokens, true, all_logits, record_gdp_steps, d_logits_, d_hidden_out, err);
        capturing_graph_ = false;
        cg.active = false;
        hipGraph_t graph = nullptr;
        const hipError_t end_rc = hipStreamEndCapture(stream_, &graph);
        if (!ok || end_rc != hipSuccess || !graph) {
            if (graph) (void)hipGraphDestroy(graph);
            if (end_rc != hipSuccess || !graph) {
                engine_poisoned_ = true;
            }
            if (ok) {
                err = std::string("hipStreamEndCapture failed for trunk segment ") +
                      std::to_string(s) + ": " + hipGetErrorString(end_rc);
            }
            return false;
        }
        hipGraphExec_t exec = nullptr;
        const hipError_t inst_rc = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        (void)hipGraphDestroy(graph);
        if (inst_rc != hipSuccess) {
            err = std::string("hipGraphInstantiate failed for trunk segment ") +
                  std::to_string(s) + ": " + hipGetErrorString(inst_rc);
            return false;
        }
        gs.segs[s] = exec;
    }
    segs_guard.active = false;
    gs.ready = true;
    return true;
}

bool NemoChonkEngine::bind_graph_session(const NemoChonkSession& session, std::string& err) {
    if (n_gdp_ == 0u) return true;
    if (session.d_gdp_blob == nullptr) {
        err = "cannot bind shared HIP graph to session with null GDP state blob";
        return false;
    }
    if (active_gdp_blob_ptr_ == session.d_gdp_blob) return true;
    if (!kernels::launch_set_ptr(d_active_gdp_blob_, session.d_gdp_blob, stream_)) {
        active_gdp_blob_ptr_ = nullptr;
        err = "launch_set_ptr failed binding session GDP state blob";
        return false;
    }
    active_gdp_blob_ptr_ = session.d_gdp_blob;
    return true;
}

bool NemoChonkEngine::warmup_graphs_if_needed(std::string& err) {
    if (!use_graphs_) return true;
    const size_t ar_elem_bytes = rdma_wire_bf16_ ? sizeof(uint16_t) : sizeof(float);
    const size_t max_single_ar =
        std::max<size_t>(cfg_.hidden_size, cfg_.moe_expert_latent_dim);
    auto trunk_comm_ok = [&](int r) -> bool {
        if (tp_size_ <= 1u) return true;
        if (!comm_->supports_graph_capture()) return false;
        const size_t max_elems =
            static_cast<size_t>(r) *
            (aux_stream_enabled()
                 ? max_single_ar
                 : (static_cast<size_t>(cfg_.hidden_size) +
                    static_cast<size_t>(cfg_.moe_expert_latent_dim)));
        return max_elems <= comm_->graph_max_bytes() / ar_elem_bytes;
    };
    if (trunk_comm_ok(1) && !ensure_trunk_graphs(1, false, false, err)) {
        return false;
    }
    if (mtp_.present) {
        const int max_r = static_cast<int>(
            std::min<uint32_t>(mtp_drafts_, static_cast<uint32_t>(kMaxVerifyTokens - 1)) + 1u);
        for (int r = 2; r <= max_r; ++r) {
            if (trunk_comm_ok(r) && !ensure_trunk_graphs(r, true, true, err)) {
                return false;
            }
        }
        const size_t mtp_ar_bytes = max_single_ar * ar_elem_bytes;
        const bool mtp_comm_ok =
            (tp_size_ <= 1u) ||
            (comm_->supports_graph_capture() && mtp_ar_bytes <= comm_->graph_max_bytes());
        if (mtp_comm_ok) {
            if (!ensure_mtp_front_graph(0, err) ||
                !ensure_mtp_front_graph(1, err) ||
                !ensure_mtp_front_graph(2, err) ||
                !ensure_mtp_tail_graph(0, err) ||
                !ensure_mtp_tail_graph(1, err)) {
                return false;
            }
        }
    }
    return true;
}

bool NemoChonkEngine::forward_trunk_decode(
    NemoChonkSession& session,
    const uint32_t* host_tokens,
    int n_tokens,
    bool all_logits,
    bool record_gdp_steps,
    float* d_logits_out,
    float* d_hidden_out,
    std::string& err) {
    const int pos0 = static_cast<int>(session.pos);
    const size_t ar_elem_bytes = rdma_wire_bf16_ ? sizeof(uint16_t) : sizeof(float);
    const size_t max_single_ar =
        std::max<size_t>(cfg_.hidden_size, cfg_.moe_expert_latent_dim);
    const size_t max_graph_ar_elems =
        static_cast<size_t>(n_tokens) *
        (aux_stream_enabled()
             ? max_single_ar
             : (static_cast<size_t>(cfg_.hidden_size) +
                static_cast<size_t>(cfg_.moe_expert_latent_dim)));
    const bool comm_graph_ok =
        (tp_size_ <= 1u) ||
        (comm_->supports_graph_capture() &&
         max_graph_ar_elems <= comm_->graph_max_bytes() / ar_elem_bytes);
    const bool graph_compat =
        use_graphs_ && comm_graph_ok && n_tokens >= 1 && n_tokens <= kMaxVerifyTokens &&
        d_logits_out == d_logits_ &&
        ((n_tokens == 1 && !all_logits && !record_gdp_steps && d_hidden_out == nullptr) ||
         (n_tokens >= 2 && all_logits && record_gdp_steps && d_hidden_out == d_chunk_h_));

    if (hipMemcpyAsync(d_tokens_, host_tokens, static_cast<size_t>(n_tokens) * sizeof(uint32_t),
                       hipMemcpyHostToDevice, stream_) != hipSuccess) {
        err = "decode token H2D copy failed";
        return false;
    }
    if (graph_compat) {
        if (!ensure_trunk_graphs(n_tokens, all_logits, record_gdp_steps, err) ||
            !bind_graph_session(session, err)) {
            return false;
        }
    }

    const size_t n_segs = mqa_layer_indices_.size() + 1u;
    for (size_t s = 0; s < n_segs; ++s) {
        if (graph_compat) {
            const hipError_t lrc = hipGraphLaunch(trunk_graphs_[n_tokens - 1].segs[s], stream_);
            if (lrc != hipSuccess) {
                err = std::string("hipGraphLaunch failed for trunk segment ") +
                      std::to_string(s) + ": " + hipGetErrorString(lrc);
                return false;
            }
        } else {
            if (!run_trunk_segment(&session, s, n_tokens, true, all_logits, record_gdp_steps,
                                   d_logits_out, d_hidden_out, err)) {
                return false;
            }
        }
        if (s < mqa_layer_indices_.size()) {
            const size_t il = mqa_layer_indices_[s];
            const TrunkLayer& Lm = layers_[il];
            const bool ok = routed_moe_on_aux(Lm, n_tokens)
                ? launch_mqa_moe_layer(session, il, pos0, n_tokens, err)
                : run_mqa_block(Lm.mqa, d_cur_, session.mqa_cache[Lm.mqa_slot], d_upd_, pos0, n_tokens,
                                static_cast<int>(cfg_.dsa_topk), false, err);
            if (!ok) return false;
        }
    }
    if (graph_compat) {
        if (hipMemcpyAsync(session.d_last_hidden, d_active_last_hidden_,
                           static_cast<size_t>(cfg_.hidden_size) * sizeof(float),
                           hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
            err = "failed to copy d_active_last_hidden_ to session";
            return false;
        }
    }
    session.pos += static_cast<uint32_t>(n_tokens);
    return true;
}

bool NemoChonkEngine::launch_mqa_moe_layer(NemoChonkSession& session, size_t il, int pos0,
                                           int n_tokens, std::string& err) {
    const TrunkLayer& L = layers_[il];
    const MqaCacheBuf& cache = session.mqa_cache[L.mqa_slot];
    const int top_k = static_cast<int>(cfg_.dsa_topk);
    // Nothing writes d_shortcut_, the input of the routed branch, before the end of this layer.
    if (hipEventRecord(ev_fork_, stream_) != hipSuccess ||
        hipStreamWaitEvent(aux_stream_, ev_fork_, 0) != hipSuccess) {
        err = "MQA+MoE aux-stream fork failed";
        return false;
    }
    AuxJoinGuard aux_guard{stream_, aux_stream_, ev_join_, true, false};
    AuxJoinGuard index_guard{stream_, index_stream_, ev_index_join_, false, false};
    // Rows with more than top_k positions behind them need scores and a selection, a chain about as
    // long as q/k/v that the attention waits for: it runs next to q/k/v, and the experts, which fill
    // all wave slots, start behind it. (An EXL3 query projection shares its workspace with q/k/v.)
    const bool index_split = index_stream_ != nullptr && pos0 + n_tokens > top_k && !L.mqa.idx_wq_b;
    if (index_split) {
        if (hipStreamWaitEvent(index_stream_, ev_fork_, 0) != hipSuccess) {
            err = "MQA index-stream fork failed";
            return false;
        }
        index_guard.active = true;
        if (!launch_mqa_index(L.mqa, d_cur_, cache, pos0, n_tokens, top_k, false, index_stream_, err)) {
            return false;
        }
        if (hipEventRecord(ev_index_join_, index_stream_) != hipSuccess) {
            err = "MQA index-stream join record failed";
            return false;
        }
        index_guard.mark_recorded();
    }
    if (!launch_moe_routed_branch(L.moe, d_shortcut_, n_tokens, L.moe_slot, true, err, tp_size_ == 1u,
                                  index_split ? ev_index_join_ : nullptr) ||
        !run_mqa_block(L.mqa, d_cur_, cache, d_upd_, pos0, n_tokens, top_k, false, err, false,
                       index_split)) {
        return false;
    }
    index_guard.disarm();
    bool aux_joined = false;
    const bool ok = run_trunk_layer_post_mixer(il, n_tokens, err, true, &aux_joined, false,
                                               PostMixerPart::kUntilJoin);
    if (aux_joined) aux_guard.disarm();
    return ok;
}

// Rows with pos0 + t + 1 <= top_k attend to all causal keys densely; only the rows behind them
// need the indexer's scores and its selection.
static int mqa_dense_rows(int pos0, int n_tokens, int top_k) {
    return (pos0 + n_tokens > top_k) ? std::max(0, std::min(n_tokens, top_k - pos0)) : n_tokens;
}

bool NemoChonkEngine::launch_mqa_index(const MqaLayerWeights& w, const float* d_x,
                                       const MqaCacheBuf& cache, int pos0, int n_tokens, int top_k,
                                       bool cache_only, hipStream_t s, std::string& err) {
    const int D = static_cast<int>(cfg_.hidden_size);
    const int idx_h = static_cast<int>(cfg_.dsa_n_heads);
    const int idx_d = static_cast<int>(cfg_.dsa_head_dim);
    const float dsa_eps = static_cast<float>(cfg_.dsa_norm_eps);
    if (!kernels::launch_f16_linear(w.idx_wk_f16, d_x, d_idx_k_, n_tokens, D, idx_d, false, s) ||
        !kernels::launch_layernorm(d_idx_k_, w.idx_k_norm_w, w.idx_k_norm_b, d_idx_k_,
                                   n_tokens, idx_d, dsa_eps, s)) {
        err = "indexer_wk / k_norm failed";
        return false;
    }
    const bool appended =
        kv_fp8_ ? kernels::launch_idx_cache_append_fp8(d_idx_k_, cache.idx_fp8, pos0, n_tokens, idx_d, s)
                : kernels::launch_idx_cache_append_fp16(d_idx_k_, cache.idx_fp16, pos0, n_tokens, idx_d, s);
    if (!appended) {
        err = "indexer cache append failed";
        return false;
    }
    const int dense_n = mqa_dense_rows(pos0, n_tokens, top_k);
    const int sparse_n = n_tokens - dense_n;
    if (cache_only || sparse_n <= 0) return true;

    const int stride = pos0 + n_tokens;
    const float* sx = d_x + static_cast<size_t>(dense_n) * D;
    if (!kernels::launch_layernorm(sx, w.idx_q_in_norm_w, w.idx_q_in_norm_b, d_tmp_d_,
                                   sparse_n, D, dsa_eps, s)) {
        err = "DSA indexer Q layernorm failed";
        return false;
    }
    if (!run_idx_q_proj(w, sparse_n, s, err)) return false;
    if (!kernels::launch_f16_linear(w.idx_wproj_f16, sx, d_idx_w_, sparse_n, D, idx_h, false, s)) {
        err = "DSA indexer weight projection failed";
        return false;
    }
    if (static_cast<size_t>(stride) > idx_scores_cap_floats_ &&
        !ensure_idx_scores_cap(static_cast<size_t>(stride), err)) {
        return false;
    }
    // As many rows as the score buffer holds, in whole row groups of the scoring kernels (32 rows).
    int rows_per_step = std::max(1, static_cast<int>(idx_scores_cap_floats_ / static_cast<size_t>(stride)));
    if (rows_per_step >= 32) rows_per_step = std::min(kMaxIndexRows, rows_per_step & ~31);
    for (int r0 = 0; r0 < sparse_n; r0 += rows_per_step) {
        const int rc = std::min(rows_per_step, sparse_n - r0);
        const float* rq = d_idx_q_ + static_cast<size_t>(r0) * idx_h * idx_d;
        const float* rw = d_idx_w_ + static_cast<size_t>(r0) * idx_h;
        int32_t* ridx = d_topk_idx_ + static_cast<size_t>(r0) * top_k;
        const bool sc_ok = kv_fp8_
            ? kernels::launch_indexer_scores_fp8(rq, rw, cache.idx_fp8, d_idx_scores_,
                                                 pos0 + dense_n + r0, rc, idx_h, idx_d, stride, s, true)
            : kernels::launch_indexer_scores(rq, rw, cache.idx_fp16, d_idx_scores_,
                                             pos0 + dense_n + r0, rc, idx_h, idx_d, stride, s, true);
        if (!sc_ok || !kernels::launch_indexer_select(d_idx_scores_, ridx, pos0 + dense_n + r0, rc,
                                                      top_k, stride, s)) {
            err = "DSA indexer score/select failed";
            return false;
        }
    }
    return true;
}

bool NemoChonkEngine::run_mqa_block(
    const MqaLayerWeights& w,
    const float* d_x,
    const MqaCacheBuf& cache,
    float* d_out,
    int pos0,
    int n_tokens,
    int top_k,
    bool cache_only,
    std::string& err,
    bool skip_all_reduce,
    bool index_launched) {
    const int D = static_cast<int>(cfg_.hidden_size);
    const int n_heads = static_cast<int>(local_mqa_heads_);
    const int head_dim = static_cast<int>(cfg_.head_dim);
    const int q_dim = n_heads * head_dim;
    const int kv_dim = static_cast<int>(cfg_.num_key_value_heads) * head_dim;
    const float mqa_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    const int dense_n = mqa_dense_rows(pos0, n_tokens, top_k);
    const int sparse_n = n_tokens - dense_n;
    prof_begin(PROF_MQA_DENSE);
    const strix_weights qkv_ws[3] = {w.q_proj, w.k_proj, w.v_proj};
    float* const qkv_outs[3] = {d_mqa_q_, d_mqa_k_, d_mqa_v_};
    const int qkv_dims[3] = {q_dim, kv_dim, kv_dim};
    bool q_computed = false;
    if (!cache_only &&
        !launch_dense_group(qkv_ws, qkv_outs, qkv_dims, 3, d_x, D, n_tokens, q_computed, err)) {
        prof_end();
        return false;
    }
    if (q_computed) {
        // All three ran as one grouped launch.
    } else if (!cache_only && n_tokens >= 256) {
        if (!run_dense_exl3_batch(qkv_ws, qkv_outs, qkv_dims, 3, d_x, n_tokens, D, err)) {
            prof_end();
            return false;
        }
        q_computed = true;
    } else if (!run_dense_exl3(w.k_proj, d_x, d_mqa_k_, n_tokens, D, kv_dim, err) ||
               !run_dense_exl3(w.v_proj, d_x, d_mqa_v_, n_tokens, D, kv_dim, err)) {
        prof_end();
        return false;
    }
    prof_end();
    prof_begin(PROF_MQA_IDX_ATTN);
    if (kv_fp8_) {
        if (!kernels::launch_kv_cache_append_fp8(d_mqa_k_, d_mqa_v_, cache.kv_fp8,
                                                 pos0, n_tokens, head_dim, stream_)) {
            prof_end();
            err = "FP8 KV cache append failed";
            return false;
        }
    } else {
        if (!kernels::launch_kv_cache_append_fp16(d_mqa_k_, d_mqa_v_, cache.k_fp16, cache.v_fp16,
                                                  pos0, n_tokens, head_dim, stream_)) {
            prof_end();
            err = "FP16 KV cache append failed";
            return false;
        }
    }
    if (!index_launched &&
        !launch_mqa_index(w, d_x, cache, pos0, n_tokens, top_k, cache_only, stream_, err)) {
        prof_end();
        return false;
    }
    prof_end();
    if (cache_only) return true;

    if (!q_computed) {
        prof_begin(PROF_MQA_DENSE);
        if (!run_dense_exl3(w.q_proj, d_x, d_mqa_q_, n_tokens, D, q_dim, err)) {
            prof_end();
            return false;
        }
        prof_end();
    }

    if (index_launched && hipStreamWaitEvent(stream_, ev_index_join_, 0) != hipSuccess) {
        err = "MQA index-stream join failed";
        return false;
    }

    prof_begin(PROF_MQA_IDX_ATTN);
    bool attn_ok = true;
    if (dense_n > 0) {
        attn_ok = kv_fp8_
            ? kernels::launch_mqa_attention_fp8(
                  d_mqa_q_, cache.kv_fp8, nullptr, d_mqa_out_,
                  pos0, dense_n, n_heads, head_dim, top_k, mqa_scale,
                  stream_, &mqa_split_scratch_, true)
            : kernels::launch_mqa_attention(
                  d_mqa_q_, cache.k_fp16, cache.v_fp16, nullptr, d_mqa_out_,
                  pos0, dense_n, n_heads, head_dim, top_k, mqa_scale,
                  stream_, false, &mqa_split_scratch_, true);
    }
    if (attn_ok && sparse_n > 0) {
        const float* sq = d_mqa_q_ + static_cast<size_t>(dense_n) * q_dim;
        float* so = d_mqa_out_ + static_cast<size_t>(dense_n) * q_dim;
        attn_ok = kv_fp8_
            ? kernels::launch_mqa_attention_fp8(
                  sq, cache.kv_fp8, d_topk_idx_, so,
                  pos0 + dense_n, sparse_n, n_heads, head_dim, top_k, mqa_scale,
                  stream_, &mqa_split_scratch_, true)
            : kernels::launch_mqa_attention(
                  sq, cache.k_fp16, cache.v_fp16, d_topk_idx_, so,
                  pos0 + dense_n, sparse_n, n_heads, head_dim, top_k, mqa_scale,
                  stream_, false, &mqa_split_scratch_, true);
    }
    prof_end();
    if (!attn_ok) {
        err = "MQA attention launch failed";
        return false;
    }
    prof_begin(PROF_MQA_DENSE);
    const bool o_ok = run_dense_exl3(w.o_proj, d_mqa_out_, d_out, n_tokens, q_dim, D, err);
    prof_end();
    if (!o_ok) return false;
    if (skip_all_reduce) return true;
    return all_reduce_pair_checked(d_out, static_cast<size_t>(n_tokens) * D,
                                   nullptr, 0u, "mqa_o_proj", err);
}

bool NemoChonkEngine::launch_moe_routed_branch(
    const MoeLayerWeights& w,
    const float* d_shortcut_in,
    int n_tokens,
    int moe_slot,
    bool on_aux,
    std::string& err,
    bool apply_routed_norm,
    hipEvent_t experts_after) {
    const int D = static_cast<int>(cfg_.hidden_size);
    const int E = static_cast<int>(cfg_.num_routed_experts);
    const int top_k = static_cast<int>(cfg_.num_experts_per_tok);
    const int latent = static_cast<int>(cfg_.moe_expert_latent_dim);
    const float clamp_scale = static_cast<float>(cfg_.squared_relu_tanh_clamp_scale);
    const float routed_scale = static_cast<float>(cfg_.moe_routed_scale);
    const bool bias_on_logits = (cfg_.moe_router_bias_space == "logit");
    const float rms_eps = static_cast<float>(cfg_.rms_norm_eps);
    hipStream_t s = on_aux ? aux_stream_ : stream_;

    if (!on_aux) prof_begin(PROF_MOE_ROUTER_SHARED);
    if (!kernels::launch_f16_linear(w.gate_f16, d_shortcut_in, d_router_logits_,
                                    n_tokens, D, E, false, s) ||
        !kernels::launch_moe_route_topk(d_router_logits_, w.router_biases, d_moe_ids_, d_moe_w_,
                                        n_tokens, E, top_k, bias_on_logits, true,
                                        routed_scale, s)) {
        if (!on_aux) prof_end();
        err = "MoE router launch failed";
        return false;
    }
    if (telemetry_level_ > 0 && d_telem_moe_ids_ != nullptr &&
        moe_slot >= 0 && static_cast<uint32_t>(moe_slot) < n_moe_ &&
        n_tokens > 0 && n_tokens <= kMaxVerifyTokens) {
        const size_t topk_sz = static_cast<size_t>(top_k);
        int32_t* dst = d_telem_moe_ids_ +
                       static_cast<size_t>(moe_slot) * kMaxVerifyTokens * topk_sz;
        if (hipMemcpyAsync(dst, d_moe_ids_,
                           static_cast<size_t>(n_tokens) * topk_sz * sizeof(int32_t),
                           hipMemcpyDeviceToDevice, s) != hipSuccess) {
            if (!on_aux) prof_end();
            err = "telemetry moe_ids D2D copy failed";
            return false;
        }
    }
    if (!run_dense_exl3(w.routed_down, d_shortcut_in, d_latent_in_, n_tokens, D, latent, err,
                        true, 0.0f, on_aux)) {
        if (!on_aux) prof_end();
        return false;
    }
    if (!on_aux) prof_end();

    if (experts_after && hipStreamWaitEvent(s, experts_after, 0) != hipSuccess) {
        err = "holding the routed experts back failed";
        return false;
    }
    // Do NOT double-scale: launch_moe_route_topk already multiplied weights by routed_scale.
    if (!on_aux) prof_begin(PROF_MOE_ROUTED);
    kernels::Exl3MoeParams mp{};
    mp.w1_bank = &w.w1_bank;
    mp.w2_bank = &w.w2_bank;
    mp.d_input = d_latent_in_;
    mp.d_expert_ids = d_moe_ids_;
    mp.d_expert_weights = d_moe_w_;
    mp.d_output = d_latent_out_;
    mp.d_workspace = d_moe_ws_;
    mp.workspace_bytes = moe_ws_bytes_;
    mp.num_tokens = static_cast<uint32_t>(n_tokens);
    mp.top_k = static_cast<uint32_t>(top_k);
    mp.activation = kernels::MoeActivation::ClampedRelu2;
    mp.act_clamp_scale = clamp_scale;
    mp.routed_scale = 1.0f;
    const hipError_t moe_rc = kernels::launch_exl3_moe(mp, s);
    if (!on_aux) prof_end();
    if (moe_rc != hipSuccess) {
        err = std::string("launch_exl3_moe failed: ") + hipGetErrorString(moe_rc);
        return false;
    }
    if (apply_routed_norm) {
        if (!on_aux) prof_begin(PROF_MOE_ROUTER_SHARED);
        if (!kernels::launch_rmsnorm(d_latent_out_, w.routed_norm, d_latent_out_,
                                     n_tokens, latent, rms_eps, s)) {
            if (!on_aux) prof_end();
            err = "routed_expert_norm failed";
            return false;
        }
        if (!on_aux) prof_end();
    }
    return true;
}

bool NemoChonkEngine::run_moe_block(
    const MoeLayerWeights& w,
    const float* d_shared_in,
    const float* d_shortcut_in,
    float* d_out,
    int n_tokens,
    std::string& err,
    int moe_slot,
    bool allow_aux) {
    const int D = static_cast<int>(cfg_.hidden_size);
    const int latent = static_cast<int>(cfg_.moe_expert_latent_dim);
    const int routed_up_in = static_cast<int>(local_routed_up_in_);
    const int moe_h = static_cast<int>(local_moe_h_);
    const float rms_eps = static_cast<float>(cfg_.rms_norm_eps);
    const float clamp_scale = static_cast<float>(cfg_.squared_relu_tanh_clamp_scale);

    const bool use_aux = allow_aux && aux_stream_enabled() &&
                         n_tokens >= 1 && n_tokens <= kMaxVerifyTokens;
    AuxJoinGuard aux_guard{stream_, aux_stream_, ev_join_, false, false};

    if (use_aux) {
        // Concurrent 2-stream HIP-Graph DAG: shared expert branch on aux_stream_ overlaps
        // router, top-k, bucket-sort, routed_down, routed experts, latent AllReduce, and norms on stream_.
        if (hipEventRecord(ev_fork_, stream_) != hipSuccess ||
            hipStreamWaitEvent(aux_stream_, ev_fork_, 0) != hipSuccess) {
            err = "MoE aux-stream fork failed";
            return false;
        }
        aux_guard.active = true;
        DensePrologue relu_pro{};
        relu_pro.kind = strix_trellis::FusedInputPrologue::kReluSqr;
        relu_pro.clamp = clamp_scale;
        bool w2_fused = false;
        if (!run_dense_exl3(w.shared_w1, d_shared_in, d_ffn_mid_, n_tokens, D, moe_h, err, true, 0.0f, true) ||
            !run_dense_prologue(w.shared_w2, d_ffn_mid_, d_out, n_tokens, moe_h, D, relu_pro, true,
                                w2_fused, err) ||
            (!w2_fused &&
             (!kernels::launch_clamped_relu_sqr(
                  d_ffn_mid_, d_ffn_mid_, static_cast<size_t>(n_tokens) * moe_h, clamp_scale, aux_stream_) ||
              !run_dense_exl3(w.shared_w2, d_ffn_mid_, d_out, n_tokens, moe_h, D, err, true, 0.0f, true)))) {
            if (err.empty()) err = "MoE aux shared expert failed";
            return false;
        }
        if (hipEventRecord(ev_join_, aux_stream_) != hipSuccess) {
            err = "MoE aux-stream join record failed";
            return false;
        }
        aux_guard.mark_recorded();
    }

    // 1. Routed Shortcut MoE branch reads pre-attention shortcut input.
    if (!launch_moe_routed_branch(w, d_shortcut_in, n_tokens, moe_slot, false, err,
                                  tp_size_ == 1u)) {
        return false;
    }

    const float* routed_src = d_latent_out_;
    if (tp_size_ > 1u) {
        if (!all_reduce_pair_checked(d_latent_out_, static_cast<size_t>(n_tokens) * latent,
                                     nullptr, 0u, "moe_latent", err)) {
            return false;
        }
        prof_begin(PROF_MOE_ROUTER_SHARED);
        if (!kernels::launch_rmsnorm_slice(
                d_latent_out_, w.routed_norm, d_latent_shard_,
                n_tokens, latent, static_cast<int>(tp_rank_ * local_routed_up_in_),
                routed_up_in, rms_eps, stream_)) {
            prof_end();
            err = "TP routed_expert_norm slice failed";
            return false;
        }
        prof_end();
        routed_src = d_latent_shard_;
    }

    prof_begin(PROF_MOE_ROUTER_SHARED);
    if (use_aux) {
        if (hipStreamWaitEvent(stream_, ev_join_, 0) != hipSuccess) {
            prof_end();
            err = "MoE aux-stream join failed";
            return false;
        }
        aux_guard.disarm();
        if (!run_dense_exl3(w.routed_up, routed_src, d_out, n_tokens, routed_up_in, D, err, true, 1.0f)) {
            prof_end();
            return false;
        }
        prof_end();
        return all_reduce_pair_checked(d_out, static_cast<size_t>(n_tokens) * D,
                                       nullptr, 0u, "moe_out", err);
    }

    if (!run_dense_exl3(w.routed_up, routed_src, d_out, n_tokens, routed_up_in, D, err)) {
        prof_end();
        return false;
    }

    // 2. Shared expert branch reads post-attention ffn_norm output.
    if (!run_fused_ffn_pair(w.shared_w1, w.shared_w2, d_shared_in, d_out,
                            n_tokens, D, moe_h, D, clamp_scale, 1.0f, err)) {
        prof_end();
        return false;
    }
    prof_end();
    return all_reduce_pair_checked(d_out, static_cast<size_t>(n_tokens) * D,
                                   nullptr, 0u, "moe_out", err);
}

SpuleStatus NemoChonkEngine::decode_step(
    NemoChonkSession& session,
    const SpuleSamplingParams& params,
    uint32_t* out_tokens,
    uint32_t max_out,
    uint32_t* n_out,
    uint8_t* cancel,
    SpuleDecodeStats* stats,
    std::string& err) {
    *n_out = 0;
    // Telemetry counts a step's sampling path only for this step (the first token after a
    // prefill samples without recording a step).
    step_sample_path_ = 0u;
    if (stats) std::memset(stats, 0, sizeof(*stats));
    // For TP=2, spule_decode_step checks cancel before dispatching the RPC to Rank 1;
    // do not bail asymmetrically after the RPC has already entered lockstep execution.
    if (tp_size_ <= 1u && is_cancelled(cancel)) return SPULE_ERR_CANCELLED;
    if (engine_poisoned_) {
        err = "engine is poisoned after prior HIP execution error; recreate engine";
        return SPULE_ERR_HIP;
    }
    if (session.poisoned) {
        err = "session is poisoned after prior error; call reset first";
        return SPULE_ERR_INVALID_ARG;
    }
    if (!std::isfinite(params.temperature) || params.temperature < 0.0f ||
        !std::isfinite(params.repeat_penalty) || params.repeat_penalty <= 0.0f ||
        !std::isfinite(params.top_p) || params.top_p < 0.0f || params.top_p > 1.0f ||
        !std::isfinite(params.min_p) || params.min_p < 0.0f || params.min_p > 1.0f ||
        (params.flags & ~SPULE_SAMPLING_FLAGS_ALL) != 0u ||
        params.n_stop_tokens > SPULE_MAX_STOP_TOKENS) {
        err = "invalid sampling parameters";
        return SPULE_ERR_INVALID_ARG;
    }
    if (!session.has_pending_logits && !session.has_pending_token) {
        err = "decode_step called before prefill";
        return SPULE_ERR_INVALID_ARG;
    }
    // Case B (below) appends the pending token. Like every failure, a full context must
    // leave the session as it was, so check before the KV growth and the reseed.
    if (!session.has_pending_logits && session.pos + 1u > max_context_) {
        err = "decode exceeds max_context";
        return SPULE_ERR_CONTEXT_FULL;
    }
    // Grow the KV caches before anything changes, so a failure leaves the session as it was.
    {
        const SpuleStatus kv_st = ensure_kv(session, kv_rows_for_decode(session), err);
        if (kv_st != SPULE_OK) return kv_st;
    }
    // A request that continues a saved state starts its own random stream. Both TP ranks
    // receive the same params, so both reseed (rank 0's state is broadcast after sampling).
    if ((params.flags & SPULE_SAMPLING_FLAG_RESEED) != 0u && params.seed != 0u) {
        session.rng_state = params.seed;
        session.rng_seeded = true;
    } else if (!session.rng_seeded && params.temperature > 0.0f && params.seed != 0u) {
        session.rng_state = params.seed;
        session.rng_seeded = true;
    }

    auto fail_hip = [&]() -> SpuleStatus {
        sync_stream();
        engine_poisoned_ = true;
        session.poisoned = true;
        return SPULE_ERR_HIP;
    };

    const auto t0 = std::chrono::steady_clock::now();
    auto push_recent = [&](uint32_t tok) {
        session.recent_tokens.push_back(tok);
        if (session.recent_tokens.size() > kMaxRecentTokens) {
            session.recent_tokens.erase(session.recent_tokens.begin());
        }
    };

    // Case A: First token right after prefill (logits already computed).
    if (session.has_pending_logits) {
        uint32_t tok = 0;
        if (!sample_logits(session, session.d_last_logits, params, session.pos, &tok, err)) {
            return fail_hip();
        }
        out_tokens[0] = tok;
        *n_out = 1;
        session.pending_token = tok;
        session.has_pending_token = true;
        session.has_pending_logits = false;
        push_recent(tok);
        if (stats) {
            stats->decode_ms = ms_between(t0, std::chrono::steady_clock::now());
            stats->cached_tokens = session.pos;
        }
        return SPULE_OK;
    }

    // Case B: Advance trunk with pending_token (with optional MTP speculative draft+verify).
    // The pending token goes to position pos0, so the first new one is at pos0 + 1.
    const uint32_t pos0 = session.pos;
    const bool mtp_sampled = (params.temperature > 0.0f);
    const bool use_mtp =
        mtp_.present && mtp_drafts_ > 0 && max_out >= 2 &&
        (mtp_sampled || params.repeat_penalty == 1.0f) &&
        (session.pos + 2u <= max_context_);

    if (!use_mtp) {
        if (mtp_.present && session.pos > 0) {
            if (!forward_mtp_cache_only(session, &session.pending_token, 1,
                                        session.d_last_hidden, err)) {
                return fail_hip();
            }
        }
        if (!forward_trunk_decode(session, &session.pending_token, 1,
                                  false, false, d_logits_, nullptr, err)) {
            return fail_hip();
        }
        uint32_t next_tok = 0;
        if (!sample_logits(session, d_logits_, params, pos0 + 1u, &next_tok, err)) {
            return fail_hip();
        }
        const double step_ms = ms_between(t0, std::chrono::steady_clock::now());
        out_tokens[0] = next_tok;
        *n_out = 1;
        session.pending_token = next_tok;
        push_recent(next_tok);
        if (telemetry_level_ > 0) {
            telem_record_verify(&session, 1u, 0u, 0u, 0u, 1u, 0.0, step_ms, 0.0, step_ms);
        }
        if (stats) {
            stats->decode_ms = step_ms;
            stats->cached_tokens = session.pos;
        }
        if (profile_enabled_) {
            ++prof_dec_steps_;
            ++prof_dec_toks_;
        }
        return SPULE_OK;
    }

    // Draft j (0-based) grows the verify batch from j+1 to j+2 rows.
    auto mtp_cost_keep = [](const MtpCostParams& cfg, float conf, uint32_t j,
                            MtpCostState* st) noexcept {
        st->c += cfg.step_cost;
        if (!(std::isfinite(conf) && conf >= 0.0f && conf <= 1.0f) || j + 1u >= 8u) return false;
        const float row = cfg.row_cost[j + 1u];
        const float p_next = st->p * std::pow(conf, cfg.gamma);
        if (!((st->e + p_next) * st->c > st->e * (st->c + row))) return false;
        st->e += p_next;
        st->p = p_next;
        st->c += row;
        return true;
    };
    auto mtp_cost_more = [](const MtpCostParams& cfg, float conf, uint32_t j,
                            const MtpCostState& st) noexcept {
        if (!(std::isfinite(conf) && conf >= 0.0f && conf <= 1.0f) || j + 2u >= 8u) return false;
        const float p_next = st.p * std::pow(conf, cfg.gamma);
        return (st.e + p_next) * st.c > st.e * (st.c + cfg.row_cost[j + 2u] + cfg.step_cost);
    };

    // TP: every rank gets the same draft and confidence out of the gathered shard results, so with
    // equal cost parameters each rank reaches the same keep/more decision without a per-draft
    // broadcast. Checked once.
    // The decision must only read rank-identical host data such as the gathered shard stats:
    // "replicated" device tensors differ in the last bits (bf16 wire AllReduce adds own fp32 to
    // the peer's bf16), so a local decision on them could split the ranks.
    if (tp_size_ > 1u && mtp_local_decision_ < 0) {
        struct CostSig {
            float row_cost[kMaxVerifyTokens];
            float step_cost;
            float gamma;
            uint32_t flags;
            // Results of the math the decision runs on (exp in the arg-max merge, pow in the cost
            // model, exp and log in a coupled draft), from runtime inputs: different builds or libm
            // on the two nodes show up here.
            float canary_exp;
            float canary_pow;
            uint32_t pad;
            double canary_dexp;
            double canary_dlog;
        };
        CostSig mine{};
        std::memcpy(mine.row_cost, mtp_cost_.row_cost, sizeof(mine.row_cost));
        mine.step_cost = mtp_cost_.step_cost;
        mine.gamma = mtp_cost_.gamma;
        const char* bc = std::getenv("SPULE_MTP_DECISION_BCAST");
        const bool force_bcast = bc != nullptr && bc[0] != '\0' && std::strcmp(bc, "0") != 0 &&
                                 std::strcmp(bc, "false") != 0 && std::strcmp(bc, "FALSE") != 0;
        mine.flags = (q1s_head_.ready() ? 1u : 0u) | (force_bcast ? 2u : 0u);
        volatile float canary_in = 0.8317f;
        const float cin = canary_in;
        mine.canary_exp = std::exp(-cin * 7.3f);
        mine.canary_pow = std::pow(cin, mtp_cost_.gamma);
        mine.canary_dexp = std::exp(-static_cast<double>(cin) * 7.3);
        mine.canary_dlog = std::log(static_cast<double>(cin) * 0.37);
        CostSig all[2] = {};
        if (tp_size_ != 2u) {
            mtp_local_decision_ = 0;
        } else if (comm_->all_gather_host(&mine, all, sizeof(CostSig)) != SPULE_OK) {
            err = "TP adaptive MTP cost parameter check failed";
            return fail_hip();
        } else {
            const bool same = std::memcmp(&all[0], &all[1], sizeof(CostSig)) == 0;
            mtp_local_decision_ = (same && !force_bcast) ? 1 : 0;
            coupled_drafts_ready_ =
                coupled_drafts_ready_ && (all[0].flags & all[1].flags & 1u) != 0u;
        }
    }
    const bool decide_local = tp_size_ <= 1u || mtp_local_decision_ == 1;
    const SpuleSamplingParams* coupled =
        (mtp_sampled && coupled_drafts_ready_) ? &params : nullptr;

    // Speculative MTP path (with optional confidence-gated adaptive depth).
    const uint32_t max_k = std::min<uint32_t>(
        {mtp_drafts_, max_out - 1u, static_cast<uint32_t>(kMaxVerifyTokens - 1),
         max_context_ - session.pos - 1u});
    uint32_t verify_tokens[kMaxVerifyTokens];
    verify_tokens[0] = session.pending_token;
    const bool foreign = foreign_rows_ > 1u && !mtp_sampled && foreign_rows_ <= max_out &&
                         pos0 + foreign_rows_ <= max_context_;

    // Draft up to max_k tokens (slot pos0 - 1 uses exact trunk d_last_hidden).
    const float* cur_h = session.d_last_hidden;
    uint32_t k_drafted = 0;
    uint32_t draft_calls = 0;
    MtpCostState cost_st{};
    const auto td0 = std::chrono::steady_clock::now();
    for (uint32_t j = 0; j < max_k && !foreign; ++j) {
        const int slot = static_cast<int>(j & 1u);
        float* next_h = (slot == 0) ? d_mtp_h_a_ : d_mtp_h_b_;
        uint32_t draft_tok = 0;
        float draft_prob = 0.0f;
        ++draft_calls;
        if (!forward_mtp_draft(session, verify_tokens[j], cur_h, next_h, slot, coupled,
                               pos0 + 1u + j, &draft_tok, &draft_prob, err)) {
            return fail_hip();
        }
        cur_h = next_h;
        uint32_t decision = 3u;  // bit 0: keep the draft, bit 1: draft another one
        if (mtp_adaptive_ && (decide_local || tp_rank_ == 0u)) {
            const bool keep = mtp_cost_keep(mtp_cost_, draft_prob, j, &cost_st);
            const bool more = keep && (j + 1u < max_k) &&
                              mtp_cost_more(mtp_cost_, draft_prob, j, cost_st);
            decision = (keep ? 1u : 0u) | (more ? 2u : 0u);
        }
        if (!decide_local) {
            // With the draft: a coupled one comes out of the math the check above compared.
            uint32_t msg[2] = {draft_tok, decision};
            if (comm_->broadcast_host(msg, sizeof(msg), 0u) != SPULE_OK) {
                err = "TP MTP draft broadcast failed";
                return fail_hip();
            }
            draft_tok = msg[0];
            decision = msg[1];
        }
        last_draft_ = draft_tok;
        if ((decision & 1u) == 0u) {
            break;
        }
        verify_tokens[j + 1u] = draft_tok;
        ++k_drafted;
        if ((decision & 2u) == 0u) {
            break;
        }
        // Nothing after a stop token counts, so drafting past one is wasted work.
        if (is_stop_token(params, draft_tok)) {
            break;
        }
    }
    if (foreign) {
        // The same tokens on every rank: a function of the position only. Ids below 1024 are
        // skipped, where the special tokens sit.
        uint64_t rng = 0x9E3779B97F4A7C15ull ^ static_cast<uint64_t>(pos0);
        for (uint32_t j = 1u; j < foreign_rows_; ++j) {
            rng = rng * 6364136223846793005ull + 1442695040888963407ull;
            verify_tokens[j] = 1024u + static_cast<uint32_t>((rng >> 33) % (cfg_.vocab_size - 1024u));
        }
        k_drafted = foreign_rows_ - 1u;
    }
    const auto td1 = std::chrono::steady_clock::now();
    const double draft_ms = ms_between(td0, td1);

    if (k_drafted == 0u) {
        // Low-confidence first draft: run single-token trunk decode cleanly.
        if (!forward_trunk_decode(session, &session.pending_token, 1,
                                  false, false, d_logits_, nullptr, err)) {
            return fail_hip();
        }
        uint32_t next_tok = 0;
        const bool tok_ok = mtp_sampled
            ? sample_logits(session, d_logits_, params, pos0 + 1u, &next_tok, err)
            : argmax_gpu(d_logits_, &next_tok, err);
        if (!tok_ok) {
            return fail_hip();
        }
        const auto tv1 = std::chrono::steady_clock::now();
        const double verify_ms = ms_between(td1, tv1);
        const double wall_ms = ms_between(t0, tv1);
        out_tokens[0] = next_tok;
        *n_out = 1u;
        session.pending_token = next_tok;
        session.mtp_pos = pos0;
        push_recent(next_tok);
        if (telemetry_level_ > 0) {
            telem_record_verify(&session, 1u, draft_calls, 0u, 0u, 1u, draft_ms, verify_ms, 0.0, wall_ms);
        }
        if (stats) {
            stats->decode_ms = wall_ms;
            stats->cached_tokens = session.pos;
            stats->mtp_drafts_proposed = 0u;
            stats->mtp_drafts_accepted = 0u;
        }
        if (profile_enabled_) {
            ++prof_dec_steps_;
            ++prof_dec_toks_;
        }
        return SPULE_OK;
    }

    const int n_verify = static_cast<int>(k_drafted + 1u);
    if (!forward_trunk_decode(session, verify_tokens, n_verify,
                              true, true, d_logits_, d_chunk_h_, err)) {
        return fail_hip();
    }

    uint32_t accepted = 0u;
    uint32_t bonus = 0u;
    if (mtp_sampled) {
        if (!verify_mtp_sampled(session, d_logits_, verify_tokens, k_drafted, params, pos0 + 1u,
                                out_tokens, &accepted, err)) {
            return fail_hip();
        }
        for (uint32_t i = 0u; i <= accepted; ++i) {
            push_recent(out_tokens[i]);
        }
        bonus = out_tokens[accepted];
    } else {
        uint32_t target_tok[kMaxVerifyTokens] = {};
        for (int i = 0; i < n_verify; ++i) {
            kernels::ArgmaxScratch sc = argmax_scratch_;
            sc.out_id = argmax_scratch_.out_id + i;
            sc.out_prob = argmax_scratch_.out_prob + i;
            sc.out_max = argmax_scratch_.out_max + i;
            sc.out_sum = argmax_scratch_.out_sum + i;
            if (!kernels::launch_argmax_confidence(
                    d_logits_ + static_cast<size_t>(i) * local_vocab_,
                    static_cast<int>(local_vocab_), sc, stream_)) {
                err = "launch_argmax_confidence failed";
                return fail_hip();
            }
        }
        if (!read_argmax_conf_batch(n_verify, target_tok, nullptr, err)) {
            return fail_hip();
        }
        // A matching stop token is not consumed: it ends the step as its pending last token.
        while (!foreign && accepted < k_drafted && target_tok[accepted] == verify_tokens[accepted + 1u] &&
               !is_stop_token(params, verify_tokens[accepted + 1u])) {
            out_tokens[accepted] = verify_tokens[accepted + 1u];
            push_recent(verify_tokens[accepted + 1u]);
            ++accepted;
        }
        bonus = target_tok[accepted];
        out_tokens[accepted] = bonus;
        push_recent(bonus);
    }
    const auto tv1 = std::chrono::steady_clock::now();
    const double verify_ms = ms_between(td1, tv1);
    *n_out = accepted + 1u;

    // Roll back trunk GDP state and hidden tail.
    session.pos = pos0 + accepted + 1u;
    if (accepted < k_drafted) {
        if (!restore_gdp_step(session, static_cast<int>(accepted), err)) {
            return fail_hip();
        }
    }
    if (hipMemcpyAsync(session.d_last_hidden,
                       d_chunk_h_ + static_cast<size_t>(accepted) * cfg_.hidden_size,
                       static_cast<size_t>(cfg_.hidden_size) * sizeof(float),
                       hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
        err = "MTP rollback last_hidden copy failed";
        return fail_hip();
    }
    session.pending_token = bonus;

    // Re-sync MTP cache: slot (pos0 - 1) already holds exact (pending_token, h_{pos0-1}).
    session.mtp_pos = pos0;
    if (accepted >= 1u) {
        if (!forward_mtp_cache_only(session, verify_tokens + 1u, static_cast<int>(accepted),
                                    d_chunk_h_, err)) {
            return fail_hip();
        }
    }
    if (hipStreamSynchronize(stream_) != hipSuccess) {
        err = "hipStreamSynchronize failed after MTP verify";
        return fail_hip();
    }
    if (tp_size_ > 1u && comm_->check_device_error() != SPULE_OK) {
        err = "RDMA doorbell device error detected after MTP verify";
        return fail_hip();
    }
    const auto tp1 = std::chrono::steady_clock::now();
    const double post_ms = ms_between(tv1, tp1);
    const double wall_ms = ms_between(t0, tp1);
    if (telemetry_level_ > 0) {
        telem_record_verify(&session, static_cast<uint32_t>(n_verify), draft_calls, k_drafted, accepted,
                            accepted + 1u, draft_ms, verify_ms, post_ms, wall_ms);
    }

    if (stats) {
        stats->decode_ms = wall_ms;
        stats->cached_tokens = session.pos;
        stats->mtp_drafts_proposed = k_drafted;
        stats->mtp_drafts_accepted = accepted;
    }
    if (profile_enabled_) {
        ++prof_dec_steps_;
        prof_dec_toks_ += (accepted + 1u);
    }
    return SPULE_OK;
}

}  // namespace spule::models
