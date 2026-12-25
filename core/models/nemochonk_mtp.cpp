// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "models/nemochonk_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace spule::models {
using namespace detail;

bool NemoChonkEngine::run_mtp_front(const float* d_h_in, std::string& err) {
    const int D = static_cast<int>(cfg_.hidden_size);
    const int q_dim = static_cast<int>(local_mqa_heads_) * static_cast<int>(cfg_.head_dim);
    const int kv_dim = static_cast<int>(cfg_.num_key_value_heads) * static_cast<int>(cfg_.head_dim);
    const int idx_d = static_cast<int>(cfg_.dsa_head_dim);
    const float rms_eps = static_cast<float>(cfg_.rms_norm_eps);
    const float dsa_eps = static_cast<float>(cfg_.dsa_norm_eps);
    const bool use_aux = aux_stream_enabled();

    if (tp_size_ == 1u) {
        if (kernels::launch_exl3_embed_lookup(embed_, d_tokens_, 1u, d_cur_, stream_) != hipSuccess ||
            !kernels::launch_mtp_concat_norms(
                d_cur_, mtp_.pre_fc_norm_embed, d_h_in, mtp_.pre_fc_norm_hidden,
                d_mtp_concat_, 1, D, rms_eps, stream_)) {
            err = "MTP front embed/concat failed";
            return false;
        }
    } else if (tp_rank_ == 0u) {
        if (kernels::launch_exl3_embed_lookup(embed_, d_tokens_, 1u, d_cur_, stream_) != hipSuccess ||
            !kernels::launch_rmsnorm(d_cur_, mtp_.pre_fc_norm_embed, d_mtp_concat_, 1, D, rms_eps,
                                     stream_)) {
            err = "MTP front rank0 embed/norm failed";
            return false;
        }
    } else {
        if (!kernels::launch_rmsnorm(d_h_in, mtp_.pre_fc_norm_hidden, d_mtp_concat_, 1, D, rms_eps,
                                     stream_)) {
            err = "MTP front rank1 hidden norm failed";
            return false;
        }
    }
    if (!run_mtp_fc(1, err) ||
        !all_reduce_pair_checked(d_mtp_x_, static_cast<size_t>(D), nullptr, 0u, "mtp_fc", err)) {
        return false;
    }
    if (!kernels::launch_rmsnorm(d_mtp_x_, mtp_.attn_norm, d_cur_, 1, D, rms_eps, stream_)) {
        err = "MTP front attn_norm failed";
        return false;
    }
    AuxJoinGuard aux_guard{stream_, aux_stream_, ev_join_, false, false};
    if (use_aux) {
        if (hipEventRecord(ev_fork_, stream_) != hipSuccess ||
            hipStreamWaitEvent(aux_stream_, ev_fork_, 0) != hipSuccess) {
            err = "MTP front aux-stream fork failed";
            return false;
        }
        aux_guard.active = true;
        if (!run_dense_exl3(mtp_.mqa.q_proj, d_cur_, d_mqa_q_, 1, D, q_dim, err, true, 0.0f, true) ||
            hipEventRecord(ev_join_, aux_stream_) != hipSuccess) {
            if (err.empty()) err = "MTP front aux q_proj failed";
            return false;
        }
        aux_guard.mark_recorded();
    }
    if (!run_dense_exl3(mtp_.mqa.k_proj, d_cur_, d_mqa_k_, 1, D, kv_dim, err) ||
        !run_dense_exl3(mtp_.mqa.v_proj, d_cur_, d_mqa_v_, 1, D, kv_dim, err)) {
        return false;
    }
    if (!kernels::launch_f16_linear(mtp_.mqa.idx_wk_f16, d_cur_, d_idx_k_, 1, D, idx_d, false, stream_) ||
        !kernels::launch_layernorm(d_idx_k_, mtp_.mqa.idx_k_norm_w, mtp_.mqa.idx_k_norm_b, d_idx_k_,
                                   1, idx_d, dsa_eps, stream_)) {
        err = "MTP front indexer_wk / k_norm failed";
        return false;
    }
    if (use_aux) {
        if (hipStreamWaitEvent(stream_, ev_join_, 0) != hipSuccess) {
            err = "MTP front aux-stream join failed";
            return false;
        }
        aux_guard.disarm();
    } else {
        if (!run_dense_exl3(mtp_.mqa.q_proj, d_cur_, d_mqa_q_, 1, D, q_dim, err)) {
            return false;
        }
    }
    return true;
}

bool NemoChonkEngine::ensure_mtp_front_graph(int front_slot, std::string& err) {
    if (front_slot < 0 || front_slot > 2) {
        err = "invalid MTP front graph slot";
        return false;
    }
    if (mtp_front_graph_[front_slot]) return true;

    if (!ensure_decode_plans(1, false, err)) {
        return false;
    }
    const float* d_h_in = (front_slot == 0)
        ? d_active_last_hidden_
        : ((front_slot == 1) ? d_mtp_h_a_ : d_mtp_h_b_);

    if (hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal) != hipSuccess) {
        err = "hipStreamBeginCapture failed for MTP front slot " + std::to_string(front_slot);
        return false;
    }
    CaptureGuard cg{stream_, &capturing_graph_, &engine_poisoned_, true};
    capturing_graph_ = true;
    const bool ok = run_mtp_front(d_h_in, err);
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
            err = std::string("hipStreamEndCapture failed for MTP front: ") +
                  hipGetErrorString(end_rc);
        }
        return false;
    }
    hipGraphExec_t exec = nullptr;
    const hipError_t inst_rc = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    (void)hipGraphDestroy(graph);
    if (inst_rc != hipSuccess) {
        err = std::string("hipGraphInstantiate failed for MTP front: ") +
              hipGetErrorString(inst_rc);
        return false;
    }
    mtp_front_graph_[front_slot] = exec;
    return true;
}

bool NemoChonkEngine::run_mtp_tail(int slot, std::string& err) {
    const int D = static_cast<int>(cfg_.hidden_size);
    const int q_mqa = static_cast<int>(local_mqa_heads_) * static_cast<int>(cfg_.head_dim);
    const float rms_eps = static_cast<float>(cfg_.rms_norm_eps);
    const float clamp_scale = static_cast<float>(cfg_.squared_relu_tanh_clamp_scale);
    float* d_h_out = (slot == 0) ? d_mtp_h_a_ : d_mtp_h_b_;

    if (!run_dense_exl3(mtp_.mqa.o_proj, d_mqa_out_, d_upd_, 1, q_mqa, D, err) ||
        !all_reduce_pair_checked(d_upd_, static_cast<size_t>(D), nullptr, 0u, "mtp_mqa_o_proj", err)) {
        return false;
    }
    if (mtp_.is_moe && mtp_.moe_on_ffn_input) {
        if (!kernels::launch_add_rmsnorm(
                d_mtp_x_, d_upd_, mtp_.ffn_norm, d_mtp_res_, d_cur_, 1, D, rms_eps, stream_)) {
            err = "MTP post-attention add+rmsnorm failed";
            return false;
        }
        if (!run_moe_block(mtp_.moe, d_cur_, d_cur_, d_upd_, 1, err)) {
            return false;
        }
    } else if (mtp_.is_moe) {
        if (!kernels::launch_mtp_post_attn_norms(
                d_mtp_x_, d_upd_, mtp_.ffn_norm, mtp_.moe.shortcut_pre_norm,
                d_mtp_res_, d_cur_, d_shortcut_, D, rms_eps, stream_)) {
            err = "MTP post-attention fused norms failed";
            return false;
        }
        if (!run_moe_block(mtp_.moe, d_cur_, d_shortcut_, d_upd_, 1, err)) {
            return false;
        }
    } else {
        if (!kernels::launch_add_rmsnorm(
                d_mtp_x_, d_upd_, mtp_.ffn_norm, d_mtp_res_, d_cur_, 1, D, rms_eps, stream_)) {
            err = "MTP post-attention add+rmsnorm failed";
            return false;
        }
        const int n_ff = static_cast<int>(local_n_ff_);
        if (!run_dense_exl3(mtp_.dense_w1, d_cur_, d_ffn_mid_, 1, D, n_ff, err) ||
            !kernels::launch_clamped_relu_sqr(d_ffn_mid_, d_ffn_mid_, n_ff, clamp_scale, stream_) ||
            !run_dense_exl3(mtp_.dense_w2, d_ffn_mid_, d_upd_, 1, n_ff, D, err) ||
            !all_reduce_pair_checked(d_upd_, static_cast<size_t>(D), nullptr, 0u, "mtp_dense_ffn", err)) {
            return false;
        }
    }
    if (!kernels::launch_add_rmsnorm(
            d_mtp_res_, d_upd_, mtp_.final_norm, nullptr, d_h_out, 1, D, rms_eps, stream_)) {
        err = "MTP final add+rmsnorm failed";
        return false;
    }
    if (q1s_head_.ready()) {
        if (!kernels::launch_exl3_q1s_draft_head(
                q1s_head_, d_h_out, argmax_scratch_.out_id, argmax_scratch_.out_prob, stream_,
                argmax_scratch_.out_max, argmax_scratch_.out_sum)) {
            err = "MTP launch_exl3_q1s_draft_head failed";
            return false;
        }
    } else {
        if (!run_dense_exl3(lm_head_, d_h_out, d_logits_, 1, D, static_cast<int>(local_vocab_), err)) {
            return false;
        }
        if (!kernels::launch_argmax_confidence(
                d_logits_, static_cast<int>(local_vocab_), argmax_scratch_, stream_)) {
            err = "MTP launch_argmax_confidence failed";
            return false;
        }
    }
    return true;
}

bool NemoChonkEngine::ensure_mtp_tail_graph(int slot, std::string& err) {
    if (slot < 0 || slot > 1) {
        err = "invalid MTP tail graph slot";
        return false;
    }
    if (mtp_tail_graph_[slot]) return true;

    if (!ensure_decode_plans(1, false, err)) {
        return false;
    }
    if (hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal) != hipSuccess) {
        err = "hipStreamBeginCapture failed for MTP tail slot " + std::to_string(slot);
        return false;
    }
    CaptureGuard cg{stream_, &capturing_graph_, &engine_poisoned_, true};
    capturing_graph_ = true;
    const bool ok = run_mtp_tail(slot, err);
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
            err = std::string("hipStreamEndCapture failed for MTP tail: ") +
                  hipGetErrorString(end_rc);
        }
        return false;
    }
    hipGraphExec_t exec = nullptr;
    const hipError_t inst_rc = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    (void)hipGraphDestroy(graph);
    if (inst_rc != hipSuccess) {
        err = std::string("hipGraphInstantiate failed for MTP tail: ") +
              hipGetErrorString(inst_rc);
        return false;
    }
    mtp_tail_graph_[slot] = exec;
    return true;
}

bool NemoChonkEngine::restore_gdp_step(
    NemoChonkSession& session,
    int step_idx,
    std::string& err) {
    if (step_idx < 0 || step_idx >= kMaxVerifyTokens - 1) {
        err = "restore_gdp_step index out of range";
        return false;
    }
    const size_t conv_elems = static_cast<size_t>(cfg_.conv_kernel_size - 1u) * gdp_channels_;
    const size_t ssm_elems =
        static_cast<size_t>(local_gdp_heads_) * cfg_.qk_head_dim * cfg_.v_head_dim;
    const size_t replay_toks = static_cast<size_t>(kMaxVerifyTokens - 2);
    const int H_gdp = static_cast<int>(local_gdp_heads_);
    const int P = static_cast<int>(cfg_.num_householder);
    const int d_state = static_cast<int>(cfg_.qk_head_dim);
    const int v_hd = static_cast<int>(cfg_.v_head_dim);
    const float decay_min = static_cast<float>(cfg_.gdp_decay_lower_bound);
    for (uint32_t g = 0; g < n_gdp_; ++g) {
        const float* src_c =
            d_step_conv_ + (static_cast<size_t>(g) * kMaxVerifyTokens + step_idx) * conv_elems;
        const float* src_s = d_step_ssm_ + static_cast<size_t>(g) * ssm_elems;
        if (hipMemcpyAsync(session.gdp_conv_state[g], src_c, conv_elems * sizeof(float),
                           hipMemcpyDeviceToDevice, stream_) != hipSuccess ||
            hipMemcpyAsync(session.gdp_ssm_state[g], src_s, ssm_elems * sizeof(float),
                           hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
            err = "restore_gdp_step D2D copy failed";
            return false;
        }
        if (step_idx > 0) {
            const TrunkLayer& L = layers_[gdp_layer_indices_[g]];
            const float* rm = d_step_mixed_ + static_cast<size_t>(g) * replay_toks * gdp_channels_;
            const float* ra = d_step_alpha_ + static_cast<size_t>(g) * replay_toks * H_gdp;
            const float* rb = d_step_beta_ + static_cast<size_t>(g) * replay_toks * H_gdp * P;
            if (!kernels::launch_gdp_recurrence(
                    rm, ra, rb, L.gdp.ssm_a, L.gdp.dt_bias,
                    session.gdp_ssm_state[g], d_gdp_out_,
                    step_idx, H_gdp, d_state, v_hd, P, decay_min,
                    true, stream_, nullptr, nullptr, false, nullptr, nullptr)) {
                err = "restore_gdp_step SSM replay failed";
                return false;
            }
        }
    }
    return true;
}

bool NemoChonkEngine::forward_mtp_cache_only(
    NemoChonkSession& session,
    const uint32_t* host_tokens,
    int n_tokens,
    const float* d_h_in,
    std::string& err,
    const EncodedImageSpan* img_spans,
    size_t n_img_spans,
    size_t chunk_off) {
    if (!mtp_.present || n_tokens <= 0) return true;
    const int D = static_cast<int>(cfg_.hidden_size);
    const float rms_eps = static_cast<float>(cfg_.rms_norm_eps);

    prof_begin(PROF_MTP_CACHE);
    auto finish = [&](bool ok) {
        prof_end();
        return ok;
    };

    if (tp_size_ == 1u) {
        if (hipMemcpyAsync(d_tokens_, host_tokens, static_cast<size_t>(n_tokens) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream_) != hipSuccess ||
            kernels::launch_exl3_embed_lookup(
                embed_, d_tokens_, static_cast<uint32_t>(n_tokens), d_cur_, stream_) != hipSuccess) {
            err = "MTP cache-only embed failed";
            return finish(false);
        }
        if (n_img_spans > 0u &&
            !scatter_image_spans(d_cur_, chunk_off, n_tokens, img_spans, n_img_spans, err)) {
            return finish(false);
        }
        if (!kernels::launch_mtp_concat_norms(
                d_cur_, mtp_.pre_fc_norm_embed, d_h_in, mtp_.pre_fc_norm_hidden,
                d_mtp_concat_, n_tokens, D, rms_eps, stream_)) {
            err = "MTP cache-only concat failed";
            return finish(false);
        }
    } else if (tp_rank_ == 0u) {
        if (hipMemcpyAsync(d_tokens_, host_tokens, static_cast<size_t>(n_tokens) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream_) != hipSuccess ||
            kernels::launch_exl3_embed_lookup(
                embed_, d_tokens_, static_cast<uint32_t>(n_tokens), d_cur_, stream_) != hipSuccess) {
            err = "MTP cache-only rank0 embed failed";
            return finish(false);
        }
        if (n_img_spans > 0u &&
            !scatter_image_spans(d_cur_, chunk_off, n_tokens, img_spans, n_img_spans, err)) {
            return finish(false);
        }
        if (!kernels::launch_rmsnorm(d_cur_, mtp_.pre_fc_norm_embed, d_mtp_concat_, n_tokens, D,
                                     rms_eps, stream_)) {
            err = "MTP cache-only rank0 norm failed";
            return finish(false);
        }
    } else {
        if (!kernels::launch_rmsnorm(d_h_in, mtp_.pre_fc_norm_hidden, d_mtp_concat_, n_tokens, D,
                                     rms_eps, stream_)) {
            err = "MTP cache-only rank1 hidden norm failed";
            return finish(false);
        }
    }
    if (!run_mtp_fc(n_tokens, err) ||
        !all_reduce_pair_checked(d_mtp_x_, static_cast<size_t>(n_tokens) * D,
                                 nullptr, 0u, "mtp_cache_fc", err)) {
        return finish(false);
    }
    if (!kernels::launch_rmsnorm(d_mtp_x_, mtp_.attn_norm, d_cur_, n_tokens, D, rms_eps, stream_)) {
        err = "MTP cache-only attn_norm failed";
        return finish(false);
    }
    const int mtp_topk = static_cast<int>(cfg_.mtp_dsa_topk ? cfg_.mtp_dsa_topk : cfg_.dsa_topk);
    if (!run_mqa_block(mtp_.mqa, d_cur_, session.mtp_cache, nullptr,
                       static_cast<int>(session.mtp_pos), n_tokens, mtp_topk, true, err)) {
        return finish(false);
    }
    session.mtp_pos += static_cast<uint32_t>(n_tokens);
    return finish(true);
}

bool NemoChonkEngine::forward_mtp_draft(
    NemoChonkSession& session,
    uint32_t token,
    const float* d_h_in,
    float* d_h_out,
    int slot,
    const SpuleSamplingParams* coupled,
    uint32_t draft_pos,
    uint32_t* out_token,
    float* out_prob,
    std::string& err) {
    (void)d_h_out;
    if (!mtp_.present) {
        err = "MTP not loaded";
        return false;
    }
    const int D = static_cast<int>(cfg_.hidden_size);
    const int n_heads = static_cast<int>(local_mqa_heads_);
    const int head_dim = static_cast<int>(cfg_.head_dim);
    const int idx_h = static_cast<int>(cfg_.dsa_n_heads);
    const int idx_d = static_cast<int>(cfg_.dsa_head_dim);
    const float dsa_eps = static_cast<float>(cfg_.dsa_norm_eps);
    const float mqa_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int pos0 = static_cast<int>(session.mtp_pos);
    const int mtp_topk = static_cast<int>(cfg_.mtp_dsa_topk ? cfg_.mtp_dsa_topk : cfg_.dsa_topk);

    prof_begin(PROF_MTP_DRAFT);
    auto finish = [&](bool ok) {
        prof_end();
        return ok;
    };

    // The previous user of h_pin_ synchronized the stream, so the slot is free.
    if (h_pin_ == nullptr) {
        err = "MTP draft: pinned staging not allocated";
        return finish(false);
    }
    h_pin_->token = token;
    if (hipMemcpyAsync(d_tokens_, &h_pin_->token, sizeof(uint32_t),
                       hipMemcpyHostToDevice, stream_) != hipSuccess) {
        err = "MTP draft token H2D failed";
        return finish(false);
    }

    int front_slot = -1;
    if (d_h_in == session.d_last_hidden) front_slot = 0;
    else if (d_h_in == d_mtp_h_a_) front_slot = 1;
    else if (d_h_in == d_mtp_h_b_) front_slot = 2;

    const size_t mtp_ar_bytes =
        std::max<size_t>(static_cast<size_t>(D), static_cast<size_t>(cfg_.moe_expert_latent_dim)) *
        (rdma_wire_bf16_ ? sizeof(uint16_t) : sizeof(float));
    const bool mtp_graph_ok =
        use_graphs_ &&
        (tp_size_ <= 1u ||
         (comm_->supports_graph_capture() && mtp_ar_bytes <= comm_->graph_max_bytes()));

    if (mtp_graph_ok && front_slot >= 0) {
        if (front_slot == 0) {
            if (hipMemcpyAsync(d_active_last_hidden_, session.d_last_hidden,
                               static_cast<size_t>(D) * sizeof(float),
                               hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
                err = "failed to stage session.d_last_hidden for MTP front graph";
                return finish(false);
            }
        }
        if (!ensure_mtp_front_graph(front_slot, err)) return finish(false);
        const hipError_t lrc = hipGraphLaunch(mtp_front_graph_[front_slot], stream_);
        if (lrc != hipSuccess) {
            err = std::string("hipGraphLaunch failed for MTP front: ") + hipGetErrorString(lrc);
            return finish(false);
        }
    } else {
        if (!run_mtp_front(d_h_in, err)) return finish(false);
    }

    // Position-dependent KV/indexer cache append, optional DSA indexer, and MQA attention.
    if (kv_fp8_) {
        if (!kernels::launch_kv_cache_append_fp8(d_mqa_k_, d_mqa_v_, session.mtp_cache.kv_fp8,
                                                 pos0, 1, head_dim, stream_) ||
            !kernels::launch_idx_cache_append_fp8(d_idx_k_, session.mtp_cache.idx_fp8,
                                                  pos0, 1, idx_d, stream_)) {
            err = "MTP FP8 KV/indexer cache append failed";
            return finish(false);
        }
    } else {
        if (!kernels::launch_kv_cache_append_fp16(d_mqa_k_, d_mqa_v_, session.mtp_cache.k_fp16,
                                                  session.mtp_cache.v_fp16, pos0, 1, head_dim, stream_) ||
            !kernels::launch_idx_cache_append_fp16(d_idx_k_, session.mtp_cache.idx_fp16,
                                                   pos0, 1, idx_d, stream_)) {
            err = "MTP FP16 KV/indexer cache append failed";
            return finish(false);
        }
    }

    const int stride = pos0 + 1;
    const int32_t* topk_ptr = nullptr;
    if (stride > mtp_topk) {
        if (!kernels::launch_layernorm(d_cur_, mtp_.mqa.idx_q_in_norm_w, mtp_.mqa.idx_q_in_norm_b,
                                       d_tmp_d_, 1, D, dsa_eps, stream_)) {
            err = "MTP DSA indexer Q layernorm failed";
            return finish(false);
        }
        if (!run_idx_q_proj(mtp_.mqa, 1, err)) return finish(false);
        if (!kernels::launch_f16_linear(mtp_.mqa.idx_wproj_f16, d_cur_, d_idx_w_,
                                        1, D, idx_h, false, stream_)) {
            err = "MTP DSA indexer weight projection failed";
            return finish(false);
        }
        if (static_cast<size_t>(stride) > idx_scores_cap_floats_) {
            if (!ensure_idx_scores_cap(static_cast<size_t>(stride), err)) {
                return finish(false);
            }
        }
        const bool sc_ok = kv_fp8_
            ? kernels::launch_indexer_scores_fp8(
                  d_idx_q_, d_idx_w_, session.mtp_cache.idx_fp8, d_idx_scores_,
                  pos0, 1, idx_h, idx_d, stride, stream_, true)
            : kernels::launch_indexer_scores(
                  d_idx_q_, d_idx_w_, session.mtp_cache.idx_fp16, d_idx_scores_,
                  pos0, 1, idx_h, idx_d, stride, stream_, true);
        if (!sc_ok || !kernels::launch_indexer_select(
                          d_idx_scores_, d_topk_idx_, pos0, 1, mtp_topk, stride,
                          stream_, d_radix_scratch_)) {
            err = "MTP DSA indexer score/select failed";
            return finish(false);
        }
        topk_ptr = d_topk_idx_;
    }

    const bool attn_ok = kv_fp8_
        ? kernels::launch_mqa_attention_fp8(
              d_mqa_q_, session.mtp_cache.kv_fp8, topk_ptr, d_mqa_out_,
              pos0, 1, n_heads, head_dim, mtp_topk, mqa_scale,
              stream_, &mqa_split_scratch_, true)
        : kernels::launch_mqa_attention(
              d_mqa_q_, session.mtp_cache.k_fp16, session.mtp_cache.v_fp16, topk_ptr, d_mqa_out_,
              pos0, 1, n_heads, head_dim, mtp_topk, mqa_scale,
              stream_, false, &mqa_split_scratch_, true);
    if (!attn_ok) {
        err = "MTP MQA attention launch failed";
        return finish(false);
    }

    if (mtp_graph_ok) {
        if (!ensure_mtp_tail_graph(slot, err)) return finish(false);
        const hipError_t lrc = hipGraphLaunch(mtp_tail_graph_[slot], stream_);
        if (lrc != hipSuccess) {
            err = std::string("hipGraphLaunch failed for MTP tail: ") + hipGetErrorString(lrc);
            return finish(false);
        }
    } else {
        if (!run_mtp_tail(slot, err)) return finish(false);
    }
    const bool read_ok =
        coupled != nullptr
            ? read_coupled_draft(session, token, *coupled, draft_pos, out_token, out_prob, err)
            : read_argmax_conf(out_token, out_prob, err);
    if (!read_ok) return finish(false);
    session.mtp_pos += 1u;
    return finish(true);
}

bool NemoChonkEngine::read_argmax_conf_batch(
    int n_rows,
    uint32_t* out_tokens,
    float* out_probs,
    std::string& err) {
    if (n_rows <= 0 || n_rows > kMaxVerifyTokens || out_tokens == nullptr || h_pin_ == nullptr) {
        err = "read_argmax_conf_batch invalid args";
        return false;
    }
    int32_t* local_ids = h_pin_->ids;
    float* local_probs = h_pin_->probs;
    float* local_max = h_pin_->max;
    float* local_sum = h_pin_->sum;
    const bool need_merge = (tp_size_ > 1u);
    const bool queued =
        hipMemcpyAsync(local_ids, argmax_scratch_.out_id,
                       static_cast<size_t>(n_rows) * sizeof(int32_t),
                       hipMemcpyDeviceToHost, stream_) == hipSuccess &&
        (!(!need_merge && out_probs != nullptr) ||
         hipMemcpyAsync(local_probs, argmax_scratch_.out_prob,
                        static_cast<size_t>(n_rows) * sizeof(float),
                        hipMemcpyDeviceToHost, stream_) == hipSuccess) &&
        (!need_merge ||
         (hipMemcpyAsync(local_max, argmax_scratch_.out_max,
                         static_cast<size_t>(n_rows) * sizeof(float),
                         hipMemcpyDeviceToHost, stream_) == hipSuccess &&
          hipMemcpyAsync(local_sum, argmax_scratch_.out_sum,
                         static_cast<size_t>(n_rows) * sizeof(float),
                         hipMemcpyDeviceToHost, stream_) == hipSuccess));
    // Synchronize even after a failed enqueue: a copy into the pinned arrays may be in flight.
    if (hipStreamSynchronize(stream_) != hipSuccess || !queued) {
        err = "argmax_conf D2H copy failed";
        return false;
    }
    if (need_merge && comm_->check_device_error() != SPULE_OK) {
        err = "RDMA doorbell device error detected during argmax sync";
        return false;
    }
    if (!need_merge) {
        for (int i = 0; i < n_rows; ++i) {
            out_tokens[i] = static_cast<uint32_t>(std::max<int32_t>(0, local_ids[i]));
            if (out_probs != nullptr) out_probs[i] = local_probs[i];
        }
        return true;
    }

    struct ShardArgmax {
        uint32_t global_id;
        float max_val;
        float sum_exp;
        uint32_t pad;
    };
    ShardArgmax mine[kMaxVerifyTokens];
    ShardArgmax gathered[2 * kMaxVerifyTokens];
    // Desync tripwire: both ranks must be at the same gather with the same row count. With local
    // MTP decisions a divergence would otherwise surface only as a doorbell timeout.
    const uint32_t tag = 0xA5000000u | (static_cast<uint32_t>(n_rows) << 16) |
                         static_cast<uint32_t>(argmax_gather_seq_++ & 0xFFFFu);
    for (int i = 0; i < n_rows; ++i) {
        const uint32_t lid = static_cast<uint32_t>(std::max<int32_t>(0, local_ids[i]));
        mine[i] = ShardArgmax{vocab_offset_ + lid, local_max[i], local_sum[i], tag};
    }
    const SpuleStatus st = comm_->all_gather_host(
        mine, gathered, static_cast<size_t>(n_rows) * sizeof(ShardArgmax));
    if (st != SPULE_OK) {
        err = "distributed argmax all_gather_host failed";
        return false;
    }
    if (gathered[0].pad != tag || gathered[n_rows].pad != tag) {
        err = "TP rank desync at distributed argmax (rank0 tag=" + std::to_string(gathered[0].pad) +
              ", rank1 tag=" + std::to_string(gathered[n_rows].pad) + ")";
        return false;
    }
    for (int i = 0; i < n_rows; ++i) {
        const ShardArgmax& r0 = gathered[i];
        const ShardArgmax& r1 = gathered[n_rows + i];
        const bool v0 = (r0.sum_exp > 0.0f) && !std::isnan(r0.max_val);
        const bool v1 = (r1.sum_exp > 0.0f) && !std::isnan(r1.max_val);
        const bool r1_wins =
            v1 && (!v0 || r1.max_val > r0.max_val ||
                   (r1.max_val == r0.max_val && r1.global_id < r0.global_id));
        const ShardArgmax& win = r1_wins ? r1 : r0;
        const ShardArgmax& lose = r1_wins ? r0 : r1;
        out_tokens[i] = (v0 || v1) ? win.global_id : 0u;
        if (out_probs != nullptr) {
            float z = (v0 || v1) ? win.sum_exp : 0.0f;
            const bool lose_valid = r1_wins ? v0 : v1;
            if (lose_valid && std::isfinite(win.max_val) && std::isfinite(lose.max_val)) {
                const float diff = lose.max_val - win.max_val;
                if (diff > -80.0f) {
                    z += lose.sum_exp * std::exp(diff);
                }
            }
            out_probs[i] = (z > 0.0f && std::isfinite(z)) ? std::min(1.0f, 1.0f / z) : 0.0f;
        }
    }
    return true;
}

bool NemoChonkEngine::read_argmax_conf(uint32_t* out_token, float* out_prob, std::string& err) {
    return read_argmax_conf_batch(1, out_token, out_prob, err);
}

bool NemoChonkEngine::read_coupled_draft(const NemoChonkSession& session,
                                         uint32_t token,
                                         const SpuleSamplingParams& params,
                                         uint32_t draft_pos,
                                         uint32_t* out_token,
                                         float* out_prob,
                                         std::string& err) {
    constexpr uint32_t kCands = kernels::Exl3Q1sHead::kTopCands;
    if (!q1s_head_.ready() || h_pin_ == nullptr) {
        err = "coupled draft without a draft head";
        return false;
    }
    const bool queued =
        kernels::launch_exl3_q1s_top_cands(q1s_head_, stream_) &&
        hipMemcpyAsync(h_pin_->cands, q1s_head_.d_top_cands, sizeof(h_pin_->cands),
                       hipMemcpyDeviceToHost, stream_) == hipSuccess;
    // Synchronize even after a failed enqueue: a copy into the pinned array may be in flight.
    if (hipStreamSynchronize(stream_) != hipSuccess || !queued) {
        err = "reading the draft candidates failed";
        return false;
    }
    if (tp_size_ > 1u && comm_->check_device_error() != SPULE_OK) {
        err = "RDMA doorbell device error detected during the draft sync";
        return false;
    }

    // What both ranks must agree on: another step here means that they are out of step.
    struct Step {
        uint32_t tag;  // gather count, as in read_argmax_conf_batch
        uint32_t draft_pos;
        uint32_t token;
        uint32_t last_draft;  // the draft before this one, also of an earlier step
    };
    struct ShardCands {
        Step step;
        uint64_t key;      // rank 0's draws the draft, as it draws the target's tokens
        uint32_t id_base;  // first token ID of the shard
        uint32_t pad;
        kernels::Q1sCand cands[kCands];
    };
    ShardCands shards[2] = {};
    ShardCands mine{};
    mine.step = Step{0xC5000000u | (argmax_gather_seq_++ & 0xFFFFu), draft_pos, token, last_draft_};
    mine.key = session.rng_state;
    mine.id_base = vocab_offset_;
    std::copy(h_pin_->cands, h_pin_->cands + kCands, mine.cands);
    if (tp_size_ > 1u) {
        if (comm_->all_gather_host(&mine, shards, sizeof(ShardCands)) != SPULE_OK) {
            err = "draft candidate all_gather_host failed";
            return false;
        }
        if (std::memcmp(&shards[0].step, &shards[1].step, sizeof(Step)) != 0) {
            auto show = [](const Step& s) {
                return "tag=" + std::to_string(s.tag) + " pos=" + std::to_string(s.draft_pos) +
                       " token=" + std::to_string(s.token) +
                       " last_draft=" + std::to_string(s.last_draft);
            };
            err = "TP rank desync at a coupled draft (rank0 " + show(shards[0].step) + ", rank1 " +
                  show(shards[1].step) + ")";
            return false;
        }
    } else {
        shards[0] = mine;
    }
    draft_cands_.clear();
    for (uint32_t sh = 0; sh < tp_size_; ++sh) {
        for (const kernels::Q1sCand& c : shards[sh].cands) {
            if (c.id < 0) break;
            draft_cands_.push_back(
                sampling::LogitCand{shards[sh].id_base + static_cast<uint32_t>(c.id), c.logit});
        }
    }
    const sampling::DraftPick pick = sampling::pick_draft(
        draft_cands_, params, sampling::PositionNoise(shards[0].key, draft_pos), draft_dist_);
    *out_token = pick.id;
    *out_prob = pick.conf;
    return true;
}

bool NemoChonkEngine::argmax_gpu(const float* d_logits, uint32_t* out_token, std::string& err) {
    if (!kernels::launch_argmax_confidence(
            d_logits, static_cast<int>(local_vocab_), argmax_scratch_, stream_)) {
        err = "launch_argmax_confidence failed";
        return false;
    }
    return read_argmax_conf_batch(1, out_token, nullptr, err);
}

bool NemoChonkEngine::min_p_fast_eligible(const SpuleSamplingParams& params) const noexcept {
    return !sample_host_ && params.repeat_penalty == 1.0f &&
           sampling::is_min_p_only(params, cfg_.vocab_size);
}

bool NemoChonkEngine::gather_min_p_candidates(const float* d_logits,
                                              uint32_t n_rows,
                                              const SpuleSamplingParams& params,
                                              bool* use_fast,
                                              std::string& err) {
    static_assert(kMaxVerifyTokens <= kernels::kMinPMaxRows,
                  "the candidate kernel must take every verified row");
    *use_fast = false;
    if (n_rows == 0u || n_rows > static_cast<uint32_t>(kMaxVerifyTokens)) {
        err = "min_p candidate filter: bad row count";
        return false;
    }
    if (min_p_backoff_ > 0u) {
        --min_p_backoff_;
        min_p_counts_.full += 1u;
        return true;
    }
    // 1. Maximum and canonical arg-max (smallest ID holding it) of this rank's shard per row.
    for (uint32_t r = 0; r < n_rows; ++r) {
        kernels::ArgmaxScratch sc = argmax_scratch_;
        sc.out_id = argmax_scratch_.out_id + r;
        sc.out_prob = argmax_scratch_.out_prob + r;
        sc.out_max = argmax_scratch_.out_max + r;
        sc.out_sum = argmax_scratch_.out_sum + r;
        if (!kernels::launch_argmax_confidence(d_logits + static_cast<size_t>(r) * local_vocab_,
                                               static_cast<int>(local_vocab_), sc, stream_)) {
            err = "min_p candidate filter: launch_argmax_confidence failed";
            return false;
        }
    }
    int32_t local_ids[kMaxVerifyTokens] = {};
    float local_max[kMaxVerifyTokens] = {};
    const bool queued =
        hipMemcpyAsync(local_ids, argmax_scratch_.out_id, n_rows * sizeof(int32_t),
                       hipMemcpyDeviceToHost, stream_) == hipSuccess &&
        hipMemcpyAsync(local_max, argmax_scratch_.out_max, n_rows * sizeof(float),
                       hipMemcpyDeviceToHost, stream_) == hipSuccess;
    // Synchronize even after a failed enqueue: a copy into these stack arrays may be in flight.
    if (hipStreamSynchronize(stream_) != hipSuccess || !queued) {
        err = "min_p candidate filter: arg-max D2H copy failed";
        return false;
    }
    if (tp_size_ > 1u && comm_->check_device_error() != SPULE_OK) {
        err = "RDMA doorbell device error detected during sampling";
        return false;
    }

    // 2. Global maximum per row. An empty or all-NaN shard reports -inf; on equal maxima the
    // smaller ID wins, as in a scan over the whole vocabulary.
    struct ShardMax {
        uint32_t id;
        float val;
    };
    ShardMax mine[kMaxVerifyTokens];
    ShardMax both[2 * kMaxVerifyTokens];
    for (uint32_t r = 0; r < n_rows; ++r) {
        mine[r] = ShardMax{vocab_offset_ + static_cast<uint32_t>(local_ids[r]), local_max[r]};
    }
    if (tp_size_ > 1u) {
        if (comm_->all_gather_host(mine, both, n_rows * sizeof(ShardMax)) != SPULE_OK) {
            err = "min_p candidate filter: max all_gather_host failed";
            return false;
        }
    } else {
        std::copy(mine, mine + n_rows, both);
    }
    kernels::MinPRows rows{};
    for (uint32_t r = 0; r < n_rows; ++r) {
        ShardMax g = both[r];
        if (tp_size_ > 1u) {
            const ShardMax& o = both[n_rows + r];
            if (o.val > g.val || (o.val == g.val && o.id < g.id)) g = o;
        }
        if (!sampling::min_p_max_usable(g.val, params)) {
            min_p_counts_.full += 1u;
            return true;  // every rank sees the same maxima: all fall back together
        }
        min_p_rows_[r].max_raw = g.val;
        min_p_rows_[r].best_id = g.id;
        rows.thresh[r] = sampling::min_p_candidate_threshold(g.val, params);
        rows.force[r] = (g.id >= vocab_offset_ && g.id - vocab_offset_ < local_vocab_)
                            ? static_cast<int32_t>(g.id - vocab_offset_)
                            : -1;
    }

    // 3. This shard's candidates.
    const size_t row_bytes = kMinPRowEntries * sizeof(kernels::MinPCand);
    const size_t bytes = n_rows * row_bytes;
    const size_t entries = n_rows * kMinPRowEntries;
    if (min_p_host_.size() < entries) min_p_host_.resize(entries);
    if (hipMemsetAsync(d_min_p_buf_, 0, bytes, stream_) != hipSuccess ||
        !kernels::launch_min_p_candidates(d_logits, static_cast<int>(local_vocab_), local_vocab_,
                                          static_cast<int>(n_rows), rows, vocab_offset_,
                                          kMinPCandCap, d_min_p_buf_, stream_) ||
        hipMemcpyAsync(min_p_host_.data(), d_min_p_buf_, bytes, hipMemcpyDeviceToHost,
                       stream_) != hipSuccess ||
        hipStreamSynchronize(stream_) != hipSuccess) {
        err = "min_p candidate filter: candidate kernel or D2H copy failed";
        return false;
    }

    // 4. Both shards' candidates (TP=2), then the overflow check every rank agrees on.
    const kernels::MinPCand* shards[2] = {min_p_host_.data(), nullptr};
    uint32_t n_shards = 1u;
    if (tp_size_ > 1u) {
        if (min_p_gathered_.size() < 2u * entries) min_p_gathered_.resize(2u * entries);
        if (comm_->all_gather_host(min_p_host_.data(), min_p_gathered_.data(), bytes) != SPULE_OK) {
            err = "min_p candidate filter: candidate all_gather_host failed";
            return false;
        }
        shards[0] = min_p_gathered_.data();
        shards[1] = min_p_gathered_.data() + entries;
        n_shards = 2u;
    }
    for (uint32_t sh = 0; sh < n_shards; ++sh) {
        for (uint32_t r = 0; r < n_rows; ++r) {
            if (shards[sh][r * kMinPRowEntries].id > kMinPCandCap) {
                // Too flat for the cap: sample from the full logits, now and for a while.
                min_p_counts_.full += 1u;
                min_p_counts_.overflow += 1u;
                min_p_backoff_ = kMinPBackoffCalls;
                return true;
            }
        }
    }
    if (tp_size_ == 1u || tp_rank_ == 0u) {
        for (uint32_t r = 0; r < n_rows; ++r) {
            std::vector<sampling::LogitCand>& cands = min_p_rows_[r].cands;
            cands.clear();
            for (uint32_t sh = 0; sh < n_shards; ++sh) {
                const kernels::MinPCand* blk = shards[sh] + r * kMinPRowEntries;
                const uint32_t n = blk[0].id;
                for (uint32_t i = 0; i < n; ++i) {
                    cands.push_back(sampling::LogitCand{blk[1 + i].id, blk[1 + i].logit});
                }
            }
        }
    }
    min_p_counts_.filtered += 1u;
    *use_fast = true;
    return true;
}

bool NemoChonkEngine::sample_logits(
    NemoChonkSession& session,
    const float* d_logits,
    const SpuleSamplingParams& params,
    uint32_t pos,
    uint32_t* out_token,
    std::string& err) {
    if (params.temperature <= 0.0f && params.repeat_penalty == 1.0f) {
        return argmax_gpu(d_logits, out_token, err);
    }

    const size_t local_v = local_vocab_;
    const size_t full_v = cfg_.vocab_size;
    bool fast = false;
    if (params.temperature > 0.0f) {
        if (min_p_fast_eligible(params) &&
            !gather_min_p_candidates(d_logits, 1u, params, &fast, err)) {
            return false;
        }
        step_sample_path_ = fast ? 1u : 2u;
    }
    if (!fast) {
        if (host_local_logits_.size() < local_v) {
            host_local_logits_.resize(local_v);
        }
        if (hipMemcpyAsync(host_local_logits_.data(), d_logits, local_v * sizeof(float),
                           hipMemcpyDeviceToHost, stream_) != hipSuccess ||
            hipStreamSynchronize(stream_) != hipSuccess) {
            err = "logits D2H copy failed";
            return false;
        }
        if (tp_size_ > 1u && comm_->check_device_error() != SPULE_OK) {
            err = "RDMA doorbell device error detected during sample_logits";
            return false;
        }
    }

    if (params.temperature <= 0.0f) {
        // Greedy with repeat_penalty != 1.0: apply only to local shard, then gather 2 ShardMax.
        if (params.repeat_penalty != 1.0f && !session.recent_tokens.empty()) {
            float* s0 = (tp_rank_ == 0u) ? host_local_logits_.data() : nullptr;
            float* s1 = (tp_rank_ == 1u) ? host_local_logits_.data() : nullptr;
            const size_t n0 = (tp_rank_ == 0u) ? local_v : static_cast<size_t>(vocab_offset_);
            const size_t n1 = (tp_rank_ == 1u) ? local_v : 0u;
            sampling::apply_repeat_penalty_shards(
                s0, n0, s1, n1,
                session.recent_tokens.data(), session.recent_tokens.size(),
                params.repeat_last_n, params.repeat_penalty, sampling_scratch_.rp_uniq);
        }
        uint32_t best = vocab_offset_;
        float best_v = -std::numeric_limits<float>::infinity();
        bool found_valid = false;
        for (size_t i = 0; i < local_v; ++i) {
            const float v = host_local_logits_[i];
            if (std::isnan(v)) continue;
            if (!found_valid || v > best_v) {
                best_v = v;
                best = vocab_offset_ + static_cast<uint32_t>(i);
                found_valid = true;
            }
        }
        if (!found_valid) {
            best_v = std::numeric_limits<float>::quiet_NaN();
        }
        if (tp_size_ > 1u) {
            struct ShardMax {
                uint32_t id;
                float val;
            };
            ShardMax mine{best, best_v};
            ShardMax both[2];
            if (comm_->all_gather_host(&mine, both, sizeof(ShardMax)) != SPULE_OK) {
                err = "distributed greedy repeat_penalty all_gather_host failed";
                return false;
            }
            const bool r1_wins =
                !std::isnan(both[1].val) &&
                (std::isnan(both[0].val) || both[1].val > both[0].val ||
                 (both[1].val == both[0].val && both[1].id < both[0].id));
            best = r1_wins ? both[1].id : both[0].id;
        }
        *out_token = best;
        return true;
    }

    float* shard0 = host_local_logits_.data();
    size_t n0 = local_v;
    float* shard1 = nullptr;
    size_t n1 = 0u;
    if (!fast && tp_size_ > 1u) {
        if (host_gathered_logits_.size() < full_v) {
            host_gathered_logits_.resize(full_v);
        }
        if (comm_->all_gather_host(host_local_logits_.data(), host_gathered_logits_.data(),
                                   local_v * sizeof(float)) != SPULE_OK) {
            err = "distributed stochastic sampling all_gather_host failed";
            return false;
        }
        shard0 = host_gathered_logits_.data();
        shard1 = host_gathered_logits_.data() + local_v;
        n1 = full_v - local_v;
    }

    struct SampledBcast {
        uint32_t tok = 0u;
        uint32_t rng_seeded = 0u;
        uint64_t rng_state = 0ull;
    } bcast{};

    if (tp_size_ == 1u || tp_rank_ == 0u) {
        if (fast) {
            MinPRow& mr = min_p_rows_[0];
            sampling::build_min_p_dist_from_cands(mr.cands, mr.best_id, mr.max_raw, params,
                                                  sampling_dist_);
        } else {
            sampling::apply_repeat_penalty_shards(
                shard0, n0, shard1, n1,
                session.recent_tokens.data(), session.recent_tokens.size(),
                params.repeat_last_n, params.repeat_penalty, sampling_scratch_.rp_uniq);
            sampling::build_filtered_dist(
                shard0, n0, shard1, n1, params, sampling_scratch_, sampling_dist_);
        }
        bcast.tok = coupled_sampling_
            ? sampling_dist_.draw_token(sampling::PositionNoise(session.rng_state, pos))
            : sampling_dist_.sample(session.rng_state);
        bcast.rng_seeded = session.rng_seeded ? 1u : 0u;
        bcast.rng_state = session.rng_state;
    }
    if (tp_size_ > 1u) {
        if (comm_->broadcast_host(&bcast, sizeof(bcast), 0u) != SPULE_OK) {
            err = "distributed sampling broadcast_host failed";
            return false;
        }
        session.rng_seeded = (bcast.rng_seeded != 0u);
        session.rng_state = bcast.rng_state;
    }
    *out_token = bcast.tok;
    return true;
}

bool NemoChonkEngine::verify_mtp_sampled(
    NemoChonkSession& session,
    const float* d_logits,
    const uint32_t* verify_tokens,
    uint32_t k_drafted,
    const SpuleSamplingParams& params,
    uint32_t first_pos,
    uint32_t* out_tokens,
    uint32_t* out_accepted,
    std::string& err) {
    const size_t n_verify = static_cast<size_t>(k_drafted) + 1u;
    const size_t local_v = local_vocab_;
    const size_t local_total = n_verify * local_v;
    bool fast = false;
    if (min_p_fast_eligible(params) &&
        !gather_min_p_candidates(d_logits, static_cast<uint32_t>(n_verify), params, &fast, err)) {
        return false;
    }
    step_sample_path_ = fast ? 1u : 2u;
    if (!fast) {
        if (host_local_logits_.size() < local_total) {
            host_local_logits_.resize(local_total);
        }
        if (hipMemcpyAsync(host_local_logits_.data(), d_logits, local_total * sizeof(float),
                           hipMemcpyDeviceToHost, stream_) != hipSuccess ||
            hipStreamSynchronize(stream_) != hipSuccess) {
            err = "MTP sampled verify logits D2H copy failed";
            return false;
        }
        if (tp_size_ > 1u && comm_->check_device_error() != SPULE_OK) {
            err = "RDMA doorbell device error detected during MTP sampled verify";
            return false;
        }
        if (tp_size_ > 1u) {
            const size_t gathered_total = 2u * local_total;
            if (host_gathered_logits_.size() < gathered_total) {
                host_gathered_logits_.resize(gathered_total);
            }
            if (comm_->all_gather_host(host_local_logits_.data(), host_gathered_logits_.data(),
                                       local_total * sizeof(float)) != SPULE_OK) {
                err = "distributed MTP sampled verify all_gather_host failed";
                return false;
            }
        }
    }

    struct VerifyBcast {
        uint32_t accepted = 0u;
        uint32_t rng_seeded = 0u;
        uint64_t rng_state = 0ull;
        uint32_t tokens[kMaxVerifyTokens] = {};
    } bcast{};

    if (tp_size_ == 1u || tp_rank_ == 0u) {
        const bool use_rp = (params.repeat_penalty != 1.0f);
        std::vector<uint32_t> local_recent;
        if (use_rp) {
            local_recent = session.recent_tokens;
        }

        auto row_shards = [&](size_t r, float*& s0, size_t& n0, float*& s1, size_t& n1) {
            if (tp_size_ > 1u) {
                s0 = host_gathered_logits_.data() + r * local_v;
                n0 = local_v;
                s1 = host_gathered_logits_.data() + (n_verify + r) * local_v;
                n1 = cfg_.vocab_size - local_v;
            } else {
                s0 = host_local_logits_.data() + r * local_v;
                n0 = local_v;
                s1 = nullptr;
                n1 = 0u;
            }
        };

        // Row r's target distribution into sampling_dist_ (repeat penalty over the tokens
        // accepted so far; the device-filter path is only taken without a penalty).
        auto build_row = [&](size_t r) {
            if (fast) {
                MinPRow& mr = min_p_rows_[r];
                sampling::build_min_p_dist_from_cands(mr.cands, mr.best_id, mr.max_raw, params,
                                                      sampling_dist_);
                return;
            }
            float* s0 = nullptr;
            float* s1 = nullptr;
            size_t n0 = 0u, n1 = 0u;
            row_shards(r, s0, n0, s1, n1);
            if (use_rp) {
                sampling::apply_repeat_penalty_shards(
                    s0, n0, s1, n1,
                    local_recent.data(), local_recent.size(),
                    params.repeat_last_n, params.repeat_penalty, sampling_scratch_.rp_uniq);
            }
            sampling::build_filtered_dist(
                s0, n0, s1, n1, params, sampling_scratch_, sampling_dist_);
        };

        auto row = [&](uint32_t i) -> const sampling::FilteredDist& {
            if (use_rp && i > 0u) {
                local_recent.push_back(bcast.tokens[i - 1u]);
                if (local_recent.size() > kMaxRecentTokens) {
                    local_recent.erase(local_recent.begin());
                }
            }
            build_row(i);
            return sampling_dist_;
        };
        auto is_stop = [&](uint32_t tok) { return is_stop_token(params, tok); };
        bcast.accepted =
            coupled_sampling_
                ? sampling::verify_coupled(verify_tokens + 1, k_drafted, session.rng_state,
                                           first_pos, row, is_stop, bcast.tokens)
                : sampling::verify_rejection(verify_tokens + 1, k_drafted, session.rng_state, row,
                                             is_stop, bcast.tokens);
        bcast.rng_seeded = session.rng_seeded ? 1u : 0u;
        bcast.rng_state = session.rng_state;
    }

    if (tp_size_ > 1u) {
        if (comm_->broadcast_host(&bcast, sizeof(bcast), 0u) != SPULE_OK) {
            err = "distributed MTP sampled verify broadcast_host failed";
            return false;
        }
        session.rng_seeded = (bcast.rng_seeded != 0u);
        session.rng_state = bcast.rng_state;
    }
    *out_accepted = bcast.accepted;
    for (uint32_t i = 0u; i <= bcast.accepted; ++i) {
        out_tokens[i] = bcast.tokens[i];
    }
    return true;
}

}  // namespace spule::models
