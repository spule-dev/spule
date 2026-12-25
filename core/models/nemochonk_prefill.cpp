// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "models/nemochonk_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <utility>

#include "backend.hpp"
#include "kernels/exl3_moe.hpp"
#include "kernels/vision_ops.hpp"

namespace spule::models {
using namespace detail;

namespace {

// The selection reads back what the scoring has just written: from about 20 MB on the matrix falls
// out of the GPU's caches and a prompt row costs up to twice as much.
constexpr size_t kMaxIdxScoresBytes = 16u * 1024u * 1024u;

}  // namespace

bool NemoChonkEngine::scatter_image_spans(
    float* d_cur,
    size_t chunk_off,
    int chunk_len,
    const EncodedImageSpan* img_spans,
    size_t n_img_spans,
    std::string& err) {
    if (!img_spans || n_img_spans == 0u) return true;
    const int D = static_cast<int>(cfg_.hidden_size);
    for (size_t i = 0; i < n_img_spans; ++i) {
        const EncodedImageSpan& sp = img_spans[i];
        if (!kernels::launch_scatter_image_embeds(
                d_cur, sp.d_embeds, chunk_off, chunk_len,
                sp.token_offset, sp.hm, sp.wm, D, stream_)) {
            err = "launch_scatter_image_embeds failed";
            return false;
        }
    }
    return true;
}

// Embeds a prefill chunk's tokens (plus image spans), initializes the HC streams and reads
// the first layer's input(s).
bool NemoChonkEngine::trunk_prologue(const uint32_t* host_tokens,
                                     int n_tokens,
                                     bool use_bf16_streams,
                                     const EncodedImageSpan* img_spans,
                                     size_t n_img_spans,
                                     size_t chunk_off,
                                     std::string& err) {
    const int D = static_cast<int>(cfg_.hidden_size);
    const float rms_eps = static_cast<float>(cfg_.rms_norm_eps);
    uint16_t* d_streams_bf16 = reinterpret_cast<uint16_t*>(d_streams_);
    prof_begin(PROF_EMBED_HC);
    // host_tokens == nullptr: the caller already uploaded the tokens to d_tokens_.
    if (host_tokens != nullptr &&
        hipMemcpyAsync(d_tokens_, host_tokens, static_cast<size_t>(n_tokens) * sizeof(uint32_t),
                       hipMemcpyHostToDevice, stream_) != hipSuccess) {
        prof_end();
        err = "token H2D copy failed";
        return false;
    }
    const hipError_t emb_rc = kernels::launch_exl3_embed_lookup(
        embed_, d_tokens_, static_cast<uint32_t>(n_tokens), d_cur_, stream_);
    if (emb_rc != hipSuccess) {
        prof_end();
        err = std::string("launch_exl3_embed_lookup failed: ") + hipGetErrorString(emb_rc);
        return false;
    }
    if (n_img_spans > 0u &&
        !scatter_image_spans(d_cur_, chunk_off, n_tokens, img_spans, n_img_spans, err)) {
        prof_end();
        return false;
    }
    const bool init_ok = use_bf16_streams
        ? kernels::launch_hc_init_streams_bf16(d_cur_, d_streams_bf16, n_tokens, D, stream_)
        : kernels::launch_hc_init_streams(d_cur_, d_streams_, n_tokens, D, stream_);
    if (!init_ok) {
        prof_end();
        err = "launch_hc_init_streams failed";
        return false;
    }

    // Prepare layer 0 input(s) from initial streams.
    if (!layers_.empty()) {
        const TrunkLayer& L0 = layers_[0];
        bool ok = false;
        if (use_bf16_streams) {
            ok = (L0.spec.ffn == loader::FfnType::Moe)
                ? kernels::launch_hc_read_rmsnorm_pair_bf16(
                      d_streams_bf16, L0.attn_read_w, L0.attn_norm, d_cur_,
                      L0.moe.shortcut_read_w, L0.moe.shortcut_pre_norm, d_shortcut_,
                      n_tokens, D, rms_eps, stream_)
                : kernels::launch_hc_read_rmsnorm_bf16(
                      d_streams_bf16, L0.attn_read_w, L0.attn_norm, d_cur_,
                      n_tokens, D, rms_eps, stream_);
        } else {
            ok = (L0.spec.ffn == loader::FfnType::Moe)
                ? kernels::launch_hc_read_rmsnorm_pair(
                      d_streams_, L0.attn_read_w, L0.attn_norm, d_cur_,
                      L0.moe.shortcut_read_w, L0.moe.shortcut_pre_norm, d_shortcut_,
                      n_tokens, D, rms_eps, stream_)
                : kernels::launch_hc_read_rmsnorm(
                      d_streams_, L0.attn_read_w, L0.attn_norm, d_cur_,
                      n_tokens, D, rms_eps, stream_);
        }
        if (!ok) {
            prof_end();
            err = "layer 0 HC read failed";
            return false;
        }
    }
    prof_end();
    return true;
}

// Writes a sublayer's output into the HC streams and reads the next layer's input(s), or the
// final readout + norm after the last layer.
bool NemoChonkEngine::hc_write_and_prep_next(const float* mix,
                                             const float* write_w,
                                             size_t next_il,
                                             int n_tokens,
                                             bool use_bf16_streams,
                                             std::string& err) {
    const int D = static_cast<int>(cfg_.hidden_size);
    const float rms_eps = static_cast<float>(cfg_.rms_norm_eps);
    uint16_t* d_streams_bf16 = reinterpret_cast<uint16_t*>(d_streams_);
    if (next_il < layers_.size()) {
        const TrunkLayer& Ln = layers_[next_il];
        bool ok = false;
        if (use_bf16_streams) {
            ok = (Ln.spec.ffn == loader::FfnType::Moe)
                ? kernels::launch_hc_write_read_rmsnorm_pair_bf16(
                      d_streams_bf16, mix, write_w, d_upd_,
                      Ln.attn_read_w, Ln.attn_norm, d_cur_,
                      Ln.moe.shortcut_read_w, Ln.moe.shortcut_pre_norm, d_shortcut_,
                      n_tokens, D, rms_eps, stream_)
                : kernels::launch_hc_write_read_rmsnorm_bf16(
                      d_streams_bf16, mix, write_w, d_upd_,
                      Ln.attn_read_w, Ln.attn_norm, d_cur_,
                      n_tokens, D, rms_eps, stream_);
        } else {
            ok = (Ln.spec.ffn == loader::FfnType::Moe)
                ? kernels::launch_hc_write_read_rmsnorm_pair(
                      d_streams_, mix, write_w, d_upd_,
                      Ln.attn_read_w, Ln.attn_norm, d_cur_,
                      Ln.moe.shortcut_read_w, Ln.moe.shortcut_pre_norm, d_shortcut_,
                      n_tokens, D, rms_eps, stream_)
                : kernels::launch_hc_write_read_rmsnorm(
                      d_streams_, mix, write_w, d_upd_,
                      Ln.attn_read_w, Ln.attn_norm, d_cur_,
                      n_tokens, D, rms_eps, stream_);
        }
        if (!ok) {
            err = "HC write+read_next failed at layer " + std::to_string(next_il);
            return false;
        }
        return true;
    }
    const bool ok = use_bf16_streams
        ? kernels::launch_hc_write_read_rmsnorm_bf16(
              d_streams_bf16, mix, write_w, d_upd_,
              d_final_read_w_, d_final_norm_, d_cur_,
              n_tokens, D, rms_eps, stream_)
        : kernels::launch_hc_write_read_rmsnorm(
              d_streams_, mix, write_w, d_upd_,
              d_final_read_w_, d_final_norm_, d_cur_,
              n_tokens, D, rms_eps, stream_);
    if (!ok) {
        err = "final HC write+readout+norm failed";
        return false;
    }
    return true;
}

// One GDP mixer over a prefill chunk: q/k/v/gate projections, conv1d + chunkwise recurrence +
// gated norm, and o_proj into d_upd_ (a partial sum under TP).
bool NemoChonkEngine::run_gdp_mixer_chunk(const TrunkLayer& L,
                                          size_t il,
                                          NemoChonkSession& session,
                                          int n_tokens,
                                          bool record_gdp_steps,
                                          std::string& err,
                                          int abs_pos0) {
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
    strix_trellis::DeviceWeights dw_o{};
    const bool use_o_pretransform =
        !record_gdp_steps && n_tokens >= 256 && v_hd == 64 && (H_gdp > 0) &&
        ((H_gdp & 1) == 0) && d_strix_ws_ != nullptr &&
        (static_cast<size_t>(n_tokens) * g_dim * 2u <= strix_ws_bytes_) &&
        strix_trellis::get_device_weights(L.gdp.o_proj, dw_o) &&
        dw_o.input == g_dim && dw_o.output == D &&
        strix_trellis::linear_pretransformed_no_partial(dw_o, n_tokens);
    bool gdp_qkv_bf16 = false;
    prof_begin(PROF_GDP_DENSE);
    {
        const strix_weights ws[4] = {
            L.gdp.q_proj, L.gdp.k_proj, L.gdp.v_proj, L.gdp.o_gate_proj};
        float* outs[4] = {d_q_, d_k_, d_v_, d_gate_};
        const int odims[4] = {q_dim, k_dim, v_dim, g_dim};
        if (!run_dense_exl3_batch(ws, outs, odims, 4, d_cur_, n_tokens, D, err,
                                  use_o_pretransform ? &gdp_qkv_bf16 : nullptr)) {
            prof_end();
            return false;
        }
        if (gdp_qkv_bf16) dump_gdp_bf16_ = true;
    }
    if (!kernels::launch_f16_linear_dual(L.gdp.decay_beta_f16, d_cur_, d_alpha_, d_beta_,
                                         n_tokens, D, H_gdp, H_gdp * P, stream_)) {
        prof_end();
        err = "GDP decay/beta projections failed";
        return false;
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
    if (record_gdp_steps) {
        if (!kernels::launch_gdp_conv1d_silu(
                d_q_, d_k_, d_v_, L.gdp.conv1d_w,
                session.gdp_conv_state[L.gdp_slot], d_gdp_mixed_,
                n_tokens, q_dim, k_dim, v_dim, static_cast<int>(cfg_.conv_kernel_size),
                true, stream_, step_conv_ptr, step_mixed_ptr) ||
            !kernels::launch_gdp_recurrence(
                d_gdp_mixed_, d_alpha_, d_beta_, L.gdp.ssm_a, L.gdp.dt_bias,
                session.gdp_ssm_state[L.gdp_slot], d_gdp_out_,
                n_tokens, H_gdp, d_state, v_hd, P, decay_min,
                true, stream_, step_ssm_ptr, nullptr,
                true, step_alpha_ptr, step_beta_ptr) ||
            !kernels::launch_gdp_gate_rmsnorm(
                d_gdp_out_, d_gate_, L.gdp.o_norm,
                n_tokens, H_gdp, v_hd, rms_eps, stream_)) {
            prof_end();
            err = "GDP conv/recurrence/gate failed at layer " + std::to_string(il);
            return false;
        }
    } else {
        // Sub-batch conv1d + chunkwise WY recurrence + gate_rmsnorm so d_gdp_mixed_ and
        // gdp_chunk_scratch_ (~17 MB combined) stay resident in the 32 MB MALL cache.
        // When use_o_pretransform is active, reuse d_gdp_out_ (768 KiB L2-resident) and
        // fuse gate_rmsnorm + o_proj suh + H128 directly into d_strix_ws_ FP16.
        const int gdp_sub_tile = gdp_tile_tokens();
        // Armed prefix forks inside this range: a sub-tile ends at each of their positions,
        // and the state after it is copied out (arm_prefix_forks).
        int cuts[kMaxPrefixForks];
        size_t n_cuts = 0;
        if (gdp_caps_live_ && abs_pos0 >= 0) {
            for (const PrefixFork& f : armed_forks_) {
                const int64_t c = static_cast<int64_t>(f.pos) - abs_pos0;
                if (c > 0 && c <= n_tokens && n_cuts < kMaxPrefixForks) cuts[n_cuts++] = static_cast<int>(c);
            }
        }
        size_t next_cut = 0;
        for (int t_off = 0; t_off < n_tokens;) {
            int sub_n = std::min(gdp_sub_tile, n_tokens - t_off);
            if (next_cut < n_cuts && cuts[next_cut] < t_off + sub_n) sub_n = cuts[next_cut] - t_off;
            const float* sub_alpha = d_alpha_ + static_cast<size_t>(t_off) * H_gdp;
            const float* sub_beta = d_beta_ + static_cast<size_t>(t_off) * H_gdp * P;
            float* sub_out = use_o_pretransform
                ? d_gdp_out_
                : (d_gdp_out_ + static_cast<size_t>(t_off) * g_dim);
            const bool conv_ok = gdp_qkv_bf16
                ? kernels::launch_gdp_conv1d_silu_bf16(
                      reinterpret_cast<const uint16_t*>(d_q_) + static_cast<size_t>(t_off) * q_dim,
                      reinterpret_cast<const uint16_t*>(d_k_) + static_cast<size_t>(t_off) * k_dim,
                      reinterpret_cast<const uint16_t*>(d_v_) + static_cast<size_t>(t_off) * v_dim,
                      L.gdp.conv1d_w, session.gdp_conv_state[L.gdp_slot], d_gdp_mixed_,
                      sub_n, q_dim, k_dim, v_dim, static_cast<int>(cfg_.conv_kernel_size),
                      true, stream_)
                : kernels::launch_gdp_conv1d_silu(
                      d_q_ + static_cast<size_t>(t_off) * q_dim,
                      d_k_ + static_cast<size_t>(t_off) * k_dim,
                      d_v_ + static_cast<size_t>(t_off) * v_dim,
                      L.gdp.conv1d_w, session.gdp_conv_state[L.gdp_slot], d_gdp_mixed_,
                      sub_n, q_dim, k_dim, v_dim, static_cast<int>(cfg_.conv_kernel_size),
                      true, stream_);
            const bool rec_ok = conv_ok && kernels::launch_gdp_recurrence(
                d_gdp_mixed_, sub_alpha, sub_beta, L.gdp.ssm_a, L.gdp.dt_bias,
                session.gdp_ssm_state[L.gdp_slot], sub_out,
                sub_n, H_gdp, d_state, v_hd, P, decay_min,
                true, stream_, nullptr, &gdp_chunk_scratch_);
            bool gate_ok = false;
            if (rec_ok) {
                if (use_o_pretransform) {
                    const void* sub_gate_ptr = gdp_qkv_bf16
                        ? static_cast<const void*>(
                              reinterpret_cast<const uint16_t*>(d_gate_) +
                              static_cast<size_t>(t_off) * g_dim)
                        : static_cast<const void*>(
                              d_gate_ + static_cast<size_t>(t_off) * g_dim);
                    void* sub_pre_f16 =
                        static_cast<char*>(d_strix_ws_) + static_cast<size_t>(t_off) * g_dim * 2u;
                    gate_ok = kernels::launch_gdp_gate_rmsnorm_pretransform(
                        sub_out, sub_gate_ptr, gdp_qkv_bf16, L.gdp.o_norm,
                        dw_o.suh, sub_pre_f16, sub_n, H_gdp, v_hd, rms_eps, stream_);
                } else {
                    gate_ok = kernels::launch_gdp_gate_rmsnorm(
                        sub_out, d_gate_ + static_cast<size_t>(t_off) * g_dim, L.gdp.o_norm,
                        sub_n, H_gdp, v_hd, rms_eps, stream_);
                }
            }
            if (!gate_ok) {
                prof_end();
                err = "GDP conv/recurrence/gate failed at layer " + std::to_string(il);
                return false;
            }
            t_off += sub_n;
            if (next_cut < n_cuts && cuts[next_cut] == t_off) {
                if (!capture_gdp_state(L, session, static_cast<uint32_t>(abs_pos0 + t_off), err)) {
                    prof_end();
                    return false;
                }
                ++next_cut;
            }
        }
    }
    prof_end();
    prof_begin(PROF_GDP_DENSE);
    bool o_ok = false;
    if (use_o_pretransform) {
        const hipError_t orc = strix_trellis::launch_linear_pretransformed(
            dw_o, d_strix_ws_, d_upd_, n_tokens, d_strix_ws_, stream_, 1.0f, 0.0f);
        if (orc != hipSuccess) {
            err = std::string("GDP o_proj pretransformed failed: ") + hipGetErrorString(orc);
        } else {
            o_ok = true;
        }
    } else {
        o_ok = run_dense_exl3(L.gdp.o_proj, d_gdp_out_, d_upd_, n_tokens, g_dim, D, err);
    }
    prof_end();
    return o_ok;
}

bool NemoChonkEngine::capture_gdp_state(const TrunkLayer& L, const NemoChonkSession& src,
                                        uint32_t pos, std::string& err) {
    const size_t conv_elems = static_cast<size_t>(cfg_.conv_kernel_size - 1u) * gdp_channels_;
    const size_t ssm_elems =
        static_cast<size_t>(local_gdp_heads_) * cfg_.qk_head_dim * cfg_.v_head_dim;
    for (const PrefixFork& f : armed_forks_) {
        if (f.pos != pos) continue;
        if (hipMemcpyAsync(f.dst->gdp_conv_state[L.gdp_slot], src.gdp_conv_state[L.gdp_slot],
                           conv_elems * sizeof(float), hipMemcpyDeviceToDevice, stream_) != hipSuccess ||
            hipMemcpyAsync(f.dst->gdp_ssm_state[L.gdp_slot], src.gdp_ssm_state[L.gdp_slot],
                           ssm_elems * sizeof(float), hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
            err = "prefix fork GDP state copy failed";
            return false;
        }
    }
    return true;
}

bool NemoChonkEngine::forward_trunk_chunk(
    NemoChonkSession& session,
    const uint32_t* host_tokens,
    int n_tokens,
    bool compute_logits,
    bool all_logits,
    bool record_gdp_steps,
    float* d_logits_out,
    float* d_hidden_out,
    std::string& err,
    const EncodedImageSpan* img_spans,
    size_t n_img_spans,
    size_t chunk_off) {
    const int D = static_cast<int>(cfg_.hidden_size);
    const float rms_eps = static_cast<float>(cfg_.rms_norm_eps);
    const float clamp_scale = static_cast<float>(cfg_.squared_relu_tanh_clamp_scale);
    const int pos0 = static_cast<int>(session.pos);

    const bool use_bf16_streams = (n_tokens > kMaxVerifyTokens) && ((D & 7) == 0) && (D <= kernels::kHcBf16MaxHidden);
    uint16_t* d_streams_bf16 = reinterpret_cast<uint16_t*>(d_streams_);

    if (!trunk_prologue(host_tokens, n_tokens, use_bf16_streams, img_spans, n_img_spans,
                        chunk_off, err)) {
        return false;
    }

    auto write_and_prep_next = [&](const float* mix, const float* write_w, size_t next_il) -> bool {
        return hc_write_and_prep_next(mix, write_w, next_il, n_tokens, use_bf16_streams, err);
    };

    // SPULE_DUMP_DIR: per block the mixer output ("mix") and FFN output ("ffn", both after the
    // AllReduce) and the next block's normed input or the final normed hidden state ("x").
    // forward_trunk_chunk runs prefill chunks only, so every chunk of a prompt is dumped (also a
    // last chunk of one token). Rank 0 writes the per-block files, every rank its logits shard.
    dump_cur_.clear();
    dump_gdp_bf16_ = false;
    if (!dump_dir_.empty() && !record_gdp_steps && !dump_begin(pos0, n_tokens, err)) {
        return false;
    }
    auto dumping = [&](size_t il) -> bool {
        return !dump_cur_.empty() && tp_rank_ == 0u &&
               (dump_blocks_ < 0 || il < static_cast<size_t>(dump_blocks_));
    };
    // Routing goes out on every rank: the router runs replicated, and its picks must agree.
    auto dumping_routing = [&](size_t il) -> bool {
        return !dump_cur_.empty() && (dump_blocks_ < 0 || il < static_cast<size_t>(dump_blocks_));
    };
    auto dump_block = [&](size_t il, const char* what, const float* d_src) -> bool {
        return !dumping(il) ||
               dump_rows("b" + std::to_string(il) + "." + what, d_src, n_tokens, D, pos0, 0, err);
    };

    if (record_gdp_steps &&
        (n_tokens > kMaxVerifyTokens || !d_step_conv_ || !d_step_ssm_ ||
         (n_tokens > 2 && (!d_step_mixed_ || !d_step_alpha_ || !d_step_beta_)))) {
        err = "record_gdp_steps invalid n_tokens or unallocated rollback buffers";
        return false;
    }
    const size_t ar_elem_bytes = rdma_wire_bf16_ ? sizeof(uint16_t) : sizeof(float);
    // Gate TP=2 prefill overlap so d_upd_ uses the blocking host-QP path (never racing two
    // non-blocking GPU-doorbell kernels on stream_ and aux_stream_ for small 9..21 token chunks).
    const bool upd_uses_doorbell =
        (tp_size_ > 1u) && comm_->supports_graph_capture() &&
        (static_cast<size_t>(n_tokens) * static_cast<size_t>(D) * ar_elem_bytes <=
         comm_->graph_max_bytes());
    for (size_t il = 0; il < layers_.size(); ++il) {
        const TrunkLayer& L = layers_[il];
        const bool tp_prefill_overlap =
            (tp_size_ > 1u) && (n_tokens > kMaxVerifyTokens) &&
            (L.spec.ffn == loader::FfnType::Moe) && aux_stream_enabled() && !upd_uses_doorbell;
        // Block inputs for a replay: streams, normed attention input and MoE shortcut input.
        if (dumping(il) &&
            (!dump_streams("b" + std::to_string(il) + ".s0", use_bf16_streams, n_tokens, pos0, err) ||
             !dump_block(il, "in", d_cur_) ||
             (L.spec.ffn == loader::FfnType::Moe && !dump_block(il, "sc", d_shortcut_)))) {
            return false;
        }
        if (L.spec.mixer == loader::MixerType::Gdp) {
            if (!run_gdp_mixer_chunk(L, il, session, n_tokens, record_gdp_steps, err, pos0)) {
                return false;
            }
            if (tp_size_ > 1u && !tp_prefill_overlap) {
                if (L.spec.ffn == loader::FfnType::Moe) {
                    if (!launch_moe_routed_branch(L.moe, d_shortcut_, n_tokens, L.moe_slot, false,
                                                  err, false)) {
                        return false;
                    }
                    const size_t latent = static_cast<size_t>(cfg_.moe_expert_latent_dim);
                    if (!all_reduce_pair_checked(d_upd_, static_cast<size_t>(n_tokens) * D,
                                                 d_latent_out_, static_cast<size_t>(n_tokens) * latent,
                                                 "prefill_gdp_moe_pair", err)) {
                        return false;
                    }
                } else {
                    if (!all_reduce_pair_checked(d_upd_, static_cast<size_t>(n_tokens) * D,
                                                 nullptr, 0u, "prefill_gdp_o_proj", err)) {
                        return false;
                    }
                }
            }
        } else {
            if (!run_mqa_block(L.mqa, d_cur_, session.mqa_cache[L.mqa_slot],
                               d_upd_, pos0, n_tokens, static_cast<int>(cfg_.dsa_topk),
                               false, err, tp_prefill_overlap)) {
                return false;
            }
        }

        if (!tp_prefill_overlap && !dump_block(il, "mix", d_upd_)) {
            return false;
        }

        if (tp_prefill_overlap) {
            // Overlap mixer o_proj AllReduce behind routed MoE on aux_stream_, then overlap
            // routed latent AllReduce behind HC + shared_w1/w2 on stream_.
            const int E = static_cast<int>(cfg_.num_routed_experts);
            const int top_k = static_cast<int>(cfg_.num_experts_per_tok);
            const int latent = static_cast<int>(cfg_.moe_expert_latent_dim);
            const int routed_up_in = static_cast<int>(local_routed_up_in_);
            const int moe_h = static_cast<int>(local_moe_h_);
            const float routed_scale = static_cast<float>(cfg_.moe_routed_scale);
            const bool bias_on_logits = (cfg_.moe_router_bias_space == "logit");

            if (!run_dense_exl3(L.moe.routed_down, d_shortcut_, d_latent_in_,
                                n_tokens, D, latent, err)) {
                return false;
            }

            AuxJoinGuard aux_guard{stream_, aux_stream_, ev_join_, false, false};
            if (hipEventRecord(ev_fork_, stream_) != hipSuccess ||
                hipStreamWaitEvent(aux_stream_, ev_fork_, 0) != hipSuccess) {
                err = "prefill TP MoE aux-stream fork failed";
                return false;
            }
            aux_guard.active = true;
            if (!kernels::launch_f16_linear(L.moe.gate_f16, d_shortcut_, d_router_logits_,
                                            n_tokens, D, E, false, aux_stream_) ||
                !kernels::launch_moe_route_topk(d_router_logits_, L.moe.router_biases,
                                                d_moe_ids_, d_moe_w_, n_tokens, E, top_k,
                                                bias_on_logits, true, routed_scale, aux_stream_)) {
                err = "prefill TP MoE aux router launch failed";
                return false;
            }
            kernels::Exl3MoeParams mp{};
            mp.w1_bank = &L.moe.w1_bank;
            mp.w2_bank = &L.moe.w2_bank;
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
            const hipError_t moe_rc = kernels::launch_exl3_moe(mp, aux_stream_);
            if (moe_rc != hipSuccess) {
                err = std::string("prefill TP aux launch_exl3_moe failed: ") +
                      hipGetErrorString(moe_rc);
                return false;
            }

            const char* o_tag = (L.spec.mixer == loader::MixerType::Gdp)
                ? "prefill_gdp_o_proj"
                : "prefill_mqa_o_proj";
            if (!all_reduce_pair_checked(d_upd_, static_cast<size_t>(n_tokens) * D,
                                         nullptr, 0u, o_tag, err) ||
                !dump_block(il, "mix", d_upd_)) {
                return false;
            }

            const bool hc_mid_ok = use_bf16_streams
                ? kernels::launch_hc_write_read_rmsnorm_bf16(
                      d_streams_bf16, L.attn_mix, L.attn_write_w, d_upd_,
                      L.ffn_read_w, L.ffn_norm, d_cur_, n_tokens, D, rms_eps, stream_)
                : kernels::launch_hc_write_read_rmsnorm(
                      d_streams_, L.attn_mix, L.attn_write_w, d_upd_,
                      L.ffn_read_w, L.ffn_norm, d_cur_, n_tokens, D, rms_eps, stream_);
            if (!hc_mid_ok) {
                err = "HC attn_write+ffn_read failed at layer " + std::to_string(il);
                return false;
            }
            if (!dump_block(il, "fin", d_cur_)) return false;
            if (!run_fused_ffn_pair(L.moe.shared_w1, L.moe.shared_w2, d_cur_, d_upd_,
                                    n_tokens, D, moe_h, D, clamp_scale, 0.0f, err)) {
                return false;
            }

            if (!all_reduce_pair_checked(d_latent_out_, static_cast<size_t>(n_tokens) * latent,
                                         nullptr, 0u, "prefill_moe_latent", err, true)) {
                return false;
            }
            if (hipEventRecord(ev_join_, aux_stream_) != hipSuccess) {
                err = "prefill TP MoE aux-stream join record failed";
                return false;
            }
            aux_guard.mark_recorded();
            if (hipStreamWaitEvent(stream_, ev_join_, 0) != hipSuccess) {
                err = "prefill TP MoE aux-stream join wait failed";
                return false;
            }
            aux_guard.disarm();

            if (!kernels::launch_rmsnorm_slice(
                    d_latent_out_, L.moe.routed_norm, d_latent_shard_,
                    n_tokens, latent, static_cast<int>(tp_rank_ * local_routed_up_in_),
                    routed_up_in, rms_eps, stream_) ||
                !run_dense_exl3(L.moe.routed_up, d_latent_shard_, d_upd_,
                                n_tokens, routed_up_in, D, err, true, 1.0f)) {
                if (err.empty()) err = "prefill TP MoE post-reduce failed";
                return false;
            }
            if (!all_reduce_pair_checked(d_upd_, static_cast<size_t>(n_tokens) * D,
                                         nullptr, 0u, "prefill_moe_out", err) ||
                !dump_block(il, "ffn", d_upd_) ||
                (dumping_routing(il) && !dump_routing("b" + std::to_string(il), n_tokens, pos0, err))) {
                return false;
            }
            if (!write_and_prep_next(L.ffn_mix, L.ffn_write_w, il + 1) ||
                !dump_block(il, "x", d_cur_)) {
                return false;
            }
            continue;
        }

        if (L.spec.ffn == loader::FfnType::None) {
            prof_begin(PROF_EMBED_HC);
            const bool ok = write_and_prep_next(L.attn_mix, L.attn_write_w, il + 1);
            prof_end();
            if (!ok || !dump_block(il, "x", d_cur_)) return false;
            continue;
        }

        prof_begin(PROF_EMBED_HC);
        const bool hc_mid_ok = use_bf16_streams
            ? kernels::launch_hc_write_read_rmsnorm_bf16(
                  d_streams_bf16, L.attn_mix, L.attn_write_w, d_upd_,
                  L.ffn_read_w, L.ffn_norm, d_cur_, n_tokens, D, rms_eps, stream_)
            : kernels::launch_hc_write_read_rmsnorm(
                  d_streams_, L.attn_mix, L.attn_write_w, d_upd_,
                  L.ffn_read_w, L.ffn_norm, d_cur_, n_tokens, D, rms_eps, stream_);
        if (!hc_mid_ok) {
            prof_end();
            err = "HC attn_write+ffn_read failed at layer " + std::to_string(il);
            return false;
        }
        prof_end();
        if (!dump_block(il, "fin", d_cur_)) return false;

        if (L.spec.ffn == loader::FfnType::Dense) {
            prof_begin(PROF_DENSE_FFN);
            const int n_ff = static_cast<int>(local_n_ff_);
            if (!run_fused_ffn_pair(L.dense_w1, L.dense_w2, d_cur_, d_upd_,
                                    n_tokens, D, n_ff, D, clamp_scale, 0.0f, err)) {
                prof_end();
                return false;
            }
            prof_end();
            if (!all_reduce_pair_checked(d_upd_, static_cast<size_t>(n_tokens) * D,
                                         nullptr, 0u, "prefill_dense_ffn", err)) {
                return false;
            }
        } else if (tp_size_ > 1u && L.spec.mixer == loader::MixerType::Gdp) {
            // d_latent_out_ was already computed & reduced with GDP o_proj above.
            const int latent = static_cast<int>(cfg_.moe_expert_latent_dim);
            const int routed_up_in = static_cast<int>(local_routed_up_in_);
            const int moe_h = static_cast<int>(local_moe_h_);
            prof_begin(PROF_MOE_ROUTER_SHARED);
            if (!kernels::launch_rmsnorm_slice(
                    d_latent_out_, L.moe.routed_norm, d_latent_shard_,
                    n_tokens, latent, static_cast<int>(tp_rank_ * local_routed_up_in_),
                    routed_up_in, rms_eps, stream_) ||
                !run_dense_exl3(L.moe.routed_up, d_latent_shard_, d_upd_, n_tokens, routed_up_in, D, err) ||
                !run_fused_ffn_pair(L.moe.shared_w1, L.moe.shared_w2, d_cur_, d_upd_,
                                    n_tokens, D, moe_h, D, clamp_scale, 1.0f, err)) {
                prof_end();
                if (err.empty()) err = "prefill TP MoE post-reduce failed";
                return false;
            }
            prof_end();
            if (!all_reduce_pair_checked(d_upd_, static_cast<size_t>(n_tokens) * D,
                                         nullptr, 0u, "prefill_moe_out", err)) {
                return false;
            }
        } else {
            if (!run_moe_block(L.moe, d_cur_, d_shortcut_, d_upd_, n_tokens, err, L.moe_slot, false)) {
                return false;
            }
        }

        if (!dump_block(il, "ffn", d_upd_) ||
            (L.spec.ffn == loader::FfnType::Moe && dumping_routing(il) &&
             !dump_routing("b" + std::to_string(il), n_tokens, pos0, err))) {
            return false;
        }
        prof_begin(PROF_EMBED_HC);
        const bool ok = write_and_prep_next(L.ffn_mix, L.ffn_write_w, il + 1);
        prof_end();
        if (!ok || !dump_block(il, "x", d_cur_)) return false;
    }

    // Save last hidden state for MTP.
    if (hipMemcpyAsync(session.d_last_hidden,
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
        const bool ok = run_dense_exl3(lm_head_, h_src, d_logits_out,
                                       n_out, D, static_cast<int>(local_vocab_), err,
                                       d_logits_out != session.d_last_logits);
        prof_end();
        if (!ok) {
            return false;
        }
    }
    if (!dump_cur_.empty()) {
        const bool ok = dump_chunk_logits(pos0, n_tokens, err) &&
                        dump_chunk_meta(pos0, n_tokens, use_bf16_streams, err);
        dump_cur_.clear();
        if (!ok) return false;
    }

    session.pos += static_cast<uint32_t>(n_tokens);
    return true;
}

bool NemoChonkEngine::dump_begin(int pos0, int n_tokens, std::string& err) {
    const std::filesystem::path rank_dir =
        std::filesystem::path(dump_dir_) / ("r" + std::to_string(tp_rank_));
    std::error_code ec;
    // A process starts a fresh rank directory: chunk names restart at c0000 and the index files
    // are appended to, so dumps of an earlier run would mix with this one.
    if (dump_seq_ == 0u && std::filesystem::exists(rank_dir, ec) &&
        !std::filesystem::is_empty(rank_dir, ec)) {
        err = "SPULE_DUMP_DIR: " + rank_dir.string() + " is not empty (use a new directory per run)";
        return false;
    }
    char name[64];
    std::snprintf(name, sizeof(name), "c%04u_p%d_n%d", dump_seq_++, pos0, n_tokens);
    const std::filesystem::path dir = rank_dir / name;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        err = "SPULE_DUMP_DIR: cannot create " + dir.string() + ": " + ec.message();
        return false;
    }
    dump_cur_ = dir.string();
    return true;
}

bool NemoChonkEngine::dump_rows(const std::string& tag, const float* d_src, int rows, int cols,
                                int row0, int col0, std::string& err) {
    if (dump_cur_.empty() || rows <= 0 || cols <= 0) return true;
    std::vector<float> host(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    if (hipStreamSynchronize(stream_) != hipSuccess ||
        hipMemcpy(host.data(), d_src, host.size() * sizeof(float), hipMemcpyDeviceToHost) !=
            hipSuccess) {
        err = "SPULE_DUMP_DIR: D2H copy failed for " + tag;
        return false;
    }
    return dump_host(tag, host.data(), rows, cols, row0, col0, err);
}

// The HC streams [n_tokens, 3 * D] as float32 (BF16 streams widened exactly).
bool NemoChonkEngine::dump_streams(const std::string& tag, bool bf16, int n_tokens, int pos0,
                                   std::string& err) {
    const int cols = 3 * static_cast<int>(cfg_.hidden_size);
    if (!bf16) return dump_rows(tag, d_streams_, n_tokens, cols, pos0, 0, err);
    const size_t n = static_cast<size_t>(n_tokens) * static_cast<size_t>(cols);
    std::vector<uint16_t> raw(n);
    if (hipStreamSynchronize(stream_) != hipSuccess ||
        hipMemcpy(raw.data(), d_streams_, n * sizeof(uint16_t), hipMemcpyDeviceToHost) != hipSuccess) {
        err = "SPULE_DUMP_DIR: D2H copy failed for " + tag;
        return false;
    }
    std::vector<float> host(n);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t u = static_cast<uint32_t>(raw[i]) << 16;
        std::memcpy(&host[i], &u, sizeof(float));
    }
    return dump_host(tag, host.data(), n_tokens, cols, pos0, 0, err);
}

// The MoE routing of the block just run: expert ids (as floats) and weights, [n_tokens, top_k].
bool NemoChonkEngine::dump_routing(const std::string& pfx, int n_tokens, int pos0, std::string& err) {
    const int k = static_cast<int>(cfg_.num_experts_per_tok);
    const size_t n = static_cast<size_t>(n_tokens) * static_cast<size_t>(k);
    std::vector<int32_t> ids(n);
    if (hipStreamSynchronize(stream_) != hipSuccess ||
        hipMemcpy(ids.data(), d_moe_ids_, n * sizeof(int32_t), hipMemcpyDeviceToHost) != hipSuccess) {
        err = "SPULE_DUMP_DIR: D2H copy failed for " + pfx + ".ids";
        return false;
    }
    std::vector<float> host(n);
    for (size_t i = 0; i < n; ++i) host[i] = static_cast<float>(ids[i]);
    return dump_host(pfx + ".ids", host.data(), n_tokens, k, pos0, 0, err) &&
           dump_rows(pfx + ".rw", d_moe_w_, n_tokens, k, pos0, 0, err);
}

bool NemoChonkEngine::dump_host(const std::string& tag, const float* host, int rows, int cols,
                                int row0, int col0, std::string& err) {
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    const std::string path = dump_cur_ + "/" + tag + ".f32";
    FILE* f = std::fopen(path.c_str(), "wb");
    bool ok = (f != nullptr) && std::fwrite(host, sizeof(float), n, f) == n;
    if (f != nullptr && std::fclose(f) != 0) ok = false;
    FILE* idx = ok ? std::fopen((dump_cur_ + "/index.tsv").c_str(), "a") : nullptr;
    ok = (idx != nullptr) &&
         std::fprintf(idx, "%s\t%d\t%d\t%d\t%d\n", tag.c_str(), rows, cols, row0, col0) > 0;
    if (idx != nullptr && std::fclose(idx) != 0) ok = false;
    if (!ok) {
        err = "SPULE_DUMP_DIR: write failed for " + path;
        return false;
    }
    return true;
}

// Logits of the chunk's last rows (at most 64) from the final normed hidden state in d_cur_; under
// TP each rank writes its vocabulary shard (col0 = its first vocabulary id).
bool NemoChonkEngine::dump_chunk_logits(int pos0, int n_tokens, std::string& err) {
    constexpr int kDumpLogitRows = 64;
    const int rows = std::min(n_tokens, kDumpLogitRows);
    const int D = static_cast<int>(cfg_.hidden_size);
    const int V = static_cast<int>(local_vocab_);
    if (d_dump_logits_ == nullptr &&
        !alloc_dev(d_dump_logits_, static_cast<size_t>(kDumpLogitRows) * local_vocab_, false, err)) {
        return false;
    }
    if (!run_dense_exl3(lm_head_, d_cur_ + static_cast<size_t>(n_tokens - rows) * D,
                        d_dump_logits_, rows, D, V, err, false)) {
        return false;
    }
    return dump_rows("logits", d_dump_logits_, rows, V, pos0 + n_tokens - rows,
                     static_cast<int>(tp_rank_ * local_vocab_), err);
}

// The chunk's token ids ("tokens", [n_tokens, 1]) and the numeric modes it ran with ("mode", one
// row: BF16 streams, BF16 GDP projections, FP8 KV cache), so the reference can check the prompt and
// mirror the modes instead of guessing them.
bool NemoChonkEngine::dump_chunk_meta(int pos0, int n_tokens, bool bf16_streams, std::string& err) {
    std::vector<uint32_t> toks(static_cast<size_t>(n_tokens));
    if (hipStreamSynchronize(stream_) != hipSuccess ||
        hipMemcpy(toks.data(), d_tokens_, toks.size() * sizeof(uint32_t), hipMemcpyDeviceToHost) !=
            hipSuccess) {
        err = "SPULE_DUMP_DIR: D2H copy failed for tokens";
        return false;
    }
    std::vector<float> host(toks.size());
    for (size_t i = 0; i < toks.size(); ++i) host[i] = static_cast<float>(toks[i]);
    const float mode[3] = {bf16_streams ? 1.0f : 0.0f, dump_gdp_bf16_ ? 1.0f : 0.0f,
                           kv_fp8_ ? 1.0f : 0.0f};
    return dump_host("tokens", host.data(), n_tokens, 1, pos0, 0, err) &&
           dump_host("mode", mode, 1, 3, pos0, 0, err);
}

// ---------------------------------------------------------------------------------------------
// Dual micro-batch TP prefill.
//
// A TP=2 prefill chunk is split into two micro-batches A (first rows) and B (the rest). Each runs
// the same per-layer work as the TP path of forward_trunk_chunk, but stops at every AllReduce. The
// host then interleaves them one AllReduce apart:
//
//   A.phase0  B.phase0  AR(A0)  A.phase1  AR(B0)  B.phase1  AR(A1)  A.phase2  ...
//
// While the host drives one micro-batch's (blocking) AllReduce, the GPU runs the other
// micro-batch's queued compute, so the RDMA transfer hides behind it. B runs on its own stream with
// its own per-chunk buffers (dmb_b_), swapped into the engine members while its work is enqueued.
// The steps alternate on the GPU: B's step k waits for A's step k (whose mixers wrote the GDP state
// and MQA KV rows that B reads) and A's step k+1 waits for B's step k, so each step has the whole
// GPU (and the MALL) to itself. The per-token math is the same as in forward_trunk_chunk for the
// same rows.
// ---------------------------------------------------------------------------------------------

bool NemoChonkEngine::alloc_chunk_scratch(size_t N, std::string& err) {
    const size_t D = cfg_.hidden_size;
    const size_t H_gdp = local_gdp_heads_;
    const size_t P = cfg_.num_householder;
    const size_t d_q = H_gdp * cfg_.qk_head_dim;
    const size_t d_k = H_gdp * P * cfg_.qk_head_dim;
    const size_t d_v = H_gdp * P * cfg_.v_head_dim;
    const size_t d_g = H_gdp * cfg_.v_head_dim;
    const size_t mqa_q_dim = static_cast<size_t>(local_mqa_heads_) * cfg_.head_dim;
    const size_t mqa_kv_dim = static_cast<size_t>(cfg_.num_key_value_heads) * cfg_.head_dim;
    const size_t max_ff = std::max(local_n_ff_, local_moe_h_);

    const bool bf16_streams_ok = ((D & 7u) == 0u) && (D <= static_cast<uint32_t>(kernels::kHcBf16MaxHidden));
    const size_t streams_floats = bf16_streams_ok
        ? std::max<size_t>((N * 3u * D + 1u) / 2u, static_cast<size_t>(kMaxVerifyTokens) * 3u * D)
        : (N * 3u * D);
    if (!alloc_dev(d_tokens_, N, false, err) ||
        !alloc_dev(d_streams_, streams_floats, false, err) ||
        !alloc_dev(d_cur_, N * D, false, err) ||
        !alloc_dev(d_upd_, N * D, false, err) ||
        !alloc_dev(d_shortcut_, N * D, false, err) ||
        !alloc_dev(d_tmp_d_, N * D, false, err)) {
        return false;
    }
    if (h_pin_ == nullptr) {
        void* hp = nullptr;
        if (hipHostMalloc(&hp, sizeof(PinnedArgmax), hipHostMallocDefault) != hipSuccess) {
            err = "hipHostMalloc(pinned arg-max staging) failed";
            return false;
        }
        h_pin_ = static_cast<PinnedArgmax*>(hp);
    }

    // GDP scratch + chunkwise-WY WMMA workspace (sub-batched to stay inside the 32 MB MALL cache:
    // 128 tok @ TP=1 / 256 tok @ TP=2 -> ~17 MB active working set instead of 1.08 GB DRAM thrash).
    const int gdp_sub_tile = gdp_tile_tokens();
    const size_t gdp_mixed_rows = std::max<size_t>(static_cast<size_t>(gdp_sub_tile),
                                                   static_cast<size_t>(kMaxVerifyTokens));
    const int max_chunks = (gdp_sub_tile + kernels::GdpChunkScratch::kChunkTokens - 1) /
                           kernels::GdpChunkScratch::kChunkTokens;
    const size_t hc = H_gdp * static_cast<size_t>(max_chunks);
    if (!alloc_dev(d_q_, N * d_q, false, err) ||
        !alloc_dev(d_k_, N * d_k, false, err) ||
        !alloc_dev(d_v_, N * d_v, false, err) ||
        !alloc_dev(d_gate_, N * d_g, false, err) ||
        !alloc_dev(d_alpha_, N * H_gdp, false, err) ||
        !alloc_dev(d_beta_, N * H_gdp * P, false, err) ||
        !alloc_dev(d_gdp_mixed_, gdp_mixed_rows * gdp_channels_, false, err) ||
        !alloc_dev(d_gdp_out_, N * d_g, false, err) ||
        !alloc_dev(gdp_chunk_scratch_.u, hc * 48u * 64u, false, err) ||
        !alloc_dev(gdp_chunk_scratch_.w, hc * 48u * 128u, false, err) ||
        !alloc_dev(gdp_chunk_scratch_.k_t, hc * 128u * 48u, false, err) ||
        !alloc_dev(gdp_chunk_scratch_.q_d, hc * 16u * 128u, false, err) ||
        !alloc_dev(gdp_chunk_scratch_.a_qk, hc * 16u * 48u, false, err) ||
        !alloc_dev(gdp_chunk_scratch_.g_end, hc, false, err)) {
        return false;
    }
    gdp_chunk_scratch_.max_chunks = max_chunks;

    // MQA + DSA scratch
    if (!alloc_dev(d_mqa_q_, N * mqa_q_dim, false, err) ||
        !alloc_dev(d_mqa_k_, N * mqa_kv_dim, false, err) ||
        !alloc_dev(d_mqa_v_, N * mqa_kv_dim, false, err) ||
        !alloc_dev(d_mqa_out_, N * mqa_q_dim, false, err) ||
        !alloc_dev(d_idx_q_, N * cfg_.dsa_n_heads * cfg_.dsa_head_dim, false, err) ||
        !alloc_dev(d_idx_k_, N * cfg_.dsa_head_dim, false, err) ||
        !alloc_dev(d_idx_w_, N * cfg_.dsa_n_heads, false, err) ||
        !alloc_dev(d_topk_idx_, N * std::max(cfg_.dsa_topk, cfg_.mtp_dsa_topk), false, err) ||
        !alloc_dev(mqa_split_scratch_.buf, kernels::MqaSplitScratch::Elems(), false, err)) {
        return false;
    }

    // Indexer scores buffer, capped (launch_mqa_index goes in steps of the rows that fit).
    const size_t want_scores =
        std::min(kMaxIdxScoresBytes, N * static_cast<size_t>(max_context_) * sizeof(float));
    if (!ensure_idx_scores_cap(std::max<size_t>(1, want_scores / sizeof(float)), err)) {
        return false;
    }

    // Dense FFN / MoE scratch
    if (!alloc_dev(d_ffn_mid_, N * max_ff, false, err) ||
        !alloc_dev(d_router_logits_, N * cfg_.num_routed_experts, false, err) ||
        !alloc_dev(d_moe_ids_, N * cfg_.num_experts_per_tok, false, err) ||
        !alloc_dev(d_moe_w_, N * cfg_.num_experts_per_tok, false, err) ||
        !alloc_dev(d_latent_in_, N * cfg_.moe_expert_latent_dim, false, err) ||
        !alloc_dev(d_latent_out_, N * cfg_.moe_expert_latent_dim, false, err) ||
        (tp_size_ > 1u && !alloc_dev(d_latent_shard_, N * local_routed_up_in_, false, err))) {
        return false;
    }
    moe_ws_bytes_ = kernels::exl3_moe_workspace_bytes(
        static_cast<uint32_t>(N),
        cfg_.num_experts_per_tok,
        cfg_.moe_expert_latent_dim,
        local_moe_h_);
    uint8_t* moe_ws_u8 = nullptr;
    if (!alloc_dev(moe_ws_u8, moe_ws_bytes_, false, err)) return false;
    d_moe_ws_ = moe_ws_u8;
    return true;
}

void NemoChonkEngine::swap_chunk_bufs(ChunkBufs& b) noexcept {
    std::swap(stream_, b.stream);
    std::swap(d_tokens_, b.d_tokens);
    std::swap(d_streams_, b.d_streams);
    std::swap(d_cur_, b.d_cur);
    std::swap(d_upd_, b.d_upd);
    std::swap(d_shortcut_, b.d_shortcut);
    std::swap(d_tmp_d_, b.d_tmp_d);
    std::swap(d_q_, b.d_q);
    std::swap(d_k_, b.d_k);
    std::swap(d_v_, b.d_v);
    std::swap(d_gate_, b.d_gate);
    std::swap(d_alpha_, b.d_alpha);
    std::swap(d_beta_, b.d_beta);
    std::swap(d_gdp_mixed_, b.d_gdp_mixed);
    std::swap(d_gdp_out_, b.d_gdp_out);
    std::swap(gdp_chunk_scratch_, b.gdp_chunk_scratch);
    std::swap(d_mqa_q_, b.d_mqa_q);
    std::swap(d_mqa_k_, b.d_mqa_k);
    std::swap(d_mqa_v_, b.d_mqa_v);
    std::swap(d_mqa_out_, b.d_mqa_out);
    std::swap(d_idx_q_, b.d_idx_q);
    std::swap(d_idx_k_, b.d_idx_k);
    std::swap(d_idx_w_, b.d_idx_w);
    std::swap(d_topk_idx_, b.d_topk_idx);
    std::swap(d_idx_scores_, b.d_idx_scores);
    std::swap(idx_scores_cap_floats_, b.idx_scores_cap_floats);
    std::swap(mqa_split_scratch_, b.mqa_split_scratch);
    std::swap(d_ffn_mid_, b.d_ffn_mid);
    std::swap(d_router_logits_, b.d_router_logits);
    std::swap(d_moe_ids_, b.d_moe_ids);
    std::swap(d_moe_w_, b.d_moe_w);
    std::swap(d_latent_in_, b.d_latent_in);
    std::swap(d_latent_out_, b.d_latent_out);
    std::swap(d_latent_shard_, b.d_latent_shard);
    std::swap(d_moe_ws_, b.d_moe_ws);
    std::swap(moe_ws_bytes_, b.moe_ws_bytes);
    std::swap(d_strix_ws_, b.d_strix_ws);
    std::swap(strix_ws_bytes_, b.strix_ws_bytes);
}

void NemoChonkEngine::dmb_bind(bool second) noexcept {
    if (second == dmb_b_bound_) return;
    swap_chunk_bufs(dmb_b_);
    dmb_b_bound_ = second;
}

SpuleStatus NemoChonkEngine::init_dmb(std::string& err) {
    // B never holds more than half a chunk (see dmb_split).
    const size_t rows_b = static_cast<size_t>(prefill_chunk_) / 2u;
    if (hipStreamCreateWithFlags(&dmb_b_.stream, hipStreamNonBlocking) != hipSuccess ||
        hipEventCreateWithFlags(&ev_dmb_fork_, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&ev_dmb_join_, hipEventDisableTiming) != hipSuccess) {
        err = "failed to create the dual micro-batch stream/events";
        return SPULE_ERR_HIP;
    }
    for (hipEvent_t& ev : ev_dmb_step_) {
        if (hipEventCreateWithFlags(&ev, hipEventDisableTiming) != hipSuccess) {
            err = "failed to create the dual micro-batch step events";
            return SPULE_ERR_HIP;
        }
    }
    dmb_bind(true);
    bool ok = alloc_chunk_scratch(rows_b, err);
    if (ok) {
        // Same strix workspace size as the main set (held by dmb_b_ while B is bound), which
        // covers every row count up to a chunk.
        const size_t ws_bytes = dmb_b_.strix_ws_bytes;
        if (hipMalloc(&d_strix_ws_, ws_bytes) != hipSuccess) {
            (void)hipGetLastError();
            d_strix_ws_ = nullptr;
            err = "hipMalloc dual micro-batch strix workspace failed";
            ok = false;
        } else {
            strix_ws_bytes_ = ws_bytes;
            pool_bytes_ += ws_bytes;
        }
    }
    dmb_bind(false);
    return ok ? SPULE_OK : SPULE_ERR_OUT_OF_MEMORY;
}

bool NemoChonkEngine::dmb_eligible(int n_tokens) const noexcept {
    return dmb_enabled_ && n_tokens >= kDmbMinTokens;
}

int NemoChonkEngine::dmb_split(int n_tokens) const noexcept {
    // A gets ceil(n/2) rounded up to the GDP sub-tile, so its tiles line up with an unsplit chunk
    // and B keeps at most floor(n/2) rows (init_dmb sizes B's buffers for half a chunk).
    const int tile = gdp_tile_tokens();
    const int half = (n_tokens + 1) / 2;
    return std::min((half + tile - 1) / tile * tile, n_tokens - 1);
}

bool NemoChonkEngine::dmb_advance(DmbMicro& m, NemoChonkSession& session, std::string& err) {
    const int D = static_cast<int>(cfg_.hidden_size);
    const float rms_eps = static_cast<float>(cfg_.rms_norm_eps);
    const float clamp_scale = static_cast<float>(cfg_.squared_relu_tanh_clamp_scale);
    const int latent = static_cast<int>(cfg_.moe_expert_latent_dim);
    const int n = m.n;
    const size_t rows_d = static_cast<size_t>(n) * static_cast<size_t>(D);
    const bool use_bf16_streams = (n > kMaxVerifyTokens) && ((D & 7) == 0) && (D <= kernels::kHcBf16MaxHidden);
    uint16_t* d_streams_bf16 = reinterpret_cast<uint16_t*>(d_streams_);
    hipEvent_t ev_own = ev_dmb_step_[m.is_b ? 1 : 0];
    hipEvent_t ev_other = ev_dmb_step_[m.is_b ? 0 : 1];
    // Step k of B starts after step k of A (which wrote the GDP state / MQA KV rows that B's mixer
    // reads); step k+1 of A starts after step k of B, so only one micro-batch computes at a time
    // while the other one's AllReduce runs. (B's first wait is in forward_trunk_dmb.)
    if (m.steps > 0u && hipStreamWaitEvent(stream_, ev_other, 0) != hipSuccess) {
        err = "dual micro-batch step wait failed";
        return false;
    }
    ++m.steps;
    hipEvent_t trace_end = nullptr;
    if (prefill_trace_) {
        hipEvent_t t0 = trace_take_event();
        trace_end = trace_take_event();
        if (t0 != nullptr && trace_end != nullptr) {
            (void)hipEventRecord(t0, stream_);
            trace_steps_.emplace_back(trace_ev_used_ - 2u, m.is_b ? 1 : 0);
        } else {
            trace_end = nullptr;
        }
    }
    auto end_step = [&]() -> bool {
        if (trace_end != nullptr) (void)hipEventRecord(trace_end, stream_);
        if (hipEventRecord(ev_own, stream_) != hipSuccess) {
            err = "dual micro-batch step record failed";
            return false;
        }
        return true;
    };
    while (m.il < layers_.size()) {
        const size_t il = m.il;
        const TrunkLayer& L = layers_[il];
        if (m.phase == DmbPhase::Mixer) {
            if (L.spec.mixer == loader::MixerType::Gdp) {
                if (!run_gdp_mixer_chunk(L, il, session, n, false, err, m.pos0)) return false;
            } else if (!run_mqa_block(L.mqa, d_cur_, session.mqa_cache[L.mqa_slot], d_upd_,
                                      m.pos0, n, static_cast<int>(cfg_.dsa_topk), false, err,
                                      true)) {
                return false;
            }
            m.ar_a = d_upd_;
            m.ar_na = rows_d;
            m.ar_b = nullptr;
            m.ar_nb = 0u;
            m.ar_tag = "prefill_dmb_mixer";
            if (L.spec.ffn == loader::FfnType::Moe) {
                // The routed experts read the pre-mixer shortcut; their latent partial sums are
                // reduced together with the mixer output.
                if (!launch_moe_routed_branch(L.moe, d_shortcut_, n, L.moe_slot, false, err, false)) {
                    return false;
                }
                m.ar_b = d_latent_out_;
                m.ar_nb = static_cast<size_t>(n) * static_cast<size_t>(latent);
            }
            m.phase = DmbPhase::Ffn;
            return end_step();
        }
        if (m.phase == DmbPhase::Ffn) {
            if (L.spec.ffn == loader::FfnType::None) {
                if (!hc_write_and_prep_next(L.attn_mix, L.attn_write_w, il + 1, n,
                                            use_bf16_streams, err)) {
                    return false;
                }
                ++m.il;
                m.phase = DmbPhase::Mixer;
                continue;
            }
            const bool hc_mid_ok = use_bf16_streams
                ? kernels::launch_hc_write_read_rmsnorm_bf16(
                      d_streams_bf16, L.attn_mix, L.attn_write_w, d_upd_,
                      L.ffn_read_w, L.ffn_norm, d_cur_, n, D, rms_eps, stream_)
                : kernels::launch_hc_write_read_rmsnorm(
                      d_streams_, L.attn_mix, L.attn_write_w, d_upd_,
                      L.ffn_read_w, L.ffn_norm, d_cur_, n, D, rms_eps, stream_);
            if (!hc_mid_ok) {
                err = "HC attn_write+ffn_read failed at layer " + std::to_string(il);
                return false;
            }
            if (L.spec.ffn == loader::FfnType::Dense) {
                if (!run_fused_ffn_pair(L.dense_w1, L.dense_w2, d_cur_, d_upd_, n, D,
                                        static_cast<int>(local_n_ff_), D, clamp_scale, 0.0f, err)) {
                    return false;
                }
                m.ar_tag = "prefill_dmb_dense_ffn";
            } else {
                // Same order as the overlapped TP path: shared expert first, routed_up added.
                const int routed_up_in = static_cast<int>(local_routed_up_in_);
                if (!run_fused_ffn_pair(L.moe.shared_w1, L.moe.shared_w2, d_cur_, d_upd_, n, D,
                                        static_cast<int>(local_moe_h_), D, clamp_scale, 0.0f,
                                        err)) {
                    return false;
                }
                if (!kernels::launch_rmsnorm_slice(
                        d_latent_out_, L.moe.routed_norm, d_latent_shard_, n, latent,
                        static_cast<int>(tp_rank_ * local_routed_up_in_), routed_up_in, rms_eps,
                        stream_) ||
                    !run_dense_exl3(L.moe.routed_up, d_latent_shard_, d_upd_, n, routed_up_in, D,
                                    err, true, 1.0f)) {
                    if (err.empty()) err = "dual micro-batch MoE post-reduce failed";
                    return false;
                }
                m.ar_tag = "prefill_dmb_moe_out";
            }
            m.ar_a = d_upd_;
            m.ar_na = rows_d;
            m.ar_b = nullptr;
            m.ar_nb = 0u;
            m.phase = DmbPhase::PostFfn;
            return end_step();
        }
        if (!hc_write_and_prep_next(L.ffn_mix, L.ffn_write_w, il + 1, n, use_bf16_streams, err)) {
            return false;
        }
        ++m.il;
        m.phase = DmbPhase::Mixer;
    }
    // The last hc_write_and_prep_next left the final normed hidden states in d_cur_.
    if (m.d_hidden_out != nullptr &&
        hipMemcpyAsync(m.d_hidden_out + static_cast<size_t>(m.row0) * static_cast<size_t>(D),
                       d_cur_, rows_d * sizeof(float), hipMemcpyDeviceToDevice,
                       stream_) != hipSuccess) {
        err = "failed to copy dual micro-batch hidden states";
        return false;
    }
    m.done = true;
    return end_step();
}

hipEvent_t NemoChonkEngine::trace_take_event() {
    if (trace_ev_used_ == trace_ev_.size()) {
        if (trace_ev_.size() >= 4096u) return nullptr;
        hipEvent_t ev = nullptr;
        if (hipEventCreate(&ev) != hipSuccess) return nullptr;
        trace_ev_.push_back(ev);
    }
    return trace_ev_[trace_ev_used_++];
}

void NemoChonkEngine::trace_collect() {
    // Diagnostics only: the host sync per chunk removes overlap between chunks, so traced prefills
    // run slightly slower than untraced ones.
    if (hipStreamSynchronize(stream_) != hipSuccess) {
        trace_steps_.clear();
        trace_ev_used_ = 0;
        return;
    }
    for (const auto& st : trace_steps_) {
        float ms = 0.0f;
        if (hipEventElapsedTime(&ms, trace_ev_[st.first], trace_ev_[st.first + 1u]) == hipSuccess) {
            trace_step_ms_[st.second] += static_cast<double>(ms);
        }
    }
    trace_steps_.clear();
    trace_ev_used_ = 0;
}

bool NemoChonkEngine::forward_trunk_dmb(NemoChonkSession& session,
                                        const uint32_t* host_tokens,
                                        int n_tokens,
                                        bool compute_logits,
                                        float* d_logits_out,
                                        float* d_hidden_out,
                                        std::string& err,
                                        const EncodedImageSpan* img_spans,
                                        size_t n_img_spans,
                                        size_t chunk_off) {
    const int D = static_cast<int>(cfg_.hidden_size);
    const int n_a = dmb_split(n_tokens);
    if (n_tokens > static_cast<int>(prefill_chunk_) ||
        n_tokens - n_a > static_cast<int>(prefill_chunk_ / 2u)) {
        err = "dual micro-batch split exceeds the second buffer set";
        return false;
    }
    DmbMicro mb[2];
    mb[0].is_b = false;
    mb[0].row0 = 0;
    mb[0].n = n_a;
    mb[0].pos0 = static_cast<int>(session.pos);
    mb[1].is_b = true;
    mb[1].row0 = n_a;
    mb[1].n = n_tokens - n_a;
    mb[1].pos0 = static_cast<int>(session.pos) + n_a;
    mb[0].d_hidden_out = d_hidden_out;
    mb[1].d_hidden_out = d_hidden_out;

    // Leave A's buffers bound on every exit path.
    struct BindGuard {
        NemoChonkEngine* eng;
        ~BindGuard() { eng->dmb_bind(false); }
    } bind_guard{this};

    // B's stream starts after everything queued so far (earlier chunks, the MTP cache pass).
    if (hipEventRecord(ev_dmb_fork_, stream_) != hipSuccess ||
        hipStreamWaitEvent(dmb_b_.stream, ev_dmb_fork_, 0) != hipSuccess) {
        err = "dual micro-batch fork failed";
        return false;
    }
    for (DmbMicro& m : mb) {
        dmb_bind(m.is_b);
        const uint32_t* prologue_tokens = host_tokens + m.row0;
        if (m.is_b) {
            // B's tokens go to its own buffer first (a pageable copy may block the host until the
            // stream reaches it); the rest of B's first step starts after A's first step.
            if (hipMemcpyAsync(d_tokens_, prologue_tokens,
                               static_cast<size_t>(m.n) * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream_) != hipSuccess ||
                hipStreamWaitEvent(stream_, ev_dmb_step_[0], 0) != hipSuccess) {
                err = "dual micro-batch first step setup failed";
                return false;
            }
            prologue_tokens = nullptr;
        }
        const bool use_bf16_streams = (m.n > kMaxVerifyTokens) && ((D & 7) == 0) && (D <= kernels::kHcBf16MaxHidden);
        if (!trunk_prologue(prologue_tokens, m.n, use_bf16_streams, img_spans, n_img_spans,
                            chunk_off + static_cast<size_t>(m.row0), err) ||
            !dmb_advance(m, session, err)) {
            return false;
        }
    }
    while (!mb[0].done || !mb[1].done) {
        for (DmbMicro& m : mb) {
            if (m.done) continue;
            dmb_bind(m.is_b);
            if (!all_reduce_pair_checked(m.ar_a, m.ar_na, m.ar_b, m.ar_nb, m.ar_tag, err) ||
                !dmb_advance(m, session, err)) {
                return false;
            }
        }
    }

    // Join: A's stream continues after B.
    dmb_bind(true);
    if (hipEventRecord(ev_dmb_join_, stream_) != hipSuccess) {
        err = "dual micro-batch join record failed";
        return false;
    }
    dmb_bind(false);
    if (hipStreamWaitEvent(stream_, ev_dmb_join_, 0) != hipSuccess) {
        err = "dual micro-batch join wait failed";
        return false;
    }
    if (prefill_trace_) trace_collect();

    const float* d_last = dmb_b_.d_cur + static_cast<size_t>(mb[1].n - 1) * static_cast<size_t>(D);
    if (hipMemcpyAsync(session.d_last_hidden, d_last, static_cast<size_t>(D) * sizeof(float),
                       hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
        err = "failed to save d_last_hidden";
        return false;
    }
    if (compute_logits && d_logits_out != nullptr) {
        prof_begin(PROF_LM_HEAD);
        const bool ok = run_dense_exl3(lm_head_, d_last, d_logits_out, 1, D,
                                       static_cast<int>(local_vocab_), err,
                                       d_logits_out != session.d_last_logits);
        prof_end();
        if (!ok) return false;
    }
    session.pos += static_cast<uint32_t>(n_tokens);
    return true;
}

SpuleStatus NemoChonkEngine::prefill(
    NemoChonkSession& session,
    const uint32_t* tokens,
    size_t n_tokens,
    uint8_t* cancel,
    SpuleDecodeStats* stats,
    std::string& err) {
    return prefill_impl(session, tokens, n_tokens, nullptr, 0u, cancel, stats, err);
}

SpuleStatus NemoChonkEngine::prefill_multimodal(
    NemoChonkSession& session,
    const uint32_t* tokens,
    size_t n_tokens,
    const SpuleImageInput* images,
    size_t n_images,
    uint8_t* cancel,
    SpuleDecodeStats* stats,
    std::string& err) {
    return prefill_impl(session, tokens, n_tokens, images, n_images, cancel, stats, err);
}

namespace {

struct ValidatedVisionImage {
    size_t index = 0;
    size_t offset = 0;
    size_t span = 0;
    int hm = 0;
    int wm = 0;
};

SpuleStatus validate_multimodal_images(const loader::HfModelConfig& cfg,
                                       const NemoChonkVisionTower& vision,
                                       const uint32_t* tokens,
                                       size_t n_tokens,
                                       const SpuleImageInput* images,
                                       size_t n_images,
                                       std::vector<ValidatedVisionImage>& valid_imgs,
                                       size_t& total_img_embeds,
                                       std::string& err) {
    valid_imgs.clear();
    total_img_embeds = 0u;
    if (n_images == 0u) return SPULE_OK;

    const uint32_t eff_patch = vision.patch_size() * vision.spatial_merge_size();
    const uint32_t max_side = vision.max_image_size();
    valid_imgs.reserve(n_images);
    for (size_t i = 0; i < n_images; ++i) {
        const SpuleImageInput& im = images[i];
        if (!im.rgb_bytes) {
            err = "image[" + std::to_string(i) + "] has null rgb_bytes";
            return SPULE_ERR_INVALID_ARG;
        }
        if (im.width == 0u || im.height == 0u ||
            im.width > max_side || im.height > max_side ||
            (im.width % eff_patch) != 0u || (im.height % eff_patch) != 0u) {
            err = "image[" + std::to_string(i) + "] dimensions " +
                  std::to_string(im.width) + "x" + std::to_string(im.height) +
                  " must be non-zero multiples of " + std::to_string(eff_patch) +
                  " and <= " + std::to_string(max_side);
            return SPULE_ERR_INVALID_ARG;
        }
        const int hm = static_cast<int>(im.height / eff_patch);
        const int wm = static_cast<int>(im.width / eff_patch);
        const size_t span = static_cast<size_t>(hm) * static_cast<size_t>(wm + 1);
        const size_t off = static_cast<size_t>(im.token_offset);
        if (off > n_tokens || span > n_tokens - off) {
            err = "image[" + std::to_string(i) + "] token span exceeds prompt length";
            return SPULE_ERR_INVALID_ARG;
        }
        for (int r = 0; r < hm; ++r) {
            const size_t row_off = off + static_cast<size_t>(r) * static_cast<size_t>(wm + 1);
            for (int c = 0; c < wm; ++c) {
                if (tokens[row_off + static_cast<size_t>(c)] != cfg.image_token_id) {
                    err = "image[" + std::to_string(i) + "] expected image_token_id at offset " +
                          std::to_string(row_off + static_cast<size_t>(c));
                    return SPULE_ERR_INVALID_ARG;
                }
            }
            const uint32_t expected_sep =
                (r + 1 < hm) ? cfg.image_break_token_id : cfg.image_end_token_id;
            if (tokens[row_off + static_cast<size_t>(wm)] != expected_sep) {
                err = "image[" + std::to_string(i) + "] expected separator token at offset " +
                      std::to_string(row_off + static_cast<size_t>(wm));
                return SPULE_ERR_INVALID_ARG;
            }
        }
        const size_t img_embeds = static_cast<size_t>(hm) * static_cast<size_t>(wm);
        if (img_embeds > std::numeric_limits<size_t>::max() - total_img_embeds) {
            err = "total image embedding count overflow";
            return SPULE_ERR_INVALID_ARG;
        }
        valid_imgs.push_back(ValidatedVisionImage{i, off, span, hm, wm});
        total_img_embeds += img_embeds;
    }
    std::sort(valid_imgs.begin(), valid_imgs.end(),
              [](const ValidatedVisionImage& a, const ValidatedVisionImage& b) {
                  return a.offset < b.offset;
              });
    for (size_t i = 1; i < valid_imgs.size(); ++i) {
        if (valid_imgs[i - 1u].offset + valid_imgs[i - 1u].span > valid_imgs[i].offset) {
            err = "overlapping image token spans in prefill_multimodal";
            return SPULE_ERR_INVALID_ARG;
        }
    }
    size_t total_img_tokens = 0u;
    for (size_t i = 0; i < n_tokens; ++i) {
        if (tokens[i] == cfg.image_token_id) ++total_img_tokens;
    }
    if (total_img_tokens != total_img_embeds) {
        err = "prompt [IMG] token count (" + std::to_string(total_img_tokens) +
              ") does not match total image embeddings (" + std::to_string(total_img_embeds) + ")";
        return SPULE_ERR_INVALID_ARG;
    }
    const size_t D_text = cfg.hidden_size;
    if (D_text == 0u ||
        total_img_embeds > std::numeric_limits<size_t>::max() / (D_text * sizeof(float))) {
        err = "image embedding buffer size overflow";
        return SPULE_ERR_OUT_OF_MEMORY;
    }
    return SPULE_OK;
}

}  // namespace

SpuleStatus NemoChonkEngine::validate_prefill_multimodal(
    const NemoChonkSession& session,
    const uint32_t* tokens,
    size_t n_tokens,
    const SpuleImageInput* images,
    size_t n_images,
    std::string& err) const {
    if (engine_poisoned_) {
        err = "engine is poisoned after prior HIP execution error; recreate engine";
        return SPULE_ERR_HIP;
    }
    if (session.poisoned) {
        err = "session is poisoned after prior error; call reset first";
        return SPULE_ERR_INVALID_ARG;
    }
    if ((n_tokens > 0u && !tokens) || (n_images > 0u && !images)) {
        err = "null tokens or images pointer with non-zero count";
        return SPULE_ERR_INVALID_ARG;
    }
    if (n_images > 0u && !vision_.loaded()) {
        err = "vision tower is not enabled or not present in this model";
        return SPULE_ERR_NOT_IMPLEMENTED;
    }
    if (n_tokens == 0u) {
        if (n_images > 0u) {
            err = "multimodal prefill with images requires non-empty tokens";
            return SPULE_ERR_INVALID_ARG;
        }
        return SPULE_OK;
    }
    const size_t extra = session.has_pending_token ? 1u : 0u;
    if (session.pos > max_context_ ||
        n_tokens > static_cast<size_t>(max_context_ - session.pos) ||
        extra > static_cast<size_t>(max_context_ - session.pos) - n_tokens) {
        err = "prefill exceeds max_context";
        return SPULE_ERR_CONTEXT_FULL;
    }
    std::vector<ValidatedVisionImage> valid_imgs;
    size_t total_img_embeds = 0u;
    const SpuleStatus img_st = validate_multimodal_images(
        cfg_, vision_, tokens, n_tokens, images, n_images, valid_imgs, total_img_embeds, err);
    if (img_st != SPULE_OK) return img_st;

    if (session.has_pending_token && session.pending_token >= cfg_.vocab_size) {
        err = "pending token id out of vocab range: " + std::to_string(session.pending_token);
        return SPULE_ERR_INVALID_ARG;
    }
    for (size_t i = 0; i < n_tokens; ++i) {
        if (tokens[i] >= cfg_.vocab_size) {
            err = "token id out of vocab range: " + std::to_string(tokens[i]);
            return SPULE_ERR_INVALID_ARG;
        }
    }
    return SPULE_OK;
}

SpuleStatus NemoChonkEngine::prefill_impl(
    NemoChonkSession& session,
    const uint32_t* tokens,
    size_t n_tokens,
    const SpuleImageInput* images,
    size_t n_images,
    uint8_t* cancel,
    SpuleDecodeStats* stats,
    std::string& err) {
    // Forks armed on this session apply to this prefill only (arm_prefix_forks).
    struct ForkArmGuard {
        NemoChonkEngine* eng;
        bool mine;
        ~ForkArmGuard() {
            eng->gdp_caps_live_ = false;
            if (mine) eng->disarm_prefix_forks();
        }
    } fork_guard{this, armed_src_ == &session && !armed_forks_.empty()};
    if (stats) std::memset(stats, 0, sizeof(*stats));
    if (tp_size_ <= 1u && is_cancelled(cancel)) {
        if (stats) stats->cached_tokens = session.pos;
        return SPULE_ERR_CANCELLED;
    }
    if (engine_poisoned_) {
        err = "engine is poisoned after prior HIP execution error; recreate engine";
        return SPULE_ERR_HIP;
    }
    if (session.poisoned) {
        err = "session is poisoned after prior error; call reset first";
        return SPULE_ERR_INVALID_ARG;
    }
    if ((n_tokens > 0u && !tokens) || (n_images > 0u && !images)) {
        err = "null tokens or images pointer with non-zero count";
        return SPULE_ERR_INVALID_ARG;
    }
    if (n_images > 0u && !vision_.loaded()) {
        err = "vision tower is not enabled or not present in this model";
        return SPULE_ERR_NOT_IMPLEMENTED;
    }
    if (n_tokens == 0) {
        if (n_images > 0u) {
            err = "multimodal prefill with images requires non-empty tokens";
            return SPULE_ERR_INVALID_ARG;
        }
        if (stats) stats->cached_tokens = session.pos;
        return SPULE_OK;
    }

    const bool prepended_pending = session.has_pending_token;
    const size_t extra = prepended_pending ? 1u : 0u;
    if (session.pos > max_context_ ||
        n_tokens > static_cast<size_t>(max_context_ - session.pos) ||
        extra > static_cast<size_t>(max_context_ - session.pos) - n_tokens) {
        err = "prefill exceeds max_context";
        return SPULE_ERR_CONTEXT_FULL;
    }

    if (const size_t bad = first_token_out_of_vocab(tokens, n_tokens); bad < n_tokens) {
        err = "token id out of vocab range: " + std::to_string(tokens[bad]);
        return SPULE_ERR_INVALID_ARG;
    }
    if (prepended_pending && session.pending_token >= cfg_.vocab_size) {
        err = "pending token id out of vocab range: " + std::to_string(session.pending_token);
        return SPULE_ERR_INVALID_ARG;
    }

    // Validate all images and exact [IMG]/[IMG_BREAK]/[IMG_END] layout before touching GPU state.
    std::vector<ValidatedVisionImage> valid_imgs;
    size_t total_img_embeds = 0u;
    const SpuleStatus img_st = validate_multimodal_images(
        cfg_, vision_, tokens, n_tokens, images, n_images, valid_imgs, total_img_embeds, err);
    if (img_st != SPULE_OK) return img_st;
    // Grow the KV caches before anything changes, so a failure leaves the session as it was.
    const SpuleStatus kv_st = ensure_kv(session, kv_rows_for_prefill(session, n_tokens), err);
    if (kv_st != SPULE_OK) return kv_st;

    std::vector<uint32_t> eff_tokens;
    const uint32_t* src_tokens = tokens;
    size_t total = n_tokens;
    if (prepended_pending) {
        eff_tokens.reserve(n_tokens + 1u);
        eff_tokens.push_back(session.pending_token);
        eff_tokens.insert(eff_tokens.end(), tokens, tokens + n_tokens);
        src_tokens = eff_tokens.data();
        total = eff_tokens.size();
    }

    if (telemetry_level_ > 0 && telem_.steps > 0) {
        telem_print_and_reset();
    }
    if (profile_enabled_) {
        prof_flush();
        if (prof_dec_toks_ > 0) {
            prof_print("decode", prof_dec_steps_, prof_dec_toks_);
            prof_dec_steps_ = 0;
            prof_dec_toks_ = 0;
        }
        prof_reset_totals();
    }
    auto fail_hip = [&]() -> SpuleStatus {
        sync_stream();
        engine_poisoned_ = true;
        session.poisoned = true;
        return SPULE_ERR_HIP;
    };
    auto sync_tp_vision_status = [&](SpuleStatus local_st, const char* stage) -> SpuleStatus {
        if (tp_size_ <= 1u) {
            if (local_st == SPULE_OK) return SPULE_OK;
            if (local_st == SPULE_ERR_OUT_OF_MEMORY) {
                sync_stream();
                return SPULE_ERR_OUT_OF_MEMORY;
            }
            return fail_hip();
        }
        const uint8_t code = (local_st == SPULE_OK)
            ? 0u
            : ((local_st == SPULE_ERR_OUT_OF_MEMORY) ? 1u : 2u);
        uint8_t c0 = (tp_rank_ == 0u) ? code : 0u;
        uint8_t c1 = (tp_rank_ == 1u) ? code : 0u;
        if (comm_->broadcast_host(&c0, 1u, 0u) != SPULE_OK ||
            comm_->broadcast_host(&c1, 1u, 1u) != SPULE_OK) {
            err = std::string("TP vision status broadcast failed during ") + stage;
            return fail_hip();
        }
        if (c0 == 2u || c1 == 2u) {
            if (err.empty()) {
                err = std::string("peer TP rank hit HIP error during ") + stage;
            }
            return fail_hip();
        }
        if (c0 == 1u || c1 == 1u) {
            sync_stream();
            if (err.empty()) {
                err = std::string("peer TP rank hit OOM during ") + stage;
            }
            return SPULE_ERR_OUT_OF_MEMORY;
        }
        return SPULE_OK;
    };
    struct ProfScope {
        NemoChonkEngine* eng;
        ProfScope(NemoChonkEngine* e, ProfCat c) : eng(e) { eng->prof_begin(c); }
        ~ProfScope() { eng->prof_end(); }
    };
    const auto t0 = std::chrono::steady_clock::now();

    // Encode all images (if any) into a temporary device buffer before trunk chunks.
    float* d_all_img_embeds = nullptr;
    struct ImgEmbedsGuard {
        NemoChonkEngine* eng = nullptr;
        float*& ptr;
        ~ImgEmbedsGuard() noexcept {
            if (ptr) {
                eng->sync_stream();
                (void)hipFree(ptr);
                ptr = nullptr;
            }
        }
    } img_guard{this, d_all_img_embeds};

    std::vector<EncodedImageSpan> img_spans;
    if (!valid_imgs.empty()) {
        // The vision encoder allocates per image; give it the memory of parked sessions
        // (both TP ranks see the same images, so both pools stay alike).
        (void)trim_session_pool();
        const size_t D_text = cfg_.hidden_size;
        const size_t emb_bytes = total_img_embeds * D_text * sizeof(float);
        void* raw = nullptr;
        const hipError_t mrc = hipMalloc(&raw, emb_bytes);
        SpuleStatus alloc_st = SPULE_OK;
        if (mrc != hipSuccess) {
            (void)hipGetLastError();  // keep the launch checks from seeing this error
            err = std::string("hipMalloc failed for image embeddings (") +
                  std::to_string(emb_bytes) + " B): " + hipGetErrorString(mrc);
            alloc_st = SPULE_ERR_OUT_OF_MEMORY;
        } else {
            d_all_img_embeds = static_cast<float*>(raw);
        }
        const SpuleStatus synced_alloc = sync_tp_vision_status(alloc_st, "image_embed_alloc");
        if (synced_alloc != SPULE_OK) return synced_alloc;

        VisionDenseCallbacks dense_cb;
        dense_cb.single = [this](strix_weights w, const float* d_in, float* d_out,
                                 int rows, int in_dim, int out_dim, std::string& e) {
            return run_dense_exl3(w, d_in, d_out, rows, in_dim, out_dim, e, false, 0.0f, false);
        };
        dense_cb.batch = [this](const strix_weights* ws, float* const* outs, const int* odims,
                                int count, const float* d_in, int rows, int in_dim, std::string& e) {
            return run_dense_exl3_batch(ws, outs, odims, count, d_in, rows, in_dim, e, nullptr, false);
        };

        img_spans.reserve(valid_imgs.size());
        size_t emb_cursor = 0u;
        for (const ValidatedVisionImage& vi : valid_imgs) {
            if (tp_size_ > 1u) {
                uint8_t cflag = (tp_rank_ == 0u && is_cancelled(cancel)) ? 1u : 0u;
                if (comm_->broadcast_host(&cflag, 1u, 0u) != SPULE_OK) {
                    err = "TP vision cancel broadcast failed";
                    return fail_hip();
                }
                if (cflag != 0u) {
                    sync_stream();
                    if (stats) stats->cached_tokens = session.pos;
                    return SPULE_ERR_CANCELLED;
                }
            } else if (is_cancelled(cancel)) {
                sync_stream();
                if (stats) stats->cached_tokens = session.pos;
                return SPULE_ERR_CANCELLED;
            }

            float* dst_emb = d_all_img_embeds + emb_cursor * D_text;
            SpuleStatus vst = SPULE_OK;
            {
                ProfScope prof_vis(this, PROF_VISION);
                vst = vision_.encode_image(images[vi.index], dst_emb, dense_cb, stream_, err);
            }
            const SpuleStatus synced_enc = sync_tp_vision_status(vst, "encode_image");
            if (synced_enc != SPULE_OK) return synced_enc;

            img_spans.push_back(EncodedImageSpan{
                dst_emb,
                vi.offset + extra,
                vi.hm,
                vi.wm,
            });
            emb_cursor += static_cast<size_t>(vi.hm) * static_cast<size_t>(vi.wm);
        }
    }

    if (fork_guard.mine) {
        const bool usable = session.pos == armed_pos0_ && session.has_pending_token == armed_pending_ &&
                            mtp_.present && armed_forks_.back().at < n_tokens;
        if (usable) {
            gdp_caps_live_ = true;
        } else {
            armed_forks_.clear();  // their sessions stay poisoned
        }
    }

    const auto t_trace0 = std::chrono::steady_clock::now();
    size_t dmb_chunks = 0;
    if (prefill_trace_ && tp_size_ > 1u) comm_->reset_stats();
    trace_step_ms_[0] = 0.0;
    trace_step_ms_[1] = 0.0;
    for (size_t off = 0; off < total; off += prefill_chunk_) {
        // Check cancellation symmetrically across both ranks at every chunk boundary so
        // TP=2 never breaks lockstep or triggers an asymmetric RDMA timeout.
        if (tp_size_ > 1u) {
            uint8_t cflag = (tp_rank_ == 0u && is_cancelled(cancel)) ? 1u : 0u;
            if (comm_->broadcast_host(&cflag, 1u, 0u) != SPULE_OK) {
                err = "TP prefill cancel broadcast failed";
                return fail_hip();
            }
            if (cflag != 0u) {
                sync_stream();
                if (off > 0u) session.poisoned = true;
                if (stats) stats->cached_tokens = session.pos;
                return SPULE_ERR_CANCELLED;
            }
        } else if (is_cancelled(cancel)) {
            sync_stream();
            if (off > 0u) session.poisoned = true;
            if (stats) stats->cached_tokens = session.pos;
            return SPULE_ERR_CANCELLED;
        }
        session.has_pending_logits = false;
        const uint32_t pos_before = session.pos;
        const int chunk = static_cast<int>(std::min<size_t>(prefill_chunk_, total - off));
        const bool is_last = (off + static_cast<size_t>(chunk) == total);
        const uint32_t* ptr = src_tokens + off;

        if (mtp_.present && session.pos > 0) {
            if (!forward_mtp_cache_only(session, ptr, 1, session.d_last_hidden, err,
                                        img_spans.data(), img_spans.size(), off)) {
                return fail_hip();
            }
        }
        float* const d_chunk_hidden = mtp_.present ? d_chunk_h_ : nullptr;
        float* const d_logits_out = is_last ? session.d_last_logits : nullptr;
        if (dmb_eligible(chunk)) ++dmb_chunks;
        if (dmb_eligible(chunk) && !dmb_reference_) {
            if (!forward_trunk_dmb(session, ptr, chunk, is_last, d_logits_out, d_chunk_hidden, err,
                                   img_spans.data(), img_spans.size(), off)) {
                return fail_hip();
            }
        } else if (dmb_eligible(chunk)) {
            // SPULE_DMB_REFERENCE: the same micro-batches, one after the other.
            const int n_a = dmb_split(chunk);
            const size_t D_h = cfg_.hidden_size;
            if (!forward_trunk_chunk(session, ptr, n_a, false, false, false, nullptr,
                                     d_chunk_hidden, err, img_spans.data(), img_spans.size(),
                                     off) ||
                !forward_trunk_chunk(session, ptr + n_a, chunk - n_a, is_last, false, false,
                                     d_logits_out,
                                     d_chunk_hidden ? d_chunk_hidden + static_cast<size_t>(n_a) * D_h
                                                    : nullptr,
                                     err, img_spans.data(), img_spans.size(),
                                     off + static_cast<size_t>(n_a))) {
                return fail_hip();
            }
        } else if (!forward_trunk_chunk(session, ptr, chunk, is_last, false, false, d_logits_out,
                                        d_chunk_hidden, err, img_spans.data(), img_spans.size(),
                                        off)) {
            return fail_hip();
        }
        const size_t user_begin = (prepended_pending && off == 0) ? 1u : 0u;
        if (gdp_caps_live_) {
            // Prefix forks ending in this chunk: last_hidden is the trunk output row before them.
            for (PrefixFork& f : armed_forks_) {
                if (f.pos <= pos_before || f.pos > pos_before + static_cast<uint32_t>(chunk)) continue;
                const size_t row = static_cast<size_t>(f.pos - pos_before - 1u);
                if (hipMemcpyAsync(f.dst->d_last_hidden, d_chunk_h_ + row * cfg_.hidden_size,
                                   static_cast<size_t>(cfg_.hidden_size) * sizeof(float),
                                   hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
                    err = "prefix fork last_hidden copy failed";
                    return fail_hip();
                }
                f.dst->recent_tokens = session.recent_tokens;
                for (size_t i = user_begin; i < static_cast<size_t>(f.pos - pos_before); ++i) {
                    f.dst->recent_tokens.push_back(ptr[i]);
                }
                if (f.dst->recent_tokens.size() > kMaxRecentTokens) {
                    f.dst->recent_tokens.erase(
                        f.dst->recent_tokens.begin(),
                        f.dst->recent_tokens.end() - static_cast<std::ptrdiff_t>(kMaxRecentTokens));
                }
                f.hidden_done = true;
            }
        }
        if (mtp_.present && chunk > 1) {
            if (!forward_mtp_cache_only(session, ptr + 1, chunk - 1, d_chunk_h_, err,
                                        img_spans.data(), img_spans.size(), off + 1u)) {
                return fail_hip();
            }
        }
        if (profile_enabled_) prof_flush();
        session.has_pending_token = false;
        for (size_t i = user_begin; i < static_cast<size_t>(chunk); ++i) {
            session.recent_tokens.push_back(ptr[i]);
        }
        if (session.recent_tokens.size() > kMaxRecentTokens) {
            session.recent_tokens.erase(
                session.recent_tokens.begin(),
                session.recent_tokens.end() - static_cast<std::ptrdiff_t>(kMaxRecentTokens));
        }
    }
    if (hipStreamSynchronize(stream_) != hipSuccess) {
        err = "hipStreamSynchronize failed after prefill";
        return fail_hip();
    }
    if (gdp_caps_live_) {
        gdp_caps_live_ = false;
        if (!finalize_prefix_forks(session, err)) return fail_hip();
    }
    if (tp_size_ > 1u && comm_->check_device_error() != SPULE_OK) {
        err = "RDMA doorbell device error detected after prefill";
        return fail_hip();
    }
    if (prefill_trace_) {
        const dist::CommStats cs = (tp_size_ > 1u) ? comm_->stats() : dist::CommStats{};
        const char* mode = (dmb_chunks == 0u) ? "single" : dmb_reference_ ? "dmb-ref" : "dmb";
        std::fprintf(stderr,
                     "spule prefill-trace[rank=%u]: tokens=%zu chunk=%u mode=%s ms=%.1f "
                     "ar_calls=%llu ar_MB=%.1f ar_ms=%.1f first=%.1f gpu=%.1f net=%.1f "
                     "steps_gpu_ms=%.1f+%.1f\n",
                     tp_rank_, total, prefill_chunk_, mode,
                     ms_between(t_trace0, std::chrono::steady_clock::now()),
                     static_cast<unsigned long long>(cs.all_reduce_calls),
                     static_cast<double>(cs.all_reduce_bytes) / 1e6, cs.all_reduce_wait_ms,
                     cs.all_reduce_first_ms, cs.all_reduce_gpu_ms, cs.all_reduce_net_ms,
                     trace_step_ms_[0], trace_step_ms_[1]);
    }
    if (comm_ && telemetry_level_ > 0) {
        comm_->reset_stats();
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (profile_enabled_) {
        prof_print("prefill", 1u, static_cast<uint32_t>(total));
        prof_reset_totals();
    }

    session.has_pending_logits = true;

    if (stats) {
        stats->prefill_ms = ms_between(t0, t1);
        stats->cached_tokens = session.pos;
    }
    return SPULE_OK;
}

}  // namespace spule::models
