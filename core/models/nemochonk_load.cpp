// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "models/nemochonk_internal.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <sys/stat.h>
#include <unordered_map>
#include <utility>

#include "backend.hpp"
#include "loader/exl3_loader.hpp"
#include "loader/model_archive.hpp"
#include "loader/safetensors_mmap.hpp"
#include "loader/staged_upload.hpp"

namespace spule::models {

namespace {

constexpr size_t kDefaultStrixWsBytes = 64u * 1024u * 1024u;
// The EXL3-requantized Flash MTP layer (M7.5) is recognised by its first expert.
constexpr const char* kFlashMtpExl3Marker = "mtp.layers.0.ffn.experts.0.w1.trellis";

// Identity of the model files on this machine: names, sizes and modification times of the
// configs and weight shards. A snapshot written for other files (another checkpoint with the
// same layout, a new download) then never loads.
uint64_t model_files_identity(const std::string& dir) {
    std::vector<std::string> names;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        std::string name = e.path().filename().string();
        const bool shard = name.size() > 12u && name.compare(name.size() - 12u, 12u, ".safetensors") == 0;
        if (shard || name == "config.json" || name == "quantization_config.json" || name == "params.json" ||
            name == "spule-model.json") {
            names.push_back(std::move(name));
        }
    }
    std::sort(names.begin(), names.end());
    engine::Fnv1a64 f;
    for (const std::string& name : names) {
        f.str(name);
        struct stat st {};
        if (::stat((dir + "/" + name).c_str(), &st) == 0) {
            f.val(static_cast<uint64_t>(st.st_size));
            f.val(static_cast<int64_t>(st.st_mtim.tv_sec));
            f.val(static_cast<int64_t>(st.st_mtim.tv_nsec));
        }
    }
    return f.h;
}

// MemAvailable from /proc/meminfo in bytes, 0 when unavailable.
uint64_t read_mem_available_bytes() {
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (f == nullptr) return 0;
    char line[256];
    uint64_t kib = 0;
    while (std::fgets(line, sizeof(line), f) != nullptr) {
        unsigned long long v = 0;
        if (std::sscanf(line, "MemAvailable: %llu kB", &v) == 1) {
            kib = v;
            break;
        }
    }
    std::fclose(f);
    return kib * 1024u;
}

constexpr size_t kProfSlotCap = 4096u;

const char* prof_cat_name(int cat) {
    static constexpr const char* kNames[] = {
        "embed_hc", "gdp_dense", "gdp_rec", "mqa_dense", "mqa_idx_attn",
        "dense_ffn", "moe_router_shared", "moe_routed", "lm_head",
        "mtp_draft", "mtp_cache", "rdma", "vision"
    };
    return (cat >= 0 && cat < static_cast<int>(sizeof(kNames) / sizeof(kNames[0])))
               ? kNames[cat]
               : "unknown";
}

float fp16_to_f32(uint16_t bits) noexcept {
    _Float16 h;
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
}

uint16_t f32_to_fp16(float val) noexcept {
    _Float16 h = static_cast<_Float16>(val);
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

}  // namespace

NemoChonkEngine::~NemoChonkEngine() {
    sync_stream();
    session_pool_.clear();
    if (telemetry_level_ > 0 && telem_.steps > 0) {
        telem_print_and_reset();
    }
    if (profile_enabled_) {
        prof_flush();
        if (prof_dec_toks_ > 0) {
            prof_print("decode", prof_dec_steps_, prof_dec_toks_);
        }
        for (auto& sl : prof_slots_) {
            if (sl.start) (void)hipEventDestroy(sl.start);
            if (sl.stop) (void)hipEventDestroy(sl.stop);
        }
        prof_slots_.clear();
    }
    for (auto& gs : trunk_graphs_) {
        for (hipGraphExec_t ex : gs.segs) {
            if (ex) (void)hipGraphExecDestroy(ex);
        }
        gs.segs.clear();
        gs.ready = false;
    }
    for (auto& ex : mtp_front_graph_) {
        if (ex) {
            (void)hipGraphExecDestroy(ex);
            ex = nullptr;
        }
    }
    for (auto& ex : mtp_tail_graph_) {
        if (ex) {
            (void)hipGraphExecDestroy(ex);
            ex = nullptr;
        }
    }
    for (auto& kv : linear_plans_) {
        if (kv.second) (void)strix_linear_plan_destroy(kv.second);
    }
    linear_plans_.clear();
    for (auto& kv : prologue_counters_) {
        for (uint32_t* p : kv.second) {
            if (p) (void)hipFree(p);
        }
    }
    prologue_counters_.clear();
    if (h_pin_) (void)hipHostFree(h_pin_);
    h_pin_ = nullptr;
    for (void* p : owned_scratch_allocs_) {
        if (p) (void)hipFree(p);
    }
    if (d_idx_scores_) (void)hipFree(d_idx_scores_);
    if (d_strix_ws_) (void)hipFree(d_strix_ws_);
    if (dmb_b_.d_idx_scores) (void)hipFree(dmb_b_.d_idx_scores);
    if (dmb_b_.d_strix_ws) (void)hipFree(dmb_b_.d_strix_ws);
    if (d_strix_ws_aux_) (void)hipFree(d_strix_ws_aux_);
    for (void* p : owned_weight_allocs_) {
        if (p) (void)hipFree(p);
    }
    q1s_head_.release();
    embed_.release();
    for (auto& L : layers_) {
        L.moe.w1_bank.release();
        L.moe.w2_bank.release();
    }
    mtp_.moe.w1_bank.release();
    mtp_.moe.w2_bank.release();
    for (strix_weights w : owned_strix_weights_) {
        if (w) (void)strix_weights_destroy(w);
    }
    vision_.release();
    if (strix_ctx_) (void)strix_context_destroy(strix_ctx_);
    if (ev_fork_) (void)hipEventDestroy(ev_fork_);
    if (ev_q_ready_) (void)hipEventDestroy(ev_q_ready_);
    if (ev_join_) (void)hipEventDestroy(ev_join_);
    if (ev_mixer_sent_) (void)hipEventDestroy(ev_mixer_sent_);
    if (ev_index_join_) (void)hipEventDestroy(ev_index_join_);
    if (ev_dmb_fork_) (void)hipEventDestroy(ev_dmb_fork_);
    if (ev_dmb_join_) (void)hipEventDestroy(ev_dmb_join_);
    for (hipEvent_t ev : ev_dmb_step_) {
        if (ev) (void)hipEventDestroy(ev);
    }
    for (hipEvent_t ev : trace_ev_) {
        if (ev) (void)hipEventDestroy(ev);
    }
    if (dmb_b_.stream) (void)hipStreamDestroy(dmb_b_.stream);
    if (aux_stream_) (void)hipStreamDestroy(aux_stream_);
    if (index_stream_) (void)hipStreamDestroy(index_stream_);
    if (stream_) (void)hipStreamDestroy(stream_);
}

void NemoChonkEngine::sync_stream() noexcept {
    if (stream_) (void)hipStreamSynchronize(stream_);
    if (aux_stream_) (void)hipStreamSynchronize(aux_stream_);
    if (index_stream_) (void)hipStreamSynchronize(index_stream_);
    if (dmb_b_.stream) (void)hipStreamSynchronize(dmb_b_.stream);
}

void NemoChonkEngine::prof_begin(int cat) {
    if (!profile_enabled_) return;
    if (prof_depth_ == 0) {
        if (prof_used_ >= prof_slots_.size()) {
            prof_flush();
        }
        prof_open_slot_ = static_cast<int>(prof_used_++);
        prof_slots_[prof_open_slot_].cat = cat;
        (void)hipEventRecord(prof_slots_[prof_open_slot_].start, stream_);
    }
    ++prof_depth_;
}

void NemoChonkEngine::prof_end() {
    if (!profile_enabled_ || prof_depth_ <= 0) return;
    --prof_depth_;
    if (prof_depth_ == 0 && prof_open_slot_ >= 0) {
        (void)hipEventRecord(prof_slots_[prof_open_slot_].stop, stream_);
        prof_open_slot_ = -1;
    }
}

void NemoChonkEngine::prof_flush() {
    if (!profile_enabled_ || prof_used_ == 0) return;
    if (prof_open_slot_ >= 0) {
        (void)hipEventRecord(prof_slots_[prof_open_slot_].stop, stream_);
        prof_open_slot_ = -1;
        prof_depth_ = 0;
    }
    (void)hipStreamSynchronize(stream_);
    for (size_t i = 0; i < prof_used_; ++i) {
        float ms = 0.0f;
        if (hipEventElapsedTime(&ms, prof_slots_[i].start, prof_slots_[i].stop) == hipSuccess) {
            prof_ms_[prof_slots_[i].cat] += static_cast<double>(ms);
        }
    }
    prof_used_ = 0;
}

void NemoChonkEngine::prof_reset_totals() {
    for (double& v : prof_ms_) v = 0.0;
}

void NemoChonkEngine::prof_print(const char* tag, uint32_t steps, uint32_t toks) const {
    double total = 0.0;
    for (double v : prof_ms_) total += v;
    std::printf("profile[%s steps=%u toks=%u]: gpu_total=%.2fms", tag, steps, toks, total);
    for (int i = 0; i < PROF_COUNT; ++i) {
        if (prof_ms_[i] > 0.0) {
            std::printf(" %s=%.2fms(%.1f%%)", prof_cat_name(i), prof_ms_[i],
                        total > 0.0 ? (100.0 * prof_ms_[i] / total) : 0.0);
        }
    }
    std::printf("\n");
}

void NemoChonkEngine::telem_record_verify(
    const NemoChonkSession* session,
    uint32_t n_verify,
    uint32_t draft_calls,
    uint32_t proposed,
    uint32_t accepted,
    uint32_t emitted,
    double draft_ms,
    double verify_ms,
    double post_ms,
    double wall_ms) {
    if (telemetry_level_ <= 0) return;
    if (telem_session_ != nullptr && telem_session_ != session) {
        telem_print_and_reset();
    }
    telem_session_ = session;

    uint64_t step_uniq = 0;
    uint64_t step_routed_bytes = 0;
    const uint32_t top_k = cfg_.num_experts_per_tok;
    const uint32_t E = cfg_.num_routed_experts;
    if (d_telem_moe_ids_ != nullptr && n_moe_ > 0 && top_k > 0 && E > 0 &&
        n_verify > 0 && n_verify <= static_cast<uint32_t>(kMaxVerifyTokens)) {
        const size_t stride = static_cast<size_t>(kMaxVerifyTokens) * top_k;
        const size_t total_elems = static_cast<size_t>(n_moe_) * stride;
        if (telem_host_ids_.size() == total_elems && telem_seen_.size() == E &&
            hipMemcpyAsync(telem_host_ids_.data(), d_telem_moe_ids_,
                           total_elems * sizeof(int32_t),
                           hipMemcpyDeviceToHost, stream_) == hipSuccess &&
            hipStreamSynchronize(stream_) == hipSuccess) {
            const size_t routes = static_cast<size_t>(n_verify) * top_k;
            for (uint32_t l = 0; l < n_moe_; ++l) {
                std::fill(telem_seen_.begin(), telem_seen_.end(), 0u);
                uint64_t uniq_l = 0;
                const int32_t* row = telem_host_ids_.data() + static_cast<size_t>(l) * stride;
                for (size_t r = 0; r < routes; ++r) {
                    const int32_t e = row[r];
                    if (e >= 0 && static_cast<uint32_t>(e) < E && !telem_seen_[e]) {
                        telem_seen_[e] = 1u;
                        ++uniq_l;
                    }
                }
                step_uniq += uniq_l;
                if (l < moe_expert_bytes_.size()) {
                    step_routed_bytes += uniq_l * moe_expert_bytes_[l];
                }
            }
        }
    }

    const uint64_t draft_lm_bytes =
        q1s_head_.ready() ? q1s_head_.approx_read_bytes() : lm_head_bytes_;
    const uint64_t step_draft_bytes =
        static_cast<uint64_t>(draft_calls) *
        (mtp_dense_bytes_ + mtp_routed_per_tok_bytes_ + draft_lm_bytes);
    const uint64_t step_dense_bytes = trunk_dense_bytes_;
    const uint64_t step_lm_head_bytes = lm_head_bytes_;

    telem_.steps += 1u;
    telem_.toks += emitted;
    if (step_sample_path_ == 1u) {
        telem_.sampled_fast += 1u;
    } else if (step_sample_path_ == 2u) {
        telem_.sampled_full += 1u;
    }
    step_sample_path_ = 0u;
    telem_.draft_calls += draft_calls;
    telem_.proposed += proposed;
    telem_.accepted += accepted;
    telem_.verify_n_sum += n_verify;
    telem_.uniq_exp_sum += step_uniq;
    telem_.draft_ms += draft_ms;
    telem_.verify_ms += verify_ms;
    telem_.post_ms += post_ms;
    telem_.wall_ms += wall_ms;
    telem_.dense_bytes += step_dense_bytes;
    telem_.routed_bytes += step_routed_bytes;
    telem_.lm_head_bytes += step_lm_head_bytes;
    telem_.draft_bytes += step_draft_bytes;
    if (n_verify <= static_cast<uint32_t>(kMaxVerifyTokens)) {
        telem_.n_steps[n_verify] += 1u;
        telem_.n_verify_ms[n_verify] += verify_ms;
        telem_.n_uniq_exp_sum[n_verify] += step_uniq;
    }

    if (telemetry_level_ >= 2) {
        const double step_gb =
            static_cast<double>(step_dense_bytes + step_routed_bytes + step_lm_head_bytes +
                                step_draft_bytes) /
            1e9;
        const double avg_u = n_moe_ > 0 ? (static_cast<double>(step_uniq) / n_moe_) : 0.0;
        std::printf(
            "telemetry[step #%llu]: N=%u dc=%u prop=%u acc=%u emit=%u uniq/l=%.2f "
            "wall=%.2fms (dr=%.2f ver=%.2f post=%.2f) bytes=%.3fGB\n",
            static_cast<unsigned long long>(telem_.steps),
            n_verify, draft_calls, proposed, accepted, emitted, avg_u,
            wall_ms, draft_ms, verify_ms, post_ms, step_gb);
    }
}

void NemoChonkEngine::telem_print_and_reset() {
    if (telem_.steps == 0) return;
    const double steps = static_cast<double>(telem_.steps);
    const double toks = static_cast<double>(telem_.toks);
    const double tok_per_step = toks / steps;
    const double avg_dc = static_cast<double>(telem_.draft_calls) / steps;
    const double acc_pct =
        telem_.proposed > 0 ? (100.0 * static_cast<double>(telem_.accepted) / telem_.proposed) : 0.0;
    const double avg_vn = static_cast<double>(telem_.verify_n_sum) / steps;
    const double avg_uniq_per_layer =
        n_moe_ > 0 ? (static_cast<double>(telem_.uniq_exp_sum) / (steps * n_moe_)) : 0.0;
    const double slot_denom = avg_vn * static_cast<double>(cfg_.num_experts_per_tok);
    const double slot_pct = slot_denom > 0.0 ? (100.0 * avg_uniq_per_layer / slot_denom) : 0.0;

    std::printf(
        "telemetry[decode steps=%llu toks=%llu tok/step=%.2f]: "
        "draft_calls=%llu (%.2f/st) proposed=%llu accepted=%llu (%.1f%%) "
        "avg_verify_n=%.2f avg_uniq_exp=%.2f/layer (%.1f%% of slots) "
        "wall=%.2fms/st (draft=%.2f verify=%.2f post=%.2f)\n",
        static_cast<unsigned long long>(telem_.steps),
        static_cast<unsigned long long>(telem_.toks),
        tok_per_step,
        static_cast<unsigned long long>(telem_.draft_calls),
        avg_dc,
        static_cast<unsigned long long>(telem_.proposed),
        static_cast<unsigned long long>(telem_.accepted),
        acc_pct,
        avg_vn,
        avg_uniq_per_layer,
        slot_pct,
        telem_.wall_ms / steps,
        telem_.draft_ms / steps,
        telem_.verify_ms / steps,
        telem_.post_ms / steps);

    const uint64_t total_bytes =
        telem_.dense_bytes + telem_.routed_bytes + telem_.lm_head_bytes + telem_.draft_bytes;
    const double step_gb = static_cast<double>(total_bytes) / (steps * 1e9);
    const double gb_per_tok = toks > 0.0 ? (static_cast<double>(total_bytes) / (toks * 1e9)) : 0.0;
    const double eff_bw = telem_.wall_ms > 0.0 ? (static_cast<double>(total_bytes) / (telem_.wall_ms * 1e6)) : 0.0;
    const double floor_ms_st = step_gb / 220.0 * 1000.0;
    const double wall_ms_st = telem_.wall_ms / steps;
    const double fixed_pct =
        wall_ms_st > 0.0 ? std::max(0.0, (wall_ms_st - floor_ms_st) / wall_ms_st * 100.0) : 0.0;

    std::printf(
        "telemetry[bytes]: step=%.3fGB (dense=%.3f routed=%.3f lm_head=%.3f draft=%.3f) "
        "GB/tok=%.3f eff_bw=%.1fGB/s floor@220=%.2fms/st fixed_overhead=%.1f%%\n",
        step_gb,
        static_cast<double>(telem_.dense_bytes) / (steps * 1e9),
        static_cast<double>(telem_.routed_bytes) / (steps * 1e9),
        static_cast<double>(telem_.lm_head_bytes) / (steps * 1e9),
        static_cast<double>(telem_.draft_bytes) / (steps * 1e9),
        gb_per_tok,
        eff_bw,
        floor_ms_st,
        fixed_pct);
    if (tp_size_ > 1u && comm_ != nullptr) {
        const auto cs = comm_->stats();
        std::printf(
            "telemetry[tp=%u rank=%u %s wire=%s]: eff_bw_agg=%.1fGB/s "
            "ar_calls=%llu (%.1f/st) ar_wait=%.2fms/st (doorbell recv=%.1fus send<=%.1fus per call) "
            "ar_KB=%.1fKB/st hc_calls=%llu hc_ms=%.2fms/st\n",
            tp_size_, tp_rank_, comm_->backend_name(), rdma_wire_bf16_ ? "bf16" : "fp32",
            eff_bw * static_cast<double>(tp_size_),
            static_cast<unsigned long long>(cs.all_reduce_calls),
            static_cast<double>(cs.all_reduce_calls) / steps,
            cs.all_reduce_wait_ms / steps,
            cs.all_reduce_doorbell_calls ? cs.all_reduce_recv_ms * 1000.0 / static_cast<double>(cs.all_reduce_doorbell_calls) : 0.0,
            cs.all_reduce_doorbell_calls ? cs.all_reduce_send_ms * 1000.0 / static_cast<double>(cs.all_reduce_doorbell_calls) : 0.0,
            static_cast<double>(cs.all_reduce_bytes) / (steps * 1024.0),
            static_cast<unsigned long long>(cs.host_collective_calls),
            cs.host_collective_ms / steps);
    }

    if (telem_.sampled_fast + telem_.sampled_full > 0u) {
        std::printf("telemetry[sampling]: min_p_device_filter=%llu full_logits=%llu\n",
                    static_cast<unsigned long long>(telem_.sampled_fast),
                    static_cast<unsigned long long>(telem_.sampled_full));
    }
    std::printf("telemetry[by_verify_n]:");
    for (int n = 1; n <= kMaxVerifyTokens; ++n) {
        if (telem_.n_steps[n] == 0) continue;
        const double ns = static_cast<double>(telem_.n_steps[n]);
        const double ver = telem_.n_verify_ms[n] / ns;
        const double uniq = n_moe_ > 0 ? (static_cast<double>(telem_.n_uniq_exp_sum[n]) / (ns * n_moe_)) : 0.0;
        std::printf(" N=%d(st=%llu, ver=%.2fms, uniq=%.2f)",
                    n, static_cast<unsigned long long>(telem_.n_steps[n]), ver, uniq);
    }
    std::printf("\n");

    telem_ = DecodeTelemetry{};
    telem_session_ = nullptr;
}

SpuleStatus NemoChonkEngine::load(const SpuleEngineConfig& cfg,
                                  std::string& err,
                                  dist::Comm* comm) {
    // The pinned upload bounce buffers live only while loading (on every return path).
    struct StagedUploadRelease {
        ~StagedUploadRelease() { loader::staged_uploader().release(); }
    } staged_upload_release;
    if (comm == nullptr) {
        owned_noop_comm_ = dist::make_noop_comm();
        comm_ = owned_noop_comm_.get();
    } else {
        owned_noop_comm_.reset();
        comm_ = comm;
    }
    tp_rank_ = comm_->rank();
    tp_size_ = comm_->world_size();
    rdma_wire_bf16_ = comm_->wire_bf16();
    if (tp_size_ != 1u && tp_size_ != 2u) {
        err = "NemoChonkEngine supports world_size 1 or 2, got " + std::to_string(tp_size_);
        return SPULE_ERR_INVALID_ARG;
    }
    if (tp_rank_ >= tp_size_) {
        err = "invalid tp rank " + std::to_string(tp_rank_) + " for world_size " +
              std::to_string(tp_size_);
        return SPULE_ERR_INVALID_ARG;
    }
    snapshot_store_.reset();
    if (cfg.disk_cache_dir != nullptr && cfg.disk_cache_dir[0] != '\0') {
        snapshot_store_ = engine::SnapshotStore::open(cfg.disk_cache_dir, err);
        if (!snapshot_store_) return SPULE_ERR_IO;
        model_files_id_ = model_files_identity(cfg.model_path);
    }

    if (!loader::load_hf_config(cfg.model_path, cfg_, err)) {
        return SPULE_ERR_IO;
    }
    // mistral_large5 = NemoChonk-Flash in the Mistral-native layout (renamed to the NemoChonk names at
    // archive open). Its BF16 embedding and EXL3 indexer wq_b load below; the MTP drafter (M7.5) and
    // the F16 vision tower (M7.6) are rejected with a clear error until they are wired.
    if (cfg_.model_type != "nemochonk" && cfg_.model_type != "nemochonk_text" &&
        cfg_.model_type != "mistral_large5") {
        err = "unsupported model_type for NemoChonkEngine: " + cfg_.model_type;
        return SPULE_ERR_UNSUPPORTED_MODEL;
    }
    if (cfg_.wide_residual_num_streams != 3u) {
        err = "expected wide_residual_num_streams == 3, got " +
              std::to_string(cfg_.wide_residual_num_streams);
        return SPULE_ERR_UNSUPPORTED_MODEL;
    }

    std::vector<loader::LayerSpec> parsed_specs;
    if (!loader::parse_hybrid_layer_pattern(cfg_.hybrid_layer_pattern, parsed_specs, err)) {
        return SPULE_ERR_UNSUPPORTED_MODEL;
    }
    if (cfg_.num_hidden_layers != 0 && parsed_specs.size() != cfg_.num_hidden_layers) {
        err = "hybrid_layer_pattern layer count mismatch";
        return SPULE_ERR_UNSUPPORTED_MODEL;
    }
    cfg_.num_hidden_layers = static_cast<uint32_t>(parsed_specs.size());

    max_context_ = cfg.max_context ? cfg.max_context : 4096u;
    if (cfg_.max_position_embeddings > 0 && max_context_ > cfg_.max_position_embeddings) {
        max_context_ = cfg_.max_position_embeddings;
    }
    kv_granule_ = kKvGranuleDefault;
    if (const char* env_granule = std::getenv("SPULE_KV_GRANULE")) {
        errno = 0;
        char* end = nullptr;
        const long parsed = std::strtol(env_granule, &end, 10);
        if (errno == 0 && end != env_granule && *end == '\0' && parsed > 0) {
            kv_granule_ = static_cast<uint32_t>(std::clamp(parsed, 16L, 1L << 20));
        }
    }
    prefill_chunk_ = static_cast<uint32_t>(kDefaultPrefillChunk);
    if (const char* env_chunk = std::getenv("SPULE_PREFILL_CHUNK")) {
        errno = 0;
        char* end = nullptr;
        const long parsed = std::strtol(env_chunk, &end, 10);
        if (errno == 0 && end != env_chunk && *end == '\0' && parsed > 0) {
            const long clamped =
                std::clamp((parsed / 16L) * 16L, 16L, static_cast<long>(kMaxPrefillChunk));
            prefill_chunk_ = static_cast<uint32_t>(clamped);
        }
    }
    prefill_chunk_ = std::min<uint32_t>(
        prefill_chunk_, std::max<uint32_t>(max_context_, static_cast<uint32_t>(kMaxVerifyTokens)));
    auto env_flag_true = [](const char* name) -> bool {
        const char* v = std::getenv(name);
        if (!v || !v[0]) return false;
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 &&
               std::strcmp(v, "FALSE") != 0;
    };
    profile_enabled_ = env_flag_true("SPULE_PROFILE");
    sample_host_ = env_flag_true("SPULE_SAMPLE_HOST");
    telemetry_level_ = 0;
    if (const char* env_tel = std::getenv("SPULE_TELEMETRY")) {
        errno = 0;
        char* end = nullptr;
        const long v = std::strtol(env_tel, &end, 10);
        if (errno == 0 && end != env_tel && *end == '\0' && v > 0) {
            telemetry_level_ = static_cast<int>(std::min<long>(v, 2L));
        }
    }
    use_graphs_ = !profile_enabled_ && !env_flag_true("SPULE_NO_GRAPHS");
    if (tp_size_ > 1u && !comm_->supports_graph_capture()) {
        use_graphs_ = false;
    }
    use_aux_stream_ = !profile_enabled_ && !env_flag_true("SPULE_NO_AUX_STREAM");
    // SPULE_DUMP_DIR: parity dumps of the eager prefill path (dump_begin); turns DMB off.
    if (const char* dd = std::getenv("SPULE_DUMP_DIR"); dd != nullptr && dd[0] != '\0') {
        dump_dir_ = dd;
        if (const char* db = std::getenv("SPULE_DUMP_BLOCKS"); db != nullptr && db[0] != '\0') {
            char* end = nullptr;
            errno = 0;
            const long v = std::strtol(db, &end, 10);
            if (errno != 0 || end == db || *end != '\0' || v < 0 || v > 100000) {
                err = "SPULE_DUMP_BLOCKS must be a block count";
                return SPULE_ERR_INVALID_ARG;
            }
            dump_blocks_ = static_cast<int>(v);
        }
        std::fprintf(stderr, "spule[rank=%u]: SPULE_DUMP_DIR set, prefill dumps go to %s\n",
                     tp_rank_, dump_dir_.c_str());
    }
    // Dual micro-batch TP prefill (forward_trunk_dmb); off when profiling or running serially.
    const bool dmb_wanted = (tp_size_ == 2u) && use_aux_stream_ && dump_dir_.empty() &&
                            !env_flag_true("SPULE_NO_DMB") &&
                            prefill_chunk_ >= static_cast<uint32_t>(kDmbMinTokens);
    // Test aid: split the chunks the same way but run the micro-batches one after the other.
    dmb_reference_ = dmb_wanted && env_flag_true("SPULE_DMB_REFERENCE");
    // Diagnostics: one stderr line per prefill with the AllReduce time split.
    prefill_trace_ = env_flag_true("SPULE_PREFILL_TRACE");
    use_dense_group_ = !env_flag_true("SPULE_NO_GDP_GROUP");
    use_prologue_fusion_ = !env_flag_true("SPULE_NO_PROLOGUE_FUSION");
    use_q1s_draft_ = !env_flag_true("SPULE_NO_Q1S_DRAFT");
    // Microbench for batched decode: a greedy MTP step verifies the real token plus R-1 rows of
    // pseudo-random tokens and keeps only the real row. A step then costs about what R unrelated
    // sequences would (their attention is wrong, their expert mix is realistic); SPULE_TELEMETRY
    // reports it under N=R. Output stays exact greedy. Every TP rank needs the same value.
    if (const char* env_fr = std::getenv("SPULE_FOREIGN_ROWS"); env_fr && env_fr[0] != '\0') {
        const long rows = std::strtol(env_fr, nullptr, 10);
        foreign_rows_ = (rows >= 2 && rows <= kMaxVerifyTokens && cfg_.vocab_size > 2048u)
                            ? static_cast<uint32_t>(rows)
                            : 0u;
        // Its steps leave the MTP cache rows unwritten: never into snapshot files.
        if (foreign_rows_ != 0u && snapshot_store_) {
            std::fprintf(stderr, "spule: SPULE_FOREIGN_ROWS ignored with a disk cache\n");
            foreign_rows_ = 0u;
        }
    }
    // Default on; parsed like the TP fingerprint ("0", "false", "FALSE" disable it).
    mtp_adaptive_ = true;
    if (const char* env_ma = std::getenv("SPULE_MTP_ADAPTIVE"); env_ma && env_ma[0] != '\0') {
        mtp_adaptive_ = env_flag_true("SPULE_MTP_ADAPTIVE");
    }
    // Default on. SPULE_COUPLED_SAMPLING=0 goes back to arg-max drafts with rejection sampling and
    // one random stream per session, for A/B runs.
    coupled_sampling_ = true;
    if (const char* env_cs = std::getenv("SPULE_COUPLED_SAMPLING"); env_cs && env_cs[0] != '\0') {
        coupled_sampling_ = env_flag_true("SPULE_COUPLED_SAMPLING");
    }
    auto parse_env_float = [](const char* name, bool allow_zero, float& dst) -> bool {
        const char* env = std::getenv(name);
        if (!env || env[0] == '\0') return false;
        errno = 0;
        char* end = nullptr;
        const float v = std::strtof(env, &end);
        if (errno == 0 && end != env && *end == '\0' && std::isfinite(v) &&
            (allow_zero ? v >= 0.0f : v > 0.0f)) {
            dst = v;
            return true;
        }
        return false;
    };
    mtp_cost_ = MtpCostParams{};
    // Verify cost per extra row (HIP graphs, NemoChonk Nano). Entries 1..3 are measured with the
    // experts next to the attention: 23.0/26.8/29.4/32.1 ms for 1..4 rows (TP=1), 15.0/17.1/19.1/20.8
    // (TP=2). The others are from M5.9.0: rows 5..8 leave the fused 1..4-row GEMV paths, so the fifth
    // row costs about twice as much, and entries 5..7 are a smoothed estimate (the measured 0.05-0.12
    // is noisy). SPULE_MTP_COST_LEGACY keeps the old flat 0.16 for A/B runs.
    const bool cost_legacy = env_flag_true("SPULE_MTP_COST_LEGACY");
    if (!cost_legacy) {
        static constexpr float kRowTp1[8] = {0.0f, 0.16f, 0.11f, 0.11f, 0.22f, 0.10f, 0.10f, 0.10f};
        static constexpr float kRowTp2[8] = {0.0f, 0.13f, 0.13f, 0.12f, 0.27f, 0.10f, 0.10f, 0.10f};
        const float* tab = (tp_size_ > 1u) ? kRowTp2 : kRowTp1;
        for (int n = 1; n < 8; ++n) mtp_cost_.row_cost[n] = tab[n];
    }
    float row_cost_all = 0.0f;
    if (parse_env_float("SPULE_MTP_ROW_COST", false, row_cost_all)) {
        for (int n = 1; n < 8; ++n) mtp_cost_.row_cost[n] = row_cost_all;
    }
    const bool step_cost_overridden =
        parse_env_float("SPULE_MTP_STEP_COST", true, mtp_cost_.step_cost);
    (void)parse_env_float("SPULE_MTP_GAMMA", false, mtp_cost_.gamma);
    kv_fp8_ = (cfg.kv_fp8 != 0);
    mtp_drafts_ = cfg.enable_mtp ? cfg.mtp_drafts : 0u;
    uint32_t init_gdp = 0;
    uint32_t init_mqa = 0;
    for (const auto& sp : parsed_specs) {
        if (sp.mixer == loader::MixerType::Gdp) ++init_gdp;
        else ++init_mqa;
    }
    const bool expect_mtp =
        (cfg.enable_mtp && cfg.mtp_drafts > 0u && cfg_.mtp_num_hidden_layers > 0u);
    if (cfg_.vocab_size == 0 || cfg_.hidden_size == 0 ||
        cfg_.hidden_size > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
        err = "invalid model config: vocab_size and hidden_size must be positive and fit in int";
        return SPULE_ERR_UNSUPPORTED_MODEL;
    }
    if (init_gdp > 0 && (cfg_.conv_kernel_size != 4u || cfg_.qk_head_dim != 128u ||
                         cfg_.num_qk_heads == 0 || cfg_.num_qk_heads != cfg_.num_v_heads ||
                         cfg_.num_householder == 0 || cfg_.v_head_dim == 0 ||
                         static_cast<uint64_t>(cfg_.num_qk_heads) * (1ull + cfg_.num_householder) >
                             static_cast<uint64_t>(std::numeric_limits<int>::max()))) {
        err = "unsupported GDP geometry in config.json";
        return SPULE_ERR_UNSUPPORTED_MODEL;
    }
    if ((init_mqa > 0 || expect_mtp) &&
        (cfg_.num_attention_heads == 0u || cfg_.num_key_value_heads != 1u ||
         cfg_.head_dim != 256u || cfg_.dsa_head_dim != 128u || cfg_.dsa_topk == 0u)) {
        err = "unsupported MQA/DSA geometry in config.json";
        return SPULE_ERR_UNSUPPORTED_MODEL;
    }
    if (tp_size_ > 1u) {
        auto check_sharded_128 = [&](uint64_t dim, const char* name) -> bool {
            if (dim == 0u || dim > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
                (dim % tp_size_) != 0u || ((dim / tp_size_) % 128u) != 0u) {
                err = std::string("TP=") + std::to_string(tp_size_) +
                      " requires " + name + " (" + std::to_string(dim) +
                      ") positive, <= INT_MAX, and divisible by " + std::to_string(128u * tp_size_);
                return false;
            }
            return true;
        };
        if (!check_sharded_128(cfg_.vocab_size, "vocab_size")) {
            return SPULE_ERR_UNSUPPORTED_MODEL;
        }
        if (init_gdp > 0) {
            if ((cfg_.num_qk_heads % tp_size_) != 0u ||
                !check_sharded_128(static_cast<uint64_t>(cfg_.num_qk_heads) * cfg_.qk_head_dim,
                                   "gdp_q_dim") ||
                !check_sharded_128(static_cast<uint64_t>(cfg_.num_v_heads) * cfg_.v_head_dim,
                                   "gdp_v_dim")) {
                if (err.empty()) err = "TP requires num_qk_heads divisible by world_size";
                return SPULE_ERR_UNSUPPORTED_MODEL;
            }
        }
        if (init_mqa > 0 || expect_mtp) {
            if ((cfg_.num_attention_heads % tp_size_) != 0u ||
                !check_sharded_128(static_cast<uint64_t>(cfg_.num_attention_heads) * cfg_.head_dim,
                                   "mqa_q_dim")) {
                if (err.empty()) err = "TP requires num_attention_heads divisible by world_size";
                return SPULE_ERR_UNSUPPORTED_MODEL;
            }
        }
        bool has_dense_ffn = false;
        bool has_moe_ffn = false;
        for (const auto& sp : parsed_specs) {
            if (sp.ffn == loader::FfnType::Dense) has_dense_ffn = true;
            if (sp.ffn == loader::FfnType::Moe) has_moe_ffn = true;
        }
        if (expect_mtp) {
            if (cfg_.mtp_is_moe) has_moe_ffn = true;
            else has_dense_ffn = true;
            if (!check_sharded_128(static_cast<uint64_t>(cfg_.hidden_size) * 2u, "mtp_fc_in")) {
                return SPULE_ERR_UNSUPPORTED_MODEL;
            }
        }
        if (has_dense_ffn && !check_sharded_128(cfg_.intermediate_size, "intermediate_size")) {
            return SPULE_ERR_UNSUPPORTED_MODEL;
        }
        if (has_moe_ffn &&
            (!check_sharded_128(cfg_.moe_expert_hidden_dim, "moe_expert_hidden_dim") ||
             !check_sharded_128(cfg_.moe_expert_latent_dim, "moe_expert_latent_dim"))) {
            return SPULE_ERR_UNSUPPORTED_MODEL;
        }
    }
    local_gdp_heads_ = cfg_.num_qk_heads / tp_size_;
    local_mqa_heads_ = cfg_.num_attention_heads / tp_size_;
    local_n_ff_ = cfg_.intermediate_size / tp_size_;
    local_moe_h_ = cfg_.moe_expert_hidden_dim / tp_size_;
    local_routed_up_in_ = cfg_.moe_expert_latent_dim / tp_size_;
    local_mtp_fc_in_ = (cfg_.hidden_size * 2u) / tp_size_;
    local_vocab_ = cfg_.vocab_size / tp_size_;
    vocab_offset_ = tp_rank_ * local_vocab_;
    gdp_channels_ = local_gdp_heads_ * cfg_.qk_head_dim +
                    local_gdp_heads_ * cfg_.num_householder * cfg_.qk_head_dim +
                    local_gdp_heads_ * cfg_.num_householder * cfg_.v_head_dim;

    loader::SafetensorsArchive archive;
    if (!loader::open_model_archive(cfg.model_path, cfg_, archive, err)) {
        return SPULE_ERR_IO;
    }
    // Drop the page cache behind each trunk layer once its device copies are done, so a checkpoint
    // larger than half of RAM does not keep the file pages next to the GPU copy on a UMA machine.
    // Default on for the Mistral-native (Flash) checkpoint, off otherwise; SPULE_LOAD_DROP_PAGECACHE=0/1.
    bool drop_pagecache = cfg_.dialect == loader::ConfigDialect::MistralLarge5;
    if (const char* env_drop = std::getenv("SPULE_LOAD_DROP_PAGECACHE"); env_drop && env_drop[0]) {
        drop_pagecache = env_flag_true("SPULE_LOAD_DROP_PAGECACHE");
    }
    if (cfg_.dialect == loader::ConfigDialect::MistralLarge5) {
        // The engine keeps the indexer-K cache in the same format as the KV cache (both follow the
        // caller's kv_fp8); a checkpoint that asks for different formats cannot be honoured.
        if (cfg_.dsa_fp8_specified && cfg_.dsa_fp8_indexer != cfg_.dsa_fp8_kv_cache) {
            err = "mistral_large5: dsa_fp8_indexer != dsa_fp8_kv_cache is not supported";
            return SPULE_ERR_UNSUPPORTED_MODEL;
        }
        if (expect_mtp && archive.find(kFlashMtpExl3Marker) == nullptr) {
            err = "mistral_large5: the MTP drafter needs the EXL3-requantized MTP layer (spule_exl3_quant "
                  "merge, then list the merged file in spule-model.json extra_sources with include_prefixes "
                  "[\"mtp_layers.\"]); load with enable_mtp=0";
            return SPULE_ERR_UNSUPPORTED_MODEL;
        }
        // Merges made before fc went F16 carry an EXL3 mtp_linear whose K6 encode clips the
        // hidden-half outliers (cos 0.94); refuse it rather than draft with it.
        if (expect_mtp && archive.find("mtp.fc.trellis") != nullptr) {
            err = "mistral_large5: the merged MTP file holds an EXL3 mtp_linear (an older spule_exl3_quant "
                  "merge); re-merge without it, fc loads unquantized from the checkpoint";
            return SPULE_ERR_UNSUPPORTED_MODEL;
        }
        // The F16 fc slices its input columns per rank as [embedding half | hidden half].
        if (expect_mtp && tp_size_ > 2u) {
            err = "mistral_large5: the MTP drafter supports TP <= 2";
            return SPULE_ERR_UNSUPPORTED_MODEL;
        }
    }
    loader::Exl3ModelInventory inv;
    if (!loader::build_exl3_inventory(archive, inv, err)) {
        return SPULE_ERR_IO;
    }

    if (hipSetDevice(0) != hipSuccess || hipStreamCreate(&stream_) != hipSuccess ||
        hipStreamCreateWithFlags(&aux_stream_, hipStreamNonBlocking) != hipSuccess ||
        hipEventCreateWithFlags(&ev_fork_, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&ev_q_ready_, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&ev_join_, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&ev_mixer_sent_, hipEventDisableTiming) != hipSuccess) {
        err = "failed to initialize HIP device 0 streams/events";
        return SPULE_ERR_HIP;
    }
    // Early budget check: fail before the first upload when the weights alone cannot fit, instead of
    // after minutes of loading with a generic allocation error. The estimate is a lower bound
    // (tensor bytes only); SPULE_LOAD_SKIP_BUDGET_CHECK=1 disables the check. Enforced only for the
    // Flash checkpoint for now: what hipMemGetInfo reports on this UMA part is confirmed at its first
    // load, and the established NemoChonk path must not change behaviour on that unverified number.
    if (cfg_.dialect == loader::ConfigDialect::MistralLarge5) {
        const bool skip_budget = env_flag_true("SPULE_LOAD_SKIP_BUDGET_CHECK");
        const bool with_vision = cfg_.has_vision && cfg.enable_vision != 0u;
        // MTP is loaded only with the EXL3-requantized layer (see stage 3 below); count it only then.
        const bool with_mtp = expect_mtp && archive.find(kFlashMtpExl3Marker) != nullptr;
        const auto budget = loader::estimate_weight_budget(archive, tp_size_, with_mtp, with_vision);
        // On this UMA part hipMemGetInfo may report only the VRAM carve-out while allocations can come
        // from GTT; until that is confirmed, fail only when both it and MemAvailable are too small.
        const uint64_t avail_b = read_mem_available_bytes();
        size_t free_b = 0, total_b = 0;
        if (!skip_budget && hipMemGetInfo(&free_b, &total_b) == hipSuccess && free_b > 0 &&
            budget.per_rank_bytes > std::max<uint64_t>(free_b, avail_b)) {
            constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
            char msg[320];
            std::snprintf(msg, sizeof(msg),
                          "not enough memory for the weights: need >= %.2f GiB per rank, device reports %.2f GiB "
                          "free of %.2f GiB, MemAvailable %.2f GiB (SPULE_LOAD_SKIP_BUDGET_CHECK=1 tries anyway)",
                          static_cast<double>(budget.per_rank_bytes) / kGiB, static_cast<double>(free_b) / kGiB,
                          static_cast<double>(total_b) / kGiB, static_cast<double>(avail_b) / kGiB);
            err = msg;
            return SPULE_ERR_OUT_OF_MEMORY;
        }
    }
    // Ensure async H2D copies from archive's mmap drain before archive destructs on any exit path.
    struct StreamSyncGuard {
        hipStream_t s;
        ~StreamSyncGuard() {
            if (s) (void)hipStreamSynchronize(s);
        }
    } load_sync_guard{stream_};
    strix_context_desc sctx_desc{};
    sctx_desc.struct_size = sizeof(sctx_desc);
    sctx_desc.abi_version = STRIX_TRELLIS_ABI_VERSION;
    sctx_desc.device_ordinal = 0;
    // 64 KiB fused GEMV LDS keeps the one-launch path for 4 rows (MTP depth 3) at Flash's D=5632;
    // default on for Flash only (NemoChonk shapes stay as validated), SPULE_FUSED_BOTH_LDS64=0/1
    // overrides for A/B runs (with 0, four rows round differently from one to three).
    bool wide_fused_lds = cfg_.dialect == loader::ConfigDialect::MistralLarge5;
    if (const char* v = std::getenv("SPULE_FUSED_BOTH_LDS64"); v != nullptr && v[0] != '\0') {
        if (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0) {
            wide_fused_lds = true;
        } else if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0) {
            wide_fused_lds = false;
        } else {
            err = std::string("SPULE_FUSED_BOTH_LDS64 must be 0, 1, true or false (got \"") + v + "\")";
            return SPULE_ERR_INVALID_ARG;
        }
    }
    if (wide_fused_lds) sctx_desc.flags |= STRIX_CONTEXT_FLAG_WIDE_FUSED_LDS;
    const strix_status s_rc = strix_context_create(&sctx_desc, &strix_ctx_);
    if (s_rc != STRIX_SUCCESS) {
        err = std::string("strix_context_create failed: ") + strix_status_string(s_rc);
        return SPULE_ERR_HIP;
    }

    // Build lookup tables for O(1) tensor lookup.
    std::unordered_map<std::string_view, const loader::Exl3LinearSpec*> dense_map;
    dense_map.reserve(inv.dense_linears.size());
    for (const auto& lin : inv.dense_linears) {
        dense_map.emplace(lin.prefix, &lin);
    }

    std::unordered_map<std::string_view, const loader::TensorView*> comp_map;
    comp_map.reserve(inv.companions.size());
    for (const auto& c : inv.companions) {
        comp_map.emplace(c.tensor->name, c.tensor);
    }

    std::map<std::pair<std::string, std::string>, const loader::Exl3ExpertGroupSpec*> exp_map;
    for (const auto& g : inv.expert_groups) {
        exp_map.emplace(std::make_pair(g.layer_prefix, g.proj_name), &g);
    }

    const loader::ShardSpec shard_rep{loader::ShardMode::Replicated, 0u, 1u};
    const loader::ShardSpec shard_col{loader::ShardMode::ColumnParallel, tp_rank_, tp_size_};
    const loader::ShardSpec shard_row{loader::ShardMode::RowParallel, tp_rank_, tp_size_};

    auto prepare_dense = [&](const std::string& prefix,
                             strix_weights& out,
                             const loader::ShardSpec& shard = {}) -> bool {
        auto it = dense_map.find(prefix);
        if (it == dense_map.end()) {
            err = "missing EXL3 linear tensor: " + prefix;
            return false;
        }
        if (!loader::prepare_dense_exl3_linear(strix_ctx_, *it->second, stream_, &out, err, shard)) {
            return false;
        }
        owned_strix_weights_.push_back(out);
        const void* span_ptr = nullptr;
        uint64_t span_bytes = 0;
        if (strix_weights_device_span(out, &span_ptr, &span_bytes) == STRIX_SUCCESS) {
            weight_bytes_ += span_bytes;
        }
        return true;
    };

    auto upload_f32_vec_slice = [&](const std::string& name,
                                    size_t full_expected,
                                    size_t slice_off,
                                    size_t slice_len,
                                    float*& d_out) -> bool {
        auto it = comp_map.find(name);
        if (it == comp_map.end()) {
            err = "missing companion tensor: " + name;
            return false;
        }
        std::vector<float> host;
        if (!decode_view_to_f32(*it->second, host, err)) {
            return false;
        }
        if (host.size() != full_expected || slice_off > full_expected ||
            slice_len > full_expected - slice_off) {
            err = "shape mismatch for " + name + " (expected " + std::to_string(full_expected) +
                  ", got " + std::to_string(host.size()) + ")";
            return false;
        }
        if (!alloc_dev(d_out, slice_len, true, err)) return false;
        if (hipMemcpyAsync(d_out, host.data() + slice_off, slice_len * sizeof(float),
                           hipMemcpyHostToDevice, stream_) != hipSuccess) {
            err = "H2D copy failed for " + name;
            return false;
        }
        if (hipStreamSynchronize(stream_) != hipSuccess) {
            err = "hipStreamSynchronize failed for " + name;
            return false;
        }
        return true;
    };

    auto upload_f32_vec = [&](const std::string& name, size_t expected, float*& d_out) -> bool {
        return upload_f32_vec_slice(name, expected, 0u, expected, d_out);
    };

    auto upload_gdp_conv1d = [&](const std::string& name,
                                 size_t q_full,
                                 size_t k_full,
                                 size_t v_full,
                                 size_t conv_k,
                                 float*& d_out) -> bool {
        const size_t full_ch = q_full + k_full + v_full;
        if (tp_size_ == 1u) {
            return upload_f32_vec(name, full_ch * conv_k, d_out);
        }
        auto it = comp_map.find(name);
        if (it == comp_map.end()) {
            err = "missing companion tensor: " + name;
            return false;
        }
        std::vector<float> host;
        if (!decode_view_to_f32(*it->second, host, err)) return false;
        if (host.size() != full_ch * conv_k) {
            err = "shape mismatch for " + name;
            return false;
        }
        const size_t q_loc = q_full / tp_size_;
        const size_t k_loc = k_full / tp_size_;
        const size_t v_loc = v_full / tp_size_;
        const size_t loc_ch = q_loc + k_loc + v_loc;
        std::vector<float> sliced(loc_ch * conv_k);
        float* dst = sliced.data();
        std::memcpy(dst, host.data() + (tp_rank_ * q_loc) * conv_k, q_loc * conv_k * sizeof(float));
        dst += q_loc * conv_k;
        std::memcpy(dst, host.data() + (q_full + tp_rank_ * k_loc) * conv_k,
                    k_loc * conv_k * sizeof(float));
        dst += k_loc * conv_k;
        std::memcpy(dst, host.data() + (q_full + k_full + tp_rank_ * v_loc) * conv_k,
                    v_loc * conv_k * sizeof(float));
        if (!alloc_dev(d_out, sliced.size(), true, err)) return false;
        if (hipMemcpyAsync(d_out, sliced.data(), sliced.size() * sizeof(float),
                           hipMemcpyHostToDevice, stream_) != hipSuccess ||
            hipStreamSynchronize(stream_) != hipSuccess) {
            err = "H2D copy failed for sliced " + name;
            return false;
        }
        return true;
    };

    auto upload_f16_mat = [&](const std::string& name,
                              size_t rows,
                              size_t cols,
                              uint16_t*& d_out) -> bool {
        auto it = comp_map.find(name);
        if (it == comp_map.end()) {
            err = "missing F16 matrix tensor: " + name;
            return false;
        }
        const loader::TensorView& tv = *it->second;
        if (rows == 0 || cols == 0 || rows > std::numeric_limits<size_t>::max() / cols) {
            err = "invalid F16 matrix dimensions for " + name;
            return false;
        }
        const size_t expected = rows * cols;
        if (tv.shape.size() != 2 || static_cast<size_t>(tv.shape[0]) != rows ||
            static_cast<size_t>(tv.shape[1]) != cols) {
            err = "matrix shape mismatch for " + name;
            return false;
        }
        if (tv.dtype != loader::DType::F16 && tv.dtype != loader::DType::BF16 &&
            tv.dtype != loader::DType::F32) {
            err = "unsupported dtype for F16 matrix " + name;
            return false;
        }
        const size_t elem_sz = loader::dtype_size(tv.dtype);
        if (tv.data == nullptr || expected > std::numeric_limits<size_t>::max() / elem_sz ||
            tv.nbytes != expected * elem_sz) {
            err = "matrix byte size mismatch for " + name;
            return false;
        }
        if (!alloc_dev(d_out, expected, true, err)) return false;
        if (tv.dtype == loader::DType::F16) {
            if (!loader::staged_uploader().copy(d_out, tv.data, expected * sizeof(uint16_t), stream_, err)) {
                err = "H2D copy failed for " + name + ": " + err;
                return false;
            }
            return true;
        }
        std::vector<float> f32;
        if (!decode_view_to_f32(tv, f32, err) || f32.size() != expected) return false;
        std::vector<uint16_t> f16(expected);
        for (size_t i = 0; i < expected; ++i) f16[i] = f32_to_fp16(f32[i]);
        if (hipMemcpyAsync(d_out, f16.data(), expected * sizeof(uint16_t),
                           hipMemcpyHostToDevice, stream_) != hipSuccess) {
            err = "H2D copy failed for converted " + name;
            return false;
        }
        if (hipStreamSynchronize(stream_) != hipSuccess) {
            err = "hipStreamSynchronize failed for converted " + name;
            return false;
        }
        return true;
    };

    // Columns [col0, col0 + ncols) of a [rows, cols] F16/BF16/F32 matrix as F16 [rows, ncols]
    // (a row-parallel shard of an unquantized linear). Values outside the F16 range are refused.
    auto upload_f16_cols = [&](const std::string& name, size_t rows, size_t cols, size_t col0, size_t ncols,
                               uint16_t*& d_out) -> bool {
        auto it = comp_map.find(name);
        if (it == comp_map.end()) {
            err = "missing F16 matrix tensor: " + name;
            return false;
        }
        const loader::TensorView& tv = *it->second;
        if (rows == 0 || ncols == 0 || col0 + ncols > cols || rows > std::numeric_limits<size_t>::max() / cols ||
            tv.shape.size() != 2 || static_cast<size_t>(tv.shape[0]) != rows ||
            static_cast<size_t>(tv.shape[1]) != cols) {
            err = "matrix shape mismatch for " + name;
            return false;
        }
        std::vector<float> f32;
        if (!decode_view_to_f32(tv, f32, err) || f32.size() != rows * cols) {
            if (err.empty()) err = "cannot decode " + name;
            return false;
        }
        std::vector<uint16_t> f16(rows * ncols);
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < ncols; ++c) {
                const float v = f32[r * cols + col0 + c];
                if (!std::isfinite(v) || std::fabs(v) > 65504.0f) {
                    err = "value outside the F16 range in " + name;
                    return false;
                }
                f16[r * ncols + c] = f32_to_fp16(v);
            }
        }
        if (!alloc_dev(d_out, f16.size(), true, err)) return false;
        if (hipMemcpyAsync(d_out, f16.data(), f16.size() * sizeof(uint16_t), hipMemcpyHostToDevice, stream_) !=
                hipSuccess ||
            hipStreamSynchronize(stream_) != hipSuccess) {
            err = "H2D copy failed for " + name;
            return false;
        }
        return true;
    };
    auto upload_f16_mat_pair_sliced = [&](const std::string& name_a,
                                          size_t full_rows_a,
                                          size_t row_off_a,
                                          size_t local_rows_a,
                                          const std::string& name_b,
                                          size_t full_rows_b,
                                          size_t row_off_b,
                                          size_t local_rows_b,
                                          size_t cols,
                                          uint16_t*& d_ab) -> bool {
        auto it_a = comp_map.find(name_a);
        auto it_b = comp_map.find(name_b);
        if (it_a == comp_map.end() || it_b == comp_map.end()) {
            err = "missing F16 matrix pair tensor: " + name_a + " / " + name_b;
            return false;
        }
        if (full_rows_a == 0 || full_rows_b == 0 || local_rows_a == 0 || local_rows_b == 0 ||
            cols == 0 || row_off_a + local_rows_a > full_rows_a ||
            row_off_b + local_rows_b > full_rows_b ||
            full_rows_a > std::numeric_limits<size_t>::max() / cols ||
            full_rows_b > std::numeric_limits<size_t>::max() / cols) {
            err = "invalid matrix pair dimensions for " + name_a + " / " + name_b;
            return false;
        }
        const size_t full_elems_a = full_rows_a * cols;
        const size_t full_elems_b = full_rows_b * cols;
        const size_t loc_elems_a = local_rows_a * cols;
        const size_t loc_elems_b = local_rows_b * cols;
        if (loc_elems_a > std::numeric_limits<size_t>::max() - loc_elems_b) {
            err = "matrix pair element count overflow for " + name_a + " / " + name_b;
            return false;
        }
        const loader::TensorView& tva = *it_a->second;
        const loader::TensorView& tvb = *it_b->second;
        auto validate_part = [&](const loader::TensorView& tv, size_t rows, size_t elems,
                                 const std::string& nm) -> bool {
            if (tv.shape.size() != 2 || static_cast<size_t>(tv.shape[0]) != rows ||
                static_cast<size_t>(tv.shape[1]) != cols) {
                err = "matrix pair shape mismatch for " + nm;
                return false;
            }
            if (tv.dtype != loader::DType::F16 && tv.dtype != loader::DType::BF16 &&
                tv.dtype != loader::DType::F32) {
                err = "unsupported dtype for F16 matrix pair " + nm;
                return false;
            }
            const size_t elem_sz = loader::dtype_size(tv.dtype);
            if (tv.data == nullptr || elems > std::numeric_limits<size_t>::max() / elem_sz ||
                tv.nbytes != elems * elem_sz) {
                err = "matrix pair byte size mismatch for " + nm;
                return false;
            }
            return true;
        };
        if (!validate_part(tva, full_rows_a, full_elems_a, name_a) ||
            !validate_part(tvb, full_rows_b, full_elems_b, name_b)) {
            return false;
        }
        if (!alloc_dev(d_ab, loc_elems_a + loc_elems_b, true, err)) return false;
        auto upload_part = [&](const loader::TensorView& tv, size_t full_elems,
                               size_t off_elems, size_t loc_elems, uint16_t* dst,
                               const std::string& nm) -> bool {
            if (tv.dtype == loader::DType::F16) {
                if (!loader::staged_uploader().copy(dst, tv.data + off_elems * sizeof(uint16_t),
                                                    loc_elems * sizeof(uint16_t), stream_, err)) {
                    err = "H2D copy failed for " + nm + ": " + err;
                    return false;
                }
                return true;
            }
            std::vector<float> f32;
            if (!decode_view_to_f32(tv, f32, err) || f32.size() != full_elems) return false;
            std::vector<uint16_t> f16(loc_elems);
            for (size_t i = 0; i < loc_elems; ++i) f16[i] = f32_to_fp16(f32[off_elems + i]);
            if (hipMemcpyAsync(dst, f16.data(), loc_elems * sizeof(uint16_t),
                               hipMemcpyHostToDevice, stream_) != hipSuccess ||
                hipStreamSynchronize(stream_) != hipSuccess) {
                err = "H2D copy failed for converted " + nm;
                return false;
            }
            return true;
        };
        if (!upload_part(tva, full_elems_a, row_off_a * cols, loc_elems_a, d_ab, name_a) ||
            !upload_part(tvb, full_elems_b, row_off_b * cols, loc_elems_b, d_ab + loc_elems_a, name_b)) {
            d_ab = nullptr;
            return false;
        }
        return true;
    };

    auto upload_gdp_a_neg_exp = [&](const std::string& name,
                                    size_t full_heads,
                                    size_t head_off,
                                    size_t local_heads,
                                    float*& d_out) -> bool {
        auto it = comp_map.find(name);
        if (it == comp_map.end()) {
            err = "missing GDP A_log tensor: " + name;
            return false;
        }
        std::vector<float> host;
        if (!decode_view_to_f32(*it->second, host, err)) return false;
        if (host.size() != full_heads || head_off + local_heads > full_heads) {
            err = "GDP A_log size mismatch for " + name;
            return false;
        }
        for (size_t i = 0; i < local_heads; ++i) {
            host[head_off + i] = -std::exp(host[head_off + i]);
        }
        if (!alloc_dev(d_out, local_heads, true, err)) return false;
        if (hipMemcpyAsync(d_out, host.data() + head_off, local_heads * sizeof(float),
                           hipMemcpyHostToDevice, stream_) != hipSuccess) {
            err = "H2D copy failed for " + name;
            return false;
        }
        if (hipStreamSynchronize(stream_) != hipSuccess) {
            err = "hipStreamSynchronize failed for " + name;
            return false;
        }
        return true;
    };

    auto upload_hc_reader = [&](const std::string& logit_name, float*& d_read_w) -> bool {
        auto it = comp_map.find(logit_name);
        if (it == comp_map.end()) {
            err = "missing HC read_logit tensor: " + logit_name;
            return false;
        }
        std::vector<float> logits;
        if (!decode_view_to_f32(*it->second, logits, err) || logits.size() != 3) {
            err = "invalid HC read_logit tensor: " + logit_name;
            return false;
        }
        float rw[3];
        for (int i = 0; i < 3; ++i) {
            rw[i] = 1.0f / (1.0f + std::exp(-logits[i]));
        }
        if (!alloc_dev(d_read_w, 3, true, err)) return false;
        if (hipMemcpyAsync(d_read_w, rw, sizeof(rw), hipMemcpyHostToDevice, stream_) != hipSuccess) {
            err = "H2D copy failed for " + logit_name;
            return false;
        }
        if (hipStreamSynchronize(stream_) != hipSuccess) {
            err = "hipStreamSynchronize failed for " + logit_name;
            return false;
        }
        return true;
    };

    auto upload_hc_connection = [&](const std::string& prefix,
                                    float*& d_read_w,
                                    float*& d_write_w,
                                    float*& d_mix) -> bool {
        const std::string r_name = prefix + ".reader.read_logit";
        const std::string w_name = prefix + ".writer.write_logit";
        const std::string ret_name = prefix + ".writer.retention_logit";
        auto it_r = comp_map.find(r_name);
        auto it_w = comp_map.find(w_name);
        auto it_ret = comp_map.find(ret_name);
        if (it_r == comp_map.end() || it_w == comp_map.end() || it_ret == comp_map.end()) {
            err = "missing HC connection tensors under " + prefix;
            return false;
        }
        std::vector<float> rl, wl, retl;
        if (!decode_view_to_f32(*it_r->second, rl, err) ||
            !decode_view_to_f32(*it_w->second, wl, err) ||
            !decode_view_to_f32(*it_ret->second, retl, err) ||
            rl.size() != 3 || wl.size() != 3 || retl.size() != 3) {
            err = "invalid HC connection tensor shapes under " + prefix;
            return false;
        }
        float rw[3], ww[3], mix[9];
        kernels::compute_hc_params(
            rl.data(), wl.data(), retl.data(),
            static_cast<float>(cfg_.wide_residual_max_forget),
            rw, ww, mix);
        if (!alloc_dev(d_read_w, 3, true, err) ||
            !alloc_dev(d_write_w, 3, true, err) ||
            !alloc_dev(d_mix, 9, true, err)) {
            return false;
        }
        if (hipMemcpyAsync(d_read_w, rw, sizeof(rw), hipMemcpyHostToDevice, stream_) != hipSuccess ||
            hipMemcpyAsync(d_write_w, ww, sizeof(ww), hipMemcpyHostToDevice, stream_) != hipSuccess ||
            hipMemcpyAsync(d_mix, mix, sizeof(mix), hipMemcpyHostToDevice, stream_) != hipSuccess) {
            err = "H2D copy failed for HC connection " + prefix;
            return false;
        }
        if (hipStreamSynchronize(stream_) != hipSuccess) {
            err = "hipStreamSynchronize failed for HC connection " + prefix;
            return false;
        }
        return true;
    };

    auto load_mqa_weights = [&](const std::string& pfx, MqaLayerWeights& w) -> bool {
        const size_t D = cfg_.hidden_size;
        const size_t idx_h = cfg_.dsa_n_heads;
        const size_t idx_d = cfg_.dsa_head_dim;
        return prepare_dense(pfx + ".mixer.q_proj", w.q_proj, shard_col) &&
               prepare_dense(pfx + ".mixer.k_proj", w.k_proj, shard_rep) &&
               prepare_dense(pfx + ".mixer.v_proj", w.v_proj, shard_rep) &&
               prepare_dense(pfx + ".mixer.o_proj", w.o_proj, shard_row) &&
               upload_f32_vec(pfx + ".mixer.indexer_q_input_norm.weight", D, w.idx_q_in_norm_w) &&
               upload_f32_vec(pfx + ".mixer.indexer_q_input_norm.bias", D, w.idx_q_in_norm_b) &&
               upload_f32_vec(pfx + ".mixer.indexer_k_norm.weight", idx_d, w.idx_k_norm_w) &&
               upload_f32_vec(pfx + ".mixer.indexer_k_norm.bias", idx_d, w.idx_k_norm_b) &&
               (dense_map.count(pfx + ".mixer.indexer_wq_b") > 0
                    ? prepare_dense(pfx + ".mixer.indexer_wq_b", w.idx_wq_b, shard_rep)
                    : upload_f16_mat(pfx + ".mixer.indexer_wq_b.weight", idx_h * idx_d, D, w.idx_wq_b_f16)) &&
               upload_f16_mat(pfx + ".mixer.indexer_wk.weight", idx_d, D, w.idx_wk_f16) &&
               upload_f16_mat(pfx + ".mixer.indexer_weights_proj.weight", idx_h, D, w.idx_wproj_f16);
    };

    // pre_norm: the norm of the router / routed-expert input (the shortcut input). Empty means
    // the layer's own shortcut_moe_pre_norm.
    auto load_moe_weights = [&](const std::string& pfx, bool has_reader, MoeLayerWeights& w,
                                const std::string& pre_norm = std::string()) -> bool {
        const size_t D = cfg_.hidden_size;
        const size_t E = cfg_.num_routed_experts;
        const size_t latent = cfg_.moe_expert_latent_dim;
        const std::string ffn_pfx = pfx + ".ffn";
        if (has_reader) {
            if (!upload_hc_reader(ffn_pfx + ".shortcut_moe_reader.read_logit", w.shortcut_read_w)) {
                return false;
            }
        }
        if (!upload_f32_vec(pre_norm.empty() ? ffn_pfx + ".shortcut_moe_pre_norm.weight" : pre_norm, D,
                            w.shortcut_pre_norm) ||
            !upload_f16_mat(ffn_pfx + ".gate.weight", E, D, w.gate_f16) ||
            !upload_f32_vec(ffn_pfx + ".router_biases", E, w.router_biases) ||
            !upload_f32_vec(ffn_pfx + ".routed_expert_norm.weight", latent, w.routed_norm) ||
            !prepare_dense(ffn_pfx + ".routed_expert_down_proj", w.routed_down, shard_rep) ||
            !prepare_dense(ffn_pfx + ".routed_expert_up_proj", w.routed_up, shard_row) ||
            !prepare_dense(ffn_pfx + ".shared_w1", w.shared_w1, shard_col) ||
            !prepare_dense(ffn_pfx + ".shared_w2", w.shared_w2, shard_row)) {
            return false;
        }
        auto it1 = exp_map.find({ffn_pfx, "w1"});
        auto it2 = exp_map.find({ffn_pfx, "w2"});
        if (it1 == exp_map.end() || it2 == exp_map.end()) {
            err = "missing MoE expert banks under " + ffn_pfx;
            return false;
        }
        if (!loader::pack_expert_bank_to_gpu(*it1->second, stream_, w.w1_bank, err, shard_col) ||
            !loader::pack_expert_bank_to_gpu(*it2->second, stream_, w.w2_bank, err, shard_row)) {
            return false;
        }
        if (w.w1_bank.layout.num_experts != cfg_.num_routed_experts ||
            w.w1_bank.layout.input_dim != cfg_.moe_expert_latent_dim ||
            w.w1_bank.layout.output_dim != local_moe_h_ ||
            w.w2_bank.layout.num_experts != cfg_.num_routed_experts ||
            w.w2_bank.layout.input_dim != local_moe_h_ ||
            w.w2_bank.layout.output_dim != cfg_.moe_expert_latent_dim) {
            err = "MoE expert bank geometry mismatch with config.json under " + ffn_pfx;
            return false;
        }
        weight_bytes_ += w.w1_bank.layout.total_trellis_bytes +
                         w.w1_bank.layout.total_suh_bytes +
                         w.w1_bank.layout.total_svh_bytes +
                         w.w2_bank.layout.total_trellis_bytes +
                         w.w2_bank.layout.total_suh_bytes +
                         w.w2_bank.layout.total_svh_bytes;
        return true;
    };

    // 1. Embeddings, final readout/norm, lm_head.
    const loader::Exl3EmbedSpec* emb_spec = nullptr;
    for (const auto& es : inv.embeddings) {
        if (es.prefix == "model.language_model.embed_tokens") {
            emb_spec = &es;
            break;
        }
    }
    if (emb_spec) {
        if (!loader::validate_exl3_embed(*emb_spec, cfg_.vocab_size, cfg_.hidden_size, err)) {
            return SPULE_ERR_UNSUPPORTED_MODEL;
        }
        if (!kernels::upload_exl3_embed(*emb_spec, stream_, embed_, err)) {
            return SPULE_ERR_HIP;
        }
        weight_bytes_ += emb_spec->trellis->nbytes + emb_spec->signs->nbytes;
    } else if (cfg_.dialect == loader::ConfigDialect::MistralLarge5) {
        // NemoChonk-Flash keeps the token embedding in BF16 (replicated on every rank, 2.75 GiB).
        const loader::TensorView* table = archive.find("model.language_model.embed_tokens.weight");
        if (table == nullptr) {
            err = "missing token embedding model.language_model.embed_tokens.weight";
            return SPULE_ERR_UNSUPPORTED_MODEL;
        }
        if (!kernels::validate_bf16_embed(*table, cfg_.vocab_size, cfg_.hidden_size, err)) {
            return SPULE_ERR_UNSUPPORTED_MODEL;
        }
        if (!kernels::upload_bf16_embed(*table, cfg_.vocab_size, cfg_.hidden_size, stream_, embed_, err)) {
            return SPULE_ERR_HIP;
        }
        weight_bytes_ += table->nbytes;
        if (drop_pagecache) archive.release_pages(*table);
    } else {
        err = "missing quantized embedding model.language_model.embed_tokens";
        return SPULE_ERR_UNSUPPORTED_MODEL;
    }

    if (!upload_hc_reader("model.language_model.wide_residual_readout.read_logit", d_final_read_w_) ||
        !upload_f32_vec("model.language_model.norm.weight", cfg_.hidden_size, d_final_norm_)) {
        return SPULE_ERR_IO;
    }
    const uint64_t wb_before_lm_head = weight_bytes_;
    if (!prepare_dense("lm_head", lm_head_, shard_col)) {
        return SPULE_ERR_IO;
    }
    lm_head_bytes_ = weight_bytes_ - wb_before_lm_head;

    // 2. Trunk layers (skipping vision weights in M2).
    const uint64_t wb_before_trunk = weight_bytes_;
    uint64_t trunk_moe_bank_bytes = 0;
    moe_expert_bytes_.clear();
    layers_.resize(parsed_specs.size());
    mqa_layer_indices_.clear();
    gdp_layer_indices_.clear();
    n_gdp_ = 0;
    n_mqa_ = 0;
    n_moe_ = 0;
    for (size_t il = 0; il < parsed_specs.size(); ++il) {
        TrunkLayer& L = layers_[il];
        L.spec = parsed_specs[il];
        const std::string pfx = "model.language_model.layers." + std::to_string(il);

        if (!upload_hc_connection(pfx + ".attention_connection",
                                  L.attn_read_w, L.attn_write_w, L.attn_mix) ||
            !upload_f32_vec(pfx + ".attention_norm.weight", cfg_.hidden_size, L.attn_norm)) {
            return SPULE_ERR_IO;
        }

        if (L.spec.mixer == loader::MixerType::Gdp) {
            L.gdp_slot = static_cast<int>(n_gdp_++);
            gdp_layer_indices_.push_back(il);
            const size_t H_full = cfg_.num_qk_heads;
            const size_t H_loc = local_gdp_heads_;
            const size_t H_off = static_cast<size_t>(tp_rank_) * H_loc;
            const size_t P = cfg_.num_householder;
            const size_t D = cfg_.hidden_size;
            const size_t dv_full = cfg_.num_v_heads * cfg_.v_head_dim;
            const size_t dv_loc = H_loc * cfg_.v_head_dim;
            const size_t q_full = H_full * cfg_.qk_head_dim;
            const size_t k_full = H_full * P * cfg_.qk_head_dim;
            const size_t v_full = cfg_.num_v_heads * P * cfg_.v_head_dim;
            if (!prepare_dense(pfx + ".mixer.q_proj", L.gdp.q_proj, shard_col) ||
                !prepare_dense(pfx + ".mixer.k_proj", L.gdp.k_proj, shard_col) ||
                !prepare_dense(pfx + ".mixer.v_proj", L.gdp.v_proj, shard_col) ||
                !prepare_dense(pfx + ".mixer.o_gate_proj", L.gdp.o_gate_proj, shard_col) ||
                !prepare_dense(pfx + ".mixer.o_proj", L.gdp.o_proj, shard_row) ||
                !upload_f16_mat_pair_sliced(pfx + ".mixer.decay_proj.weight",
                                            H_full, H_off, H_loc,
                                            pfx + ".mixer.beta_proj.weight",
                                            H_full * P, H_off * P, H_loc * P,
                                            D, L.gdp.decay_beta_f16) ||
                !upload_gdp_conv1d(pfx + ".mixer.conv1d.weight",
                                   q_full, k_full, v_full, cfg_.conv_kernel_size,
                                   L.gdp.conv1d_w) ||
                !upload_gdp_a_neg_exp(pfx + ".mixer.A_log", H_full, H_off, H_loc, L.gdp.ssm_a) ||
                !upload_f32_vec_slice(pfx + ".mixer.dt_bias", H_full, H_off, H_loc, L.gdp.dt_bias) ||
                !upload_f32_vec_slice(pfx + ".mixer.o_norm.weight",
                                      dv_full, H_off * cfg_.v_head_dim, dv_loc, L.gdp.o_norm)) {
                return SPULE_ERR_IO;
            }
        } else {
            L.mqa_slot = static_cast<int>(n_mqa_++);
            mqa_layer_indices_.push_back(il);
            if (!load_mqa_weights(pfx, L.mqa)) {
                return SPULE_ERR_IO;
            }
        }

        if (L.spec.ffn == loader::FfnType::Dense) {
            if (!upload_hc_connection(pfx + ".ffn_connection",
                                      L.ffn_read_w, L.ffn_write_w, L.ffn_mix) ||
                !upload_f32_vec(pfx + ".ffn_norm.weight", cfg_.hidden_size, L.ffn_norm) ||
                !prepare_dense(pfx + ".ffn.w1", L.dense_w1, shard_col) ||
                !prepare_dense(pfx + ".ffn.w2", L.dense_w2, shard_row)) {
                return SPULE_ERR_IO;
            }
        } else if (L.spec.ffn == loader::FfnType::Moe) {
            if (!upload_hc_connection(pfx + ".ffn_connection",
                                      L.ffn_read_w, L.ffn_write_w, L.ffn_mix) ||
                !upload_f32_vec(pfx + ".ffn_norm.weight", cfg_.hidden_size, L.ffn_norm) ||
                !load_moe_weights(pfx, true, L.moe)) {
                return SPULE_ERR_IO;
            }
            L.moe_slot = static_cast<int>(n_moe_++);
            const uint64_t bank_bytes =
                L.moe.w1_bank.layout.total_trellis_bytes +
                L.moe.w1_bank.layout.total_suh_bytes +
                L.moe.w1_bank.layout.total_svh_bytes +
                L.moe.w2_bank.layout.total_trellis_bytes +
                L.moe.w2_bank.layout.total_suh_bytes +
                L.moe.w2_bank.layout.total_svh_bytes;
            trunk_moe_bank_bytes += bank_bytes;
            moe_expert_bytes_.push_back(
                L.moe.w1_bank.layout.num_experts > 0
                    ? (bank_bytes / L.moe.w1_bank.layout.num_experts)
                    : 0u);
        }
        if (drop_pagecache) {
            if (hipStreamSynchronize(stream_) != hipSuccess) {
                err = "hipStreamSynchronize failed after loading layer " + std::to_string(il);
                return SPULE_ERR_HIP;
            }
            (void)archive.release_pages_with_prefix(pfx + ".");
        }
    }
    trunk_dense_bytes_ = (weight_bytes_ - wb_before_trunk) - trunk_moe_bank_bytes;

    // 3. Optional single-stream MTP layer (mtp.layers.0).
    mtp_dense_bytes_ = 0;
    mtp_routed_per_tok_bytes_ = 0;
    // Flash: fc stays unquantized (F16, row-parallel like the EXL3 fc); the rest of the layer is the
    // EXL3 requant. NemoChonk: everything EXL3 as shipped.
    const bool mtp_fc_f16 = expect_mtp && cfg_.dialect == loader::ConfigDialect::MistralLarge5;
    auto load_mtp_fc = [&]() -> bool {
        if (!mtp_fc_f16) return prepare_dense("mtp.fc", mtp_.fc, shard_row);
        const size_t D2 = static_cast<size_t>(cfg_.hidden_size) * 2u;
        std::fprintf(stderr, "spule[rank=%u]: MTP fc unquantized (F16), MoE on the ffn_norm output\n", tp_rank_);
        return upload_f16_cols("mtp.fc.weight", cfg_.hidden_size, D2,
                               static_cast<size_t>(tp_rank_) * local_mtp_fc_in_, local_mtp_fc_in_, mtp_.fc_f16);
    };
    if (expect_mtp && (mtp_fc_f16 || dense_map.count("mtp.fc") > 0)) {
        const uint64_t wb_before_mtp = weight_bytes_;
        const std::string mpfx = "mtp.layers.0";
        if (!upload_f32_vec("mtp.pre_fc_norm_embedding.weight", cfg_.hidden_size, mtp_.pre_fc_norm_embed) ||
            !upload_f32_vec("mtp.pre_fc_norm_hidden.weight", cfg_.hidden_size, mtp_.pre_fc_norm_hidden) ||
            !load_mtp_fc() ||
            !upload_f32_vec(mpfx + ".attention_norm.weight", cfg_.hidden_size, mtp_.attn_norm) ||
            !load_mqa_weights(mpfx, mtp_.mqa) ||
            !upload_f32_vec(mpfx + ".ffn_norm.weight", cfg_.hidden_size, mtp_.ffn_norm) ||
            !upload_f32_vec("mtp.norm.weight", cfg_.hidden_size, mtp_.final_norm)) {
            return SPULE_ERR_IO;
        }
        mtp_.is_moe = cfg_.mtp_is_moe;
        if (mtp_.is_moe) {
            // Flash's MTP layer has no shortcut MoE (no shortcut_moe_pre_norm): router, routed and
            // shared experts all read the ffn_norm output (run_mtp_tail). ffn_norm only fills the
            // unused shortcut-norm slot there.
            const bool flash = cfg_.dialect == loader::ConfigDialect::MistralLarge5;
            mtp_.moe_on_ffn_input = flash;
            if (!load_moe_weights(mpfx, false, mtp_.moe, flash ? mpfx + ".ffn_norm.weight" : std::string())) {
                return SPULE_ERR_IO;
            }
        } else {
            if (!prepare_dense(mpfx + ".ffn.w1", mtp_.dense_w1, shard_col) ||
                !prepare_dense(mpfx + ".ffn.w2", mtp_.dense_w2, shard_row)) {
                return SPULE_ERR_IO;
            }
        }
        const uint64_t mtp_total_bytes = weight_bytes_ - wb_before_mtp;
        if (mtp_.is_moe && mtp_.moe.w1_bank.layout.num_experts > 0) {
            const uint64_t mtp_bank_bytes =
                mtp_.moe.w1_bank.layout.total_trellis_bytes +
                mtp_.moe.w1_bank.layout.total_suh_bytes +
                mtp_.moe.w1_bank.layout.total_svh_bytes +
                mtp_.moe.w2_bank.layout.total_trellis_bytes +
                mtp_.moe.w2_bank.layout.total_suh_bytes +
                mtp_.moe.w2_bank.layout.total_svh_bytes;
            mtp_dense_bytes_ = mtp_total_bytes - mtp_bank_bytes;
            mtp_routed_per_tok_bytes_ =
                (mtp_bank_bytes * cfg_.num_experts_per_tok) / mtp_.moe.w1_bank.layout.num_experts;
        } else {
            mtp_dense_bytes_ = mtp_total_bytes;
        }
        mtp_.present = true;
    }

    if (cfg_.has_vision && cfg.enable_vision != 0u) {
        const SpuleStatus vst = vision_.load(cfg_, inv, strix_ctx_, stream_, weight_bytes_, err);
        if (vst != SPULE_OK) {
            return vst;
        }
        if (vision_.f16_linear_count() > 0u) {
            std::fprintf(stderr, "spule[rank=%u]: vision tower: %u linears unquantized (F16 WMMA GEMM)\n", tp_rank_,
                         vision_.f16_linear_count());
        }
    }

    if (hipStreamSynchronize(stream_) != hipSuccess) {
        err = "hipStreamSynchronize failed after model upload";
        return SPULE_ERR_HIP;
    }

    if (!alloc_scratch(err)) {
        return SPULE_ERR_OUT_OF_MEMORY;
    }
    const bool splits_index = std::any_of(layers_.begin(), layers_.end(), [](const TrunkLayer& L) {
        return L.spec.mixer == loader::MixerType::SparseMqa && L.spec.ffn == loader::FfnType::Moe &&
               !L.mqa.idx_wq_b;
    });
    if (splits_index && aux_stream_enabled() &&
        (hipStreamCreateWithFlags(&index_stream_, hipStreamNonBlocking) != hipSuccess ||
         hipEventCreateWithFlags(&ev_index_join_, hipEventDisableTiming) != hipSuccess)) {
        err = "failed to create the indexer stream";
        return SPULE_ERR_HIP;
    }
    if (dmb_wanted) {
        // No fallback to the single-batch path on failure: both TP ranks must split the same way.
        // The sequential reference mode runs on the main buffers and needs no second set.
        if (!dmb_reference_) {
            const SpuleStatus dst = init_dmb(err);
            if (dst != SPULE_OK) return dst;
        }
        dmb_enabled_ = true;
    }
    if (mtp_.present && use_q1s_draft_) {
        std::string q1s_err;
        bool q1s_oom = false;
        if (kernels::build_exl3_q1s_head(lm_head_, stream_, q1s_head_, q1s_err, &q1s_oom)) {
            pool_bytes_ += q1s_head_.q1s_bytes + q1s_head_.scratch_bytes;
            // NemoChonk only: one Q1s-head draft call is 1.43 ms of a 23.0 ms step (TP=1), 1.14 of
            // 15.0 (TP=2). Flash keeps its default until its own cost table is measured.
            if (!step_cost_overridden && cfg_.dialect != loader::ConfigDialect::MistralLarge5) {
                mtp_cost_.step_cost = cost_legacy ? 0.065f : ((tp_size_ > 1u) ? 0.076f : 0.062f);
            }
        } else if (!q1s_err.empty()) {
            err = q1s_err;
            return q1s_oom ? SPULE_ERR_OUT_OF_MEMORY : SPULE_ERR_HIP;
        } else {
            use_q1s_draft_ = false;
        }
    }
    // With two ranks the first MTP step adds the other rank's head to this.
    coupled_drafts_ready_ = coupled_sampling_ && q1s_head_.ready();
    if (!ensure_decode_plans(1, false, err)) {
        return SPULE_ERR_HIP;
    }
    if (mtp_.present) {
        const int max_r = static_cast<int>(
            std::min<uint32_t>(mtp_drafts_, static_cast<uint32_t>(kMaxVerifyTokens - 1)) + 1u);
        for (int r = 2; r <= max_r; ++r) {
            if (!ensure_decode_plans(r, true, err)) {
                return SPULE_ERR_HIP;
            }
        }
    }
    if (profile_enabled_) {
        prof_slots_.resize(kProfSlotCap);
        for (auto& sl : prof_slots_) {
            if (hipEventCreate(&sl.start) != hipSuccess ||
                hipEventCreate(&sl.stop) != hipSuccess) {
                err = "failed to create profiling HIP events";
                return SPULE_ERR_HIP;
            }
        }
    }
    if (wide_fused_lds) {
        // The 64 KiB budget is taken only when the device probe passes; say which one is live so an
        // A/B run cannot silently compare identical configurations.
        strix_trellis::DeviceWeights dw{};
        const bool known = lm_head_ != nullptr && strix_trellis::get_device_weights(lm_head_, dw);
        std::fprintf(stderr, "spule[rank=%u]: fused GEMV LDS budget %s\n", tp_rank_,
                     !known ? "unknown"
                     : dw.fused_both_lds_budget >= 65536u ? "64 KiB" : "48 KiB (64 KiB probe failed)");
    }
    return SPULE_OK;
}

bool NemoChonkEngine::alloc_scratch(std::string& err) {
    const size_t N = prefill_chunk_;
    const size_t D = cfg_.hidden_size;
    const size_t H_gdp = local_gdp_heads_;
    const size_t P = cfg_.num_householder;
    const size_t d_q = H_gdp * cfg_.qk_head_dim;
    const size_t d_k = H_gdp * P * cfg_.qk_head_dim;
    const size_t d_v = H_gdp * P * cfg_.v_head_dim;
    const size_t d_g = H_gdp * cfg_.v_head_dim;
    const size_t mqa_q_dim = static_cast<size_t>(local_mqa_heads_) * cfg_.head_dim;
    const size_t mqa_kv_dim = static_cast<size_t>(cfg_.num_key_value_heads) * cfg_.head_dim;
    if (!alloc_chunk_scratch(N, err)) return false;

    gdp_conv_stride_floats_ = 0u;
    gdp_ssm_stride_floats_ = 0u;
    gdp_ssm_base_floats_ = 0u;
    gdp_blob_bytes_ = 0u;
    if (n_gdp_ > 0u) {
        const size_t conv_elems =
            (cfg_.conv_kernel_size > 1u ? static_cast<size_t>(cfg_.conv_kernel_size - 1u) : 0u) *
            gdp_channels_;
        const size_t ssm_elems =
            static_cast<size_t>(local_gdp_heads_) * cfg_.qk_head_dim * cfg_.v_head_dim;
        gdp_conv_stride_floats_ = (conv_elems + 63u) & ~size_t(63u);  // 256-byte aligned
        gdp_ssm_stride_floats_ = (ssm_elems + 63u) & ~size_t(63u);    // 256-byte aligned
        gdp_ssm_base_floats_ = static_cast<size_t>(n_gdp_) * gdp_conv_stride_floats_;
        gdp_blob_bytes_ =
            static_cast<size_t>(n_gdp_) * (gdp_conv_stride_floats_ + gdp_ssm_stride_floats_) * sizeof(float);
    }
    if (!alloc_dev(d_active_gdp_blob_, 1u, true, err) ||
        !alloc_dev(d_active_last_hidden_, D, false, err)) {
        return false;
    }
    active_gdp_blob_ptr_ = nullptr;

    if (telemetry_level_ > 0 && n_moe_ > 0) {
        const size_t telem_elems =
            static_cast<size_t>(n_moe_) * kMaxVerifyTokens * cfg_.num_experts_per_tok;
        if (!alloc_dev(d_telem_moe_ids_, telem_elems, false, err)) {
            return false;
        }
        telem_host_ids_.assign(telem_elems, -1);
        telem_seen_.assign(cfg_.num_routed_experts, 0u);
    }

    // Logits & argmax
    const size_t logit_rows = mtp_.present ? static_cast<size_t>(kMaxVerifyTokens) : 1u;
    if (!alloc_dev(d_logits_, logit_rows * local_vocab_, false, err) ||
        !alloc_dev(argmax_scratch_.block_max, kernels::ArgmaxScratch::kBlocks, false, err) ||
        !alloc_dev(argmax_scratch_.block_idx, kernels::ArgmaxScratch::kBlocks, false, err) ||
        !alloc_dev(argmax_scratch_.block_sum, kernels::ArgmaxScratch::kBlocks, false, err) ||
        !alloc_dev(argmax_scratch_.out_id, static_cast<size_t>(kMaxVerifyTokens), false, err) ||
        !alloc_dev(argmax_scratch_.out_prob, static_cast<size_t>(kMaxVerifyTokens), false, err) ||
        !alloc_dev(argmax_scratch_.out_max, static_cast<size_t>(kMaxVerifyTokens), false, err) ||
        !alloc_dev(argmax_scratch_.out_sum, static_cast<size_t>(kMaxVerifyTokens), false, err) ||
        !alloc_dev(d_min_p_buf_, static_cast<size_t>(kMaxVerifyTokens) * kMinPRowEntries, false, err)) {
        return false;
    }

    // MTP scratch + verify rollback snapshots (1 post-t0 SSM snapshot + tiny replay inputs)
    if (mtp_.present) {
        const size_t conv_per_tok = static_cast<size_t>(cfg_.conv_kernel_size - 1u) * gdp_channels_;
        const size_t ssm_per_tok =
            static_cast<size_t>(local_gdp_heads_) * cfg_.qk_head_dim * cfg_.v_head_dim;
        const size_t replay_toks = static_cast<size_t>(kMaxVerifyTokens - 2);
        if (!alloc_dev(d_mtp_concat_, N * static_cast<size_t>(local_mtp_fc_in_), false, err) ||
            !alloc_dev(d_mtp_x_, N * D, false, err) ||
            !alloc_dev(d_mtp_res_, N * D, false, err) ||
            !alloc_dev(d_mtp_h_a_, D, false, err) ||
            !alloc_dev(d_mtp_h_b_, D, false, err) ||
            !alloc_dev(d_chunk_h_, N * D, false, err) ||
            !alloc_dev(d_step_conv_, static_cast<size_t>(n_gdp_) * kMaxVerifyTokens * conv_per_tok, false, err) ||
            !alloc_dev(d_step_ssm_, static_cast<size_t>(n_gdp_) * ssm_per_tok, false, err) ||
            !alloc_dev(d_step_mixed_, static_cast<size_t>(n_gdp_) * replay_toks * gdp_channels_, false, err) ||
            !alloc_dev(d_step_alpha_, static_cast<size_t>(n_gdp_) * replay_toks * H_gdp, false, err) ||
            !alloc_dev(d_step_beta_, static_cast<size_t>(n_gdp_) * replay_toks * H_gdp * P, false, err)) {
            return false;
        }
    }

    // Pre-size strix-trellis dynamic workspace ONCE across all dense weights & shapes so
    // d_strix_ws_ never reallocates after linear_plans_ or HIP graphs freeze its address.
    size_t max_ws = kDefaultStrixWsBytes;
    size_t max_decode_ws = 4u * 1024u * 1024u;
    auto query_ws = [&](strix_weights w, const float* d_in, float* d_out,
                        int rows, int in_dim, int out_dim) -> bool {
        if (!w || rows <= 0) return true;
        strix_matmul_desc desc{};
        strix_matmul_desc_init(&desc);
        desc.weights = w;
        desc.alpha = 1.0f;
        desc.beta = 0.0f;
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
        uint64_t need = 0;
        const strix_status rc = strix_matmul_workspace_bytes(strix_ctx_, &desc, &need);
        if (rc != STRIX_SUCCESS) {
            err = std::string("strix_matmul_workspace_bytes pre-size failed: ") +
                  strix_status_string(rc);
            return false;
        }
        if (need > max_ws) max_ws = static_cast<size_t>(need);
        if (rows <= kMaxVerifyTokens && need > max_decode_ws) {
            max_decode_ws = static_cast<size_t>(need);
        }
        return true;
    };
    const int Di = static_cast<int>(D);
    const int qi_gdp = static_cast<int>(d_q);
    const int ki_gdp = static_cast<int>(d_k);
    const int vi_gdp = static_cast<int>(d_v);
    const int gi_gdp = static_cast<int>(d_g);
    const int q_mqa = static_cast<int>(mqa_q_dim);
    const int kv_mqa = static_cast<int>(mqa_kv_dim);
    const int n_ff_d = static_cast<int>(local_n_ff_);
    const int latent_i = static_cast<int>(cfg_.moe_expert_latent_dim);
    const int routed_up_in_i = static_cast<int>(local_routed_up_in_);
    const float* routed_up_src = (tp_size_ > 1u) ? d_latent_shard_ : d_latent_out_;
    const int moe_h_i = static_cast<int>(local_moe_h_);
    const int vocab_i = static_cast<int>(local_vocab_);
    const int mtp_fc_in_i = static_cast<int>(local_mtp_fc_in_);
    int ws_rows[kMaxVerifyTokens + 3];
    int n_ws_rows = 0;
    for (int r = 1; r <= kMaxVerifyTokens; ++r) ws_rows[n_ws_rows++] = r;
    for (int extra_r : {63, 255}) {
        if (extra_r > kMaxVerifyTokens && extra_r < static_cast<int>(prefill_chunk_)) {
            ws_rows[n_ws_rows++] = extra_r;
        }
    }
    ws_rows[n_ws_rows++] = static_cast<int>(prefill_chunk_);
    for (int ri = 0; ri < n_ws_rows; ++ri) {
        const int r = ws_rows[ri];
        for (const auto& L : layers_) {
            if (L.spec.mixer == loader::MixerType::Gdp) {
                if (!query_ws(L.gdp.q_proj, d_cur_, d_q_, r, Di, qi_gdp) ||
                    !query_ws(L.gdp.k_proj, d_cur_, d_k_, r, Di, ki_gdp) ||
                    !query_ws(L.gdp.v_proj, d_cur_, d_v_, r, Di, vi_gdp) ||
                    !query_ws(L.gdp.o_gate_proj, d_cur_, d_gate_, r, Di, gi_gdp) ||
                    !query_ws(L.gdp.o_proj, d_gdp_out_, d_upd_, r, gi_gdp, Di)) {
                    return false;
                }
            } else {
                if (!query_ws(L.mqa.q_proj, d_cur_, d_mqa_q_, r, Di, q_mqa) ||
                    !query_ws(L.mqa.k_proj, d_cur_, d_mqa_k_, r, Di, kv_mqa) ||
                    !query_ws(L.mqa.v_proj, d_cur_, d_mqa_v_, r, Di, kv_mqa) ||
                    !query_ws(L.mqa.o_proj, d_mqa_out_, d_upd_, r, q_mqa, Di) ||
                    !query_ws(L.mqa.idx_wq_b, d_tmp_d_, d_idx_q_, r, Di, static_cast<int>(cfg_.dsa_n_heads * cfg_.dsa_head_dim))) {
                    return false;
                }
            }
            if (L.spec.ffn == loader::FfnType::Dense) {
                if (!query_ws(L.dense_w1, d_cur_, d_ffn_mid_, r, Di, n_ff_d) ||
                    !query_ws(L.dense_w2, d_ffn_mid_, d_upd_, r, n_ff_d, Di)) {
                    return false;
                }
            } else if (L.spec.ffn == loader::FfnType::Moe) {
                if (!query_ws(L.moe.routed_down, d_shortcut_, d_latent_in_, r, Di, latent_i) ||
                    !query_ws(L.moe.routed_up, routed_up_src, d_upd_, r, routed_up_in_i, Di) ||
                    !query_ws(L.moe.shared_w1, d_cur_, d_ffn_mid_, r, Di, moe_h_i) ||
                    !query_ws(L.moe.shared_w2, d_ffn_mid_, d_upd_, r, moe_h_i, Di)) {
                    return false;
                }
            }
        }
        if (mtp_.present) {
            if (!query_ws(mtp_.fc, d_mtp_concat_, d_mtp_x_, r, mtp_fc_in_i, Di) ||
                !query_ws(mtp_.mqa.q_proj, d_cur_, d_mqa_q_, r, Di, q_mqa) ||
                !query_ws(mtp_.mqa.k_proj, d_cur_, d_mqa_k_, r, Di, kv_mqa) ||
                !query_ws(mtp_.mqa.v_proj, d_cur_, d_mqa_v_, r, Di, kv_mqa) ||
                !query_ws(mtp_.mqa.o_proj, d_mqa_out_, d_upd_, r, q_mqa, Di) ||
                !query_ws(mtp_.mqa.idx_wq_b, d_tmp_d_, d_idx_q_, r, Di, static_cast<int>(cfg_.dsa_n_heads * cfg_.dsa_head_dim))) {
                return false;
            }
            if (mtp_.is_moe) {
                // Plans key on the input buffer: Flash's MTP routes on d_cur_ (run_mtp_tail).
                const float* mtp_routed_in = mtp_.moe_on_ffn_input ? d_cur_ : d_shortcut_;
                if (!query_ws(mtp_.moe.routed_down, mtp_routed_in, d_latent_in_, r, Di, latent_i) ||
                    !query_ws(mtp_.moe.routed_up, routed_up_src, d_upd_, r, routed_up_in_i, Di) ||
                    !query_ws(mtp_.moe.shared_w1, d_cur_, d_ffn_mid_, r, Di, moe_h_i) ||
                    !query_ws(mtp_.moe.shared_w2, d_ffn_mid_, d_upd_, r, moe_h_i, Di)) {
                    return false;
                }
            } else {
                if (!query_ws(mtp_.dense_w1, d_cur_, d_ffn_mid_, r, Di, n_ff_d) ||
                    !query_ws(mtp_.dense_w2, d_ffn_mid_, d_upd_, r, n_ff_d, Di)) {
                    return false;
                }
            }
        }
        if (r == 1 || (mtp_.present && r <= kMaxVerifyTokens)) {
            if (!query_ws(lm_head_, d_cur_, d_logits_, r, Di, vocab_i)) return false;
        }
    }
    if (vision_.loaded()) {
        if (!vision_.query_max_workspace_bytes(strix_ctx_, max_ws, err)) return false;
    }
    if (!ensure_strix_ws(max_ws, err)) return false;
    if (hipMalloc(&d_strix_ws_aux_, max_decode_ws) != hipSuccess) {
        err = "hipMalloc aux strix workspace failed";
        return false;
    }
    strix_ws_aux_bytes_ = max_decode_ws;
    pool_bytes_ += max_decode_ws;

    return alloc_dev(d_routed_up_, static_cast<size_t>(kMaxVerifyTokens) * D, false, err);
}

bool NemoChonkEngine::ensure_strix_ws(size_t need_bytes, std::string& err) {
    if (need_bytes <= strix_ws_bytes_) return true;
    if (!linear_plans_.empty()) {
        err = "cannot grow strix workspace while linear plans are active (need " +
              std::to_string(need_bytes) + ", have " + std::to_string(strix_ws_bytes_) + ")";
        return false;
    }
    if (stream_) (void)hipStreamSynchronize(stream_);
    if (d_strix_ws_) {
        (void)hipFree(d_strix_ws_);
        pool_bytes_ -= strix_ws_bytes_;
        d_strix_ws_ = nullptr;
        strix_ws_bytes_ = 0;
    }
    hipError_t rc = hipMalloc(&d_strix_ws_, need_bytes);
    if (rc != hipSuccess && trim_session_pool()) {
        (void)hipGetLastError();
        rc = hipMalloc(&d_strix_ws_, need_bytes);
    }
    if (rc != hipSuccess) {
        (void)hipGetLastError();
        d_strix_ws_ = nullptr;
        err = std::string("hipMalloc strix workspace failed: ") + hipGetErrorString(rc);
        return false;
    }
    strix_ws_bytes_ = need_bytes;
    pool_bytes_ += need_bytes;
    return true;
}

bool NemoChonkEngine::ensure_idx_scores_cap(size_t need_floats, std::string& err) {
    if (need_floats <= idx_scores_cap_floats_) return true;
    if (stream_) (void)hipStreamSynchronize(stream_);
    if (index_stream_) (void)hipStreamSynchronize(index_stream_);
    if (d_idx_scores_) {
        (void)hipFree(d_idx_scores_);
        pool_bytes_ -= idx_scores_cap_floats_ * sizeof(float);
        d_idx_scores_ = nullptr;
        idx_scores_cap_floats_ = 0;
    }
    void* raw = nullptr;
    const size_t bytes = need_floats * sizeof(float);
    hipError_t rc = hipMalloc(&raw, bytes);
    if (rc != hipSuccess && trim_session_pool()) {
        (void)hipGetLastError();
        rc = hipMalloc(&raw, bytes);
    }
    if (rc != hipSuccess) {
        (void)hipGetLastError();
        err = std::string("hipMalloc idx_scores failed: ") + hipGetErrorString(rc);
        return false;
    }
    d_idx_scores_ = static_cast<float*>(raw);
    idx_scores_cap_floats_ = need_floats;
    pool_bytes_ += bytes;
    return true;
}

}  // namespace spule::models
