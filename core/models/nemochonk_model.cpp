// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "models/nemochonk_model.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <numeric>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>

#include "kernels/exl3_moe.hpp"
#include "kernels/vision_ops.hpp"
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
constexpr size_t kMaxIdxScoresBytes = 64u * 1024u * 1024u;
constexpr size_t kMaxRecentTokens = 2048u;

// Bump with every change to the order or content of a snapshot's payload.
constexpr uint32_t kSnapshotLayoutVersion = 1u;
// Host staging buffer for streaming a snapshot into device memory.
constexpr size_t kSnapshotStageBytes = 32u << 20;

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

// Identity of the running program: device, inode, size and modification time of its file.
// What the cached bytes mean (the fp8 encoding of the KV rows, the order inside the recurrent
// state) belongs to the kernels, not to the payload layout, so a snapshot only loads into the
// build that wrote it. Without /proc no snapshot outlives the process.
uint64_t program_identity() {
    engine::Fnv1a64 f;
    f.val(static_cast<uint32_t>(SPULE_API_VERSION));
    struct stat st {};
    if (::stat("/proc/self/exe", &st) == 0) {
        f.val(static_cast<uint64_t>(st.st_dev));
        f.val(static_cast<uint64_t>(st.st_ino));
        f.val(static_cast<uint64_t>(st.st_size));
        f.val(static_cast<int64_t>(st.st_mtim.tv_sec));
        f.val(static_cast<int64_t>(st.st_mtim.tv_nsec));
    } else {
        f.val(static_cast<int64_t>(::getpid()));
        f.val(static_cast<int64_t>(std::chrono::steady_clock::now().time_since_epoch().count()));
    }
    return f.h;
}
constexpr size_t kProfSlotCap = 4096u;

bool is_stop_token(const SpuleSamplingParams& p, uint32_t tok) noexcept {
    const uint32_t n = std::min<uint32_t>(p.n_stop_tokens, SPULE_MAX_STOP_TOKENS);
    for (uint32_t i = 0; i < n; ++i) {
        if (p.stop_tokens[i] == tok) return true;
    }
    return false;
}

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

inline bool is_cancelled(uint8_t* cancel) {
    if (cancel == nullptr) return false;
    return std::atomic_ref<uint8_t>(*cancel).load(std::memory_order_relaxed) != 0;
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

double ms_between(
    std::chrono::steady_clock::time_point t0,
    std::chrono::steady_clock::time_point t1) {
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

}  // namespace

NemoChonkSession::~NemoChonkSession() {
    if (d_gdp_blob) {
        (void)hipFree(d_gdp_blob);
        d_gdp_blob = nullptr;
    }
    gdp_conv_state.clear();
    gdp_ssm_state.clear();
    for (MqaCacheBuf& c : mqa_cache) {
        if (c.kv_fp8) (void)hipFree(c.kv_fp8);
        if (c.idx_fp8) (void)hipFree(c.idx_fp8);
        if (c.k_fp16) (void)hipFree(c.k_fp16);
        if (c.v_fp16) (void)hipFree(c.v_fp16);
        if (c.idx_fp16) (void)hipFree(c.idx_fp16);
    }
    if (mtp_cache.kv_fp8) (void)hipFree(mtp_cache.kv_fp8);
    if (mtp_cache.idx_fp8) (void)hipFree(mtp_cache.idx_fp8);
    if (mtp_cache.k_fp16) (void)hipFree(mtp_cache.k_fp16);
    if (mtp_cache.v_fp16) (void)hipFree(mtp_cache.v_fp16);
    if (mtp_cache.idx_fp16) (void)hipFree(mtp_cache.idx_fp16);
    if (d_last_hidden) (void)hipFree(d_last_hidden);
    if (d_last_logits) (void)hipFree(d_last_logits);
}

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
    if (stream_) (void)hipStreamDestroy(stream_);
}

void NemoChonkEngine::sync_stream() noexcept {
    if (stream_) (void)hipStreamSynchronize(stream_);
    if (aux_stream_) (void)hipStreamSynchronize(aux_stream_);
    if (dmb_b_.stream) (void)hipStreamSynchronize(dmb_b_.stream);
}

void NemoChonkEngine::disarm_prefix_forks() noexcept {
    armed_src_ = nullptr;
    armed_forks_.clear();
    gdp_caps_live_ = false;
}

void NemoChonkEngine::on_session_destroy(const NemoChonkSession* session) noexcept {
    if (session != nullptr) {
        bool armed = (session == armed_src_);
        for (const PrefixFork& f : armed_forks_) armed = armed || (f.dst == session);
        if (armed) disarm_prefix_forks();
    }
    if (session != nullptr && session->d_gdp_blob == active_gdp_blob_ptr_) {
        active_gdp_blob_ptr_ = nullptr;
    }
    if (session != nullptr && telem_session_ == session) {
        telem_print_and_reset();
    }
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

template <typename T>
bool NemoChonkEngine::alloc_dev(T*& ptr, size_t count, bool track_weight, std::string& err) {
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

void NemoChonkEngine::free_mqa_cache(MqaCacheBuf& c) noexcept {
    if (c.kv_fp8) (void)hipFree(c.kv_fp8);
    if (c.idx_fp8) (void)hipFree(c.idx_fp8);
    if (c.k_fp16) (void)hipFree(c.k_fp16);
    if (c.v_fp16) (void)hipFree(c.v_fp16);
    if (c.idx_fp16) (void)hipFree(c.idx_fp16);
    c = MqaCacheBuf{};
}

bool NemoChonkEngine::copy_mqa_rows(MqaCacheBuf& dst, const MqaCacheBuf& src, uint32_t rows) noexcept {
    if (rows == 0u) return true;
    if (kv_fp8_) {
        return hipMemcpyAsync(dst.kv_fp8, src.kv_fp8, static_cast<size_t>(rows) * kernels::kFp8KvRowBytes,
                              hipMemcpyDeviceToDevice, stream_) == hipSuccess &&
               hipMemcpyAsync(dst.idx_fp8, src.idx_fp8, static_cast<size_t>(rows) * kernels::kFp8IdxRowBytes,
                              hipMemcpyDeviceToDevice, stream_) == hipSuccess;
    }
    const size_t kv_bytes = static_cast<size_t>(rows) * cfg_.head_dim * sizeof(uint16_t);
    const size_t idx_bytes = static_cast<size_t>(rows) * cfg_.dsa_head_dim * sizeof(uint16_t);
    return hipMemcpyAsync(dst.k_fp16, src.k_fp16, kv_bytes, hipMemcpyDeviceToDevice, stream_) == hipSuccess &&
           hipMemcpyAsync(dst.v_fp16, src.v_fp16, kv_bytes, hipMemcpyDeviceToDevice, stream_) == hipSuccess &&
           hipMemcpyAsync(dst.idx_fp16, src.idx_fp16, idx_bytes, hipMemcpyDeviceToDevice, stream_) == hipSuccess;
}

uint32_t NemoChonkEngine::kv_initial_rows(uint32_t pos) const noexcept {
    const uint64_t g = kv_granule_;
    const uint64_t rows = (static_cast<uint64_t>(pos) + kKvHeadroom + g - 1u) / g * g;
    return static_cast<uint32_t>(std::min<uint64_t>(rows, max_context_));
}

uint32_t NemoChonkEngine::kv_grow_target(uint32_t have, uint32_t needed) const noexcept {
    const uint64_t g = kv_granule_;
    const uint64_t want = std::max<uint64_t>(needed, 2ull * have);
    return static_cast<uint32_t>(std::min<uint64_t>((want + g - 1u) / g * g, max_context_));
}

uint32_t NemoChonkEngine::kv_round_rows(uint32_t needed) const noexcept {
    const uint64_t g = kv_granule_;
    return static_cast<uint32_t>(std::min<uint64_t>((needed + g - 1u) / g * g, max_context_));
}

uint32_t NemoChonkEngine::kv_rows_for_prefill(const NemoChonkSession& s, size_t n_tokens) const noexcept {
    const uint64_t used = static_cast<uint64_t>(s.pos) + (s.has_pending_token ? 1u : 0u);
    if (used > max_context_ || n_tokens > max_context_ - used) return 0u;  // rejected as context-full
    return static_cast<uint32_t>(std::min<uint64_t>(used + n_tokens + kKvHeadroom, max_context_));
}

size_t NemoChonkEngine::first_token_out_of_vocab(const uint32_t* tokens, size_t n_tokens) const noexcept {
    for (size_t i = 0; i < n_tokens; ++i) {
        if (tokens[i] >= cfg_.vocab_size) return i;
    }
    return n_tokens;
}

uint32_t NemoChonkEngine::kv_rows_for_decode(const NemoChonkSession& s) const noexcept {
    return static_cast<uint32_t>(std::min<uint64_t>(static_cast<uint64_t>(s.pos) + kKvHeadroom, max_context_));
}

bool NemoChonkEngine::alloc_mqa_cache(MqaCacheBuf& c, size_t rows, std::string& err) {
    c = MqaCacheBuf{};
    const size_t ctx = rows;
    if (kv_fp8_) {
        if (hipMalloc(&c.kv_fp8, ctx * kernels::kFp8KvRowBytes) != hipSuccess ||
            hipMalloc(&c.idx_fp8, ctx * kernels::kFp8IdxRowBytes) != hipSuccess) {
            free_mqa_cache(c);
            err = "out of memory allocating FP8 MQA/indexer KV cache";
            return false;
        }
    } else {
        const size_t kv_bytes = ctx * static_cast<size_t>(cfg_.head_dim) * sizeof(uint16_t);
        const size_t idx_bytes = ctx * static_cast<size_t>(cfg_.dsa_head_dim) * sizeof(uint16_t);
        if (hipMalloc(&c.k_fp16, kv_bytes) != hipSuccess ||
            hipMalloc(&c.v_fp16, kv_bytes) != hipSuccess ||
            hipMalloc(&c.idx_fp16, idx_bytes) != hipSuccess) {
            free_mqa_cache(c);
            err = "out of memory allocating FP16 MQA/indexer KV cache";
            return false;
        }
    }
    return true;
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
    use_gdp_group_ = !env_flag_true("SPULE_NO_GDP_GROUP");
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
    // Verify cost per extra row (M5.9.0, HIP graphs, NemoChonk Nano): entries 1..4 are measured;
    // rows 5..8 leave the fused 1..4-row GEMV paths, so the fifth row costs about twice as much.
    // Entries 5..7 are a smoothed estimate (the measured 0.05-0.12 is noisy). SPULE_MTP_COST_LEGACY
    // keeps the old flat 0.16 for A/B runs.
    const bool cost_legacy = env_flag_true("SPULE_MTP_COST_LEGACY");
    if (!cost_legacy) {
        static constexpr float kRowTp1[8] = {0.0f, 0.14f, 0.13f, 0.12f, 0.22f, 0.10f, 0.10f, 0.10f};
        static constexpr float kRowTp2[8] = {0.0f, 0.11f, 0.12f, 0.12f, 0.27f, 0.10f, 0.10f, 0.10f};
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
        hipEventCreateWithFlags(&ev_join_, hipEventDisableTiming) != hipSuccess) {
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
    // overrides for A/B runs.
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
            // NemoChonk only: one Q1s-head draft call is 1.53 ms of a 25.2 ms step (TP=1), 1.39 of
            // 19.1 (TP=2). Flash keeps its default until its own cost table is measured.
            if (!step_cost_overridden && cfg_.dialect != loader::ConfigDialect::MistralLarge5) {
                mtp_cost_.step_cost = cost_legacy ? 0.065f : ((tp_size_ > 1u) ? 0.073f : 0.061f);
            }
        } else if (!q1s_err.empty()) {
            err = q1s_err;
            return q1s_oom ? SPULE_ERR_OUT_OF_MEMORY : SPULE_ERR_HIP;
        } else {
            use_q1s_draft_ = false;
        }
    }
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

    return true;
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

bool NemoChonkEngine::run_idx_q_proj(const MqaLayerWeights& w, int rows, std::string& err) {
    const int D = static_cast<int>(cfg_.hidden_size);
    const int out = static_cast<int>(cfg_.dsa_n_heads * cfg_.dsa_head_dim);
    if (w.idx_wq_b) {
        return run_dense_exl3(w.idx_wq_b, d_tmp_d_, d_idx_q_, rows, D, out, err);
    }
    if (!kernels::launch_f16_linear(w.idx_wq_b_f16, d_tmp_d_, d_idx_q_, rows, D, out, false, stream_)) {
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

bool NemoChonkEngine::launch_gdp_group(const TrunkLayer& L, int n_tokens, int d_model, int q_dim,
                                       int k_dim, int v_dim, int g_dim, bool& launched,
                                       std::string& err) {
    launched = false;
    if (!use_gdp_group_ || n_tokens < 1 || n_tokens > 4) return true;
    strix_trellis::DeviceWeights dw[4]{};
    if (!strix_trellis::get_device_weights(L.gdp.q_proj, dw[0]) ||
        !strix_trellis::get_device_weights(L.gdp.k_proj, dw[1]) ||
        !strix_trellis::get_device_weights(L.gdp.v_proj, dw[2]) ||
        !strix_trellis::get_device_weights(L.gdp.o_gate_proj, dw[3])) {
        return true;
    }
    const strix_trellis::DeviceWeights* wp[4] = {&dw[0], &dw[1], &dw[2], &dw[3]};
    float* ys[4] = {d_q_, d_k_, d_v_, d_gate_};
    // The grouped kernel trusts its operands: the shapes must match the scratch buffers they
    // write, and the outputs must not alias.
    const int outs[4] = {q_dim, k_dim, v_dim, g_dim};
    for (int i = 0; i < 4; ++i) {
        if (dw[i].input != d_model || dw[i].output != outs[i] || !ys[i]) return true;
        for (int j = 0; j < i; ++j) {
            if (ys[j] == ys[i]) return true;
        }
    }
    if (!strix_trellis::fused_both_group_eligible(wp, ys, 4, d_cur_, n_tokens)) return true;
    const hipError_t rc = strix_trellis::launch_fused_both_group(wp, ys, 4, d_cur_, n_tokens, stream_);
    if (rc != hipSuccess) {
        err = std::string("grouped GDP projection failed: ") + hipGetErrorString(rc);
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

bool NemoChonkEngine::run_trunk_layer_post_mixer(size_t il, int n_tokens, std::string& err,
                                                 bool routed_on_aux, bool* aux_joined,
                                                 bool routed_ready) {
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

    if (L.spec.ffn == loader::FfnType::None) {
        prof_begin(PROF_EMBED_HC);
        const bool ok = write_and_prep_next(L.attn_mix, L.attn_write_w, il + 1);
        prof_end();
        return ok;
    }

    prof_begin(PROF_EMBED_HC);
    if (!kernels::launch_hc_write_read_rmsnorm(
            d_streams_, L.attn_mix, L.attn_write_w, d_upd_,
            L.ffn_read_w, L.ffn_norm, d_cur_, n_tokens, D, rms_eps, stream_)) {
        prof_end();
        err = "HC attn_write+ffn_read failed at layer " + std::to_string(il);
        return false;
    }
    prof_end();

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
        // Routed MoE branch either ran concurrently on aux_stream_ (TP=1: ev_join_ recorded)
        // or already finished + reduced d_latent_out_ (TP>1 coalesced ME layer).
        const int latent = static_cast<int>(cfg_.moe_expert_latent_dim);
        const int routed_up_in = static_cast<int>(local_routed_up_in_);
        const int moe_h = static_cast<int>(local_moe_h_);
        prof_begin(PROF_MOE_ROUTER_SHARED);
        DensePrologue relu_pro{};
        relu_pro.kind = strix_trellis::FusedInputPrologue::kReluSqr;
        relu_pro.clamp = clamp_scale;
        bool w2_fused = false;
        if (!run_dense_exl3(L.moe.shared_w1, d_cur_, d_ffn_mid_, n_tokens, D, moe_h, err) ||
            !run_dense_prologue(L.moe.shared_w2, d_ffn_mid_, d_upd_, n_tokens, moe_h, D, relu_pro,
                                false, w2_fused, err) ||
            (!w2_fused &&
             (!kernels::launch_clamped_relu_sqr(
                  d_ffn_mid_, d_ffn_mid_, static_cast<size_t>(n_tokens) * moe_h, clamp_scale, stream_) ||
              !run_dense_exl3(L.moe.shared_w2, d_ffn_mid_, d_upd_, n_tokens, moe_h, D, err)))) {
            prof_end();
            if (err.empty()) err = "MoE shared expert failed";
            return false;
        }
        if (routed_on_aux) {
            if (hipStreamWaitEvent(stream_, ev_join_, 0) != hipSuccess) {
                prof_end();
                err = "GDP+MoE aux-stream join failed";
                return false;
            }
            if (aux_joined) *aux_joined = true;
        }
        if (tp_size_ > 1u && !routed_ready) {
            prof_end();
            if (!all_reduce_pair_checked(d_latent_out_, static_cast<size_t>(n_tokens) * latent,
                                         nullptr, 0u, "trunk_moe_latent", err)) {
                return false;
            }
            prof_begin(PROF_MOE_ROUTER_SHARED);
        }
        const float* routed_src = d_latent_out_;
        if (tp_size_ > 1u) {
            if (!kernels::launch_rmsnorm_slice(
                    d_latent_out_, L.moe.routed_norm, d_latent_shard_,
                    n_tokens, latent, static_cast<int>(tp_rank_ * local_routed_up_in_),
                    routed_up_in, rms_eps, stream_)) {
                prof_end();
                err = "TP routed_expert_norm slice failed";
                return false;
            }
            routed_src = d_latent_shard_;
        }
        if (!run_dense_exl3(L.moe.routed_up, routed_src, d_upd_, n_tokens, routed_up_in, D, err, true, 1.0f)) {
            prof_end();
            return false;
        }
        prof_end();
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
        if (!run_trunk_layer_post_mixer(prev_mqa, n_tokens, err)) {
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
        const bool use_aux = aux_stream_enabled() &&
                             n_tokens >= 1 && n_tokens <= kMaxVerifyTokens;
        const bool parallel_moe = use_aux && (L.spec.ffn == loader::FfnType::Moe);
        const bool gdp_aux = use_aux && !parallel_moe;

        AuxJoinGuard aux_guard{stream_, aux_stream_, ev_join_, false, false};
        if (parallel_moe) {
            // NemoChonk routed MoE reads pre-mixer d_shortcut_ (independent of GDP).
            // Overlap the entire routed MoE branch on aux_stream_ with GDP + HC + shared expert on stream_.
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
            if (hipEventRecord(ev_join_, aux_stream_) != hipSuccess) {
                err = "GDP+MoE aux-stream join record failed";
                return false;
            }
            aux_guard.mark_recorded();
        }

        prof_begin(PROF_GDP_DENSE);
        bool gdp_grouped = false;
        if (!launch_gdp_group(L, n_tokens, D, q_dim, k_dim, v_dim, g_dim, gdp_grouped, err)) {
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
        // When TP=2 runs routed MoE concurrently on aux_stream_ (parallel_moe), keep aux_stream_
        // running across GDP o_proj's AllReduce, HC write/read, and shared_w1/w2 so the tail of
        // routed MoE overlaps both the USB4 RDMA wait and the shared expert branch (late-join).
        // When aux_stream_ is disabled (serial/profile), coalesce d_upd_ + d_latent_out_ instead.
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
            post_ok = run_trunk_layer_post_mixer(il, n_tokens, err, parallel_moe, &aux_joined, false);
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
        const bool gdp_parallel_moe =
            aux_ok && L.spec.mixer == loader::MixerType::Gdp && L.spec.ffn == loader::FfnType::Moe;
        const bool gdp_aux = aux_ok && L.spec.mixer == loader::MixerType::Gdp && !gdp_parallel_moe;
        if (L.spec.mixer == loader::MixerType::Gdp) {
            if (!ensure_plan(L.gdp.q_proj, d_cur_, d_q_, n_tokens, D, q_dim, 0.0f, gdp_aux) ||
                !ensure_plan(L.gdp.k_proj, d_cur_, d_k_, n_tokens, D, k_dim, 0.0f, gdp_aux) ||
                !ensure_plan(L.gdp.v_proj, d_cur_, d_v_, n_tokens, D, v_dim) ||
                !ensure_plan(L.gdp.o_gate_proj, d_cur_, d_gate_, n_tokens, D, g_dim, 0.0f, gdp_aux) ||
                !ensure_plan(L.gdp.o_proj, d_gdp_out_, d_upd_, n_tokens, g_dim, D)) {
                return false;
            }
        } else {
            if (!ensure_plan(L.mqa.q_proj, d_cur_, d_mqa_q_, n_tokens, D, q_mqa, 0.0f, aux_ok) ||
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
            const bool coalesced_tp_me =
                (tp_size_ > 1u && L.spec.mixer == loader::MixerType::Gdp);
            const bool shared_on_aux = aux_ok && !gdp_parallel_moe && !coalesced_tp_me;
            const float routed_up_beta = (aux_ok || coalesced_tp_me) ? 1.0f : 0.0f;
            const float shared_w2_beta = (aux_ok || coalesced_tp_me) ? 0.0f : 1.0f;
            if (!ensure_plan(L.moe.routed_down, d_shortcut_, d_latent_in_, n_tokens, D, latent, 0.0f, gdp_parallel_moe) ||
                !ensure_plan(L.moe.routed_up, routed_up_src, d_upd_, n_tokens, routed_up_in, D, routed_up_beta) ||
                !ensure_plan(L.moe.shared_w1, d_cur_, d_ffn_mid_, n_tokens, D, moe_h, 0.0f, shared_on_aux) ||
                !ensure_plan(L.moe.shared_w2, d_ffn_mid_, d_upd_, n_tokens, moe_h, D, shared_w2_beta, shared_on_aux)) {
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
            const TrunkLayer& Lm = layers_[mqa_layer_indices_[s]];
            if (!run_mqa_block(Lm.mqa, d_cur_, session.mqa_cache[Lm.mqa_slot],
                               d_upd_, pos0, n_tokens, static_cast<int>(cfg_.dsa_topk), false, err)) {
                return false;
            }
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
    bool allow_aux,
    bool skip_all_reduce) {
    const int D = static_cast<int>(cfg_.hidden_size);
    const int n_heads = static_cast<int>(local_mqa_heads_);
    const int head_dim = static_cast<int>(cfg_.head_dim);
    const int q_dim = n_heads * head_dim;
    const int kv_dim = static_cast<int>(cfg_.num_key_value_heads) * head_dim;
    const int idx_h = static_cast<int>(cfg_.dsa_n_heads);
    const int idx_d = static_cast<int>(cfg_.dsa_head_dim);
    const float rms_eps = static_cast<float>(cfg_.rms_norm_eps);
    const float dsa_eps = static_cast<float>(cfg_.dsa_norm_eps);
    const float mqa_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    (void)rms_eps;

    const bool use_aux = allow_aux && !cache_only && aux_stream_enabled() &&
                         n_tokens >= 1 && n_tokens <= kMaxVerifyTokens;
    AuxJoinGuard aux_guard{stream_, aux_stream_, ev_join_, false, false};

    prof_begin(PROF_MQA_DENSE);
    bool q_computed = false;
    if (use_aux) {
        // Overlap q_proj (3072->4096) on aux_stream_ with k_proj, v_proj, idx_wk,
        // cache appends, and DSA indexer on stream_.
        if (hipEventRecord(ev_fork_, stream_) != hipSuccess ||
            hipStreamWaitEvent(aux_stream_, ev_fork_, 0) != hipSuccess) {
            prof_end();
            err = "MQA aux-stream fork failed";
            return false;
        }
        aux_guard.active = true;
        if (!run_dense_exl3(w.q_proj, d_x, d_mqa_q_, n_tokens, D, q_dim, err, true, 0.0f, true) ||
            hipEventRecord(ev_join_, aux_stream_) != hipSuccess) {
            prof_end();
            if (err.empty()) err = "MQA aux q_proj failed";
            return false;
        }
        aux_guard.mark_recorded();
        q_computed = true;
    }
    if (!cache_only && !use_aux && n_tokens >= 256) {
        const strix_weights ws[3] = {w.q_proj, w.k_proj, w.v_proj};
        float* outs[3] = {d_mqa_q_, d_mqa_k_, d_mqa_v_};
        const int odims[3] = {q_dim, kv_dim, kv_dim};
        if (!run_dense_exl3_batch(ws, outs, odims, 3, d_x, n_tokens, D, err)) {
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
    if (!kernels::launch_f16_linear(w.idx_wk_f16, d_x, d_idx_k_, n_tokens, D, idx_d, false, stream_) ||
        !kernels::launch_layernorm(d_idx_k_, w.idx_k_norm_w, w.idx_k_norm_b, d_idx_k_,
                                   n_tokens, idx_d, dsa_eps, stream_)) {
        prof_end();
        err = "indexer_wk / k_norm failed";
        return false;
    }
    if (kv_fp8_) {
        if (!kernels::launch_kv_cache_append_fp8(d_mqa_k_, d_mqa_v_, cache.kv_fp8,
                                                 pos0, n_tokens, head_dim, stream_) ||
            !kernels::launch_idx_cache_append_fp8(d_idx_k_, cache.idx_fp8,
                                                  pos0, n_tokens, idx_d, stream_)) {
            prof_end();
            err = "FP8 KV/indexer cache append failed";
            return false;
        }
    } else {
        if (!kernels::launch_kv_cache_append_fp16(d_mqa_k_, d_mqa_v_, cache.k_fp16, cache.v_fp16,
                                                  pos0, n_tokens, head_dim, stream_) ||
            !kernels::launch_idx_cache_append_fp16(d_idx_k_, cache.idx_fp16,
                                                   pos0, n_tokens, idx_d, stream_)) {
            prof_end();
            err = "FP16 KV/indexer cache append failed";
            return false;
        }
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

    prof_begin(PROF_MQA_IDX_ATTN);
    const int stride = pos0 + n_tokens;
    // Tokens with pos0 + t + 1 <= top_k attend to all causal keys densely; skip indexer
    // projections/scoring/selection for that prefix and run sparse DSA only for the suffix.
    const int dense_n = (stride > top_k) ? std::max(0, std::min(n_tokens, top_k - pos0)) : n_tokens;
    const int sparse_n = n_tokens - dense_n;
    if (sparse_n > 0) {
        const float* sx = d_x + static_cast<size_t>(dense_n) * D;
        if (!kernels::launch_layernorm(sx, w.idx_q_in_norm_w, w.idx_q_in_norm_b, d_tmp_d_,
                                       sparse_n, D, dsa_eps, stream_)) {
            prof_end();
            err = "DSA indexer Q layernorm failed";
            return false;
        }
        if (!run_idx_q_proj(w, sparse_n, err)) {
            prof_end();
            return false;
        }
        if (!kernels::launch_f16_linear(w.idx_wproj_f16, sx, d_idx_w_,
                                        sparse_n, D, idx_h, false, stream_)) {
            prof_end();
            err = "DSA indexer weight projection failed";
            return false;
        }
        if (static_cast<size_t>(stride) > idx_scores_cap_floats_) {
            if (!ensure_idx_scores_cap(static_cast<size_t>(stride), err)) {
                prof_end();
                return false;
            }
        }
        const int rows_per_step = std::min(
            kMaxRadixRows,
            std::max(1, static_cast<int>(idx_scores_cap_floats_ / static_cast<size_t>(stride))));
        for (int r0 = 0; r0 < sparse_n; r0 += rows_per_step) {
            const int rc = std::min(rows_per_step, sparse_n - r0);
            const float* rq = d_idx_q_ + static_cast<size_t>(r0) * idx_h * idx_d;
            const float* rw = d_idx_w_ + static_cast<size_t>(r0) * idx_h;
            int32_t* ridx = d_topk_idx_ + static_cast<size_t>(r0) * top_k;
            const bool sc_ok = kv_fp8_
                ? kernels::launch_indexer_scores_fp8(
                      rq, rw, cache.idx_fp8, d_idx_scores_,
                      pos0 + dense_n + r0, rc, idx_h, idx_d, stride, stream_, true)
                : kernels::launch_indexer_scores(
                      rq, rw, cache.idx_fp16, d_idx_scores_,
                      pos0 + dense_n + r0, rc, idx_h, idx_d, stride, stream_, true);
            if (!sc_ok || !kernels::launch_indexer_select(
                              d_idx_scores_, ridx, pos0 + dense_n + r0, rc, top_k, stride,
                              stream_, d_radix_scratch_)) {
                prof_end();
                err = "DSA indexer score/select failed";
                return false;
            }
        }
    }

    if (use_aux) {
        if (hipStreamWaitEvent(stream_, ev_join_, 0) != hipSuccess) {
            prof_end();
            err = "MQA aux-stream join failed";
            return false;
        }
        aux_guard.disarm();
    }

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
    bool apply_routed_norm) {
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
                               false, err, false, tp_prefill_overlap)) {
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
        !alloc_dev(mqa_split_scratch_.buf, kernels::MqaSplitScratch::Elems(), false, err) ||
        !alloc_dev(d_radix_scratch_, static_cast<size_t>(kMaxRadixRows), false, err)) {
        return false;
    }

    // Indexer scores buffer capped at 64 MiB (sub-batched when larger).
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
    std::swap(d_radix_scratch_, b.d_radix_scratch);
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
                                      false, true)) {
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

bool NemoChonkEngine::forward_mtp_greedy(
    NemoChonkSession& session,
    uint32_t token,
    const float* d_h_in,
    float* d_h_out,
    int slot,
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
        err = "MTP greedy: pinned staging not allocated";
        return finish(false);
    }
    h_pin_->token = token;
    if (hipMemcpyAsync(d_tokens_, &h_pin_->token, sizeof(uint32_t),
                       hipMemcpyHostToDevice, stream_) != hipSuccess) {
        err = "MTP greedy token H2D failed";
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
    if (!read_argmax_conf(out_token, out_prob, err)) return finish(false);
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
        if (!session.rng_seeded && params.seed != 0) {
            session.rng_state = params.seed;
            session.rng_seeded = true;
        }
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
        bcast.tok = sampling_dist_.sample(session.rng_state);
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
        if (!session.rng_seeded && params.seed != 0) {
            session.rng_state = params.seed;
            session.rng_seeded = true;
        }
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

        uint32_t accepted = 0u;
        bool rejected = false;
        for (uint32_t i = 0u; i < k_drafted; ++i) {
            build_row(i);
            uint32_t tok = 0u;
            if (sampling_dist_.accept_or_resample_draft(
                    verify_tokens[i + 1u], session.rng_state, tok)) {
                if (is_stop_token(params, tok)) {
                    // An accepted stop token ends the step unconsumed, in the place of the
                    // bonus token: it was drawn from the same (target) distribution.
                    bcast.tokens[accepted] = tok;
                    rejected = true;
                    break;
                }
                bcast.tokens[accepted] = tok;
                ++accepted;
                if (use_rp) {
                    local_recent.push_back(tok);
                    if (local_recent.size() > kMaxRecentTokens) {
                        local_recent.erase(local_recent.begin());
                    }
                }
            } else {
                bcast.tokens[accepted] = tok;
                rejected = true;
                break;
            }
        }
        if (!rejected) {
            build_row(k_drafted);
            bcast.tokens[accepted] = sampling_dist_.sample(session.rng_state);
        }
        bcast.accepted = accepted;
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

namespace {

// Moves every device allocation of `src` into `dst` (a fresh session without any) and
// leaves `src` without them, so destroying `src` frees nothing.
void take_device_buffers(NemoChonkSession& dst, NemoChonkSession& src) noexcept {
    dst.d_gdp_blob = std::exchange(src.d_gdp_blob, nullptr);
    dst.gdp_conv_state = std::move(src.gdp_conv_state);  // views into d_gdp_blob
    dst.gdp_ssm_state = std::move(src.gdp_ssm_state);
    dst.mqa_cache = std::move(src.mqa_cache);
    dst.mtp_cache = std::exchange(src.mtp_cache, MqaCacheBuf{});
    dst.kv_capacity = std::exchange(src.kv_capacity, 0u);
    dst.d_last_hidden = std::exchange(src.d_last_hidden, nullptr);
    dst.d_last_logits = std::exchange(src.d_last_logits, nullptr);
    src.gdp_conv_state.clear();
    src.gdp_ssm_state.clear();
    src.mqa_cache.clear();
}

}  // namespace

SpuleStatus NemoChonkEngine::alloc_session_buffers(
    std::unique_ptr<NemoChonkSession>& out,
    bool zero_gdp,
    uint32_t kv_rows,
    std::string& err) {
    SpuleStatus st = alloc_session_buffers_once(out, zero_gdp, kv_rows, err);
    if (st == SPULE_ERR_OUT_OF_MEMORY && trim_session_pool()) {
        // Other parked sessions hold memory no one uses: free them and try once more.
        st = alloc_session_buffers_once(out, zero_gdp, kv_rows, err);
    }
    return st;
}

SpuleStatus NemoChonkEngine::alloc_session_buffers_once(
    std::unique_ptr<NemoChonkSession>& out,
    bool zero_gdp,
    uint32_t kv_rows,
    std::string& err) {
    auto s = std::make_unique<NemoChonkSession>();
    s->max_context = max_context_;
    s->kv_fp8 = kv_fp8_;
    s->has_mtp = mtp_.present;
    kv_rows = std::min(kv_rows, max_context_);

    // A failed hipMalloc leaves HIP's last error set, which the kernel launchers check;
    // the caller may free memory and retry, so do not let that error outlive this call.
    auto oom = [&](const char* what) {
        sync_stream();
        (void)hipGetLastError();
        if (what != nullptr) err = what;
        return SPULE_ERR_OUT_OF_MEMORY;
    };
    // A memset on memory just allocated fails only if the device is in trouble.
    auto memset_failed = [&]() {
        sync_stream();
        engine_poisoned_ = true;
        err = "clearing a GDP session state blob failed";
        return SPULE_ERR_HIP;
    };
    auto alloc_kv = [&](NemoChonkSession& t) -> bool {
        t.mqa_cache.resize(n_mqa_);
        for (MqaCacheBuf& c : t.mqa_cache) {
            if (!alloc_mqa_cache(c, kv_rows, err)) return false;
        }
        if (mtp_.present && !alloc_mqa_cache(t.mtp_cache, kv_rows, err)) return false;
        t.kv_capacity = kv_rows;
        return true;
    };

    if (!session_pool_.empty()) {
        // Reuse a released session's buffers in a fresh session object, so all host-side
        // state starts at its defaults. Cache rows past a session's position are never read
        // before they are written, just as with fresh (uninitialized) hipMalloc memory.
        // Take the smallest parked KV capacity that holds kv_rows, else any.
        size_t pick = 0;
        bool fits = false;
        for (size_t i = 0; i < session_pool_.size(); ++i) {
            const uint32_t c = session_pool_[i]->kv_capacity;
            if (c >= kv_rows && (!fits || c < session_pool_[pick]->kv_capacity)) {
                pick = i;
                fits = true;
            }
        }
        std::unique_ptr<NemoChonkSession> parked = std::move(session_pool_[pick]);
        session_pool_.erase(session_pool_.begin() + static_cast<std::ptrdiff_t>(pick));
        take_device_buffers(*s, *parked);
        parked.reset();
        if (s->kv_capacity < kv_rows) {
            // Too small: replace its KV caches, which hold nothing this session needs.
            for (MqaCacheBuf& c : s->mqa_cache) free_mqa_cache(c);
            free_mqa_cache(s->mtp_cache);
            s->kv_capacity = 0u;
            if (!alloc_kv(*s)) return oom(nullptr);
        }
        if (zero_gdp && gdp_blob_bytes_ > 0u &&
            hipMemsetAsync(s->d_gdp_blob, 0, gdp_blob_bytes_, stream_) != hipSuccess) {
            return memset_failed();
        }
        out = std::move(s);
        return SPULE_OK;
    }

    s->gdp_conv_state.assign(n_gdp_, nullptr);
    s->gdp_ssm_state.assign(n_gdp_, nullptr);
    if (gdp_blob_bytes_ > 0u) {
        if (hipMalloc(&s->d_gdp_blob, gdp_blob_bytes_) != hipSuccess) {
            return oom("out of memory allocating GDP session state blob");
        }
        if (zero_gdp && hipMemsetAsync(s->d_gdp_blob, 0, gdp_blob_bytes_, stream_) != hipSuccess) {
            return memset_failed();
        }
        for (uint32_t g = 0; g < n_gdp_; ++g) {
            s->gdp_conv_state[g] = s->d_gdp_blob + static_cast<size_t>(g) * gdp_conv_stride_floats_;
            s->gdp_ssm_state[g] =
                s->d_gdp_blob + gdp_ssm_base_floats_ + static_cast<size_t>(g) * gdp_ssm_stride_floats_;
        }
    }
    if (!alloc_kv(*s)) return oom(nullptr);
    if (hipMalloc(&s->d_last_hidden, static_cast<size_t>(cfg_.hidden_size) * sizeof(float)) != hipSuccess ||
        hipMalloc(&s->d_last_logits, static_cast<size_t>(local_vocab_) * sizeof(float)) != hipSuccess) {
        return oom("out of memory allocating session tail buffers");
    }
    out = std::move(s);
    return SPULE_OK;
}

SpuleStatus NemoChonkEngine::reserve_kv(NemoChonkSession& session, uint32_t rows, std::string& err) {
    if (engine_poisoned_) {
        err = "engine is poisoned after prior HIP execution error; recreate engine";
        return SPULE_ERR_HIP;
    }
    if (session.poisoned) {
        err = "session is poisoned after prior error; call reset first";
        return SPULE_ERR_INVALID_ARG;
    }
    rows = std::min(rows, max_context_);
    if (rows <= session.kv_capacity) return SPULE_OK;

    std::vector<MqaCacheBuf> grown(session.mqa_cache.size());
    MqaCacheBuf grown_mtp{};
    auto free_grown = [&]() noexcept {
        for (MqaCacheBuf& c : grown) free_mqa_cache(c);
        free_mqa_cache(grown_mtp);
    };
    auto alloc_grown = [&]() -> bool {
        for (MqaCacheBuf& c : grown) {
            if (!alloc_mqa_cache(c, rows, err)) return false;
        }
        return !mtp_.present || alloc_mqa_cache(grown_mtp, rows, err);
    };
    bool ok = alloc_grown();
    if (!ok) {
        // Parked sessions are the first memory to give back. A failed hipMalloc leaves
        // HIP's last error set, which the kernel launchers check.
        free_grown();
        (void)hipGetLastError();
        ok = trim_session_pool() && alloc_grown();
    }
    if (!ok) {
        free_grown();
        (void)hipGetLastError();
        err = "out of memory growing the session KV cache to " + std::to_string(rows) + " rows";
        return SPULE_ERR_OUT_OF_MEMORY;
    }
    // Queued work (on either stream) must have written the rows before they are copied,
    // and the copies must land before the old buffers are freed.
    auto drain = [&]() {
        return hipStreamSynchronize(stream_) == hipSuccess &&
               (aux_stream_ == nullptr || hipStreamSynchronize(aux_stream_) == hipSuccess);
    };
    bool copied = drain();
    for (size_t m = 0; m < grown.size() && copied; ++m) {
        copied = copy_mqa_rows(grown[m], session.mqa_cache[m], session.pos);
    }
    if (copied && mtp_.present) copied = copy_mqa_rows(grown_mtp, session.mtp_cache, session.mtp_pos);
    if (!copied || !drain()) {
        sync_stream();
        free_grown();
        engine_poisoned_ = true;
        err = "copying the session KV cache into its grown buffers failed";
        return SPULE_ERR_HIP;
    }
    for (size_t m = 0; m < grown.size(); ++m) {
        free_mqa_cache(session.mqa_cache[m]);
        session.mqa_cache[m] = std::exchange(grown[m], MqaCacheBuf{});
    }
    if (mtp_.present) {
        free_mqa_cache(session.mtp_cache);
        session.mtp_cache = std::exchange(grown_mtp, MqaCacheBuf{});
    }
    session.kv_capacity = rows;
    return SPULE_OK;
}

SpuleStatus NemoChonkEngine::ensure_kv(NemoChonkSession& session, uint32_t needed, std::string& err) {
    if (needed <= session.kv_capacity) return SPULE_OK;
    return reserve_kv(session, kv_grow_target(session.kv_capacity, needed), err);
}

SpuleStatus NemoChonkEngine::create_session(
    std::unique_ptr<NemoChonkSession>& out,
    std::string& err) {
    if (engine_poisoned_) {
        err = "engine is poisoned after prior HIP execution error; recreate engine";
        return SPULE_ERR_HIP;
    }
    std::unique_ptr<NemoChonkSession> s;
    const SpuleStatus ast = alloc_session_buffers(s, true, kv_initial_rows(0u), err);
    if (ast != SPULE_OK) return ast;
    if (hipStreamSynchronize(stream_) != hipSuccess) {
        engine_poisoned_ = true;
        err = "hipStreamSynchronize failed during session create";
        return SPULE_ERR_HIP;
    }
    if (!warmup_graphs_if_needed(err)) {
        sync_stream();
        engine_poisoned_ = true;
        return SPULE_ERR_HIP;
    }
    out = std::move(s);
    return SPULE_OK;
}

SpuleStatus NemoChonkEngine::fork_session(
    const NemoChonkSession& src,
    std::unique_ptr<NemoChonkSession>& out,
    std::string& err) {
    if (engine_poisoned_) {
        err = "engine is poisoned after prior HIP execution error; recreate engine";
        return SPULE_ERR_HIP;
    }
    if (src.poisoned) {
        err = "cannot fork poisoned session; call reset first";
        return SPULE_ERR_INVALID_ARG;
    }
    std::unique_ptr<NemoChonkSession> dst;
    SpuleStatus st =
        alloc_session_buffers(dst, src.pos == 0, kv_initial_rows(std::max(src.pos, src.mtp_pos)), err);
    if (st != SPULE_OK) return st;

    if (src.pos > 0) {
        if (gdp_blob_bytes_ > 0u &&
            hipMemcpyAsync(dst->d_gdp_blob, src.d_gdp_blob, gdp_blob_bytes_,
                           hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
            sync_stream();
            err = "fork GDP state blob copy failed";
            return SPULE_ERR_HIP;
        }
        for (uint32_t m = 0; m < n_mqa_; ++m) {
            if (!copy_mqa_rows(dst->mqa_cache[m], src.mqa_cache[m], src.pos)) {
                sync_stream();
                err = "fork MQA cache copy failed";
                return SPULE_ERR_HIP;
            }
        }
        if (mtp_.present && !copy_mqa_rows(dst->mtp_cache, src.mtp_cache, src.mtp_pos)) {
            sync_stream();
            err = "fork MTP cache copy failed";
            return SPULE_ERR_HIP;
        }
        if (hipMemcpyAsync(dst->d_last_hidden, src.d_last_hidden,
                           static_cast<size_t>(cfg_.hidden_size) * sizeof(float),
                           hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
            sync_stream();
            err = "fork last_hidden copy failed";
            return SPULE_ERR_HIP;
        }
    }
    if (src.has_pending_logits) {
        if (hipMemcpyAsync(dst->d_last_logits, src.d_last_logits,
                           static_cast<size_t>(local_vocab_) * sizeof(float),
                           hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
            sync_stream();
            err = "fork last_logits copy failed";
            return SPULE_ERR_HIP;
        }
    }
    if (hipStreamSynchronize(stream_) != hipSuccess) {
        engine_poisoned_ = true;
        err = "hipStreamSynchronize failed during fork";
        return SPULE_ERR_HIP;
    }
    if (!warmup_graphs_if_needed(err)) {
        sync_stream();
        engine_poisoned_ = true;
        return SPULE_ERR_HIP;
    }

    dst->pos = src.pos;
    dst->mtp_pos = src.mtp_pos;
    dst->has_pending_logits = src.has_pending_logits;
    dst->has_pending_token = src.has_pending_token;
    dst->rng_seeded = src.rng_seeded;
    dst->poisoned = false;
    dst->pending_token = src.pending_token;
    dst->rng_state = src.rng_state;
    dst->recent_tokens = src.recent_tokens;
    out = std::move(dst);
    return SPULE_OK;
}

SpuleStatus NemoChonkEngine::arm_prefix_forks(NemoChonkSession& src,
                                              const uint32_t* at,
                                              size_t n_at,
                                              std::vector<std::unique_ptr<NemoChonkSession>>& out,
                                              std::string& err) {
    out.clear();
    disarm_prefix_forks();
    if (engine_poisoned_) {
        err = "engine is poisoned after prior HIP execution error; recreate engine";
        return SPULE_ERR_HIP;
    }
    if (src.poisoned) {
        err = "cannot fork poisoned session; call reset first";
        return SPULE_ERR_INVALID_ARG;
    }
    if (!mtp_.present || d_chunk_h_ == nullptr) {
        err = "prefix forks inside a prefill need the MTP layer";
        return SPULE_ERR_NOT_IMPLEMENTED;
    }
    if (at == nullptr || n_at == 0u || n_at > kMaxPrefixForks) {
        err = "prefix forks: 1 to " + std::to_string(kMaxPrefixForks) + " positions";
        return SPULE_ERR_INVALID_ARG;
    }
    const uint64_t base = static_cast<uint64_t>(src.pos) + (src.has_pending_token ? 1u : 0u);
    for (size_t i = 0; i < n_at; ++i) {
        if (at[i] == 0u || (i > 0u && at[i] <= at[i - 1u]) || base + at[i] >= max_context_) {
            err = "prefix fork positions must be ascending, non-zero and inside the context";
            return SPULE_ERR_INVALID_ARG;
        }
    }
    std::vector<std::unique_ptr<NemoChonkSession>> made;
    made.reserve(n_at);
    for (size_t i = 0; i < n_at; ++i) {
        std::unique_ptr<NemoChonkSession> dst;
        const uint32_t pos = static_cast<uint32_t>(base + at[i]);
        const SpuleStatus st = alloc_session_buffers(dst, true, kv_initial_rows(pos), err);
        if (st != SPULE_OK) {
            for (auto& d : made) release_session(std::move(d));
            return st;
        }
        dst->poisoned = true;
        made.push_back(std::move(dst));
    }
    armed_forks_.reserve(n_at);
    for (size_t i = 0; i < n_at; ++i) {
        armed_forks_.push_back(PrefixFork{at[i], static_cast<uint32_t>(base + at[i]), made[i].get(), false});
    }
    armed_src_ = &src;
    armed_pos0_ = src.pos;
    armed_pending_ = src.has_pending_token;
    out = std::move(made);
    return SPULE_OK;
}

bool NemoChonkEngine::finalize_prefix_forks(NemoChonkSession& session, std::string& err) {
    // Rows past a fork's position were written in the same order, so its caches are prefixes.
    const uint32_t mtp_lag = session.pos - session.mtp_pos;
    for (PrefixFork& f : armed_forks_) {
        NemoChonkSession& d = *f.dst;
        if (!f.hidden_done || f.pos > session.pos || f.pos < mtp_lag) {
            err = "prefix fork at " + std::to_string(f.pos) + " was not reached";
            return false;
        }
        for (uint32_t m = 0; m < n_mqa_; ++m) {
            if (!copy_mqa_rows(d.mqa_cache[m], session.mqa_cache[m], f.pos)) {
                err = "prefix fork MQA cache copy failed";
                return false;
            }
        }
        if (!copy_mqa_rows(d.mtp_cache, session.mtp_cache, f.pos - mtp_lag)) {
            err = "prefix fork MTP cache copy failed";
            return false;
        }
        // The logits a prefill ending here would have left (d_last_hidden is the normed row).
        if (!run_dense_exl3(lm_head_, d.d_last_hidden, d.d_last_logits, 1,
                            static_cast<int>(cfg_.hidden_size), static_cast<int>(local_vocab_), err, false)) {
            return false;
        }
    }
    if (hipStreamSynchronize(stream_) != hipSuccess) {
        err = "hipStreamSynchronize failed after prefix forks";
        return false;
    }
    for (PrefixFork& f : armed_forks_) {
        NemoChonkSession& d = *f.dst;
        d.pos = f.pos;
        d.mtp_pos = f.pos - mtp_lag;
        d.has_pending_logits = true;
        d.has_pending_token = false;
        d.pending_token = 0;
        d.rng_seeded = session.rng_seeded;
        d.rng_state = session.rng_state;
        d.poisoned = false;
    }
    return true;
}

void NemoChonkEngine::release_session(std::unique_ptr<NemoChonkSession> session) noexcept {
    if (!session) return;
    on_session_destroy(session.get());
    // Work queued on the session's buffers must finish before they are reused or freed.
    sync_stream();
    const bool reusable = !engine_poisoned_ && !session->poisoned &&
                          session->max_context == max_context_ && session->kv_fp8 == kv_fp8_ &&
                          session->has_mtp == mtp_.present && session->kv_capacity <= kPoolMaxKvRows &&
                          session_pool_.size() < kSessionPoolMax;
    if (reusable) {
        try {
            session_pool_.push_back(std::move(session));  // strong guarantee: on throw, still ours
            return;
        } catch (...) {
        }
    }
    session.reset();
}

bool NemoChonkEngine::trim_session_pool() noexcept {
    if (session_pool_.empty()) return false;
    sync_stream();
    session_pool_.clear();
    return true;
}

SpuleStatus NemoChonkEngine::reset_session(NemoChonkSession& session, std::string& err) {
    if (engine_poisoned_) {
        err = "engine is poisoned after prior HIP execution error; recreate engine";
        return SPULE_ERR_HIP;
    }
    if (gdp_blob_bytes_ > 0u &&
        hipMemsetAsync(session.d_gdp_blob, 0, gdp_blob_bytes_, stream_) != hipSuccess) {
        sync_stream();
        engine_poisoned_ = true;
        session.poisoned = true;
        err = "reset GDP state blob memset failed";
        return SPULE_ERR_HIP;
    }
    if (hipStreamSynchronize(stream_) != hipSuccess) {
        engine_poisoned_ = true;
        session.poisoned = true;
        err = "hipStreamSynchronize failed during reset";
        return SPULE_ERR_HIP;
    }
    if (telemetry_level_ > 0 && telem_session_ == &session && telem_.steps > 0) {
        telem_print_and_reset();
    }
    session.pos = 0;
    session.mtp_pos = 0;
    session.has_pending_logits = false;
    session.has_pending_token = false;
    session.rng_seeded = false;
    session.poisoned = false;
    session.pending_token = 0;
    session.rng_state = 0x9E3779B97F4A7C15ull;
    session.recent_tokens.clear();
    return SPULE_OK;
}

// ---------------------------------------------------------------------------------------
// Session snapshots on disk. The payload holds, in this order: the caller's meta, the recent
// tokens, last_hidden (pos > 0), the pending logits (if any), the GDP state blob (pos > 0),
// then per attention layer the first pos cache rows (FP8: K/V rows, then indexer rows; FP16:
// K, V, indexer) and the MTP layer's first mtp_pos rows: exactly what fork_session copies.

uint64_t NemoChonkEngine::snapshot_row_bytes() const noexcept {
    return kv_fp8_ ? static_cast<uint64_t>(kernels::kFp8KvRowBytes + kernels::kFp8IdxRowBytes)
                   : (2ull * cfg_.head_dim + cfg_.dsa_head_dim) * sizeof(uint16_t);
}

uint64_t NemoChonkEngine::snapshot_payload_bytes(uint32_t pos,
                                                 uint32_t mtp_pos,
                                                 uint32_t flags,
                                                 uint64_t meta_bytes,
                                                 uint64_t n_recent) const noexcept {
    uint64_t b = meta_bytes + n_recent * sizeof(uint32_t);
    if (pos > 0u) b += static_cast<uint64_t>(cfg_.hidden_size) * sizeof(float) + gdp_blob_bytes_;
    if ((flags & engine::kSnapFlagPendingLogits) != 0u) b += static_cast<uint64_t>(local_vocab_) * sizeof(float);
    b += static_cast<uint64_t>(n_mqa_) * pos * snapshot_row_bytes();
    if (mtp_.present) b += static_cast<uint64_t>(mtp_pos) * snapshot_row_bytes();
    return b;
}

bool NemoChonkEngine::snapshot_positions_fit(uint32_t pos, uint32_t mtp_pos) const noexcept {
    // The MTP cache trails the history (it is written at mtp_pos, sized from pos).
    return pos <= max_context_ && mtp_pos <= pos && (mtp_.present || mtp_pos == 0u);
}

uint64_t NemoChonkEngine::snapshot_fingerprint() const noexcept {
    static const uint64_t program_id = program_identity();
    engine::Fnv1a64 f;
    f.val(kSnapshotLayoutVersion);
    f.val(program_id);
    f.val(model_files_id_);
    f.str(cfg_.model_type);
    f.str(cfg_.hybrid_layer_pattern);
    f.val(cfg_.vocab_size);
    f.val(cfg_.hidden_size);
    f.val(cfg_.num_hidden_layers);
    f.val(cfg_.head_dim);
    f.val(cfg_.num_qk_heads);
    f.val(cfg_.num_v_heads);
    f.val(cfg_.qk_head_dim);
    f.val(cfg_.v_head_dim);
    f.val(cfg_.num_householder);
    f.val(cfg_.conv_kernel_size);
    f.val(cfg_.dsa_head_dim);
    f.val(cfg_.mtp_num_hidden_layers);
    f.str(cfg_.quant.quant_method);
    f.str(cfg_.quant.version);
    f.val(cfg_.quant.bits);
    f.val(cfg_.quant.head_bits);
    f.val(cfg_.quant.mtp_bits);
    f.str(cfg_.quant.codebook);
    f.val(weight_bytes_);
    f.val(static_cast<uint8_t>(kv_fp8_ ? 1u : 0u));
    f.val(static_cast<uint8_t>(mtp_.present ? 1u : 0u));
    f.val(static_cast<uint8_t>(vision_.loaded() ? 1u : 0u));
    f.val(tp_size_);
    f.val(tp_rank_);
    f.val(local_vocab_);
    f.val(vocab_offset_);
    f.val(n_gdp_);
    f.val(n_mqa_);
    f.val(static_cast<uint64_t>(gdp_blob_bytes_));
    f.val(snapshot_row_bytes());
    f.val(static_cast<uint64_t>(kernels::kFp8KvRowBytes));
    f.val(static_cast<uint64_t>(kernels::kFp8IdxRowBytes));
    return f.h;
}

SpuleStatus NemoChonkEngine::save_snapshot(const NemoChonkSession& session,
                                           const uint8_t* key,
                                           uint64_t nonce,
                                           const void* meta,
                                           size_t meta_len,
                                           uint64_t* file_bytes,
                                           std::string& err) {
    if (!snapshot_store_) {
        err = "no disk cache directory configured";
        return SPULE_ERR_NOT_IMPLEMENTED;
    }
    if (engine_poisoned_) {
        err = "engine is poisoned after prior HIP execution error; recreate engine";
        return SPULE_ERR_HIP;
    }
    if (session.poisoned) {
        err = "cannot save a poisoned session";
        return SPULE_ERR_INVALID_ARG;
    }
    if (key == nullptr || (meta == nullptr && meta_len > 0u) || meta_len > engine::kMaxSnapshotMetaBytes ||
        session.recent_tokens.size() > engine::kMaxSnapshotRecentTokens) {
        err = "invalid snapshot key, meta or session";
        return SPULE_ERR_INVALID_ARG;
    }
    uint32_t flags = 0u;
    if (session.has_pending_logits) flags |= engine::kSnapFlagPendingLogits;
    if (session.has_pending_token) flags |= engine::kSnapFlagPendingToken;
    if (session.rng_seeded) flags |= engine::kSnapFlagRngSeeded;
    const uint64_t payload =
        snapshot_payload_bytes(session.pos, session.mtp_pos, flags, meta_len, session.recent_tokens.size());
    if (!snapshot_store_->reserve(payload)) {
        err = "the snapshot write queue cannot take " + std::to_string(payload >> 20) + " MiB more";
        return SPULE_ERR_OUT_OF_MEMORY;
    }
    engine::HostBuffer buf(static_cast<size_t>(payload));
    if (payload > 0u && buf.data() == nullptr) {
        snapshot_store_->unreserve(payload);
        err = "out of host memory for a " + std::to_string(payload >> 20) + " MiB snapshot";
        return SPULE_ERR_OUT_OF_MEMORY;
    }
    uint8_t* p = buf.data();
    if (meta_len > 0u) {
        std::memcpy(p, meta, meta_len);
        p += meta_len;
    }
    if (!session.recent_tokens.empty()) {
        const size_t n = session.recent_tokens.size() * sizeof(uint32_t);
        std::memcpy(p, session.recent_tokens.data(), n);
        p += n;
    }
    auto d2h = [&](const void* src, uint64_t n) {
        if (n == 0u) return true;
        const bool ok = hipMemcpyAsync(p, src, static_cast<size_t>(n), hipMemcpyDeviceToHost, stream_) == hipSuccess;
        p += n;
        return ok;
    };
    auto d2h_rows = [&](const MqaCacheBuf& c, uint32_t rows) {
        if (kv_fp8_) {
            return d2h(c.kv_fp8, static_cast<uint64_t>(rows) * kernels::kFp8KvRowBytes) &&
                   d2h(c.idx_fp8, static_cast<uint64_t>(rows) * kernels::kFp8IdxRowBytes);
        }
        const uint64_t kv = static_cast<uint64_t>(rows) * cfg_.head_dim * sizeof(uint16_t);
        return d2h(c.k_fp16, kv) && d2h(c.v_fp16, kv) &&
               d2h(c.idx_fp16, static_cast<uint64_t>(rows) * cfg_.dsa_head_dim * sizeof(uint16_t));
    };
    // Queued work on either stream must have written the state before it is copied.
    bool ok = hipStreamSynchronize(stream_) == hipSuccess &&
              (aux_stream_ == nullptr || hipStreamSynchronize(aux_stream_) == hipSuccess);
    if (session.pos > 0u) {
        ok = ok && d2h(session.d_last_hidden, static_cast<uint64_t>(cfg_.hidden_size) * sizeof(float));
    }
    if (session.has_pending_logits) {
        ok = ok && d2h(session.d_last_logits, static_cast<uint64_t>(local_vocab_) * sizeof(float));
    }
    if (session.pos > 0u) ok = ok && d2h(session.d_gdp_blob, gdp_blob_bytes_);
    for (uint32_t m = 0; m < n_mqa_ && ok; ++m) ok = d2h_rows(session.mqa_cache[m], session.pos);
    if (mtp_.present) ok = ok && d2h_rows(session.mtp_cache, session.mtp_pos);
    ok = ok && hipStreamSynchronize(stream_) == hipSuccess;
    if (!ok) {
        sync_stream();
        snapshot_store_->unreserve(payload);
        engine_poisoned_ = true;
        err = "copying the session state to host memory failed";
        return SPULE_ERR_HIP;
    }
    if (p != buf.data() + payload) {
        snapshot_store_->unreserve(payload);
        err = "snapshot payload size mismatch";
        return SPULE_ERR_INTERNAL;
    }
    engine::SnapshotHeader h = engine::make_snapshot_header();
    h.fingerprint = snapshot_fingerprint();
    h.save_nonce = nonce;
    std::memcpy(h.key, key, engine::kSnapshotKeyBytes);
    h.rank = tp_rank_;
    h.world_size = tp_size_;
    h.pos = session.pos;
    h.mtp_pos = session.mtp_pos;
    h.flags = flags;
    h.pending_token = session.pending_token;
    h.rng_state = session.rng_state;
    h.meta_bytes = static_cast<uint32_t>(meta_len);
    h.n_recent = static_cast<uint32_t>(session.recent_tokens.size());
    h.payload_bytes = payload;
    if (!snapshot_store_->submit(h, std::move(buf))) {
        err = "out of host memory for the snapshot write queue";
        return SPULE_ERR_OUT_OF_MEMORY;
    }
    if (file_bytes != nullptr) *file_bytes = sizeof(engine::SnapshotHeader) + payload;
    return SPULE_OK;
}

SpuleStatus NemoChonkEngine::peek_snapshot(const uint8_t* key,
                                           std::vector<uint8_t>* meta,
                                           SnapshotInfo& info,
                                           std::string& err) const {
    if (!snapshot_store_) {
        err = "no disk cache directory configured";
        return SPULE_ERR_NOT_IMPLEMENTED;
    }
    if (key == nullptr) {
        err = "null snapshot key";
        return SPULE_ERR_INVALID_ARG;
    }
    std::unique_ptr<engine::SnapshotStore::Reader> r;
    const SpuleStatus st =
        snapshot_store_->open_reader(key, snapshot_fingerprint(), tp_rank_, tp_size_, r, err);
    if (st != SPULE_OK) return st;
    const engine::SnapshotHeader& h = r->header();
    if (!snapshot_positions_fit(h.pos, h.mtp_pos) ||
        h.payload_bytes != snapshot_payload_bytes(h.pos, h.mtp_pos, h.flags, h.meta_bytes, h.n_recent)) {
        err = "snapshot " + engine::snapshot_key_hex(key) + " does not fit this engine's context or layout";
        return SPULE_ERR_NOT_FOUND;
    }
    if (meta != nullptr) {
        meta->resize(h.meta_bytes);
        if (!r->read(meta->data(), h.meta_bytes)) {
            err = "snapshot " + engine::snapshot_key_hex(key) + ": meta unreadable";
            return SPULE_ERR_NOT_FOUND;
        }
    }
    info.nonce = h.save_nonce;
    info.file_bytes = r->file_bytes();
    info.pos = h.pos;
    info.mtp_pos = h.mtp_pos;
    info.flags = h.flags;
    return SPULE_OK;
}

SpuleStatus NemoChonkEngine::load_snapshot(NemoChonkSession& session,
                                           const uint8_t* key,
                                           const SnapshotExpect& expect,
                                           std::string& err) {
    using Clock = std::chrono::steady_clock;
    const Clock::time_point t_start = Clock::now();
    // Reset first: every failure below then leaves an empty session, and growing the KV
    // caches copies no rows.
    SpuleStatus st = reset_session(session, err);
    if (st != SPULE_OK) return st;
    if (!snapshot_store_) {
        err = "no disk cache directory configured";
        return SPULE_ERR_NOT_IMPLEMENTED;
    }
    if (key == nullptr || (expect.check_meta && expect.meta == nullptr && expect.meta_len > 0u)) {
        err = "invalid snapshot key or meta";
        return SPULE_ERR_INVALID_ARG;
    }
    std::unique_ptr<engine::SnapshotStore::Reader> r;
    st = snapshot_store_->open_reader(key, snapshot_fingerprint(), tp_rank_, tp_size_, r, err);
    if (st != SPULE_OK) return st;
    const engine::SnapshotHeader h = r->header();
    const std::string name = engine::snapshot_key_hex(key);
    auto miss = [&](const std::string& why) {
        err = "snapshot " + name + ": " + why;
        std::string reset_err;
        if (reset_session(session, reset_err) != SPULE_OK) {
            err += "; " + reset_err;
            return SPULE_ERR_HIP;
        }
        return SPULE_ERR_NOT_FOUND;
    };
    if (!snapshot_positions_fit(h.pos, h.mtp_pos) ||
        h.payload_bytes != snapshot_payload_bytes(h.pos, h.mtp_pos, h.flags, h.meta_bytes, h.n_recent)) {
        return miss("does not fit this engine's context or layout");
    }
    if (expect.check_peer &&
        (h.save_nonce != expect.peer.nonce || h.pos != expect.peer.pos || h.mtp_pos != expect.peer.mtp_pos ||
         h.flags != expect.peer.flags)) {
        return miss("belongs to another save than rank 0's file");
    }
    {
        std::vector<uint8_t> stored(h.meta_bytes);
        if (!r->read(stored.data(), stored.size())) return miss("meta unreadable");
        if (expect.check_meta &&
            (stored.size() != expect.meta_len ||
             (expect.meta_len > 0u && std::memcmp(stored.data(), expect.meta, expect.meta_len) != 0))) {
            return miss("meta differs from the caller's");
        }
    }
    st = reserve_kv(session, kv_initial_rows(std::max(h.pos, h.mtp_pos)), err);
    if (st != SPULE_OK) return st;  // the session is still empty
    session.recent_tokens.resize(h.n_recent);
    if (!r->read(session.recent_tokens.data(), static_cast<size_t>(h.n_recent) * sizeof(uint32_t))) {
        return miss("recent tokens unreadable");
    }

    const Clock::time_point t_ready = Clock::now();
    engine::HostBuffer stage(static_cast<size_t>(std::min<uint64_t>(h.payload_bytes, kSnapshotStageBytes)));
    if (h.payload_bytes > 0u && stage.data() == nullptr) {
        std::string reset_err;
        (void)reset_session(session, reset_err);
        err = "out of host memory for loading a snapshot";
        return SPULE_ERR_OUT_OF_MEMORY;
    }
    // 0: copied, 1: the file ended or failed to read, 2: a HIP copy failed.
    auto h2d = [&](void* dst, uint64_t n) {
        auto* d = static_cast<uint8_t*>(dst);
        while (n > 0u) {
            const size_t c = static_cast<size_t>(std::min<uint64_t>(n, stage.size()));
            if (!r->read(stage.data(), c)) return 1;
            if (hipMemcpyAsync(d, stage.data(), c, hipMemcpyHostToDevice, stream_) != hipSuccess ||
                hipStreamSynchronize(stream_) != hipSuccess) {
                return 2;
            }
            d += c;
            n -= c;
        }
        return 0;
    };
    auto h2d_rows = [&](MqaCacheBuf& c, uint32_t rows) {
        int rc = 0;
        if (kv_fp8_) {
            rc = h2d(c.kv_fp8, static_cast<uint64_t>(rows) * kernels::kFp8KvRowBytes);
            if (rc == 0) rc = h2d(c.idx_fp8, static_cast<uint64_t>(rows) * kernels::kFp8IdxRowBytes);
            return rc;
        }
        const uint64_t kv = static_cast<uint64_t>(rows) * cfg_.head_dim * sizeof(uint16_t);
        rc = h2d(c.k_fp16, kv);
        if (rc == 0) rc = h2d(c.v_fp16, kv);
        if (rc == 0) rc = h2d(c.idx_fp16, static_cast<uint64_t>(rows) * cfg_.dsa_head_dim * sizeof(uint16_t));
        return rc;
    };
    int rc = 0;
    if (h.pos > 0u) rc = h2d(session.d_last_hidden, static_cast<uint64_t>(cfg_.hidden_size) * sizeof(float));
    if (rc == 0 && (h.flags & engine::kSnapFlagPendingLogits) != 0u) {
        rc = h2d(session.d_last_logits, static_cast<uint64_t>(local_vocab_) * sizeof(float));
    }
    if (rc == 0 && h.pos > 0u) rc = h2d(session.d_gdp_blob, gdp_blob_bytes_);
    for (uint32_t m = 0; m < n_mqa_ && rc == 0; ++m) rc = h2d_rows(session.mqa_cache[m], h.pos);
    if (rc == 0 && mtp_.present) rc = h2d_rows(session.mtp_cache, h.mtp_pos);
    if (rc == 2) {
        sync_stream();
        engine_poisoned_ = true;
        session.poisoned = true;
        err = "copying a snapshot to device memory failed";
        return SPULE_ERR_HIP;
    }
    if (rc == 1) return miss("payload unreadable");
    if (!r->finish()) return miss("checksum mismatch");
    const Clock::time_point t_copied = Clock::now();
    if (!warmup_graphs_if_needed(err)) {
        sync_stream();
        engine_poisoned_ = true;
        return SPULE_ERR_HIP;
    }
    if (telemetry_level_ > 0) {
        auto ms = [](Clock::time_point a, Clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        std::fprintf(stderr,
                     "[telemetry] rank %u snapshot load %u tokens, %.1f MiB: open+kv %.1f ms, "
                     "read+copy %.1f ms, graphs %.1f ms\n",
                     tp_rank_, h.pos, static_cast<double>(h.payload_bytes) / (1024.0 * 1024.0),
                     ms(t_start, t_ready), ms(t_ready, t_copied), ms(t_copied, Clock::now()));
    }
    session.pos = h.pos;
    session.mtp_pos = h.mtp_pos;
    session.has_pending_logits = (h.flags & engine::kSnapFlagPendingLogits) != 0u;
    session.has_pending_token = (h.flags & engine::kSnapFlagPendingToken) != 0u;
    session.rng_seeded = (h.flags & engine::kSnapFlagRngSeeded) != 0u;
    session.pending_token = h.pending_token;
    session.rng_state = h.rng_state;
    session.poisoned = false;
    return SPULE_OK;
}

SpuleStatus NemoChonkEngine::prune_snapshots(const uint8_t* keep, size_t n_keep, std::string& err) {
    if (!snapshot_store_) {
        err = "no disk cache directory configured";
        return SPULE_ERR_NOT_IMPLEMENTED;
    }
    if (keep == nullptr && n_keep > 0u) {
        err = "null keep list";
        return SPULE_ERR_INVALID_ARG;
    }
    return snapshot_store_->prune(keep, n_keep, err);
}

void NemoChonkEngine::drain_snapshots() noexcept {
    if (snapshot_store_) snapshot_store_->drain();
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
        if (!sample_logits(session, session.d_last_logits, params, &tok, err)) {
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
        if (!sample_logits(session, d_logits_, params, &next_tok, err)) {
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

    // TP: every rank gets the same merged arg-max and confidence, so with equal cost parameters
    // each rank reaches the same keep/more decision without a per-draft broadcast. Checked once.
    // The decision must only read rank-identical host data such as the gathered shard stats:
    // "replicated" device tensors differ in the last bits (bf16 wire AllReduce adds own fp32 to
    // the peer's bf16), so a local decision on them could split the ranks.
    if (mtp_adaptive_ && tp_size_ > 1u && mtp_local_decision_ < 0) {
        struct CostSig {
            float row_cost[kMaxVerifyTokens];
            float step_cost;
            float gamma;
            uint32_t flags;
            // Results of the math the decision runs on (exp in the arg-max merge, pow in the cost
            // model), from runtime inputs: different builds or libm on the two nodes show up here.
            float canary_exp;
            float canary_pow;
            uint32_t pad;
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
        CostSig all[2] = {};
        if (tp_size_ != 2u) {
            mtp_local_decision_ = 0;
        } else if (comm_->all_gather_host(&mine, all, sizeof(CostSig)) != SPULE_OK) {
            err = "TP adaptive MTP cost parameter check failed";
            return fail_hip();
        } else {
            const bool same = std::memcmp(&all[0], &all[1], sizeof(CostSig)) == 0;
            mtp_local_decision_ = (same && !force_bcast) ? 1 : 0;
        }
    }
    const bool decide_local = tp_size_ <= 1u || mtp_local_decision_ == 1;

    // Speculative greedy MTP path (with optional confidence-gated adaptive depth).
    const uint32_t max_k = std::min<uint32_t>(
        {mtp_drafts_, max_out - 1u, static_cast<uint32_t>(kMaxVerifyTokens - 1),
         max_context_ - session.pos - 1u});
    const uint32_t pos0 = session.pos;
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
        if (!forward_mtp_greedy(session, verify_tokens[j], cur_h, next_h, slot,
                                &draft_tok, &draft_prob, err)) {
            return fail_hip();
        }
        cur_h = next_h;
        if (mtp_adaptive_) {
            uint8_t decision = 0u;
            if (decide_local || tp_rank_ == 0u) {
                const bool keep = mtp_cost_keep(mtp_cost_, draft_prob, j, &cost_st);
                const bool more = keep && (j + 1u < max_k) &&
                                  mtp_cost_more(mtp_cost_, draft_prob, j, cost_st);
                decision = static_cast<uint8_t>((keep ? 1u : 0u) | (more ? 2u : 0u));
            }
            if (!decide_local && comm_->broadcast_host(&decision, 1u, 0u) != SPULE_OK) {
                err = "TP adaptive MTP decision broadcast failed";
                return fail_hip();
            }
            if ((decision & 1u) == 0u) {
                break;
            }
            verify_tokens[j + 1u] = draft_tok;
            ++k_drafted;
            if (j + 1u < max_k && (decision & 2u) == 0u) {
                break;
            }
        } else {
            verify_tokens[j + 1u] = draft_tok;
            ++k_drafted;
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
            ? sample_logits(session, d_logits_, params, &next_tok, err)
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
        if (!verify_mtp_sampled(session, d_logits_, verify_tokens, k_drafted, params,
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
