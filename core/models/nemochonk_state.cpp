// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "models/nemochonk_model.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace spule::models {

namespace {

// Bump with every change to the order or content of a snapshot's payload.
constexpr uint32_t kSnapshotLayoutVersion = 1u;
// Host staging buffer for streaming a snapshot into device memory.
constexpr size_t kSnapshotStageBytes = 32u << 20;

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

uint64_t NemoChonkEngine::session_bytes(uint32_t rows) const noexcept {
    // The same sizes as alloc_mqa_cache and alloc_session_buffers_once.
    const uint64_t row_bytes =
        kv_fp8_ ? static_cast<uint64_t>(kernels::kFp8KvRowBytes) + kernels::kFp8IdxRowBytes
                : (2ull * cfg_.head_dim + cfg_.dsa_head_dim) * sizeof(uint16_t);
    const uint64_t caches = static_cast<uint64_t>(n_mqa_) + (mtp_.present ? 1u : 0u);
    return caches * row_bytes * rows + gdp_blob_bytes_ +
           (static_cast<uint64_t>(cfg_.hidden_size) + local_vocab_) * sizeof(float);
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
    // Queued work must have written the rows before they are copied, and the copies must land
    // before the old buffers are freed. (stream_ waits for all work on index_stream_.)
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
    // Queued work must have written the state before it is copied (index_stream_: see reserve_kv).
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

}  // namespace spule::models
