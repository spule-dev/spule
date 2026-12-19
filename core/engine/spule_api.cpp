// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "spule_api.h"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>

#include "dist/comm.hpp"
#include "engine/hip_probe.hpp"

struct SpuleEngine {
    uint32_t vocab_size = 0;
    uint32_t max_context = 0;
    uint32_t rank = 0;
    uint32_t world_size = 1;
    uint8_t kv_fp8 = 1;
    uint8_t has_mtp = 0;
    uint8_t has_vision = 0;
    uint8_t has_rdma = 0;
    char model_name[128] = {};
    char model_type[64] = {};
    std::unique_ptr<spule::dist::Comm> comm;
};

struct SpuleSession {
    SpuleEngine* engine = nullptr;
    size_t position = 0;
};

namespace {

constexpr uint32_t kDefaultStubContext = 4096u;
constexpr uint32_t kStubVocabSize = 262144u;
constexpr char kStubModelUri[] = "stub://m0";

inline bool cancel_requested(uint8_t* cancel) {
    if (cancel == nullptr) {
        return false;
    }
    return std::atomic_ref<uint8_t>(*cancel).load(std::memory_order_relaxed) != 0;
}

inline void copy_cstr(char* dst, size_t dst_cap, const char* src) {
    if (dst_cap == 0) {
        return;
    }
    std::snprintf(dst, dst_cap, "%s", src ? src : "");
}

inline uint32_t version_major(uint32_t ver) {
    return (ver >> 16) & 0xFFFFu;
}

}  // namespace

extern "C" {

uint32_t spule_api_version(void) {
    return SPULE_API_VERSION;
}

const char* spule_status_str(SpuleStatus status) {
    switch (status) {
        case SPULE_OK:
            return "ok";
        case SPULE_ERR_INVALID_ARG:
            return "invalid argument";
        case SPULE_ERR_IO:
            return "io error";
        case SPULE_ERR_UNSUPPORTED_MODEL:
            return "unsupported model";
        case SPULE_ERR_OUT_OF_MEMORY:
            return "out of memory";
        case SPULE_ERR_HIP:
            return "hip error";
        case SPULE_ERR_RDMA:
            return "rdma error";
        case SPULE_ERR_CANCELLED:
            return "cancelled";
        case SPULE_ERR_CONTEXT_FULL:
            return "context full";
        case SPULE_ERR_NOT_IMPLEMENTED:
            return "not implemented";
        case SPULE_ERR_INTERNAL:
            return "internal error";
    }
    return "unknown status";
}

SpuleStatus spule_probe_device(SpuleDeviceInfo* out) {
    return spule::engine::hip_probe_device(out);
}

SpuleStatus spule_hip_selftest(uint32_t* out_magic) {
    return spule::engine::hip_selftest(out_magic);
}

void spule_engine_config_init(SpuleEngineConfig* cfg) {
    if (cfg == nullptr) {
        return;
    }
    std::memset(cfg, 0, sizeof(*cfg));
    cfg->struct_size = static_cast<uint32_t>(sizeof(*cfg));
    cfg->api_version = SPULE_API_VERSION;
    cfg->max_context = kDefaultStubContext;
    cfg->rank = 0;
    cfg->world_size = 1;
    cfg->kv_fp8 = 1;
    cfg->enable_mtp = 0;
    cfg->enable_vision = 0;
    cfg->mtp_drafts = 0;
}

void spule_sampling_params_init(SpuleSamplingParams* params) {
    if (params == nullptr) {
        return;
    }
    std::memset(params, 0, sizeof(*params));
    params->temperature = 0.0f;
    params->top_p = 1.0f;
    params->top_k = 0;
    params->min_p = 0.0f;
    params->repeat_penalty = 1.0f;
    params->repeat_last_n = 0;
    params->seed = 0;
}

SpuleStatus spule_open(const SpuleEngineConfig* cfg, SpuleEngine** out) {
    if (cfg == nullptr || out == nullptr) {
        return SPULE_ERR_INVALID_ARG;
    }
    *out = nullptr;

    if (cfg->struct_size != sizeof(SpuleEngineConfig)) {
        return SPULE_ERR_INVALID_ARG;
    }
    if (version_major(cfg->api_version) != SPULE_API_VERSION_MAJOR) {
        return SPULE_ERR_INVALID_ARG;
    }
    if (cfg->model_path == nullptr || cfg->model_path[0] == '\0') {
        return SPULE_ERR_INVALID_ARG;
    }
    if (cfg->world_size != 1 && cfg->world_size != 2) {
        return SPULE_ERR_INVALID_ARG;
    }
    if (cfg->rank >= cfg->world_size) {
        return SPULE_ERR_INVALID_ARG;
    }
    if (cfg->world_size == 2) {
        return SPULE_ERR_NOT_IMPLEMENTED;
    }
    if (std::strcmp(cfg->model_path, kStubModelUri) != 0) {
        return SPULE_ERR_NOT_IMPLEMENTED;
    }

    auto engine = std::unique_ptr<SpuleEngine>(new (std::nothrow) SpuleEngine());
    if (!engine) {
        return SPULE_ERR_OUT_OF_MEMORY;
    }

    engine->comm = spule::dist::make_noop_comm();
    engine->vocab_size = kStubVocabSize;
    engine->max_context = cfg->max_context ? cfg->max_context : kDefaultStubContext;
    engine->rank = cfg->rank;
    engine->world_size = cfg->world_size;
    engine->kv_fp8 = cfg->kv_fp8 ? 1u : 0u;
    engine->has_mtp = 0;
    engine->has_vision = 0;
#if defined(SPULE_HAVE_RDMA) && SPULE_HAVE_RDMA
    engine->has_rdma = 1;
#else
    engine->has_rdma = 0;
#endif
    copy_cstr(engine->model_name, sizeof(engine->model_name), "spule-m0-stub");
    copy_cstr(engine->model_type, sizeof(engine->model_type), "stub");

    *out = engine.release();
    return SPULE_OK;
}

SpuleStatus spule_info(const SpuleEngine* engine, SpuleEngineInfo* out) {
    if (engine == nullptr || out == nullptr) {
        return SPULE_ERR_INVALID_ARG;
    }
    std::memset(out, 0, sizeof(*out));
    out->struct_size = static_cast<uint32_t>(sizeof(*out));
    out->api_version = SPULE_API_VERSION;
    copy_cstr(out->model_name, sizeof(out->model_name), engine->model_name);
    copy_cstr(out->model_type, sizeof(out->model_type), engine->model_type);
    out->vocab_size = engine->vocab_size;
    out->max_context = engine->max_context;
    out->rank = engine->rank;
    out->world_size = engine->world_size;
    out->weight_bytes = 0;
    out->pool_bytes = 0;
    out->has_mtp = engine->has_mtp;
    out->has_vision = engine->has_vision;
    out->kv_fp8 = engine->kv_fp8;
    out->has_rdma = engine->has_rdma;
    return SPULE_OK;
}

void spule_close(SpuleEngine* engine) {
    delete engine;
}

SpuleStatus spule_session_create(SpuleEngine* engine, SpuleSession** out) {
    if (engine == nullptr || out == nullptr) {
        return SPULE_ERR_INVALID_ARG;
    }
    *out = nullptr;
    auto session = std::unique_ptr<SpuleSession>(new (std::nothrow) SpuleSession());
    if (!session) {
        return SPULE_ERR_OUT_OF_MEMORY;
    }
    session->engine = engine;
    session->position = 0;
    *out = session.release();
    return SPULE_OK;
}

SpuleStatus spule_session_fork(
    SpuleEngine* engine,
    const SpuleSession* src,
    SpuleSession** out) {
    if (engine == nullptr || src == nullptr || out == nullptr || src->engine != engine) {
        return SPULE_ERR_INVALID_ARG;
    }
    *out = nullptr;
    auto session = std::unique_ptr<SpuleSession>(new (std::nothrow) SpuleSession());
    if (!session) {
        return SPULE_ERR_OUT_OF_MEMORY;
    }
    session->engine = engine;
    session->position = src->position;
    *out = session.release();
    return SPULE_OK;
}

SpuleStatus spule_session_reset(SpuleSession* session) {
    if (session == nullptr) {
        return SPULE_ERR_INVALID_ARG;
    }
    session->position = 0;
    return SPULE_OK;
}

void spule_session_destroy(SpuleSession* session) {
    delete session;
}

SpuleStatus spule_prefill(
    SpuleSession* session,
    const uint32_t* tokens,
    size_t n_tokens,
    uint8_t* cancel,
    SpuleDecodeStats* stats) {
    if (session == nullptr || (n_tokens > 0 && tokens == nullptr)) {
        return SPULE_ERR_INVALID_ARG;
    }
    if (stats != nullptr) {
        std::memset(stats, 0, sizeof(*stats));
    }
    if (cancel_requested(cancel)) {
        return SPULE_ERR_CANCELLED;
    }
    return SPULE_ERR_NOT_IMPLEMENTED;
}

SpuleStatus spule_prefill_multimodal(
    SpuleSession* session,
    const uint32_t* tokens,
    size_t n_tokens,
    const SpuleImageInput* images,
    size_t n_images,
    uint8_t* cancel,
    SpuleDecodeStats* stats) {
    if (session == nullptr || (n_tokens > 0 && tokens == nullptr) ||
        (n_images > 0 && images == nullptr)) {
        return SPULE_ERR_INVALID_ARG;
    }
    if (stats != nullptr) {
        std::memset(stats, 0, sizeof(*stats));
    }
    if (cancel_requested(cancel)) {
        return SPULE_ERR_CANCELLED;
    }
    return SPULE_ERR_NOT_IMPLEMENTED;
}

SpuleStatus spule_decode_step(
    SpuleSession* session,
    const SpuleSamplingParams* params,
    uint32_t* out_tokens,
    uint32_t max_out,
    uint32_t* n_out,
    uint8_t* cancel,
    SpuleDecodeStats* stats) {
    if (session == nullptr || params == nullptr || out_tokens == nullptr || n_out == nullptr ||
        max_out == 0) {
        return SPULE_ERR_INVALID_ARG;
    }
    *n_out = 0;
    if (stats != nullptr) {
        std::memset(stats, 0, sizeof(*stats));
    }
    if (cancel_requested(cancel)) {
        return SPULE_ERR_CANCELLED;
    }
    return SPULE_ERR_NOT_IMPLEMENTED;
}

}  // extern "C"
