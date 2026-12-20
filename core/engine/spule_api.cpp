// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "spule_api.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <utility>

#include "dist/comm.hpp"
#include "dist/rdma_comm.hpp"
#include "dist/tp_control.hpp"
#include "engine/hip_probe.hpp"
#include "loader/hf_config.hpp"
#include "models/nemochonk_model.hpp"

struct SpuleEngine {
    bool is_stub = true;
    uint32_t vocab_size = 0;
    uint32_t max_context = 0;
    uint32_t rank = 0;
    uint32_t world_size = 1;
    uint8_t kv_fp8 = 1;
    uint8_t has_mtp = 0;
    uint8_t has_vision = 0;
    uint8_t has_rdma = 0;
    uint64_t weight_bytes = 0;
    uint64_t pool_bytes = 0;
    char model_name[128] = {};
    char model_type[64] = {};
    std::mutex mu;
    uint64_t next_sid = 0;
    std::unique_ptr<spule::dist::Comm> comm;
    std::unique_ptr<spule::dist::TpControlLeader> leader;
    std::unique_ptr<spule::models::NemoChonkEngine> nemochonk;
};

struct SpuleSession {
    SpuleEngine* engine = nullptr;
    uint64_t sid = 0;
    size_t position = 0;
    // TP: KV rows every rank is known to hold for this session (see reserve_tp_kv).
    uint32_t kv_reserved = 0;
    std::unique_ptr<spule::models::NemoChonkSession> nemochonk;
};

namespace {

constexpr uint32_t kDefaultStubContext = 4096u;
constexpr uint32_t kStubVocabSize = 262144u;
constexpr char kStubModelUri[] = "stub://m0";

// TP: grows the session's KV caches on every rank before a compute op, so that no rank
// runs out of memory inside one (its peer would wait in a collective that never comes).
// kv_reserved rises only once both ranks hold the rows; a failure changes no session state.
SpuleStatus reserve_tp_kv(SpuleSession& session, uint32_t needed) {
    if (!session.engine->leader || needed <= session.kv_reserved) {
        return SPULE_OK;
    }
    auto& eng = *session.engine->nemochonk;
    const uint32_t rows = eng.kv_grow_target(session.kv_reserved, needed);
    std::string err;
    SpuleStatus st = eng.reserve_kv(*session.nemochonk, rows, err);
    if (st == SPULE_OK) {
        st = session.engine->leader->reserve_session(session.sid, rows, err);
        if (st != SPULE_OK && st != SPULE_ERR_OUT_OF_MEMORY) {
            // Only out of memory leaves the worker as it was; anything else means it is
            // poisoned or out of step (an unknown session), and its next compute op would
            // leave this rank waiting in a collective until the RDMA timeout.
            session.engine->leader->mark_broken();
        }
    }
    if (st != SPULE_OK) {
        std::fprintf(stderr, "spule: growing the session KV cache failed (%s): %s\n",
                     spule_status_str(st), err.c_str());
        if (session.engine->leader->is_broken()) {
            session.nemochonk->poisoned = true;
            eng.poison();
        }
        return st;
    }
    session.kv_reserved = rows;
    return SPULE_OK;
}

// A compute step threw (a host allocation failed, say) and may have stopped halfway: the
// session can no longer be trusted, and with TP the ranks may be out of step. This must not
// surface as out of memory, which promises an unchanged session that may be retried.
SpuleStatus poison_after_throw(SpuleSession& session, bool sent_rpc, const char* what) {
    std::fprintf(stderr, "%s threw an exception; the session is poisoned\n", what);
    session.nemochonk->poisoned = true;
    if (sent_rpc && session.engine->leader) {
        session.engine->nemochonk->poison();
        session.engine->leader->mark_broken();
    }
    return SPULE_ERR_INTERNAL;
}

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

inline bool valid_sampling_params(const SpuleSamplingParams& p) noexcept {
    return std::isfinite(p.temperature) && p.temperature >= 0.0f &&
           std::isfinite(p.repeat_penalty) && p.repeat_penalty > 0.0f &&
           std::isfinite(p.top_p) && p.top_p >= 0.0f && p.top_p <= 1.0f &&
           std::isfinite(p.min_p) && p.min_p >= 0.0f && p.min_p <= 1.0f &&
           (p.flags & ~SPULE_SAMPLING_FLAGS_ALL) == 0u && p.n_stop_tokens <= SPULE_MAX_STOP_TOKENS;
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
    try {
        if (cfg == nullptr || out == nullptr) {
            return SPULE_ERR_INVALID_ARG;
        }
        *out = nullptr;

        if (cfg->struct_size != sizeof(SpuleEngineConfig)) {
            return SPULE_ERR_INVALID_ARG;
        }
        if (version_major(cfg->api_version) != SPULE_API_VERSION_MAJOR ||
            (SPULE_API_VERSION_MAJOR == 0 && cfg->api_version != SPULE_API_VERSION)) {
            return SPULE_ERR_INVALID_ARG;
        }
        if (cfg->reserved_flags != 0 ||
            cfg->reserved[0] != 0 || cfg->reserved[1] != 0 ||
            cfg->reserved[2] != 0 || cfg->reserved[3] != 0) {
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
        if (cfg->rdma_rails > 2u || (cfg->world_size == 1u && cfg->rdma_rails != 0u)) {
            return SPULE_ERR_INVALID_ARG;
        }
        if (std::strcmp(cfg->model_path, kStubModelUri) == 0) {
            if (cfg->world_size == 2) {
                return SPULE_ERR_NOT_IMPLEMENTED;
            }
            auto engine = std::unique_ptr<SpuleEngine>(new (std::nothrow) SpuleEngine());
            if (!engine) {
                return SPULE_ERR_OUT_OF_MEMORY;
            }
            engine->is_stub = true;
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

        if (cfg->world_size == 2) {
            if (cfg->rank != 0) {
                std::fprintf(stderr, "spule_open: rank 1 must use spule_run_worker()\n");
                return SPULE_ERR_INVALID_ARG;
            }
            if (cfg->rdma_peer == nullptr || cfg->rdma_peer[0] == '\0') {
                std::fprintf(stderr, "spule_open: world_size=2 requires non-empty rdma_peer\n");
                return SPULE_ERR_INVALID_ARG;
            }
        }

        auto engine = std::unique_ptr<SpuleEngine>(new (std::nothrow) SpuleEngine());
        if (!engine) {
            return SPULE_ERR_OUT_OF_MEMORY;
        }
        engine->is_stub = false;

        std::string err;
        if (cfg->world_size == 2) {
            spule::loader::HfModelConfig pre_cfg;
            if (!spule::loader::load_hf_config(cfg->model_path, pre_cfg, err)) {
                std::fprintf(stderr, "spule_open failed (io error): %s\n", err.c_str());
                return SPULE_ERR_IO;
            }
            spule::dist::RdmaCommConfig rcfg{};
            rcfg.rank = 0u;
            rcfg.peer = cfg->rdma_peer;
            rcfg.rails = cfg->rdma_rails;
            rcfg.model_fingerprint = spule::dist::compute_tp_model_fingerprint(*cfg, pre_cfg);
            std::unique_ptr<spule::dist::RdmaComm> rcomm;
            const SpuleStatus rst = spule::dist::make_rdma_comm(rcfg, rcomm, err);
            if (rst != SPULE_OK) {
                std::fprintf(stderr, "spule_open RDMA init failed (%s): %s\n",
                             spule_status_str(rst), err.c_str());
                return rst;
            }
            engine->leader = std::make_unique<spule::dist::TpControlLeader>(
                rcomm->control_fd(), rcomm->timeout_ms());
            engine->comm = std::move(rcomm);
        } else {
            engine->comm = spule::dist::make_noop_comm();
        }

        engine->nemochonk = std::make_unique<spule::models::NemoChonkEngine>();
        const SpuleStatus st = engine->nemochonk->load(*cfg, err, engine->comm.get());
        if (cfg->world_size == 2) {
            std::string ready_err;
            const SpuleStatus rdy_st =
                engine->leader->exchange_load_ready(st == SPULE_OK, ready_err);
            if (st != SPULE_OK) {
                std::fprintf(stderr, "spule_open failed (%s): %s\n", spule_status_str(st), err.c_str());
                return st;
            }
            if (rdy_st != SPULE_OK) {
                std::fprintf(stderr, "spule_open post-load sync failed (%s): %s\n",
                             spule_status_str(rdy_st), ready_err.c_str());
                return rdy_st;
            }
            const SpuleStatus bst = engine->comm->barrier();
            if (bst != SPULE_OK) {
                std::fprintf(stderr, "spule_open post-load RDMA barrier failed (%s)\n",
                             spule_status_str(bst));
                engine->leader->mark_broken();
                return bst;
            }
        } else if (st != SPULE_OK) {
            std::fprintf(stderr, "spule_open failed (%s): %s\n", spule_status_str(st), err.c_str());
            return st;
        }

        const auto& mcfg = engine->nemochonk->config();
        engine->vocab_size = mcfg.vocab_size;
        engine->max_context = engine->nemochonk->max_context();
        engine->rank = cfg->rank;
        engine->world_size = cfg->world_size;
        engine->kv_fp8 = engine->nemochonk->kv_fp8() ? 1u : 0u;
        engine->has_mtp = engine->nemochonk->has_mtp() ? 1u : 0u;
        engine->has_vision = engine->nemochonk->has_vision() ? 1u : 0u;
        engine->weight_bytes = engine->nemochonk->weight_bytes();
        engine->pool_bytes = engine->nemochonk->pool_bytes();
#if defined(SPULE_HAVE_RDMA) && SPULE_HAVE_RDMA
        engine->has_rdma = 1;
#else
        engine->has_rdma = 0;
#endif
        copy_cstr(engine->model_name, sizeof(engine->model_name),
                  mcfg.architectures.empty() ? mcfg.model_type.c_str() : mcfg.architectures[0].c_str());
        copy_cstr(engine->model_type, sizeof(engine->model_type), mcfg.model_type.c_str());

        *out = engine.release();
        return SPULE_OK;
    } catch (const std::bad_alloc&) {
        return SPULE_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return SPULE_ERR_INTERNAL;
    }
}

SpuleStatus spule_info(const SpuleEngine* engine, SpuleEngineInfo* out) {
    if (engine == nullptr || out == nullptr) {
        return SPULE_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(const_cast<SpuleEngine*>(engine)->mu);
    std::memset(out, 0, sizeof(*out));
    out->struct_size = static_cast<uint32_t>(sizeof(*out));
    out->api_version = SPULE_API_VERSION;
    copy_cstr(out->model_name, sizeof(out->model_name), engine->model_name);
    copy_cstr(out->model_type, sizeof(out->model_type), engine->model_type);
    out->vocab_size = engine->vocab_size;
    out->max_context = engine->max_context;
    out->rank = engine->rank;
    out->world_size = engine->world_size;
    out->weight_bytes = engine->weight_bytes;
    out->pool_bytes = (!engine->is_stub && engine->nemochonk)
        ? engine->nemochonk->pool_bytes()
        : engine->pool_bytes;
    out->has_mtp = engine->has_mtp;
    out->has_vision = engine->has_vision;
    out->kv_fp8 = engine->kv_fp8;
    out->has_rdma = engine->has_rdma;
    return SPULE_OK;
}

void spule_close(SpuleEngine* engine) {
    if (engine == nullptr) return;
    {
        std::lock_guard<std::mutex> lock(engine->mu);
        if (engine->nemochonk) {
            engine->nemochonk->sync_stream();
        }
        if (engine->leader) {
            engine->leader->send_close();
        }
    }
    delete engine;
}

SpuleStatus spule_run_worker(const SpuleEngineConfig* cfg) {
    try {
        if (cfg == nullptr) return SPULE_ERR_INVALID_ARG;
        if (cfg->struct_size != sizeof(SpuleEngineConfig)) return SPULE_ERR_INVALID_ARG;
        if (version_major(cfg->api_version) != SPULE_API_VERSION_MAJOR ||
            (SPULE_API_VERSION_MAJOR == 0 && cfg->api_version != SPULE_API_VERSION)) {
            return SPULE_ERR_INVALID_ARG;
        }
        if (cfg->reserved_flags != 0 ||
            cfg->reserved[0] != 0 || cfg->reserved[1] != 0 ||
            cfg->reserved[2] != 0 || cfg->reserved[3] != 0) {
            return SPULE_ERR_INVALID_ARG;
        }
        if (cfg->model_path == nullptr || cfg->model_path[0] == '\0' ||
            cfg->world_size != 2u || cfg->rank != 1u ||
            cfg->rdma_peer == nullptr || cfg->rdma_peer[0] == '\0' ||
            cfg->rdma_rails > 2u) {
            return SPULE_ERR_INVALID_ARG;
        }
        if (std::strcmp(cfg->model_path, kStubModelUri) == 0) {
            return SPULE_ERR_NOT_IMPLEMENTED;
        }

        std::string err;
        spule::loader::HfModelConfig pre_cfg;
        if (!spule::loader::load_hf_config(cfg->model_path, pre_cfg, err)) {
            std::fprintf(stderr, "spule_run_worker failed (io error): %s\n", err.c_str());
            return SPULE_ERR_IO;
        }
        spule::dist::RdmaCommConfig rcfg{};
        rcfg.rank = 1u;
        rcfg.peer = cfg->rdma_peer;
        rcfg.rails = cfg->rdma_rails;
        rcfg.model_fingerprint = spule::dist::compute_tp_model_fingerprint(*cfg, pre_cfg);
        std::unique_ptr<spule::dist::RdmaComm> rcomm;
        const SpuleStatus rst = spule::dist::make_rdma_comm(rcfg, rcomm, err);
        if (rst != SPULE_OK) {
            std::fprintf(stderr, "spule_run_worker RDMA init failed (%s): %s\n",
                         spule_status_str(rst), err.c_str());
            return rst;
        }

        auto engine = std::make_unique<spule::models::NemoChonkEngine>();
        const SpuleStatus lst = engine->load(*cfg, err, rcomm.get());
        std::string ready_err;
        const SpuleStatus rdy_st =
            spule::dist::tp_worker_exchange_load_ready(rcomm->control_fd(), lst == SPULE_OK, ready_err);
        if (lst != SPULE_OK) {
            std::fprintf(stderr, "spule_run_worker load failed (%s): %s\n",
                         spule_status_str(lst), err.c_str());
            return lst;
        }
        if (rdy_st != SPULE_OK) {
            std::fprintf(stderr, "spule_run_worker post-load sync failed (%s): %s\n",
                         spule_status_str(rdy_st), ready_err.c_str());
            return rdy_st;
        }
        const SpuleStatus bst = rcomm->barrier();
        if (bst != SPULE_OK) {
            std::fprintf(stderr, "spule_run_worker post-load RDMA barrier failed (%s)\n",
                         spule_status_str(bst));
            return bst;
        }
        const SpuleStatus wst = spule::dist::run_tp_worker_loop(*engine, rcomm->control_fd(), err);
        if (wst != SPULE_OK) {
            std::fprintf(stderr, "spule_run_worker loop exited with error (%s): %s\n",
                         spule_status_str(wst), err.c_str());
        }
        engine.reset();
        rcomm.reset();
        return wst;
    } catch (const std::bad_alloc&) {
        return SPULE_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return SPULE_ERR_INTERNAL;
    }
}

SpuleStatus spule_session_create(SpuleEngine* engine, SpuleSession** out) {
    try {
        if (engine == nullptr || out == nullptr) {
            return SPULE_ERR_INVALID_ARG;
        }
        *out = nullptr;
        std::lock_guard<std::mutex> lock(engine->mu);
        auto session = std::unique_ptr<SpuleSession>(new (std::nothrow) SpuleSession());
        if (!session) {
            return SPULE_ERR_OUT_OF_MEMORY;
        }
        session->engine = engine;
        session->sid = ++engine->next_sid;
        session->position = 0;
        if (!engine->is_stub && engine->nemochonk) {
            if (engine->nemochonk->is_poisoned()) {
                return SPULE_ERR_HIP;
            }
            if (engine->leader && engine->leader->is_broken()) {
                return SPULE_ERR_RDMA;
            }
            std::string err;
            const SpuleStatus st = engine->nemochonk->create_session(session->nemochonk, err);
            if (st != SPULE_OK) {
                std::fprintf(stderr, "spule_session_create failed: %s\n", err.c_str());
                return st;
            }
            if (engine->leader) {
                const SpuleStatus wst = engine->leader->create_session(session->sid, err);
                if (wst != SPULE_OK) {
                    std::fprintf(stderr, "spule_session_create worker failed: %s\n", err.c_str());
                    engine->nemochonk->on_session_destroy(session->nemochonk.get());
                    engine->nemochonk->sync_stream();
                    session->nemochonk.reset();
                    if (engine->leader->is_broken()) engine->nemochonk->poison();
                    return wst;
                }
            }
            session->kv_reserved = engine->nemochonk->kv_initial_rows(0u);
        }
        *out = session.release();
        return SPULE_OK;
    } catch (const std::bad_alloc&) {
        return SPULE_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return SPULE_ERR_INTERNAL;
    }
}

SpuleStatus spule_session_fork(
    SpuleEngine* engine,
    const SpuleSession* src,
    SpuleSession** out) {
    try {
        if (engine == nullptr || src == nullptr || out == nullptr || src->engine != engine) {
            return SPULE_ERR_INVALID_ARG;
        }
        *out = nullptr;
        std::lock_guard<std::mutex> lock(engine->mu);
        auto session = std::unique_ptr<SpuleSession>(new (std::nothrow) SpuleSession());
        if (!session) {
            return SPULE_ERR_OUT_OF_MEMORY;
        }
        session->engine = engine;
        session->sid = ++engine->next_sid;
        session->position = src->position;
        if (!engine->is_stub && engine->nemochonk && src->nemochonk) {
            if (engine->nemochonk->is_poisoned() || src->nemochonk->poisoned) {
                return SPULE_ERR_HIP;
            }
            if (engine->leader && engine->leader->is_broken()) {
                return SPULE_ERR_RDMA;
            }
            std::string err;
            const SpuleStatus st =
                engine->nemochonk->fork_session(*src->nemochonk, session->nemochonk, err);
            if (st != SPULE_OK) {
                std::fprintf(stderr, "spule_session_fork failed: %s\n", err.c_str());
                return st;
            }
            if (engine->leader) {
                const SpuleStatus wst =
                    engine->leader->fork_session(src->sid, session->sid, err);
                if (wst != SPULE_OK) {
                    std::fprintf(stderr, "spule_session_fork worker failed: %s\n", err.c_str());
                    engine->nemochonk->on_session_destroy(session->nemochonk.get());
                    engine->nemochonk->sync_stream();
                    session->nemochonk.reset();
                    if (engine->leader->is_broken()) engine->nemochonk->poison();
                    return wst;
                }
            }
            session->position = session->nemochonk->pos;
            session->kv_reserved = engine->nemochonk->kv_initial_rows(
                std::max(src->nemochonk->pos, src->nemochonk->mtp_pos));
        }
        *out = session.release();
        return SPULE_OK;
    } catch (const std::bad_alloc&) {
        return SPULE_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return SPULE_ERR_INTERNAL;
    }
}

SpuleStatus spule_session_reset(SpuleSession* session) {
    try {
        if (session == nullptr) {
            return SPULE_ERR_INVALID_ARG;
        }
        if (session->engine && !session->engine->is_stub &&
            session->engine->nemochonk && session->nemochonk) {
            std::lock_guard<std::mutex> lock(session->engine->mu);
            if (session->engine->nemochonk->is_poisoned()) {
                return SPULE_ERR_HIP;
            }
            if (session->engine->leader && session->engine->leader->is_broken()) {
                return SPULE_ERR_RDMA;
            }
            std::string err;
            const SpuleStatus st =
                session->engine->nemochonk->reset_session(*session->nemochonk, err);
            if (st != SPULE_OK) {
                std::fprintf(stderr, "spule_session_reset failed: %s\n", err.c_str());
                return st;
            }
            session->position = 0;
            if (session->engine->leader) {
                const SpuleStatus wst = session->engine->leader->reset_session(session->sid, err);
                if (wst != SPULE_OK) {
                    std::fprintf(stderr, "spule_session_reset worker failed: %s\n", err.c_str());
                    session->nemochonk->poisoned = true;
                    session->engine->nemochonk->poison();
                    session->engine->leader->mark_broken();
                    return wst;
                }
            }
            return SPULE_OK;
        }
        session->position = 0;
        return SPULE_OK;
    } catch (const std::bad_alloc&) {
        return SPULE_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return SPULE_ERR_INTERNAL;
    }
}

void spule_session_destroy(SpuleSession* session) {
    if (session == nullptr) {
        return;
    }
    if (session->engine != nullptr) {
        std::lock_guard<std::mutex> lock(session->engine->mu);
        if (session->engine->leader) {
            std::string err;
            (void)session->engine->leader->destroy_session(session->sid, err);
        }
        if (session->engine->nemochonk) {
            // Parks the device buffers for the next create/fork (or frees them).
            session->engine->nemochonk->release_session(std::move(session->nemochonk));
        }
        session->nemochonk.reset();
    }
    delete session;
}

SpuleStatus spule_prefill(
    SpuleSession* session,
    const uint32_t* tokens,
    size_t n_tokens,
    uint8_t* cancel,
    SpuleDecodeStats* stats) {
    try {
        if (session == nullptr || (n_tokens > 0 && tokens == nullptr)) {
            return SPULE_ERR_INVALID_ARG;
        }
        if (stats != nullptr) {
            std::memset(stats, 0, sizeof(*stats));
        }
        if (cancel_requested(cancel)) {
            return SPULE_ERR_CANCELLED;
        }
        if (!session->engine || session->engine->is_stub ||
            !session->engine->nemochonk || !session->nemochonk) {
            return SPULE_ERR_NOT_IMPLEMENTED;
        }
        std::lock_guard<std::mutex> lock(session->engine->mu);
        if (cancel_requested(cancel)) {
            return SPULE_ERR_CANCELLED;
        }
        if (session->engine->nemochonk->is_poisoned() || session->nemochonk->poisoned) {
            return SPULE_ERR_HIP;
        }
        if (session->engine->leader && session->engine->leader->is_broken()) {
            return SPULE_ERR_RDMA;
        }
        std::string err;
        bool sent_rpc = false;
        if (session->engine->leader) {
            // Reject bad token ids here, before both ranks grow their KV caches for nothing.
            if (const size_t bad = session->engine->nemochonk->first_token_out_of_vocab(tokens, n_tokens);
                bad < n_tokens) {
                std::fprintf(stderr, "spule_prefill failed (invalid argument): token id out of vocab range: %u\n",
                             tokens[bad]);
                return SPULE_ERR_INVALID_ARG;
            }
            const SpuleStatus rst = reserve_tp_kv(
                *session, session->engine->nemochonk->kv_rows_for_prefill(*session->nemochonk, n_tokens));
            if (rst != SPULE_OK) {
                return rst;
            }
            const SpuleStatus sst =
                session->engine->leader->send_prefill(session->sid, tokens, n_tokens, err);
            if (sst != SPULE_OK) {
                std::fprintf(stderr, "spule_prefill leader send failed: %s\n", err.c_str());
                if (session->engine->leader->is_broken()) {
                    session->nemochonk->poisoned = true;
                    session->engine->nemochonk->poison();
                }
                return sst;
            }
            sent_rpc = true;
        }
        auto is_benign_status = [](SpuleStatus s) {
            return s == SPULE_OK || s == SPULE_ERR_CANCELLED ||
                   s == SPULE_ERR_CONTEXT_FULL || s == SPULE_ERR_INVALID_ARG;
        };
        SpuleStatus st = SPULE_OK;
        try {
            st = session->engine->nemochonk->prefill(*session->nemochonk, tokens, n_tokens, cancel, stats, err);
        } catch (...) {
            return poison_after_throw(*session, sent_rpc, "spule_prefill");
        }
        if (st != SPULE_OK && st != SPULE_ERR_CANCELLED) {
            std::fprintf(stderr, "spule_prefill failed (%s): %s\n", spule_status_str(st), err.c_str());
        }
        session->position = session->nemochonk->pos;
        if (sent_rpc && session->engine->leader) {
            if (!is_benign_status(st)) {
                session->nemochonk->poisoned = true;
                session->engine->nemochonk->poison();
                session->engine->leader->mark_broken();
                return st;
            }
            std::string rep_err;
            const SpuleStatus wst = session->engine->leader->recv_reply(rep_err);
            if (wst != st || !is_benign_status(wst)) {
                if (wst != SPULE_OK && wst != SPULE_ERR_CANCELLED) {
                    std::fprintf(stderr, "spule_prefill worker failed: %s\n", rep_err.c_str());
                }
                session->nemochonk->poisoned = true;
                session->engine->nemochonk->poison();
                session->engine->leader->mark_broken();
                return !is_benign_status(wst) ? wst : SPULE_ERR_RDMA;
            }
        }
        return st;
    } catch (const std::bad_alloc&) {
        return SPULE_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return SPULE_ERR_INTERNAL;
    }
}

SpuleStatus spule_prefill_multimodal(
    SpuleSession* session,
    const uint32_t* tokens,
    size_t n_tokens,
    const SpuleImageInput* images,
    size_t n_images,
    uint8_t* cancel,
    SpuleDecodeStats* stats) {
    try {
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
        if (n_images == 0) {
            return spule_prefill(session, tokens, n_tokens, cancel, stats);
        }
        if (!session->engine || session->engine->is_stub ||
            !session->engine->nemochonk || !session->nemochonk) {
            return SPULE_ERR_NOT_IMPLEMENTED;
        }
        std::lock_guard<std::mutex> lock(session->engine->mu);
        if (cancel_requested(cancel)) {
            return SPULE_ERR_CANCELLED;
        }
        if (session->engine->has_vision == 0u) {
            return SPULE_ERR_NOT_IMPLEMENTED;
        }
        if (session->engine->nemochonk->is_poisoned() || session->nemochonk->poisoned) {
            return SPULE_ERR_HIP;
        }
        if (session->engine->leader && session->engine->leader->is_broken()) {
            return SPULE_ERR_RDMA;
        }
        // Validate image dims, spans, [IMG]/[IMG_BREAK]/[IMG_END] layout, vocab bounds, and
        // context capacity BEFORE dispatching any TP RPC so invalid requests never hit the wire.
        std::string err;
        const SpuleStatus vst = session->engine->nemochonk->validate_prefill_multimodal(
            *session->nemochonk, tokens, n_tokens, images, n_images, err);
        if (vst != SPULE_OK) {
            std::fprintf(stderr, "spule_prefill_multimodal validation failed (%s): %s\n",
                         spule_status_str(vst), err.c_str());
            return vst;
        }
        bool sent_rpc = false;
        if (session->engine->leader) {
            const SpuleStatus rst = reserve_tp_kv(
                *session, session->engine->nemochonk->kv_rows_for_prefill(*session->nemochonk, n_tokens));
            if (rst != SPULE_OK) {
                return rst;
            }
            const SpuleStatus sst = session->engine->leader->send_prefill_multimodal(
                session->sid, tokens, n_tokens, images, n_images, err);
            if (sst != SPULE_OK) {
                std::fprintf(stderr, "spule_prefill_multimodal leader send failed: %s\n", err.c_str());
                if (session->engine->leader->is_broken()) {
                    session->nemochonk->poisoned = true;
                    session->engine->nemochonk->poison();
                }
                return sst;
            }
            sent_rpc = true;
        }
        auto is_benign_status = [](SpuleStatus s) {
            return s == SPULE_OK || s == SPULE_ERR_CANCELLED ||
                   s == SPULE_ERR_CONTEXT_FULL || s == SPULE_ERR_INVALID_ARG ||
                   s == SPULE_ERR_OUT_OF_MEMORY;
        };
        SpuleStatus st = SPULE_OK;
        try {
            st = session->engine->nemochonk->prefill_multimodal(
                *session->nemochonk, tokens, n_tokens, images, n_images, cancel, stats, err);
        } catch (...) {
            return poison_after_throw(*session, sent_rpc, "spule_prefill_multimodal");
        }
        if (st != SPULE_OK && st != SPULE_ERR_CANCELLED) {
            std::fprintf(stderr, "spule_prefill_multimodal failed (%s): %s\n",
                         spule_status_str(st), err.c_str());
        }
        session->position = session->nemochonk->pos;
        if (sent_rpc && session->engine->leader) {
            if (!is_benign_status(st)) {
                session->nemochonk->poisoned = true;
                session->engine->nemochonk->poison();
                session->engine->leader->mark_broken();
                return st;
            }
            std::string rep_err;
            const SpuleStatus wst = session->engine->leader->recv_reply(rep_err);
            if (wst != st || !is_benign_status(wst)) {
                if (wst != SPULE_OK && wst != SPULE_ERR_CANCELLED) {
                    std::fprintf(stderr, "spule_prefill_multimodal worker failed: %s\n",
                                 rep_err.c_str());
                }
                session->nemochonk->poisoned = true;
                session->engine->nemochonk->poison();
                session->engine->leader->mark_broken();
                return !is_benign_status(wst) ? wst : SPULE_ERR_RDMA;
            }
        }
        return st;
    } catch (const std::bad_alloc&) {
        return SPULE_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return SPULE_ERR_INTERNAL;
    }
}

SpuleStatus spule_decode_step(
    SpuleSession* session,
    const SpuleSamplingParams* params,
    uint32_t* out_tokens,
    uint32_t max_out,
    uint32_t* n_out,
    uint8_t* cancel,
    SpuleDecodeStats* stats) {
    try {
        if (session == nullptr || params == nullptr || out_tokens == nullptr || n_out == nullptr ||
            max_out == 0) {
            return SPULE_ERR_INVALID_ARG;
        }
        *n_out = 0;
        if (stats != nullptr) {
            std::memset(stats, 0, sizeof(*stats));
        }
        if (!valid_sampling_params(*params)) {
            return SPULE_ERR_INVALID_ARG;
        }
        if (cancel_requested(cancel)) {
            return SPULE_ERR_CANCELLED;
        }
        if (!session->engine || session->engine->is_stub ||
            !session->engine->nemochonk || !session->nemochonk) {
            return SPULE_ERR_NOT_IMPLEMENTED;
        }
        std::lock_guard<std::mutex> lock(session->engine->mu);
        if (cancel_requested(cancel)) {
            return SPULE_ERR_CANCELLED;
        }
        if (session->engine->nemochonk->is_poisoned() || session->nemochonk->poisoned) {
            return SPULE_ERR_HIP;
        }
        if (session->engine->leader && session->engine->leader->is_broken()) {
            return SPULE_ERR_RDMA;
        }
        std::string err;
        bool sent_rpc = false;
        if (session->engine->leader) {
            const SpuleStatus rst = reserve_tp_kv(
                *session, session->engine->nemochonk->kv_rows_for_decode(*session->nemochonk));
            if (rst != SPULE_OK) {
                return rst;
            }
            const SpuleStatus sst =
                session->engine->leader->send_decode_step(session->sid, *params, max_out, err);
            if (sst != SPULE_OK) {
                std::fprintf(stderr, "spule_decode_step leader send failed: %s\n", err.c_str());
                if (session->engine->leader->is_broken()) {
                    session->nemochonk->poisoned = true;
                    session->engine->nemochonk->poison();
                }
                return sst;
            }
            sent_rpc = true;
        }
        auto is_benign_status = [](SpuleStatus s) {
            return s == SPULE_OK || s == SPULE_ERR_CANCELLED ||
                   s == SPULE_ERR_CONTEXT_FULL || s == SPULE_ERR_INVALID_ARG;
        };
        SpuleStatus st = SPULE_OK;
        try {
            st = session->engine->nemochonk->decode_step(
                *session->nemochonk, *params, out_tokens, max_out, n_out, cancel, stats, err);
        } catch (...) {
            return poison_after_throw(*session, sent_rpc, "spule_decode_step");
        }
        if (st != SPULE_OK && st != SPULE_ERR_CANCELLED) {
            std::fprintf(stderr, "spule_decode_step failed (%s): %s\n", spule_status_str(st), err.c_str());
        }
        session->position = session->nemochonk->pos;
        if (sent_rpc && session->engine->leader) {
            if (!is_benign_status(st)) {
                session->nemochonk->poisoned = true;
                session->engine->nemochonk->poison();
                session->engine->leader->mark_broken();
                return st;
            }
            std::string rep_err;
            const SpuleStatus wst = session->engine->leader->recv_reply(rep_err);
            if (wst != st || !is_benign_status(wst)) {
                if (wst != SPULE_OK && wst != SPULE_ERR_CANCELLED) {
                    std::fprintf(stderr, "spule_decode_step worker failed: %s\n", rep_err.c_str());
                }
                session->nemochonk->poisoned = true;
                session->engine->nemochonk->poison();
                session->engine->leader->mark_broken();
                return !is_benign_status(wst) ? wst : SPULE_ERR_RDMA;
            }
        }
        return st;
    } catch (const std::bad_alloc&) {
        return SPULE_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return SPULE_ERR_INTERNAL;
    }
}

}  // extern "C"
