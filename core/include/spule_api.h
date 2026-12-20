/*
 * Copyright 2026 spule-dev
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */

#ifndef SPULE_API_H
#define SPULE_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SPULE_API_VERSION_MAJOR 0u
#define SPULE_API_VERSION_MINOR 2u
#define SPULE_API_VERSION_PATCH 0u
#define SPULE_API_VERSION \
    (((SPULE_API_VERSION_MAJOR) << 16) | ((SPULE_API_VERSION_MINOR) << 8) | (SPULE_API_VERSION_PATCH))

#define SPULE_HIP_SELFTEST_MAGIC 0x5350554Cu /* "SPUL" */

typedef enum SpuleStatus {
    SPULE_OK = 0,
    SPULE_ERR_INVALID_ARG = -1,
    SPULE_ERR_IO = -2,
    SPULE_ERR_UNSUPPORTED_MODEL = -3,
    SPULE_ERR_OUT_OF_MEMORY = -4,
    SPULE_ERR_HIP = -5,
    SPULE_ERR_RDMA = -6,
    SPULE_ERR_CANCELLED = -7,
    SPULE_ERR_CONTEXT_FULL = -8,
    SPULE_ERR_NOT_IMPLEMENTED = -9,
    SPULE_ERR_INTERNAL = -10
} SpuleStatus;

typedef struct SpuleEngine SpuleEngine;
typedef struct SpuleSession SpuleSession;

typedef struct SpuleDeviceInfo {
    uint32_t device_count;
    int32_t active_device;
    char device_name[128];
    char gcn_arch_name[64];
    uint64_t total_memory_bytes;
    uint64_t free_memory_bytes;
    uint32_t compute_units;
    uint32_t warp_size;
    uint8_t has_hip;
    uint8_t has_rdma;
    uint8_t reserved[6];
} SpuleDeviceInfo;

typedef struct SpuleEngineConfig {
    uint32_t struct_size;
    uint32_t api_version;
    const char* model_path;
    uint32_t max_context;
    uint32_t rank;
    uint32_t world_size;
    const char* rdma_peer;
    uint32_t rdma_rails;
    uint8_t kv_fp8;
    uint8_t enable_mtp;
    uint8_t enable_vision;
    uint8_t reserved_flags;
    uint32_t mtp_drafts;
    uint32_t reserved[4];
} SpuleEngineConfig;

typedef struct SpuleEngineInfo {
    uint32_t struct_size;
    uint32_t api_version;
    char model_name[128];
    char model_type[64];
    uint32_t vocab_size;
    uint32_t max_context;
    uint32_t rank;
    uint32_t world_size;
    uint64_t weight_bytes;
    uint64_t pool_bytes;
    uint8_t has_mtp;
    uint8_t has_vision;
    uint8_t kv_fp8;
    uint8_t has_rdma;
    uint32_t reserved[4];
} SpuleEngineInfo;

/*
 * SpuleSamplingParams.flags:
 * SPULE_SAMPLING_FLAG_RESEED seeds the session's random state from `seed` (if non-zero) at the
 * start of this decode step, even if the session sampled before (also in a fork). Without it,
 * only the first non-zero seed a session sees counts. A caller that reuses session states
 * across requests sets it on the first decode step of each request.
 */
#define SPULE_SAMPLING_FLAG_RESEED 0x1u
#define SPULE_SAMPLING_FLAGS_ALL (SPULE_SAMPLING_FLAG_RESEED)

/*
 * SpuleSamplingParams.stop_tokens: tokens that end a generation (EOS). A decode step returns
 * nothing after one: a speculative step stops drafting and accepting drafts there, so the stop
 * token is the step's last token and, like every step's last token, still pending (not yet in
 * the session's cache). Saved session states then end exactly at the stop token.
 */
#define SPULE_MAX_STOP_TOKENS 6u

typedef struct SpuleSamplingParams {
    float temperature;
    float top_p;
    uint32_t top_k;
    float min_p;
    float repeat_penalty;
    uint32_t repeat_last_n;
    uint64_t seed;
    uint32_t flags;         /* SPULE_SAMPLING_FLAG_* */
    uint32_t n_stop_tokens; /* entries used in stop_tokens, at most SPULE_MAX_STOP_TOKENS */
    uint32_t stop_tokens[SPULE_MAX_STOP_TOKENS];
} SpuleSamplingParams;

typedef struct SpuleDecodeStats {
    double prefill_ms;
    double decode_ms;
    uint32_t cached_tokens;
    uint32_t mtp_drafts_proposed;
    uint32_t mtp_drafts_accepted;
    uint32_t reserved[3];
} SpuleDecodeStats;

typedef struct SpuleImageInput {
    const uint8_t* rgb_bytes;
    uint32_t width;
    uint32_t height;
    uint32_t token_offset;
} SpuleImageInput;

/* Version and diagnostics */
uint32_t spule_api_version(void);
const char* spule_status_str(SpuleStatus status);
SpuleStatus spule_probe_device(SpuleDeviceInfo* out);
SpuleStatus spule_hip_selftest(uint32_t* out_magic);

/* Struct default initializers */
void spule_engine_config_init(SpuleEngineConfig* cfg);
void spule_sampling_params_init(SpuleSamplingParams* params);

/* Engine lifecycle */
SpuleStatus spule_open(const SpuleEngineConfig* cfg, SpuleEngine** out);
SpuleStatus spule_info(const SpuleEngine* engine, SpuleEngineInfo* out);
void spule_close(SpuleEngine* engine);

/*
 * Rank-1 TP=2 worker entry point.
 * Connects to the Rank-0 leader via RDMA bootstrap, loads the Rank-1 model shard,
 * and serves session/prefill/decode RPCs until the leader calls spule_close().
 */
SpuleStatus spule_run_worker(const SpuleEngineConfig* cfg);

/* Session lifecycle */
SpuleStatus spule_session_create(SpuleEngine* engine, SpuleSession** out);
SpuleStatus spule_session_fork(SpuleEngine* engine, const SpuleSession* src, SpuleSession** out);
SpuleStatus spule_session_reset(SpuleSession* session);
void spule_session_destroy(SpuleSession* session);

/*
 * Token-level execution.
 * `cancel` is optional (may be NULL). When non-NULL, it points to a single byte
 * accessed with relaxed atomic semantics (0 = running, non-zero = cancel requested).
 *
 * SPULE_ERR_OUT_OF_MEMORY, SPULE_ERR_CONTEXT_FULL and SPULE_ERR_INVALID_ARG leave the
 * session as it was: after SPULE_ERR_OUT_OF_MEMORY the caller may free memory (destroy
 * other sessions, say) and retry the same call. After SPULE_ERR_INTERNAL, SPULE_ERR_HIP
 * or SPULE_ERR_RDMA the session may be poisoned and must be reset or destroyed.
 */
SpuleStatus spule_prefill(
    SpuleSession* session,
    const uint32_t* tokens,
    size_t n_tokens,
    uint8_t* cancel,
    SpuleDecodeStats* stats);

SpuleStatus spule_prefill_multimodal(
    SpuleSession* session,
    const uint32_t* tokens,
    size_t n_tokens,
    const SpuleImageInput* images,
    size_t n_images,
    uint8_t* cancel,
    SpuleDecodeStats* stats);

SpuleStatus spule_decode_step(
    SpuleSession* session,
    const SpuleSamplingParams* params,
    uint32_t* out_tokens,
    uint32_t max_out,
    uint32_t* n_out,
    uint8_t* cancel,
    SpuleDecodeStats* stats);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SPULE_API_H */
