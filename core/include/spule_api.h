/*
 * Copyright 2026 spule-dev
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef SPULE_API_H
#define SPULE_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SPULE_API_VERSION_MAJOR 0u
#define SPULE_API_VERSION_MINOR 6u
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
    SPULE_ERR_INTERNAL = -10,
    SPULE_ERR_NOT_FOUND = -11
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
    /* Directory for session snapshots (spule_session_save); NULL or "" turns them off. With
     * TP every rank keeps its own directory on its own machine. Created if missing (0700, the
     * files 0600: they hold conversations) and locked: a directory another process holds
     * fails spule_open with SPULE_ERR_IO. */
    const char* disk_cache_dir;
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
 *
 * A sampled token depends on the random state, its position in the sequence and the model's
 * output there. The same seed gives the same tokens with and without MTP drafts, unless rounding
 * (which differs a little with the number of verified drafts) decides between two tokens. With two
 * nodes that happens in long texts, because they exchange 16-bit values (SPULE_RDMA_FP32=1 on both
 * nodes: 32-bit). None of this holds with the environment variable SPULE_COUPLED_SAMPLING=0.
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
 * Prefix snapshots taken inside one prefill instead of splitting the prefill there.
 * out[i] receives a new session that, once the NEXT spule_prefill / spule_prefill_multimodal
 * of `session` succeeds, holds the state after the first at[i] tokens that call passes (as if
 * that prefill had stopped there, pending logits included). at: 1..4 strictly ascending
 * positions, each below that call's token count. Until then, and for good if that prefill
 * fails or does not reach them, the new sessions are unusable (spule_session_ready 0):
 * destroy them. SPULE_ERR_NOT_IMPLEMENTED: the model cannot (no MTP layer); split instead.
 */
SpuleStatus spule_session_arm_prefix_forks(
    SpuleEngine* engine,
    SpuleSession* session,
    const uint32_t* at,
    size_t n_at,
    SpuleSession** out);
/* 1 if the session can be used (not poisoned, not an unfinished prefix fork), else 0. */
int spule_session_ready(const SpuleSession* session);

/*
 * Device memory in bytes, on this rank (the other TP rank needs the same): what a session's
 * buffers occupy now, and what a fork at a position of n_tokens would. A grown session holds
 * more than its fork, since growing at least doubles the KV caches. 0 for the stub engine and
 * for NULL.
 */
uint64_t spule_session_bytes(const SpuleSession* session);
uint64_t spule_state_bytes(const SpuleEngine* engine, size_t n_tokens);
/*
 * Memory in use beside the sessions, on this rank. spule_release_unused frees the buffers of
 * destroyed sessions that are parked for the next one (create and fork then allocate anew).
 * spule_snapshot_pending_bytes: host copies of saved states whose files are still being
 * written; they free themselves. spule_snapshot_room_bytes: how much more may wait to be
 * written now (0 without a disk cache).
 */
void spule_release_unused(SpuleEngine* engine);
uint64_t spule_snapshot_pending_bytes(const SpuleEngine* engine);
uint64_t spule_snapshot_room_bytes(const SpuleEngine* engine);

/*
 * Session snapshots on disk (the second tier of a prefix cache).
 *
 * A snapshot is the complete state of a session (its history 0..pos with the recurrent and
 * attention state, a pending token or pending logits, the random state) in one file per rank:
 * "<key in lower-case hex>.spule" in that rank's SpuleEngineConfig.disk_cache_dir. The key is
 * the caller's (a hash of the history, say). The caller's `meta` bytes (its description of
 * the history) are stored in rank 0's file and must match on load. A file carries the model
 * and layout fingerprint of the rank that wrote it (including the identity of the program's
 * file) and a CRC-32C; a file of another model, build, rank count or a damaged one never
 * loads.
 *
 * spule_session_save captures the session now and writes the files in the background
 * (temporary file, then rename, so a reader never sees half a file); the session is unchanged
 * and may be used or destroyed right away. *file_bytes (optional) receives the size of rank
 * 0's file. SPULE_ERR_OUT_OF_MEMORY if a rank's queue of pending writes is full,
 * SPULE_ERR_NOT_IMPLEMENTED if a rank has no disk_cache_dir. A save that fails on any rank never
 * loads (a part another rank wrote stays until the next prune), and a write that fails later
 * (a full disk, say) leaves no file: the snapshot then reads as missing.
 *
 * spule_session_load_into replaces the session's state with the snapshot's. Argument errors
 * (SPULE_ERR_INVALID_ARG before any work) and SPULE_ERR_NOT_IMPLEMENTED leave the session as
 * it was; after any other failure but SPULE_ERR_HIP, SPULE_ERR_RDMA or SPULE_ERR_INTERNAL the
 * session is empty (as after spule_session_reset) on every rank, so the caller can prefill
 * into it. SPULE_ERR_NOT_FOUND: the snapshot is missing, damaged or does not fit on some rank,
 * or its meta differs (it wins over SPULE_ERR_OUT_OF_MEMORY on another rank). SPULE_ERR_IO: a
 * file exists but could not be opened (a passing error).
 *
 * spule_snapshot_meta reads rank 0's file header (without checking the payload's CRC, which
 * load does) and copies its meta into `meta` (capacity meta_cap). *meta_len receives the meta
 * size; if it exceeds meta_cap nothing is copied and SPULE_ERR_INVALID_ARG is returned.
 * *file_bytes (optional) receives the file size. SPULE_ERR_NOT_FOUND as for load.
 *
 * spule_snapshot_prune deletes on every rank each snapshot file whose key is not among
 * keep_keys (n_keep keys of SPULE_SNAPSHOT_KEY_BYTES bytes) and every leftover temporary file,
 * without waiting for pending writes: a pending write of a key not kept is dropped. Other
 * files in the directories stay. spule_close finishes pending writes.
 */
#define SPULE_SNAPSHOT_KEY_BYTES 32u

SpuleStatus spule_session_save(
    const SpuleSession* session,
    const uint8_t* key,
    const void* meta,
    size_t meta_len,
    uint64_t* file_bytes);

SpuleStatus spule_session_load_into(
    SpuleSession* session,
    const uint8_t* key,
    const void* meta,
    size_t meta_len);

SpuleStatus spule_snapshot_meta(
    SpuleEngine* engine,
    const uint8_t* key,
    void* meta,
    size_t meta_cap,
    size_t* meta_len,
    uint64_t* file_bytes);

SpuleStatus spule_snapshot_prune(
    SpuleEngine* engine,
    const uint8_t* keep_keys,
    size_t n_keep);

/*
 * Makes room in the session's KV caches (on every rank) for n_tokens more prompt tokens
 * after its position and pending token, in one step: a prompt prefilled in several calls
 * then does not grow them call by call (each growth at least doubles them and copies every
 * row). Optional: prefill and decode grow the caches as they need. Rows past the context
 * limit are not reserved (the prefill reports SPULE_ERR_CONTEXT_FULL). SPULE_ERR_OUT_OF_MEMORY
 * leaves the session as it was. The stub engine has nothing to reserve (SPULE_OK).
 */
SpuleStatus spule_session_reserve(SpuleSession* session, size_t n_tokens);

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
