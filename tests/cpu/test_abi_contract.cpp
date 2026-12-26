// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "spule_api.h"

#define SPULE_CHECK(expr)                                                                  \
    do {                                                                                   \
        if (!(expr)) {                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);          \
            return 1;                                                                      \
        }                                                                                  \
    } while (0)

int main() {
    SPULE_CHECK(spule_api_version() == SPULE_API_VERSION);
    SPULE_CHECK(std::strcmp(spule_status_str(SPULE_OK), "ok") == 0);
    SPULE_CHECK(std::strcmp(spule_status_str(SPULE_ERR_CANCELLED), "cancelled") == 0);
    SPULE_CHECK(std::strcmp(spule_status_str(SPULE_ERR_NOT_FOUND), "not found") == 0);

    // Invalid arg validation
    SPULE_CHECK(spule_probe_device(nullptr) == SPULE_ERR_INVALID_ARG);
    SPULE_CHECK(spule_hip_selftest(nullptr) == SPULE_ERR_INVALID_ARG);

    SpuleEngine* engine = nullptr;
    SPULE_CHECK(spule_open(nullptr, &engine) == SPULE_ERR_INVALID_ARG);

    SpuleEngineConfig cfg{};
    spule_engine_config_init(&cfg);
    SPULE_CHECK(cfg.struct_size == sizeof(SpuleEngineConfig));
    SPULE_CHECK(cfg.api_version == SPULE_API_VERSION);
    SPULE_CHECK(cfg.disk_cache_dir == nullptr);
    SPULE_CHECK(spule_open(&cfg, nullptr) == SPULE_ERR_INVALID_ARG);

    // Empty model path rejected
    SPULE_CHECK(spule_open(&cfg, &engine) == SPULE_ERR_INVALID_ARG);

    // Bad struct_size rejected
    cfg.model_path = "stub://m0";
    cfg.struct_size -= 4;
    SPULE_CHECK(spule_open(&cfg, &engine) == SPULE_ERR_INVALID_ARG);
    cfg.struct_size = static_cast<uint32_t>(sizeof(SpuleEngineConfig));

    // Bad api_version major or exact minor mismatch rejected
    cfg.api_version = (1u << 16);
    SPULE_CHECK(spule_open(&cfg, &engine) == SPULE_ERR_INVALID_ARG);
    cfg.api_version = 0u;
    SPULE_CHECK(spule_open(&cfg, &engine) == SPULE_ERR_INVALID_ARG);
    cfg.api_version = SPULE_API_VERSION;

    // Non-zero reserved fields rejected
    cfg.reserved_flags = 1u;
    SPULE_CHECK(spule_open(&cfg, &engine) == SPULE_ERR_INVALID_ARG);
    cfg.reserved_flags = 0u;
    cfg.reserved[0] = 1u;
    SPULE_CHECK(spule_open(&cfg, &engine) == SPULE_ERR_INVALID_ARG);
    cfg.reserved[0] = 0u;

    // Bad world_size / rank rejected
    cfg.world_size = 0;
    SPULE_CHECK(spule_open(&cfg, &engine) == SPULE_ERR_INVALID_ARG);
    cfg.world_size = 3;
    SPULE_CHECK(spule_open(&cfg, &engine) == SPULE_ERR_INVALID_ARG);
    cfg.world_size = 2;
    cfg.rank = 2;
    SPULE_CHECK(spule_open(&cfg, &engine) == SPULE_ERR_INVALID_ARG);

    // stub://m0 does not support world_size=2; non-stub world_size=2 requires rdma_peer
    cfg.rank = 0;
    SPULE_CHECK(spule_open(&cfg, &engine) == SPULE_ERR_NOT_IMPLEMENTED);
    cfg.model_path = "/nonexistent/model";
    SPULE_CHECK(spule_open(&cfg, &engine) == SPULE_ERR_INVALID_ARG);
    cfg.rank = 1;
    cfg.rdma_peer = ":29500";
    SPULE_CHECK(spule_open(&cfg, &engine) == SPULE_ERR_INVALID_ARG);
    // spule_run_worker negative & ABI contract validation
    SPULE_CHECK(spule_run_worker(nullptr) == SPULE_ERR_INVALID_ARG);
    {
        SpuleEngineConfig wcfg{};
        spule_engine_config_init(&wcfg);
        wcfg.model_path = "/nonexistent/model";
        wcfg.world_size = 2;
        wcfg.rank = 1;
        wcfg.rdma_peer = ":29500";

        wcfg.struct_size = 4;
        SPULE_CHECK(spule_run_worker(&wcfg) == SPULE_ERR_INVALID_ARG);
        wcfg.struct_size = static_cast<uint32_t>(sizeof(SpuleEngineConfig));

        wcfg.api_version = (1u << 16);
        SPULE_CHECK(spule_run_worker(&wcfg) == SPULE_ERR_INVALID_ARG);
        wcfg.api_version = SPULE_API_VERSION;

        wcfg.reserved_flags = 1u;
        SPULE_CHECK(spule_run_worker(&wcfg) == SPULE_ERR_INVALID_ARG);
        wcfg.reserved_flags = 0u;
        wcfg.reserved[0] = 1u;
        SPULE_CHECK(spule_run_worker(&wcfg) == SPULE_ERR_INVALID_ARG);
        wcfg.reserved[0] = 0u;

        wcfg.world_size = 1;
        SPULE_CHECK(spule_run_worker(&wcfg) == SPULE_ERR_INVALID_ARG);
        wcfg.world_size = 2;
        wcfg.rank = 0;
        SPULE_CHECK(spule_run_worker(&wcfg) == SPULE_ERR_INVALID_ARG);
        wcfg.rank = 1;
        wcfg.rdma_peer = nullptr;
        SPULE_CHECK(spule_run_worker(&wcfg) == SPULE_ERR_INVALID_ARG);
        wcfg.rdma_peer = "";
        SPULE_CHECK(spule_run_worker(&wcfg) == SPULE_ERR_INVALID_ARG);
        wcfg.rdma_peer = ":29500";
        wcfg.rdma_rails = 3u;
        SPULE_CHECK(spule_run_worker(&wcfg) == SPULE_ERR_INVALID_ARG);
        wcfg.rdma_rails = 0u;

        wcfg.model_path = "stub://m0";
        SPULE_CHECK(spule_run_worker(&wcfg) == SPULE_ERR_NOT_IMPLEMENTED);
        wcfg.model_path = "/nonexistent/model";
        SPULE_CHECK(spule_run_worker(&wcfg) == SPULE_ERR_IO);
    }
    cfg.rank = 0;
    cfg.rdma_peer = nullptr;

    // Invalid rdma_rails values
    cfg.world_size = 1;
    cfg.rdma_rails = 1u;
    cfg.model_path = "stub://m0";
    SPULE_CHECK(spule_open(&cfg, &engine) == SPULE_ERR_INVALID_ARG);
    cfg.world_size = 2;
    cfg.rdma_peer = "node2:29500";
    cfg.rdma_rails = 3u;
    SPULE_CHECK(spule_open(&cfg, &engine) == SPULE_ERR_INVALID_ARG);
    cfg.rdma_rails = 0u;
    cfg.rdma_peer = nullptr;

    // Non-existent model path returns I/O error
    cfg.world_size = 1;
    cfg.model_path = "/nonexistent/model";
    SPULE_CHECK(spule_open(&cfg, &engine) == SPULE_ERR_IO);

    // Valid stub://m0 lifecycle
    cfg.model_path = "stub://m0";
    cfg.max_context = 8192;
    SPULE_CHECK(spule_open(&cfg, &engine) == SPULE_OK);
    SPULE_CHECK(engine != nullptr);

    SpuleEngineInfo info{};
    SPULE_CHECK(spule_info(engine, &info) == SPULE_OK);
    SPULE_CHECK(info.struct_size == sizeof(SpuleEngineInfo));
    SPULE_CHECK(info.api_version == SPULE_API_VERSION);
    SPULE_CHECK(std::strcmp(info.model_name, "spule-m0-stub") == 0);
    SPULE_CHECK(std::strcmp(info.model_type, "stub") == 0);
    SPULE_CHECK(info.vocab_size == 262144u);
    SPULE_CHECK(info.max_context == 8192u);
    SPULE_CHECK(info.world_size == 1u);
    SPULE_CHECK(info.rank == 0u);

    SpuleSession* s1 = nullptr;
    SpuleSession* s2 = nullptr;
    SPULE_CHECK(spule_session_create(engine, &s1) == SPULE_OK);
    SPULE_CHECK(s1 != nullptr);
    SPULE_CHECK(spule_session_fork(engine, s1, &s2) == SPULE_OK);
    SPULE_CHECK(s2 != nullptr);
    SPULE_CHECK(spule_session_reset(s2) == SPULE_OK);
    // The stub has no KV caches to reserve.
    SPULE_CHECK(spule_session_bytes(nullptr) == 0u);
    SPULE_CHECK(spule_session_bytes(s1) == 0u);
    SPULE_CHECK(spule_state_bytes(nullptr, 16) == 0u);
    SPULE_CHECK(spule_snapshot_pending_bytes(nullptr) == 0u);
    SPULE_CHECK(spule_snapshot_room_bytes(nullptr) == 0u);
    spule_release_unused(nullptr);
    SPULE_CHECK(spule_session_reserve(nullptr, 16) == SPULE_ERR_INVALID_ARG);
    SPULE_CHECK(spule_session_reserve(s1, 1u << 20) == SPULE_OK);

    // Prefill cancel check and NOT_IMPLEMENTED
    const uint32_t tokens[2] = {1, 2};
    SpuleDecodeStats stats{};
    uint8_t cancel = 1;
    SPULE_CHECK(spule_prefill(s1, tokens, 2, &cancel, &stats) == SPULE_ERR_CANCELLED);
    cancel = 0;
    SPULE_CHECK(spule_prefill(s1, tokens, 2, &cancel, &stats) == SPULE_ERR_NOT_IMPLEMENTED);
    SPULE_CHECK(spule_prefill(s1, nullptr, 2, &cancel, &stats) == SPULE_ERR_INVALID_ARG);

    // Multimodal prefill validation and cancel
    const SpuleImageInput img = {nullptr, 14, 14, 0};
    cancel = 1;
    SPULE_CHECK(spule_prefill_multimodal(s1, tokens, 2, &img, 1, &cancel, &stats) == SPULE_ERR_CANCELLED);
    cancel = 0;
    SPULE_CHECK(spule_prefill_multimodal(s1, tokens, 2, &img, 1, &cancel, &stats) == SPULE_ERR_NOT_IMPLEMENTED);
    SPULE_CHECK(spule_prefill_multimodal(s1, tokens, 2, nullptr, 1, &cancel, &stats) == SPULE_ERR_INVALID_ARG);

    // Decode validation, cancel check, and NOT_IMPLEMENTED
    SpuleSamplingParams params{};
    spule_sampling_params_init(&params);
    SPULE_CHECK(params.temperature == 0.0f);
    SPULE_CHECK(params.top_p == 1.0f);
    uint32_t out_tokens[4] = {};
    uint32_t n_out = 99;
    cancel = 1;
    SPULE_CHECK(spule_decode_step(s1, &params, out_tokens, 4, &n_out, &cancel, &stats) == SPULE_ERR_CANCELLED);
    SPULE_CHECK(n_out == 0);
    cancel = 0;
    SPULE_CHECK(spule_decode_step(s1, &params, out_tokens, 4, &n_out, &cancel, &stats) == SPULE_ERR_NOT_IMPLEMENTED);
    SPULE_CHECK(spule_decode_step(s1, &params, out_tokens, 0, &n_out, &cancel, &stats) == SPULE_ERR_INVALID_ARG);

    // Invalid SpuleSamplingParams rejected
    {
        SpuleSamplingParams bad{};
        spule_sampling_params_init(&bad);
        bad.repeat_penalty = 0.0f;
        SPULE_CHECK(spule_decode_step(s1, &bad, out_tokens, 4, &n_out, &cancel, &stats) == SPULE_ERR_INVALID_ARG);
        bad.repeat_penalty = -1.0f;
        SPULE_CHECK(spule_decode_step(s1, &bad, out_tokens, 4, &n_out, &cancel, &stats) == SPULE_ERR_INVALID_ARG);

        spule_sampling_params_init(&bad);
        bad.temperature = NAN;
        SPULE_CHECK(spule_decode_step(s1, &bad, out_tokens, 4, &n_out, &cancel, &stats) == SPULE_ERR_INVALID_ARG);
        bad.temperature = -0.1f;
        SPULE_CHECK(spule_decode_step(s1, &bad, out_tokens, 4, &n_out, &cancel, &stats) == SPULE_ERR_INVALID_ARG);

        spule_sampling_params_init(&bad);
        bad.top_p = 1.5f;
        SPULE_CHECK(spule_decode_step(s1, &bad, out_tokens, 4, &n_out, &cancel, &stats) == SPULE_ERR_INVALID_ARG);

        spule_sampling_params_init(&bad);
        bad.min_p = -0.1f;
        SPULE_CHECK(spule_decode_step(s1, &bad, out_tokens, 4, &n_out, &cancel, &stats) == SPULE_ERR_INVALID_ARG);
    }

    // Snapshots: argument checks, and the stub engine has no disk cache.
    {
        uint8_t key[SPULE_SNAPSHOT_KEY_BYTES] = {1u};
        uint8_t meta[8] = {};
        size_t meta_len = 7u;
        uint64_t file_bytes = 9u;
        SPULE_CHECK(spule_session_save(nullptr, key, nullptr, 0u, &file_bytes) == SPULE_ERR_INVALID_ARG);
        SPULE_CHECK(file_bytes == 0u);
        SPULE_CHECK(spule_session_save(s1, nullptr, nullptr, 0u, nullptr) == SPULE_ERR_INVALID_ARG);
        SPULE_CHECK(spule_session_save(s1, key, nullptr, 4u, nullptr) == SPULE_ERR_INVALID_ARG);
        SPULE_CHECK(spule_session_save(s1, key, meta, sizeof(meta), &file_bytes) == SPULE_ERR_NOT_IMPLEMENTED);
        SPULE_CHECK(spule_session_load_into(nullptr, key, nullptr, 0u) == SPULE_ERR_INVALID_ARG);
        SPULE_CHECK(spule_session_load_into(s1, nullptr, nullptr, 0u) == SPULE_ERR_INVALID_ARG);
        SPULE_CHECK(spule_session_load_into(s1, key, nullptr, 1u) == SPULE_ERR_INVALID_ARG);
        SPULE_CHECK(spule_session_load_into(s1, key, meta, sizeof(meta)) == SPULE_ERR_NOT_IMPLEMENTED);
        SPULE_CHECK(spule_snapshot_meta(engine, key, meta, sizeof(meta), nullptr, nullptr) == SPULE_ERR_INVALID_ARG);
        SPULE_CHECK(spule_snapshot_meta(engine, key, nullptr, 4u, &meta_len, nullptr) == SPULE_ERR_INVALID_ARG);
        SPULE_CHECK(meta_len == 0u);
        SPULE_CHECK(spule_snapshot_meta(nullptr, key, meta, sizeof(meta), &meta_len, nullptr) == SPULE_ERR_INVALID_ARG);
        SPULE_CHECK(spule_snapshot_meta(engine, key, meta, sizeof(meta), &meta_len, &file_bytes) ==
                    SPULE_ERR_NOT_IMPLEMENTED);
        SPULE_CHECK(spule_snapshot_prune(nullptr, nullptr, 0u) == SPULE_ERR_INVALID_ARG);
        SPULE_CHECK(spule_snapshot_prune(engine, nullptr, 1u) == SPULE_ERR_INVALID_ARG);
        SPULE_CHECK(spule_snapshot_prune(engine, nullptr, 0u) == SPULE_ERR_NOT_IMPLEMENTED);
    }

    spule_session_destroy(s2);
    spule_session_destroy(s1);
    spule_session_destroy(nullptr);
    spule_close(engine);
    spule_close(nullptr);

    std::printf("test_abi_contract: PASS\n");
    return 0;
}
