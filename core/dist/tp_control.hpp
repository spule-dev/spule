// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_DIST_TP_CONTROL_HPP
#define SPULE_DIST_TP_CONTROL_HPP

#include <cstddef>
#include <cstdint>
#include <string>

#include "models/nemochonk_model.hpp"
#include "spule_api.h"

namespace spule::dist {

// Computes a deterministic 64-bit fingerprint covering model geometry, quantization metadata,
// engine configuration, and collective-affecting runtime knobs so Rank 0 and Rank 1 fail fast
// during RDMA handshake if launched with mismatched settings.
uint64_t compute_tp_model_fingerprint(
    const SpuleEngineConfig& cfg,
    const loader::HfModelConfig& mcfg) noexcept;

// Rank-0 leader RPC client over the open RDMA bootstrap TCP socket.
// Caller holds the engine mutex around all calls; methods are not thread-safe.
class TpControlLeader {
public:
    explicit TpControlLeader(int fd, uint32_t rdma_timeout_ms = 10000u) noexcept;
    ~TpControlLeader() = default;

    TpControlLeader(const TpControlLeader&) = delete;
    TpControlLeader& operator=(const TpControlLeader&) = delete;

    [[nodiscard]] bool is_broken() const noexcept { return broken_ || fd_ < 0; }
    void mark_broken() noexcept;

    // Post-load TCP ready handshake (generous 300s timeout for asymmetric cold/warm NVMe loads).
    // Must be called by both Rank 0 and Rank 1 after engine->load() before RDMA barrier().
    SpuleStatus exchange_load_ready(bool local_ok, std::string& err);

    // Synchronous lifecycle RPCs (send + wait for Rank-1 ControlReply).
    SpuleStatus create_session(uint64_t sid, std::string& err);
    SpuleStatus fork_session(uint64_t src_sid, uint64_t dst_sid, std::string& err);
    SpuleStatus arm_prefix_forks(uint64_t src_sid,
                                 const uint32_t* at,
                                 const uint64_t* dst_sids,
                                 size_t n,
                                 std::string& err);
    SpuleStatus reset_session(uint64_t sid, std::string& err);
    // Grows the worker's KV caches for the session to at least `rows` (an OOM changes nothing).
    SpuleStatus reserve_session(uint64_t sid, uint32_t rows, std::string& err);
    SpuleStatus destroy_session(uint64_t sid, std::string& err);
    void send_close() noexcept;

    // Split-phase compute RPCs: Rank 0 sends the command BEFORE launching local GPU work
    // so both ranks enter RDMA collectives concurrently, then awaits Rank-1 reply afterward.
    SpuleStatus send_prefill(uint64_t sid, const uint32_t* tokens, size_t n_tokens, std::string& err);
    SpuleStatus send_prefill_multimodal(uint64_t sid,
                                        const uint32_t* tokens,
                                        size_t n_tokens,
                                        const SpuleImageInput* images,
                                        size_t n_images,
                                        std::string& err);
    SpuleStatus send_decode_step(uint64_t sid,
                                 const SpuleSamplingParams& params,
                                 uint32_t max_out,
                                 std::string& err);
    SpuleStatus recv_reply(std::string& err);

    // Snapshot RPCs, split phase like the compute ops: send, do the local part, recv_reply().
    // SaveSession: the worker captures its shard of the session under the same key and nonce.
    SpuleStatus send_save_session(uint64_t sid, const uint8_t* key, uint64_t nonce, std::string& err);
    // LoadSession: the worker loads its file, which must carry rank 0's nonce, positions and flags.
    SpuleStatus send_load_session(uint64_t sid,
                                  const uint8_t* key,
                                  const models::NemoChonkEngine::SnapshotInfo& rank0,
                                  std::string& err);
    // PruneSnapshots: the worker deletes its snapshot files whose key is not in keys[0..n).
    SpuleStatus send_prune_snapshots(const uint8_t* keys, size_t n, std::string& err);

private:
    void apply_rpc_timeouts() noexcept;

    int fd_ = -1;
    uint32_t rpc_timeout_sec_ = 30u;
    bool timeout_overridden_ = false;
    bool broken_ = false;
};

// Rank-1 companion to TpControlLeader::exchange_load_ready().
SpuleStatus tp_worker_exchange_load_ready(
    int control_fd,
    bool local_ok,
    std::string& err);

// Rank-1 worker event loop over the open RDMA bootstrap TCP socket.
// Blocks waiting for commands from Rank 0, executes them on `engine`, and exits
// cleanly with SPULE_OK when Rank 0 sends ControlOp::Close.
SpuleStatus run_tp_worker_loop(
    models::NemoChonkEngine& engine,
    int control_fd,
    std::string& err);

}  // namespace spule::dist

#endif  // SPULE_DIST_TP_CONTROL_HPP
