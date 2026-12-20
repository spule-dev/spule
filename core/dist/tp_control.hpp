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

// Computes a deterministic 64-bit fingerprint covering model geometry and runtime
// engine configuration so Rank 0 and Rank 1 fail fast during RDMA handshake if
// launched with mismatched model directories, max_context, kv_fp8, or MTP flags.
uint64_t compute_tp_model_fingerprint(
    const SpuleEngineConfig& cfg,
    const loader::HfModelConfig& mcfg) noexcept;

// Rank-0 leader RPC client over the open RDMA bootstrap TCP socket.
// Caller holds the engine mutex around all calls; methods are not thread-safe.
class TpControlLeader {
public:
    explicit TpControlLeader(int fd) noexcept;
    ~TpControlLeader() = default;

    TpControlLeader(const TpControlLeader&) = delete;
    TpControlLeader& operator=(const TpControlLeader&) = delete;

    // Synchronous lifecycle RPCs (send + wait for Rank-1 ControlReply).
    SpuleStatus create_session(uint64_t sid, std::string& err);
    SpuleStatus fork_session(uint64_t src_sid, uint64_t dst_sid, std::string& err);
    SpuleStatus reset_session(uint64_t sid, std::string& err);
    SpuleStatus destroy_session(uint64_t sid, std::string& err);
    void send_close() noexcept;

    // Split-phase compute RPCs: Rank 0 sends the command BEFORE launching local GPU work
    // so both ranks enter RDMA collectives concurrently, then awaits Rank-1 reply afterward.
    SpuleStatus send_prefill(uint64_t sid, const uint32_t* tokens, size_t n_tokens, std::string& err);
    SpuleStatus send_decode_step(uint64_t sid,
                                 const SpuleSamplingParams& params,
                                 uint32_t max_out,
                                 std::string& err);
    SpuleStatus recv_reply(std::string& err);

private:
    int fd_ = -1;
};

// Rank-1 worker event loop over the open RDMA bootstrap TCP socket.
// Blocks waiting for commands from Rank 0, executes them on `engine`, and exits
// cleanly with SPULE_OK when Rank 0 sends ControlOp::Close.
SpuleStatus run_tp_worker_loop(
    models::NemoChonkEngine& engine,
    int control_fd,
    std::string& err);

}  // namespace spule::dist

#endif  // SPULE_DIST_TP_CONTROL_HPP
