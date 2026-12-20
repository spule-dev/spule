// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_DIST_RDMA_COMM_HPP
#define SPULE_DIST_RDMA_COMM_HPP

#include <cstdint>
#include <memory>
#include <string>

#include "dist/comm.hpp"

namespace spule::dist {

struct RdmaCommConfig {
    uint32_t rank = 0;            // 0 (connect/leader) or 1 (listen/worker)
    uint32_t world_size = 2;      // must be 2
    std::string peer;             // rank 0: "host:port", rank 1: ":port" or "bind_ip:port"
    uint32_t rails = 0;           // 0 = auto
    uint64_t model_fingerprint = 0;  // optional handshake match check (0 = skip)
    bool force_host_sync = false;    // override: disable GPU-doorbell proxy
    bool wire_bf16 = true;           // default BF16 wire compression for decode AllReduce
    uint32_t timeout_ms = 10000;     // CQ wait timeout before aborting GPU doorbell
    std::string device_override;     // optional explicit ibv device (e.g. "usb4_rdma5")
    int gid_index_override = -1;     // -1 = auto-detect IPv4-mapped RoCEv2 GID
};

class RdmaComm : public Comm {
public:
    ~RdmaComm() override = default;

    // Active RDMA device name and selected GID index (diagnostics/telemetry).
    [[nodiscard]] virtual const std::string& device_name() const noexcept = 0;
    [[nodiscard]] virtual int gid_index() const noexcept = 0;
    [[nodiscard]] virtual bool doorbell_enabled() const noexcept = 0;
    [[nodiscard]] virtual uint32_t timeout_ms() const noexcept = 0;

    // Persistent TCP bootstrap socket (TCP_NODELAY) reused by M4.3 Rank-0/Rank-1 control RPCs.
    [[nodiscard]] virtual int control_fd() const noexcept = 0;
};

// Opens a 2-node Donnerkeule USB4 RDMA communicator (dynamic usb4_rdma* discovery,
// TCP QP/MR/GID handshake, dual-QP doorbell + host-collective transport).
SpuleStatus make_rdma_comm(
    const RdmaCommConfig& cfg,
    std::unique_ptr<RdmaComm>& out,
    std::string& err);

}  // namespace spule::dist

#endif  // SPULE_DIST_RDMA_COMM_HPP
