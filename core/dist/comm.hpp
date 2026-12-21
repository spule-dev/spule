// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_DIST_COMM_HPP
#define SPULE_DIST_COMM_HPP

#include <cstddef>
#include <cstdint>
#include <memory>

#include "spule_api.h"

namespace spule::dist {

struct CommStats {
    uint64_t all_reduce_calls = 0;
    uint64_t all_reduce_bytes = 0;
    double all_reduce_wait_ms = 0.0;
    // Split of all_reduce_wait_ms on the host paths (chunked and streamed): waiting for the first
    // chunk's GPU pack (i.e. for the producer kernels), for later chunks' GPU pack/unpack and the
    // posts, and for RDMA completions.
    double all_reduce_first_ms = 0.0;
    double all_reduce_gpu_ms = 0.0;
    double all_reduce_net_ms = 0.0;
    // GPU-doorbell path: number of doorbell calls, and the time from the request until the peer's
    // data arrived and until this rank's own RDMA write completed (summed over doorbell calls).
    // Without SPULE_RDMA_SEND_WAIT the proxy reads write completions between requests, so send
    // is an upper bound.
    uint64_t all_reduce_doorbell_calls = 0;
    double all_reduce_recv_ms = 0.0;
    double all_reduce_send_ms = 0.0;
    uint64_t host_collective_calls = 0;
    double host_collective_ms = 0.0;
};

class Comm {
public:
    virtual ~Comm() = default;

    [[nodiscard]] virtual uint32_t rank() const noexcept = 0;
    [[nodiscard]] virtual uint32_t world_size() const noexcept = 0;
    [[nodiscard]] virtual const char* backend_name() const noexcept = 0;
    [[nodiscard]] virtual bool supports_graph_capture() const noexcept { return true; }
    [[nodiscard]] virtual size_t graph_max_bytes() const noexcept { return SIZE_MAX; }
    [[nodiscard]] virtual bool wire_bf16() const noexcept { return true; }

    virtual SpuleStatus all_reduce_bf16(void* buf, size_t n_elems, void* stream) = 0;
    virtual SpuleStatus all_reduce_fp32(float* buf, size_t n_elems, void* stream) = 0;

    // Coalesced 1- or 2-buffer FP32 AllReduce (optional BF16 wire compression).
    // When buf_b == nullptr or n_b == 0, reduces buf_a alone. Safe inside captured
    // HIP graphs when supports_graph_capture() is true and wire bytes <= graph_max_bytes().
    virtual SpuleStatus all_reduce_f32_pair(
        float* buf_a,
        size_t n_a,
        float* buf_b,
        size_t n_b,
        bool use_bf16_wire,
        void* stream) = 0;

    virtual SpuleStatus all_gather(
        const void* send_buf,
        void* recv_buf,
        size_t bytes_per_rank,
        void* stream) = 0;

    // Synchronous host-memory AllGather: recv_buf receives world_size * bytes_per_rank
    // ordered by rank [rank 0 | rank 1].
    virtual SpuleStatus all_gather_host(
        const void* send_buf,
        void* recv_buf,
        size_t bytes_per_rank) = 0;

    // Synchronous host-memory Broadcast from root_rank to all ranks.
    virtual SpuleStatus broadcast_host(void* buf, size_t bytes, uint32_t root_rank) = 0;

    virtual SpuleStatus barrier() = 0;

    // Non-blocking error check after GPU graph execution (checks device doorbell abort flag).
    virtual SpuleStatus check_device_error() noexcept { return SPULE_OK; }

    // Telemetry counters for SPULE_TELEMETRY=1.
    virtual void reset_stats() noexcept {}
    [[nodiscard]] virtual CommStats stats() const noexcept { return {}; }
};

std::unique_ptr<Comm> make_noop_comm();

}  // namespace spule::dist

#endif  // SPULE_DIST_COMM_HPP
