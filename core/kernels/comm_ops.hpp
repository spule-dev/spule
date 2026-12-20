// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_KERNELS_COMM_OPS_HPP
#define SPULE_KERNELS_COMM_OPS_HPP

#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime.h>

namespace spule::kernels {

// Coherent UMA doorbell shared between GPU stream (HIP-Graph-capturable) and CPU RDMA proxy.
// Allocated via hipHostMalloc(..., hipHostMallocMapped | hipHostMallocCoherent).
struct alignas(64) RdmaDoorbell {
    uint64_t req_seq = 0;      // GPU -> CPU (release): sequence ready in send_slots[slot]
    uint64_t done_seq = 0;     // CPU -> GPU (release): peer data landed in recv_slots[slot]
    uint32_t op_kind = 0;      // 0 = BF16 wire, 1 = FP32 wire
    uint32_t n_elems = 0;      // total elements (n_a + n_b) packed into send_slots[slot]
    uint32_t abort_flag = 0;   // CPU -> GPU: non-zero forces GPU kernel to exit cleanly
    uint32_t gpu_error = 0;    // GPU -> CPU: set to 1 if abort_flag observed
    uint64_t gpu_counter = 0;  // GPU-private monotonic counter (incremented across graph replays)
    uint64_t reserved[2] = {0, 0};
};
static_assert(sizeof(RdmaDoorbell) == 64, "RdmaDoorbell must fit in one 64B cache line");

// Single-block HIP-Graph-capturable GPU-doorbell AllReduce kernel for Decode (n_a + n_b <= 65536).
// Packs buf_a[0..n_a) + optional buf_b[0..n_b) into coherent send_slots[slot], signals CPU proxy,
// spins on done_seq (with abort check), and accumulates peer recv_slots[slot] back into buf_a/buf_b.
bool launch_rdma_allreduce_doorbell(
    float* buf_a,
    size_t n_a,
    float* buf_b,
    size_t n_b,
    void* send_slots_dev,
    const void* recv_slots_dev,
    size_t slot_stride_bytes,
    uint32_t ring_mask,
    RdmaDoorbell* doorbell_dev,
    bool wire_bf16,
    hipStream_t stream);

// Multi-block pack/unpack-add kernels for Host-Sync mode and large Prefill chunks.
bool launch_rdma_pack_pair(
    const float* buf_a,
    size_t n_a,
    const float* buf_b,
    size_t n_b,
    void* dst_dev,
    bool wire_bf16,
    hipStream_t stream);

bool launch_rdma_unpack_add_pair(
    float* buf_a,
    size_t n_a,
    float* buf_b,
    size_t n_b,
    const void* src_dev,
    bool wire_bf16,
    hipStream_t stream);

}  // namespace spule::kernels

#endif  // SPULE_KERNELS_COMM_OPS_HPP
