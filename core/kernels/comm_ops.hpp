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
// Split across two 64B cache lines to avoid GPU<->CPU false sharing while polling.
struct alignas(64) RdmaDoorbell {
    // Cache line 0: GPU-written fields (GPU -> CPU).
    uint64_t req_seq = 0;      // GPU -> CPU (release): sequence ready in send_slots[slot]
    uint32_t op_kind = 0;      // 0 = BF16 wire, 1 = FP32 wire
    uint32_t n_elems = 0;      // total elements (n_a + n_b) packed into send_slots[slot]
    uint32_t gpu_error = 0;    // GPU -> CPU: set to 1 if abort_flag observed
    uint32_t pad0 = 0;
    uint64_t gpu_counter = 0;  // GPU-private monotonic counter (incremented across graph replays)
    uint64_t pad_gpu[4] = {0, 0, 0, 0};

    // Cache line 1: CPU-written fields (CPU -> GPU).
    alignas(64) uint64_t done_seq = 0;  // CPU -> GPU (release): peer data landed in recv_slots[slot]
    uint32_t abort_flag = 0;            // CPU -> GPU: non-zero forces GPU kernel to exit cleanly
    uint32_t pad1 = 0;
    uint64_t pad_cpu[6] = {0, 0, 0, 0, 0, 0};
};
static_assert(sizeof(RdmaDoorbell) == 128, "RdmaDoorbell must occupy two 64B cache lines");
static_assert(offsetof(RdmaDoorbell, done_seq) == 64, "CPU fields must sit on second cache line");

// Streamed large-buffer AllReduce (prefill): one kernel per AllReduce packs every chunk into the
// host staging slots and adds the peer's chunks back, while the calling host thread posts the RDMA
// writes. The two sides meet through these flags in coherent UMA memory instead of one kernel launch
// and one event wait per chunk. Each block reports, on its own cache line, the exchange sequence
// number of the last chunk it packed and unpacked; the host reports the last chunk whose exchange
// completed in both directions.
constexpr uint32_t kRdmaStreamBlocks = 4u;

struct alignas(64) RdmaStreamLane {
    uint64_t pack_seq = 0;    // GPU -> CPU (release)
    uint64_t unpack_seq = 0;  // GPU -> CPU (release)
    uint64_t pad[6] = {0, 0, 0, 0, 0, 0};
};

struct alignas(64) RdmaStreamCtl {
    RdmaStreamLane lane[kRdmaStreamBlocks];
    alignas(64) uint64_t recv_seq = 0;  // CPU -> GPU (release)
    uint64_t pad[7] = {0, 0, 0, 0, 0, 0, 0};
};
static_assert(sizeof(RdmaStreamLane) == 64, "RdmaStreamLane must fill one cache line");
static_assert(sizeof(RdmaStreamCtl) == 64u * (kRdmaStreamBlocks + 1u),
              "RdmaStreamCtl must be one cache line per block plus one for the host");

struct RdmaStreamArgs {
    float* buf_a = nullptr;
    float* buf_b = nullptr;
    uint32_t n_a = 0;
    uint32_t n_b = 0;
    uint8_t* send0 = nullptr;        // slot 0 of rail 0's send staging (device pointer)
    uint8_t* send1 = nullptr;        // slot 0 of rail 1's send staging (nullptr with one rail)
    const uint8_t* recv0 = nullptr;
    const uint8_t* recv1 = nullptr;
    uint32_t slot_bytes0 = 0;        // stride between rail 0's slots
    uint32_t slot_bytes1 = 0;
    uint32_t slot_mask = 0;          // number of slots - 1
    uint32_t chunk_elems = 0;        // elements per chunk (the last chunk may be shorter)
    uint32_t rail0_max_elems = 0;    // elements of a chunk that fit one rail 0 slot
    uint32_t stripe_min_elems = 0;   // chunks of at least this many elements use both rails (0: never)
    uint32_t n_chunks = 0;
    uint64_t base_seq = 0;           // chunk c is exchange seq base_seq + c + 1, slot seq & slot_mask
    RdmaStreamCtl* ctl = nullptr;
    RdmaDoorbell* doorbell = nullptr;  // abort_flag (CPU -> GPU), gpu_error (GPU -> CPU)
};

// How a chunk of len elements splits over the rails; shared by the kernel and the host poster.
__host__ __device__ inline void rdma_stream_split(uint32_t len,
                                                  uint32_t rail0_max_elems,
                                                  uint32_t stripe_min_elems,
                                                  uint32_t& n0,
                                                  uint32_t& n1) {
    if (stripe_min_elems != 0u && len >= stripe_min_elems) {
        n0 = ((len / 2u) + 3u) & ~3u;
        if (n0 > rail0_max_elems) n0 = rail0_max_elems;
        if (n0 > len) n0 = len;
    } else {
        n0 = (len < rail0_max_elems) ? len : rail0_max_elems;
    }
    n1 = len - n0;
}

bool launch_rdma_allreduce_stream(const RdmaStreamArgs& args, bool wire_bf16, hipStream_t stream);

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
