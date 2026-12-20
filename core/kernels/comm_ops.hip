// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "kernels/comm_ops.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace spule::kernels {
namespace {

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float v) {
    uint32_t u = __float_as_uint(v);
    const uint32_t exp = u & 0x7F800000u;
    if (exp == 0x7F800000u) {
        // Preserve Inf and quiet NaN.
        if ((u & 0x007FFFFFu) != 0u) {
            return static_cast<uint16_t>((u >> 16) | 0x0040u);
        }
        return static_cast<uint16_t>(u >> 16);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x00007FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

template <bool WireBf16>
__launch_bounds__(256, 1) __global__ void rdma_allreduce_doorbell_kernel(
    float* __restrict__ buf_a,
    uint32_t n_a,
    float* __restrict__ buf_b,
    uint32_t n_b,
    uint8_t* __restrict__ send_slots,
    const uint8_t* __restrict__ recv_slots,
    uint32_t slot_stride_bytes,
    uint32_t ring_mask,
    RdmaDoorbell* __restrict__ doorbell) {
    const uint32_t tid = threadIdx.x;
    const uint32_t total = n_a + n_b;
    if (total == 0u) return;

    __shared__ uint64_t s_seq;
    __shared__ uint32_t s_abort;

    if (tid == 0u) {
        const uint32_t prior_err =
            __hip_atomic_load(&doorbell->gpu_error, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        const uint32_t ab =
            __hip_atomic_load(&doorbell->abort_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        if (prior_err != 0u || ab != 0u) {
            __hip_atomic_store(&doorbell->gpu_error, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            s_abort = 1u;
            s_seq = 0ull;
        } else {
            s_abort = 0u;
            s_seq = doorbell->gpu_counter + 1ull;
        }
    }
    __syncthreads();
    if (s_abort != 0u) return;

    const uint64_t seq = s_seq;
    const uint32_t slot = static_cast<uint32_t>(seq) & ring_mask;
    uint8_t* send_ptr = send_slots + static_cast<size_t>(slot) * slot_stride_bytes;
    const uint8_t* recv_ptr = recv_slots + static_cast<size_t>(slot) * slot_stride_bytes;

    // 1. Pack buf_a and optional buf_b into coherent UMA send slot.
    // Vectorize 4 elements per transaction (float4 -> uint2 for BF16 / float4 for FP32)
    // whenever aligned to 16 bytes, reducing uncached coherent UMA traffic by 4x.
    if constexpr (WireBf16) {
        auto* dst = reinterpret_cast<uint16_t*>(send_ptr);
        const bool vec_a =
            ((n_a & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(buf_a) & 15u) == 0u);
        if (vec_a) {
            const uint32_t na4 = n_a >> 2;
            const auto* src4 = reinterpret_cast<const float4*>(buf_a);
            auto* dst4 = reinterpret_cast<uint2*>(dst);
            for (uint32_t i = tid; i < na4; i += 256u) {
                const float4 v = src4[i];
                const uint32_t lo = static_cast<uint32_t>(f32_to_bf16_rne(v.x)) |
                                    (static_cast<uint32_t>(f32_to_bf16_rne(v.y)) << 16);
                const uint32_t hi = static_cast<uint32_t>(f32_to_bf16_rne(v.z)) |
                                    (static_cast<uint32_t>(f32_to_bf16_rne(v.w)) << 16);
                dst4[i] = make_uint2(lo, hi);
            }
        } else {
            for (uint32_t i = tid; i < n_a; i += 256u) {
                dst[i] = f32_to_bf16_rne(buf_a[i]);
            }
        }
        const bool vec_b =
            (n_b > 0u) && ((n_a & 3u) == 0u) && ((n_b & 3u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(buf_b) & 15u) == 0u);
        if (vec_b) {
            const uint32_t nb4 = n_b >> 2;
            const auto* src4 = reinterpret_cast<const float4*>(buf_b);
            auto* dst4 = reinterpret_cast<uint2*>(dst + n_a);
            for (uint32_t i = tid; i < nb4; i += 256u) {
                const float4 v = src4[i];
                const uint32_t lo = static_cast<uint32_t>(f32_to_bf16_rne(v.x)) |
                                    (static_cast<uint32_t>(f32_to_bf16_rne(v.y)) << 16);
                const uint32_t hi = static_cast<uint32_t>(f32_to_bf16_rne(v.z)) |
                                    (static_cast<uint32_t>(f32_to_bf16_rne(v.w)) << 16);
                dst4[i] = make_uint2(lo, hi);
            }
        } else {
            for (uint32_t i = tid; i < n_b; i += 256u) {
                dst[n_a + i] = f32_to_bf16_rne(buf_b[i]);
            }
        }
    } else {
        auto* dst = reinterpret_cast<float*>(send_ptr);
        const bool vec_a =
            ((n_a & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(buf_a) & 15u) == 0u);
        if (vec_a) {
            const uint32_t na4 = n_a >> 2;
            const auto* src4 = reinterpret_cast<const float4*>(buf_a);
            auto* dst4 = reinterpret_cast<float4*>(dst);
            for (uint32_t i = tid; i < na4; i += 256u) {
                dst4[i] = src4[i];
            }
        } else {
            for (uint32_t i = tid; i < n_a; i += 256u) {
                dst[i] = buf_a[i];
            }
        }
        const bool vec_b =
            (n_b > 0u) && ((n_a & 3u) == 0u) && ((n_b & 3u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(buf_b) & 15u) == 0u);
        if (vec_b) {
            const uint32_t nb4 = n_b >> 2;
            const auto* src4 = reinterpret_cast<const float4*>(buf_b);
            auto* dst4 = reinterpret_cast<float4*>(dst + n_a);
            for (uint32_t i = tid; i < nb4; i += 256u) {
                dst4[i] = src4[i];
            }
        } else {
            for (uint32_t i = tid; i < n_b; i += 256u) {
                dst[n_a + i] = buf_b[i];
            }
        }
    }

    // Flush every wave's writes to coherent system memory before thread 0 rings the doorbell.
    __threadfence_system();
    __syncthreads();

    // 2. Thread 0 rings CPU proxy doorbell and waits for peer RDMA completion.
    if (tid == 0u) {
        doorbell->gpu_counter = seq;
        doorbell->op_kind = WireBf16 ? 0u : 1u;
        doorbell->n_elems = total;
        __hip_atomic_store(&doorbell->req_seq, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);

        uint32_t aborted = 0u;
        while (true) {
            const uint64_t done =
                __hip_atomic_load(&doorbell->done_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if (done >= seq) {
                break;
            }
            if (__hip_atomic_load(&doorbell->abort_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
                __hip_atomic_store(&doorbell->gpu_error, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                aborted = 1u;
                break;
            }
            __builtin_amdgcn_s_sleep(2);
        }
        s_abort = aborted;
    }
    __syncthreads();
    if (s_abort != 0u) return;

    // Ensure every wave invalidates local L0/L1 before reading peer DMA bytes from recv_ptr.
    __threadfence_system();

    // 3. Unpack peer data from coherent UMA recv slot and add into buf_a / buf_b.
    if constexpr (WireBf16) {
        const auto* src = reinterpret_cast<const uint16_t*>(recv_ptr);
        const bool vec_a =
            ((n_a & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(buf_a) & 15u) == 0u);
        if (vec_a) {
            const uint32_t na4 = n_a >> 2;
            const auto* src4 = reinterpret_cast<const uint2*>(src);
            auto* dst4 = reinterpret_cast<float4*>(buf_a);
            for (uint32_t i = tid; i < na4; i += 256u) {
                const uint2 p = src4[i];
                float4 v = dst4[i];
                v.x += bf16_to_f32(static_cast<uint16_t>(p.x & 0xFFFFu));
                v.y += bf16_to_f32(static_cast<uint16_t>(p.x >> 16));
                v.z += bf16_to_f32(static_cast<uint16_t>(p.y & 0xFFFFu));
                v.w += bf16_to_f32(static_cast<uint16_t>(p.y >> 16));
                dst4[i] = v;
            }
        } else {
            for (uint32_t i = tid; i < n_a; i += 256u) {
                buf_a[i] += bf16_to_f32(src[i]);
            }
        }
        const bool vec_b =
            (n_b > 0u) && ((n_a & 3u) == 0u) && ((n_b & 3u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(buf_b) & 15u) == 0u);
        if (vec_b) {
            const uint32_t nb4 = n_b >> 2;
            const auto* src4 = reinterpret_cast<const uint2*>(src + n_a);
            auto* dst4 = reinterpret_cast<float4*>(buf_b);
            for (uint32_t i = tid; i < nb4; i += 256u) {
                const uint2 p = src4[i];
                float4 v = dst4[i];
                v.x += bf16_to_f32(static_cast<uint16_t>(p.x & 0xFFFFu));
                v.y += bf16_to_f32(static_cast<uint16_t>(p.x >> 16));
                v.z += bf16_to_f32(static_cast<uint16_t>(p.y & 0xFFFFu));
                v.w += bf16_to_f32(static_cast<uint16_t>(p.y >> 16));
                dst4[i] = v;
            }
        } else {
            for (uint32_t i = tid; i < n_b; i += 256u) {
                buf_b[i] += bf16_to_f32(src[n_a + i]);
            }
        }
    } else {
        const auto* src = reinterpret_cast<const float*>(recv_ptr);
        const bool vec_a =
            ((n_a & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(buf_a) & 15u) == 0u);
        if (vec_a) {
            const uint32_t na4 = n_a >> 2;
            const auto* src4 = reinterpret_cast<const float4*>(src);
            auto* dst4 = reinterpret_cast<float4*>(buf_a);
            for (uint32_t i = tid; i < na4; i += 256u) {
                const float4 p = src4[i];
                float4 v = dst4[i];
                v.x += p.x;
                v.y += p.y;
                v.z += p.z;
                v.w += p.w;
                dst4[i] = v;
            }
        } else {
            for (uint32_t i = tid; i < n_a; i += 256u) {
                buf_a[i] += src[i];
            }
        }
        const bool vec_b =
            (n_b > 0u) && ((n_a & 3u) == 0u) && ((n_b & 3u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(buf_b) & 15u) == 0u);
        if (vec_b) {
            const uint32_t nb4 = n_b >> 2;
            const auto* src4 = reinterpret_cast<const float4*>(src + n_a);
            auto* dst4 = reinterpret_cast<float4*>(buf_b);
            for (uint32_t i = tid; i < nb4; i += 256u) {
                const float4 p = src4[i];
                float4 v = dst4[i];
                v.x += p.x;
                v.y += p.y;
                v.z += p.z;
                v.w += p.w;
                dst4[i] = v;
            }
        } else {
            for (uint32_t i = tid; i < n_b; i += 256u) {
                buf_b[i] += src[n_a + i];
            }
        }
    }
}

template <bool WireBf16>
__launch_bounds__(256, 4) __global__ void rdma_pack_pair_kernel(
    const float* __restrict__ buf_a,
    size_t n_a,
    const float* __restrict__ buf_b,
    size_t n_b,
    uint8_t* __restrict__ dst_raw) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    const size_t total = n_a + n_b;
    if (idx >= total) return;
    const float v = (idx < n_a) ? buf_a[idx] : buf_b[idx - n_a];
    if constexpr (WireBf16) {
        reinterpret_cast<uint16_t*>(dst_raw)[idx] = f32_to_bf16_rne(v);
    } else {
        reinterpret_cast<float*>(dst_raw)[idx] = v;
    }
}

template <bool WireBf16>
__launch_bounds__(256, 4) __global__ void rdma_unpack_add_pair_kernel(
    float* __restrict__ buf_a,
    size_t n_a,
    float* __restrict__ buf_b,
    size_t n_b,
    const uint8_t* __restrict__ src_raw) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    const size_t total = n_a + n_b;
    if (idx >= total) return;
    const float peer_v = WireBf16
        ? bf16_to_f32(reinterpret_cast<const uint16_t*>(src_raw)[idx])
        : reinterpret_cast<const float*>(src_raw)[idx];
    if (idx < n_a) {
        buf_a[idx] += peer_v;
    } else {
        buf_b[idx - n_a] += peer_v;
    }
}

}  // namespace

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
    hipStream_t stream) {
    const size_t total = n_a + n_b;
    if (total == 0u) return true;
    if ((n_a > 0u && buf_a == nullptr) || (n_b > 0u && buf_b == nullptr) ||
        send_slots_dev == nullptr || recv_slots_dev == nullptr || doorbell_dev == nullptr) {
        return false;
    }
    const size_t elem_bytes = wire_bf16 ? sizeof(uint16_t) : sizeof(float);
    if (total > 0xFFFFFFFFu || slot_stride_bytes > 0xFFFFFFFFu ||
        total * elem_bytes > slot_stride_bytes) {
        return false;
    }
    if (wire_bf16) {
        hipLaunchKernelGGL(
            (rdma_allreduce_doorbell_kernel<true>),
            dim3(1),
            dim3(256),
            0,
            stream,
            buf_a,
            static_cast<uint32_t>(n_a),
            buf_b,
            static_cast<uint32_t>(n_b),
            static_cast<uint8_t*>(send_slots_dev),
            static_cast<const uint8_t*>(recv_slots_dev),
            static_cast<uint32_t>(slot_stride_bytes),
            ring_mask,
            doorbell_dev);
    } else {
        hipLaunchKernelGGL(
            (rdma_allreduce_doorbell_kernel<false>),
            dim3(1),
            dim3(256),
            0,
            stream,
            buf_a,
            static_cast<uint32_t>(n_a),
            buf_b,
            static_cast<uint32_t>(n_b),
            static_cast<uint8_t*>(send_slots_dev),
            static_cast<const uint8_t*>(recv_slots_dev),
            static_cast<uint32_t>(slot_stride_bytes),
            ring_mask,
            doorbell_dev);
    }
    return hipGetLastError() == hipSuccess;
}

bool launch_rdma_pack_pair(
    const float* buf_a,
    size_t n_a,
    const float* buf_b,
    size_t n_b,
    void* dst_dev,
    bool wire_bf16,
    hipStream_t stream) {
    const size_t total = n_a + n_b;
    if (total == 0u) return true;
    if ((n_a > 0u && buf_a == nullptr) || (n_b > 0u && buf_b == nullptr) || dst_dev == nullptr) {
        return false;
    }
    const uint32_t blocks = static_cast<uint32_t>((total + 255u) / 256u);
    if (wire_bf16) {
        hipLaunchKernelGGL(
            (rdma_pack_pair_kernel<true>),
            dim3(blocks),
            dim3(256),
            0,
            stream,
            buf_a,
            n_a,
            buf_b,
            n_b,
            static_cast<uint8_t*>(dst_dev));
    } else {
        hipLaunchKernelGGL(
            (rdma_pack_pair_kernel<false>),
            dim3(blocks),
            dim3(256),
            0,
            stream,
            buf_a,
            n_a,
            buf_b,
            n_b,
            static_cast<uint8_t*>(dst_dev));
    }
    return hipGetLastError() == hipSuccess;
}

bool launch_rdma_unpack_add_pair(
    float* buf_a,
    size_t n_a,
    float* buf_b,
    size_t n_b,
    const void* src_dev,
    bool wire_bf16,
    hipStream_t stream) {
    const size_t total = n_a + n_b;
    if (total == 0u) return true;
    if ((n_a > 0u && buf_a == nullptr) || (n_b > 0u && buf_b == nullptr) || src_dev == nullptr) {
        return false;
    }
    const uint32_t blocks = static_cast<uint32_t>((total + 255u) / 256u);
    if (wire_bf16) {
        hipLaunchKernelGGL(
            (rdma_unpack_add_pair_kernel<true>),
            dim3(blocks),
            dim3(256),
            0,
            stream,
            buf_a,
            n_a,
            buf_b,
            n_b,
            static_cast<const uint8_t*>(src_dev));
    } else {
        hipLaunchKernelGGL(
            (rdma_unpack_add_pair_kernel<false>),
            dim3(blocks),
            dim3(256),
            0,
            stream,
            buf_a,
            n_a,
            buf_b,
            n_b,
            static_cast<const uint8_t*>(src_dev));
    }
    return hipGetLastError() == hipSuccess;
}

}  // namespace spule::kernels
