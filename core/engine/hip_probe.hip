// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "engine/hip_probe.hpp"

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstring>

namespace spule::engine {

namespace {

__global__ void spule_selftest_kernel(uint32_t* out) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *out = SPULE_HIP_SELFTEST_MAGIC;
    }
}

void copy_cstr(char* dst, size_t dst_cap, const char* src) {
    if (dst_cap == 0) {
        return;
    }
    if (src == nullptr) {
        dst[0] = '\0';
        return;
    }
    std::snprintf(dst, dst_cap, "%s", src);
}

}  // namespace

SpuleStatus hip_probe_device(SpuleDeviceInfo* out) {
    if (out == nullptr) {
        return SPULE_ERR_INVALID_ARG;
    }

    std::memset(out, 0, sizeof(*out));
    out->active_device = -1;
    out->has_hip = 1;
#if defined(SPULE_HAVE_RDMA) && SPULE_HAVE_RDMA
    out->has_rdma = 1;
#else
    out->has_rdma = 0;
#endif

    int device_count = 0;
    hipError_t err = hipGetDeviceCount(&device_count);
    if (err == hipErrorNoDevice) {
        return SPULE_OK;
    }
    if (err != hipSuccess) {
        return SPULE_ERR_HIP;
    }
    if (device_count <= 0) {
        return SPULE_OK;
    }

    out->device_count = static_cast<uint32_t>(device_count);

    int active = 0;
    if (hipGetDevice(&active) != hipSuccess || active < 0 || active >= device_count) {
        active = 0;
    }
    out->active_device = active;

    hipDeviceProp_t props{};
    err = hipGetDeviceProperties(&props, active);
    if (err != hipSuccess) {
        return SPULE_ERR_HIP;
    }

    copy_cstr(out->device_name, sizeof(out->device_name), props.name);
    copy_cstr(out->gcn_arch_name, sizeof(out->gcn_arch_name), props.gcnArchName);
    out->compute_units = static_cast<uint32_t>(props.multiProcessorCount);
    out->warp_size = static_cast<uint32_t>(props.warpSize);
    out->total_memory_bytes = static_cast<uint64_t>(props.totalGlobalMem);

    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) {
        out->free_memory_bytes = static_cast<uint64_t>(free_bytes);
        if (total_bytes > 0) {
            out->total_memory_bytes = static_cast<uint64_t>(total_bytes);
        }
    } else {
        // The kernel launchers check HIP's last error: do not leave one behind.
        (void)hipGetLastError();
    }

    return SPULE_OK;
}

SpuleStatus hip_selftest(uint32_t* out_magic) {
    if (out_magic == nullptr) {
        return SPULE_ERR_INVALID_ARG;
    }
    *out_magic = 0;

    int device_count = 0;
    hipError_t err = hipGetDeviceCount(&device_count);
    if (err != hipSuccess || device_count <= 0) {
        return SPULE_ERR_HIP;
    }

    uint32_t* d_out = nullptr;
    err = hipMalloc(&d_out, sizeof(uint32_t));
    if (err != hipSuccess) {
        return SPULE_ERR_HIP;
    }

    err = hipMemset(d_out, 0, sizeof(uint32_t));
    if (err != hipSuccess) {
        (void)hipFree(d_out);
        return SPULE_ERR_HIP;
    }

    hipLaunchKernelGGL(spule_selftest_kernel, dim3(1), dim3(1), 0, 0, d_out);
    err = hipGetLastError();
    if (err != hipSuccess) {
        (void)hipFree(d_out);
        return SPULE_ERR_HIP;
    }

    uint32_t host_magic = 0;
    err = hipMemcpy(&host_magic, d_out, sizeof(uint32_t), hipMemcpyDeviceToHost);
    hipError_t free_err = hipFree(d_out);
    if (err != hipSuccess || free_err != hipSuccess) {
        return SPULE_ERR_HIP;
    }

    *out_magic = host_magic;
    return (host_magic == SPULE_HIP_SELFTEST_MAGIC) ? SPULE_OK : SPULE_ERR_INTERNAL;
}

}  // namespace spule::engine
