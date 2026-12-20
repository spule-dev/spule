// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "dist/comm.hpp"

#include <hip/hip_runtime.h>

#include <cstring>

namespace spule::dist {

namespace {

class NoOpComm final : public Comm {
public:
    uint32_t rank() const noexcept override { return 0; }
    uint32_t world_size() const noexcept override { return 1; }
    const char* backend_name() const noexcept override { return "noop"; }

    SpuleStatus all_reduce_bf16(void* buf, size_t n_elems, void* /*stream*/) override {
        if (n_elems > 0 && buf == nullptr) {
            return SPULE_ERR_INVALID_ARG;
        }
        return SPULE_OK;
    }

    SpuleStatus all_reduce_fp32(float* buf, size_t n_elems, void* /*stream*/) override {
        if (n_elems > 0 && buf == nullptr) {
            return SPULE_ERR_INVALID_ARG;
        }
        return SPULE_OK;
    }

    SpuleStatus all_reduce_f32_pair(
        float* buf_a,
        size_t n_a,
        float* buf_b,
        size_t n_b,
        bool /*use_bf16_wire*/,
        void* /*stream*/) override {
        if ((n_a > 0 && buf_a == nullptr) || (n_b > 0 && buf_b == nullptr)) {
            return SPULE_ERR_INVALID_ARG;
        }
        return SPULE_OK;
    }

    SpuleStatus all_gather(
        const void* send_buf,
        void* recv_buf,
        size_t bytes_per_rank,
        void* stream) override {
        if (bytes_per_rank == 0) {
            return SPULE_OK;
        }
        if (send_buf == nullptr || recv_buf == nullptr) {
            return SPULE_ERR_INVALID_ARG;
        }
        if (send_buf != recv_buf) {
            const hipError_t rc = hipMemcpyAsync(
                recv_buf,
                send_buf,
                bytes_per_rank,
                hipMemcpyDeviceToDevice,
                static_cast<hipStream_t>(stream));
            if (rc != hipSuccess) {
                return SPULE_ERR_HIP;
            }
        }
        return SPULE_OK;
    }

    SpuleStatus all_gather_host(
        const void* send_buf,
        void* recv_buf,
        size_t bytes_per_rank) override {
        if (bytes_per_rank == 0) {
            return SPULE_OK;
        }
        if (send_buf == nullptr || recv_buf == nullptr) {
            return SPULE_ERR_INVALID_ARG;
        }
        if (send_buf != recv_buf) {
            std::memcpy(recv_buf, send_buf, bytes_per_rank);
        }
        return SPULE_OK;
    }

    SpuleStatus broadcast_host(void* buf, size_t bytes, uint32_t root_rank) override {
        if (root_rank != 0 || (bytes > 0 && buf == nullptr)) {
            return SPULE_ERR_INVALID_ARG;
        }
        return SPULE_OK;
    }

    SpuleStatus barrier() override { return SPULE_OK; }
};

}  // namespace

std::unique_ptr<Comm> make_noop_comm() {
    return std::make_unique<NoOpComm>();
}

}  // namespace spule::dist
