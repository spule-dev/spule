// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_DIST_COMM_HPP
#define SPULE_DIST_COMM_HPP

#include <cstddef>
#include <cstdint>
#include <memory>

#include "spule_api.h"

namespace spule::dist {

enum class ShardKind : uint8_t {
    Replicated = 0,
    ColumnParallel = 1,
    RowParallel = 2,
    HeadParallel = 3,
    ExpertSlice = 4,
};

struct ShardSpec {
    ShardKind kind = ShardKind::Replicated;
    uint32_t rank = 0;
    uint32_t world_size = 1;
};

class Comm {
public:
    virtual ~Comm() = default;

    [[nodiscard]] virtual uint32_t rank() const noexcept = 0;
    [[nodiscard]] virtual uint32_t world_size() const noexcept = 0;
    [[nodiscard]] virtual const char* backend_name() const noexcept = 0;

    virtual SpuleStatus all_reduce_bf16(void* buf, size_t n_elems, void* stream) = 0;
    virtual SpuleStatus all_reduce_fp32(float* buf, size_t n_elems, void* stream) = 0;
    virtual SpuleStatus all_gather(
        const void* send_buf,
        void* recv_buf,
        size_t bytes_per_rank,
        void* stream) = 0;
    virtual SpuleStatus barrier() = 0;
};

std::unique_ptr<Comm> make_noop_comm();

}  // namespace spule::dist

#endif  // SPULE_DIST_COMM_HPP
