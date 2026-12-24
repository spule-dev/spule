// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "loader/expert_bank_packer.hpp"

#include "loader/staged_upload.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace spule::loader {

namespace {

constexpr uint64_t kTrellisAlign = 256u;

inline bool align_up_checked(uint64_t value, uint64_t align, uint64_t& out) noexcept {
    const uint64_t pad = align - 1u;
    if (value > std::numeric_limits<uint64_t>::max() - pad) {
        return false;
    }
    out = (value + pad) & ~pad;
    return true;
}

}  // namespace

ExpertBankGpu::~ExpertBankGpu() {
    release();
}

ExpertBankGpu::ExpertBankGpu(ExpertBankGpu&& other) noexcept
    : layout(std::move(other.layout)),
      d_trellis(other.d_trellis),
      d_suh(other.d_suh),
      d_svh(other.d_svh),
      d_descriptors(other.d_descriptors) {
    other.d_trellis = nullptr;
    other.d_suh = nullptr;
    other.d_svh = nullptr;
    other.d_descriptors = nullptr;
    other.layout = ExpertBankLayout{};
}

ExpertBankGpu& ExpertBankGpu::operator=(ExpertBankGpu&& other) noexcept {
    if (this != &other) {
        release();
        layout = std::move(other.layout);
        d_trellis = other.d_trellis;
        d_suh = other.d_suh;
        d_svh = other.d_svh;
        d_descriptors = other.d_descriptors;
        other.d_trellis = nullptr;
        other.d_suh = nullptr;
        other.d_svh = nullptr;
        other.d_descriptors = nullptr;
        other.layout = ExpertBankLayout{};
    }
    return *this;
}

void ExpertBankGpu::release() noexcept {
    if (d_trellis) {
        (void)hipFree(d_trellis);
        d_trellis = nullptr;
    }
    if (d_suh) {
        (void)hipFree(d_suh);
        d_suh = nullptr;
    }
    if (d_svh) {
        (void)hipFree(d_svh);
        d_svh = nullptr;
    }
    if (d_descriptors) {
        (void)hipFree(d_descriptors);
        d_descriptors = nullptr;
    }
    layout = ExpertBankLayout{};
}

bool compute_expert_bank_layout(
    const Exl3ExpertGroupSpec& group,
    ExpertBankLayout& out,
    std::string& err,
    const ShardSpec& shard) {
    out = ExpertBankLayout{};
    if (group.experts.empty()) {
        err = "expert group is empty: " + group.layer_prefix + "." + group.proj_name;
        return false;
    }
    if (shard.world_size == 0u || shard.rank >= shard.world_size ||
        (shard.mode != ShardMode::Replicated && shard.mode != ShardMode::ColumnParallel &&
         shard.mode != ShardMode::RowParallel)) {
        err = "invalid expert bank shard spec in " + group.layer_prefix + "." +
              group.proj_name;
        return false;
    }

    const Exl3LinearSpec& first = group.experts[0];
    if (!first.trellis || !first.suh || !first.svh) {
        err = "expert 0 missing tensor views in " + group.layer_prefix + "." + group.proj_name;
        return false;
    }

    const bool do_shard = (shard.world_size > 1u && shard.mode != ShardMode::Replicated);
    const uint32_t full_in = first.input_dim;
    const uint32_t full_out = first.output_dim;
    uint32_t local_in = full_in;
    uint32_t local_out = full_out;
    if (do_shard && shard.mode == ShardMode::RowParallel) {
        if ((full_in % shard.world_size) != 0u || ((full_in / shard.world_size) % 128u) != 0u) {
            err = "RowParallel expert input_dim not divisible by 128 * world_size in " +
                  group.layer_prefix + "." + group.proj_name;
            return false;
        }
        local_in = full_in / shard.world_size;
    } else if (do_shard && shard.mode == ShardMode::ColumnParallel) {
        if ((full_out % shard.world_size) != 0u || ((full_out / shard.world_size) % 128u) != 0u) {
            err = "ColumnParallel expert output_dim not divisible by 128 * world_size in " +
                  group.layer_prefix + "." + group.proj_name;
            return false;
        }
        local_out = full_out / shard.world_size;
    }

    out.num_experts = static_cast<uint32_t>(group.experts.size());
    out.input_dim = local_in;
    out.output_dim = local_out;
    out.shared_suh = true;
    out.uniform_bits = true;
    out.min_bits_x2 = first.bits_x2;
    out.max_bits_x2 = first.bits_x2;
    out.descriptors.reserve(group.experts.size());

    const uint64_t suh_slice_byte_off =
        (do_shard && shard.mode == ShardMode::RowParallel)
            ? (static_cast<uint64_t>(shard.rank) * local_in * sizeof(uint16_t))
            : 0u;
    const uint64_t local_suh_bytes = static_cast<uint64_t>(local_in) * sizeof(uint16_t);
    const uint8_t* first_suh_slice = nullptr;

    uint64_t trellis_cursor = 0;
    uint32_t suh_cursor = 0;
    uint32_t svh_cursor = 0;

    for (size_t e = 0; e < group.experts.size(); ++e) {
        const Exl3LinearSpec& ex = group.experts[e];
        if (!ex.trellis || !ex.suh || !ex.svh ||
            !ex.trellis->data || !ex.suh->data || !ex.svh->data) {
            err = "expert " + std::to_string(e) + " missing tensor views/data in " + group.layer_prefix;
            return false;
        }
        if (ex.bias != nullptr) {
            err = "EXL3 MoE expert bias is not yet supported in " + group.layer_prefix + "." +
                  group.proj_name;
            return false;
        }
        if (ex.input_dim == 0 || ex.output_dim == 0 ||
            ex.input_dim > static_cast<uint32_t>(INT32_MAX) ||
            ex.output_dim > static_cast<uint32_t>(INT32_MAX) ||
            (ex.input_dim % 128u) != 0 || (ex.output_dim % 128u) != 0 ||
            ex.bits_x2 < 2 || ex.bits_x2 > 16 ||
            ((ex.bits_x2 & 1u) != 0 && (ex.bits_x2 > 7 || ex.codebook != STRIX_CODEBOOK_MUL1))) {
            err = "invalid expert dimensions or bits in " + group.layer_prefix + "." +
                  group.proj_name;
            return false;
        }
        if (ex.input_dim != full_in || ex.output_dim != full_out) {
            err = "heterogeneous expert dimensions in " + group.layer_prefix + "." +
                  group.proj_name;
            return false;
        }
        const uint64_t exp_suh_bytes = static_cast<uint64_t>(ex.input_dim) * sizeof(uint16_t);
        const uint64_t exp_svh_bytes = static_cast<uint64_t>(ex.output_dim) * sizeof(uint16_t);
        const uint64_t exp_trellis_bytes =
            static_cast<uint64_t>(ex.input_dim / 16u) *
            static_cast<uint64_t>(ex.output_dim / 16u) *
            static_cast<uint64_t>(ex.bits_x2 * 8u) * sizeof(uint16_t);
        if (ex.suh->nbytes != exp_suh_bytes || ex.svh->nbytes != exp_svh_bytes ||
            ex.trellis->nbytes != exp_trellis_bytes) {
            err = "expert tensor byte size mismatch in " + group.layer_prefix + "." +
                  group.proj_name;
            return false;
        }
        const uint64_t local_trellis_bytes =
            static_cast<uint64_t>(local_in / 16u) *
            static_cast<uint64_t>(local_out / 16u) *
            static_cast<uint64_t>(ex.bits_x2 * 8u) * sizeof(uint16_t);

        if (e == 0) {
            first_suh_slice = ex.suh->data + suh_slice_byte_off;
        } else if (std::memcmp(ex.suh->data + suh_slice_byte_off, first_suh_slice,
                               static_cast<size_t>(local_suh_bytes)) != 0) {
            out.shared_suh = false;
        }
        if (ex.bits_x2 != first.bits_x2) {
            out.uniform_bits = false;
        }
        out.min_bits_x2 = std::min(out.min_bits_x2, ex.bits_x2);
        out.max_bits_x2 = std::max(out.max_bits_x2, ex.bits_x2);

        if (!align_up_checked(trellis_cursor, kTrellisAlign, trellis_cursor)) {
            err = "trellis byte offset overflow in " + group.layer_prefix;
            return false;
        }

        ExpertDescriptor desc{};
        desc.trellis_byte_offset = trellis_cursor;
        desc.suh_elem_offset = suh_cursor;
        desc.svh_elem_offset = svh_cursor;
        desc.bits_x2 = ex.bits_x2;
        desc.codebook = static_cast<uint16_t>(ex.codebook);
        desc.reserved = 0;
        out.descriptors.push_back(desc);

        if (trellis_cursor > std::numeric_limits<uint64_t>::max() - local_trellis_bytes ||
            suh_cursor > std::numeric_limits<uint32_t>::max() - local_in ||
            svh_cursor > std::numeric_limits<uint32_t>::max() - local_out) {
            err = "expert bank cursor overflow in " + group.layer_prefix + "." + group.proj_name;
            return false;
        }
        trellis_cursor += local_trellis_bytes;
        suh_cursor += local_in;
        svh_cursor += local_out;
    }

    if (!align_up_checked(trellis_cursor, kTrellisAlign, out.total_trellis_bytes)) {
        err = "total trellis byte size overflow in " + group.layer_prefix;
        return false;
    }
    out.total_suh_bytes = static_cast<uint64_t>(suh_cursor) * sizeof(uint16_t);
    out.total_svh_bytes = static_cast<uint64_t>(svh_cursor) * sizeof(uint16_t);
    return true;
}

bool pack_expert_bank_to_gpu(
    const Exl3ExpertGroupSpec& group,
    hipStream_t stream,
    ExpertBankGpu& out,
    std::string& err,
    const ShardSpec& shard) {
    out.release();

    ExpertBankLayout layout;
    if (!compute_expert_bank_layout(group, layout, err, shard)) {
        return false;
    }

    const bool do_shard = (shard.world_size > 1u && shard.mode != ShardMode::Replicated);
    const size_t desc_bytes = layout.descriptors.size() * sizeof(ExpertDescriptor);

    auto fail_hip = [&](const char* what, hipError_t rc) {
        (void)hipStreamSynchronize(stream);
        out.release();
        err = std::string(what) + ": " + hipGetErrorString(rc);
        return false;
    };

    hipError_t rc = hipMalloc(&out.d_trellis, static_cast<size_t>(layout.total_trellis_bytes));
    if (rc != hipSuccess) return fail_hip("hipMalloc(d_trellis)", rc);
    rc = hipMalloc(&out.d_suh, static_cast<size_t>(layout.total_suh_bytes));
    if (rc != hipSuccess) return fail_hip("hipMalloc(d_suh)", rc);
    rc = hipMalloc(&out.d_svh, static_cast<size_t>(layout.total_svh_bytes));
    if (rc != hipSuccess) return fail_hip("hipMalloc(d_svh)", rc);
    rc = hipMalloc(&out.d_descriptors, desc_bytes);
    if (rc != hipSuccess) return fail_hip("hipMalloc(d_descriptors)", rc);

    const size_t local_suh_bytes = static_cast<size_t>(layout.input_dim) * sizeof(uint16_t);
    const size_t local_svh_bytes = static_cast<size_t>(layout.output_dim) * sizeof(uint16_t);
    const size_t suh_off_bytes =
        (do_shard && shard.mode == ShardMode::RowParallel)
            ? (static_cast<size_t>(shard.rank) * local_suh_bytes)
            : 0u;
    const size_t svh_off_bytes =
        (do_shard && shard.mode == ShardMode::ColumnParallel)
            ? (static_cast<size_t>(shard.rank) * local_svh_bytes)
            : 0u;

    for (size_t e = 0; e < group.experts.size(); ++e) {
        const Exl3LinearSpec& ex = group.experts[e];
        const ExpertDescriptor& desc = layout.descriptors[e];

        // All copies out of the mapped checkpoint go through the pinned bounce buffers, so the
        // loader can drop the pages afterwards (staged_upload.hpp).
        StagedUploader& up = staged_uploader();
        auto fail_up = [&](const char* what) {
            (void)hipStreamSynchronize(stream);
            out.release();
            err = std::string(what) + ": " + err;
            return false;
        };
        if (!do_shard) {
            if (!up.copy(out.d_trellis + desc.trellis_byte_offset, ex.trellis->data, ex.trellis->nbytes,
                         stream, err)) {
                return fail_up("trellis");
            }
        } else if (shard.mode == ShardMode::RowParallel) {
            const size_t shard_bytes = ex.trellis->nbytes / shard.world_size;
            if (!up.copy(out.d_trellis + desc.trellis_byte_offset,
                         ex.trellis->data + static_cast<size_t>(shard.rank) * shard_bytes, shard_bytes, stream,
                         err)) {
                return fail_up("trellis row-shard");
            }
        } else if (shard.mode == ShardMode::ColumnParallel) {
            // ColumnParallel: slice columns [rank * local_N/16 .. (rank+1) * local_N/16) into the
            // contiguous GPU trellis buffer with a 2D copy.
            const size_t spitch =
                static_cast<size_t>(ex.output_dim / 16u) * static_cast<size_t>(ex.bits_x2 * 8u) *
                sizeof(uint16_t);
            const size_t dpitch =
                static_cast<size_t>(layout.output_dim / 16u) * static_cast<size_t>(ex.bits_x2 * 8u) *
                sizeof(uint16_t);
            const size_t height = static_cast<size_t>(ex.input_dim / 16u);
            if (!up.copy_2d(out.d_trellis + desc.trellis_byte_offset, dpitch,
                            ex.trellis->data + static_cast<size_t>(shard.rank) * dpitch, spitch, dpitch, height,
                            stream, err)) {
                return fail_up("trellis col-shard");
            }
        } else {
            (void)hipStreamSynchronize(stream);
            out.release();
            err = "unsupported expert bank shard mode";
            return false;
        }

        if (!up.copy(out.d_suh + desc.suh_elem_offset, ex.suh->data + suh_off_bytes, local_suh_bytes, stream,
                     err)) {
            return fail_up("suh");
        }
        if (!up.copy(out.d_svh + desc.svh_elem_offset, ex.svh->data + svh_off_bytes, local_svh_bytes, stream,
                     err)) {
            return fail_up("svh");
        }
    }

    rc = hipMemcpyAsync(
        out.d_descriptors,
        layout.descriptors.data(),
        desc_bytes,
        hipMemcpyHostToDevice,
        stream);
    if (rc != hipSuccess) return fail_hip("hipMemcpyAsync(descriptors)", rc);

    rc = hipStreamSynchronize(stream);
    if (rc != hipSuccess) return fail_hip("hipStreamSynchronize(pack_expert_bank)", rc);

    out.layout = std::move(layout);
    return true;
}

}  // namespace spule::loader
