// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "loader/expert_bank_packer.hpp"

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
    std::string& err) {
    out = ExpertBankLayout{};
    if (group.experts.empty()) {
        err = "expert group is empty: " + group.layer_prefix + "." + group.proj_name;
        return false;
    }

    const Exl3LinearSpec& first = group.experts[0];
    if (!first.trellis || !first.suh || !first.svh) {
        err = "expert 0 missing tensor views in " + group.layer_prefix + "." + group.proj_name;
        return false;
    }

    out.num_experts = static_cast<uint32_t>(group.experts.size());
    out.input_dim = first.input_dim;
    out.output_dim = first.output_dim;
    out.shared_suh = true;
    out.uniform_bits = true;
    out.min_bits = first.bits;
    out.max_bits = first.bits;
    out.descriptors.reserve(group.experts.size());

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
            (ex.input_dim % 128u) != 0 || (ex.output_dim % 128u) != 0 ||
            ex.bits < 1 || ex.bits > 8) {
            err = "invalid expert dimensions or bits in " + group.layer_prefix + "." +
                  group.proj_name;
            return false;
        }
        if (ex.input_dim != out.input_dim || ex.output_dim != out.output_dim) {
            err = "heterogeneous expert dimensions in " + group.layer_prefix + "." +
                  group.proj_name;
            return false;
        }
        const uint64_t exp_suh_bytes = static_cast<uint64_t>(ex.input_dim) * sizeof(uint16_t);
        const uint64_t exp_svh_bytes = static_cast<uint64_t>(ex.output_dim) * sizeof(uint16_t);
        const uint64_t exp_trellis_bytes =
            static_cast<uint64_t>(ex.input_dim / 16u) *
            static_cast<uint64_t>(ex.output_dim / 16u) *
            static_cast<uint64_t>(ex.bits * 16u) * sizeof(uint16_t);
        if (ex.suh->nbytes != exp_suh_bytes || ex.svh->nbytes != exp_svh_bytes ||
            ex.trellis->nbytes != exp_trellis_bytes) {
            err = "expert tensor byte size mismatch in " + group.layer_prefix + "." +
                  group.proj_name;
            return false;
        }

        if (e > 0 && std::memcmp(ex.suh->data, first.suh->data, static_cast<size_t>(exp_suh_bytes)) != 0) {
            out.shared_suh = false;
        }
        if (ex.bits != first.bits) {
            out.uniform_bits = false;
        }
        out.min_bits = std::min(out.min_bits, ex.bits);
        out.max_bits = std::max(out.max_bits, ex.bits);

        if (!align_up_checked(trellis_cursor, kTrellisAlign, trellis_cursor)) {
            err = "trellis byte offset overflow in " + group.layer_prefix;
            return false;
        }

        ExpertDescriptor desc{};
        desc.trellis_byte_offset = trellis_cursor;
        desc.suh_elem_offset = suh_cursor;
        desc.svh_elem_offset = svh_cursor;
        desc.bits = ex.bits;
        desc.codebook = static_cast<uint16_t>(ex.codebook);
        desc.reserved = 0;
        out.descriptors.push_back(desc);

        if (trellis_cursor > std::numeric_limits<uint64_t>::max() - ex.trellis->nbytes ||
            suh_cursor > std::numeric_limits<uint32_t>::max() - ex.input_dim ||
            svh_cursor > std::numeric_limits<uint32_t>::max() - ex.output_dim) {
            err = "expert bank cursor overflow in " + group.layer_prefix + "." + group.proj_name;
            return false;
        }
        trellis_cursor += static_cast<uint64_t>(ex.trellis->nbytes);
        suh_cursor += ex.input_dim;
        svh_cursor += ex.output_dim;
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
    std::string& err) {
    out.release();

    ExpertBankLayout layout;
    if (!compute_expert_bank_layout(group, layout, err)) {
        return false;
    }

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

    for (size_t e = 0; e < group.experts.size(); ++e) {
        const Exl3LinearSpec& ex = group.experts[e];
        const ExpertDescriptor& desc = layout.descriptors[e];

        rc = hipMemcpyAsync(
            out.d_trellis + desc.trellis_byte_offset,
            ex.trellis->data,
            ex.trellis->nbytes,
            hipMemcpyHostToDevice,
            stream);
        if (rc != hipSuccess) return fail_hip("hipMemcpyAsync(trellis)", rc);

        rc = hipMemcpyAsync(
            out.d_suh + desc.suh_elem_offset,
            ex.suh->data,
            ex.suh->nbytes,
            hipMemcpyHostToDevice,
            stream);
        if (rc != hipSuccess) return fail_hip("hipMemcpyAsync(suh)", rc);

        rc = hipMemcpyAsync(
            out.d_svh + desc.svh_elem_offset,
            ex.svh->data,
            ex.svh->nbytes,
            hipMemcpyHostToDevice,
            stream);
        if (rc != hipSuccess) return fail_hip("hipMemcpyAsync(svh)", rc);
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
