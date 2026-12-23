// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "kernels/exl3_embed.hpp"

#include "loader/staged_upload.hpp"

#include <hip/hip_fp16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace spule::kernels {

namespace {

constexpr uint32_t kMul1Multiplier = 0x83DCD12Du;

__device__ __forceinline__ float decode_mul1_fp16_as_f32(uint32_t state) {
    const uint32_t product = state * kMul1Multiplier;
    const unsigned sum = __builtin_amdgcn_udot4(product, 0x01010101u, 0u, false);
    const float val = fmaf(
        static_cast<float>(1024u + sum),
        __half2float(__ushort_as_half(0x1eeeu)),
        __half2float(__ushort_as_half(0xc931u)));
    return __half2float(__float2half_rn(val));
}

template <int K, int GroupSize>
__global__ __launch_bounds__(GroupSize) void exl3_embed_lookup_kernel(
    const uint16_t* __restrict__ d_trellis,
    const uint16_t* __restrict__ d_signs,
    const uint32_t* __restrict__ d_token_ids,
    float* __restrict__ d_out,
    uint32_t vocab_size,
    uint32_t hidden_size,
    uint32_t groups) {
    constexpr int kWords = 1 + (GroupSize * K) / 16;
    __shared__ uint16_t sw[kWords];
    __shared__ float sf[GroupSize];

    const uint32_t tok_pos = blockIdx.x;
    const uint32_t g = blockIdx.y;
    const int i = threadIdx.x;
    const uint32_t col = g * GroupSize + static_cast<uint32_t>(i);

    const uint32_t token_id = d_token_ids[tok_pos];
    if (token_id >= vocab_size) {
        if (col < hidden_size) {
            d_out[static_cast<size_t>(tok_pos) * hidden_size + col] = 0.0f;
        }
        return;
    }

    const size_t ring_base = (static_cast<size_t>(token_id) * groups + g) * kWords;
    if (i < kWords) {
        sw[i] = d_trellis[ring_base + i];
    }
    __syncthreads();

    const float scale = __half2float(__ushort_as_half(sw[0]));

    // Ring bitstream: bit m of state[i] lives at ring pos ((i - m/K) mod GroupSize) * K + (m % K).
    uint32_t state = 0;
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        int pos = i - (m / K);
        if (pos < 0) {
            pos += GroupSize;
        }
        const int sb = pos * K + (m % K);
        const uint32_t bit = (static_cast<uint32_t>(sw[1 + (sb >> 4)]) >> (sb & 15)) & 1u;
        state |= bit << m;
    }

    float v = decode_mul1_fp16_as_f32(state) * scale;

    // Ascending-stride orthonormal Walsh-Hadamard transform over GroupSize.
    const int lane = i & 31;
    #pragma unroll
    for (int s = 1; s < 32 && s < GroupSize; s <<= 1) {
        const float peer = __shfl_xor(v, s, 32);
        v = (lane & s) ? (peer - v) : (v + peer);
    }

    if constexpr (GroupSize > 32) {
        sf[i] = v;
        __syncthreads();
        for (int s = 32; s < GroupSize; s <<= 1) {
            const float lo = sf[i & ~s];
            const float hi = sf[i | s];
            __syncthreads();
            sf[i] = (i & s) ? (lo - hi) : (lo + hi);
            __syncthreads();
        }
        v = sf[i];
    }

    constexpr float kInvSqrtGroup =
        (GroupSize == 256) ? (1.0f / 16.0f) :
        (GroupSize == 128) ? 0x1.6a09e6p-4f :
        (GroupSize == 64)  ? (1.0f / 8.0f) :
                             0x1.6a09e6p-3f;  // 1 / sqrt(32)
    v *= kInvSqrtGroup;

    if (col < hidden_size) {
        const float sign = __half2float(__ushort_as_half(d_signs[static_cast<size_t>(g) * GroupSize + i]));
        d_out[static_cast<size_t>(tok_pos) * hidden_size + col] = v * sign;
    }
}

// One block per (token, 2048-column slice): each thread widens 8 BF16 values to F32.
__global__ __launch_bounds__(256) void bf16_embed_lookup_kernel(
    const uint4* __restrict__ table,
    const uint32_t* __restrict__ d_token_ids,
    float4* __restrict__ d_out,
    uint32_t vocab_size,
    uint32_t hidden8) {
    const uint32_t tok_pos = blockIdx.x;
    const uint32_t c8 = blockIdx.y * 256u + threadIdx.x;
    if (c8 >= hidden8) return;
    const uint32_t token_id = d_token_ids[tok_pos];
    float4* dst = d_out + (static_cast<size_t>(tok_pos) * hidden8 + c8) * 2u;
    if (token_id >= vocab_size) {
        dst[0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        dst[1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    const uint4 w = table[static_cast<size_t>(token_id) * hidden8 + c8];
    auto lo = [](uint32_t u) { return __uint_as_float(u << 16); };
    auto hi = [](uint32_t u) { return __uint_as_float(u & 0xFFFF0000u); };
    dst[0] = make_float4(lo(w.x), hi(w.x), lo(w.y), hi(w.y));
    dst[1] = make_float4(lo(w.z), hi(w.z), lo(w.w), hi(w.w));
}

template <int GroupSize>
hipError_t dispatch_bits(
    const Exl3EmbedGpu& embed,
    const uint32_t* d_token_ids,
    uint32_t n_tokens,
    float* d_out,
    hipStream_t stream) {
    dim3 grid(n_tokens, embed.groups);
    dim3 block(GroupSize);
    #define LAUNCH_EMBED(BITS)                                                                  \
        case BITS:                                                                              \
            exl3_embed_lookup_kernel<BITS, GroupSize><<<grid, block, 0, stream>>>(              \
                embed.d_trellis, embed.d_signs, d_token_ids, d_out,                             \
                embed.vocab_size, embed.hidden_size, embed.groups);                             \
            return hipGetLastError()
    switch (embed.bits) {
        LAUNCH_EMBED(1);
        LAUNCH_EMBED(2);
        LAUNCH_EMBED(3);
        LAUNCH_EMBED(4);
        LAUNCH_EMBED(5);
        LAUNCH_EMBED(6);
        LAUNCH_EMBED(7);
        LAUNCH_EMBED(8);
        default:
            return hipErrorInvalidValue;
    }
    #undef LAUNCH_EMBED
}

bool is_supported_group_size(uint32_t g) noexcept {
    return g == 32u || g == 64u || g == 128u || g == 256u;
}

}  // namespace

Exl3EmbedGpu::~Exl3EmbedGpu() {
    release();
}

Exl3EmbedGpu::Exl3EmbedGpu(Exl3EmbedGpu&& other) noexcept
    : d_trellis(other.d_trellis),
      d_signs(other.d_signs),
      d_bf16(other.d_bf16),
      vocab_size(other.vocab_size),
      hidden_size(other.hidden_size),
      groups(other.groups),
      group_size(other.group_size),
      stride_i16(other.stride_i16),
      bits(other.bits) {
    other.d_trellis = nullptr;
    other.d_signs = nullptr;
    other.d_bf16 = nullptr;
    other.vocab_size = 0;
    other.hidden_size = 0;
    other.groups = 0;
    other.group_size = 0;
    other.stride_i16 = 0;
    other.bits = 0;
}

Exl3EmbedGpu& Exl3EmbedGpu::operator=(Exl3EmbedGpu&& other) noexcept {
    if (this != &other) {
        release();
        d_trellis = other.d_trellis;
        d_signs = other.d_signs;
        d_bf16 = other.d_bf16;
        vocab_size = other.vocab_size;
        hidden_size = other.hidden_size;
        groups = other.groups;
        group_size = other.group_size;
        stride_i16 = other.stride_i16;
        bits = other.bits;
        other.d_trellis = nullptr;
        other.d_signs = nullptr;
        other.d_bf16 = nullptr;
        other.vocab_size = 0;
        other.hidden_size = 0;
        other.groups = 0;
        other.group_size = 0;
        other.stride_i16 = 0;
        other.bits = 0;
    }
    return *this;
}

void Exl3EmbedGpu::release() noexcept {
    if (d_trellis) {
        (void)hipFree(d_trellis);
        d_trellis = nullptr;
    }
    if (d_signs) {
        (void)hipFree(d_signs);
        d_signs = nullptr;
    }
    if (d_bf16) {
        (void)hipFree(d_bf16);
        d_bf16 = nullptr;
    }
    vocab_size = 0;
    hidden_size = 0;
    groups = 0;
    group_size = 0;
    stride_i16 = 0;
    bits = 0;
}

bool upload_exl3_embed(
    const loader::Exl3EmbedSpec& spec,
    hipStream_t stream,
    Exl3EmbedGpu& out,
    std::string& err) {
    out.release();
    if (!spec.trellis || !spec.signs) {
        err = "upload_exl3_embed: missing trellis or signs tensor view";
        return false;
    }
    if (!is_supported_group_size(spec.group_size)) {
        err = "upload_exl3_embed: unsupported group_size " + std::to_string(spec.group_size);
        return false;
    }
    if (spec.bits < 1 || spec.bits > 8) {
        err = "upload_exl3_embed: unsupported bits " + std::to_string(spec.bits);
        return false;
    }
    if (spec.vocab_size == 0 || spec.groups == 0) {
        err = "upload_exl3_embed: vocab_size and groups must be positive";
        return false;
    }
    const uint32_t expected_stride = 1u + (spec.group_size * spec.bits) / 16u;
    if (spec.stride_i16 != expected_stride) {
        err = "upload_exl3_embed: stride_i16 mismatch";
        return false;
    }
    const size_t expected_trellis_bytes =
        static_cast<size_t>(spec.vocab_size) * spec.groups * spec.stride_i16 * sizeof(uint16_t);
    const size_t expected_signs_bytes =
        static_cast<size_t>(spec.groups) * spec.group_size * sizeof(uint16_t);
    if (spec.trellis->nbytes != expected_trellis_bytes ||
        spec.signs->nbytes != expected_signs_bytes) {
        err = "upload_exl3_embed: tensor byte size mismatch";
        return false;
    }
    if (spec.signs->dtype != loader::DType::F16) {
        err = "upload_exl3_embed: signs dtype must be F16";
        return false;
    }

    auto fail_hip = [&](const char* what, hipError_t rc) {
        (void)hipStreamSynchronize(stream);
        out.release();
        err = std::string(what) + ": " + hipGetErrorString(rc);
        return false;
    };

    hipError_t rc = hipMalloc(&out.d_trellis, spec.trellis->nbytes);
    if (rc != hipSuccess) return fail_hip("hipMalloc(embed.trellis)", rc);
    rc = hipMalloc(&out.d_signs, spec.signs->nbytes);
    if (rc != hipSuccess) return fail_hip("hipMalloc(embed.signs)", rc);

    rc = hipMemcpyAsync(
        out.d_trellis,
        spec.trellis->data,
        spec.trellis->nbytes,
        hipMemcpyHostToDevice,
        stream);
    if (rc != hipSuccess) return fail_hip("hipMemcpyAsync(embed.trellis)", rc);

    rc = hipMemcpyAsync(
        out.d_signs,
        spec.signs->data,
        spec.signs->nbytes,
        hipMemcpyHostToDevice,
        stream);
    if (rc != hipSuccess) return fail_hip("hipMemcpyAsync(embed.signs)", rc);

    rc = hipStreamSynchronize(stream);
    if (rc != hipSuccess) return fail_hip("hipStreamSynchronize(embed)", rc);

    out.vocab_size = spec.vocab_size;
    out.hidden_size = spec.hidden_size;
    out.groups = spec.groups;
    out.group_size = spec.group_size;
    out.stride_i16 = spec.stride_i16;
    out.bits = spec.bits;
    return true;
}

bool validate_bf16_embed(const loader::TensorView& table, uint32_t vocab_size, uint32_t hidden_size,
                         std::string& err) {
    if (table.dtype != loader::DType::BF16 || table.shape.size() != 2 ||
        table.shape[0] != static_cast<int64_t>(vocab_size) || table.shape[1] != static_cast<int64_t>(hidden_size)) {
        err = "BF16 embedding: expected BF16 [" + std::to_string(vocab_size) + ", " +
              std::to_string(hidden_size) + "] for " + table.name;
        return false;
    }
    if (vocab_size == 0u || hidden_size == 0u || (hidden_size % 8u) != 0u) {
        err = "BF16 embedding: hidden_size must be a positive multiple of 8";
        return false;
    }
    const size_t bytes = static_cast<size_t>(vocab_size) * hidden_size * sizeof(uint16_t);
    if (table.nbytes != bytes || table.data == nullptr) {
        err = "BF16 embedding: tensor byte size mismatch for " + table.name;
        return false;
    }
    return true;
}

bool upload_bf16_embed(
    const loader::TensorView& table,
    uint32_t vocab_size,
    uint32_t hidden_size,
    hipStream_t stream,
    Exl3EmbedGpu& out,
    std::string& err) {
    if (!validate_bf16_embed(table, vocab_size, hidden_size, err)) return false;  // `out` stays intact
    out.release();
    const size_t bytes = static_cast<size_t>(vocab_size) * hidden_size * sizeof(uint16_t);
    hipError_t rc = hipMalloc(&out.d_bf16, bytes);
    // Through the pinned bounce buffers, so the mapped table can be dropped afterwards.
    std::string up_err;
    if (rc == hipSuccess &&
        !loader::staged_uploader().copy(out.d_bf16, table.data, bytes, stream, up_err)) {
        rc = hipErrorUnknown;
    }
    if (rc == hipSuccess) rc = hipStreamSynchronize(stream);
    if (rc != hipSuccess) {
        (void)hipStreamSynchronize(stream);
        out.release();
        err = std::string("upload_bf16_embed: ") + (up_err.empty() ? hipGetErrorString(rc) : up_err);
        return false;
    }
    out.vocab_size = vocab_size;
    out.hidden_size = hidden_size;
    return true;
}

hipError_t launch_exl3_embed_lookup(
    const Exl3EmbedGpu& embed,
    const uint32_t* d_token_ids,
    uint32_t n_tokens,
    float* d_out,
    hipStream_t stream) {
    if (n_tokens == 0) {
        return hipSuccess;
    }
    if (embed.d_bf16) {
        if (!d_token_ids || !d_out || (embed.hidden_size % 8u) != 0u ||
            (reinterpret_cast<uintptr_t>(d_out) & 15u) != 0u) {
            return hipErrorInvalidValue;
        }
        const uint32_t hidden8 = embed.hidden_size / 8u;
        bf16_embed_lookup_kernel<<<dim3(n_tokens, (hidden8 + 255u) / 256u), dim3(256), 0, stream>>>(
            reinterpret_cast<const uint4*>(embed.d_bf16), d_token_ids, reinterpret_cast<float4*>(d_out),
            embed.vocab_size, hidden8);
        return hipGetLastError();
    }
    if (!embed.d_trellis || !embed.d_signs || !d_token_ids || !d_out || embed.groups == 0u) {
        return hipErrorInvalidValue;
    }
    switch (embed.group_size) {
        case 256u: return dispatch_bits<256>(embed, d_token_ids, n_tokens, d_out, stream);
        case 128u: return dispatch_bits<128>(embed, d_token_ids, n_tokens, d_out, stream);
        case 64u:  return dispatch_bits<64>(embed, d_token_ids, n_tokens, d_out, stream);
        case 32u:  return dispatch_bits<32>(embed, d_token_ids, n_tokens, d_out, stream);
        default:   return hipErrorInvalidValue;
    }
}

}  // namespace spule::kernels
