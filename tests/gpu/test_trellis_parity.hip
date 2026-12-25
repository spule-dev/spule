// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>

#include "fused_both_policy.hpp"
#include "gemv_fused_both.hpp"
#include "host_reference.hpp"
#include "kernels/common_ops.hpp"
#include "kernels/exl3_q1s_head.hpp"
#include "kernels/gdp.hpp"
#include "strix_trellis.h"

namespace {

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

uint16_t float_to_half_bits(float v) {
    _Float16 h = static_cast<_Float16>(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

void host_hadamard128(float* v) {
    for (int stride = 1; stride < 128; stride *= 2) {
        for (int i = 0; i < 128; i += stride * 2) {
            for (int j = 0; j < stride; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + stride];
                v[i + j] = a + b;
                v[i + j + stride] = a - b;
            }
        }
    }
    const float inv_sqrt128 = 0x1.6a09e6p-4f;
    for (int i = 0; i < 128; ++i) {
        v[i] *= inv_sqrt128;
    }
}

void apply_suh_h128_rows(const float* x, const uint16_t* suh, int rows, int I, std::vector<float>& out) {
    out.resize(static_cast<size_t>(rows) * I);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < I; ++c) {
            out[static_cast<size_t>(r) * I + c] = x[static_cast<size_t>(r) * I + c] * host_half(suh[c]);
        }
        for (int blk = 0; blk < I; blk += 128) {
            host_hadamard128(&out[static_cast<size_t>(r) * I + blk]);
        }
    }
}

void apply_h128_svh_rows(std::vector<float>& y, const uint16_t* svh, int rows, int N) {
    for (int r = 0; r < rows; ++r) {
        for (int blk = 0; blk < N; blk += 128) {
            host_hadamard128(&y[static_cast<size_t>(r) * N + blk]);
        }
        for (int c = 0; c < N; ++c) {
            y[static_cast<size_t>(r) * N + c] *= host_half(svh[c]);
        }
    }
}

bool run_case(strix_context ctx, int I, int N, int K, int B, bool use_gemm,
              bool with_bias = false, float alpha = 1.0f, float beta = 0.0f) {
    uint64_t rng = 0x12345678ull ^ (static_cast<uint64_t>(I) << 32) ^
                   (static_cast<uint64_t>(N) << 16) ^ (static_cast<uint64_t>(K) << 8) ^
                   static_cast<uint64_t>(B);

    const int i_tiles = I / 16;
    const int n_tiles = N / 16;
    const size_t tile_words = static_cast<size_t>(K) * 8;
    const size_t total_words = static_cast<size_t>(i_tiles) * n_tiles * tile_words;

    std::vector<uint32_t> trellis_words(total_words);
    for (size_t i = 0; i < total_words; ++i) {
        trellis_words[i] = static_cast<uint32_t>(splitmix64(rng));
    }

    std::vector<uint16_t> suh(I);
    std::vector<uint16_t> svh(N);
    for (int i = 0; i < I; ++i) {
        const float s = (splitmix64(rng) & 1u) ? 1.0f : -1.0f;
        const float mag = 0.75f + 0.5f * static_cast<float>(splitmix64(rng) & 255u) / 255.0f;
        suh[i] = float_to_half_bits(s * mag * 0.25f);
    }
    for (int n = 0; n < N; ++n) {
        const float s = (splitmix64(rng) & 1u) ? 1.0f : -1.0f;
        const float mag = 0.75f + 0.5f * static_cast<float>(splitmix64(rng) & 255u) / 255.0f;
        svh[n] = float_to_half_bits(s * mag * 0.25f);
    }

    std::vector<float> h_x(static_cast<size_t>(B) * I);
    for (size_t i = 0; i < h_x.size(); ++i) {
        const int32_t u = static_cast<int32_t>(splitmix64(rng) & 0xFFFFu) - 32768;
        h_x[i] = static_cast<float>(u) / 32768.0f;
    }

    std::vector<float> bias;
    if (with_bias) {
        bias.resize(N);
        for (int n = 0; n < N; ++n) {
            const int32_t u = static_cast<int32_t>(splitmix64(rng) & 0xFFFFu) - 32768;
            bias[n] = static_cast<float>(u) / 32768.0f;
        }
    }

    std::vector<float> y0;
    if (beta != 0.0f) {
        y0.resize(static_cast<size_t>(B) * N);
        for (size_t i = 0; i < y0.size(); ++i) {
            const int32_t u = static_cast<int32_t>(splitmix64(rng) & 0xFFFFu) - 32768;
            y0[i] = static_cast<float>(u) / 32768.0f;
        }
    }

    // Reconstruct transformed W_t[I, N] and compute Y_ref = alpha * (H128( (H128(X * suh)) @ W_t ) * svh + bias) + beta * y0
    std::vector<float> x_rot;
    apply_suh_h128_rows(h_x.data(), suh.data(), B, I, x_rot);

    std::vector<float> y_ref(static_cast<size_t>(B) * N, 0.0f);
    for (int ti = 0; ti < i_tiles; ++ti) {
        for (int tn = 0; tn < n_tiles; ++tn) {
            const uint32_t* tile = trellis_words.data() +
                                   (static_cast<size_t>(ti) * n_tiles + tn) * tile_words;
            for (int pos = 0; pos < 256; ++pos) {
                const int lane = pos >> 3;
                const int pair = (pos >> 1) & 3;
                const int r_in = 2 * (lane & 3) + 8 * (pair & 1) + (pos & 1);
                const int c_out = (lane >> 2) + 8 * (pair >> 1);
                const uint16_t state = host_state(tile, K, pos);
                const float w = host_half(host_codebook(state, STRIX_CODEBOOK_MUL1));
                const int i_idx = ti * 16 + r_in;
                const int n_idx = tn * 16 + c_out;
                for (int b = 0; b < B; ++b) {
                    y_ref[static_cast<size_t>(b) * N + n_idx] +=
                        x_rot[static_cast<size_t>(b) * I + i_idx] * w;
                }
            }
        }
    }
    apply_h128_svh_rows(y_ref, svh.data(), B, N);
    if (with_bias) {
        for (int r = 0; r < B; ++r) {
            for (int c = 0; c < N; ++c) {
                y_ref[static_cast<size_t>(r) * N + c] += bias[c];
            }
        }
    }
    if (alpha != 1.0f || beta != 0.0f) {
        for (size_t i = 0; i < y_ref.size(); ++i) {
            y_ref[i] = alpha * y_ref[i] + (beta != 0.0f ? beta * y0[i] : 0.0f);
        }
    }

    // Prepare weights on GPU using zero-copy parts descriptor
    strix_exl3_parts_desc parts{};
    parts.struct_size = sizeof(parts);
    parts.abi_version = STRIX_TRELLIS_ABI_VERSION;
    parts.transport_version = STRIX_TRELLIS_TRANSPORT_VERSION;
    parts.bits_x2 = static_cast<uint32_t>(K) * 2u;
    parts.rows = static_cast<uint64_t>(N);
    parts.columns = static_cast<uint64_t>(I);
    parts.codebook = STRIX_CODEBOOK_MUL1;
    parts.marker = STRIX_EXL3_MARKER_MUL1;
    parts.trellis = {trellis_words.data(), trellis_words.size() * sizeof(uint32_t)};
    parts.suh = {suh.data(), suh.size() * sizeof(uint16_t)};
    parts.svh = {svh.data(), svh.size() * sizeof(uint16_t)};
    if (with_bias) {
        parts.bias = {bias.data(), bias.size() * sizeof(float)};
    }

    strix_stream stream{};
    stream.struct_size = sizeof(stream);
    stream.abi_version = STRIX_TRELLIS_ABI_VERSION;

    strix_weights weights = nullptr;
    strix_status rc = strix_weights_prepare_parts(ctx, &parts, &stream, &weights);
    if (rc != STRIX_SUCCESS) {
        std::fprintf(stderr, "FAIL prepare I=%d N=%d K=%d B=%d: %s\n", I, N, K, B, strix_status_string(rc));
        return false;
    }

    float* d_x = nullptr;
    float* d_y = nullptr;
    const size_t x_bytes = h_x.size() * sizeof(float);
    const size_t y_bytes = y_ref.size() * sizeof(float);
    if (hipMalloc(&d_x, x_bytes) != hipSuccess || hipMalloc(&d_y, y_bytes) != hipSuccess ||
        hipMemcpy(d_x, h_x.data(), x_bytes, hipMemcpyHostToDevice) != hipSuccess ||
        (beta != 0.0f && hipMemcpy(d_y, y0.data(), y_bytes, hipMemcpyHostToDevice) != hipSuccess)) {
        std::fprintf(stderr, "FAIL HIP alloc/copy\n");
        (void)hipFree(d_x);
        (void)hipFree(d_y);
        (void)strix_weights_destroy(weights);
        return false;
    }

    strix_matmul_desc desc{};
    strix_matmul_desc_init(&desc);
    desc.weights = weights;
    desc.input.data = d_x;
    desc.input.buffer_bytes = x_bytes;
    desc.input.rank = 2;
    desc.input.shape[0] = static_cast<uint64_t>(B);
    desc.input.shape[1] = static_cast<uint64_t>(I);
    desc.input.strides[0] = static_cast<uint64_t>(I);
    desc.input.strides[1] = 1;

    desc.output.data = d_y;
    desc.output.buffer_bytes = y_bytes;
    desc.output.rank = 2;
    desc.output.shape[0] = static_cast<uint64_t>(B);
    desc.output.shape[1] = static_cast<uint64_t>(N);
    desc.output.strides[0] = static_cast<uint64_t>(N);
    desc.output.strides[1] = 1;
    desc.alpha = alpha;
    desc.beta = beta;

    uint64_t ws_bytes = 0;
    rc = strix_matmul_workspace_bytes(ctx, &desc, &ws_bytes);
    if (rc != STRIX_SUCCESS) {
        std::fprintf(stderr, "FAIL workspace_bytes: %s\n", strix_status_string(rc));
        (void)hipFree(d_x);
        (void)hipFree(d_y);
        (void)strix_weights_destroy(weights);
        return false;
    }

    void* d_ws = nullptr;
    if (ws_bytes > 0 && hipMalloc(&d_ws, static_cast<size_t>(ws_bytes)) != hipSuccess) {
        std::fprintf(stderr, "FAIL hipMalloc(ws)\n");
        (void)hipFree(d_x);
        (void)hipFree(d_y);
        (void)strix_weights_destroy(weights);
        return false;
    }
    desc.workspace = d_ws;
    desc.workspace_bytes = ws_bytes;

    rc = use_gemm ? strix_gemm(ctx, &desc, &stream) : strix_gemv(ctx, &desc, &stream);
    if (rc != STRIX_SUCCESS) {
        std::fprintf(
            stderr,
            "FAIL %s I=%d N=%d K=%d B=%d: %s\n",
            use_gemm ? "gemm" : "gemv",
            I,
            N,
            K,
            B,
            strix_status_string(rc));
        (void)hipFree(d_ws);
        (void)hipFree(d_x);
        (void)hipFree(d_y);
        (void)strix_weights_destroy(weights);
        return false;
    }

    std::vector<float> h_y(y_ref.size(), 0.0f);
    if (hipDeviceSynchronize() != hipSuccess ||
        hipMemcpy(h_y.data(), d_y, y_bytes, hipMemcpyDeviceToHost) != hipSuccess) {
        std::fprintf(stderr, "FAIL HIP sync/copy back\n");
        (void)hipFree(d_ws);
        (void)hipFree(d_x);
        (void)hipFree(d_y);
        (void)strix_weights_destroy(weights);
        return false;
    }

    (void)hipFree(d_ws);
    (void)hipFree(d_x);
    (void)hipFree(d_y);
    (void)strix_weights_destroy(weights);

    double max_abs = 0.0;
    double dot = 0.0;
    double n1 = 0.0;
    double n2 = 0.0;
    for (size_t i = 0; i < h_y.size(); ++i) {
        const double a = h_y[i];
        const double b = y_ref[i];
        const double err = std::fabs(a - b);
        if (err > max_abs) max_abs = err;
        dot += a * b;
        n1 += a * a;
        n2 += b * b;
    }
    const double cos = dot / (std::sqrt(n1) * std::sqrt(n2) + 1e-30);
    const bool ok = (max_abs < 1e-2) && (cos > 0.9999);
    std::printf(
        "%s %s I=%4d N=%4d K=%d B=%2d bias=%d a=%.2f b=%.2f max_abs=%.3e cos=%.8f\n",
        ok ? "PASS" : "FAIL",
        use_gemm ? "gemm" : "gemv",
        I,
        N,
        K,
        B,
        with_bias ? 1 : 0,
        alpha,
        beta,
        max_abs,
        cos);
    return ok;
}

bool run_plan_case(strix_context ctx, int I, int N, int K, int B,
                   bool with_bias = false, float alpha = 1.0f, float beta = 0.0f,
                   bool test_graph = false) {
    uint64_t rng = 0xA5A50001ull ^ (static_cast<uint64_t>(I) << 24) ^
                   (static_cast<uint64_t>(N) << 12) ^ (static_cast<uint64_t>(K) << 4) ^
                   static_cast<uint64_t>(B);
    const int i_tiles = I / 16;
    const int n_tiles = N / 16;
    const size_t total_words = static_cast<size_t>(i_tiles) * n_tiles * static_cast<size_t>(K) * 8;

    std::vector<uint32_t> trellis_words(total_words);
    for (size_t i = 0; i < total_words; ++i) trellis_words[i] = static_cast<uint32_t>(splitmix64(rng));
    std::vector<uint16_t> suh(I), svh(N);
    for (int i = 0; i < I; ++i) {
        const float s = (splitmix64(rng) & 1u) ? 1.0f : -1.0f;
        suh[i] = float_to_half_bits(s * 0.25f);
    }
    for (int n = 0; n < N; ++n) {
        const float s = (splitmix64(rng) & 1u) ? 1.0f : -1.0f;
        svh[n] = float_to_half_bits(s * 0.25f);
    }

    std::vector<float> bias;
    if (with_bias) {
        bias.resize(N);
        for (int n = 0; n < N; ++n) {
            const int32_t u = static_cast<int32_t>(splitmix64(rng) & 0xFFFFu) - 32768;
            bias[n] = static_cast<float>(u) / 32768.0f;
        }
    }

    strix_exl3_parts_desc parts{};
    parts.struct_size = sizeof(parts);
    parts.abi_version = STRIX_TRELLIS_ABI_VERSION;
    parts.transport_version = STRIX_TRELLIS_TRANSPORT_VERSION;
    parts.bits_x2 = static_cast<uint32_t>(K) * 2u;
    parts.rows = static_cast<uint64_t>(N);
    parts.columns = static_cast<uint64_t>(I);
    parts.codebook = STRIX_CODEBOOK_MUL1;
    parts.marker = STRIX_EXL3_MARKER_MUL1;
    parts.trellis = {trellis_words.data(), trellis_words.size() * sizeof(uint32_t)};
    parts.suh = {suh.data(), suh.size() * sizeof(uint16_t)};
    parts.svh = {svh.data(), svh.size() * sizeof(uint16_t)};
    if (with_bias) {
        parts.bias = {bias.data(), bias.size() * sizeof(float)};
    }

    hipStream_t cap_stream = nullptr;
    if (test_graph && hipStreamCreate(&cap_stream) != hipSuccess) {
        std::fprintf(stderr, "FAIL hipStreamCreate for plan graph test\n");
        return false;
    }

    strix_stream stream{};
    stream.struct_size = sizeof(stream);
    stream.abi_version = STRIX_TRELLIS_ABI_VERSION;
    stream.hip_stream = cap_stream;

    strix_weights weights = nullptr;
    if (strix_weights_prepare_parts(ctx, &parts, &stream, &weights) != STRIX_SUCCESS) {
        std::fprintf(stderr, "FAIL plan prepare I=%d N=%d K=%d B=%d\n", I, N, K, B);
        if (cap_stream) (void)hipStreamDestroy(cap_stream);
        return false;
    }

    const size_t x_elems = static_cast<size_t>(B) * I;
    const size_t y_elems = static_cast<size_t>(B) * N;
    const size_t x_bytes = x_elems * sizeof(float);
    const size_t y_bytes = y_elems * sizeof(float);
    float* d_x = nullptr;
    float* d_y_gemv = nullptr;
    float* d_y_plan = nullptr;
    void* d_ws = nullptr;
    strix_linear_plan plan = nullptr;
    hipGraph_t graph = nullptr;
    hipGraphExec_t graph_exec = nullptr;
    bool ok = false;

    auto cleanup = [&]() {
        (void)hipDeviceSynchronize();
        if (graph_exec) (void)hipGraphExecDestroy(graph_exec);
        if (graph) (void)hipGraphDestroy(graph);
        if (plan) (void)strix_linear_plan_destroy(plan);
        if (d_ws) (void)hipFree(d_ws);
        if (d_x) (void)hipFree(d_x);
        if (d_y_gemv) (void)hipFree(d_y_gemv);
        if (d_y_plan) (void)hipFree(d_y_plan);
        if (weights) (void)strix_weights_destroy(weights);
        if (cap_stream) (void)hipStreamDestroy(cap_stream);
    };

    if (hipMalloc(&d_x, x_bytes) != hipSuccess ||
        hipMalloc(&d_y_gemv, y_bytes) != hipSuccess ||
        hipMalloc(&d_y_plan, y_bytes) != hipSuccess) {
        cleanup();
        return false;
    }

    strix_matmul_desc md_gemv{};
    strix_matmul_desc_init(&md_gemv);
    md_gemv.weights = weights;
    md_gemv.input.data = d_x;
    md_gemv.input.buffer_bytes = x_bytes;
    md_gemv.input.rank = 2;
    md_gemv.input.shape[0] = static_cast<uint64_t>(B);
    md_gemv.input.shape[1] = static_cast<uint64_t>(I);
    md_gemv.input.strides[0] = static_cast<uint64_t>(I);
    md_gemv.input.strides[1] = 1;
    md_gemv.output.data = d_y_gemv;
    md_gemv.output.buffer_bytes = y_bytes;
    md_gemv.output.rank = 2;
    md_gemv.output.shape[0] = static_cast<uint64_t>(B);
    md_gemv.output.shape[1] = static_cast<uint64_t>(N);
    md_gemv.output.strides[0] = static_cast<uint64_t>(N);
    md_gemv.output.strides[1] = 1;
    md_gemv.alpha = alpha;
    md_gemv.beta = beta;

    uint64_t ws_bytes = 0;
    if (strix_matmul_workspace_bytes(ctx, &md_gemv, &ws_bytes) != STRIX_SUCCESS) {
        cleanup();
        return false;
    }
    if (ws_bytes > 0 && hipMalloc(&d_ws, static_cast<size_t>(ws_bytes)) != hipSuccess) {
        cleanup();
        return false;
    }
    md_gemv.workspace = d_ws;
    md_gemv.workspace_bytes = ws_bytes;

    strix_matmul_desc md_plan = md_gemv;
    md_plan.output.data = d_y_plan;

    strix_status rc = strix_linear_plan_create(ctx, &md_plan, &stream, STRIX_OPERATION_GEMV, &plan);
    if (rc != STRIX_SUCCESS) {
        std::fprintf(stderr, "FAIL strix_linear_plan_create I=%d N=%d K=%d B=%d: %s\n",
                     I, N, K, B, strix_status_string(rc));
        cleanup();
        return false;
    }

    double max_abs = 0.0;
    ok = true;
    for (int iter = 0; iter < 2; ++iter) {
        std::vector<float> h_x(x_elems);
        for (size_t i = 0; i < x_elems; ++i) {
            const int32_t u = static_cast<int32_t>(splitmix64(rng) & 0xFFFFu) - 32768;
            h_x[i] = static_cast<float>(u) / 32768.0f;
        }
        if (beta != 0.0f) {
            std::vector<float> h_y0(y_elems);
            for (size_t i = 0; i < y_elems; ++i) {
                const int32_t u = static_cast<int32_t>(splitmix64(rng) & 0xFFFFu) - 32768;
                h_y0[i] = static_cast<float>(u) / 32768.0f;
            }
            if (hipMemcpyAsync(d_y_gemv, h_y0.data(), y_bytes, hipMemcpyHostToDevice, cap_stream) != hipSuccess ||
                hipMemcpyAsync(d_y_plan, h_y0.data(), y_bytes, hipMemcpyHostToDevice, cap_stream) != hipSuccess) {
                ok = false;
                break;
            }
        }
        if (hipMemcpyAsync(d_x, h_x.data(), x_bytes, hipMemcpyHostToDevice, cap_stream) != hipSuccess ||
            strix_gemv(ctx, &md_gemv, &stream) != STRIX_SUCCESS ||
            strix_linear_plan_submit(plan) != STRIX_SUCCESS ||
            (beta == 0.0f && strix_linear_plan_submit(plan) != STRIX_SUCCESS) ||
            hipStreamSynchronize(cap_stream) != hipSuccess) {
            ok = false;
            break;
        }
        std::vector<float> h_ref(y_elems, 0.0f), h_got(y_elems, 0.0f);
        if (hipMemcpy(h_ref.data(), d_y_gemv, y_bytes, hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(h_got.data(), d_y_plan, y_bytes, hipMemcpyDeviceToHost) != hipSuccess) {
            ok = false;
            break;
        }
        for (size_t i = 0; i < y_elems; ++i) {
            const double d = std::fabs(static_cast<double>(h_got[i]) - static_cast<double>(h_ref[i]));
            if (!std::isfinite(h_got[i]) || d > max_abs) max_abs = d;
            if (!std::isfinite(h_got[i]) || d > 0.0) ok = false;
        }
    }

    if (ok && test_graph) {
        if (hipStreamBeginCapture(cap_stream, hipStreamCaptureModeGlobal) != hipSuccess ||
            strix_linear_plan_submit(plan) != STRIX_SUCCESS ||
            hipStreamEndCapture(cap_stream, &graph) != hipSuccess ||
            hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0) != hipSuccess) {
            ok = false;
        }
        for (int iter = 0; ok && iter < 3; ++iter) {
            std::vector<float> h_x(x_elems);
            for (size_t i = 0; i < x_elems; ++i) {
                const int32_t u = static_cast<int32_t>(splitmix64(rng) & 0xFFFFu) - 32768;
                h_x[i] = static_cast<float>(u) / 32768.0f;
            }
            if (beta != 0.0f) {
                std::vector<float> h_y0(y_elems);
                for (size_t i = 0; i < y_elems; ++i) {
                    const int32_t u = static_cast<int32_t>(splitmix64(rng) & 0xFFFFu) - 32768;
                    h_y0[i] = static_cast<float>(u) / 32768.0f;
                }
                if (hipMemcpyAsync(d_y_gemv, h_y0.data(), y_bytes, hipMemcpyHostToDevice, cap_stream) != hipSuccess ||
                    hipMemcpyAsync(d_y_plan, h_y0.data(), y_bytes, hipMemcpyHostToDevice, cap_stream) != hipSuccess) {
                    ok = false;
                    break;
                }
            }
            if (hipMemcpyAsync(d_x, h_x.data(), x_bytes, hipMemcpyHostToDevice, cap_stream) != hipSuccess ||
                strix_gemv(ctx, &md_gemv, &stream) != STRIX_SUCCESS ||
                hipGraphLaunch(graph_exec, cap_stream) != hipSuccess ||
                hipStreamSynchronize(cap_stream) != hipSuccess) {
                ok = false;
                break;
            }
            std::vector<float> h_ref(y_elems, 0.0f), h_got(y_elems, 0.0f);
            if (hipMemcpy(h_ref.data(), d_y_gemv, y_bytes, hipMemcpyDeviceToHost) != hipSuccess ||
                hipMemcpy(h_got.data(), d_y_plan, y_bytes, hipMemcpyDeviceToHost) != hipSuccess) {
                ok = false;
                break;
            }
            for (size_t i = 0; i < y_elems; ++i) {
                const double d = std::fabs(static_cast<double>(h_got[i]) - static_cast<double>(h_ref[i]));
                if (!std::isfinite(h_got[i]) || d > max_abs) max_abs = d;
                if (!std::isfinite(h_got[i]) || d > 0.0) ok = false;
            }
        }
    }

    cleanup();
    std::printf("%s linear_plan I=%4d N=%4d K=%d B=%2d bias=%d a=%.2f b=%.2f graph=%d max_abs=%.3e\n",
                ok ? "PASS" : "FAIL", I, N, K, B, with_bias ? 1 : 0, alpha, beta,
                test_graph ? 1 : 0, max_abs);
    return ok;
}

// The draft head's candidate list after a draft pass against the exact logits: sorted, the right
// logit for each row, and none of the rescored groups holds a better row that is missing.
bool check_q1s_top_cands(const spule::kernels::Exl3Q1sHead& head,
                         const std::vector<float>& ref,
                         hipStream_t s,
                         float tol) {
    constexpr int kC = spule::kernels::Exl3Q1sHead::kTopCands;
    std::vector<spule::kernels::Q1sCand> got(kC);
    std::vector<int32_t> groups(static_cast<size_t>(head.n_groups));
    if (!spule::kernels::launch_exl3_q1s_top_cands(head, s) ||
        hipMemcpyAsync(got.data(), head.d_top_cands, got.size() * sizeof(got[0]),
                       hipMemcpyDeviceToHost, s) != hipSuccess ||
        hipMemcpyAsync(groups.data(), head.d_top_groups, groups.size() * sizeof(groups[0]),
                       hipMemcpyDeviceToHost, s) != hipSuccess ||
        hipStreamSynchronize(s) != hipSuccess) {
        std::fprintf(stderr, "FAIL q1s_top_cands launch or readback\n");
        return false;
    }
    std::vector<float> best;
    for (int32_t g : groups) {
        if (g < 0) continue;
        for (int r = 0; r < 128; ++r) best.push_back(ref[static_cast<size_t>(g) * 128 + r]);
    }
    std::sort(best.begin(), best.end(), std::greater<float>());
    const size_t want = std::min(best.size(), static_cast<size_t>(kC));
    std::vector<int32_t> seen;
    for (size_t i = 0; i < got.size(); ++i) {
        const auto& c = got[i];
        bool ok = false;
        if (i >= want) {
            ok = c.id == -1;
        } else if (c.id >= 0 && c.id < static_cast<int32_t>(ref.size())) {
            const bool sorted = i == 0 || c.logit < got[i - 1].logit ||
                                (c.logit == got[i - 1].logit && c.id > got[i - 1].id);
            const bool fresh = std::find(seen.begin(), seen.end(), c.id) == seen.end();
            ok = sorted && fresh && std::fabs(c.logit - ref[static_cast<size_t>(c.id)]) <= tol &&
                 std::fabs(c.logit - best[i]) <= tol;
            seen.push_back(c.id);
        }
        if (!ok) {
            std::fprintf(stderr, "FAIL q1s_top_cands #%zu: id=%d logit=%.5f (expected about %.5f)\n",
                         i, c.id, c.logit, i < want ? best[i] : 0.0f);
            return false;
        }
    }
    return true;
}

bool run_q1s_head_case(strix_context ctx, int I, int N, int K) {
    uint64_t rng = 0x51A50001ull ^ (static_cast<uint64_t>(I) << 20) ^
                   (static_cast<uint64_t>(N) << 6) ^ static_cast<uint64_t>(K);
    const int i_tiles = I / 16;
    const int n_tiles = N / 16;
    const size_t total_words = static_cast<size_t>(i_tiles) * n_tiles * static_cast<size_t>(K) * 8;
    std::vector<uint32_t> trellis_words(total_words);
    for (size_t i = 0; i < total_words; ++i) {
        trellis_words[i] = static_cast<uint32_t>(splitmix64(rng));
    }
    std::vector<uint16_t> suh(I), svh(N);
    for (int i = 0; i < I; ++i) {
        const float s = (splitmix64(rng) & 1u) ? 1.0f : -1.0f;
        suh[i] = float_to_half_bits(s * 0.25f);
    }
    for (int n = 0; n < N; ++n) {
        const float s = (splitmix64(rng) & 1u) ? 1.0f : -1.0f;
        svh[n] = float_to_half_bits(s * 0.25f);
    }

    strix_exl3_parts_desc parts{};
    parts.struct_size = sizeof(parts);
    parts.abi_version = STRIX_TRELLIS_ABI_VERSION;
    parts.transport_version = STRIX_TRELLIS_TRANSPORT_VERSION;
    parts.bits_x2 = static_cast<uint32_t>(K) * 2u;
    parts.rows = static_cast<uint64_t>(N);
    parts.columns = static_cast<uint64_t>(I);
    parts.codebook = STRIX_CODEBOOK_MUL1;
    parts.marker = STRIX_EXL3_MARKER_MUL1;
    parts.trellis = {trellis_words.data(), trellis_words.size() * sizeof(uint32_t)};
    parts.suh = {suh.data(), suh.size() * sizeof(uint16_t)};
    parts.svh = {svh.data(), svh.size() * sizeof(uint16_t)};

    hipStream_t s = nullptr;
    if (hipStreamCreate(&s) != hipSuccess) return false;
    strix_stream ss{};
    ss.struct_size = sizeof(ss);
    ss.abi_version = STRIX_TRELLIS_ABI_VERSION;
    ss.hip_stream = s;

    strix_weights w = nullptr;
    spule::kernels::Exl3Q1sHead head;
    float* d_x = nullptr;
    float* d_y = nullptr;
    int32_t* d_id = nullptr;
    float* d_prob = nullptr;
    void* d_ws = nullptr;
    hipGraph_t graph = nullptr;
    hipGraphExec_t graph_exec = nullptr;
    bool ok = false;

    auto cleanup = [&]() {
        (void)hipStreamSynchronize(s);
        if (graph_exec) (void)hipGraphExecDestroy(graph_exec);
        if (graph) (void)hipGraphDestroy(graph);
        head.release();
        if (d_ws) (void)hipFree(d_ws);
        if (d_x) (void)hipFree(d_x);
        if (d_y) (void)hipFree(d_y);
        if (d_id) (void)hipFree(d_id);
        if (d_prob) (void)hipFree(d_prob);
        if (w) (void)strix_weights_destroy(w);
        (void)hipStreamDestroy(s);
    };

    std::string err;
    if (strix_weights_prepare_parts(ctx, &parts, &ss, &w) != STRIX_SUCCESS ||
        !spule::kernels::build_exl3_q1s_head(w, s, head, err)) {
        std::fprintf(stderr, "FAIL q1s build I=%d N=%d K=%d: %s\n", I, N, K, err.c_str());
        cleanup();
        return false;
    }

    // Craft an input aligned strongly with one random target row so top-1 logit is sharply peaked.
    const int target_row = static_cast<int>(splitmix64(rng) % static_cast<uint64_t>(N));
    std::vector<float> h_x(I, 0.0f);
    std::vector<float> h_wrow_rot(I, 0.0f);
    const int tg = target_row / 128;
    const int tl = target_row % 128;
    for (int ti = 0; ti < i_tiles; ++ti) {
        std::vector<float> row_vals(16 * 128, 0.0f);
        for (int tn = 0; tn < 8; ++tn) {
            const uint32_t* tile = trellis_words.data() +
                                   (static_cast<size_t>(ti) * n_tiles + tg * 8 + tn) * (static_cast<size_t>(K) * 8);
            for (int pos = 0; pos < 256; ++pos) {
                const int lane = pos >> 3;
                const int pair = (pos >> 1) & 3;
                const int r_in = 2 * (lane & 3) + 8 * (pair & 1) + (pos & 1);
                const int c_out = (lane >> 2) + 8 * (pair >> 1);
                const uint16_t state = host_state(tile, K, pos);
                row_vals[static_cast<size_t>(r_in) * 128 + tn * 16 + c_out] =
                    host_half(host_codebook(state, STRIX_CODEBOOK_MUL1));
            }
        }
        for (int r = 0; r < 16; ++r) {
            host_hadamard128(&row_vals[static_cast<size_t>(r) * 128]);
            h_wrow_rot[static_cast<size_t>(ti) * 16 + r] =
                row_vals[static_cast<size_t>(r) * 128 + tl] * host_half(svh[target_row]);
        }
    }
    for (int blk = 0; blk < I; blk += 128) {
        host_hadamard128(&h_wrow_rot[blk]);
    }
    for (int i = 0; i < I; ++i) {
        h_x[i] = h_wrow_rot[i] / host_half(suh[i]);
    }

    const size_t x_bytes = static_cast<size_t>(I) * sizeof(float);
    const size_t y_bytes = static_cast<size_t>(N) * sizeof(float);
    if (hipMalloc(&d_x, x_bytes) != hipSuccess ||
        hipMalloc(&d_y, y_bytes) != hipSuccess ||
        hipMalloc(&d_id, sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_prob, sizeof(float)) != hipSuccess) {
        cleanup();
        return false;
    }

    strix_matmul_desc md{};
    strix_matmul_desc_init(&md);
    md.weights = w;
    md.input.data = d_x;
    md.input.buffer_bytes = x_bytes;
    md.input.rank = 2;
    md.input.shape[0] = 1;
    md.input.shape[1] = static_cast<uint64_t>(I);
    md.input.strides[0] = static_cast<uint64_t>(I);
    md.input.strides[1] = 1;
    md.output.data = d_y;
    md.output.buffer_bytes = y_bytes;
    md.output.rank = 2;
    md.output.shape[0] = 1;
    md.output.shape[1] = static_cast<uint64_t>(N);
    md.output.strides[0] = static_cast<uint64_t>(N);
    md.output.strides[1] = 1;
    uint64_t ws_bytes = 0;
    if (strix_matmul_workspace_bytes(ctx, &md, &ws_bytes) != STRIX_SUCCESS ||
        (ws_bytes > 0 && hipMalloc(&d_ws, static_cast<size_t>(ws_bytes)) != hipSuccess)) {
        cleanup();
        return false;
    }
    md.workspace = d_ws;
    md.workspace_bytes = ws_bytes;

    // Capture Q1S draft head into a HIP graph and replay 3 times against exact strix_gemv.
    if (hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal) != hipSuccess ||
        !spule::kernels::launch_exl3_q1s_draft_head(head, d_x, d_id, d_prob, s) ||
        hipStreamEndCapture(s, &graph) != hipSuccess ||
        hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0) != hipSuccess) {
        std::fprintf(stderr, "FAIL q1s HIP graph capture\n");
        cleanup();
        return false;
    }

    ok = true;
    int32_t last_got_id = -1;
    float last_got_prob = 0.0f;
    float last_ref_prob = 0.0f;
    for (int rep = 0; rep < 3; ++rep) {
        std::vector<float> h_xr = h_x;
        for (int i = 0; i < I; ++i) {
            const float noise = (static_cast<float>(static_cast<int32_t>(splitmix64(rng) & 0xFFFFu) - 32768) / 32768.0f) * 0.01f;
            h_xr[i] += noise;
        }
        int32_t got_id = -1;
        float got_prob = 0.0f;
        std::vector<float> h_ref(N, 0.0f);
        if (hipMemcpyAsync(d_x, h_xr.data(), x_bytes, hipMemcpyHostToDevice, s) != hipSuccess ||
            strix_gemv(ctx, &md, &ss) != STRIX_SUCCESS ||
            hipGraphLaunch(graph_exec, s) != hipSuccess ||
            hipMemcpyAsync(&got_id, d_id, sizeof(int32_t), hipMemcpyDeviceToHost, s) != hipSuccess ||
            hipMemcpyAsync(&got_prob, d_prob, sizeof(float), hipMemcpyDeviceToHost, s) != hipSuccess ||
            hipMemcpyAsync(h_ref.data(), d_y, y_bytes, hipMemcpyDeviceToHost, s) != hipSuccess ||
            hipStreamSynchronize(s) != hipSuccess) {
            ok = false;
            break;
        }
        int ref_id = 0;
        float ref_max = h_ref[0];
        for (int n = 1; n < N; ++n) {
            if (h_ref[n] > ref_max) {
                ref_max = h_ref[n];
                ref_id = n;
            }
        }
        double expsum = 0.0;
        for (int n = 0; n < N; ++n) expsum += std::exp(static_cast<double>(h_ref[n]) - ref_max);
        const float ref_prob = static_cast<float>(1.0 / expsum);
        last_got_id = got_id;
        last_got_prob = got_prob;
        last_ref_prob = ref_prob;
        if (ref_id != target_row || got_id != ref_id || !std::isfinite(got_prob) ||
            std::fabs(got_prob - ref_prob) > 0.05f) {
            std::fprintf(stderr, "FAIL q1s rep=%d target=%d ref=%d got=%d prob=%.4f ref_prob=%.4f\n",
                         rep, target_row, ref_id, got_id, got_prob, ref_prob);
            ok = false;
            break;
        }
        if (!check_q1s_top_cands(head, h_ref, s, 1e-3f * std::max(1.0f, std::fabs(ref_max)))) {
            ok = false;
            break;
        }
    }
    float mod_got_prob = 0.0f;
    float mod_ref_prob = 0.0f;
    if (ok) {
        // Bisect an input scale so full-vocab exact top-1 probability lands near 0.35.
        std::vector<float> h_base_logits(N, 0.0f);
        if (hipMemcpyAsync(d_x, h_x.data(), x_bytes, hipMemcpyHostToDevice, s) != hipSuccess ||
            strix_gemv(ctx, &md, &ss) != STRIX_SUCCESS ||
            hipMemcpyAsync(h_base_logits.data(), d_y, y_bytes, hipMemcpyDeviceToHost, s) != hipSuccess ||
            hipStreamSynchronize(s) != hipSuccess) {
            ok = false;
        } else {
            int base_id = 0;
            float base_max = h_base_logits[0];
            for (int n = 1; n < N; ++n) {
                if (h_base_logits[n] > base_max) {
                    base_max = h_base_logits[n];
                    base_id = n;
                }
            }
            auto prob_at = [&](float sc) -> float {
                double expsum = 0.0;
                for (int n = 0; n < N; ++n) {
                    expsum += std::exp(static_cast<double>(sc) * (h_base_logits[n] - base_max));
                }
                return static_cast<float>(1.0 / expsum);
            };
            float lo = 0.0f, hi = 1.0f;
            while (prob_at(hi) < 0.35f && hi < 64.0f) hi *= 2.0f;
            for (int it = 0; it < 32; ++it) {
                const float mid = 0.5f * (lo + hi);
                if (prob_at(mid) < 0.35f) lo = mid;
                else hi = mid;
            }
            const float mod_scale = 0.5f * (lo + hi);
            std::vector<float> h_xm(I);
            for (int i = 0; i < I; ++i) h_xm[i] = h_x[i] * mod_scale;
            int32_t got_id = -1;
            float got_prob = 0.0f;
            std::vector<float> h_ref(N, 0.0f);
            if (hipMemcpyAsync(d_x, h_xm.data(), x_bytes, hipMemcpyHostToDevice, s) != hipSuccess ||
                strix_gemv(ctx, &md, &ss) != STRIX_SUCCESS ||
                hipGraphLaunch(graph_exec, s) != hipSuccess ||
                hipMemcpyAsync(&got_id, d_id, sizeof(int32_t), hipMemcpyDeviceToHost, s) != hipSuccess ||
                hipMemcpyAsync(&got_prob, d_prob, sizeof(float), hipMemcpyDeviceToHost, s) != hipSuccess ||
                hipMemcpyAsync(h_ref.data(), d_y, y_bytes, hipMemcpyDeviceToHost, s) != hipSuccess ||
                hipStreamSynchronize(s) != hipSuccess) {
                ok = false;
            } else {
                int ref_id = 0;
                float ref_max = h_ref[0];
                for (int n = 1; n < N; ++n) {
                    if (h_ref[n] > ref_max) {
                        ref_max = h_ref[n];
                        ref_id = n;
                    }
                }
                double expsum = 0.0;
                for (int n = 0; n < N; ++n) expsum += std::exp(static_cast<double>(h_ref[n]) - ref_max);
                const float ref_prob = static_cast<float>(1.0 / expsum);
                mod_got_prob = got_prob;
                mod_ref_prob = ref_prob;
                if (ref_id != base_id || ref_prob < 0.05f || ref_prob > 0.70f ||
                    got_id != ref_id || !std::isfinite(got_prob) ||
                    std::fabs(got_prob - ref_prob) > 0.12f) {
                    std::fprintf(stderr, "FAIL q1s_mod scale=%.4f ref=%d got=%d prob=%.4f ref_prob=%.4f\n",
                                 mod_scale, ref_id, got_id, got_prob, ref_prob);
                    ok = false;
                }
                ok = ok && check_q1s_top_cands(head, h_ref, s,
                                               1e-3f * std::max(1.0f, std::fabs(ref_max)));
            }
        }
    }
    cleanup();
    std::printf("%s q1s_head I=%4d N=%5d K=%d id=%d prob=%.4f ref_prob=%.4f mod_prob=%.4f mod_ref=%.4f\n",
                ok ? "PASS" : "FAIL", I, N, K, last_got_id, last_got_prob, last_ref_prob,
                mod_got_prob, mod_ref_prob);
    return ok;
}

bool run_q1s_edge_cases(strix_context ctx) {
    hipStream_t s = nullptr;
    if (hipStreamCreate(&s) != hipSuccess) return false;
    strix_stream ss{};
    ss.struct_size = sizeof(ss);
    ss.abi_version = STRIX_TRELLIS_ABI_VERSION;
    ss.hip_stream = s;

    auto check_ineligible = [&](const char* label, int I, int N, int K, bool with_bias) -> bool {
        const size_t tw = static_cast<size_t>(I / 16) * (N / 16) * static_cast<size_t>(K) * 8;
        std::vector<uint32_t> trellis(tw, 0x12345678u);
        std::vector<uint16_t> suh(I, float_to_half_bits(0.25f));
        std::vector<uint16_t> svh(N, float_to_half_bits(0.25f));
        std::vector<float> bias(with_bias ? static_cast<size_t>(N) : 0u, 0.1f);
        strix_exl3_parts_desc parts{};
        parts.struct_size = sizeof(parts);
        parts.abi_version = STRIX_TRELLIS_ABI_VERSION;
        parts.transport_version = STRIX_TRELLIS_TRANSPORT_VERSION;
        parts.bits_x2 = static_cast<uint32_t>(K) * 2u;
        parts.rows = static_cast<uint64_t>(N);
        parts.columns = static_cast<uint64_t>(I);
        parts.codebook = STRIX_CODEBOOK_MUL1;
        parts.marker = STRIX_EXL3_MARKER_MUL1;
        parts.trellis = {trellis.data(), trellis.size() * sizeof(uint32_t)};
        parts.suh = {suh.data(), suh.size() * sizeof(uint16_t)};
        parts.svh = {svh.data(), svh.size() * sizeof(uint16_t)};
        if (with_bias) {
            parts.bias = {bias.data(), bias.size() * sizeof(float)};
        }
        strix_weights w = nullptr;
        if (strix_weights_prepare_parts(ctx, &parts, &ss, &w) != STRIX_SUCCESS) {
            std::fprintf(stderr, "FAIL q1s_inelig prepare %s\n", label);
            return false;
        }
        spule::kernels::Exl3Q1sHead head;
        std::string err = "stale";
        bool oom = true;
        const bool built = spule::kernels::build_exl3_q1s_head(w, s, head, err, &oom);
        head.release();
        (void)strix_weights_destroy(w);
        const bool ok = !built && err.empty() && !oom;
        std::printf("%s q1s_ineligible (%s)\n", ok ? "PASS" : "FAIL", label);
        return ok;
    };

    bool ok = true;
    ok &= check_ineligible("bias!=nullptr", 512, 256, 4, true);
    ok &= check_ineligible("K=1", 512, 256, 1, false);
    ok &= check_ineligible("I=8192", 8192, 256, 4, false);
    ok &= check_ineligible("I=6272", 6272, 256, 4, false);

    // Degenerate inputs (all-zero and all-NaN d_h) must stay finite and in-bounds.
    if (ok) {
        const int I = 512, N = 256, K = 4;
        const size_t tw = static_cast<size_t>(I / 16) * (N / 16) * static_cast<size_t>(K) * 8;
        uint64_t rng = 0xDE6E4A7E0001ull;
        std::vector<uint32_t> trellis(tw);
        for (size_t i = 0; i < tw; ++i) trellis[i] = static_cast<uint32_t>(splitmix64(rng));
        std::vector<uint16_t> suh(I, float_to_half_bits(0.25f));
        std::vector<uint16_t> svh(N, float_to_half_bits(0.25f));
        strix_exl3_parts_desc parts{};
        parts.struct_size = sizeof(parts);
        parts.abi_version = STRIX_TRELLIS_ABI_VERSION;
        parts.transport_version = STRIX_TRELLIS_TRANSPORT_VERSION;
        parts.bits_x2 = static_cast<uint32_t>(K) * 2u;
        parts.rows = static_cast<uint64_t>(N);
        parts.columns = static_cast<uint64_t>(I);
        parts.codebook = STRIX_CODEBOOK_MUL1;
        parts.marker = STRIX_EXL3_MARKER_MUL1;
        parts.trellis = {trellis.data(), trellis.size() * sizeof(uint32_t)};
        parts.suh = {suh.data(), suh.size() * sizeof(uint16_t)};
        parts.svh = {svh.data(), svh.size() * sizeof(uint16_t)};

        strix_weights w = nullptr;
        spule::kernels::Exl3Q1sHead head;
        std::string err;
        bool oom = false;
        float* d_h = nullptr;
        int32_t* d_id = nullptr;
        float* d_prob = nullptr;
        if (strix_weights_prepare_parts(ctx, &parts, &ss, &w) != STRIX_SUCCESS ||
            !spule::kernels::build_exl3_q1s_head(w, s, head, err, &oom) ||
            hipMalloc(&d_h, static_cast<size_t>(I) * sizeof(float)) != hipSuccess ||
            hipMalloc(&d_id, sizeof(int32_t)) != hipSuccess ||
            hipMalloc(&d_prob, sizeof(float)) != hipSuccess) {
            ok = false;
        } else {
            for (int mode = 0; mode < 2; ++mode) {
                std::vector<float> h_in(I, mode == 0 ? 0.0f : std::numeric_limits<float>::quiet_NaN());
                int32_t got_id = -1;
                float got_prob = -1.0f;
                std::vector<spule::kernels::Q1sCand> cands(spule::kernels::Exl3Q1sHead::kTopCands);
                if (hipMemcpyAsync(d_h, h_in.data(), h_in.size() * sizeof(float),
                                   hipMemcpyHostToDevice, s) != hipSuccess ||
                    !spule::kernels::launch_exl3_q1s_draft_head(head, d_h, d_id, d_prob, s) ||
                    !spule::kernels::launch_exl3_q1s_top_cands(head, s) ||
                    hipMemcpyAsync(cands.data(), head.d_top_cands, cands.size() * sizeof(cands[0]),
                                   hipMemcpyDeviceToHost, s) != hipSuccess ||
                    hipMemcpyAsync(&got_id, d_id, sizeof(int32_t), hipMemcpyDeviceToHost, s) != hipSuccess ||
                    hipMemcpyAsync(&got_prob, d_prob, sizeof(float), hipMemcpyDeviceToHost, s) != hipSuccess ||
                    hipStreamSynchronize(s) != hipSuccess) {
                    ok = false;
                    break;
                }
                // Equal logits come in row order; NaN rows are no candidates.
                bool cands_ok = true;
                for (int i = 0; i < static_cast<int>(cands.size()); ++i) {
                    cands_ok &= mode == 0 ? cands[i].id == i && cands[i].logit == 0.0f
                                          : cands[i].id == -1;
                }
                const bool mode_ok = got_id >= 0 && got_id < N && cands_ok &&
                                     std::isfinite(got_prob) && got_prob >= 0.0f && got_prob <= 1.0f;
                if (!mode_ok) {
                    std::fprintf(stderr, "FAIL q1s_degen mode=%d id=%d prob=%.6f\n", mode, got_id, got_prob);
                    ok = false;
                }
            }
        }
        (void)hipStreamSynchronize(s);
        head.release();
        if (d_h) (void)hipFree(d_h);
        if (d_id) (void)hipFree(d_id);
        if (d_prob) (void)hipFree(d_prob);
        if (w) (void)strix_weights_destroy(w);
        std::printf("%s q1s_degenerate (zero/NaN d_h)\n", ok ? "PASS" : "FAIL");
    }

    (void)hipStreamDestroy(s);
    return ok;
}

// ---- Grouped fused_both launch and fused-input completion prologues ----

struct SynthWeights {
    strix_weights handle = nullptr;
    strix_trellis::DeviceWeights dw{};
};

void destroy_synth(SynthWeights& s) {
    if (s.handle) (void)strix_weights_destroy(s.handle);
    s.handle = nullptr;
}

bool make_synth_weights(strix_context ctx, int I, int N, int K, uint64_t seed, bool with_bias,
                        SynthWeights& out) {
    uint64_t rng = seed;
    const size_t total_words = static_cast<size_t>(I / 16) * static_cast<size_t>(N / 16) *
                               static_cast<size_t>(K) * 8;
    std::vector<uint32_t> trellis_words(total_words);
    for (auto& w : trellis_words) w = static_cast<uint32_t>(splitmix64(rng));
    std::vector<uint16_t> suh(I), svh(N);
    for (int i = 0; i < I; ++i) {
        const float s = (splitmix64(rng) & 1u) ? 1.0f : -1.0f;
        const float mag = 0.75f + 0.5f * static_cast<float>(splitmix64(rng) & 255u) / 255.0f;
        suh[i] = float_to_half_bits(s * mag * 0.25f);
    }
    for (int n = 0; n < N; ++n) {
        const float s = (splitmix64(rng) & 1u) ? 1.0f : -1.0f;
        const float mag = 0.75f + 0.5f * static_cast<float>(splitmix64(rng) & 255u) / 255.0f;
        svh[n] = float_to_half_bits(s * mag * 0.25f);
    }
    std::vector<float> bias;
    if (with_bias) {
        bias.resize(N);
        for (int n = 0; n < N; ++n) {
            const int32_t u = static_cast<int32_t>(splitmix64(rng) & 0xFFFFu) - 32768;
            bias[n] = static_cast<float>(u) / 32768.0f;
        }
    }

    strix_exl3_parts_desc parts{};
    parts.struct_size = sizeof(parts);
    parts.abi_version = STRIX_TRELLIS_ABI_VERSION;
    parts.transport_version = STRIX_TRELLIS_TRANSPORT_VERSION;
    parts.bits_x2 = static_cast<uint32_t>(K) * 2u;
    parts.rows = static_cast<uint64_t>(N);
    parts.columns = static_cast<uint64_t>(I);
    parts.codebook = STRIX_CODEBOOK_MUL1;
    parts.marker = STRIX_EXL3_MARKER_MUL1;
    parts.trellis = {trellis_words.data(), trellis_words.size() * sizeof(uint32_t)};
    parts.suh = {suh.data(), suh.size() * sizeof(uint16_t)};
    parts.svh = {svh.data(), svh.size() * sizeof(uint16_t)};
    if (with_bias) parts.bias = {bias.data(), bias.size() * sizeof(float)};

    strix_stream stream{};
    stream.struct_size = sizeof(stream);
    stream.abi_version = STRIX_TRELLIS_ABI_VERSION;
    stream.hip_stream = nullptr;
    const bool ok = strix_weights_prepare_parts(ctx, &parts, &stream, &out.handle) == STRIX_SUCCESS &&
                    hipDeviceSynchronize() == hipSuccess &&
                    strix_trellis::get_device_weights(out.handle, out.dw);
    if (!ok) destroy_synth(out);
    return ok;
}

std::vector<float> random_floats(uint64_t& rng, size_t n, float scale) {
    std::vector<float> v(n);
    for (auto& x : v) {
        const int32_t u = static_cast<int32_t>(splitmix64(rng) & 0xFFFFu) - 32768;
        x = scale * static_cast<float>(u) / 32768.0f;
    }
    return v;
}

struct DevBuf {
    void* p = nullptr;
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() {
        if (p) (void)hipFree(p);
    }
    bool alloc(size_t bytes) { return hipMalloc(&p, bytes == 0 ? 256 : bytes) == hipSuccess; }
    float* f() const { return static_cast<float*>(p); }
};

// Output buffers carry a guard band and are filled with an all-ones pattern (a NaN) before
// every launch: unwritten outputs fail the finiteness checks, stray writes break the guard.
constexpr size_t kGuardFloats = 64;

bool fill_marker(float* d, size_t n) {
    return hipMemset(d, 0xFF, n * sizeof(float)) == hipSuccess;
}

// True when the n_marker floats after d[n] still hold the fill_marker pattern.
bool marker_intact(const float* d, size_t n, size_t n_marker) {
    std::vector<uint32_t> h(n_marker, 0u);
    if (hipMemcpy(h.data(), d + n, n_marker * sizeof(uint32_t), hipMemcpyDeviceToHost) != hipSuccess) {
        return false;
    }
    for (uint32_t v : h) {
        if (v != 0xFFFFFFFFu) return false;
    }
    return true;
}

bool to_host(const float* d, size_t n, std::vector<float>& h) {
    h.assign(n, 0.0f);
    return hipMemcpy(h.data(), d, n * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess;
}

bool to_device(float* d, const std::vector<float>& h) {
    return hipMemcpy(d, h.data(), h.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b, bool& finite) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) finite = false;
        const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > m) m = d;
    }
    return m;
}

// Public strix_gemv (the production path, validated against the host reference by run_case).
bool public_gemv(strix_context ctx, strix_weights w, float* d_x, float* d_y, int B, int I, int N) {
    strix_matmul_desc md{};
    strix_matmul_desc_init(&md);
    md.weights = w;
    md.input.data = d_x;
    md.input.buffer_bytes = static_cast<size_t>(B) * I * sizeof(float);
    md.input.rank = 2;
    md.input.shape[0] = static_cast<uint64_t>(B);
    md.input.shape[1] = static_cast<uint64_t>(I);
    md.input.strides[0] = static_cast<uint64_t>(I);
    md.input.strides[1] = 1;
    md.output.data = d_y;
    md.output.buffer_bytes = static_cast<size_t>(B) * N * sizeof(float);
    md.output.rank = 2;
    md.output.shape[0] = static_cast<uint64_t>(B);
    md.output.shape[1] = static_cast<uint64_t>(N);
    md.output.strides[0] = static_cast<uint64_t>(N);
    md.output.strides[1] = 1;
    md.alpha = 1.0f;
    md.beta = 0.0f;
    uint64_t ws_bytes = 0;
    if (strix_matmul_workspace_bytes(ctx, &md, &ws_bytes) != STRIX_SUCCESS) return false;
    DevBuf ws;
    if (ws_bytes > 0 && !ws.alloc(static_cast<size_t>(ws_bytes))) return false;
    md.workspace = ws_bytes > 0 ? ws.p : nullptr;
    md.workspace_bytes = ws_bytes;
    strix_stream stream{};
    stream.struct_size = sizeof(stream);
    stream.abi_version = STRIX_TRELLIS_ABI_VERSION;
    stream.hip_stream = nullptr;
    return strix_gemv(ctx, &md, &stream) == STRIX_SUCCESS && hipDeviceSynchronize() == hipSuccess;
}

// One grouped launch must reproduce, bit for bit, the same matrix launched alone (block
// offsets) and the single-matrix fused_both kernel (shared body), and match the production
// path within the run_case tolerance for outputs fused_both does not serve on its own.
bool run_group_case(strix_context ctx, int I, const std::vector<int>& outs, int K, int rows,
                    int bias_index = -1) {
    constexpr int kMax = strix_trellis::kFusedBothGroupMax;
    const int count = static_cast<int>(outs.size());
    if (count < 1 || count > kMax) return false;
    uint64_t rng = 0xC0FFEE00ull ^ (static_cast<uint64_t>(I) << 20) ^
                   (static_cast<uint64_t>(K) << 8) ^ (static_cast<uint64_t>(count) << 4) ^
                   static_cast<uint64_t>(rows);
    SynthWeights sw[kMax];
    DevBuf d_x, y_group[kMax], y_other[kMax];
    size_t n_out[kMax] = {};
    bool ok = true;
    for (int i = 0; ok && i < count; ++i) {
        n_out[i] = static_cast<size_t>(rows) * outs[i];
        const size_t y_bytes = (n_out[i] + kGuardFloats) * sizeof(float);
        ok = make_synth_weights(ctx, I, outs[i], K, rng ^ (0x10000ull * (i + 1)), i == bias_index, sw[i]) &&
             y_group[i].alloc(y_bytes) && y_other[i].alloc(y_bytes) &&
             fill_marker(y_group[i].f(), n_out[i] + kGuardFloats);
    }
    const std::vector<float> h_x = random_floats(rng, static_cast<size_t>(rows) * I, 1.0f);
    ok = ok && d_x.alloc(h_x.size() * sizeof(float)) && to_device(d_x.f(), h_x);

    const strix_trellis::DeviceWeights* wp[kMax] = {};
    float* ys[kMax] = {};
    for (int i = 0; i < count; ++i) {
        wp[i] = &sw[i].dw;
        ys[i] = y_group[i].f();
    }
    if (ok && !strix_trellis::fused_both_group_eligible(wp, ys, count, d_x.f(), rows)) {
        std::fprintf(stderr, "FAIL fused_both_group not eligible I=%d K=%d rows=%d\n", I, K, rows);
        ok = false;
    }
    ok = ok && strix_trellis::launch_fused_both_group(wp, ys, count, d_x.f(), rows, nullptr) == hipSuccess &&
         hipDeviceSynchronize() == hipSuccess;
    for (int i = 0; ok && i < count; ++i) {
        if (!marker_intact(y_group[i].f(), n_out[i], kGuardFloats)) {
            std::fprintf(stderr, "FAIL fused_both_group wrote past output %d\n", i);
            ok = false;
        }
    }

    double max_alone = 0.0, max_single = 0.0, max_public = 0.0, min_cos = 1.0;
    for (int i = 0; ok && i < count; ++i) {
        const size_t n = n_out[i];
        std::vector<float> h_group, h_other;
        const strix_trellis::DeviceWeights* alone_w[1] = {wp[i]};
        float* alone_y[1] = {y_other[i].f()};
        ok = to_host(y_group[i].f(), n, h_group) && fill_marker(y_other[i].f(), n + kGuardFloats) &&
             strix_trellis::launch_fused_both_group(alone_w, alone_y, 1, d_x.f(), rows, nullptr) == hipSuccess &&
             hipDeviceSynchronize() == hipSuccess && to_host(y_other[i].f(), n, h_other) &&
             marker_intact(y_other[i].f(), n, kGuardFloats);
        if (!ok) break;
        bool finite = true;
        const double d_alone = max_abs_diff(h_group, h_other, finite);
        if (d_alone > max_alone) max_alone = d_alone;
        if (!finite || d_alone > 0.0) ok = false;

        if (outs[i] >= 4608) {
            ok = ok && fill_marker(y_other[i].f(), n + kGuardFloats) &&
                 strix_trellis::launch_fused_both_trusted(*wp[i], d_x.f(), y_other[i].f(), rows, false,
                                                          nullptr, 1.0f, 0.0f) == hipSuccess &&
                 hipDeviceSynchronize() == hipSuccess && to_host(y_other[i].f(), n, h_other);
            if (!ok) break;
            const double d_single = max_abs_diff(h_group, h_other, finite);
            if (d_single > max_single) max_single = d_single;
            if (!finite || d_single > 0.0) ok = false;
        }

        ok = ok && public_gemv(ctx, sw[i].handle, d_x.f(), y_other[i].f(), rows, I, outs[i]) &&
             to_host(y_other[i].f(), n, h_other);
        if (!ok) break;
        double dot = 0.0, n1 = 0.0, n2 = 0.0;
        for (size_t j = 0; j < n; ++j) {
            dot += static_cast<double>(h_group[j]) * h_other[j];
            n1 += static_cast<double>(h_group[j]) * h_group[j];
            n2 += static_cast<double>(h_other[j]) * h_other[j];
        }
        const double cos = dot / (std::sqrt(n1) * std::sqrt(n2) + 1e-30);
        const double d_public = max_abs_diff(h_group, h_other, finite);
        if (d_public > max_public) max_public = d_public;
        if (cos < min_cos) min_cos = cos;
        if (!finite || d_public >= 1e-2 || cos <= 0.9999) ok = false;
    }
    for (int i = 0; i < count; ++i) destroy_synth(sw[i]);
    std::printf("%s fused_both_group I=%4d count=%d K=%d B=%d bias=%d alone=%.1e single=%.1e "
                "public=%.3e cos=%.8f\n",
                ok ? "PASS" : "FAIL", I, count, K, rows, bias_index, max_alone, max_single,
                max_public, min_cos);
    return ok;
}

// The prologue variants must equal "standalone op kernel, then launch_linear_completed" bit for bit,
// eagerly and under HIP graph replay, and leave the completion counters at zero after every launch.
bool run_prologue_case(strix_context ctx, int I, int N, int K, int rows, int kind, float clamp,
                       float alpha = 1.0f, float beta = 0.0f, bool test_graph = false) {
    uint64_t rng = 0xBEEF0000ull ^ (static_cast<uint64_t>(I) << 24) ^ (static_cast<uint64_t>(N) << 8) ^
                   (static_cast<uint64_t>(K) << 4) ^ static_cast<uint64_t>(rows) ^
                   (static_cast<uint64_t>(kind) << 40);
    SynthWeights sw;
    bool ok = make_synth_weights(ctx, I, N, K, rng ^ 0xA0761D6478BD642Full, false, sw);
    const size_t x_n = static_cast<size_t>(rows) * I;
    const size_t y_n = static_cast<size_t>(rows) * N;
    size_t ws_bytes = 0, counter_words = 0;
    if (ok) {
        ws_bytes = strix_trellis::linear_workspace_bytes(sw.dw, rows);
        counter_words = strix_trellis::linear_completion_counters(sw.dw, rows, false);
        if (!strix_trellis::linear_prologue_eligible(sw.dw, rows) || ws_bytes == SIZE_MAX ||
            counter_words == 0) {
            std::fprintf(stderr, "FAIL linear_prologue not eligible I=%d N=%d K=%d rows=%d\n", I, N, K, rows);
            ok = false;
        }
    }
    DevBuf d_x, d_act, d_gate, d_norm, y_ref, y_got, ws_ref, ws_got, c_ref, c_got;
    ok = ok && d_x.alloc(x_n * sizeof(float)) && d_act.alloc(x_n * sizeof(float)) &&
         d_gate.alloc(x_n * sizeof(float)) && d_norm.alloc(static_cast<size_t>(I) * sizeof(float)) &&
         y_ref.alloc((y_n + kGuardFloats) * sizeof(float)) && y_got.alloc((y_n + kGuardFloats) * sizeof(float)) &&
         ws_ref.alloc(ws_bytes) && ws_got.alloc(ws_bytes) &&
         c_ref.alloc(counter_words * sizeof(uint32_t)) && c_got.alloc(counter_words * sizeof(uint32_t)) &&
         hipMemset(c_ref.p, 0, counter_words * sizeof(uint32_t)) == hipSuccess &&
         hipMemset(c_got.p, 0, counter_words * sizeof(uint32_t)) == hipSuccess;
    std::vector<float> h_norm(static_cast<size_t>(I));
    for (auto& v : h_norm) v = 0.5f + static_cast<float>(splitmix64(rng) & 1023u) / 1023.0f;
    ok = ok && to_device(d_norm.f(), h_norm);

    const float eps = 1e-5f;
    strix_trellis::FusedInputPrologue pro{};
    pro.kind = kind;
    pro.clamp = clamp;
    pro.gate = kind == strix_trellis::FusedInputPrologue::kGateRmsNorm64 ? d_gate.f() : nullptr;
    pro.norm = kind == strix_trellis::FusedInputPrologue::kGateRmsNorm64 ? d_norm.f() : nullptr;
    pro.eps = eps;
    uint32_t* const cnt_ref = static_cast<uint32_t*>(c_ref.p);
    uint32_t* const cnt_got = static_cast<uint32_t*>(c_got.p);
    double max_abs = 0.0;

    // Inputs span negative values and the tanh clamp region.
    auto new_inputs = [&]() -> bool {
        const std::vector<float> h_x =
            random_floats(rng, x_n, kind == strix_trellis::FusedInputPrologue::kReluSqr ? 4.0f : 2.0f);
        const std::vector<float> h_gate = random_floats(rng, x_n, 6.0f);
        return to_device(d_x.f(), h_x) && to_device(d_gate.f(), h_gate);
    };
    // beta == 0: unwritten outputs stay NaN. beta != 0: both outputs start from the same values.
    auto reset_outputs = [&]() -> bool {
        if (!fill_marker(y_ref.f(), y_n + kGuardFloats) || !fill_marker(y_got.f(), y_n + kGuardFloats)) {
            return false;
        }
        if (beta == 0.0f) return true;
        const std::vector<float> h_y0 = random_floats(rng, y_n, 1.0f);
        return to_device(y_ref.f(), h_y0) && to_device(y_got.f(), h_y0);
    };
    auto run_reference = [&](hipStream_t s) -> bool {
        if (kind == strix_trellis::FusedInputPrologue::kReluSqr) {
            if (!spule::kernels::launch_clamped_relu_sqr(d_x.f(), d_act.f(), x_n, clamp, s)) return false;
        } else if (hipMemcpyAsync(d_act.p, d_x.p, x_n * sizeof(float), hipMemcpyDeviceToDevice, s) != hipSuccess ||
                   !spule::kernels::launch_gdp_gate_rmsnorm(d_act.f(), d_gate.f(), d_norm.f(), rows, I / 64, 64,
                                                            eps, s)) {
            return false;
        }
        return strix_trellis::launch_linear_completed(sw.dw, d_act.f(), y_ref.f(), rows, ws_ref.p, cnt_ref, s,
                                                      alpha, beta, false) == hipSuccess;
    };
    auto compare = [&]() -> bool {
        std::vector<float> h_ref, h_got;
        if (!to_host(y_ref.f(), y_n, h_ref) || !to_host(y_got.f(), y_n, h_got) ||
            !marker_intact(y_ref.f(), y_n, kGuardFloats) || !marker_intact(y_got.f(), y_n, kGuardFloats)) {
            return false;
        }
        bool finite = true;
        const double d = max_abs_diff(h_ref, h_got, finite);
        if (d > max_abs) max_abs = d;
        return finite && d == 0.0;
    };

    for (int iter = 0; ok && iter < 3; ++iter) {
        ok = new_inputs() && reset_outputs() && run_reference(nullptr) &&
             strix_trellis::launch_linear_completed_prologue(sw.dw, d_x.f(), y_got.f(), rows, ws_got.p, cnt_got,
                                                             nullptr, alpha, beta, pro) == hipSuccess &&
             hipDeviceSynchronize() == hipSuccess && compare();
    }
    if (ok && test_graph) {
        hipStream_t s = nullptr;
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        ok = hipStreamCreate(&s) == hipSuccess &&
             hipStreamBeginCapture(s, hipStreamCaptureModeGlobal) == hipSuccess;
        if (ok) {
            const hipError_t launch_rc = strix_trellis::launch_linear_completed_prologue(
                sw.dw, d_x.f(), y_got.f(), rows, ws_got.p, cnt_got, s, alpha, beta, pro);
            const hipError_t capture_rc = hipStreamEndCapture(s, &graph);
            ok = launch_rc == hipSuccess && capture_rc == hipSuccess &&
                 hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess;
        }
        for (int iter = 0; ok && iter < 3; ++iter) {
            ok = new_inputs() && reset_outputs() && run_reference(s) && hipGraphLaunch(exec, s) == hipSuccess &&
                 hipStreamSynchronize(s) == hipSuccess && compare();
        }
        if (exec) (void)hipGraphExecDestroy(exec);
        if (graph) (void)hipGraphDestroy(graph);
        if (s) (void)hipStreamDestroy(s);
    }
    if (ok) {
        std::vector<uint32_t> h_c(counter_words);
        ok = hipMemcpy(h_c.data(), c_got.p, counter_words * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess;
        for (uint32_t c : h_c) {
            if (c != 0) ok = false;
        }
    }
    destroy_synth(sw);
    std::printf("%s linear_prologue kind=%d I=%4d N=%4d K=%d B=%d clamp=%.2f a=%.2f b=%.2f graph=%d "
                "max_abs=%.3e\n",
                ok ? "PASS" : "FAIL", kind, I, N, K, rows, clamp, alpha, beta, test_graph ? 1 : 0, max_abs);
    return ok;
}

// Shapes and requests outside the grouped / prologue envelopes must be refused before anything
// is launched: no output written, completion counters untouched.
bool run_group_prologue_rejects(strix_context ctx) {
    using strix_trellis::DeviceWeights;
    using strix_trellis::FusedInputPrologue;
    SynthWeights a, b, c, e, g, h;
    bool ok = make_synth_weights(ctx, 8192, 256, 4, 0x5151ull, false, a) &&
              make_synth_weights(ctx, 8192, 4608, 6, 0x5252ull, false, b) &&
              make_synth_weights(ctx, 2048, 4608, 4, 0x5353ull, false, c) &&
              make_synth_weights(ctx, 1536, 3072, 8, 0x5454ull, false, e) &&
              make_synth_weights(ctx, 2048, 256, 4, 0x5555ull, false, g) &&
              make_synth_weights(ctx, 512, 256, 4, 0x5656ull, false, h);
    const size_t x_floats = 4u * 8192u;
    const size_t y_floats = 4u * 4608u;
    // Sized for the largest output here, so even a wrongly accepted launch stays in bounds.
    const size_t cnt_words = static_cast<size_t>(4608 / 128) * 32;
    DevBuf d_x, d_y, d_ws, d_cnt;
    ok = ok && d_x.alloc(x_floats * sizeof(float)) && d_y.alloc(y_floats * sizeof(float)) &&
         d_ws.alloc(8u << 20) && d_cnt.alloc(cnt_words * sizeof(uint32_t)) &&
         hipMemset(d_x.p, 0, x_floats * sizeof(float)) == hipSuccess &&
         hipMemset(d_cnt.p, 0, cnt_words * sizeof(uint32_t)) == hipSuccess && fill_marker(d_y.f(), y_floats);
    bool rejects = ok;
    if (ok) {
        const DeviceWeights* one[1] = {&a.dw};
        const DeviceWeights* mixed_bits[2] = {&a.dw, &b.dw};
        const DeviceWeights* mixed_input[2] = {&g.dw, &a.dw};
        const DeviceWeights* with_null[2] = {&a.dw, nullptr};
        const DeviceWeights* small_input[1] = {&h.dw};
        const DeviceWeights* five[5] = {&a.dw, &a.dw, &a.dw, &a.dw, &a.dw};
        float* ys[5] = {d_y.f(), d_y.f(), d_y.f(), d_y.f(), d_y.f()};
        float* misaligned_y[1] = {reinterpret_cast<float*>(static_cast<char*>(d_y.p) + 2)};
        const float* misaligned_x = reinterpret_cast<const float*>(static_cast<char*>(d_x.p) + 2);
        // rows=4 at input 8192 exceeds the 48 KiB LDS budget; rows=2 fits.
        rejects &= !strix_trellis::fused_both_group_eligible(one, ys, 1, d_x.f(), 4);
        rejects &= strix_trellis::fused_both_group_eligible(one, ys, 1, d_x.f(), 2);
        rejects &= !strix_trellis::fused_both_group_eligible(mixed_bits, ys, 2, d_x.f(), 1);
        rejects &= !strix_trellis::fused_both_group_eligible(mixed_input, ys, 2, d_x.f(), 1);
        rejects &= !strix_trellis::fused_both_group_eligible(with_null, ys, 2, d_x.f(), 1);
        rejects &= !strix_trellis::fused_both_group_eligible(small_input, ys, 1, d_x.f(), 1);
        rejects &= !strix_trellis::fused_both_group_eligible(five, ys, 5, d_x.f(), 1);
        rejects &= !strix_trellis::fused_both_group_eligible(one, ys, 0, d_x.f(), 1);
        rejects &= !strix_trellis::fused_both_group_eligible(one, ys, 1, d_x.f(), 5);
        rejects &= !strix_trellis::fused_both_group_eligible(one, misaligned_y, 1, d_x.f(), 1);
        rejects &= !strix_trellis::fused_both_group_eligible(one, ys, 1, misaligned_x, 1);
        rejects &= strix_trellis::launch_fused_both_group(one, ys, 1, d_x.f(), 4, nullptr) == hipErrorInvalidValue;
        rejects &= strix_trellis::launch_fused_both_group(mixed_bits, ys, 2, d_x.f(), 1, nullptr) ==
                   hipErrorInvalidValue;

        // c qualifies for the single-matrix fused_both path, so it gets no prologue variant.
        strix_trellis::FusedBothLayout layout{};
        rejects &= strix_trellis::fused_both_layout(c.dw.input, c.dw.output, c.dw.bits, c.dw.codebook, 1, false,
                                                    c.dw.fused_both_capable, c.dw.trellis, d_x.f(), c.dw.suh,
                                                    c.dw.svh, c.dw.bias, d_y.f(), layout);
        uint32_t* cnt = static_cast<uint32_t*>(d_cnt.p);
        FusedInputPrologue relu{};
        relu.kind = FusedInputPrologue::kReluSqr;
        rejects &= !strix_trellis::linear_prologue_eligible(c.dw, 1);
        rejects &= strix_trellis::launch_linear_completed_prologue(c.dw, d_x.f(), d_y.f(), 1, d_ws.p, cnt, nullptr,
                                                                   1.0f, 0.0f, relu) == hipErrorNotSupported;

        // e is eligible; malformed requests for it must still be refused.
        rejects &= strix_trellis::linear_prologue_eligible(e.dw, 1);
        auto refuse = [&](const FusedInputPrologue& pro, void* ws, uint32_t* counters, int rows,
                          hipError_t expected) {
            return strix_trellis::launch_linear_completed_prologue(e.dw, d_x.f(), d_y.f(), rows, ws, counters,
                                                                   nullptr, 1.0f, 0.0f, pro) == expected;
        };
        FusedInputPrologue bad_kind = relu;
        bad_kind.kind = 0;
        rejects &= refuse(bad_kind, d_ws.p, cnt, 1, hipErrorInvalidValue);
        bad_kind.kind = 3;
        rejects &= refuse(bad_kind, d_ws.p, cnt, 1, hipErrorInvalidValue);
        FusedInputPrologue gate{};
        gate.kind = FusedInputPrologue::kGateRmsNorm64;
        gate.norm = d_x.f();
        rejects &= refuse(gate, d_ws.p, cnt, 1, hipErrorInvalidValue);  // no gate
        gate.gate = d_x.f();
        gate.norm = nullptr;
        rejects &= refuse(gate, d_ws.p, cnt, 1, hipErrorInvalidValue);  // no norm
        rejects &= refuse(relu, d_ws.p, nullptr, 1, hipErrorNotSupported);
        rejects &= refuse(relu, nullptr, cnt, 1, hipErrorNotSupported);
        rejects &= refuse(relu, d_ws.p, cnt, 5, hipErrorNotSupported);
        rejects &= hipDeviceSynchronize() == hipSuccess;

        rejects &= marker_intact(d_y.f(), 0, y_floats);
        std::vector<uint32_t> h_cnt(cnt_words, 1u);
        rejects &= hipMemcpy(h_cnt.data(), d_cnt.p, cnt_words * sizeof(uint32_t), hipMemcpyDeviceToHost) ==
                   hipSuccess;
        for (uint32_t v : h_cnt) rejects &= (v == 0u);
    }
    destroy_synth(a);
    destroy_synth(b);
    destroy_synth(c);
    destroy_synth(e);
    destroy_synth(g);
    destroy_synth(h);
    std::printf("%s fused_both_group / linear_prologue rejects\n", rejects ? "PASS" : "FAIL");
    return rejects;
}

// M5.2 prefill fusions: BK=64 XOR-swizzled tile 8 (non-multiple rows=515),
// input_transform_multi (count=3), launch_linear_fused_w1_relu2 + pretransformed,
// launch_linear_pretransformed_bf16, and gdp_gate_rmsnorm_pretransform + o_proj.
bool run_m52_prefill_fusions(strix_context ctx) {
    using strix_trellis::DeviceWeights;
    const int rows = 515;
    const int I = 512;
    const int Mid = 2560;  // 3 * 20 = 60 blocks >= 40 -> triggers tile 8 BK=64
    const int Out = 512;
    SynthWeights w1, w2, w3, w_down;
    bool ok = make_synth_weights(ctx, I, Mid, 4, 0x6101ull, false, w1) &&
              make_synth_weights(ctx, I, Mid, 6, 0x6102ull, false, w2) &&
              make_synth_weights(ctx, I, Mid, 8, 0x6103ull, false, w3) &&
              make_synth_weights(ctx, Mid, Out, 4, 0x6104ull, false, w_down);
    if (!ok) {
        destroy_synth(w1); destroy_synth(w2); destroy_synth(w3); destroy_synth(w_down);
        std::printf("FAIL m52_prefill_fusions (synth setup)\n");
        return false;
    }

    uint64_t rng = 0x6202026ull;
    const std::vector<float> h_x = random_floats(rng, static_cast<size_t>(rows) * I, 0.5f);
    const std::vector<float> h_gate = random_floats(rng, static_cast<size_t>(rows) * Mid, 1.0f);
    const std::vector<float> h_norm = random_floats(rng, static_cast<size_t>(Mid), 1.0f);

    const size_t x_bytes = h_x.size() * sizeof(float);
    const size_t mid_bytes = static_cast<size_t>(rows) * Mid * sizeof(float);
    const size_t out_bytes = static_cast<size_t>(rows) * Out * sizeof(float);
    const size_t f16_stride = ((static_cast<size_t>(rows) * I * 2u) + 255u) & ~size_t(255u);
    const size_t mid_f16_bytes = ((static_cast<size_t>(rows) * Mid * 2u) + 255u) & ~size_t(255u);
    const size_t ws_bytes = std::max<size_t>(
        f16_stride * 4u,
        std::max(strix_trellis::linear_workspace_bytes(w1.dw, rows),
                 strix_trellis::linear_workspace_bytes(w_down.dw, rows)));

    DevBuf d_x, d_y1_ref, d_y2_ref, d_y3_ref, d_y1_got, d_y2_got, d_y3_got;
    DevBuf d_bf16, d_ws, d_outs_f16, d_mid_f16, d_ffn_ref, d_ffn_got, d_act, d_gate, d_gate_bf16, d_norm;
    ok = d_x.alloc(x_bytes) && d_y1_ref.alloc(mid_bytes) && d_y2_ref.alloc(mid_bytes) &&
         d_y3_ref.alloc(mid_bytes) && d_y1_got.alloc(mid_bytes) && d_y2_got.alloc(mid_bytes) &&
         d_y3_got.alloc(mid_bytes) && d_bf16.alloc(static_cast<size_t>(rows) * Mid * 2u) &&
         d_ws.alloc(ws_bytes) && d_outs_f16.alloc(f16_stride * 3u) &&
         d_mid_f16.alloc(mid_f16_bytes) && d_ffn_ref.alloc(out_bytes) &&
         d_ffn_got.alloc(out_bytes) && d_act.alloc(mid_bytes) && d_gate.alloc(mid_bytes) &&
         d_gate_bf16.alloc(static_cast<size_t>(rows) * Mid * 2u) &&
         d_norm.alloc(static_cast<size_t>(Mid) * sizeof(float)) &&
         to_device(d_x.f(), h_x) && to_device(d_gate.f(), h_gate) && to_device(d_norm.f(), h_norm);

    // 1) input_transform_multi (count=3) + launch_linear_pretransformed vs standalone launch_linear
    if (ok) {
        ok &= strix_trellis::launch_linear(w1.dw, d_x.f(), d_y1_ref.f(), rows, d_ws.p, nullptr, 1.f, 0.f, true) == hipSuccess;
        ok &= strix_trellis::launch_linear(w2.dw, d_x.f(), d_y2_ref.f(), rows, d_ws.p, nullptr, 1.f, 0.f, true) == hipSuccess;
        ok &= strix_trellis::launch_linear(w3.dw, d_x.f(), d_y3_ref.f(), rows, d_ws.p, nullptr, 1.f, 0.f, true) == hipSuccess;
        const uint16_t* suhs[3] = {w1.dw.suh, w2.dw.suh, w3.dw.suh};
        void* outs_f16[3] = {
            d_outs_f16.p,
            static_cast<char*>(d_outs_f16.p) + f16_stride,
            static_cast<char*>(d_outs_f16.p) + 2u * f16_stride,
        };
        ok &= strix_trellis::launch_input_transform_multi(d_x.f(), suhs, outs_f16, 3, I, rows, nullptr) == hipSuccess;
        void* ws_or_null = strix_trellis::linear_pretransformed_no_partial(w1.dw, rows) ? nullptr : d_ws.p;
        ok &= strix_trellis::launch_linear_pretransformed(w1.dw, outs_f16[0], d_y1_got.f(), rows, ws_or_null, nullptr, 1.f, 0.f) == hipSuccess;
        ok &= strix_trellis::launch_linear_pretransformed(w2.dw, outs_f16[1], d_y2_got.f(), rows, d_ws.p, nullptr, 1.f, 0.f) == hipSuccess;
        ok &= strix_trellis::launch_linear_pretransformed(w3.dw, outs_f16[2], d_y3_got.f(), rows, d_ws.p, nullptr, 1.f, 0.f) == hipSuccess;
        // 2) launch_linear_pretransformed_bf16 vs FP32 rounded to BF16 RNE
        ok &= strix_trellis::linear_pretransformed_bf16_eligible(w1.dw, rows);
        ok &= strix_trellis::launch_linear_pretransformed_bf16(
                  w1.dw, outs_f16[0], reinterpret_cast<uint16_t*>(d_bf16.p), rows, nullptr, 1.f) == hipSuccess;
        ok &= hipDeviceSynchronize() == hipSuccess;
        std::vector<float> r1, r2, r3, g1, g2, g3;
        std::vector<uint16_t> got_bf16(static_cast<size_t>(rows) * Mid);
        ok &= to_host(d_y1_ref.f(), static_cast<size_t>(rows) * Mid, r1) &&
              to_host(d_y2_ref.f(), static_cast<size_t>(rows) * Mid, r2) &&
              to_host(d_y3_ref.f(), static_cast<size_t>(rows) * Mid, r3) &&
              to_host(d_y1_got.f(), static_cast<size_t>(rows) * Mid, g1) &&
              to_host(d_y2_got.f(), static_cast<size_t>(rows) * Mid, g2) &&
              to_host(d_y3_got.f(), static_cast<size_t>(rows) * Mid, g3) &&
              hipMemcpy(got_bf16.data(), d_bf16.p, got_bf16.size() * 2u, hipMemcpyDeviceToHost) == hipSuccess;
        bool fin = true;
        ok &= (max_abs_diff(r1, g1, fin) == 0.0 && fin);
        ok &= (max_abs_diff(r2, g2, fin) == 0.0 && fin);
        ok &= (max_abs_diff(r3, g3, fin) == 0.0 && fin);
        for (size_t i = 0; ok && i < r1.size(); ++i) {
            uint32_t u = 0;
            std::memcpy(&u, &r1[i], 4);
            uint16_t exp_bf16 = ((u & 0x7FFFFFFFu) > 0x7F800000u)
                                    ? 0x7FC0u
                                    : static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
            if (got_bf16[i] != exp_bf16) ok = false;
        }
    }

    // 3) launch_linear_fused_w1_relu2 + launch_linear_pretransformed vs standalone FFN
    if (ok) {
        const float clamp = 16.0f;
        ok &= strix_trellis::linear_fused_w1_relu2_eligible(w1.dw, w_down.dw, rows);
        ok &= spule::kernels::launch_clamped_relu_sqr(
            d_y1_ref.f(), d_act.f(), static_cast<size_t>(rows) * Mid, clamp, nullptr);
        ok &= strix_trellis::launch_linear(w_down.dw, d_act.f(), d_ffn_ref.f(), rows, d_ws.p, nullptr, 1.f, 0.f, true) == hipSuccess;
        ok &= strix_trellis::launch_linear_fused_w1_relu2(
                  w1.dw, w_down.dw, d_x.f(), d_mid_f16.p, rows, clamp, d_ws.p, nullptr) == hipSuccess;
        ok &= strix_trellis::launch_linear_pretransformed(
                  w_down.dw, d_mid_f16.p, d_ffn_got.f(), rows, d_ws.p, nullptr, 1.f, 0.f) == hipSuccess;
        ok &= hipDeviceSynchronize() == hipSuccess;
        std::vector<float> fref, fgot;
        ok &= to_host(d_ffn_ref.f(), static_cast<size_t>(rows) * Out, fref) &&
              to_host(d_ffn_got.f(), static_cast<size_t>(rows) * Out, fgot);
        bool fin = true;
        ok &= (max_abs_diff(fref, fgot, fin) == 0.0 && fin);
    }

    // 4) gdp_gate_rmsnorm_pretransform (FP32 and BF16 gate) + launch_linear_pretransformed
    if (ok) {
        const float eps = 1e-6f;
        ok &= hipMemcpy(d_act.p, d_y1_ref.p, mid_bytes, hipMemcpyDeviceToDevice) == hipSuccess;
        ok &= spule::kernels::launch_gdp_gate_rmsnorm(
            d_act.f(), d_gate.f(), d_norm.f(), rows, Mid / 64, 64, eps, nullptr);
        ok &= strix_trellis::launch_linear(w_down.dw, d_act.f(), d_ffn_ref.f(), rows, d_ws.p, nullptr, 1.f, 0.f, true) == hipSuccess;
        ok &= spule::kernels::launch_gdp_gate_rmsnorm_pretransform(
            d_y1_ref.f(), d_gate.p, false, d_norm.f(), w_down.dw.suh, d_mid_f16.p,
            rows, Mid / 64, 64, eps, nullptr);
        ok &= strix_trellis::launch_linear_pretransformed(
                  w_down.dw, d_mid_f16.p, d_ffn_got.f(), rows, d_ws.p, nullptr, 1.f, 0.f) == hipSuccess;
        ok &= hipDeviceSynchronize() == hipSuccess;
        std::vector<float> fref, fgot;
        ok &= to_host(d_ffn_ref.f(), static_cast<size_t>(rows) * Out, fref) &&
              to_host(d_ffn_got.f(), static_cast<size_t>(rows) * Out, fgot);
        bool fin = true;
        ok &= (max_abs_diff(fref, fgot, fin) == 0.0 && fin);

        // BF16 gate variant vs FP32 reference fed with BF16-rounded gate
        std::vector<uint16_t> h_gbf16(h_gate.size());
        std::vector<float> h_gf32_from_bf16(h_gate.size());
        for (size_t i = 0; i < h_gate.size(); ++i) {
            uint32_t u = 0;
            std::memcpy(&u, &h_gate[i], 4);
            u += 0x7FFFu + ((u >> 16) & 1u);
            h_gbf16[i] = static_cast<uint16_t>(u >> 16);
            uint32_t r = static_cast<uint32_t>(h_gbf16[i]) << 16;
            std::memcpy(&h_gf32_from_bf16[i], &r, 4);
        }
        ok &= hipMemcpy(d_gate_bf16.p, h_gbf16.data(), h_gbf16.size() * 2u, hipMemcpyHostToDevice) == hipSuccess &&
              to_device(d_gate.f(), h_gf32_from_bf16) &&
              hipMemcpy(d_act.p, d_y1_ref.p, mid_bytes, hipMemcpyDeviceToDevice) == hipSuccess;
        ok &= spule::kernels::launch_gdp_gate_rmsnorm(
            d_act.f(), d_gate.f(), d_norm.f(), rows, Mid / 64, 64, eps, nullptr);
        ok &= strix_trellis::launch_linear(w_down.dw, d_act.f(), d_ffn_ref.f(), rows, d_ws.p, nullptr, 1.f, 0.f, true) == hipSuccess;
        ok &= spule::kernels::launch_gdp_gate_rmsnorm_pretransform(
            d_y1_ref.f(), d_gate_bf16.p, true, d_norm.f(), w_down.dw.suh, d_mid_f16.p,
            rows, Mid / 64, 64, eps, nullptr);
        ok &= strix_trellis::launch_linear_pretransformed(
                  w_down.dw, d_mid_f16.p, d_ffn_got.f(), rows, d_ws.p, nullptr, 1.f, 0.f) == hipSuccess;
        ok &= hipDeviceSynchronize() == hipSuccess;
        ok &= to_host(d_ffn_ref.f(), static_cast<size_t>(rows) * Out, fref) &&
              to_host(d_ffn_got.f(), static_cast<size_t>(rows) * Out, fgot);
        ok &= (max_abs_diff(fref, fgot, fin) == 0.0 && fin);
    }

    destroy_synth(w1);
    destroy_synth(w2);
    destroy_synth(w3);
    destroy_synth(w_down);
    std::printf("%s m52_prefill_fusions (BK64 tile8, multi-xform, bf16, fused_w1_relu2, gate_pretransform)\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main() {
    strix_context_desc cdesc{};
    cdesc.struct_size = sizeof(cdesc);
    cdesc.abi_version = STRIX_TRELLIS_ABI_VERSION;
    cdesc.device_ordinal = 0;

    strix_context ctx = nullptr;
    if (strix_context_create(&cdesc, &ctx) != STRIX_SUCCESS) {
        std::fprintf(stderr, "strix_context_create failed\n");
        return 1;
    }

    bool all_ok = true;
    all_ok &= run_case(ctx, 768, 4096, 4, 1, false);
    all_ok &= run_case(ctx, 768, 4096, 4, 4, false);
    all_ok &= run_case(ctx, 768, 4096, 4, 16, true);
    all_ok &= run_case(ctx, 4096, 768, 4, 1, false);
    all_ok &= run_case(ctx, 4096, 768, 4, 4, false);
    all_ok &= run_case(ctx, 4096, 768, 4, 16, true);
    all_ok &= run_case(ctx, 3072, 3072, 8, 1, false);
    all_ok &= run_case(ctx, 3072, 3072, 8, 4, false);
    all_ok &= run_case(ctx, 3072, 1024, 5, 1, false);
    all_ok &= run_case(ctx, 3072, 1024, 5, 16, true);
    all_ok &= run_case(ctx, 3072, 4096, 6, 1, false);
    all_ok &= run_case(ctx, 3072, 4096, 6, 16, true);
    // M3 K2..K8 mul1 coverage across GEMV fast paths (B=1,2,4) and tiled WMMA (B=32,64,128,256)
    all_ok &= run_case(ctx, 512, 1024, 2, 1, false);
    all_ok &= run_case(ctx, 512, 1024, 2, 2, false);
    all_ok &= run_case(ctx, 512, 1024, 2, 4, false);
    all_ok &= run_case(ctx, 512, 1024, 2, 32, true);
    all_ok &= run_case(ctx, 512, 1024, 2, 128, true);
    all_ok &= run_case(ctx, 512, 1024, 3, 1, false);
    all_ok &= run_case(ctx, 512, 1024, 3, 3, false);
    all_ok &= run_case(ctx, 512, 1024, 3, 32, true);
    all_ok &= run_case(ctx, 512, 1024, 3, 128, true);
    all_ok &= run_case(ctx, 512, 1024, 4, 64, true);
    all_ok &= run_case(ctx, 512, 1024, 4, 256, true);
    all_ok &= run_case(ctx, 512, 1024, 5, 32, true);
    all_ok &= run_case(ctx, 512, 1024, 5, 128, true);
    all_ok &= run_case(ctx, 512, 1024, 6, 64, true);
    all_ok &= run_case(ctx, 512, 1024, 6, 128, true);
    all_ok &= run_case(ctx, 512, 1024, 8, 2, false);
    all_ok &= run_case(ctx, 512, 1024, 8, 4, false);
    all_ok &= run_case(ctx, 512, 1024, 8, 32, true);
    all_ok &= run_case(ctx, 512, 1024, 8, 64, true);
    all_ok &= run_case(ctx, 512, 1024, 8, 128, true);
    all_ok &= run_case(ctx, 512, 1024, 8, 256, true);
    all_ok &= run_case(ctx, 3072, 768, 6, 1, false);
    all_ok &= run_case(ctx, 3072, 768, 6, 4, false);
    all_ok &= run_case(ctx, 3072, 768, 6, 32, true);
    all_ok &= run_case(ctx, 3072, 768, 6, 64, true);
    // Review regression: strix_linear_plan_create/submit/destroy parity (B=1, B=4)
    all_ok &= run_plan_case(ctx, 512, 1024, 4, 1);
    all_ok &= run_plan_case(ctx, 512, 1024, 4, 4);
    // M3.5 regression: rows==8 K5/K6 fast path, fused_both (>=4608), gemv_policy splits=8, narrow-N occupancy
    all_ok &= run_case(ctx, 512, 1024, 5, 8, false);
    all_ok &= run_case(ctx, 512, 1024, 6, 8, false);
    all_ok &= run_case(ctx, 3072, 9216, 8, 1, false);
    all_ok &= run_case(ctx, 4096, 3072, 6, 1, false);
    all_ok &= run_case(ctx, 4096, 3072, 6, 4, false);
    all_ok &= run_case(ctx, 3072, 768, 8, 311, true);
    all_ok &= run_case(ctx, 3072, 256, 8, 311, true);
    all_ok &= run_case(ctx, 3072, 3072, 8, 128, true);
    all_ok &= run_plan_case(ctx, 3072, 3072, 8, 1);
    // Fix-pass regression: fused_both >=4608 with bias/alpha/beta, splits=8, Complete=true + graph replay
    all_ok &= run_case(ctx, 3072, 4608, 6, 1, false);
    all_ok &= run_case(ctx, 3072, 4608, 8, 1, false, true, 0.75f, 0.25f);
    all_ok &= run_case(ctx, 3072, 12288, 6, 1, false);
    all_ok &= run_case(ctx, 8192, 3072, 6, 1, false);
    all_ok &= run_case(ctx, 8192, 3072, 6, 4, false);
    all_ok &= run_plan_case(ctx, 3072, 3072, 8, 1, true, 1.25f, 0.5f, false);
    all_ok &= run_plan_case(ctx, 3072, 3072, 8, 1, false, 1.0f, 0.0f, true);
    all_ok &= run_plan_case(ctx, 3072, 4096, 6, 1, true, 1.0f, 0.0f, true);
    all_ok &= run_plan_case(ctx, 4096, 512, 2, 1, false, 1.0f, 0.0f, true);
    all_ok &= run_plan_case(ctx, 2048, 1024, 3, 1, false, 1.0f, 0.0f, false);
    all_ok &= run_plan_case(ctx, 2048, 2048, 5, 1, false, 1.0f, 0.0f, false);
    all_ok &= run_plan_case(ctx, 3072, 768, 7, 1, false, 1.0f, 0.0f, false);
    // M3.6.2: Q1S sign-sketch + top-112 + 8 bg exact EXL3 draft head (+ 3x HIP graph replay)
    all_ok &= run_q1s_head_case(ctx, 3072, 32768, 5);
    all_ok &= run_q1s_head_case(ctx, 3072, 32768, 4);
    // M3.6.4: Multi-row (Rows=2..4) fused_both and gemv_fused Complete=true (+ 3x HIP graph replay)
    all_ok &= run_case(ctx, 3072, 4608, 6, 2, false, true, 0.75f, 0.25f);
    all_ok &= run_case(ctx, 3072, 4608, 8, 3, false, true, 1.25f, 0.50f);
    all_ok &= run_case(ctx, 3072, 4608, 5, 4, false, true, 0.75f, 0.25f);
    all_ok &= run_case(ctx, 3072, 9216, 6, 4, false);
    all_ok &= run_case(ctx, 3072, 12288, 6, 4, false);
    all_ok &= run_case(ctx, 3072, 3072, 8, 2, false);
    all_ok &= run_case(ctx, 3072, 3072, 6, 3, false);
    all_ok &= run_case(ctx, 3072, 3072, 4, 4, false);
    all_ok &= run_case(ctx, 1536, 3072, 6, 4, false);
    all_ok &= run_case(ctx, 4096, 3072, 6, 4, false);
    all_ok &= run_plan_case(ctx, 3072, 4608, 6, 2, true, 0.75f, 0.25f, true);
    all_ok &= run_plan_case(ctx, 3072, 4608, 8, 3, true, 1.25f, 0.50f, true);
    all_ok &= run_plan_case(ctx, 3072, 4608, 5, 4, true, 0.75f, 0.25f, true);
    all_ok &= run_plan_case(ctx, 3072, 9216, 6, 2, false, 1.0f, 0.0f, true);
    all_ok &= run_plan_case(ctx, 3072, 9216, 6, 3, false, 1.0f, 0.0f, true);
    all_ok &= run_plan_case(ctx, 3072, 9216, 6, 4, false, 1.0f, 0.0f, true);
    all_ok &= run_plan_case(ctx, 3072, 12288, 6, 2, false, 1.0f, 0.0f, true);
    all_ok &= run_plan_case(ctx, 3072, 12288, 6, 3, false, 1.0f, 0.0f, true);
    all_ok &= run_plan_case(ctx, 3072, 12288, 6, 4, false, 1.0f, 0.0f, true);
    all_ok &= run_plan_case(ctx, 3072, 3072, 8, 2, false, 1.0f, 0.0f, true);
    all_ok &= run_plan_case(ctx, 3072, 3072, 8, 3, false, 1.0f, 0.0f, true);
    all_ok &= run_plan_case(ctx, 3072, 3072, 8, 4, true, 1.25f, 0.50f, true);
    all_ok &= run_plan_case(ctx, 3072, 4096, 6, 2, false, 1.0f, 0.0f, true);
    all_ok &= run_plan_case(ctx, 3072, 4096, 6, 3, true, 0.75f, 0.25f, true);
    all_ok &= run_plan_case(ctx, 3072, 4096, 6, 4, false, 1.0f, 0.0f, true);
    all_ok &= run_plan_case(ctx, 3072, 768, 6, 2, false, 1.0f, 0.0f, true);
    all_ok &= run_plan_case(ctx, 3072, 768, 6, 3, false, 1.0f, 0.0f, true);
    all_ok &= run_plan_case(ctx, 3072, 768, 6, 4, false, 1.0f, 0.0f, true);
    all_ok &= run_plan_case(ctx, 1536, 3072, 6, 2, false, 1.0f, 0.0f, true);
    all_ok &= run_plan_case(ctx, 1536, 3072, 6, 3, false, 1.0f, 0.0f, true);
    all_ok &= run_plan_case(ctx, 1536, 3072, 6, 4, false, 1.0f, 0.0f, true);
    all_ok &= run_plan_case(ctx, 4096, 3072, 6, 2, false, 1.0f, 0.0f, true);
    all_ok &= run_plan_case(ctx, 4096, 3072, 6, 3, false, 1.0f, 0.0f, true);
    all_ok &= run_plan_case(ctx, 4096, 3072, 6, 4, false, 1.0f, 0.0f, true);
    // M3.6 review fix-pass: Q1S Passes=1,2,4, small groups (N=128,14720), eligibility & degenerate inputs
    all_ok &= run_q1s_head_case(ctx, 128, 16384, 4);
    all_ok &= run_q1s_head_case(ctx, 1536, 16384, 2);
    all_ok &= run_q1s_head_case(ctx, 4096, 16384, 8);
    all_ok &= run_q1s_head_case(ctx, 512, 128, 4);
    all_ok &= run_q1s_head_case(ctx, 512, 14720, 4);
    // M7 tuning: Passes=5/6 (NemoChonk-Flash D=5632 with its K6 head; 6144 = exact 6 passes)
    all_ok &= run_q1s_head_case(ctx, 4608, 16384, 5);
    all_ok &= run_q1s_head_case(ctx, 5632, 16384, 6);
    all_ok &= run_q1s_head_case(ctx, 6144, 16384, 6);
    all_ok &= run_q1s_edge_cases(ctx);
    // M3.6 review fix-pass: multi-row fused_both / gemv_fused boundary shapes
    all_ok &= run_case(ctx, 5120, 4608, 4, 4, false, true, 0.75f, 0.25f);
    all_ok &= run_plan_case(ctx, 5120, 4608, 4, 4, true, 0.75f, 0.25f, true);
    all_ok &= run_case(ctx, 8192, 4608, 4, 3, false);
    all_ok &= run_case(ctx, 8192, 4608, 4, 4, false);
    all_ok &= run_plan_case(ctx, 8192, 4608, 4, 3, false, 1.0f, 0.0f, true);
    all_ok &= run_plan_case(ctx, 8192, 4608, 4, 4, false, 1.0f, 0.0f, true);
    all_ok &= run_case(ctx, 1408, 4608, 3, 3, false);
    all_ok &= run_plan_case(ctx, 1408, 4608, 3, 3, false, 1.0f, 0.0f, true);
    all_ok &= run_case(ctx, 1152, 3072, 7, 4, false);
    all_ok &= run_plan_case(ctx, 1152, 3072, 7, 4, false, 1.0f, 0.0f, true);
    all_ok &= run_plan_case(ctx, 4096, 512, 2, 4, false, 1.0f, 0.0f, true);
    // Decode fusion: grouped q/k/v/o_gate fused_both launch (GDP shapes, edge outputs, bias)
    all_ok &= run_group_case(ctx, 3072, {3072, 9216, 4608, 1536}, 8, 1);
    all_ok &= run_group_case(ctx, 3072, {3072, 9216, 4608, 1536}, 8, 2);
    all_ok &= run_group_case(ctx, 3072, {3072, 9216, 4608, 1536}, 8, 3);
    all_ok &= run_group_case(ctx, 3072, {3072, 9216, 4608, 1536}, 8, 4);
    all_ok &= run_group_case(ctx, 2048, {128, 4608, 640, 16384}, 4, 4, 1);
    all_ok &= run_group_case(ctx, 1024, {4608, 1024}, 2, 3);
    all_ok &= run_group_case(ctx, 8192, {256, 4608, 512}, 6, 2, 0);
    all_ok &= run_group_case(ctx, 1152, {1152}, 7, 1);
    // Decode fusion: relu^2 (kind 1) and gated rmsnorm (kind 2) fused-input prologues
    all_ok &= run_prologue_case(ctx, 4096, 3072, 6, 1, 1, 3.0f);
    all_ok &= run_prologue_case(ctx, 4096, 3072, 6, 4, 1, 3.0f, 1.0f, 0.0f, true);
    all_ok &= run_prologue_case(ctx, 4096, 3072, 6, 2, 1, 0.0f);
    all_ok &= run_prologue_case(ctx, 1536, 3072, 8, 1, 2, 0.0f);
    all_ok &= run_prologue_case(ctx, 1536, 3072, 8, 3, 2, 0.0f, 1.0f, 0.0f, true);
    all_ok &= run_prologue_case(ctx, 1536, 3072, 8, 4, 2, 0.0f);
    all_ok &= run_prologue_case(ctx, 4096, 512, 2, 3, 1, 1.5f, 0.75f, 0.25f);
    all_ok &= run_prologue_case(ctx, 4096, 1024, 4, 2, 2, 0.0f, 0.5f, 0.25f);
    all_ok &= run_group_prologue_rejects(ctx);
    // M4.0.7 regression: balanced K-split policy (splits=12 for 3072/1536->768, splits=6 for 768->3072),
    // flattened multi-row prologue with overlapped first-tile prefetch, uneven partitions (H%4!=0),
    // non-pow2 splits with Pro>0 + graph replay, and rows=8 on splits=6
    all_ok &= run_case(ctx, 768, 3072, 8, 1, false);
    all_ok &= run_case(ctx, 768, 3072, 8, 4, false);
    all_ok &= run_case(ctx, 768, 3072, 8, 8, false);
    all_ok &= run_case(ctx, 1536, 768, 6, 4, false);
    all_ok &= run_plan_case(ctx, 768, 3072, 8, 1, false, 1.0f, 0.0f, true);
    all_ok &= run_plan_case(ctx, 768, 3072, 8, 2, false, 1.0f, 0.0f, true);
    all_ok &= run_plan_case(ctx, 768, 3072, 8, 3, false, 1.0f, 0.0f, true);
    all_ok &= run_plan_case(ctx, 768, 3072, 8, 4, false, 1.0f, 0.0f, true);
    all_ok &= run_plan_case(ctx, 3072, 768, 8, 1, false, 1.0f, 0.0f, true);
    all_ok &= run_plan_case(ctx, 3072, 768, 8, 4, false, 1.0f, 0.0f, true);
    all_ok &= run_prologue_case(ctx, 768, 3072, 8, 4, 1, 3.0f, 1.0f, 0.0f, true);
    all_ok &= run_prologue_case(ctx, 3072, 768, 8, 4, 2, 0.0f, 1.0f, 0.0f, true);
    all_ok &= run_group_case(ctx, 1152, {384, 512}, 4, 4);
    all_ok &= run_group_case(ctx, 1408, {384, 512}, 3, 3);
    // M5.2 prefill fusions: BK=64 tile 8, input_transform_multi, bf16 output, fused w1->relu2->w2, gate pretransform
    all_ok &= run_m52_prefill_fusions(ctx);

    // M7.3: opt-in 64 KiB fused_both LDS (STRIX_CONTEXT_FLAG_WIDE_FUSED_LDS) for NemoChonk-Flash
    // D=5632: 4 rows need 53 248 B (> 48 KiB). Single matrix (GDP k_proj per rank) and the grouped
    // GDP projection launch (q/k/v/gate per rank), rows 1..4, against the reference path.
    {
        strix_context_desc wdesc = cdesc;
        wdesc.flags = STRIX_CONTEXT_FLAG_WIDE_FUSED_LDS;
        strix_context wctx = nullptr;
        if (strix_context_create(&wdesc, &wctx) != STRIX_SUCCESS) {
            std::fprintf(stderr, "FAIL strix_context_create with WIDE_FUSED_LDS\n");
            all_ok = false;
        } else {
            SynthWeights probe{};
            bool wide_ok = make_synth_weights(wctx, 5632, 7680, 5, 0x7733u, false, probe) &&
                           probe.dw.fused_both_capable && probe.dw.fused_both_lds_budget == 65536u;
            if (wide_ok) {  // the rows=4 cases below then really take the one-launch fused_both kernel
                strix_trellis::FusedBothLayout lay{};
                float* dummy = reinterpret_cast<float*>(const_cast<uint32_t*>(probe.dw.trellis));
                wide_ok = strix_trellis::fused_both_layout(
                    probe.dw.input, probe.dw.output, probe.dw.bits, probe.dw.codebook, 4, false,
                    probe.dw.fused_both_capable, probe.dw.trellis, dummy, probe.dw.suh, probe.dw.svh,
                    probe.dw.bias, dummy, lay, probe.dw.fused_both_lds_budget) &&
                    lay.dynamic_bytes == 45056u;
            }
            destroy_synth(probe);
            std::printf("%s wide fused_both LDS budget active on this device\n", wide_ok ? "PASS" : "FAIL");
            all_ok &= wide_ok;
            for (int rows = 1; rows <= 4; ++rows) {
                all_ok &= run_case(wctx, 5632, 7680, 5, rows, false);
                all_ok &= run_plan_case(wctx, 5632, 7680, 5, rows, false, 1.0f, 0.0f, true);
                all_ok &= run_group_case(wctx, 5632, {2560, 7680, 3840, 2560}, 5, rows);
            }
            all_ok &= run_case(wctx, 5632, 7680, 6, 4, false, true, 0.75f, 0.25f);
            all_ok &= run_case(wctx, 3072, 4608, 5, 4, false, true, 0.75f, 0.25f);  // narrow input unchanged
            (void)strix_context_destroy(wctx);
        }
        strix_context_desc bad = cdesc;
        bad.flags = 0x2u;
        strix_context bctx = nullptr;
        const bool rejected = strix_context_create(&bad, &bctx) == STRIX_ERROR_INVALID_ARGUMENT;
        if (bctx) (void)strix_context_destroy(bctx);
        std::printf("%s unknown context flag rejected\n", rejected ? "PASS" : "FAIL");
        all_ok &= rejected;
    }
    (void)strix_context_destroy(ctx);
    std::printf("test_trellis_parity: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
