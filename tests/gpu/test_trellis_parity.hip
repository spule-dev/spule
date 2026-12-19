// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "host_reference.hpp"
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

    (void)strix_context_destroy(ctx);
    std::printf("test_trellis_parity: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
