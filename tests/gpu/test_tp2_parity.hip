// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include "dist/local_comm.hpp"
#include "kernels/common_ops.hpp"
#include "kernels/exl3_moe.hpp"
#include "kernels/exl3_q1s_head.hpp"
#include "loader/exl3_loader.hpp"
#include "loader/expert_bank_packer.hpp"
#include "models/nemochonk_model.hpp"
#include "strix_trellis.h"

namespace {

uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

uint16_t f32_to_fp16(float f) {
    _Float16 h = static_cast<_Float16>(f);
    uint16_t b = 0;
    std::memcpy(&b, &h, 2);
    return b;
}

float rand_f(uint32_t& s, float scale = 0.5f) {
    const float u = static_cast<float>(lcg(s) & 0xFFFFu) / 32768.0f - 1.0f;
    return u * scale;
}

struct SynthExl3Linear {
    std::vector<uint16_t> trellis;
    std::vector<uint16_t> suh;
    std::vector<uint16_t> svh;
    std::vector<float> bias;
    std::vector<uint16_t> bias16;
    spule::loader::TensorView tv_trellis;
    spule::loader::TensorView tv_suh;
    spule::loader::TensorView tv_svh;
    spule::loader::TensorView tv_bias;
    spule::loader::Exl3LinearSpec spec;

    void build(const std::string& prefix, uint32_t in_dim, uint32_t out_dim, uint16_t bits_x2,
               bool with_bias, uint32_t& seed,
               spule::loader::DType bias_dtype = spule::loader::DType::F32) {
        const size_t n_ti = in_dim / 16u;
        const size_t n_tn = out_dim / 16u;
        const size_t n_k = bits_x2 * 8u;
        trellis.resize(n_ti * n_tn * n_k);
        for (auto& v : trellis) v = static_cast<uint16_t>(lcg(seed) >> 16);
        suh.resize(in_dim);
        for (auto& v : suh) v = f32_to_fp16((lcg(seed) & 1u) ? 1.0f : -1.0f);
        svh.resize(out_dim);
        for (auto& v : svh) v = f32_to_fp16(((lcg(seed) & 1u) ? 1.0f : -1.0f) * 0.05f);
        if (with_bias) {
            bias.resize(out_dim);
            for (auto& v : bias) v = rand_f(seed, 0.25f);
        }

        tv_trellis.name = prefix + ".trellis";
        tv_trellis.dtype = spule::loader::DType::U16;
        tv_trellis.shape = {static_cast<int64_t>(n_ti), static_cast<int64_t>(n_tn),
                            static_cast<int64_t>(n_k)};
        tv_trellis.data = reinterpret_cast<const uint8_t*>(trellis.data());
        tv_trellis.nbytes = trellis.size() * sizeof(uint16_t);

        tv_suh.name = prefix + ".suh";
        tv_suh.dtype = spule::loader::DType::F16;
        tv_suh.shape = {static_cast<int64_t>(in_dim)};
        tv_suh.data = reinterpret_cast<const uint8_t*>(suh.data());
        tv_suh.nbytes = suh.size() * sizeof(uint16_t);

        tv_svh.name = prefix + ".svh";
        tv_svh.dtype = spule::loader::DType::F16;
        tv_svh.shape = {static_cast<int64_t>(out_dim)};
        tv_svh.data = reinterpret_cast<const uint8_t*>(svh.data());
        tv_svh.nbytes = svh.size() * sizeof(uint16_t);

        spec = spule::loader::Exl3LinearSpec{};
        spec.prefix = prefix;
        spec.input_dim = in_dim;
        spec.output_dim = out_dim;
        spec.bits_x2 = bits_x2;
        spec.codebook = STRIX_CODEBOOK_MUL1;
        spec.marker = STRIX_EXL3_MARKER_MUL1;
        spec.trellis = &tv_trellis;
        spec.suh = &tv_suh;
        spec.svh = &tv_svh;
        if (with_bias) {
            tv_bias.name = prefix + ".bias";
            tv_bias.dtype = bias_dtype;
            tv_bias.shape = {static_cast<int64_t>(out_dim)};
            if (bias_dtype == spule::loader::DType::F32) {
                tv_bias.data = reinterpret_cast<const uint8_t*>(bias.data());
                tv_bias.nbytes = bias.size() * sizeof(float);
            } else {
                bias16.resize(out_dim);
                for (size_t i = 0; i < out_dim; ++i) {
                    if (bias_dtype == spule::loader::DType::F16) {
                        bias16[i] = f32_to_fp16(bias[i]);
                    } else {
                        uint32_t u = 0;
                        std::memcpy(&u, &bias[i], 4);
                        bias16[i] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
                    }
                }
                tv_bias.data = reinterpret_cast<const uint8_t*>(bias16.data());
                tv_bias.nbytes = bias16.size() * sizeof(uint16_t);
            }
            spec.bias = &tv_bias;
        }
    }
};

bool run_matmul(strix_context ctx, strix_weights w, const float* d_in, float* d_out,
                void* d_ws, size_t ws_bytes, int rows, int in_dim, int out_dim, hipStream_t s) {
    strix_matmul_desc d{};
    strix_matmul_desc_init(&d);
    d.weights = w;
    d.alpha = 1.0f;
    d.beta = 0.0f;
    d.input.data = const_cast<float*>(d_in);
    d.input.buffer_bytes = static_cast<uint64_t>(rows) * in_dim * sizeof(float);
    d.input.rank = 2;
    d.input.shape[0] = rows;
    d.input.shape[1] = in_dim;
    d.input.strides[0] = in_dim;
    d.input.strides[1] = 1;
    d.output.data = d_out;
    d.output.buffer_bytes = static_cast<uint64_t>(rows) * out_dim * sizeof(float);
    d.output.rank = 2;
    d.output.shape[0] = rows;
    d.output.shape[1] = out_dim;
    d.output.strides[0] = out_dim;
    d.output.strides[1] = 1;
    d.workspace = d_ws;
    d.workspace_bytes = ws_bytes;

    strix_stream st{};
    st.struct_size = sizeof(st);
    st.abi_version = STRIX_TRELLIS_ABI_VERSION;
    st.hip_stream = static_cast<void*>(s);

    const strix_status rc = (rows <= 8) ? strix_gemv(ctx, &d, &st) : strix_gemm(ctx, &d, &st);
    return rc == STRIX_SUCCESS;
}

bool test_dense_exl3_sharding(strix_context ctx, hipStream_t stream) {
    uint32_t seed = 0x12345678u;
    const uint32_t D = 256;
    const uint32_t H = 512;
    SynthExl3Linear w1, w2;
    // Exercise both BF16 ColumnParallel bias slicing (w1) and F16 RowParallel rank-0 bias (w2).
    w1.build("test.w1", D, H, 8, true, seed, spule::loader::DType::BF16);
    w2.build("test.w2", H, D, 8, true, seed, spule::loader::DType::F16);

    std::string err;
    strix_weights w1_full = nullptr, w2_full = nullptr;
    strix_weights w1_r0 = nullptr, w1_r1 = nullptr;
    strix_weights w2_r0 = nullptr, w2_r1 = nullptr;

    const spule::loader::ShardSpec rep{spule::loader::ShardMode::Replicated, 0, 1};
    const spule::loader::ShardSpec col0{spule::loader::ShardMode::ColumnParallel, 0, 2};
    const spule::loader::ShardSpec col1{spule::loader::ShardMode::ColumnParallel, 1, 2};
    const spule::loader::ShardSpec row0{spule::loader::ShardMode::RowParallel, 0, 2};
    const spule::loader::ShardSpec row1{spule::loader::ShardMode::RowParallel, 1, 2};

    if (!spule::loader::prepare_dense_exl3_linear(ctx, w1.spec, stream, &w1_full, err, rep) ||
        !spule::loader::prepare_dense_exl3_linear(ctx, w2.spec, stream, &w2_full, err, rep) ||
        !spule::loader::prepare_dense_exl3_linear(ctx, w1.spec, stream, &w1_r0, err, col0) ||
        !spule::loader::prepare_dense_exl3_linear(ctx, w1.spec, stream, &w1_r1, err, col1) ||
        !spule::loader::prepare_dense_exl3_linear(ctx, w2.spec, stream, &w2_r0, err, row0) ||
        !spule::loader::prepare_dense_exl3_linear(ctx, w2.spec, stream, &w2_r1, err, row1)) {
        std::fprintf(stderr, "FAIL dense prepare: %s\n", err.c_str());
        return false;
    }

    const int max_n = 32;
    float *d_x = nullptr, *d_mid_f = nullptr, *d_mid_0 = nullptr, *d_mid_1 = nullptr;
    float *d_out_f = nullptr, *d_out_0 = nullptr, *d_out_1 = nullptr;
    void* d_ws = nullptr;
    const size_t ws_bytes = 16u * 1024u * 1024u;
    if (hipMalloc(&d_x, max_n * D * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_mid_f, max_n * H * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_mid_0, max_n * (H / 2) * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_mid_1, max_n * (H / 2) * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_out_f, max_n * D * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_out_0, max_n * D * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_out_1, max_n * D * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_ws, ws_bytes) != hipSuccess) {
        std::fprintf(stderr, "FAIL dense hipMalloc\n");
        return false;
    }

    bool ok = true;
    for (int n : {1, 4, 32}) {
        std::vector<float> hx(n * D);
        for (auto& v : hx) v = rand_f(seed, 0.5f);
        (void)hipMemcpy(d_x, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice);

        if (!run_matmul(ctx, w1_full, d_x, d_mid_f, d_ws, ws_bytes, n, D, H, stream) ||
            !spule::kernels::launch_clamped_relu_sqr(d_mid_f, d_mid_f, n * H, 10.0f, stream) ||
            !run_matmul(ctx, w2_full, d_mid_f, d_out_f, d_ws, ws_bytes, n, H, D, stream)) {
            ok = false;
            break;
        }
        if (!run_matmul(ctx, w1_r0, d_x, d_mid_0, d_ws, ws_bytes, n, D, H / 2, stream) ||
            !spule::kernels::launch_clamped_relu_sqr(d_mid_0, d_mid_0, n * (H / 2), 10.0f, stream) ||
            !run_matmul(ctx, w2_r0, d_mid_0, d_out_0, d_ws, ws_bytes, n, H / 2, D, stream) ||
            !run_matmul(ctx, w1_r1, d_x, d_mid_1, d_ws, ws_bytes, n, D, H / 2, stream) ||
            !spule::kernels::launch_clamped_relu_sqr(d_mid_1, d_mid_1, n * (H / 2), 10.0f, stream) ||
            !run_matmul(ctx, w2_r1, d_mid_1, d_out_1, d_ws, ws_bytes, n, H / 2, D, stream) ||
            hipStreamSynchronize(stream) != hipSuccess) {
            ok = false;
            break;
        }
        std::vector<float> of(n * D), o0(n * D), o1(n * D);
        (void)hipMemcpy(of.data(), d_out_f, of.size() * sizeof(float), hipMemcpyDeviceToHost);
        (void)hipMemcpy(o0.data(), d_out_0, o0.size() * sizeof(float), hipMemcpyDeviceToHost);
        (void)hipMemcpy(o1.data(), d_out_1, o1.size() * sizeof(float), hipMemcpyDeviceToHost);
        double max_abs = 0.0;
        for (size_t i = 0; i < of.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(of[i]) -
                                                  static_cast<double>(o0[i] + o1[i])));
        }
        if (max_abs > 1e-4) {
            std::fprintf(stderr, "FAIL dense EXL3 TP=2 parity n=%d max_abs=%.3e\n", n, max_abs);
            ok = false;
            break;
        }
        std::printf("PASS dense EXL3 Col+Row+Bias parity (n=%2d max_abs=%.2e)\n", n, max_abs);
    }

    (void)hipFree(d_x);
    (void)hipFree(d_mid_f);
    (void)hipFree(d_mid_0);
    (void)hipFree(d_mid_1);
    (void)hipFree(d_out_f);
    (void)hipFree(d_out_0);
    (void)hipFree(d_out_1);
    (void)hipFree(d_ws);
    (void)strix_weights_destroy(w1_full);
    (void)strix_weights_destroy(w2_full);
    (void)strix_weights_destroy(w1_r0);
    (void)strix_weights_destroy(w1_r1);
    (void)strix_weights_destroy(w2_r0);
    (void)strix_weights_destroy(w2_r1);
    return ok;
}

bool test_moe_bank_and_rmsnorm_slice(hipStream_t stream) {
    uint32_t seed = 0xCAFEBABEu;
    const uint32_t E = 16;
    const uint32_t top_k = 4;
    const uint32_t L = 256;   // latent
    const uint32_t H = 512;   // moe hidden

    std::vector<SynthExl3Linear> w1_ex(E), w2_ex(E);
    spule::loader::Exl3ExpertGroupSpec g1, g2;
    g1.layer_prefix = "layer0.ffn";
    g1.proj_name = "w1";
    g1.num_experts = E;
    g2.layer_prefix = "layer0.ffn";
    g2.proj_name = "w2";
    g2.num_experts = E;
    for (uint32_t e = 0; e < E; ++e) {
        // Mix K = 4, 3, 1.5 and 2.5 experts to exercise heterogeneous hipMemcpy2DAsync pitches.
        const uint16_t rates_x2[4] = {8u, 6u, 3u, 5u};
        const uint16_t bits_x2 = rates_x2[e % 4u];
        w1_ex[e].build("e" + std::to_string(e) + ".w1", L, H, bits_x2, false, seed);
        w2_ex[e].build("e" + std::to_string(e) + ".w2", H, L, bits_x2, false, seed);
        g1.experts.push_back(w1_ex[e].spec);
        g2.experts.push_back(w2_ex[e].spec);
    }

    spule::loader::ExpertBankGpu b1_f, b2_f, b1_0, b2_0, b1_1, b2_1;
    std::string err;
    const spule::loader::ShardSpec rep{spule::loader::ShardMode::Replicated, 0, 1};
    const spule::loader::ShardSpec col0{spule::loader::ShardMode::ColumnParallel, 0, 2};
    const spule::loader::ShardSpec col1{spule::loader::ShardMode::ColumnParallel, 1, 2};
    const spule::loader::ShardSpec row0{spule::loader::ShardMode::RowParallel, 0, 2};
    const spule::loader::ShardSpec row1{spule::loader::ShardMode::RowParallel, 1, 2};

    if (!spule::loader::pack_expert_bank_to_gpu(g1, stream, b1_f, err, rep) ||
        !spule::loader::pack_expert_bank_to_gpu(g2, stream, b2_f, err, rep) ||
        !spule::loader::pack_expert_bank_to_gpu(g1, stream, b1_0, err, col0) ||
        !spule::loader::pack_expert_bank_to_gpu(g2, stream, b2_0, err, row0) ||
        !spule::loader::pack_expert_bank_to_gpu(g1, stream, b1_1, err, col1) ||
        !spule::loader::pack_expert_bank_to_gpu(g2, stream, b2_1, err, row1)) {
        std::fprintf(stderr, "FAIL pack_expert_bank_to_gpu: %s\n", err.c_str());
        return false;
    }

    const int max_n = 16;
    const size_t ws_bytes = spule::kernels::exl3_moe_workspace_bytes(max_n, top_k, L, H);
    float *d_in = nullptr, *d_of = nullptr, *d_o0 = nullptr, *d_o1 = nullptr;
    float *d_nw = nullptr, *d_nf = nullptr, *d_s0 = nullptr, *d_s1 = nullptr, *d_w = nullptr;
    int32_t* d_ids = nullptr;
    void* d_ws = nullptr;
    if (hipMalloc(&d_in, max_n * L * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_of, max_n * L * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_o0, max_n * L * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_o1, max_n * L * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_nw, L * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_nf, max_n * L * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_s0, max_n * (L / 2) * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_s1, max_n * (L / 2) * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_ids, max_n * top_k * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_w, max_n * top_k * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_ws, ws_bytes) != hipSuccess) {
        std::fprintf(stderr, "FAIL moe hipMalloc\n");
        return false;
    }

    std::vector<float> h_nw(L);
    for (auto& v : h_nw) v = 0.75f + rand_f(seed, 0.25f);
    (void)hipMemcpy(d_nw, h_nw.data(), L * sizeof(float), hipMemcpyHostToDevice);

    bool ok = true;
    for (int n : {1, 4, 16}) {
        std::vector<float> hin(n * L);
        for (auto& v : hin) v = rand_f(seed, 0.5f);
        std::vector<int32_t> hids(n * top_k);
        std::vector<float> hw(n * top_k);
        for (int t = 0; t < n; ++t) {
            for (uint32_t k = 0; k < top_k; ++k) {
                hids[t * top_k + k] = static_cast<int32_t>((t * 3u + k * 5u) % E);
                hw[t * top_k + k] = 0.25f * (1.0f + 0.1f * k);
            }
        }
        (void)hipMemcpy(d_in, hin.data(), hin.size() * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_ids, hids.data(), hids.size() * sizeof(int32_t), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_w, hw.data(), hw.size() * sizeof(float), hipMemcpyHostToDevice);

        auto run_moe = [&](const spule::loader::ExpertBankGpu& b1,
                           const spule::loader::ExpertBankGpu& b2, float* d_out) {
            spule::kernels::Exl3MoeParams mp{};
            mp.w1_bank = &b1;
            mp.w2_bank = &b2;
            mp.d_input = d_in;
            mp.d_expert_ids = d_ids;
            mp.d_expert_weights = d_w;
            mp.d_output = d_out;
            mp.d_workspace = d_ws;
            mp.workspace_bytes = ws_bytes;
            mp.num_tokens = static_cast<uint32_t>(n);
            mp.top_k = top_k;
            mp.activation = spule::kernels::MoeActivation::ClampedRelu2;
            mp.act_clamp_scale = 10.0f;
            mp.routed_scale = 1.0f;
            return spule::kernels::launch_exl3_moe(mp, stream) == hipSuccess;
        };

        if (!run_moe(b1_f, b2_f, d_of) ||
            !run_moe(b1_0, b2_0, d_o0) ||
            !run_moe(b1_1, b2_1, d_o1) ||
            hipStreamSynchronize(stream) != hipSuccess) {
            ok = false;
            break;
        }
        std::vector<float> of(n * L), o0(n * L), o1(n * L);
        (void)hipMemcpy(of.data(), d_of, of.size() * sizeof(float), hipMemcpyDeviceToHost);
        (void)hipMemcpy(o0.data(), d_o0, o0.size() * sizeof(float), hipMemcpyDeviceToHost);
        (void)hipMemcpy(o1.data(), d_o1, o1.size() * sizeof(float), hipMemcpyDeviceToHost);
        double max_abs = 0.0;
        for (size_t i = 0; i < of.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(of[i]) -
                                                  static_cast<double>(o0[i] + o1[i])));
        }
        if (max_abs > 1e-4) {
            std::fprintf(stderr, "FAIL MoE bank TP=2 parity n=%d max_abs=%.3e\n", n, max_abs);
            ok = false;
            break;
        }

        // Verify launch_rmsnorm_slice matches launch_rmsnorm on [n, L] -> [n, L/2] x 2.
        if (!spule::kernels::launch_rmsnorm(d_of, d_nw, d_nf, n, L, 1e-5f, stream) ||
            !spule::kernels::launch_rmsnorm_slice(d_of, d_nw, d_s0, n, L, 0, L / 2, 1e-5f, stream) ||
            !spule::kernels::launch_rmsnorm_slice(d_of, d_nw, d_s1, n, L, L / 2, L / 2, 1e-5f, stream) ||
            hipStreamSynchronize(stream) != hipSuccess) {
            ok = false;
            break;
        }
        std::vector<float> hnf(n * L), hs0(n * (L / 2)), hs1(n * (L / 2));
        (void)hipMemcpy(hnf.data(), d_nf, hnf.size() * sizeof(float), hipMemcpyDeviceToHost);
        (void)hipMemcpy(hs0.data(), d_s0, hs0.size() * sizeof(float), hipMemcpyDeviceToHost);
        (void)hipMemcpy(hs1.data(), d_s1, hs1.size() * sizeof(float), hipMemcpyDeviceToHost);
        double norm_err = 0.0;
        for (int t = 0; t < n; ++t) {
            for (uint32_t j = 0; j < L / 2; ++j) {
                norm_err = std::max(norm_err, std::fabs(double(hnf[t * L + j]) - double(hs0[t * (L / 2) + j])));
                norm_err = std::max(norm_err, std::fabs(double(hnf[t * L + L / 2 + j]) - double(hs1[t * (L / 2) + j])));
            }
        }
        if (norm_err > 1e-6) {
            std::fprintf(stderr, "FAIL rmsnorm_slice parity n=%d err=%.3e\n", n, norm_err);
            ok = false;
            break;
        }
        std::printf("PASS MoE bank Col+Row + rmsnorm_slice parity (n=%2d moe=%.2e norm=%.2e)\n",
                    n, max_abs, norm_err);
    }

    (void)hipFree(d_in);
    (void)hipFree(d_of);
    (void)hipFree(d_o0);
    (void)hipFree(d_o1);
    (void)hipFree(d_nw);
    (void)hipFree(d_nf);
    (void)hipFree(d_s0);
    (void)hipFree(d_s1);
    (void)hipFree(d_ids);
    (void)hipFree(d_w);
    (void)hipFree(d_ws);
    return ok;
}

bool test_distributed_argmax_and_q1s(strix_context ctx, hipStream_t stream) {
    uint32_t seed = 0x55AA33CCu;
    const uint32_t D = 256;
    const uint32_t V = 4096;  // 2048 per rank
    SynthExl3Linear lm;
    lm.build("lm_head", D, V, 8, false, seed);

    std::string err;
    strix_weights w_full = nullptr, w_r0 = nullptr, w_r1 = nullptr;
    if (!spule::loader::prepare_dense_exl3_linear(ctx, lm.spec, stream, &w_full, err) ||
        !spule::loader::prepare_dense_exl3_linear(
            ctx, lm.spec, stream, &w_r0, err, {spule::loader::ShardMode::ColumnParallel, 0, 2}) ||
        !spule::loader::prepare_dense_exl3_linear(
            ctx, lm.spec, stream, &w_r1, err, {spule::loader::ShardMode::ColumnParallel, 1, 2})) {
        std::fprintf(stderr, "FAIL lm_head prepare: %s\n", err.c_str());
        return false;
    }

    spule::kernels::Exl3Q1sHead q_full, q_r0, q_r1;
    if (!spule::kernels::build_exl3_q1s_head(w_full, stream, q_full, err) ||
        !spule::kernels::build_exl3_q1s_head(w_r0, stream, q_r0, err) ||
        !spule::kernels::build_exl3_q1s_head(w_r1, stream, q_r1, err)) {
        std::fprintf(stderr, "FAIL build_exl3_q1s_head: %s\n", err.c_str());
        return false;
    }

    float *d_h = nullptr, *d_lf = nullptr, *d_l0 = nullptr, *d_l1 = nullptr;
    void* d_ws = nullptr;
    const size_t ws_bytes = 8u * 1024u * 1024u;
    spule::kernels::ArgmaxScratch sc{};
    if (hipMalloc(&d_h, D * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_lf, V * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_l0, (V / 2) * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_l1, (V / 2) * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_ws, ws_bytes) != hipSuccess ||
        hipMalloc(&sc.block_max, spule::kernels::ArgmaxScratch::kBlocks * sizeof(float)) != hipSuccess ||
        hipMalloc(&sc.block_idx, spule::kernels::ArgmaxScratch::kBlocks * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&sc.block_sum, spule::kernels::ArgmaxScratch::kBlocks * sizeof(float)) != hipSuccess ||
        hipMalloc(&sc.out_id, sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&sc.out_prob, sizeof(float)) != hipSuccess ||
        hipMalloc(&sc.out_max, sizeof(float)) != hipSuccess ||
        hipMalloc(&sc.out_sum, sizeof(float)) != hipSuccess) {
        std::fprintf(stderr, "FAIL argmax/q1s hipMalloc\n");
        return false;
    }

    std::vector<float> hh(D);
    for (auto& v : hh) v = rand_f(seed, 1.0f);
    (void)hipMemcpy(d_h, hh.data(), D * sizeof(float), hipMemcpyHostToDevice);

    bool ok = run_matmul(ctx, w_full, d_h, d_lf, d_ws, ws_bytes, 1, D, V, stream) &&
              run_matmul(ctx, w_r0, d_h, d_l0, d_ws, ws_bytes, 1, D, V / 2, stream) &&
              run_matmul(ctx, w_r1, d_h, d_l1, d_ws, ws_bytes, 1, D, V / 2, stream);

    auto read_sc = [&](int32_t& id, float& prob, float& mx, float& sm) {
        (void)hipMemcpy(&id, sc.out_id, 4, hipMemcpyDeviceToHost);
        (void)hipMemcpy(&prob, sc.out_prob, 4, hipMemcpyDeviceToHost);
        (void)hipMemcpy(&mx, sc.out_max, 4, hipMemcpyDeviceToHost);
        (void)hipMemcpy(&sm, sc.out_sum, 4, hipMemcpyDeviceToHost);
    };

    int32_t id_f = -1, id_0 = -1, id_1 = -1;
    float p_f = 0, m_f = 0, s_f = 0;
    float p_0 = 0, m_0 = 0, s_0 = 0;
    float p_1 = 0, m_1 = 0, s_1 = 0;

    ok = ok && spule::kernels::launch_argmax_confidence(d_lf, V, sc, stream) &&
         hipStreamSynchronize(stream) == hipSuccess;
    read_sc(id_f, p_f, m_f, s_f);
    ok = ok && spule::kernels::launch_argmax_confidence(d_l0, V / 2, sc, stream) &&
         hipStreamSynchronize(stream) == hipSuccess;
    read_sc(id_0, p_0, m_0, s_0);
    ok = ok && spule::kernels::launch_argmax_confidence(d_l1, V / 2, sc, stream) &&
         hipStreamSynchronize(stream) == hipSuccess;
    read_sc(id_1, p_1, m_1, s_1);

    const bool r1_wins = (m_1 > m_0);
    const int32_t merged_id = r1_wins ? (static_cast<int32_t>(V / 2) + id_1) : id_0;
    const float w_m = r1_wins ? m_1 : m_0;
    const float l_m = r1_wins ? m_0 : m_1;
    const float w_s = r1_wins ? s_1 : s_0;
    const float l_s = r1_wins ? s_0 : s_1;
    const float merged_p = 1.0f / (w_s + l_s * std::exp(l_m - w_m));

    if (!ok || merged_id != id_f || std::fabs(merged_p - p_f) > 1e-5f) {
        std::fprintf(stderr, "FAIL argmax merge: got id=%d p=%.6f exp id=%d p=%.6f\n",
                     merged_id, merged_p, id_f, p_f);
        ok = false;
    } else {
        std::printf("PASS distributed argmax+LSE merge (id=%d prob=%.6f err=%.2e)\n",
                    merged_id, merged_p, std::fabs(merged_p - p_f));
    }

    // Q1S sharded merge check (all groups rescored since total_groups <= 112 -> exact!).
    using Cands = std::vector<spule::kernels::Q1sCand>;
    auto read_cands = [&](const spule::kernels::Exl3Q1sHead& head, int32_t id_base, Cands& out) {
        Cands c(spule::kernels::Exl3Q1sHead::kTopCands);
        if (!spule::kernels::launch_exl3_q1s_top_cands(head, stream) ||
            hipStreamSynchronize(stream) != hipSuccess ||
            hipMemcpy(c.data(), head.d_top_cands, c.size() * sizeof(c[0]),
                      hipMemcpyDeviceToHost) != hipSuccess) {
            return false;
        }
        for (const auto& e : c) {
            if (e.id < 0) break;
            out.push_back({id_base + e.id, e.logit});
        }
        return true;
    };
    Cands cands_full, cands_merged;
    int32_t qid_f = -1, qid_0 = -1, qid_1 = -1;
    float qp_f = 0, qm_f = 0, qs_f = 0;
    float qp_0 = 0, qm_0 = 0, qs_0 = 0;
    float qp_1 = 0, qm_1 = 0, qs_1 = 0;
    ok = ok &&
         spule::kernels::launch_exl3_q1s_draft_head(q_full, d_h, sc.out_id, sc.out_prob, stream,
                                                    sc.out_max, sc.out_sum) &&
         hipStreamSynchronize(stream) == hipSuccess;
    read_sc(qid_f, qp_f, qm_f, qs_f);
    ok = ok && read_cands(q_full, 0, cands_full);
    ok = ok &&
         spule::kernels::launch_exl3_q1s_draft_head(q_r0, d_h, sc.out_id, sc.out_prob, stream,
                                                    sc.out_max, sc.out_sum) &&
         hipStreamSynchronize(stream) == hipSuccess;
    read_sc(qid_0, qp_0, qm_0, qs_0);
    ok = ok && read_cands(q_r0, 0, cands_merged);
    ok = ok &&
         spule::kernels::launch_exl3_q1s_draft_head(q_r1, d_h, sc.out_id, sc.out_prob, stream,
                                                    sc.out_max, sc.out_sum) &&
         hipStreamSynchronize(stream) == hipSuccess;
    read_sc(qid_1, qp_1, qm_1, qs_1);
    ok = ok && read_cands(q_r1, static_cast<int32_t>(V / 2), cands_merged);

    const bool qr1_wins = (qm_1 > qm_0);
    const int32_t qmerged_id = qr1_wins ? (static_cast<int32_t>(V / 2) + qid_1) : qid_0;
    const float qmerged_p =
        1.0f / ((qr1_wins ? qs_1 : qs_0) +
                (qr1_wins ? qs_0 : qs_1) * std::exp((qr1_wins ? qm_0 : qm_1) - (qr1_wins ? qm_1 : qm_0)));
    if (!ok || qmerged_id != id_f || std::fabs(qmerged_p - qp_f) > 1e-4f) {
        std::fprintf(stderr, "FAIL Q1S merge: got id=%d p=%.6f exp id=%d p=%.6f\n",
                     qmerged_id, qmerged_p, id_f, qp_f);
        ok = false;
    } else {
        std::printf("PASS distributed Q1S draft-head merge (id=%d prob=%.6f err=%.2e)\n",
                    qmerged_id, qmerged_p, std::fabs(qmerged_p - qp_f));
    }

    // The best candidates of both shards together are the full head's candidates.
    std::sort(cands_merged.begin(), cands_merged.end(), [](const auto& a, const auto& b) {
        return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
    });
    const size_t n_cands = spule::kernels::Exl3Q1sHead::kTopCands;
    bool cands_ok = ok && cands_full.size() == n_cands && cands_merged.size() == 2u * n_cands &&
                    cands_full[0].id == id_f;
    for (size_t i = 0; cands_ok && i < n_cands; ++i) {
        cands_ok = cands_merged[i].id == cands_full[i].id &&
                   std::fabs(cands_merged[i].logit - cands_full[i].logit) < 1e-4f;
    }
    std::printf("%s distributed Q1S draft candidates\n", cands_ok ? "PASS" : "FAIL");
    ok = ok && cands_ok;

    (void)hipFree(d_h);
    (void)hipFree(d_lf);
    (void)hipFree(d_l0);
    (void)hipFree(d_l1);
    (void)hipFree(d_ws);
    (void)hipFree(sc.block_max);
    (void)hipFree(sc.block_idx);
    (void)hipFree(sc.block_sum);
    (void)hipFree(sc.out_id);
    (void)hipFree(sc.out_prob);
    (void)hipFree(sc.out_max);
    (void)hipFree(sc.out_sum);
    q_full.release();
    q_r0.release();
    q_r1.release();
    (void)strix_weights_destroy(w_full);
    (void)strix_weights_destroy(w_r0);
    (void)strix_weights_destroy(w_r1);
    return ok;
}

bool test_local_two_rank_comm() {
    auto [c0, c1] = spule::dist::make_local_two_rank_comms(true);
    bool ok0 = true, ok1 = true;

    auto worker = [&](spule::dist::Comm* comm, bool& ok_out) {
        hipStream_t s = nullptr;
        if (hipSetDevice(0) != hipSuccess || hipStreamCreate(&s) != hipSuccess) {
            ok_out = false;
            return;
        }
        float *da = nullptr, *db = nullptr;
        const size_t na = 3072, nb = 768;
        if (hipMalloc(&da, na * sizeof(float)) != hipSuccess ||
            hipMalloc(&db, nb * sizeof(float)) != hipSuccess) {
            ok_out = false;
            (void)hipStreamDestroy(s);
            return;
        }
        std::vector<float> ha(na), hb(nb);
        // BF16-wire rounding of a value (round to nearest even), for the exact check below.
        auto bfr = [](float v) {
            uint32_t u = 0;
            std::memcpy(&u, &v, 4);
            u += 0x00007FFFu + ((u >> 16) & 1u);
            u &= 0xFFFF0000u;
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            return f;
        };
        // The last iteration (BF16 wire) uses values BF16 cannot hold: both ranks must get exactly
        // bf16(x0) + bf16(x1), the same bits on each rank.
        const float last0 = 1.2345678f, last1 = -0.33333334f;
        for (int it = 0; it < 200; ++it) {
            const float val = (it == 199) ? (comm->rank() == 0u ? last0 : last1)
                                          : ((comm->rank() == 0u) ? 1.25f : -0.5f);
            std::fill(ha.begin(), ha.end(), val);
            std::fill(hb.begin(), hb.end(), val * 2.0f);
            (void)hipMemcpyAsync(da, ha.data(), na * sizeof(float), hipMemcpyHostToDevice, s);
            (void)hipMemcpyAsync(db, hb.data(), nb * sizeof(float), hipMemcpyHostToDevice, s);
            if (comm->all_reduce_f32_pair(da, na, db, nb, (it & 1) != 0, s) != SPULE_OK) {
                ok_out = false;
                break;
            }
            if (it == 199) {
                (void)hipMemcpy(ha.data(), da, na * sizeof(float), hipMemcpyDeviceToHost);
                (void)hipMemcpy(hb.data(), db, nb * sizeof(float), hipMemcpyDeviceToHost);
                const float want_a = bfr(last0) + bfr(last1);
                const float want_b = bfr(2.0f * last0) + bfr(2.0f * last1);
                for (size_t i = 0; i < na; ++i) ok_out = ok_out && ha[i] == want_a;
                for (size_t i = 0; i < nb; ++i) ok_out = ok_out && hb[i] == want_b;
            }
            uint32_t mine = 100u + comm->rank() + static_cast<uint32_t>(it);
            uint32_t both[2] = {};
            if (comm->all_gather_host(&mine, both, sizeof(uint32_t)) != SPULE_OK ||
                both[0] != 100u + static_cast<uint32_t>(it) ||
                both[1] != 101u + static_cast<uint32_t>(it)) {
                ok_out = false;
                break;
            }
            uint32_t bcast = (comm->rank() == 0u) ? (777u + static_cast<uint32_t>(it)) : 0u;
            if (comm->broadcast_host(&bcast, sizeof(uint32_t), 0u) != SPULE_OK ||
                bcast != 777u + static_cast<uint32_t>(it)) {
                ok_out = false;
                break;
            }
        }
        (void)hipFree(da);
        (void)hipFree(db);
        (void)hipStreamDestroy(s);
    };

    std::thread t0(worker, c0.get(), std::ref(ok0));
    std::thread t1(worker, c1.get(), std::ref(ok1));
    t0.join();
    t1.join();
    if (!ok0 || !ok1) {
        std::fprintf(stderr, "FAIL LocalTwoRankComm stress test\n");
        return false;
    }
    std::printf("PASS LocalTwoRankComm 2-thread rendezvous (200 iters x pair+gather+bcast, BF16 sum symmetric)\n");
    return true;
}

// Sampled decode for the parity check: min_p alone (the model card's defaults) and a flat
// configuration whose candidates overflow the min_p device filter's cap, each for N=1 and MTP3.
constexpr int kSampledRuns = 4;
constexpr uint32_t kSampledTokens = 32;
using SampledTokens = std::array<std::array<std::vector<uint32_t>, 2>, kSampledRuns>;

struct SampledRun {
    const char* name;
    SpuleSamplingParams params;
    uint32_t max_out;
};

std::array<SampledRun, kSampledRuns> sampled_runs() {
    SpuleSamplingParams min_p{};
    spule_sampling_params_init(&min_p);
    min_p.temperature = 1.0f;
    min_p.min_p = 0.005f;
    min_p.seed = 1234u;
    SpuleSamplingParams flat = min_p;
    flat.temperature = 4.0f;
    flat.min_p = 0.0001f;
    flat.seed = 99u;
    return {SampledRun{"min_p N=1", min_p, 1u}, SampledRun{"min_p MTP3", min_p, 4u},
            SampledRun{"flat N=1", flat, 1u}, SampledRun{"flat MTP3", flat, 4u}};
}

// Each run samples kSampledTokens on a fresh fork of base, once through the min_p device filter
// ([run][0]) and once from the full logits ([run][1]). Every rank of a TP group makes the same
// calls in the same order.
bool run_sampled(spule::models::NemoChonkEngine& eng,
                 const spule::models::NemoChonkSession& base,
                 SampledTokens& out,
                 std::string& err) {
    const auto runs = sampled_runs();
    for (int run = 0; run < kSampledRuns; ++run) {
        for (int mode = 0; mode < 2; ++mode) {
            eng.set_sample_host(mode == 1);
            std::unique_ptr<spule::models::NemoChonkSession> s;
            if (eng.fork_session(base, s, err) != SPULE_OK) return false;
            std::vector<uint32_t>& toks = out[run][mode];
            while (toks.size() < kSampledTokens) {
                uint32_t buf[8] = {};
                uint32_t n_out = 0;
                if (eng.decode_step(*s, runs[run].params, buf, runs[run].max_out, &n_out, nullptr,
                                    nullptr, err) != SPULE_OK) {
                    return false;
                }
                for (uint32_t i = 0; i < n_out && toks.size() < kSampledTokens; ++i) {
                    toks.push_back(buf[i]);
                }
            }
        }
    }
    eng.set_sample_host(false);
    return true;
}

// The filter must sample what the full logits sample, the flat runs must have exercised the
// overflow fallback, and with coupled sampling the drafts must not change what a seed gives.
bool check_sampled(const char* what,
                   const SampledTokens& toks,
                   const spule::models::NemoChonkEngine::MinPFilterCounts& counts,
                   bool coupled) {
    const auto runs = sampled_runs();
    for (int run = 0; run < kSampledRuns; ++run) {
        if (toks[run][0] != toks[run][1]) {
            std::fprintf(stderr, "FAIL %s sampled %s: min_p device filter vs full logits differ\n",
                         what, runs[run].name);
            return false;
        }
    }
    for (int run = 0; coupled && run < kSampledRuns; run += 2) {
        // Logits differ a little with the number of rows, so a late token may flip.
        const std::vector<uint32_t>&n1 = toks[run][0], &mtp = toks[run + 1][0];
        const auto diff = std::mismatch(n1.begin(), n1.end(), mtp.begin());
        const auto same = static_cast<uint32_t>(diff.first - n1.begin());
        std::printf("%s sampled: %s == %s on the first %u of %u tokens\n", what,
                    runs[run + 1].name, runs[run].name, same, kSampledTokens);
        if (same < 8u) {
            std::fprintf(stderr, "FAIL %s sampled: MTP drafts change the tokens of a seed\n", what);
            return false;
        }
    }
    if (counts.filtered == 0u || counts.overflow == 0u) {
        std::fprintf(stderr, "FAIL %s sampled: filter calls=%llu overflow=%llu (want both > 0)\n",
                     what, static_cast<unsigned long long>(counts.filtered),
                     static_cast<unsigned long long>(counts.overflow));
        return false;
    }
    std::printf("%s sampled: filter == full logits on %d runs x %u tokens (filter calls=%llu "
                "full=%llu overflow=%llu)\n",
                what, kSampledRuns, kSampledTokens, static_cast<unsigned long long>(counts.filtered),
                static_cast<unsigned long long>(counts.full),
                static_cast<unsigned long long>(counts.overflow));
    return true;
}

bool run_real_model_parity(const std::string& model_path, bool wire_bf16, uint32_t n_gen) {
    const std::vector<uint32_t> prompt = {
        1, 22478, 1278, 1084, 349, 1032, 3488, 1317, 1032, 13442, 1032, 4125, 1317, 6864, 1032, 1692
    };
    SpuleEngineConfig cfg{};
    cfg.struct_size = sizeof(cfg);
    cfg.model_path = model_path.c_str();
    cfg.max_context = 512;
    cfg.world_size = 1;
    cfg.rank = 0;
    cfg.kv_fp8 = 1;
    cfg.enable_mtp = 1;
    cfg.mtp_drafts = 3;

    // 1. Run TP=1 baseline (both N=1 greedy and MTP3 greedy via forked session) and free GPU memory before TP=2.
    std::vector<uint32_t> tp1_n1, tp1_mtp;
    SampledTokens tp1_sampled;
    {
        spule::models::NemoChonkEngine eng1;
        std::string err;
        if (eng1.load(cfg, err) != SPULE_OK) {
            std::fprintf(stderr, "FAIL TP=1 load: %s\n", err.c_str());
            return false;
        }
        std::printf("Loaded TP=1 baseline: weight_bytes=%.2f GiB\n",
                    static_cast<double>(eng1.weight_bytes()) / (1024.0 * 1024.0 * 1024.0));
        std::unique_ptr<spule::models::NemoChonkSession> s1;
        if (eng1.create_session(s1, err) != SPULE_OK ||
            eng1.prefill(*s1, prompt.data(), prompt.size(), nullptr, nullptr, err) != SPULE_OK) {
            std::fprintf(stderr, "FAIL TP=1 prefill: %s\n", err.c_str());
            return false;
        }
        std::unique_ptr<spule::models::NemoChonkSession> sf;
        if (eng1.fork_session(*s1, sf, err) != SPULE_OK) {
            std::fprintf(stderr, "FAIL TP=1 fork: %s\n", err.c_str());
            return false;
        }
        if (!run_sampled(eng1, *s1, tp1_sampled, err)) {
            std::fprintf(stderr, "FAIL TP=1 sampled decode: %s\n", err.c_str());
            return false;
        }
        if (!check_sampled("TP=1", tp1_sampled, eng1.min_p_filter_counts(),
                           eng1.coupled_sampling())) return false;
        SpuleSamplingParams greedy{};
        greedy.temperature = 0.0f;
        greedy.repeat_penalty = 1.0f;
        while (tp1_n1.size() < n_gen) {
            uint32_t out[1] = {};
            uint32_t n_out = 0;
            if (eng1.decode_step(*s1, greedy, out, 1, &n_out, nullptr, nullptr, err) != SPULE_OK) {
                std::fprintf(stderr, "FAIL TP=1 N=1 decode: %s\n", err.c_str());
                return false;
            }
            tp1_n1.push_back(out[0]);
        }
        while (tp1_mtp.size() < n_gen) {
            uint32_t out[8] = {};
            uint32_t n_out = 0;
            if (eng1.decode_step(*sf, greedy, out, 4, &n_out, nullptr, nullptr, err) != SPULE_OK) {
                std::fprintf(stderr, "FAIL TP=1 MTP3 decode: %s\n", err.c_str());
                return false;
            }
            for (uint32_t i = 0; i < n_out && tp1_mtp.size() < n_gen; ++i) {
                tp1_mtp.push_back(out[i]);
            }
        }
    }

    // 2. Run 2-rank TP=2 in-process on M1 (2 threads, ~24 GiB each = ~48 GiB total).
    auto [c0, c1] = spule::dist::make_local_two_rank_comms(wire_bf16);
    std::vector<uint32_t> tp2_n1[2], tp2_mtp[2], tp2_stoch[2];
    SampledTokens tp2_sampled[2];
    spule::models::NemoChonkEngine::MinPFilterCounts tp2_counts[2];
    bool coupled[2] = {false, false};
    bool ok[2] = {false, false};
    std::string errs[2];
    uint64_t wb[2] = {0, 0};

    auto run_rank = [&](int r, spule::dist::Comm* comm) {
        spule::models::NemoChonkEngine eng;
        if (eng.load(cfg, errs[r], comm) != SPULE_OK) return;
        wb[r] = eng.weight_bytes();
        std::unique_ptr<spule::models::NemoChonkSession> s, sf, ss, sb;
        if (eng.create_session(s, errs[r]) != SPULE_OK ||
            eng.prefill(*s, prompt.data(), prompt.size(), nullptr, nullptr, errs[r]) != SPULE_OK ||
            eng.fork_session(*s, sf, errs[r]) != SPULE_OK ||
            eng.fork_session(*s, ss, errs[r]) != SPULE_OK ||
            eng.fork_session(*s, sb, errs[r]) != SPULE_OK) {
            return;
        }
        SpuleSamplingParams greedy{};
        greedy.temperature = 0.0f;
        greedy.repeat_penalty = 1.0f;
        while (tp2_n1[r].size() < n_gen) {
            uint32_t out[1] = {};
            uint32_t n_out = 0;
            if (eng.decode_step(*s, greedy, out, 1, &n_out, nullptr, nullptr, errs[r]) != SPULE_OK) {
                return;
            }
            tp2_n1[r].push_back(out[0]);
        }
        while (tp2_mtp[r].size() < n_gen) {
            uint32_t out[8] = {};
            uint32_t n_out = 0;
            if (eng.decode_step(*sf, greedy, out, 4, &n_out, nullptr, nullptr, errs[r]) != SPULE_OK) {
                return;
            }
            for (uint32_t i = 0; i < n_out && tp2_mtp[r].size() < n_gen; ++i) {
                tp2_mtp[r].push_back(out[i]);
            }
        }
        // Stochastic + repeat_penalty check (verify both ranks produce identical tokens).
        SpuleSamplingParams stoch{};
        stoch.temperature = 0.8f;
        stoch.top_p = 0.9f;
        stoch.repeat_penalty = 1.1f;
        stoch.repeat_last_n = 64;
        stoch.seed = 42;
        for (int k = 0; k < 8; ++k) {
            uint32_t out[1] = {};
            uint32_t n_out = 0;
            if (eng.decode_step(*ss, stoch, out, 1, &n_out, nullptr, nullptr, errs[r]) != SPULE_OK) {
                return;
            }
            tp2_stoch[r].push_back(out[0]);
        }
        if (!run_sampled(eng, *sb, tp2_sampled[r], errs[r])) return;
        tp2_counts[r] = eng.min_p_filter_counts();
        coupled[r] = eng.coupled_sampling();
        ok[r] = true;
    };

    std::thread t0(run_rank, 0, c0.get());
    std::thread t1(run_rank, 1, c1.get());
    t0.join();
    t1.join();

    if (!ok[0] || !ok[1]) {
        std::fprintf(stderr, "FAIL TP=2 real-model run: r0='%s' r1='%s'\n",
                     errs[0].c_str(), errs[1].c_str());
        return false;
    }
    std::printf("Loaded TP=2 (wire=%s): rank0=%.2f GiB rank1=%.2f GiB\n",
                wire_bf16 ? "bf16" : "fp32",
                static_cast<double>(wb[0]) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(wb[1]) / (1024.0 * 1024.0 * 1024.0));

    if (tp2_n1[0] != tp2_n1[1] || tp2_mtp[0] != tp2_mtp[1] || tp2_stoch[0] != tp2_stoch[1] ||
        tp2_sampled[0] != tp2_sampled[1]) {
        std::fprintf(stderr, "FAIL TP=2 rank 0 vs rank 1 token divergence!\n");
        return false;
    }
    if (tp2_counts[0].filtered != tp2_counts[1].filtered ||
        tp2_counts[0].full != tp2_counts[1].full ||
        tp2_counts[0].overflow != tp2_counts[1].overflow) {
        std::fprintf(stderr, "FAIL TP=2 ranks took different min_p filter paths\n");
        return false;
    }
    if (!check_sampled("TP=2", tp2_sampled[0], tp2_counts[0], coupled[0])) return false;
    {
        // Informational: TP=1 and TP=2 logits differ in rounding, so a sample may flip.
        size_t same = 0, total = 0;
        for (int run = 0; run < kSampledRuns; ++run) {
            for (uint32_t i = 0; i < kSampledTokens; ++i) {
                same += tp2_sampled[0][run][0][i] == tp1_sampled[run][0][i] ? 1u : 0u;
                ++total;
            }
        }
        std::printf("Sampled TP=1 vs TP=2: %zu/%zu tokens equal\n", same, total);
    }
    uint32_t match_n1 = 0, match_mtp = 0;
    for (uint32_t i = 0; i < n_gen; ++i) {
        if (tp2_n1[0][i] == tp1_n1[i]) ++match_n1;
        if (tp2_mtp[0][i] == tp1_mtp[i]) ++match_mtp;
    }
    std::printf("Real-model parity (wire=%s): N=1 %u/%u exact, MTP3 %u/%u exact, "
                "rank0==rank1 stochastic 8/8 exact\n",
                wire_bf16 ? "bf16" : "fp32", match_n1, n_gen, match_mtp, n_gen);
    if (tp2_n1[0] != tp2_mtp[0]) {
        std::fprintf(stderr, "FAIL TP=2 MTP3 vs TP=2 N=1 mismatch (lossless MTP violated)!\n");
        return false;
    }
    if (match_n1 != n_gen || match_mtp != n_gen) {
        for (uint32_t i = 0; i < n_gen; ++i) {
            if (tp2_n1[0][i] != tp1_n1[i]) {
                std::fprintf(stderr, "  first diff at tok %u: tp1=%u tp2=%u\n",
                             i, tp1_n1[i], tp2_n1[0][i]);
                break;
            }
        }
        return false;
    }
    return true;
}

void print_device_memory(const char* when) {
    size_t free_b = 0, total_b = 0;
    if (hipMemGetInfo(&free_b, &total_b) == hipSuccess) {
        std::printf("device memory %s: %.1f GiB free of %.1f GiB\n", when,
                    static_cast<double>(free_b) / 1073741824.0,
                    static_cast<double>(total_b) / 1073741824.0);
    }
}

// Drops the page cache of the model's safetensors files (clean pages no longer mapped).
void evict_model_page_cache(const std::string& model_path) {
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(model_path, ec)) {
        if (entry.path().extension() != ".safetensors") continue;
        const int fd = ::open(entry.path().c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) continue;
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);
    }
}

// Dual micro-batch TP=2 prefill (forward_trunk_dmb) must match its sequential reference
// (SPULE_DMB_REFERENCE=1: the same split, micro-batches one after the other) bit for bit: the
// last-position hidden state and logits after a two-chunk prefill (a 4096-token chunk that splits,
// then a remainder that does not), and the greedy N=1 and MTP tokens that follow.
bool run_dmb_parity(const std::string& model_path, uint32_t n_gen) {
    constexpr size_t kPromptTokens = 6000u;
    std::vector<uint32_t> prompt(kPromptTokens);
    uint32_t seed = 0x5eed1234u;
    prompt[0] = 1u;
    for (size_t i = 1; i < prompt.size(); ++i) prompt[i] = 1000u + lcg(seed) % 60000u;
    SpuleEngineConfig cfg{};
    cfg.struct_size = sizeof(cfg);
    cfg.model_path = model_path.c_str();
    cfg.max_context = 8192;
    cfg.world_size = 1;
    cfg.rank = 0;
    cfg.kv_fp8 = 1;
    cfg.enable_mtp = 1;
    cfg.mtp_drafts = 3;
    // Smallest chunk that still splits (kDmbMinTokens), to keep two in-process engines small.
    setenv("SPULE_PREFILL_CHUNK", "4096", 1);
    print_device_memory("before the DMB parity check");

    struct RankOut {
        std::vector<float> hidden;
        std::vector<float> logits;
        std::vector<uint32_t> n1;
        std::vector<uint32_t> mtp;
        std::string err;
        bool ok = false;
    };
    auto run_mode = [&](bool reference, RankOut (&out)[2]) {
        if (reference) {
            setenv("SPULE_DMB_REFERENCE", "1", 1);
        } else {
            unsetenv("SPULE_DMB_REFERENCE");
        }
        std::unique_ptr<spule::dist::Comm> comms[2];
        {
            auto pair = spule::dist::make_local_two_rank_comms(true);
            comms[0] = std::move(pair.first);
            comms[1] = std::move(pair.second);
        }
        // Both ranks share one UMA node here (never in production). Loading them at once keeps
        // the model files' page cache hot while both allocate GPU memory, and near the end the
        // allocations fail because the kernel cannot reclaim that cache in time. load() issues
        // no collectives, so the ranks load one after the other and the cache is dropped after
        // each load.
        std::mutex load_mu;
        auto run_rank_body = [&](int r, spule::dist::Comm* comm) {
            RankOut& o = out[r];
            spule::models::NemoChonkEngine eng;
            {
                std::lock_guard<std::mutex> lock(load_mu);
                const SpuleStatus st = eng.load(cfg, o.err, comm);
                evict_model_page_cache(model_path);
                if (st != SPULE_OK) return;
            }
            std::unique_ptr<spule::models::NemoChonkSession> s, sf;
            if (eng.create_session(s, o.err) != SPULE_OK ||
                eng.prefill(*s, prompt.data(), prompt.size(), nullptr, nullptr, o.err) != SPULE_OK) {
                return;
            }
            const size_t d = eng.config().hidden_size;
            const size_t n_logits = eng.config().vocab_size / eng.tp_size();
            o.hidden.resize(d);
            o.logits.resize(n_logits);
            if (hipMemcpy(o.hidden.data(), s->d_last_hidden, d * sizeof(float),
                          hipMemcpyDeviceToHost) != hipSuccess ||
                hipMemcpy(o.logits.data(), s->d_last_logits, n_logits * sizeof(float),
                          hipMemcpyDeviceToHost) != hipSuccess) {
                o.err = "D2H of hidden/logits failed";
                return;
            }
            if (eng.fork_session(*s, sf, o.err) != SPULE_OK) return;
            SpuleSamplingParams greedy{};
            greedy.temperature = 0.0f;
            greedy.repeat_penalty = 1.0f;
            while (o.n1.size() < n_gen) {
                uint32_t tok[1] = {};
                uint32_t n_out = 0;
                if (eng.decode_step(*s, greedy, tok, 1, &n_out, nullptr, nullptr, o.err) != SPULE_OK) {
                    return;
                }
                o.n1.push_back(tok[0]);
            }
            while (o.mtp.size() < n_gen) {
                uint32_t toks[8] = {};
                uint32_t n_out = 0;
                if (eng.decode_step(*sf, greedy, toks, 4, &n_out, nullptr, nullptr, o.err) != SPULE_OK) {
                    return;
                }
                for (uint32_t i = 0; i < n_out && o.mtp.size() < n_gen; ++i) o.mtp.push_back(toks[i]);
            }
            o.ok = true;
        };
        // A rank that fails destroys its comm (after its engine), which aborts the shared hub so
        // the peer's pending collective returns instead of waiting forever.
        auto run_rank = [&](int r) {
            run_rank_body(r, comms[r].get());
            if (!out[r].ok) comms[r].reset();
        };
        std::thread t0(run_rank, 0);
        std::thread t1(run_rank, 1);
        t0.join();
        t1.join();
    };

    RankOut dmb[2], ref[2];
    run_mode(false, dmb);
    run_mode(true, ref);
    unsetenv("SPULE_DMB_REFERENCE");
    unsetenv("SPULE_PREFILL_CHUNK");
    for (int r = 0; r < 2; ++r) {
        if (!dmb[r].ok || !ref[r].ok) {
            std::fprintf(stderr, "FAIL DMB parity rank %d: dmb [%s] reference [%s]\n", r,
                         dmb[r].err.c_str(), ref[r].err.c_str());
            print_device_memory("after the failure");
            return false;
        }
        const bool same_hidden = std::memcmp(dmb[r].hidden.data(), ref[r].hidden.data(),
                                             dmb[r].hidden.size() * sizeof(float)) == 0;
        const bool same_logits = std::memcmp(dmb[r].logits.data(), ref[r].logits.data(),
                                             dmb[r].logits.size() * sizeof(float)) == 0;
        if (!same_hidden || !same_logits || dmb[r].n1 != ref[r].n1 || dmb[r].mtp != ref[r].mtp) {
            std::fprintf(stderr,
                         "FAIL DMB parity rank %d: hidden %s, logits %s, N=1 %s, MTP %s\n", r,
                         same_hidden ? "same" : "DIFF", same_logits ? "same" : "DIFF",
                         dmb[r].n1 == ref[r].n1 ? "same" : "DIFF",
                         dmb[r].mtp == ref[r].mtp ? "same" : "DIFF");
            return false;
        }
    }
    if (dmb[0].n1 != dmb[1].n1 || dmb[0].mtp != dmb[1].mtp) {
        std::fprintf(stderr, "FAIL DMB parity: ranks decoded different tokens\n");
        return false;
    }
    std::printf("PASS DMB prefill == sequential reference (%zu-token prompt: hidden, logits, "
                "%u N=1 + %u MTP tokens bit-exact on both ranks)\n",
                kPromptTokens, n_gen, n_gen);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string model_path;
    bool wire_bf16 = false;
    bool dmb_only = false, skip_dmb = false;
    uint32_t n_gen = 64;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dmb-only") == 0) {
            dmb_only = true;
        } else if (std::strcmp(argv[i], "--skip-dmb") == 0) {
            skip_dmb = true;  // that check reads the model from disk several times
        } else if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (std::strcmp(argv[i], "--bf16") == 0) {
            wire_bf16 = true;
        } else if (std::strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            n_gen = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        }
    }

    if (hipSetDevice(0) != hipSuccess) {
        std::fprintf(stderr, "hipSetDevice(0) failed\n");
        return 1;
    }
    if (dmb_only) {
        if (model_path.empty()) {
            std::fprintf(stderr, "--dmb-only needs --model\n");
            return 1;
        }
        const bool dmb_ok = run_dmb_parity(model_path, 32u);
        std::printf("spule_test_tp2_parity: %s\n", dmb_ok ? "PASS" : "FAIL");
        return dmb_ok ? 0 : 1;
    }
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) {
        std::fprintf(stderr, "hipStreamCreate failed\n");
        return 1;
    }
    strix_context ctx = nullptr;
    strix_context_desc cd{};
    cd.struct_size = sizeof(cd);
    cd.abi_version = STRIX_TRELLIS_ABI_VERSION;
    cd.device_ordinal = 0;
    if (strix_context_create(&cd, &ctx) != STRIX_SUCCESS) {
        std::fprintf(stderr, "strix_context_create failed\n");
        (void)hipStreamDestroy(stream);
        return 1;
    }

    bool ok = test_dense_exl3_sharding(ctx, stream) &&
              test_moe_bank_and_rmsnorm_slice(stream) &&
              test_distributed_argmax_and_q1s(ctx, stream) &&
              test_local_two_rank_comm();

    (void)strix_context_destroy(ctx);
    (void)hipStreamDestroy(stream);

    if (ok && !model_path.empty() && !skip_dmb) {
        ok = run_dmb_parity(model_path, 32u);
    }
    if (ok && !model_path.empty()) {
        print_device_memory("before the TP=1/TP=2 parity check");
        ok = run_real_model_parity(model_path, wire_bf16, n_gen);
    }

    if (!ok) {
        std::fprintf(stderr, "spule_test_tp2_parity: FAIL\n");
        return 1;
    }
    std::printf("spule_test_tp2_parity: PASS\n");
    return 0;
}
