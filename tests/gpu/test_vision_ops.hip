// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "kernels/common_ops.hpp"
#include "kernels/vision_ops.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#define CHECK(expr)                                                                        \
    do {                                                                                   \
        if (!(expr)) {                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);          \
            return 1;                                                                      \
        }                                                                                  \
    } while (0)

#define HIP_CHECK(expr)                                                                    \
    do {                                                                                   \
        const hipError_t err_ = (expr);                                                    \
        if (err_ != hipSuccess) {                                                          \
            std::fprintf(stderr, "HIP FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__, #expr,  \
                         hipGetErrorString(err_));                                         \
            return 1;                                                                      \
        }                                                                                  \
    } while (0)

namespace {

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return std::numeric_limits<float>::infinity();
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

double rel_l2_diff(const std::vector<float>& ref, const std::vector<float>& got) {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) {
            return std::numeric_limits<double>::infinity();
        }
        const double d = static_cast<double>(ref[i]) - static_cast<double>(got[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

int test_patch_im2col_and_conv() {
    constexpr int H = 56;
    constexpr int W = 84;
    constexpr int P = 14;
    constexpr int Hp = H / P;  // 4
    constexpr int Wp = W / P;  // 6
    constexpr int Np = Hp * Wp;
    constexpr int raw_dim = 3 * P * P;  // 588
    constexpr int padded_dim = 640;
    constexpr int out_dim = 128;

    const float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    const float std_dev[3] = {0.26862954f, 0.26130258f, 0.27577711f};

    std::mt19937 rng(12345u);
    std::vector<std::uint8_t> h_rgb(static_cast<std::size_t>(H) * W * 3u);
    for (auto& v : h_rgb) v = static_cast<std::uint8_t>(rng() & 255u);

    std::vector<float> ref_patches(static_cast<std::size_t>(Np) * padded_dim, 0.0f);
    for (int py = 0; py < Hp; ++py) {
        for (int px = 0; px < Wp; ++px) {
            const int p = py * Wp + px;
            for (int c = 0; c < 3; ++c) {
                for (int ky = 0; ky < P; ++ky) {
                    for (int kx = 0; kx < P; ++kx) {
                        const int y = py * P + ky;
                        const int x = px * P + kx;
                        const std::uint8_t u8 = h_rgb[(y * W + x) * 3 + c];
                        const float norm = (static_cast<float>(u8) / 255.0f - mean[c]) / std_dev[c];
                        ref_patches[p * padded_dim + (c * P + ky) * P + kx] = norm;
                    }
                }
            }
        }
    }

    std::uint8_t* d_rgb = nullptr;
    float* d_patches = nullptr;
    HIP_CHECK(hipMalloc(&d_rgb, h_rgb.size()));
    HIP_CHECK(hipMalloc(&d_patches, ref_patches.size() * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_rgb, h_rgb.data(), h_rgb.size(), hipMemcpyHostToDevice));
    std::vector<float> nan_fill(ref_patches.size(), std::numeric_limits<float>::quiet_NaN());
    HIP_CHECK(hipMemcpy(d_patches, nan_fill.data(), nan_fill.size() * sizeof(float),
                        hipMemcpyHostToDevice));

    CHECK(spule::kernels::launch_vision_patch_im2col(
        d_rgb, d_patches, H, W, P, padded_dim, mean, std_dev, nullptr));
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> got_patches(ref_patches.size(), 0.0f);
    HIP_CHECK(hipMemcpy(got_patches.data(), d_patches, got_patches.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    const float diff = max_abs_diff(ref_patches, got_patches);
    CHECK(diff < 1e-5f);
    for (int p = 0; p < Np; ++p) {
        for (int k = raw_dim; k < padded_dim; ++k) {
            CHECK(got_patches[p * padded_dim + k] == 0.0f);
        }
    }

    // Verify Conv2d equivalence via padded F16 linear against direct CPU Conv2d.
    std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
    std::vector<std::uint16_t> h_w_pad(static_cast<std::size_t>(out_dim) * padded_dim, 0u);
    std::vector<float> h_w_f32(static_cast<std::size_t>(out_dim) * raw_dim, 0.0f);
    for (int oc = 0; oc < out_dim; ++oc) {
        for (int k = 0; k < raw_dim; ++k) {
            const __half hh = __float2half(dist(rng));
            std::uint16_t bits = 0;
            std::memcpy(&bits, &hh, 2);
            h_w_pad[oc * padded_dim + k] = bits;
            h_w_f32[oc * raw_dim + k] = __half2float(hh);
        }
    }

    std::vector<float> ref_conv(static_cast<std::size_t>(Np) * out_dim, 0.0f);
    for (int p = 0; p < Np; ++p) {
        for (int oc = 0; oc < out_dim; ++oc) {
            double acc = 0.0;
            for (int k = 0; k < raw_dim; ++k) {
                acc += static_cast<double>(ref_patches[p * padded_dim + k]) *
                       static_cast<double>(h_w_f32[oc * raw_dim + k]);
            }
            ref_conv[p * out_dim + oc] = static_cast<float>(acc);
        }
    }

    std::uint16_t* d_w = nullptr;
    float* d_out = nullptr;
    HIP_CHECK(hipMalloc(&d_w, h_w_pad.size() * sizeof(std::uint16_t)));
    HIP_CHECK(hipMalloc(&d_out, ref_conv.size() * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_w, h_w_pad.data(), h_w_pad.size() * sizeof(std::uint16_t),
                        hipMemcpyHostToDevice));
    CHECK(spule::kernels::launch_f16_linear(
        d_w, d_patches, d_out, Np, padded_dim, out_dim, false, nullptr));
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> got_conv(ref_conv.size(), 0.0f);
    HIP_CHECK(hipMemcpy(got_conv.data(), d_out, got_conv.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    const double rel = rel_l2_diff(ref_conv, got_conv);
    CHECK(rel < 2e-3);

    // Invalid arg rejections
    CHECK(!spule::kernels::launch_vision_patch_im2col(
        d_rgb, d_patches, H + 1, W, P, padded_dim, mean, std_dev, nullptr));
    CHECK(!spule::kernels::launch_vision_patch_im2col(
        d_rgb, d_patches, H, W, P, raw_dim - 1, mean, std_dev, nullptr));
    const float bad_std_inf[3] = {std::numeric_limits<float>::infinity(), 0.25f, 0.25f};
    const float bad_mean_nan[3] = {std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.5f};
    CHECK(!spule::kernels::launch_vision_patch_im2col(
        d_rgb, d_patches, H, W, P, padded_dim, mean, bad_std_inf, nullptr));
    CHECK(!spule::kernels::launch_vision_patch_im2col(
        d_rgb, d_patches, H, W, P, padded_dim, bad_mean_nan, std_dev, nullptr));

    HIP_CHECK(hipFree(d_out));
    HIP_CHECK(hipFree(d_w));
    HIP_CHECK(hipFree(d_patches));
    HIP_CHECK(hipFree(d_rgb));
    std::printf("  patch_im2col + f16_conv: PASS (im2col_max=%.2e conv_rel_l2=%.2e)\n", diff, rel);
    return 0;
}

int test_2d_rope() {
    constexpr int Hp = 10;
    constexpr int Wp = 14;
    constexpr int Np = Hp * Wp;
    constexpr int H = 16;
    constexpr int D = 128;
    constexpr float theta = 10000.0f;

    std::mt19937 rng(23456u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const std::size_t n = static_cast<std::size_t>(Np) * H * D;
    std::vector<float> h_q(n), h_k(n);
    for (std::size_t i = 0; i < n; ++i) {
        h_q[i] = dist(rng);
        h_k[i] = dist(rng);
    }

    // Exact modeling_nemochonk.py reference
    std::vector<float> ref_q = h_q;
    std::vector<float> ref_k = h_k;
    std::vector<float> freqs(D / 2);
    for (int i = 0; i < D / 2; ++i) {
        freqs[i] = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(D));
    }
    for (int py = 0; py < Hp; ++py) {
        for (int px = 0; px < Wp; ++px) {
            const int p = py * Wp + px;
            for (int j = 0; j < D / 2; ++j) {
                const float angle = (j < D / 4)
                                        ? (static_cast<float>(py) * freqs[2 * j])
                                        : (static_cast<float>(px) * freqs[2 * (j - D / 4) + 1]);
                const float c = std::cos(angle);
                const float s = std::sin(angle);
                for (int h = 0; h < H; ++h) {
                    const std::size_t off = (static_cast<std::size_t>(p) * H + h) * D + 2 * j;
                    const float q0 = ref_q[off], q1 = ref_q[off + 1];
                    ref_q[off] = q0 * c - q1 * s;
                    ref_q[off + 1] = q0 * s + q1 * c;
                    const float k0 = ref_k[off], k1 = ref_k[off + 1];
                    ref_k[off] = k0 * c - k1 * s;
                    ref_k[off + 1] = k0 * s + k1 * c;
                }
            }
        }
    }

    float* d_q = nullptr;
    float* d_k = nullptr;
    HIP_CHECK(hipMalloc(&d_q, n * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_k, n * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_q, h_q.data(), n * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_k, h_k.data(), n * sizeof(float), hipMemcpyHostToDevice));

    // Overlap rejection check
    CHECK(!spule::kernels::launch_vision_2d_rope(d_q, d_q, Hp, Wp, H, D, theta, nullptr));

    CHECK(spule::kernels::launch_vision_2d_rope(d_q, d_k, Hp, Wp, H, D, theta, nullptr));
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> got_q(n), got_k(n);
    HIP_CHECK(hipMemcpy(got_q.data(), d_q, n * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(got_k.data(), d_k, n * sizeof(float), hipMemcpyDeviceToHost));

    const float dq = max_abs_diff(ref_q, got_q);
    const float dk = max_abs_diff(ref_k, got_k);
    CHECK(dq < 2e-5f);
    CHECK(dk < 2e-5f);

    HIP_CHECK(hipFree(d_k));
    HIP_CHECK(hipFree(d_q));
    std::printf("  vision_2d_rope (10x14, H=16, D=128): PASS (dq=%.2e dk=%.2e)\n", dq, dk);
    return 0;
}

int test_flash_attn_case(int n_patches, int num_heads, int head_dim, bool force_unaligned) {
    std::mt19937 rng(34567u + static_cast<unsigned>(n_patches * 31 + head_dim));
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const std::size_t n = static_cast<std::size_t>(n_patches) * num_heads * head_dim;
    std::vector<float> h_q(n), h_k(n), h_v(n);
    for (std::size_t i = 0; i < n; ++i) {
        h_q[i] = dist(rng);
        h_k[i] = dist(rng);
        h_v[i] = dist(rng);
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> ref_out(n, 0.0f);
    std::vector<double> scores(n_patches);
    for (int h = 0; h < num_heads; ++h) {
        for (int qi = 0; qi < n_patches; ++qi) {
            const float* qrow = &h_q[(static_cast<std::size_t>(qi) * num_heads + h) * head_dim];
            double mx = -std::numeric_limits<double>::infinity();
            for (int ki = 0; ki < n_patches; ++ki) {
                const float* krow = &h_k[(static_cast<std::size_t>(ki) * num_heads + h) * head_dim];
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    dot += static_cast<double>(qrow[d]) * static_cast<double>(krow[d]);
                }
                const double s = dot * static_cast<double>(scale);
                scores[ki] = s;
                if (s > mx) mx = s;
            }
            double sum = 0.0;
            for (int ki = 0; ki < n_patches; ++ki) {
                scores[ki] = std::exp(scores[ki] - mx);
                sum += scores[ki];
            }
            float* orow = &ref_out[(static_cast<std::size_t>(qi) * num_heads + h) * head_dim];
            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int ki = 0; ki < n_patches; ++ki) {
                    const float* vrow =
                        &h_v[(static_cast<std::size_t>(ki) * num_heads + h) * head_dim];
                    acc += scores[ki] * static_cast<double>(vrow[d]);
                }
                orow[d] = static_cast<float>(acc / sum);
            }
        }
    }

    const std::size_t pad = force_unaligned ? 1u : 0u;
    const std::size_t guard = 64u;
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o = nullptr;
    HIP_CHECK(hipMalloc(&d_q, (n + pad) * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_k, (n + pad) * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_v, (n + pad) * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_o, (n + pad + guard) * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_q + pad, h_q.data(), n * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_k + pad, h_k.data(), n * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_v + pad, h_v.data(), n * sizeof(float), hipMemcpyHostToDevice));

    std::vector<float> init_o(n + guard, std::numeric_limits<float>::quiet_NaN());
    for (std::size_t i = n; i < n + guard; ++i) init_o[i] = 12345.0f;
    HIP_CHECK(hipMemcpy(d_o + pad, init_o.data(), init_o.size() * sizeof(float),
                        hipMemcpyHostToDevice));

    // Reject aliasing output with inputs
    CHECK(!spule::kernels::launch_vision_flash_attn(
        d_q + pad, d_k + pad, d_v + pad, d_q + pad, n_patches, num_heads, head_dim, scale, nullptr));

    CHECK(spule::kernels::launch_vision_flash_attn(
        d_q + pad, d_k + pad, d_v + pad, d_o + pad, n_patches, num_heads, head_dim, scale, nullptr));
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> got_full(n + guard, 0.0f);
    HIP_CHECK(hipMemcpy(got_full.data(), d_o + pad, got_full.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    for (std::size_t i = n; i < n + guard; ++i) {
        CHECK(got_full[i] == 12345.0f);
    }
    std::vector<float> got_out(got_full.begin(), got_full.begin() + static_cast<std::ptrdiff_t>(n));
    const double rel = rel_l2_diff(ref_out, got_out);
    const float mx = max_abs_diff(ref_out, got_out);
    const double tol = (head_dim == 128 && !force_unaligned) ? 3e-3 : 1e-4;
    CHECK(rel < tol);

    HIP_CHECK(hipFree(d_o));
    HIP_CHECK(hipFree(d_v));
    HIP_CHECK(hipFree(d_k));
    HIP_CHECK(hipFree(d_q));
    std::printf("  vision_flash_attn (N=%d H=%d D=%d unaligned=%d): PASS (rel_l2=%.2e max=%.2e)\n",
                n_patches, num_heads, head_dim, force_unaligned ? 1 : 0, rel, mx);
    return 0;
}

int test_silu_gelu_unfold_scatter() {
    std::mt19937 rng(45678u);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);

    // 1. SiLU-mul (aligned + odd tail + in-place aliases out==a, out==b, a==b==out, partial overlap, n=0)
    CHECK(spule::kernels::launch_silu_mul(nullptr, nullptr, nullptr, 0u, nullptr));
    for (std::size_t n : {std::size_t(4096), std::size_t(4099)}) {
        std::vector<float> ha(n), hb(n), ref(n), ref_self(n);
        for (std::size_t i = 0; i < n; ++i) {
            ha[i] = dist(rng);
            hb[i] = dist(rng);
            ref[i] = (ha[i] / (1.0f + std::exp(-ha[i]))) * hb[i];
            ref_self[i] = (ha[i] / (1.0f + std::exp(-ha[i]))) * ha[i];
        }
        float *da = nullptr, *db = nullptr, *dc = nullptr;
        HIP_CHECK(hipMalloc(&da, (n + 2u) * sizeof(float)));
        HIP_CHECK(hipMalloc(&db, (n + 2u) * sizeof(float)));
        HIP_CHECK(hipMalloc(&dc, (n + 2u) * sizeof(float)));
        HIP_CHECK(hipMemcpy(da, ha.data(), n * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(db, hb.data(), n * sizeof(float), hipMemcpyHostToDevice));
        // Partial overlap must be rejected
        CHECK(!spule::kernels::launch_silu_mul(da, db, da + 1, n, nullptr));
        CHECK(!spule::kernels::launch_silu_mul(da, db, db + 1, n, nullptr));
        // Out-of-place, out==a, out==b, a==b==out, and unaligned offset +1
        CHECK(spule::kernels::launch_silu_mul(da, db, dc, n, nullptr));
        CHECK(spule::kernels::launch_silu_mul(da, db, da, n, nullptr));
        HIP_CHECK(hipMemcpy(da, ha.data(), n * sizeof(float), hipMemcpyHostToDevice));
        CHECK(spule::kernels::launch_silu_mul(da, db, db, n, nullptr));
        CHECK(spule::kernels::launch_silu_mul(da, da, da, n, nullptr));
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> gc(n), gb(n), gself(n);
        HIP_CHECK(hipMemcpy(gc.data(), dc, n * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(gb.data(), db, n * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(gself.data(), da, n * sizeof(float), hipMemcpyDeviceToHost));
        CHECK(max_abs_diff(ref, gc) < 2e-5f);
        CHECK(max_abs_diff(ref, gb) < 2e-5f);
        CHECK(max_abs_diff(ref_self, gself) < 2e-5f);
        // Unaligned scalar path
        HIP_CHECK(hipMemcpy(da + 1, ha.data(), n * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(db + 1, hb.data(), n * sizeof(float), hipMemcpyHostToDevice));
        CHECK(spule::kernels::launch_silu_mul(da + 1, db + 1, dc + 1, n, nullptr));
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(gc.data(), dc + 1, n * sizeof(float), hipMemcpyDeviceToHost));
        CHECK(max_abs_diff(ref, gc) < 2e-5f);
        HIP_CHECK(hipFree(dc));
        HIP_CHECK(hipFree(db));
        HIP_CHECK(hipFree(da));
    }

    // 2. GELU tanh (aligned + tail + in-place + out-of-place + unaligned + overlap + extreme |x|=100)
    CHECK(spule::kernels::launch_gelu_tanh(nullptr, nullptr, 0u, nullptr));
    for (std::size_t n : {std::size_t(3072), std::size_t(3075)}) {
        std::vector<float> hx(n), ref(n);
        for (std::size_t i = 0; i < n; ++i) {
            hx[i] = (i == 0) ? 100.0f : ((i == 1) ? -100.0f : dist(rng));
            const double x = hx[i];
            ref[i] = static_cast<float>(
                0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))));
        }
        float *dx = nullptr, *dy = nullptr;
        HIP_CHECK(hipMalloc(&dx, (n + 2u) * sizeof(float)));
        HIP_CHECK(hipMalloc(&dy, (n + 2u) * sizeof(float)));
        HIP_CHECK(hipMemcpy(dx, hx.data(), n * sizeof(float), hipMemcpyHostToDevice));
        CHECK(!spule::kernels::launch_gelu_tanh(dx, dx + 1, n, nullptr));
        CHECK(spule::kernels::launch_gelu_tanh(dx, dy, n, nullptr));
        CHECK(spule::kernels::launch_gelu_tanh(dx, dx, n, nullptr));
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> gx(n), gy(n);
        HIP_CHECK(hipMemcpy(gx.data(), dx, n * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(gy.data(), dy, n * sizeof(float), hipMemcpyDeviceToHost));
        CHECK(max_abs_diff(ref, gx) < 2e-5f);
        CHECK(max_abs_diff(ref, gy) < 2e-5f);
        // Unaligned scalar path
        HIP_CHECK(hipMemcpy(dx + 1, hx.data(), n * sizeof(float), hipMemcpyHostToDevice));
        CHECK(spule::kernels::launch_gelu_tanh(dx + 1, dy + 1, n, nullptr));
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(gy.data(), dy + 1, n * sizeof(float), hipMemcpyDeviceToHost));
        CHECK(max_abs_diff(ref, gy) < 2e-5f);
        HIP_CHECK(hipFree(dy));
        HIP_CHECK(hipFree(dx));
    }

    // 3. Spatial unfold channel-major (2x2 fast path + 3x3 general path)
    for (int s : {2, 3}) {
        const int Hm = 5;
        const int Wm = 7;
        const int Hp = Hm * s;
        const int Wp = Wm * s;
        const int D = 259;  // non-multiple of 256 to exercise tail
        const std::size_t n_in = static_cast<std::size_t>(Hp) * Wp * D;
        const std::size_t n_out = static_cast<std::size_t>(Hm) * Wm * D * s * s;
        std::vector<float> hin(n_in), ref(n_out, -1.0f);
        for (std::size_t i = 0; i < n_in; ++i) hin[i] = static_cast<float>(i % 997) * 0.01f;

        for (int my = 0; my < Hm; ++my) {
            for (int mx = 0; mx < Wm; ++mx) {
                const int m = my * Wm + mx;
                for (int c = 0; c < D; ++c) {
                    for (int ky = 0; ky < s; ++ky) {
                        for (int kx = 0; kx < s; ++kx) {
                            const int py = my * s + ky;
                            const int px = mx * s + kx;
                            ref[(static_cast<std::size_t>(m) * D + c) * (s * s) + ky * s + kx] =
                                hin[(static_cast<std::size_t>(py) * Wp + px) * D + c];
                        }
                    }
                }
            }
        }

        float *din = nullptr, *dout = nullptr;
        HIP_CHECK(hipMalloc(&din, n_in * sizeof(float)));
        HIP_CHECK(hipMalloc(&dout, n_out * sizeof(float)));
        HIP_CHECK(hipMemcpy(din, hin.data(), n_in * sizeof(float), hipMemcpyHostToDevice));
        CHECK(!spule::kernels::launch_vision_spatial_unfold(din, din, Hp, Wp, D, s, nullptr));
        CHECK(!spule::kernels::launch_vision_spatial_unfold(din, dout, 50000, 50000, D, 50000, nullptr));
        CHECK(spule::kernels::launch_vision_spatial_unfold(din, dout, Hp, Wp, D, s, nullptr));
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> gout(n_out);
        HIP_CHECK(hipMemcpy(gout.data(), dout, n_out * sizeof(float), hipMemcpyDeviceToHost));
        CHECK(max_abs_diff(ref, gout) == 0.0f);
        HIP_CHECK(hipFree(dout));
        HIP_CHECK(hipFree(din));
    }

    // 4. Image embedding scatter across split chunks (verifying [IMG_BREAK]/[IMG_END] untouched)
    {
        constexpr int Hm = 3;
        constexpr int Wm = 4;
        constexpr int D = 64;
        constexpr std::size_t img_off = 5;  // spans prompt tokens [5, 5 + 3*(4+1) = 20)
        constexpr int total_tokens = 25;
        std::vector<float> full_ref(static_cast<std::size_t>(total_tokens) * D, -7.0f);
        std::vector<float> h_emb(static_cast<std::size_t>(Hm) * Wm * D);
        for (int e = 0; e < Hm * Wm; ++e) {
            for (int d = 0; d < D; ++d) {
                h_emb[e * D + d] = static_cast<float>(e * 100 + d);
            }
            const int r = e / Wm;
            const int c = e % Wm;
            const std::size_t pos = img_off + static_cast<std::size_t>(r) * (Wm + 1) + c;
            for (int d = 0; d < D; ++d) {
                full_ref[pos * D + d] = h_emb[e * D + d];
            }
        }

        float* d_emb = nullptr;
        HIP_CHECK(hipMalloc(&d_emb, h_emb.size() * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_emb, h_emb.data(), h_emb.size() * sizeof(float),
                            hipMemcpyHostToDevice));

        // Process in chunks of 6 tokens so image straddles 3 chunk boundaries.
        for (std::size_t coff = 0; coff < total_tokens; coff += 6) {
            const int clen = static_cast<int>(std::min<std::size_t>(6, total_tokens - coff));
            std::vector<float> chunk_init(static_cast<std::size_t>(clen) * D, -7.0f);
            float* d_cur = nullptr;
            HIP_CHECK(hipMalloc(&d_cur, chunk_init.size() * sizeof(float)));
            HIP_CHECK(hipMemcpy(d_cur, chunk_init.data(), chunk_init.size() * sizeof(float),
                                hipMemcpyHostToDevice));
            CHECK(spule::kernels::launch_scatter_image_embeds(
                d_cur, d_emb, coff, clen, img_off, Hm, Wm, D, nullptr));
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<float> got(chunk_init.size());
            HIP_CHECK(hipMemcpy(got.data(), d_cur, got.size() * sizeof(float),
                                hipMemcpyDeviceToHost));
            std::vector<float> ref_slice(
                full_ref.begin() + static_cast<std::ptrdiff_t>(coff * D),
                full_ref.begin() + static_cast<std::ptrdiff_t>((coff + clen) * D));
            CHECK(max_abs_diff(ref_slice, got) == 0.0f);
            HIP_CHECK(hipFree(d_cur));
        }
        // Reject aliasing/overflow on scatter_image_embeds
        CHECK(!spule::kernels::launch_scatter_image_embeds(
            d_emb, d_emb, 0, 4, 0, Hm, Wm, D, nullptr));
        CHECK(!spule::kernels::launch_scatter_image_embeds(
            d_emb, d_emb + 1, 0, 4, 0, Hm, std::numeric_limits<int>::max(), D, nullptr));
        HIP_CHECK(hipFree(d_emb));
    }

    // 4b. Scatter with odd hidden_size (scalar path)
    {
        constexpr int Hm = 2, Wm = 2, D = 67;
        std::vector<float> h_emb(static_cast<std::size_t>(Hm) * Wm * D);
        for (std::size_t i = 0; i < h_emb.size(); ++i) h_emb[i] = static_cast<float>(i + 1u);
        float *d_emb = nullptr, *d_cur = nullptr;
        HIP_CHECK(hipMalloc(&d_emb, h_emb.size() * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_cur, 6u * D * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_emb, h_emb.data(), h_emb.size() * sizeof(float), hipMemcpyHostToDevice));
        std::vector<float> init_cur(6u * D, -3.0f);
        HIP_CHECK(hipMemcpy(d_cur, init_cur.data(), init_cur.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK(spule::kernels::launch_scatter_image_embeds(d_cur, d_emb, 0, 6, 0, Hm, Wm, D, nullptr));
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> got(6u * D);
        HIP_CHECK(hipMemcpy(got.data(), d_cur, got.size() * sizeof(float), hipMemcpyDeviceToHost));
        for (int d = 0; d < D; ++d) {
            CHECK(got[0 * D + d] == h_emb[0 * D + d]);
            CHECK(got[1 * D + d] == h_emb[1 * D + d]);
            CHECK(got[2 * D + d] == -3.0f);  // [IMG_BREAK]
            CHECK(got[3 * D + d] == h_emb[2 * D + d]);
            CHECK(got[4 * D + d] == h_emb[3 * D + d]);
            CHECK(got[5 * D + d] == -3.0f);  // [IMG_END]
        }
        HIP_CHECK(hipFree(d_cur));
        HIP_CHECK(hipFree(d_emb));
    }

    std::printf("  silu_mul + gelu_tanh + spatial_unfold + scatter_image_embeds: PASS\n");
    return 0;
}

int test_flash_attn_extreme_softmax() {
    // Exercise online softmax rescaling when tile 0 has very negative scores (-50) and
    // tile 1 has large positive scores (+50), verifying both WMMA and scalar paths stay accurate.
    constexpr int N = 64;
    constexpr int H = 2;
    constexpr int D = 128;
    const float scale = 1.0f;
    const std::size_t total = static_cast<std::size_t>(N) * H * D;
    std::vector<float> h_q(total, 0.0f), h_k(total, 0.0f), h_v(total, 0.0f);
    for (int h = 0; h < H; ++h) {
        for (int i = 0; i < N; ++i) {
            h_q[(static_cast<std::size_t>(i) * H + h) * D + 0] = 1.0f;
            h_k[(static_cast<std::size_t>(i) * H + h) * D + 0] = (i < 32) ? -50.0f : 50.0f;
            for (int d = 0; d < D; ++d) {
                h_v[(static_cast<std::size_t>(i) * H + h) * D + d] =
                    (i < 32) ? -99.0f : static_cast<float>(d + 1 + h * 10);
            }
        }
    }
    for (bool unaligned : {false, true}) {
        const std::size_t pad = unaligned ? 1u : 0u;
        float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o = nullptr;
        HIP_CHECK(hipMalloc(&d_q, (total + pad) * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_k, (total + pad) * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_v, (total + pad) * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_o, (total + pad) * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_q + pad, h_q.data(), total * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_k + pad, h_k.data(), total * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_v + pad, h_v.data(), total * sizeof(float), hipMemcpyHostToDevice));
        CHECK(spule::kernels::launch_vision_flash_attn(
            d_q + pad, d_k + pad, d_v + pad, d_o + pad, N, H, D, scale, nullptr));
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> got(total);
        HIP_CHECK(hipMemcpy(got.data(), d_o + pad, total * sizeof(float), hipMemcpyDeviceToHost));
        for (int h = 0; h < H; ++h) {
            for (int i = 0; i < N; ++i) {
                for (int d = 0; d < D; ++d) {
                    const float exp_v = static_cast<float>(d + 1 + h * 10);
                    const float got_v = got[(static_cast<std::size_t>(i) * H + h) * D + d];
                    CHECK(std::isfinite(got_v));
                    CHECK(std::fabs(got_v - exp_v) < 0.25f);
                }
            }
        }
        HIP_CHECK(hipFree(d_o));
        HIP_CHECK(hipFree(d_v));
        HIP_CHECK(hipFree(d_k));
        HIP_CHECK(hipFree(d_q));
    }
    std::printf("  vision_flash_attn extreme online-softmax rescaling: PASS\n");
    return 0;
}

}  // namespace

int main() {
    std::printf("Running vision_ops GPU parity tests...\n");
    if (test_patch_im2col_and_conv() != 0) return 1;
    if (test_2d_rope() != 0) return 1;
    // Test WMMA fast path across edge/tile-boundary sizes + larger grid
    if (test_flash_attn_case(1, 4, 128, false) != 0) return 1;
    if (test_flash_attn_case(17, 16, 128, false) != 0) return 1;
    if (test_flash_attn_case(32, 8, 128, false) != 0) return 1;
    if (test_flash_attn_case(33, 8, 128, false) != 0) return 1;
    if (test_flash_attn_case(64, 8, 128, false) != 0) return 1;
    if (test_flash_attn_case(65, 16, 128, false) != 0) return 1;
    if (test_flash_attn_case(140, 16, 128, false) != 0) return 1;
    // Test scalar FP32 fallback (unaligned D=128 and non-128 D=96)
    if (test_flash_attn_case(37, 8, 128, true) != 0) return 1;
    if (test_flash_attn_case(37, 8, 96, false) != 0) return 1;
    if (test_flash_attn_extreme_softmax() != 0) return 1;
    if (test_silu_gelu_unfold_scatter() != 0) return 1;
    std::printf("test_vision_ops: ALL PASS\n");
    return 0;
}
