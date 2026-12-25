// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <vector>

#include "kernels/comm_ops.hpp"
#include "kernels/common_ops.hpp"
#include "kernels/exl3_embed.hpp"
#include "kernels/gdp.hpp"
#include "kernels/mqa_indexer.hpp"

namespace {

using namespace spule::kernels;

#define HIP_OK(expr)                                                               \
    do {                                                                           \
        hipError_t _err = (expr);                                                  \
        if (_err != hipSuccess) {                                                  \
            std::fprintf(stderr, "HIP error %d (%s) at %s:%d: %s\n",               \
                         static_cast<int>(_err), hipGetErrorString(_err),          \
                         __FILE__, __LINE__, #expr);                               \
            return false;                                                          \
        }                                                                          \
    } while (0)

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n",                    \
                         __FILE__, __LINE__, #cond);                               \
            return false;                                                          \
        }                                                                          \
    } while (0)

uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

float rand_f32(uint64_t& s, float lo = -1.0f, float hi = 1.0f) {
    const double u = static_cast<double>(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(lo + (hi - lo) * u);
}

uint16_t f32_to_f16_bits(float v) {
    _Float16 h = static_cast<_Float16>(v);
    uint16_t b = 0;
    std::memcpy(&b, &h, 2);
    return b;
}

float f16_bits_to_f32(uint16_t b) {
    _Float16 h;
    std::memcpy(&h, &b, 2);
    return static_cast<float>(h);
}

float host_e4m3_to_f32(uint8_t c) {
    const uint32_t mag = c & 0x7Fu;
    const uint32_t sign = static_cast<uint32_t>(c & 0x80u) << 24;
    if ((mag >> 3) != 0) {
        const uint32_t bits = sign | ((mag << 20) + (120u << 23));
        float f = 0.0f;
        std::memcpy(&f, &bits, 4);
        return f;
    }
    const float val = static_cast<float>(mag) * 0.001953125f;
    return (c & 0x80u) ? -val : val;
}

struct Metrics {
    double max_abs = 0.0;
    double cos = 1.0;
    bool finite = true;
};

Metrics compare_vec(const std::vector<float>& got, const std::vector<float>& ref) {
    Metrics m{};
    if (got.size() != ref.size()) {
        m.finite = false;
        m.max_abs = INFINITY;
        m.cos = 0.0;
        return m;
    }
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            m.finite = false;
            return m;
        }
        const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        if (d > m.max_abs) m.max_abs = d;
        dot += static_cast<double>(got[i]) * static_cast<double>(ref[i]);
        ng += static_cast<double>(got[i]) * static_cast<double>(got[i]);
        nr += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    if (ng == 0.0 && nr == 0.0) {
        m.cos = 1.0;
    } else if (ng == 0.0 || nr == 0.0) {
        m.cos = 0.0;
    } else {
        m.cos = dot / std::sqrt(ng * nr);
    }
    return m;
}

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    DevBuf() = default;
    ~DevBuf() {
        if (ptr) (void)hipFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    bool alloc(size_t n) {
        count = n;
        if (n == 0) return true;
        return hipMalloc(&ptr, n * sizeof(T)) == hipSuccess;
    }
    bool upload(const std::vector<T>& h) {
        if (!ptr && !alloc(h.size())) return false;
        return hipMemcpy(ptr, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess;
    }
    bool upload_raw(const T* h, size_t n) {
        if (!ptr && !alloc(n)) return false;
        return hipMemcpy(ptr, h, n * sizeof(T), hipMemcpyHostToDevice) == hipSuccess;
    }
    bool download(std::vector<T>& h) const {
        h.resize(count);
        if (count == 0) return true;
        return hipMemcpy(h.data(), ptr, count * sizeof(T), hipMemcpyDeviceToHost) == hipSuccess;
    }
};

// ---------------- 1. f16_linear ----------------
bool test_f16_linear() {
    uint64_t rng = 0x1111222233334444ull;
    struct Case {
        int in_dim;
        int out_dim;
        int n_tokens;
        bool add_to_y;
    };
    const Case cases[] = {
        {3072, 4, 1, false},
        {3072, 72, 4, false},
        {3072, 128, 4, false},
        {3072, 512, 1, false},
        {3072, 512, 2, false},
        {3072, 512, 3, false},
        {3072, 512, 4, false},
        {384, 512, 2, false},  // 2x chunked LDS partial second-chunk guard (v0=true, v1=false)
        {384, 512, 4, false},
        {768, 512, 3, false},  // 2x chunked LDS multi-iter tail (base8=64 -> v0=true, v1=false)
        {768, 512, 4, false},
        {520, 512, 4, false},  // 2x chunked LDS 1-tile tail across chunk boundary
        {192, 512, 4, true},   // 2x chunked LDS partial v0 on iter 0 + add_to_y=true
        {272, 165, 6, false},  // LDS vec tail: in_dim%256!=0, out_dim%4!=0, blocks_y>1
        {3072, 512, 16, false},
        {3072, 512, 64, false},
        {3072, 512, 64, true},
        {3072, 128, 128, false},
        {3072, 72, 64, false},
        {3072, 72, 4, true},
        {13, 5, 3, false},  // scalar tail fallback
    };

    for (const auto& c : cases) {
        std::vector<uint16_t> h_w(static_cast<size_t>(c.out_dim) * c.in_dim);
        std::vector<float> h_x(static_cast<size_t>(c.n_tokens) * c.in_dim);
        std::vector<float> h_y0(static_cast<size_t>(c.n_tokens) * c.out_dim, 0.0f);
        for (auto& v : h_w) v = f32_to_f16_bits(rand_f32(rng, -0.05f, 0.05f));
        for (auto& v : h_x) v = rand_f32(rng, -1.0f, 1.0f);
        if (c.add_to_y) {
            for (auto& v : h_y0) v = rand_f32(rng, -0.5f, 0.5f);
        }

        std::vector<float> h_ref = h_y0;
        for (int t = 0; t < c.n_tokens; ++t) {
            for (int o = 0; o < c.out_dim; ++o) {
                double acc = 0.0;
                for (int k = 0; k < c.in_dim; ++k) {
                    acc += static_cast<double>(f16_bits_to_f32(h_w[static_cast<size_t>(o) * c.in_dim + k])) *
                           static_cast<double>(h_x[static_cast<size_t>(t) * c.in_dim + k]);
                }
                h_ref[static_cast<size_t>(t) * c.out_dim + o] =
                    static_cast<float>((c.add_to_y ? h_y0[static_cast<size_t>(t) * c.out_dim + o] : 0.0f) + acc);
            }
        }

        DevBuf<uint16_t> d_w;
        DevBuf<float> d_x, d_y;
        CHECK(d_w.upload(h_w) && d_x.upload(h_x) && d_y.upload(h_y0));
        CHECK(launch_f16_linear(d_w.ptr, d_x.ptr, d_y.ptr, c.n_tokens, c.in_dim, c.out_dim, c.add_to_y, nullptr));
        HIP_OK(hipDeviceSynchronize());

        std::vector<float> h_got;
        CHECK(d_y.download(h_got));
        const Metrics m = compare_vec(h_got, h_ref);
        std::printf("  f16_linear (%d->%d, N=%d, add=%d): max_abs=%.3e cos=%.8f\n",
                    c.in_dim, c.out_dim, c.n_tokens, static_cast<int>(c.add_to_y), m.max_abs, m.cos);
        CHECK(m.finite && m.max_abs < 2e-2 && m.cos > 0.9999);
    }
    return true;
}

// ---------------- 2. 3-stream HC & common ops ----------------
bool test_hc_and_common_ops() {
    uint64_t rng = 0x5555666677778888ull;
    const int n_tokens = 4;
    const int d = 3072;
    const float eps = 1e-5f;
    const float max_forget = 0.1f;

    std::vector<float> h_x(static_cast<size_t>(n_tokens) * d);
    std::vector<float> h_upd(static_cast<size_t>(n_tokens) * d);
    std::vector<float> h_nwa(d), h_nwb(d), h_lnb(d);
    for (auto& v : h_x) v = rand_f32(rng, -1.5f, 1.5f);
    for (auto& v : h_upd) v = rand_f32(rng, -0.8f, 0.8f);
    for (auto& v : h_nwa) v = rand_f32(rng, 0.5f, 1.5f);
    for (auto& v : h_nwb) v = rand_f32(rng, 0.5f, 1.5f);
    for (auto& v : h_lnb) v = rand_f32(rng, -0.2f, 0.2f);

    const float r_logit_a[3] = {-0.3f, 0.2f, 0.7f};
    const float r_logit_b[3] = {0.5f, -0.6f, 0.1f};
    const float w_logit[3] = {-0.4f, 0.1f, 0.8f};
    const float ret_logit[3] = {-1.2f, 0.0f, 1.5f};

    float rw_a[3], ww[3], mix[9], rw_b[3], ww_unused[3], mix_unused[9];
    compute_hc_params(r_logit_a, w_logit, ret_logit, max_forget, rw_a, ww, mix);
    compute_hc_params(r_logit_b, w_logit, ret_logit, max_forget, rw_b, ww_unused, mix_unused);

    // CPU ref matching modeling_nemochonk.py WideResidual{Reader,Writer}
    auto sig = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
    std::vector<float> ref_streams(static_cast<size_t>(n_tokens) * 3 * d);
    std::vector<float> ref_out_a(static_cast<size_t>(n_tokens) * d);
    std::vector<float> ref_out_b(static_cast<size_t>(n_tokens) * d);
    for (int t = 0; t < n_tokens; ++t) {
        double ss_a = 0.0, ss_b = 0.0;
        std::vector<double> ra(d), rb(d);
        for (int i = 0; i < d; ++i) {
            double s_new[3];
            for (int k = 0; k < 3; ++k) {
                const double g = 1.0 - max_forget * sig(-ret_logit[k]);
                const double wk = 2.0 * sig(w_logit[k]);
                s_new[k] = g * h_x[t * d + i] + wk * h_upd[t * d + i];
                ref_streams[(t * 3 + k) * d + i] = static_cast<float>(s_new[k]);
            }
            double a = 0.0, b = 0.0;
            for (int k = 0; k < 3; ++k) {
                a += sig(r_logit_a[k]) * s_new[k];
                b += sig(r_logit_b[k]) * s_new[k];
            }
            ra[i] = a;
            rb[i] = b;
            ss_a += a * a;
            ss_b += b * b;
        }
        const double inv_a = 1.0 / std::sqrt(ss_a / d + eps);
        const double inv_b = 1.0 / std::sqrt(ss_b / d + eps);
        for (int i = 0; i < d; ++i) {
            ref_out_a[t * d + i] = static_cast<float>(ra[i] * inv_a * h_nwa[i]);
            ref_out_b[t * d + i] = static_cast<float>(rb[i] * inv_b * h_nwb[i]);
        }
    }

    DevBuf<float> d_x, d_upd, d_streams, d_nwa, d_nwb, d_lnb, d_out_a, d_out_b, d_tmp;
    DevBuf<float> d_mix, d_ww, d_rwa, d_rwb;
    CHECK(d_x.upload(h_x) && d_upd.upload(h_upd) && d_nwa.upload(h_nwa) &&
          d_nwb.upload(h_nwb) && d_lnb.upload(h_lnb));
    CHECK(d_streams.alloc(ref_streams.size()) && d_out_a.alloc(ref_out_a.size()) &&
          d_out_b.alloc(ref_out_b.size()) && d_tmp.alloc(static_cast<size_t>(n_tokens) * 2 * d));
    CHECK(d_mix.upload_raw(mix, 9) && d_ww.upload_raw(ww, 3) &&
          d_rwa.upload_raw(rw_a, 3) && d_rwb.upload_raw(rw_b, 3));

    // Single write+read+rmsnorm
    CHECK(launch_hc_init_streams(d_x.ptr, d_streams.ptr, n_tokens, d, nullptr));
    CHECK(launch_hc_write_read_rmsnorm(d_streams.ptr, d_mix.ptr, d_ww.ptr, d_upd.ptr,
                                       d_rwa.ptr, d_nwa.ptr, d_out_a.ptr, n_tokens, d, eps, nullptr));
    HIP_OK(hipDeviceSynchronize());
    std::vector<float> got_st, got_a, got_b;
    CHECK(d_streams.download(got_st) && d_out_a.download(got_a));
    Metrics ms = compare_vec(got_st, ref_streams);
    Metrics ma = compare_vec(got_a, ref_out_a);
    std::printf("  hc_write_read_rmsnorm: streams max_abs=%.3e, out max_abs=%.3e\n", ms.max_abs, ma.max_abs);
    CHECK(ms.finite && ma.finite && ms.max_abs < 1e-5 && ma.max_abs < 1e-5);

    // Pair write+read+rmsnorm
    CHECK(launch_hc_init_streams(d_x.ptr, d_streams.ptr, n_tokens, d, nullptr));
    CHECK(launch_hc_write_read_rmsnorm_pair(d_streams.ptr, d_mix.ptr, d_ww.ptr, d_upd.ptr,
                                            d_rwa.ptr, d_nwa.ptr, d_out_a.ptr,
                                            d_rwb.ptr, d_nwb.ptr, d_out_b.ptr,
                                            n_tokens, d, eps, nullptr));
    HIP_OK(hipDeviceSynchronize());
    CHECK(d_streams.download(got_st) && d_out_a.download(got_a) && d_out_b.download(got_b));
    ms = compare_vec(got_st, ref_streams);
    ma = compare_vec(got_a, ref_out_a);
    Metrics mb = compare_vec(got_b, ref_out_b);
    std::printf("  hc_write_read_rmsnorm_pair: streams=%.3e out_a=%.3e out_b=%.3e\n",
                ms.max_abs, ma.max_abs, mb.max_abs);
    CHECK(ms.finite && ma.finite && mb.finite &&
          ms.max_abs < 1e-5 && ma.max_abs < 1e-5 && mb.max_abs < 1e-5);

    // LayerNorm, ClampedReluSqr, MtpConcatNorms, ArgmaxConfidence
    CHECK(launch_layernorm(d_x.ptr, d_nwa.ptr, d_lnb.ptr, d_out_a.ptr, n_tokens, d, eps, nullptr));
    CHECK(launch_clamped_relu_sqr(d_x.ptr, d_out_b.ptr, static_cast<size_t>(n_tokens) * d, 16.0f, nullptr));
    CHECK(launch_mtp_concat_norms(d_x.ptr, d_nwa.ptr, d_upd.ptr, d_nwb.ptr, d_tmp.ptr, n_tokens, d, eps, nullptr));
    HIP_OK(hipDeviceSynchronize());

    std::vector<float> ref_ln(static_cast<size_t>(n_tokens) * d);
    std::vector<float> ref_crelu(static_cast<size_t>(n_tokens) * d);
    std::vector<float> ref_cat(static_cast<size_t>(n_tokens) * 2 * d);
    for (int t = 0; t < n_tokens; ++t) {
        double mean = 0.0, var = 0.0, sse = 0.0, ssh = 0.0;
        for (int i = 0; i < d; ++i) {
            mean += h_x[t * d + i];
            sse += static_cast<double>(h_x[t * d + i]) * h_x[t * d + i];
            ssh += static_cast<double>(h_upd[t * d + i]) * h_upd[t * d + i];
        }
        mean /= d;
        for (int i = 0; i < d; ++i) {
            const double diff = h_x[t * d + i] - mean;
            var += diff * diff;
        }
        const double inv_std = 1.0 / std::sqrt(var / d + eps);
        const double inv_e = 1.0 / std::sqrt(sse / d + eps);
        const double inv_h = 1.0 / std::sqrt(ssh / d + eps);
        for (int i = 0; i < d; ++i) {
            ref_ln[t * d + i] = static_cast<float>((h_x[t * d + i] - mean) * inv_std * h_nwa[i] + h_lnb[i]);
            const float xv = h_x[t * d + i];
            const float tv = (xv <= 0.0f) ? 0.0f : (16.0f * std::tanh(xv / 16.0f));
            ref_crelu[t * d + i] = tv * tv;
            ref_cat[t * 2 * d + i] = static_cast<float>(h_x[t * d + i] * inv_e * h_nwa[i]);
            ref_cat[t * 2 * d + d + i] = static_cast<float>(h_upd[t * d + i] * inv_h * h_nwb[i]);
        }
    }
    std::vector<float> got_cat;
    CHECK(d_out_a.download(got_a) && d_out_b.download(got_b) && d_tmp.download(got_cat));
    const Metrics mln = compare_vec(got_a, ref_ln);
    const Metrics mcl = compare_vec(got_b, ref_crelu);
    const Metrics mcat = compare_vec(got_cat, ref_cat);
    std::printf("  layernorm=%.3e clamped_relu2=%.3e mtp_concat_norms=%.3e\n",
                mln.max_abs, mcl.max_abs, mcat.max_abs);
    CHECK(mln.max_abs < 1e-5 && mcl.max_abs < 1e-5 && mcat.max_abs < 1e-5);

    // Argmax confidence check
    const int vocab = 10000;
    std::vector<float> h_logits(vocab, -3.0f);
    h_logits[4321] = 10.0f;
    h_logits[1234] = 9.0f;
    DevBuf<float> d_logits, d_bmax, d_bsum, d_prob;
    DevBuf<int32_t> d_bidx, d_id;
    CHECK(d_logits.upload(h_logits));
    CHECK(d_bmax.alloc(ArgmaxScratch::kBlocks) && d_bsum.alloc(ArgmaxScratch::kBlocks) &&
          d_bidx.alloc(ArgmaxScratch::kBlocks) && d_id.alloc(1) && d_prob.alloc(1));
    ArgmaxScratch asc{d_bmax.ptr, d_bidx.ptr, d_bsum.ptr, d_id.ptr, d_prob.ptr};
    CHECK(launch_argmax_confidence(d_logits.ptr, vocab, asc, nullptr));
    HIP_OK(hipDeviceSynchronize());
    std::vector<int32_t> got_id;
    std::vector<float> got_prob;
    CHECK(d_id.download(got_id) && d_prob.download(got_prob));
    double ref_sum = 0.0;
    for (float v : h_logits) ref_sum += std::exp(static_cast<double>(v) - 10.0);
    const float ref_prob = static_cast<float>(1.0 / ref_sum);
    std::printf("  argmax_conf: id=%d (exp 4321) prob=%.6f (exp %.6f)\n", got_id[0], got_prob[0], ref_prob);
    CHECK(got_id[0] == 4321 && std::fabs(got_prob[0] - ref_prob) < 1e-4f);
    return true;
}

// ---------------- 3. moe_route_topk ----------------
bool test_moe_route_topk() {
    uint64_t rng = 0x9999AAAABBBBCCCCull;
    const int n_tokens = 4;
    const int E = 512;
    const int top_k = 10;
    const float scale = 3.16f;

    std::vector<float> h_logits(static_cast<size_t>(n_tokens) * E);
    std::vector<float> h_bias(E);
    for (auto& v : h_logits) v = rand_f32(rng, -4.0f, 4.0f);
    for (auto& v : h_bias) v = rand_f32(rng, -0.3f, 0.3f);

    std::vector<int32_t> ref_ids(static_cast<size_t>(n_tokens) * top_k);
    std::vector<float> ref_w(static_cast<size_t>(n_tokens) * top_k);
    for (int t = 0; t < n_tokens; ++t) {
        std::vector<std::pair<double, int>> cands(E);
        std::vector<double> probs(E);
        for (int e = 0; e < E; ++e) {
            const double lg = h_logits[t * E + e];
            const double pr = 1.0 / (1.0 + std::exp(-lg));
            probs[e] = pr;
            cands[e] = {pr + h_bias[e], e};
        }
        std::stable_sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        double wsum = 0.0;
        for (int k = 0; k < top_k; ++k) {
            ref_ids[t * top_k + k] = cands[k].second;
            wsum += probs[cands[k].second];
        }
        for (int k = 0; k < top_k; ++k) {
            ref_w[t * top_k + k] = static_cast<float>(probs[cands[k].second] * (scale / wsum));
        }
    }

    DevBuf<float> d_logits, d_bias, d_w;
    DevBuf<int32_t> d_ids;
    CHECK(d_logits.upload(h_logits) && d_bias.upload(h_bias));
    CHECK(d_ids.alloc(ref_ids.size()) && d_w.alloc(ref_w.size()));
    CHECK(launch_moe_route_topk(d_logits.ptr, d_bias.ptr, d_ids.ptr, d_w.ptr,
                                n_tokens, E, top_k, false, true, scale, nullptr));
    HIP_OK(hipDeviceSynchronize());

    std::vector<int32_t> got_ids;
    std::vector<float> got_w;
    CHECK(d_ids.download(got_ids) && d_w.download(got_w));
    for (size_t i = 0; i < ref_ids.size(); ++i) {
        CHECK(got_ids[i] == ref_ids[i]);
    }
    const Metrics mw = compare_vec(got_w, ref_w);
    std::printf("  moe_route_topk (E=512, topk=10, scale=3.16): exact IDs, w max_abs=%.3e\n", mw.max_abs);
    CHECK(mw.finite && mw.max_abs < 1e-5);
    return true;
}

// ---------------- 4. GDP (HF [H, P, D] axis order) ----------------
void cpu_gdp_conv1d_silu(const std::vector<float>& q,
                         const std::vector<float>& k,
                         const std::vector<float>& v,
                         const std::vector<float>& conv_w,
                         std::vector<float>& conv_state,
                         std::vector<float>& mixed_out,
                         int n_tokens,
                         int q_dim,
                         int k_dim,
                         int v_dim) {
    const int C = q_dim + k_dim + v_dim;
    mixed_out.assign(static_cast<size_t>(n_tokens) * C, 0.0f);
    for (int c = 0; c < C; ++c) {
        double h0 = conv_state[0 * C + c];
        double h1 = conv_state[1 * C + c];
        double h2 = conv_state[2 * C + c];
        const double w0 = conv_w[c * 4 + 0];
        const double w1 = conv_w[c * 4 + 1];
        const double w2 = conv_w[c * 4 + 2];
        const double w3 = conv_w[c * 4 + 3];
        for (int t = 0; t < n_tokens; ++t) {
            double x = 0.0;
            if (c < q_dim) x = q[t * q_dim + c];
            else if (c < q_dim + k_dim) x = k[t * k_dim + (c - q_dim)];
            else x = v[t * v_dim + (c - q_dim - k_dim)];
            const double acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
            mixed_out[t * C + c] = static_cast<float>(acc / (1.0 + std::exp(-acc)));
            h0 = h1;
            h1 = h2;
            h2 = x;
        }
        conv_state[0 * C + c] = static_cast<float>(h0);
        conv_state[1 * C + c] = static_cast<float>(h1);
        conv_state[2 * C + c] = static_cast<float>(h2);
    }
}

void cpu_gdp_recurrence_hpd(const std::vector<float>& mixed_qkv,
                            const std::vector<float>& alpha_proj,
                            const std::vector<float>& beta_proj,
                            const std::vector<float>& ssm_a,
                            const std::vector<float>& dt_bias,
                            std::vector<float>& ssm_state,
                            std::vector<float>& out,
                            int n_tokens,
                            int H,
                            int D,
                            int V,
                            int P,
                            float decay_min) {
    const int q_dim = H * D;
    const int k_dim = H * P * D;
    const int v_dim = H * P * V;
    const int C = q_dim + k_dim + v_dim;
    out.assign(static_cast<size_t>(n_tokens) * H * V, 0.0f);
    const double q_scale = 1.0 / std::sqrt(static_cast<double>(D));

    for (int t = 0; t < n_tokens; ++t) {
        const float* mt = &mixed_qkv[static_cast<size_t>(t) * C];
        for (int hi = 0; hi < H; ++hi) {
            double* st_base = nullptr;
            (void)st_base;
            std::vector<double> S(static_cast<size_t>(D) * V);
            for (int i = 0; i < D * V; ++i) {
                S[i] = ssm_state[static_cast<size_t>(hi) * D * V + i];
            }
            const double x = static_cast<double>(alpha_proj[t * H + hi]) + dt_bias[hi];
            const double sp = x > 20.0 ? x : std::log1p(std::exp(x));
            double g = sp * ssm_a[hi];
            if (decay_min < 0.0f) g = std::min(std::max(g, static_cast<double>(decay_min)), 0.0);
            const double decay = std::exp(g);
            for (double& sv : S) sv *= decay;

            for (int step = 0; step < P; ++step) {
                const float* k_raw = mt + q_dim + (hi * P + step) * D;
                double kn2 = 0.0;
                for (int i = 0; i < D; ++i) kn2 += static_cast<double>(k_raw[i]) * k_raw[i];
                const double k_inv = 1.0 / std::sqrt(kn2 + 1e-6);
                std::vector<double> k(D);
                for (int i = 0; i < D; ++i) k[i] = k_raw[i] * k_inv;

                const double beta_raw = beta_proj[t * (H * P) + hi * P + step];
                const double beta = 1.0 / (1.0 + std::exp(-beta_raw));
                const float* v_raw = mt + q_dim + k_dim + (hi * P + step) * V;

                std::vector<double> delta(V, 0.0);
                for (int j = 0; j < V; ++j) {
                    double pred = 0.0;
                    for (int i = 0; i < D; ++i) pred += S[i * V + j] * k[i];
                    delta[j] = beta * (static_cast<double>(v_raw[j]) - pred);
                }
                for (int i = 0; i < D; ++i) {
                    for (int j = 0; j < V; ++j) {
                        S[i * V + j] += k[i] * delta[j];
                    }
                }
            }

            const float* q_raw = mt + hi * D;
            double qn2 = 0.0;
            for (int i = 0; i < D; ++i) qn2 += static_cast<double>(q_raw[i]) * q_raw[i];
            const double q_inv = (1.0 / std::sqrt(qn2 + 1e-6)) * q_scale;
            for (int j = 0; j < V; ++j) {
                double o = 0.0;
                for (int i = 0; i < D; ++i) o += S[i * V + j] * (q_raw[i] * q_inv);
                out[(t * H + hi) * V + j] = static_cast<float>(o);
            }
            for (int i = 0; i < D * V; ++i) {
                ssm_state[static_cast<size_t>(hi) * D * V + i] = static_cast<float>(S[i]);
            }
        }
    }
}

bool test_gdp() {
    uint64_t rng = 0x13579BDF2468ACE0ull;
    const int H = 4;  // small head count keeps CPU ref fast while matching exact D=128, V=64, P=3
    const int D = 128;
    const int V = 64;
    const int P = 3;
    const int q_dim = H * D;
    const int k_dim = H * P * D;
    const int v_dim = H * P * V;
    const int C = q_dim + k_dim + v_dim;
    const float decay_min = -4.0f;

    std::vector<float> conv_w(static_cast<size_t>(C) * 4);
    std::vector<float> a_log(H), ssm_a(H), dt_bias(H), ssm_norm(H * V);
    for (auto& v : conv_w) v = rand_f32(rng, -0.5f, 0.5f);
    for (int hi = 0; hi < H; ++hi) {
        a_log[hi] = rand_f32(rng, -2.0f, 0.3f);
        ssm_a[hi] = -std::exp(a_log[hi]);  // precomputed -expf(A_log[hi])
        dt_bias[hi] = rand_f32(rng, -1.0f, 0.5f);
    }
    for (auto& v : ssm_norm) v = rand_f32(rng, 0.5f, 1.5f);

    // (1) Conv1d + recurrent N=4 (multi-token and sequential 1-tok) vs CPU [H, P, D] ref
    {
        const int N = 4;
        std::vector<float> q(N * q_dim), k(N * k_dim), v(N * v_dim);
        std::vector<float> alpha(N * H), beta(N * H * P), gate(N * H * V);
        std::vector<float> init_conv(3 * C), init_ssm(H * D * V);
        for (auto& x : q) x = rand_f32(rng, -1.0f, 1.0f);
        for (auto& x : k) x = rand_f32(rng, -1.0f, 1.0f);
        for (auto& x : v) x = rand_f32(rng, -1.0f, 1.0f);
        for (auto& x : alpha) x = rand_f32(rng, -1.5f, 1.5f);
        for (auto& x : beta) x = rand_f32(rng, -1.5f, 1.5f);
        for (auto& x : gate) x = rand_f32(rng, -1.5f, 1.5f);
        for (auto& x : init_conv) x = rand_f32(rng, -0.5f, 0.5f);
        for (auto& x : init_ssm) x = rand_f32(rng, -0.2f, 0.2f);

        auto ref_conv = init_conv;
        auto ref_ssm = init_ssm;
        std::vector<float> ref_mixed, ref_out;
        cpu_gdp_conv1d_silu(q, k, v, conv_w, ref_conv, ref_mixed, N, q_dim, k_dim, v_dim);
        cpu_gdp_recurrence_hpd(ref_mixed, alpha, beta, ssm_a, dt_bias, ref_ssm, ref_out, N, H, D, V, P, decay_min);

        DevBuf<float> d_q, d_k, d_v, d_cw, d_cs, d_mix, d_a, d_b, d_sa, d_dt, d_ssm, d_out;
        DevBuf<float> d_step_conv, d_step_ssm, d_gate, d_snorm;
        CHECK(d_q.upload(q) && d_k.upload(k) && d_v.upload(v) && d_cw.upload(conv_w));
        CHECK(d_cs.upload(init_conv) && d_mix.alloc(N * C));
        CHECK(d_a.upload(alpha) && d_b.upload(beta) && d_sa.upload(ssm_a) && d_dt.upload(dt_bias));
        CHECK(d_ssm.upload(init_ssm) && d_out.alloc(N * H * V));
        CHECK(d_step_conv.alloc(N * 3 * C) && d_step_ssm.alloc(N * H * D * V));
        CHECK(d_gate.upload(gate) && d_snorm.upload(ssm_norm));

        CHECK(launch_gdp_conv1d_silu(d_q.ptr, d_k.ptr, d_v.ptr, d_cw.ptr, d_cs.ptr, d_mix.ptr,
                                     N, q_dim, k_dim, v_dim, 4, true, nullptr, d_step_conv.ptr));
        CHECK(launch_gdp_recurrence(d_mix.ptr, d_a.ptr, d_b.ptr, d_sa.ptr, d_dt.ptr, d_ssm.ptr,
                                    d_out.ptr, N, H, D, V, P, decay_min, true, nullptr, d_step_ssm.ptr));
        HIP_OK(hipDeviceSynchronize());

        std::vector<float> got_mix, got_out, got_ssm;
        CHECK(d_mix.download(got_mix) && d_out.download(got_out) && d_ssm.download(got_ssm));
        const Metrics mm = compare_vec(got_mix, ref_mixed);
        const Metrics mo = compare_vec(got_out, ref_out);
        const Metrics ms = compare_vec(got_ssm, ref_ssm);
        std::printf("  gdp_rec (N=4 [H,P,D]): conv=%.3e out max_abs=%.3e cos=%.8f ssm=%.3e\n",
                    mm.max_abs, mo.max_abs, mo.cos, ms.max_abs);
        CHECK(mm.finite && mo.finite && ms.finite &&
              mo.max_abs < 1e-3 && mo.cos > 0.99999 && ms.max_abs < 1e-3);

        // (3) O(1) rollback at step 1 (post-token 1, i.e., after 2 tokens) vs fresh N=2 run
        std::vector<float> all_step_conv, all_step_ssm;
        CHECK(d_step_conv.download(all_step_conv) && d_step_ssm.download(all_step_ssm));
        std::vector<float> rb_conv(all_step_conv.begin() + 1 * 3 * C,
                                   all_step_conv.begin() + 2 * 3 * C);
        std::vector<float> rb_ssm(all_step_ssm.begin() + 1 * H * D * V,
                                  all_step_ssm.begin() + 2 * H * D * V);

        CHECK(d_cs.upload(init_conv) && d_ssm.upload(init_ssm));
        CHECK(launch_gdp_conv1d_silu(d_q.ptr, d_k.ptr, d_v.ptr, d_cw.ptr, d_cs.ptr, d_mix.ptr,
                                     2, q_dim, k_dim, v_dim, 4, true, nullptr));
        CHECK(launch_gdp_recurrence(d_mix.ptr, d_a.ptr, d_b.ptr, d_sa.ptr, d_dt.ptr, d_ssm.ptr,
                                    d_out.ptr, 2, H, D, V, P, decay_min, true, nullptr));
        HIP_OK(hipDeviceSynchronize());
        std::vector<float> fresh_conv, fresh_ssm;
        CHECK(d_cs.download(fresh_conv) && d_ssm.download(fresh_ssm));
        const Metrics mrc = compare_vec(rb_conv, fresh_conv);
        const Metrics mrs = compare_vec(rb_ssm, fresh_ssm);
        std::printf("  gdp_rollback (step 1 vs fresh N=2): conv=%.3e ssm=%.3e\n", mrc.max_abs, mrs.max_abs);
        CHECK(mrc.finite && mrs.finite && mrc.max_abs < 1e-6 && mrs.max_abs < 1e-6);

        // Sequential 1-token x 4 vs multi-token N=4
        CHECK(d_cs.upload(init_conv) && d_ssm.upload(init_ssm));
        std::vector<float> seq_out(N * H * V);
        for (int t = 0; t < N; ++t) {
            CHECK(launch_gdp_conv1d_silu(d_q.ptr + t * q_dim, d_k.ptr + t * k_dim, d_v.ptr + t * v_dim,
                                         d_cw.ptr, d_cs.ptr, d_mix.ptr, 1, q_dim, k_dim, v_dim, 4, true, nullptr));
            CHECK(launch_gdp_recurrence(d_mix.ptr, d_a.ptr + t * H, d_b.ptr + t * H * P,
                                        d_sa.ptr, d_dt.ptr, d_ssm.ptr, d_out.ptr,
                                        1, H, D, V, P, decay_min, true, nullptr));
            HIP_OK(hipDeviceSynchronize());
            HIP_OK(hipMemcpy(seq_out.data() + t * H * V, d_out.ptr,
                             static_cast<size_t>(H * V) * sizeof(float), hipMemcpyDeviceToHost));
        }
        const Metrics mseq = compare_vec(seq_out, ref_out);
        std::printf("  gdp_seq (1x4 vs CPU): max_abs=%.3e cos=%.8f\n", mseq.max_abs, mseq.cos);
        CHECK(mseq.finite && mseq.max_abs < 1e-3 && mseq.cos > 0.99999);

        // Gate + RMSNorm check
        CHECK(d_out.upload(ref_out));
        CHECK(launch_gdp_gate_rmsnorm(d_out.ptr, d_gate.ptr, d_snorm.ptr, N, H, V, 1e-5f, nullptr));
        HIP_OK(hipDeviceSynchronize());
        std::vector<float> got_gated, ref_gated(N * H * V);
        CHECK(d_out.download(got_gated));
        for (int t = 0; t < N; ++t) {
            for (int hi = 0; hi < H; ++hi) {
                double ss = 0.0;
                std::vector<double> tmp(V);
                for (int j = 0; j < V; ++j) {
                    const int idx = (t * H + hi) * V + j;
                    const double gv = gate[idx];
                    tmp[j] = ref_out[idx] * (gv / (1.0 + std::exp(-gv)));
                    ss += tmp[j] * tmp[j];
                }
                const double inv = 1.0 / std::sqrt(ss / V + 1e-5);
                for (int j = 0; j < V; ++j) {
                    ref_gated[(t * H + hi) * V + j] =
                        static_cast<float>(tmp[j] * inv * ssm_norm[hi * V + j]);
                }
            }
        }
        const Metrics mg = compare_vec(got_gated, ref_gated);
        std::printf("  gdp_gate_rmsnorm: max_abs=%.3e cos=%.8f\n", mg.max_abs, mg.cos);
        CHECK(mg.finite && mg.max_abs < 1e-5 && mg.cos > 0.99999);
    }

    // (2) Chunkwise-WY WMMA N=32 (2x16) vs CPU ref & recurrent
    {
        const int N = 32;
        const int n_chunks = 2;
        std::vector<float> mixed(static_cast<size_t>(N) * C);
        std::vector<float> alpha(N * H), beta(N * H * P), init_ssm(H * D * V);
        for (auto& x : mixed) x = rand_f32(rng, -1.0f, 1.0f);
        for (auto& x : alpha) x = rand_f32(rng, -1.5f, 1.0f);
        for (auto& x : beta) x = rand_f32(rng, -1.5f, 1.0f);
        for (auto& x : init_ssm) x = rand_f32(rng, -0.2f, 0.2f);

        auto ref_ssm = init_ssm;
        std::vector<float> ref_out;
        cpu_gdp_recurrence_hpd(mixed, alpha, beta, ssm_a, dt_bias, ref_ssm, ref_out, N, H, D, V, P, decay_min);

        DevBuf<float> d_mix, d_a, d_b, d_sa, d_dt, d_ssm_rec, d_out_rec, d_ssm_wy, d_out_wy;
        DevBuf<float> ws_u, ws_gend;
        DevBuf<uint16_t> ws_w, ws_kt, ws_qd, ws_aqk;
        CHECK(d_mix.upload(mixed) && d_a.upload(alpha) && d_b.upload(beta) &&
              d_sa.upload(ssm_a) && d_dt.upload(dt_bias));
        CHECK(d_ssm_rec.upload(init_ssm) && d_out_rec.alloc(N * H * V));
        CHECK(d_ssm_wy.upload(init_ssm) && d_out_wy.alloc(N * H * V));
        CHECK(ws_u.alloc(H * n_chunks * 48 * 64) && ws_w.alloc(H * n_chunks * 48 * 128) &&
              ws_kt.alloc(H * n_chunks * 128 * 48) && ws_qd.alloc(H * n_chunks * 16 * 128) &&
              ws_aqk.alloc(H * n_chunks * 16 * 48) && ws_gend.alloc(H * n_chunks));
        GdpChunkScratch sc{ws_u.ptr, ws_w.ptr, ws_kt.ptr, ws_qd.ptr, ws_aqk.ptr, ws_gend.ptr, n_chunks};

        CHECK(launch_gdp_recurrence(d_mix.ptr, d_a.ptr, d_b.ptr, d_sa.ptr, d_dt.ptr, d_ssm_rec.ptr,
                                    d_out_rec.ptr, N, H, D, V, P, decay_min, true, nullptr, nullptr, nullptr));
        CHECK(launch_gdp_recurrence(d_mix.ptr, d_a.ptr, d_b.ptr, d_sa.ptr, d_dt.ptr, d_ssm_wy.ptr,
                                    d_out_wy.ptr, N, H, D, V, P, decay_min, true, nullptr, nullptr, &sc));
        HIP_OK(hipDeviceSynchronize());

        std::vector<float> got_rec, got_wy, got_ssm_wy;
        CHECK(d_out_rec.download(got_rec) && d_out_wy.download(got_wy) && d_ssm_wy.download(got_ssm_wy));
        const Metrics m_wy_cpu = compare_vec(got_wy, ref_out);
        const Metrics m_wy_rec = compare_vec(got_wy, got_rec);
        const Metrics m_wy_ssm = compare_vec(got_ssm_wy, ref_ssm);
        std::printf("  gdp_chunkwise_wy (N=32 [H,P,D]): vs_cpu max_abs=%.3e cos=%.8f | vs_rec=%.3e | ssm=%.3e\n",
                    m_wy_cpu.max_abs, m_wy_cpu.cos, m_wy_rec.max_abs, m_wy_ssm.max_abs);
        CHECK(m_wy_cpu.finite && m_wy_rec.finite && m_wy_ssm.finite &&
              m_wy_cpu.max_abs < 5e-3 && m_wy_cpu.cos > 0.9999 &&
              m_wy_rec.max_abs < 5e-3 && m_wy_rec.cos > 0.9999);
    }
    return true;
}

// ---------------- 5. MQA + FP8 KV + Lightning Indexer Top-K ----------------
std::vector<float> cpu_mqa_f32(const std::vector<float>& q,
                               const std::vector<float>& k_cache,
                               const std::vector<float>& v_cache,
                               const std::vector<int32_t>* topk,
                               int pos0,
                               int n_tokens,
                               int n_heads,
                               int head_dim,
                               int top_k,
                               float scale) {
    std::vector<float> out(static_cast<size_t>(n_tokens) * n_heads * head_dim, 0.0f);
    for (int t = 0; t < n_tokens; ++t) {
        const int valid_kv = pos0 + t + 1;
        const int n_keys = topk ? top_k : valid_kv;
        for (int h = 0; h < n_heads; ++h) {
            const float* qh = &q[(static_cast<size_t>(t) * n_heads + h) * head_dim];
            std::vector<double> scores;
            std::vector<int> pos_list;
            double m = -DBL_MAX;
            for (int i = 0; i < n_keys; ++i) {
                const int p = topk ? (*topk)[static_cast<size_t>(t) * top_k + i] : i;
                if (p < 0 || p >= valid_kv) continue;
                double dot = 0.0;
                const float* kp = &k_cache[static_cast<size_t>(p) * head_dim];
                for (int d = 0; d < head_dim; ++d) dot += static_cast<double>(qh[d]) * kp[d];
                dot *= scale;
                scores.push_back(dot);
                pos_list.push_back(p);
                if (dot > m) m = dot;
            }
            double l = 0.0;
            std::vector<double> acc(head_dim, 0.0);
            for (size_t i = 0; i < scores.size(); ++i) {
                const double w = std::exp(scores[i] - m);
                l += w;
                const float* vp = &v_cache[static_cast<size_t>(pos_list[i]) * head_dim];
                for (int d = 0; d < head_dim; ++d) acc[d] += w * vp[d];
            }
            const double inv_l = (l > 0.0) ? (1.0 / l) : 0.0;
            for (int d = 0; d < head_dim; ++d) {
                out[(static_cast<size_t>(t) * n_heads + h) * head_dim + d] =
                    static_cast<float>(acc[d] * inv_l);
            }
        }
    }
    return out;
}

std::vector<float> cpu_dequant_kv_fp8(const std::vector<uint8_t>& raw, int kv_len, bool is_v) {
    std::vector<float> out(static_cast<size_t>(kv_len) * 256);
    for (int p = 0; p < kv_len; ++p) {
        const uint8_t* row = raw.data() + static_cast<size_t>(p) * kFp8KvRowBytes;
        float sc[4];
        std::memcpy(sc, row + 512, 16);
        const int base = is_v ? 256 : 0;
        const int sbase = is_v ? 2 : 0;
        for (int g = 0; g < 2; ++g) {
            for (int d = 0; d < 128; ++d) {
                out[static_cast<size_t>(p) * 256 + g * 128 + d] =
                    host_e4m3_to_f32(row[base + g * 128 + d]) * sc[sbase + g];
            }
        }
    }
    return out;
}

std::vector<float> cpu_dequant_idx_fp8(const std::vector<uint8_t>& raw, int kv_len) {
    std::vector<float> out(static_cast<size_t>(kv_len) * 128);
    for (int p = 0; p < kv_len; ++p) {
        const uint8_t* row = raw.data() + static_cast<size_t>(p) * kFp8IdxRowBytes;
        float sc = 0.0f;
        std::memcpy(&sc, row + 128, 4);
        for (int d = 0; d < 128; ++d) {
            out[static_cast<size_t>(p) * 128 + d] = host_e4m3_to_f32(row[d]) * sc;
        }
    }
    return out;
}

// NemoChonk-Flash at TP=1: 32 heads, served as two groups of 16. Checks every head on its own (a swapped
// or repeated group must not pass), that neither the output nor the split scratch is overrun, and that the
// expected path ran: the generic kernel is right for 32 heads too, so parity alone would hide a fallback.
bool test_mqa_32_heads(uint64_t& rng) {
    const int heads = 32, head_dim = 256, kv_len = 2500, top_k = 2048;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    constexpr size_t kGuard = 4096;
    constexpr float kCanary = 12345.0f;

    std::vector<float> h_k(static_cast<size_t>(kv_len) * head_dim), h_v(h_k.size());
    for (auto& x : h_k) x = rand_f32(rng, -0.5f, 0.5f);
    for (auto& x : h_v) x = rand_f32(rng, -0.5f, 0.5f);
    DevBuf<float> d_k, d_v, d_split;
    DevBuf<uint16_t> d_kc16, d_vc16;
    DevBuf<uint8_t> d_kvc8;
    CHECK(d_k.upload(h_k) && d_v.upload(h_v));
    CHECK(d_kc16.alloc(h_k.size()) && d_vc16.alloc(h_v.size()) &&
          d_kvc8.alloc(static_cast<size_t>(kv_len) * kFp8KvRowBytes));
    CHECK(launch_kv_cache_append_fp16(d_k.ptr, d_v.ptr, d_kc16.ptr, d_vc16.ptr, 0, kv_len, head_dim, nullptr));
    CHECK(launch_kv_cache_append_fp8(d_k.ptr, d_v.ptr, d_kvc8.ptr, 0, kv_len, head_dim, nullptr));
    HIP_OK(hipDeviceSynchronize());
    std::vector<uint8_t> raw_kv8;
    CHECK(d_kvc8.download(raw_kv8));
    const auto k8_deq = cpu_dequant_kv_fp8(raw_kv8, kv_len, false);
    const auto v8_deq = cpu_dequant_kv_fp8(raw_kv8, kv_len, true);

    const size_t split_elems = MqaSplitScratch::Elems();
    const std::vector<float> h_split(split_elems + kGuard, kCanary);
    CHECK(d_split.upload(h_split));
    MqaSplitScratch split_sc{d_split.ptr};

    enum class Path { Generic, Split, Wmma };
    static constexpr const char* kPathName[] = {"generic", "split", "wmma"};
    struct Case {
        Path path;
        int pos0;
        int nt;
        bool sparse;
    };
    const Case cases[] = {
        {Path::Split, kv_len - 1, 1, true},
        {Path::Split, kv_len - 2, 2, true},
        {Path::Split, kv_len - 4, 4, true},
        {Path::Split, kv_len - 8, 8, true},
        {Path::Wmma, kv_len - 9, 9, true},
        {Path::Wmma, kv_len - 40, 40, true},
        {Path::Split, 700, 1, false},
        {Path::Split, 1500, 8, false},
        {Path::Wmma, 0, 24, false},
        {Path::Wmma, 300, 16, false},
        {Path::Wmma, 2100, 4, false},
        {Path::Split, 60, 3, false},
        {Path::Split, 3, 5, false},
    };
    for (const Case& c : cases) {
        const size_t row = static_cast<size_t>(heads) * head_dim;
        std::vector<float> h_q(static_cast<size_t>(c.nt) * row);
        // Wide queries: the scores spread, so that the heads differ clearly from each other.
        for (auto& x : h_q) x = rand_f32(rng, -8.0f, 8.0f);
        std::vector<int32_t> h_idx(static_cast<size_t>(c.nt) * top_k);
        for (int t = 0; t < c.nt; ++t) {
            for (int k = 0; k < top_k; ++k) {
                h_idx[static_cast<size_t>(t) * top_k + k] = (k * 7 + t * 13) % (c.pos0 + t + 1);
            }
            // A whole empty chunk, single holes and a position that is not causal yet.
            for (int k = 128; k < 256; ++k) h_idx[static_cast<size_t>(t) * top_k + k] = -1;
            h_idx[static_cast<size_t>(t) * top_k + 5] = -1;
            h_idx[static_cast<size_t>(t) * top_k + 6] = c.pos0 + t + 1;
        }
        DevBuf<float> d_q;
        DevBuf<int32_t> d_idx;
        CHECK(d_q.upload(h_q) && d_idx.upload(h_idx));
        const std::vector<int32_t>* idx = c.sparse ? &h_idx : nullptr;
        const int32_t* idx_ptr = c.sparse ? d_idx.ptr : nullptr;

        for (bool fp8 : {false, true}) {
            const auto ref = cpu_mqa_f32(h_q, fp8 ? k8_deq : h_k, fp8 ? v8_deq : h_v, idx, c.pos0, c.nt,
                                         heads, head_dim, top_k, scale);
            std::vector<float> got_generic;
            for (bool fast : {false, true}) {
                const Path path = fast ? c.path : Path::Generic;
                HIP_OK(hipMemcpy(d_split.ptr, h_split.data(), h_split.size() * sizeof(float),
                                 hipMemcpyHostToDevice));
                DevBuf<float> d_out;
                CHECK(d_out.upload(std::vector<float>(h_q.size() + kGuard, kCanary)));
                CHECK(fp8 ? launch_mqa_attention_fp8(d_q.ptr, d_kvc8.ptr, idx_ptr, d_out.ptr, c.pos0, c.nt,
                                                     heads, head_dim, top_k, scale, nullptr, &split_sc, fast)
                          : launch_mqa_attention(d_q.ptr, d_kc16.ptr, d_vc16.ptr, idx_ptr, d_out.ptr, c.pos0,
                                                 c.nt, heads, head_dim, top_k, scale, nullptr, false,
                                                 &split_sc, fast));
                HIP_OK(hipDeviceSynchronize());
                std::vector<float> got;
                CHECK(d_out.download(got));
                for (size_t i = h_q.size(); i < got.size(); ++i) CHECK(got[i] == kCanary);
                double worst = 0.0;  // largest relative L2 error of a head
                for (size_t r = 0; r < static_cast<size_t>(c.nt) * heads; ++r) {
                    double err2 = 0.0, ref2 = 0.0;
                    for (size_t i = r * head_dim; i < (r + 1) * head_dim; ++i) {
                        CHECK(std::isfinite(got[i]));
                        const double d = static_cast<double>(got[i]) - ref[i];
                        err2 += d * d;
                        ref2 += static_cast<double>(ref[i]) * ref[i];
                    }
                    CHECK(ref2 > 0.0);
                    worst = std::max(worst, std::sqrt(err2 / ref2));
                }
                std::printf("  mqa_h32_%s (%s, pos0=%d, N=%d, %s): worst head rel_err=%.3e\n",
                            fp8 ? "fp8" : "fp16", kPathName[static_cast<int>(path)], c.pos0, c.nt,
                            c.sparse ? "sparse" : "dense", worst);
                CHECK(worst < 1e-2);

                // Only the split path writes the scratch; WMMA rounds differently from the generic kernel.
                std::vector<float> scratch;
                CHECK(d_split.download(scratch));
                for (size_t i = split_elems; i < scratch.size(); ++i) CHECK(scratch[i] == kCanary);
                CHECK((scratch != h_split) == (path == Path::Split));
                if (!fast) got_generic = got;
                else CHECK((got != got_generic) == (path != Path::Generic));
            }
        }
    }
    return true;
}

// A row of the decode attention must have the same bits alone and in a group of rows, or the MTP
// drafts verified with a token would change the text.
bool test_mqa_rows_same_bits(uint64_t& rng) {
    const int head_dim = 256, kv_len = 2500, top_k = 2048, nt = MqaSplitScratch::kMaxTokens;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> h_k(static_cast<size_t>(kv_len) * head_dim), h_v(h_k.size());
    for (auto& x : h_k) x = rand_f32(rng, -0.5f, 0.5f);
    for (auto& x : h_v) x = rand_f32(rng, -0.5f, 0.5f);
    DevBuf<float> d_k, d_v, d_split;
    DevBuf<uint16_t> d_kc16, d_vc16;
    DevBuf<uint8_t> d_kvc8;
    CHECK(d_k.upload(h_k) && d_v.upload(h_v) && d_split.alloc(MqaSplitScratch::Elems()));
    CHECK(d_kc16.alloc(h_k.size()) && d_vc16.alloc(h_v.size()) &&
          d_kvc8.alloc(static_cast<size_t>(kv_len) * kFp8KvRowBytes));
    CHECK(launch_kv_cache_append_fp16(d_k.ptr, d_v.ptr, d_kc16.ptr, d_vc16.ptr, 0, kv_len, head_dim, nullptr));
    CHECK(launch_kv_cache_append_fp8(d_k.ptr, d_v.ptr, d_kvc8.ptr, 0, kv_len, head_dim, nullptr));
    MqaSplitScratch split_sc{d_split.ptr};

    for (int heads : {8, 16, 32}) {
        const size_t row = static_cast<size_t>(heads) * head_dim;
        std::vector<float> h_q(static_cast<size_t>(nt) * row);
        for (auto& x : h_q) x = rand_f32(rng, -8.0f, 8.0f);
        DevBuf<float> d_q;
        CHECK(d_q.upload(h_q));
        for (int pos0 : {0, 60, 252, 1000, kv_len - nt}) {
            const bool sparse = pos0 >= top_k;
            std::vector<int32_t> h_idx(static_cast<size_t>(nt) * top_k);
            for (int t = 0; t < nt; ++t) {
                for (int k = 0; k < top_k; ++k) {
                    h_idx[static_cast<size_t>(t) * top_k + k] = (k * 7 + t * 13) % (pos0 + t + 1);
                }
            }
            DevBuf<int32_t> d_idx;
            CHECK(d_idx.upload(h_idx));
            for (bool fp8 : {false, true}) {
                auto run = [&](int t0, int n, std::vector<float>& got) {
                    DevBuf<float> d_out;
                    const float* q = d_q.ptr + static_cast<size_t>(t0) * row;
                    const int32_t* idx = sparse ? d_idx.ptr + static_cast<size_t>(t0) * top_k : nullptr;
                    return d_out.alloc(static_cast<size_t>(n) * row) &&
                           (fp8 ? launch_mqa_attention_fp8(q, d_kvc8.ptr, idx, d_out.ptr, pos0 + t0, n, heads,
                                                           head_dim, top_k, scale, nullptr, &split_sc, true)
                                : launch_mqa_attention(q, d_kc16.ptr, d_vc16.ptr, idx, d_out.ptr, pos0 + t0, n,
                                                       heads, head_dim, top_k, scale, nullptr, false, &split_sc,
                                                       true)) &&
                           hipDeviceSynchronize() == hipSuccess && d_out.download(got);
                };
                std::vector<float> all, some;
                CHECK(run(0, nt, all));
                for (int n : {1, 2, 3, 4, 5}) {
                    for (int t0 : {0, nt - n}) {
                        CHECK(run(t0, n, some));
                        CHECK(std::memcmp(some.data(), all.data() + static_cast<size_t>(t0) * row,
                                          some.size() * sizeof(float)) == 0);
                    }
                }
            }
        }
        std::printf("  mqa_split rows alone and in a group (heads=%d): same bits\n", heads);
    }
    return true;
}

// --bench-mqa: time per dispatch of the sparse prefill attention and per call of the decode attention,
// 16 against 32 heads (top-k 2048, FP8 cache). N doubles; the run stops before a dispatch above about 250 ms.
bool bench_mqa_heads() {
    uint64_t rng = 0x5EED5EED12345678ull;
    const int head_dim = 256, kv_len = 16384, top_k = 2048, max_n = 8192;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> h_k(static_cast<size_t>(kv_len) * head_dim), h_q(static_cast<size_t>(max_n) * 32 * head_dim);
    for (auto& x : h_k) x = rand_f32(rng, -0.5f, 0.5f);
    for (auto& x : h_q) x = rand_f32(rng, -8.0f, 8.0f);
    std::vector<int32_t> h_idx(static_cast<size_t>(max_n) * top_k);
    for (int t = 0; t < max_n; ++t) {
        for (int k = 0; k < top_k; ++k) h_idx[static_cast<size_t>(t) * top_k + k] = (k * 3 + t * 13) % (kv_len - max_n);
    }
    DevBuf<float> d_k, d_q, d_out, d_split;
    DevBuf<uint8_t> d_kv;
    DevBuf<int32_t> d_idx;
    CHECK(d_k.upload(h_k) && d_q.upload(h_q) && d_idx.upload(h_idx) && d_out.alloc(h_q.size()) &&
          d_split.alloc(MqaSplitScratch::Elems()) && d_kv.alloc(static_cast<size_t>(kv_len) * kFp8KvRowBytes));
    CHECK(launch_kv_cache_append_fp8(d_k.ptr, d_k.ptr, d_kv.ptr, 0, kv_len, head_dim, nullptr));
    HIP_OK(hipDeviceSynchronize());
    MqaSplitScratch split_sc{d_split.ptr};
    auto run_ms = [&](int heads, int n, bool fast, int reps, double& ms) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) {
            CHECK(launch_mqa_attention_fp8(d_q.ptr, d_kv.ptr, d_idx.ptr, d_out.ptr, kv_len - max_n, n, heads,
                                           head_dim, top_k, scale, nullptr, &split_sc, fast));
        }
        HIP_OK(hipDeviceSynchronize());
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
        return true;
    };
    double ms = 0.0;
    for (int n : {1, 2, 4, 8}) {
        for (int heads : {16, 32}) {
            CHECK(run_ms(heads, n, true, 20, ms) && run_ms(heads, n, true, 200, ms));
            std::printf("  decode  heads=%d N=%d: split %.3f ms", heads, n, ms);
            CHECK(run_ms(heads, n, false, 20, ms) && run_ms(heads, n, false, 200, ms));
            std::printf(", generic %.3f ms\n", ms);
        }
    }
    for (int heads : {16, 32}) {
        for (int n = 16; n <= max_n; n *= 2) {
            CHECK(run_ms(heads, n, true, 1, ms) && run_ms(heads, n, true, 3, ms));
            const double per_dispatch = ms / (heads / 16);
            std::printf("  prefill heads=%d N=%d: %.2f ms, %.2f ms per dispatch\n", heads, n, ms, per_dispatch);
            std::fflush(stdout);
            if (n < max_n && per_dispatch * 2.0 > 250.0) {
                std::printf("  prefill heads=%d: stopped, N=%d could exceed 250 ms per dispatch\n", heads, n * 2);
                break;
            }
        }
    }
    return true;
}

// Scores of one indexer row over keys [0, valid) of [valid, dim], in double precision. The WMMA
// kernels take the query as FP16.
std::vector<float> cpu_indexer_row(const float* q, const float* w, const std::vector<float>& keys, int valid,
                                   int heads, int dim, bool q_fp16) {
    std::vector<double> qd(static_cast<size_t>(heads) * dim);
    for (size_t i = 0; i < qd.size(); ++i) qd[i] = q_fp16 ? f16_bits_to_f32(f32_to_f16_bits(q[i])) : q[i];
    const double scale = 1.0 / std::sqrt(static_cast<double>(heads * dim));
    std::vector<float> out(valid);
    for (int j = 0; j < valid; ++j) {
        double total = 0.0;
        for (int h = 0; h < heads; ++h) {
            double dot = 0.0;
            for (int d = 0; d < dim; ++d) {
                dot += qd[static_cast<size_t>(h) * dim + d] * keys[static_cast<size_t>(j) * dim + d];
            }
            if (dot > 0.0) total += dot * (w[h] * scale);
        }
        out[j] = static_cast<float>(total);
    }
    return out;
}

bool test_mqa_and_indexer() {
    uint64_t rng = 0xCAFEBABE01234567ull;
    const int n_heads = 16;
    const int head_dim = 256;
    const int idx_heads = 4;
    const int idx_dim = 128;
    const float mqa_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    DevBuf<float> d_split_buf;
    CHECK(d_split_buf.alloc(MqaSplitScratch::Elems()));
    MqaSplitScratch split_sc{d_split_buf.ptr};

    // Part A: Dense causal (kv_len=32, N=16 prefill + N=1 decode) for FP16 & FP8
    {
        const int kv_len = 32;
        std::vector<float> h_k(kv_len * head_dim), h_v(kv_len * head_dim);
        for (auto& x : h_k) x = rand_f32(rng, -1.0f, 1.0f);
        for (auto& x : h_v) x = rand_f32(rng, -1.0f, 1.0f);

        DevBuf<float> d_k, d_v;
        DevBuf<uint16_t> d_kc16, d_vc16;
        DevBuf<uint8_t> d_kvc8;
        CHECK(d_k.upload(h_k) && d_v.upload(h_v));
        CHECK(d_kc16.alloc(kv_len * head_dim) && d_vc16.alloc(kv_len * head_dim));
        CHECK(d_kvc8.alloc(static_cast<size_t>(kv_len) * kFp8KvRowBytes));
        CHECK(launch_kv_cache_append_fp16(d_k.ptr, d_v.ptr, d_kc16.ptr, d_vc16.ptr, 0, kv_len, head_dim, nullptr));
        CHECK(launch_kv_cache_append_fp8(d_k.ptr, d_v.ptr, d_kvc8.ptr, 0, kv_len, head_dim, nullptr));
        HIP_OK(hipDeviceSynchronize());

        std::vector<uint8_t> raw_kv8;
        CHECK(d_kvc8.download(raw_kv8));
        auto k8_deq = cpu_dequant_kv_fp8(raw_kv8, kv_len, false);
        auto v8_deq = cpu_dequant_kv_fp8(raw_kv8, kv_len, true);

        const int cases[2][2] = {{16, 16}, {31, 1}};  // {pos0, n_tokens}
        for (const auto& cs : cases) {
            const int pos0 = cs[0], nt = cs[1];
            std::vector<float> h_q(nt * n_heads * head_dim);
            for (auto& x : h_q) x = rand_f32(rng, -1.0f, 1.0f);
            DevBuf<float> d_q, d_out;
            CHECK(d_q.upload(h_q) && d_out.alloc(h_q.size()));

            auto ref16 = cpu_mqa_f32(h_q, h_k, h_v, nullptr, pos0, nt, n_heads, head_dim, 0, mqa_scale);
            auto ref8 = cpu_mqa_f32(h_q, k8_deq, v8_deq, nullptr, pos0, nt, n_heads, head_dim, 0, mqa_scale);

            CHECK(launch_mqa_attention(d_q.ptr, d_kc16.ptr, d_vc16.ptr, nullptr, d_out.ptr,
                                       pos0, nt, n_heads, head_dim, 0, mqa_scale, nullptr, false, &split_sc, true));
            HIP_OK(hipDeviceSynchronize());
            std::vector<float> got;
            CHECK(d_out.download(got));
            Metrics m16 = compare_vec(got, ref16);
            std::printf("  mqa_dense_fp16 (pos0=%d, N=%d): max_abs=%.3e cos=%.8f\n", pos0, nt, m16.max_abs, m16.cos);
            CHECK(m16.finite && m16.cos > 0.9995);

            CHECK(launch_mqa_attention_fp8(d_q.ptr, d_kvc8.ptr, nullptr, d_out.ptr,
                                           pos0, nt, n_heads, head_dim, 0, mqa_scale, nullptr, &split_sc, true));
            HIP_OK(hipDeviceSynchronize());
            CHECK(d_out.download(got));
            Metrics m8 = compare_vec(got, ref8);
            Metrics m8_vs_f32 = compare_vec(got, ref16);
            std::printf("  mqa_dense_fp8  (pos0=%d, N=%d): vs_deq=%.8f (max=%.3e) vs_f32=%.8f\n",
                        pos0, nt, m8.cos, m8.max_abs, m8_vs_f32.cos);
            CHECK(m8.finite && m8.cos > 0.9995);
        }
    }

    // Part B: Sparse Top-K (kv_len=2500 > 2048, top_k=2048, N=1, N=4 & N=16 sparse WMMA, tiled=false/true)
    {
        const int kv_len = 2500;
        const int top_k = 2048;
        std::vector<float> h_k(static_cast<size_t>(kv_len) * head_dim);
        std::vector<float> h_v(static_cast<size_t>(kv_len) * head_dim);
        std::vector<float> h_ik(static_cast<size_t>(kv_len) * idx_dim);
        for (auto& x : h_k) x = rand_f32(rng, -0.5f, 0.5f);
        for (auto& x : h_v) x = rand_f32(rng, -0.5f, 0.5f);
        for (auto& x : h_ik) x = rand_f32(rng, -0.8f, 0.8f);

        DevBuf<float> d_k, d_v, d_ik;
        DevBuf<uint8_t> d_kvc8, d_ikc8;
        CHECK(d_k.upload(h_k) && d_v.upload(h_v) && d_ik.upload(h_ik));
        CHECK(d_kvc8.alloc(static_cast<size_t>(kv_len) * kFp8KvRowBytes));
        CHECK(d_ikc8.alloc(static_cast<size_t>(kv_len) * kFp8IdxRowBytes));
        CHECK(launch_kv_cache_append_fp8(d_k.ptr, d_v.ptr, d_kvc8.ptr, 0, kv_len, head_dim, nullptr));
        CHECK(launch_idx_cache_append_fp8(d_ik.ptr, d_ikc8.ptr, 0, kv_len, idx_dim, nullptr));
        HIP_OK(hipDeviceSynchronize());

        std::vector<uint8_t> raw_kv8, raw_ik8;
        CHECK(d_kvc8.download(raw_kv8) && d_ikc8.download(raw_ik8));
        auto k8_deq = cpu_dequant_kv_fp8(raw_kv8, kv_len, false);
        auto v8_deq = cpu_dequant_kv_fp8(raw_kv8, kv_len, true);
        auto ik8_deq = cpu_dequant_idx_fp8(raw_ik8, kv_len);

        for (int nt : {1, 4, 16}) {
            const int pos0 = kv_len - nt;
            std::vector<float> h_q(static_cast<size_t>(nt) * n_heads * head_dim);
            std::vector<float> h_iq(static_cast<size_t>(nt) * idx_heads * idx_dim);
            std::vector<float> h_iw(static_cast<size_t>(nt) * idx_heads);
            for (auto& x : h_q) x = rand_f32(rng, -0.8f, 0.8f);
            for (auto& x : h_iq) x = rand_f32(rng, -0.8f, 0.8f);
            for (auto& x : h_iw) x = rand_f32(rng, 0.2f, 1.5f);

            DevBuf<float> d_q, d_iq, d_iw, d_scores, d_out;
            DevBuf<int32_t> d_idx;
            CHECK(d_q.upload(h_q) && d_iq.upload(h_iq) && d_iw.upload(h_iw));
            CHECK(d_scores.alloc(static_cast<size_t>(nt) * kv_len));
            CHECK(d_idx.alloc(static_cast<size_t>(nt) * top_k));
            CHECK(d_out.alloc(h_q.size()));

            // Verify indexer scores for tiled=false and tiled=true against dequantized CPU ref.
            std::vector<int32_t> selected_ids;
            for (bool tiled : {false, true}) {
                CHECK(launch_indexer_scores_fp8(d_iq.ptr, d_iw.ptr, d_ikc8.ptr, d_scores.ptr,
                                                pos0, nt, idx_heads, idx_dim, kv_len, nullptr, tiled));
                CHECK(launch_indexer_select(d_scores.ptr, d_idx.ptr, pos0, nt, top_k, kv_len, nullptr));
                HIP_OK(hipDeviceSynchronize());

                std::vector<float> got_scores;
                CHECK(d_scores.download(got_scores) && d_idx.download(selected_ids));
                double max_sc_diff = 0.0;
                for (int t = 0; t < nt; ++t) {
                    const std::vector<float> ref =
                        cpu_indexer_row(&h_iq[static_cast<size_t>(t) * idx_heads * idx_dim],
                                        &h_iw[static_cast<size_t>(t) * idx_heads], ik8_deq, pos0 + t + 1,
                                        idx_heads, idx_dim, tiled);
                    for (int j = 0; j < kv_len; ++j) {
                        const float g = got_scores[static_cast<size_t>(t) * kv_len + j];
                        if (j > pos0 + t) {
                            CHECK(g == -FLT_MAX);
                        } else {
                            CHECK(std::isfinite(g));
                            max_sc_diff = std::max(max_sc_diff, std::fabs(static_cast<double>(g) - ref[j]));
                        }
                    }
                    // Verify selected top_k indices are valid, unique, and >= cutoff score.
                    std::vector<uint8_t> seen(kv_len, 0);
                    float min_sel = FLT_MAX;
                    for (int k = 0; k < top_k; ++k) {
                        const int id = selected_ids[static_cast<size_t>(t) * top_k + k];
                        CHECK(id >= 0 && id <= pos0 + t && !seen[id]);
                        seen[id] = 1;
                        min_sel = std::min(min_sel, got_scores[static_cast<size_t>(t) * kv_len + id]);
                    }
                    for (int j = 0; j <= pos0 + t; ++j) {
                        if (!seen[j]) {
                            CHECK(got_scores[static_cast<size_t>(t) * kv_len + j] <= min_sel + 1e-6f);
                        }
                    }
                }
                std::printf("  indexer_fp8 (kv=%d, N=%d, tiled=%d): score_max_abs=%.3e topk_ok\n",
                            kv_len, nt, static_cast<int>(tiled), max_sc_diff);
                CHECK(max_sc_diff < 1e-5);
            }

            // Sparse MQA FP8 (both Split-KV/WMMA path and fallback kernel)
            auto ref_sp = cpu_mqa_f32(h_q, k8_deq, v8_deq, &selected_ids, pos0, nt, n_heads, head_dim, top_k, mqa_scale);
            for (bool wmma : {false, true}) {
                CHECK(launch_mqa_attention_fp8(d_q.ptr, d_kvc8.ptr, d_idx.ptr, d_out.ptr,
                                               pos0, nt, n_heads, head_dim, top_k, mqa_scale,
                                               nullptr, &split_sc, wmma));
                HIP_OK(hipDeviceSynchronize());
                std::vector<float> got_sp;
                CHECK(d_out.download(got_sp));
                const Metrics msp = compare_vec(got_sp, ref_sp);
                std::printf("  mqa_sparse_fp8 (kv=%d, topk=%d, N=%d, wmma=%d): max_abs=%.3e cos=%.8f\n",
                            kv_len, top_k, nt, static_cast<int>(wmma), msp.max_abs, msp.cos);
                CHECK(msp.finite && msp.cos > 0.9995);
            }
        }
    }

    // Part C: selection against a CPU reference, order included: the positions above the top_k-th
    // score, then the ones equal to it, both in index order; -1 behind rows that take everything.
    {
        auto ordered = [](float f) {
            uint32_t u;
            std::memcpy(&u, &f, 4);
            return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
        };
        struct Case { int pos0, nt, top_k; };
        const Case cases[] = {{0, 4, 2048},    {2044, 8, 2048},  {2047, 1, 2048},   {2048, 1, 2048},
                              {2049, 3, 2048}, {6000, 40, 2048}, {8255, 1, 2048},   {8252, 4, 2048},
                              {20480, 2, 2048}, {48000, 3, 2048}, {131070, 2, 2048}, {5000, 2, 1},
                              {5000, 2, 4999}};
        for (const Case& c : cases) {
            const int kv_len = c.pos0 + c.nt + 5;  // positions behind the row must not be selected
            for (int mode = 0; mode < 6; ++mode) {
                std::vector<float> h_scores(static_cast<size_t>(c.nt) * kv_len, FLT_MAX);
                std::vector<int32_t> want;
                for (int t = 0; t < c.nt; ++t) {
                    const int valid = c.pos0 + t + 1;
                    float* row = &h_scores[static_cast<size_t>(t) * kv_len];
                    for (int j = 0; j < valid; ++j) {
                        const float r = rand_f32(rng, -5.0f, 5.0f);
                        row[j] = mode == 0   ? r
                                 : mode == 1 ? std::floor(r * 4.0f) / 4.0f  // many ties
                                 : mode == 2 ? (r > 4.8f ? r : 0.0f)        // almost all zero
                                 : mode == 3 ? -std::fabs(r)
                                             : (r > 0.0f ? 0.0f : -0.0f);
                        if (mode == 5) {  // any bits: infinities, NaN, denormals
                            const uint32_t u = static_cast<uint32_t>(rand_f32(rng, 0.0f, 65535.0f)) << 16 |
                                               static_cast<uint32_t>(rand_f32(rng, 0.0f, 65535.0f));
                            std::memcpy(&row[j], &u, 4);
                        }
                    }
                    if (valid <= c.top_k) {
                        for (int k = 0; k < c.top_k; ++k) want.push_back(k < valid ? k : -1);
                        continue;
                    }
                    std::vector<uint32_t> keys(valid);
                    for (int j = 0; j < valid; ++j) keys[j] = ordered(row[j]);
                    std::vector<uint32_t> sorted = keys;
                    std::nth_element(sorted.begin(), sorted.begin() + (c.top_k - 1), sorted.end(),
                                     std::greater<uint32_t>());
                    const uint32_t threshold = sorted[c.top_k - 1];
                    const size_t end = want.size() + static_cast<size_t>(c.top_k);
                    for (int j = 0; j < valid; ++j) {
                        if (keys[j] > threshold) want.push_back(j);
                    }
                    for (int j = 0; j < valid && want.size() < end; ++j) {
                        if (keys[j] == threshold) want.push_back(j);
                    }
                }
                constexpr int32_t kCanary = 0x5A5A5A5A;  // nothing may be written behind the last row
                want.insert(want.end(), 256, kCanary);
                DevBuf<float> d_scores;
                DevBuf<int32_t> d_idx;
                CHECK(d_scores.upload(h_scores) && d_idx.upload(std::vector<int32_t>(want.size(), kCanary)));
                CHECK(launch_indexer_select(d_scores.ptr, d_idx.ptr, c.pos0, c.nt, c.top_k, kv_len, nullptr));
                HIP_OK(hipDeviceSynchronize());
                std::vector<int32_t> got;
                CHECK(d_idx.download(got));
                CHECK(got == want);
            }
            std::printf("  indexer_select (pos0=%d, N=%d, topk=%d): exact order ok\n", c.pos0, c.nt, c.top_k);
        }
    }

    // Part C2: an FP8 indexer row has the same score bits whether it is scored alone, with a few
    // others or in a prompt batch, for every length of the key cache modulo a tile of 16 and for one
    // and several tiles per wave.
    for (int heads : {4, 8}) {
        const int nt = 37;
        double max_diff = 0.0;
        for (int kv_len : {53, 2064, 24117}) {
            const int pos0 = kv_len - nt;
            std::vector<float> h_ik(static_cast<size_t>(kv_len) * idx_dim);
            std::vector<float> h_iq(static_cast<size_t>(nt) * heads * idx_dim), h_iw(static_cast<size_t>(nt) * heads);
            for (auto& x : h_ik) x = rand_f32(rng, -0.8f, 0.8f);
            for (auto& x : h_iq) x = rand_f32(rng, -0.8f, 0.8f);
            for (auto& x : h_iw) x = rand_f32(rng, -0.2f, 1.5f);
            DevBuf<float> d_ik, d_iq, d_iw, d_all, d_few;
            DevBuf<uint8_t> d_ikc8;
            CHECK(d_ik.upload(h_ik) && d_iq.upload(h_iq) && d_iw.upload(h_iw) &&
                  d_ikc8.alloc(static_cast<size_t>(kv_len) * kFp8IdxRowBytes) &&
                  d_all.alloc(static_cast<size_t>(nt) * kv_len) && d_few.alloc(static_cast<size_t>(nt) * kv_len));
            CHECK(launch_idx_cache_append_fp8(d_ik.ptr, d_ikc8.ptr, 0, kv_len, idx_dim, nullptr));
            CHECK(launch_indexer_scores_fp8(d_iq.ptr, d_iw.ptr, d_ikc8.ptr, d_all.ptr, pos0, nt, heads, idx_dim,
                                            kv_len, nullptr, true));
            HIP_OK(hipDeviceSynchronize());
            std::vector<float> all;
            std::vector<uint8_t> raw;
            CHECK(d_all.download(all) && d_ikc8.download(raw));
            const std::vector<float> keys = cpu_dequant_idx_fp8(raw, kv_len);
            for (int t : {0, 17, nt - 1}) {
                const std::vector<float> ref =
                    cpu_indexer_row(&h_iq[static_cast<size_t>(t) * heads * idx_dim],
                                    &h_iw[static_cast<size_t>(t) * heads], keys, pos0 + t + 1, heads, idx_dim, true);
                for (int j = 0; j <= pos0 + t; ++j) {
                    max_diff = std::max(max_diff, std::fabs(static_cast<double>(
                                                      all[static_cast<size_t>(t) * kv_len + j]) - ref[j]));
                }
            }
            constexpr float kCanary = 12345.0f;
            const std::vector<float> blank(d_few.count, kCanary);
            for (int n : {1, 2, 3, 4, 5, 16}) {
                for (int t0 : {0, 11, nt - n}) {
                    const int stride = pos0 + t0 + n;
                    CHECK(d_few.upload(blank));
                    CHECK(launch_indexer_scores_fp8(d_iq.ptr + static_cast<size_t>(t0) * heads * idx_dim,
                                                    d_iw.ptr + static_cast<size_t>(t0) * heads, d_ikc8.ptr,
                                                    d_few.ptr, pos0 + t0, n, heads, idx_dim, stride, nullptr, true));
                    HIP_OK(hipDeviceSynchronize());
                    std::vector<float> few;
                    CHECK(d_few.download(few));
                    for (int t = 0; t < n; ++t) {
                        CHECK(std::memcmp(&few[static_cast<size_t>(t) * stride],
                                          &all[static_cast<size_t>(t0 + t) * kv_len],
                                          static_cast<size_t>(stride) * sizeof(float)) == 0);
                    }
                    for (size_t i = static_cast<size_t>(n) * stride; i < few.size(); ++i) CHECK(few[i] == kCanary);
                }
            }
        }
        std::printf("  indexer_fp8 rows alone and in a batch (heads=%d): same bits, vs CPU %.3e\n", heads, max_diff);
        CHECK(max_diff < 1e-5);
    }

    // Part D: TP=2 MQA n_heads=8 fastpaths (WMMA f16/fp8 prefill + split-KV f16/fp8 decode)
    {
        const int h8 = 8;
        const int kv_len = 2500;
        const int top_k = 2048;
        std::vector<float> h_k(static_cast<size_t>(kv_len) * head_dim);
        std::vector<float> h_v(static_cast<size_t>(kv_len) * head_dim);
        for (auto& x : h_k) x = rand_f32(rng, -0.5f, 0.5f);
        for (auto& x : h_v) x = rand_f32(rng, -0.5f, 0.5f);

        DevBuf<float> d_k, d_v;
        DevBuf<uint16_t> d_kc16, d_vc16;
        DevBuf<uint8_t> d_kvc8;
        CHECK(d_k.upload(h_k) && d_v.upload(h_v));
        CHECK(d_kc16.alloc(static_cast<size_t>(kv_len) * head_dim) &&
              d_vc16.alloc(static_cast<size_t>(kv_len) * head_dim));
        CHECK(d_kvc8.alloc(static_cast<size_t>(kv_len) * kFp8KvRowBytes));
        CHECK(launch_kv_cache_append_fp16(d_k.ptr, d_v.ptr, d_kc16.ptr, d_vc16.ptr, 0, kv_len, head_dim, nullptr));
        CHECK(launch_kv_cache_append_fp8(d_k.ptr, d_v.ptr, d_kvc8.ptr, 0, kv_len, head_dim, nullptr));
        HIP_OK(hipDeviceSynchronize());

        std::vector<uint8_t> raw_kv8;
        CHECK(d_kvc8.download(raw_kv8));
        auto k8_deq = cpu_dequant_kv_fp8(raw_kv8, kv_len, false);
        auto v8_deq = cpu_dequant_kv_fp8(raw_kv8, kv_len, true);

        for (int nt : {1, 4, 16}) {
            const int pos0 = kv_len - nt;
            std::vector<float> h_q(static_cast<size_t>(nt) * h8 * head_dim);
            for (auto& x : h_q) x = rand_f32(rng, -0.8f, 0.8f);
            std::vector<int32_t> h_idx(static_cast<size_t>(nt) * top_k);
            for (int t = 0; t < nt; ++t) {
                for (int k = 0; k < top_k; ++k) {
                    h_idx[static_cast<size_t>(t) * top_k + k] = (k * 7 + t * 13) % (pos0 + t + 1);
                }
            }
            DevBuf<float> d_q, d_out;
            DevBuf<int32_t> d_idx;
            CHECK(d_q.upload(h_q) && d_idx.upload(h_idx) && d_out.alloc(h_q.size()));

            auto ref16 = cpu_mqa_f32(h_q, h_k, h_v, &h_idx, pos0, nt, h8, head_dim, top_k, mqa_scale);
            auto ref8 = cpu_mqa_f32(h_q, k8_deq, v8_deq, &h_idx, pos0, nt, h8, head_dim, top_k, mqa_scale);

            CHECK(launch_mqa_attention(d_q.ptr, d_kc16.ptr, d_vc16.ptr, d_idx.ptr, d_out.ptr,
                                       pos0, nt, h8, head_dim, top_k, mqa_scale,
                                       nullptr, false, &split_sc, true));
            HIP_OK(hipDeviceSynchronize());
            std::vector<float> got16;
            CHECK(d_out.download(got16));
            const Metrics m16 = compare_vec(got16, ref16);
            std::printf("  mqa_tp2_h8_fp16 (kv=%d, topk=%d, N=%d): max_abs=%.3e cos=%.8f\n",
                        kv_len, top_k, nt, m16.max_abs, m16.cos);
            CHECK(m16.finite && m16.cos > 0.9995);

            CHECK(launch_mqa_attention_fp8(d_q.ptr, d_kvc8.ptr, d_idx.ptr, d_out.ptr,
                                           pos0, nt, h8, head_dim, top_k, mqa_scale,
                                           nullptr, &split_sc, true));
            HIP_OK(hipDeviceSynchronize());
            std::vector<float> got8;
            CHECK(d_out.download(got8));
            const Metrics m8 = compare_vec(got8, ref8);
            std::printf("  mqa_tp2_h8_fp8  (kv=%d, topk=%d, N=%d): max_abs=%.3e cos=%.8f\n",
                        kv_len, top_k, nt, m8.max_abs, m8.cos);
            CHECK(m8.finite && m8.cos > 0.9995);
        }
    }

    return test_mqa_32_heads(rng) && test_mqa_rows_same_bits(rng);
}

// ---------------- 6. Review Regression Stress Tests ----------------
bool test_review_regressions() {
    uint64_t rng = 0xDEADBEEFCAFE1234ull;

    // (1) layernorm d=128, 32 tokens, 20 iterations (guards WAR race on wave scratch)
    {
        const int n_tokens = 32;
        const int d = 128;
        const float eps = 1e-5f;
        std::vector<float> h_x(static_cast<size_t>(n_tokens) * d);
        std::vector<float> h_w(d), h_b(d);
        for (auto& v : h_x) v = rand_f32(rng, -2.0f, 2.0f);
        for (auto& v : h_w) v = rand_f32(rng, 0.5f, 1.5f);
        for (auto& v : h_b) v = rand_f32(rng, -0.3f, 0.3f);

        std::vector<float> ref_ln(h_x.size());
        for (int t = 0; t < n_tokens; ++t) {
            double mean = 0.0;
            for (int i = 0; i < d; ++i) mean += h_x[t * d + i];
            mean /= d;
            double var = 0.0;
            for (int i = 0; i < d; ++i) {
                const double diff = h_x[t * d + i] - mean;
                var += diff * diff;
            }
            const double inv_std = 1.0 / std::sqrt(var / d + eps);
            for (int i = 0; i < d; ++i) {
                ref_ln[t * d + i] = static_cast<float>((h_x[t * d + i] - mean) * inv_std * h_w[i] + h_b[i]);
            }
        }

        DevBuf<float> d_x, d_w, d_b, d_out;
        CHECK(d_x.upload(h_x) && d_w.upload(h_w) && d_b.upload(h_b) && d_out.alloc(h_x.size()));
        double worst = 0.0;
        for (int it = 0; it < 20; ++it) {
            CHECK(launch_layernorm(d_x.ptr, d_w.ptr, d_b.ptr, d_out.ptr, n_tokens, d, eps, nullptr));
            HIP_OK(hipDeviceSynchronize());
            std::vector<float> got;
            CHECK(d_out.download(got));
            const Metrics m = compare_vec(got, ref_ln);
            CHECK(m.finite && m.max_abs < 1e-5);
            worst = std::max(worst, m.max_abs);
        }
        std::printf("  reg_layernorm_d128_32x20: max_abs=%.3e\n", worst);
    }

    // (2) moe_route_topk with E=16, -INFINITY and tied -FLT_MAX logits
    {
        const int E = 16;
        const int top_k = 4;
        const std::vector<float> h_inf(E, -INFINITY);
        const std::vector<float> h_fltmax(E, -FLT_MAX);
        DevBuf<float> d_logits, d_w;
        DevBuf<int32_t> d_ids;
        CHECK(d_logits.alloc(E) && d_ids.alloc(top_k) && d_w.alloc(top_k));

        for (int mode = 0; mode < 2; ++mode) {
            const auto& h_in = (mode == 0) ? h_inf : h_fltmax;
            CHECK(d_logits.upload(h_in));
            CHECK(launch_moe_route_topk(d_logits.ptr, nullptr, d_ids.ptr, d_w.ptr,
                                        1, E, top_k, false, true, 1.0f, nullptr));
            HIP_OK(hipDeviceSynchronize());
            std::vector<int32_t> ids;
            std::vector<float> w;
            CHECK(d_ids.download(ids) && d_w.download(w));
            std::vector<uint8_t> seen(E, 0);
            for (int k = 0; k < top_k; ++k) {
                CHECK(ids[k] >= 0 && ids[k] < E && !seen[ids[k]]);
                seen[ids[k]] = 1;
                CHECK(std::isfinite(w[k]));
            }
        }
        std::printf("  reg_moe_route_topk_extremes (E=16, -inf/-FLT_MAX): ok\n");
    }

    // (3) argmax_confidence with all -FLT_MAX, all -INFINITY, and tied +INFINITY
    {
        const int vocab = 1024;
        DevBuf<float> d_logits, d_bmax, d_bsum, d_prob;
        DevBuf<int32_t> d_bidx, d_id;
        CHECK(d_logits.alloc(vocab) && d_bmax.alloc(ArgmaxScratch::kBlocks) &&
              d_bsum.alloc(ArgmaxScratch::kBlocks) && d_bidx.alloc(ArgmaxScratch::kBlocks) &&
              d_id.alloc(1) && d_prob.alloc(1));
        ArgmaxScratch asc{d_bmax.ptr, d_bidx.ptr, d_bsum.ptr, d_id.ptr, d_prob.ptr};

        auto run_am = [&](const std::vector<float>& h_l, int32_t& oid, float& oprob) {
            CHECK(d_logits.upload(h_l));
            CHECK(launch_argmax_confidence(d_logits.ptr, vocab, asc, nullptr));
            HIP_OK(hipDeviceSynchronize());
            std::vector<int32_t> idv;
            std::vector<float> pv;
            CHECK(d_id.download(idv) && d_prob.download(pv));
            oid = idv[0];
            oprob = pv[0];
            return true;
        };

        int32_t id = -1;
        float prob = -1.0f;
        CHECK(run_am(std::vector<float>(vocab, -FLT_MAX), id, prob));
        CHECK(id == 0 && std::isfinite(prob) && std::fabs(prob - 1.0f / vocab) < 1e-4f);

        CHECK(run_am(std::vector<float>(vocab, -INFINITY), id, prob));
        CHECK(id == 0 && std::isfinite(prob) && std::fabs(prob - 1.0f / vocab) < 1e-4f);

        std::vector<float> tied_inf(vocab, -1.0f);
        tied_inf[17] = INFINITY;
        tied_inf[512] = INFINITY;
        CHECK(run_am(tied_inf, id, prob));
        CHECK(id == 17 && std::isfinite(prob) && std::fabs(prob - 0.5f) < 1e-4f);

        std::printf("  reg_argmax_conf_extremes (-FLT_MAX/-inf/tied+inf): ok\n");
    }

    // (4) indexer_scores_fp8 with 4-byte-aligned (non-16B-aligned, ptr + 1) q
    {
        const int idx_heads = 4;
        const int idx_dim = 128;
        const int kv_len = 64;
        const int pos0 = kv_len - 1;
        std::vector<float> h_ik(static_cast<size_t>(kv_len) * idx_dim);
        std::vector<float> h_iq(static_cast<size_t>(idx_heads) * idx_dim);
        std::vector<float> h_iw(idx_heads);
        for (auto& v : h_ik) v = rand_f32(rng, -0.8f, 0.8f);
        for (auto& v : h_iq) v = rand_f32(rng, -0.8f, 0.8f);
        for (auto& v : h_iw) v = rand_f32(rng, 0.2f, 1.5f);

        // Place q at base + 1 float (4-byte aligned, guaranteed not 16-byte aligned).
        std::vector<float> h_iq_padded(h_iq.size() + 1, 0.0f);
        std::copy(h_iq.begin(), h_iq.end(), h_iq_padded.begin() + 1);

        DevBuf<float> d_ik, d_iq_pad, d_iw, d_scores_aligned, d_scores_unaligned;
        DevBuf<uint8_t> d_ikc8;
        CHECK(d_ik.upload(h_ik) && d_iq_pad.upload(h_iq_padded) && d_iw.upload(h_iw));
        CHECK(d_ikc8.alloc(static_cast<size_t>(kv_len) * kFp8IdxRowBytes));
        CHECK(d_scores_aligned.alloc(kv_len) && d_scores_unaligned.alloc(kv_len));
        CHECK(launch_idx_cache_append_fp8(d_ik.ptr, d_ikc8.ptr, 0, kv_len, idx_dim, nullptr));

        const float* d_iq_unaligned = d_iq_pad.ptr + 1;
        CHECK((reinterpret_cast<std::uintptr_t>(d_iq_unaligned) & 15u) == 4u);

        DevBuf<float> d_iq_aligned;
        CHECK(d_iq_aligned.upload(h_iq));
        CHECK(launch_indexer_scores_fp8(d_iq_aligned.ptr, d_iw.ptr, d_ikc8.ptr, d_scores_aligned.ptr,
                                        pos0, 1, idx_heads, idx_dim, kv_len, nullptr, false));
        CHECK(launch_indexer_scores_fp8(d_iq_unaligned, d_iw.ptr, d_ikc8.ptr, d_scores_unaligned.ptr,
                                        pos0, 1, idx_heads, idx_dim, kv_len, nullptr, true));
        HIP_OK(hipDeviceSynchronize());

        std::vector<float> s_ref, s_got;
        CHECK(d_scores_aligned.download(s_ref) && d_scores_unaligned.download(s_got));
        const Metrics m = compare_vec(s_got, s_ref);
        CHECK(m.finite && m.max_abs == 0.0);
        std::printf("  reg_indexer_scores_fp8_unaligned_q (ptr+1): exact match\n");
    }

    // (5) rmsnorm vec4 / in-place / unaligned ptr+1 / odd tail / d>4096 / null rejection
    {
        const float eps = 1e-5f;
        auto cpu_rmsnorm = [&](const std::vector<float>& x, const std::vector<float>& w, int nt, int d) {
            std::vector<float> ref(static_cast<size_t>(nt) * d);
            for (int t = 0; t < nt; ++t) {
                double ss = 0.0;
                for (int i = 0; i < d; ++i) {
                    const double v = x[static_cast<size_t>(t) * d + i];
                    ss += v * v;
                }
                const double inv = 1.0 / std::sqrt(ss / d + eps);
                for (int i = 0; i < d; ++i) {
                    ref[static_cast<size_t>(t) * d + i] =
                        static_cast<float>(x[static_cast<size_t>(t) * d + i] * inv * w[i]);
                }
            }
            return ref;
        };
        auto check_rms = [&](int nt, int d, bool inplace, bool unaligned) {
            std::vector<float> h_x(static_cast<size_t>(nt) * d), h_w(d);
            for (auto& v : h_x) v = rand_f32(rng, -2.0f, 2.0f);
            for (auto& v : h_w) v = rand_f32(rng, 0.5f, 1.5f);
            const auto ref = cpu_rmsnorm(h_x, h_w, nt, d);
            const size_t pad = unaligned ? 1u : 0u;
            std::vector<float> hx_p(h_x.size() + pad, 0.0f), hw_p(h_w.size() + pad, 0.0f);
            std::copy(h_x.begin(), h_x.end(), hx_p.begin() + pad);
            std::copy(h_w.begin(), h_w.end(), hw_p.begin() + pad);
            DevBuf<float> d_x, d_w, d_out;
            CHECK(d_x.upload(hx_p) && d_w.upload(hw_p));
            float* out_ptr = nullptr;
            if (inplace) {
                out_ptr = d_x.ptr + pad;
            } else {
                CHECK(d_out.alloc(h_x.size() + pad));
                out_ptr = d_out.ptr + pad;
            }
            CHECK(launch_rmsnorm(d_x.ptr + pad, d_w.ptr + pad, out_ptr, nt, d, eps, nullptr));
            HIP_OK(hipDeviceSynchronize());
            std::vector<float> dl;
            CHECK((inplace ? d_x : d_out).download(dl));
            std::vector<float> got(dl.begin() + pad, dl.end());
            const Metrics m = compare_vec(got, ref);
            CHECK(m.finite && m.max_abs < 1e-5);
            return true;
        };
        CHECK(check_rms(4, 3072, false, false));
        CHECK(check_rms(4, 3072, true, false));
        CHECK(check_rms(4, 3072, false, true));
        CHECK(check_rms(2, 3075, false, false));
        CHECK(check_rms(2, 4608, false, false));
        std::vector<float> dummy(16, 0.0f);
        DevBuf<float> d_dum;
        CHECK(d_dum.upload(dummy));
        CHECK(!launch_rmsnorm(nullptr, d_dum.ptr, d_dum.ptr, 1, 16, eps, nullptr));
        CHECK(!launch_rmsnorm(d_dum.ptr, nullptr, d_dum.ptr, 1, 16, eps, nullptr));
        CHECK(!launch_rmsnorm(d_dum.ptr, d_dum.ptr, nullptr, 1, 16, eps, nullptr));
        std::printf("  reg_rmsnorm_vec4 (oop/inplace/ptr+1/odd/4608/null): ok\n");
    }

    // (6) clamped_relu_sqr vec4 / in-place / unaligned ptr+1 / odd tail / null rejection
    {
        const float clamp_lim = 16.0f;
        auto check_crelu = [&](size_t n, bool inplace, bool unaligned) {
            std::vector<float> h_x(n), ref(n);
            for (size_t i = 0; i < n; ++i) {
                const float xv = rand_f32(rng, -4.0f, 4.0f);
                h_x[i] = xv;
                const float tv = (xv <= 0.0f) ? 0.0f : (clamp_lim * std::tanh(xv / clamp_lim));
                ref[i] = tv * tv;
            }
            const size_t pad = unaligned ? 1u : 0u;
            std::vector<float> hx_p(n + pad, 0.0f);
            std::copy(h_x.begin(), h_x.end(), hx_p.begin() + pad);
            DevBuf<float> d_x, d_y;
            CHECK(d_x.upload(hx_p));
            float* y_ptr = nullptr;
            if (inplace) {
                y_ptr = d_x.ptr + pad;
            } else {
                CHECK(d_y.alloc(n + pad));
                y_ptr = d_y.ptr + pad;
            }
            CHECK(launch_clamped_relu_sqr(d_x.ptr + pad, y_ptr, n, clamp_lim, nullptr));
            HIP_OK(hipDeviceSynchronize());
            std::vector<float> dl;
            CHECK((inplace ? d_x : d_y).download(dl));
            std::vector<float> got(dl.begin() + pad, dl.end());
            const Metrics m = compare_vec(got, ref);
            CHECK(m.finite && m.max_abs < 1e-5);
            return true;
        };
        CHECK(check_crelu(4096, true, false));
        CHECK(check_crelu(4096, false, true));
        CHECK(check_crelu(1027, false, false));
        DevBuf<float> d_dum;
        CHECK(d_dum.alloc(16));
        CHECK(!launch_clamped_relu_sqr(nullptr, d_dum.ptr, 16, clamp_lim, nullptr));
        CHECK(!launch_clamped_relu_sqr(d_dum.ptr, nullptr, 16, clamp_lim, nullptr));
        std::printf("  reg_clamped_relu_sqr_vec4 (inplace/ptr+1/odd/null): ok\n");
    }

    // (7) add_f32 vec4 / in-place a==out, b==out / unaligned ptr+1 / odd tail / null rejection
    {
        auto check_add = [&](size_t n, int mode, bool unaligned) {
            // mode: 0=oop, 1=a==out, 2=b==out
            std::vector<float> h_a(n), h_b(n), ref(n);
            for (size_t i = 0; i < n; ++i) {
                h_a[i] = rand_f32(rng, -3.0f, 3.0f);
                h_b[i] = rand_f32(rng, -3.0f, 3.0f);
                ref[i] = h_a[i] + h_b[i];
            }
            const size_t pad = unaligned ? 1u : 0u;
            std::vector<float> ha_p(n + pad, 0.0f), hb_p(n + pad, 0.0f);
            std::copy(h_a.begin(), h_a.end(), ha_p.begin() + pad);
            std::copy(h_b.begin(), h_b.end(), hb_p.begin() + pad);
            DevBuf<float> d_a, d_b, d_o;
            CHECK(d_a.upload(ha_p) && d_b.upload(hb_p));
            float* out_ptr = nullptr;
            if (mode == 1) out_ptr = d_a.ptr + pad;
            else if (mode == 2) out_ptr = d_b.ptr + pad;
            else {
                CHECK(d_o.alloc(n + pad));
                out_ptr = d_o.ptr + pad;
            }
            CHECK(launch_add_f32(d_a.ptr + pad, d_b.ptr + pad, out_ptr, n, nullptr));
            HIP_OK(hipDeviceSynchronize());
            std::vector<float> dl;
            CHECK(((mode == 1) ? d_a : ((mode == 2) ? d_b : d_o)).download(dl));
            std::vector<float> got(dl.begin() + pad, dl.end());
            const Metrics m = compare_vec(got, ref);
            CHECK(m.finite && m.max_abs == 0.0);
            return true;
        };
        CHECK(check_add(3072, 0, false));
        CHECK(check_add(3072, 1, false));
        CHECK(check_add(3072, 2, false));
        CHECK(check_add(3072, 0, true));
        CHECK(check_add(1027, 0, false));
        DevBuf<float> d_dum;
        CHECK(d_dum.alloc(16));
        CHECK(!launch_add_f32(nullptr, d_dum.ptr, d_dum.ptr, 16, nullptr));
        CHECK(!launch_add_f32(d_dum.ptr, nullptr, d_dum.ptr, 16, nullptr));
        CHECK(!launch_add_f32(d_dum.ptr, d_dum.ptr, nullptr, 16, nullptr));
        std::printf("  reg_add_f32_vec4 (oop/a==o/b==o/ptr+1/odd/null): ok\n");
    }

    // (8) batched argmax_confidence sharing block_* across 4 back-to-back calls
    {
        const int n_verify = 4;
        const int vocab = 8192;
        std::vector<float> h_logits(static_cast<size_t>(n_verify) * vocab);
        std::vector<int32_t> ref_ids(n_verify);
        std::vector<float> ref_probs(n_verify);
        for (int i = 0; i < n_verify; ++i) {
            float mx = -FLT_MAX;
            int32_t mi = 0;
            for (int v = 0; v < vocab; ++v) {
                const float val = rand_f32(rng, -4.0f, 4.0f);
                h_logits[static_cast<size_t>(i) * vocab + v] = val;
                if (val > mx) {
                    mx = val;
                    mi = v;
                }
            }
            const int peak = (i * 1973 + 521) % vocab;
            h_logits[static_cast<size_t>(i) * vocab + peak] = 11.0f + static_cast<float>(i);
            mx = 11.0f + static_cast<float>(i);
            mi = peak;
            double sum = 0.0;
            for (int v = 0; v < vocab; ++v) {
                sum += std::exp(static_cast<double>(h_logits[static_cast<size_t>(i) * vocab + v]) - mx);
            }
            ref_ids[i] = mi;
            ref_probs[i] = static_cast<float>(1.0 / sum);
        }
        DevBuf<float> d_logits, d_bmax, d_bsum, d_probs;
        DevBuf<int32_t> d_bidx, d_ids;
        CHECK(d_logits.upload(h_logits));
        CHECK(d_bmax.alloc(ArgmaxScratch::kBlocks) && d_bsum.alloc(ArgmaxScratch::kBlocks) &&
              d_bidx.alloc(ArgmaxScratch::kBlocks) && d_ids.alloc(n_verify) && d_probs.alloc(n_verify));
        for (int i = 0; i < n_verify; ++i) {
            ArgmaxScratch sc{d_bmax.ptr, d_bidx.ptr, d_bsum.ptr, d_ids.ptr + i, d_probs.ptr + i};
            CHECK(launch_argmax_confidence(
                d_logits.ptr + static_cast<size_t>(i) * vocab, vocab, sc, nullptr));
        }
        std::vector<int32_t> got_ids(n_verify, -1);
        std::vector<float> got_probs(n_verify, -1.0f);
        HIP_OK(hipMemcpyAsync(got_ids.data(), d_ids.ptr, n_verify * sizeof(int32_t),
                              hipMemcpyDeviceToHost, nullptr));
        HIP_OK(hipMemcpyAsync(got_probs.data(), d_probs.ptr, n_verify * sizeof(float),
                              hipMemcpyDeviceToHost, nullptr));
        HIP_OK(hipDeviceSynchronize());
        for (int i = 0; i < n_verify; ++i) {
            CHECK(got_ids[i] == ref_ids[i]);
            CHECK(std::isfinite(got_probs[i]) && std::fabs(got_probs[i] - ref_probs[i]) < 1e-4f);
        }
        std::printf("  reg_batched_argmax_confidence (n_verify=4, vocab=8192): ok\n");
    }

    // (9) M3.6.2 fused add_rmsnorm & mtp_post_attn_norms (vec4 + scalar + aliases + overlap rejection)
    {
        const float eps = 1e-5f;
        auto cpu_rms = [&](const std::vector<float>& v, const std::vector<float>& w, int d) {
            std::vector<float> o(v.size());
            const int nt = static_cast<int>(v.size()) / d;
            for (int t = 0; t < nt; ++t) {
                double ss = 0.0;
                for (int i = 0; i < d; ++i) {
                    const double x = v[static_cast<size_t>(t) * d + i];
                    ss += x * x;
                }
                const double inv = 1.0 / std::sqrt(ss / d + eps);
                for (int i = 0; i < d; ++i) {
                    o[static_cast<size_t>(t) * d + i] =
                        static_cast<float>(v[static_cast<size_t>(t) * d + i] * inv * w[i]);
                }
            }
            return o;
        };

        auto check_add_rms = [&](int nt, int d, bool unaligned, int alias_mode) {
            // alias_mode: 0=oop, 1=out_sum==a, 2=out_sum==b, 3=out_norm==a(no sum), 4=out_norm==b(no sum)
            const size_t n = static_cast<size_t>(nt) * d;
            const size_t pad = unaligned ? 1u : 0u;
            std::vector<float> ha(n), hb(n), hw(d), hsum(n);
            for (size_t i = 0; i < n; ++i) {
                ha[i] = rand_f32(rng, -2.0f, 2.0f);
                hb[i] = rand_f32(rng, -2.0f, 2.0f);
                hsum[i] = ha[i] + hb[i];
            }
            for (int i = 0; i < d; ++i) hw[i] = rand_f32(rng, 0.5f, 1.5f);
            const auto ref_f = cpu_rms(hsum, hw, d);

            std::vector<float> hap(n + pad, 0.0f), hbp(n + pad, 0.0f), hwp(d + pad, 0.0f);
            std::copy(ha.begin(), ha.end(), hap.begin() + pad);
            std::copy(hb.begin(), hb.end(), hbp.begin() + pad);
            std::copy(hw.begin(), hw.end(), hwp.begin() + pad);

            DevBuf<float> da, db, dw, dsum, dnorm;
            CHECK(da.upload(hap) && db.upload(hbp) && dw.upload(hwp));
            CHECK(dsum.alloc(n + pad) && dnorm.alloc(n + pad));

            float* p_sum = dsum.ptr + pad;
            float* p_norm = dnorm.ptr + pad;
            if (alias_mode == 1) p_sum = da.ptr + pad;
            else if (alias_mode == 2) p_sum = db.ptr + pad;
            else if (alias_mode == 3) { p_sum = nullptr; p_norm = da.ptr + pad; }
            else if (alias_mode == 4) { p_sum = nullptr; p_norm = db.ptr + pad; }

            CHECK(launch_add_rmsnorm(da.ptr + pad, db.ptr + pad, dw.ptr + pad,
                                     p_sum, p_norm, nt, d, eps, nullptr));
            HIP_OK(hipDeviceSynchronize());

            std::vector<float> dl_n;
            CHECK(((alias_mode == 3) ? da : ((alias_mode == 4) ? db : dnorm)).download(dl_n));
            std::vector<float> got_n(dl_n.begin() + pad, dl_n.end());
            CHECK(compare_vec(got_n, ref_f).max_abs < 1e-5);
            if (p_sum != nullptr) {
                std::vector<float> dl_s;
                CHECK(((alias_mode == 1) ? da : ((alias_mode == 2) ? db : dsum)).download(dl_s));
                std::vector<float> got_s(dl_s.begin() + pad, dl_s.end());
                CHECK(compare_vec(got_s, hsum).max_abs == 0.0);
            }
            return true;
        };

        auto check_post_attn = [&](int d, bool unaligned, bool res_eq_upd) {
            const size_t pad = unaligned ? 1u : 0u;
            std::vector<float> hx(d), hu(d), hwf(d), hws(d), hsum(d);
            for (int i = 0; i < d; ++i) {
                hx[i] = rand_f32(rng, -2.0f, 2.0f);
                hu[i] = rand_f32(rng, -2.0f, 2.0f);
                hwf[i] = rand_f32(rng, 0.5f, 1.5f);
                hws[i] = rand_f32(rng, 0.5f, 1.5f);
                hsum[i] = hx[i] + hu[i];
            }
            const auto ref_f = cpu_rms(hsum, hwf, d);
            const auto ref_s = cpu_rms(hx, hws, d);

            std::vector<float> hxp(d + pad, 0.0f), hup(d + pad, 0.0f), hwfp(d + pad, 0.0f), hwsp(d + pad, 0.0f);
            std::copy(hx.begin(), hx.end(), hxp.begin() + pad);
            std::copy(hu.begin(), hu.end(), hup.begin() + pad);
            std::copy(hwf.begin(), hwf.end(), hwfp.begin() + pad);
            std::copy(hws.begin(), hws.end(), hwsp.begin() + pad);

            DevBuf<float> dx, du, dwf, dws, dor, dof, dos;
            CHECK(dx.upload(hxp) && du.upload(hup) && dwf.upload(hwfp) && dws.upload(hwsp));
            CHECK(dor.alloc(d + pad) && dof.alloc(d + pad) && dos.alloc(d + pad));

            float* p_res = res_eq_upd ? (du.ptr + pad) : (dor.ptr + pad);
            CHECK(launch_mtp_post_attn_norms(dx.ptr + pad, du.ptr + pad, dwf.ptr + pad, dws.ptr + pad,
                                             p_res, dof.ptr + pad, dos.ptr + pad, d, eps, nullptr));
            HIP_OK(hipDeviceSynchronize());

            std::vector<float> dl_r, dl_f, dl_s;
            CHECK((res_eq_upd ? du : dor).download(dl_r) && dof.download(dl_f) && dos.download(dl_s));
            CHECK(compare_vec(std::vector<float>(dl_r.begin() + pad, dl_r.end()), hsum).max_abs == 0.0);
            CHECK(compare_vec(std::vector<float>(dl_f.begin() + pad, dl_f.end()), ref_f).max_abs < 1e-5);
            CHECK(compare_vec(std::vector<float>(dl_s.begin() + pad, dl_s.end()), ref_s).max_abs < 1e-5);
            return true;
        };

        // add_rmsnorm: vec4, n_tokens=4, scalar (ptr+1, d=3075, d=5120), exact in-place aliases
        CHECK(check_add_rms(1, 3072, false, 0));
        CHECK(check_add_rms(4, 3072, false, 0));
        CHECK(check_add_rms(1, 3072, true, 0));
        CHECK(check_add_rms(1, 3075, false, 0));
        CHECK(check_add_rms(4, 3075, false, 0));
        CHECK(check_add_rms(1, 5120, false, 0));
        for (int am = 1; am <= 4; ++am) {
            CHECK(check_add_rms(1, 3072, false, am));
            CHECK(check_add_rms(1, 3072, true, am));
        }
        CHECK(check_add_rms(4, 3072, false, 1));

        // mtp_post_attn_norms: vec4, scalar (ptr+1, d=3075, d=5120), allowed out_res == upd
        CHECK(check_post_attn(3072, false, false));
        CHECK(check_post_attn(3072, true, false));
        CHECK(check_post_attn(3075, false, false));
        CHECK(check_post_attn(5120, false, false));
        CHECK(check_post_attn(3072, false, true));
        CHECK(check_post_attn(3072, true, true));

        // Null guards & overlap rejections
        const int d = 3072;
        DevBuf<float> da, db, dwf, dws, dor, dof, dos;
        CHECK(da.alloc(d + 1) && db.alloc(d + 1) && dwf.alloc(d + 1) && dws.alloc(d + 1));
        CHECK(dor.alloc(d + 1) && dof.alloc(d + 1) && dos.alloc(d + 1));
        CHECK(launch_add_rmsnorm(da.ptr, db.ptr, dwf.ptr, nullptr, dof.ptr, 1, d, eps, nullptr));
        HIP_OK(hipDeviceSynchronize());

        CHECK(!launch_add_rmsnorm(nullptr, db.ptr, dwf.ptr, dor.ptr, dof.ptr, 1, d, eps, nullptr));
        CHECK(!launch_add_rmsnorm(da.ptr, db.ptr, dwf.ptr, dor.ptr, dor.ptr, 1, d, eps, nullptr));
        CHECK(!launch_add_rmsnorm(da.ptr, db.ptr, dwf.ptr, da.ptr + 1, dof.ptr, 1, d, eps, nullptr));
        CHECK(!launch_add_rmsnorm(da.ptr, db.ptr, dwf.ptr, dor.ptr, dwf.ptr, 1, d, eps, nullptr));
        CHECK(!launch_add_rmsnorm(da.ptr, db.ptr, dwf.ptr, dwf.ptr, dof.ptr, 1, d, eps, nullptr));

        CHECK(!launch_mtp_post_attn_norms(da.ptr, nullptr, dwf.ptr, dws.ptr,
                                          dor.ptr, dof.ptr, dos.ptr, d, eps, nullptr));
        CHECK(!launch_mtp_post_attn_norms(da.ptr, db.ptr, dwf.ptr, dws.ptr,
                                          da.ptr, dof.ptr, dos.ptr, d, eps, nullptr));
        CHECK(!launch_mtp_post_attn_norms(da.ptr, db.ptr, dwf.ptr, dws.ptr,
                                          dor.ptr, da.ptr, dos.ptr, d, eps, nullptr));
        CHECK(!launch_mtp_post_attn_norms(da.ptr, db.ptr, dwf.ptr, dws.ptr,
                                          dor.ptr, dof.ptr, da.ptr, d, eps, nullptr));
        CHECK(!launch_mtp_post_attn_norms(da.ptr, db.ptr, dwf.ptr, dws.ptr,
                                          dor.ptr, dor.ptr, dos.ptr, d, eps, nullptr));
        CHECK(!launch_mtp_post_attn_norms(da.ptr, db.ptr, dwf.ptr, dws.ptr,
                                          dor.ptr, dof.ptr, dor.ptr, d, eps, nullptr));
        CHECK(!launch_mtp_post_attn_norms(da.ptr, db.ptr, dwf.ptr, dws.ptr,
                                          dor.ptr, dof.ptr, dof.ptr, d, eps, nullptr));
        CHECK(!launch_mtp_post_attn_norms(da.ptr, db.ptr, dwf.ptr, dws.ptr,
                                          da.ptr + 1, dof.ptr, dos.ptr, d, eps, nullptr));
        CHECK(!launch_mtp_post_attn_norms(da.ptr, db.ptr, dwf.ptr, dws.ptr,
                                          dor.ptr, db.ptr, dos.ptr, d, eps, nullptr));
        CHECK(!launch_mtp_post_attn_norms(da.ptr, db.ptr, dwf.ptr, dws.ptr,
                                          dor.ptr, dof.ptr, db.ptr, d, eps, nullptr));
        std::printf("  reg_mtp_fused_norms (vec4/scalar/nt4/d3075/d5120/aliases/overlaps/null): ok\n");
    }

    // (10) M4.0: deterministic indexer_select ordering across repeated runs
    {
        const int kv_len = 6396;
        const int top_k = 2048;
        const int nt = 4;
        const int pos0 = kv_len - nt;
        std::vector<float> h_scores(static_cast<size_t>(nt) * kv_len, -FLT_MAX);
        for (int t = 0; t < nt; ++t) {
            for (int j = 0; j <= pos0 + t; ++j) {
                h_scores[static_cast<size_t>(t) * kv_len + j] = rand_f32(rng, -5.0f, 5.0f);
            }
        }
        DevBuf<float> d_scores;
        DevBuf<int32_t> d_idx;
        CHECK(d_scores.upload(h_scores) && d_idx.alloc(static_cast<size_t>(nt) * top_k));
        std::vector<int32_t> ref_ids;
        for (int rep = 0; rep < 10; ++rep) {
            CHECK(launch_indexer_select(d_scores.ptr, d_idx.ptr, pos0, nt, top_k, kv_len, nullptr));
            HIP_OK(hipDeviceSynchronize());
            std::vector<int32_t> got_ids;
            CHECK(d_idx.download(got_ids));
            if (rep == 0) {
                ref_ids = std::move(got_ids);
            } else {
                CHECK(got_ids == ref_ids);
            }
        }
        std::printf("  reg_indexer_select_deterministic (kv=%d, N=%d, 10x exact): ok\n", kv_len, nt);
    }

    // (11) M4.0.5: launch_f16_linear_dual (N=1..4) vs CPU reference + null checks
    {
        const int in_dim = 3072, out_a = 16, out_b = 32;
        std::vector<uint16_t> h_w(static_cast<size_t>(out_a + out_b) * in_dim);
        for (auto& v : h_w) v = f32_to_f16_bits(rand_f32(rng, -0.05f, 0.05f));
        DevBuf<uint16_t> d_w;
        CHECK(d_w.upload(h_w));
        for (int nt : {1, 2, 3, 4, 16}) {
            std::vector<float> h_x(static_cast<size_t>(nt) * in_dim);
            for (auto& v : h_x) v = rand_f32(rng, -1.0f, 1.0f);
            std::vector<float> ref_a(static_cast<size_t>(nt) * out_a), ref_b(static_cast<size_t>(nt) * out_b);
            for (int t = 0; t < nt; ++t) {
                for (int o = 0; o < out_a + out_b; ++o) {
                    double acc = 0.0;
                    for (int k = 0; k < in_dim; ++k) {
                        acc += static_cast<double>(f16_bits_to_f32(h_w[static_cast<size_t>(o) * in_dim + k])) *
                               static_cast<double>(h_x[static_cast<size_t>(t) * in_dim + k]);
                    }
                    if (o < out_a) ref_a[static_cast<size_t>(t) * out_a + o] = static_cast<float>(acc);
                    else ref_b[static_cast<size_t>(t) * out_b + (o - out_a)] = static_cast<float>(acc);
                }
            }
            DevBuf<float> d_x, d_ya, d_yb;
            CHECK(d_x.upload(h_x) && d_ya.alloc(ref_a.size()) && d_yb.alloc(ref_b.size()));
            CHECK(launch_f16_linear_dual(d_w.ptr, d_x.ptr, d_ya.ptr, d_yb.ptr, nt, in_dim, out_a, out_b, nullptr));
            HIP_OK(hipDeviceSynchronize());
            std::vector<float> got_a, got_b;
            CHECK(d_ya.download(got_a) && d_yb.download(got_b));
            const Metrics ma = compare_vec(got_a, ref_a);
            const Metrics mb = compare_vec(got_b, ref_b);
            CHECK(ma.finite && mb.finite && ma.max_abs < 1e-2 && mb.max_abs < 1e-2 &&
                  ma.cos > 0.9999 && mb.cos > 0.9999);
        }
        // Fallback split path (in_dim % 8 != 0)
        {
            const int in_fb = 300;
            std::vector<uint16_t> w_fb(static_cast<size_t>(out_a + out_b) * in_fb);
            std::vector<float> x_fb(2u * in_fb);
            for (auto& v : w_fb) v = f32_to_f16_bits(rand_f32(rng, -0.05f, 0.05f));
            for (auto& v : x_fb) v = rand_f32(rng, -1.0f, 1.0f);
            std::vector<float> ra(2u * out_a), rb(2u * out_b);
            for (int t = 0; t < 2; ++t) {
                for (int o = 0; o < out_a + out_b; ++o) {
                    double acc = 0.0;
                    for (int k = 0; k < in_fb; ++k) {
                        acc += static_cast<double>(f16_bits_to_f32(w_fb[static_cast<size_t>(o) * in_fb + k])) *
                               static_cast<double>(x_fb[static_cast<size_t>(t) * in_fb + k]);
                    }
                    if (o < out_a) ra[static_cast<size_t>(t) * out_a + o] = static_cast<float>(acc);
                    else rb[static_cast<size_t>(t) * out_b + (o - out_a)] = static_cast<float>(acc);
                }
            }
            DevBuf<uint16_t> dw_fb;
            DevBuf<float> dx_fb, dya_fb, dyb_fb;
            CHECK(dw_fb.upload(w_fb) && dx_fb.upload(x_fb) && dya_fb.alloc(ra.size()) && dyb_fb.alloc(rb.size()));
            CHECK(launch_f16_linear_dual(dw_fb.ptr, dx_fb.ptr, dya_fb.ptr, dyb_fb.ptr, 2, in_fb, out_a, out_b, nullptr));
            HIP_OK(hipDeviceSynchronize());
            std::vector<float> ga, gb;
            CHECK(dya_fb.download(ga) && dyb_fb.download(gb));
            CHECK(compare_vec(ga, ra).max_abs < 1e-2 && compare_vec(gb, rb).max_abs < 1e-2);
        }
        DevBuf<float> d_tmp;
        CHECK(d_tmp.alloc(64));
        CHECK(!launch_f16_linear_dual(nullptr, d_tmp.ptr, d_tmp.ptr, d_tmp.ptr, 1, in_dim, out_a, out_b, nullptr));
        CHECK(!launch_f16_linear_dual(d_w.ptr, d_tmp.ptr, nullptr, d_tmp.ptr, 1, in_dim, out_a, out_b, nullptr));
        CHECK(!launch_f16_linear_dual(d_w.ptr, d_tmp.ptr, d_tmp.ptr, d_tmp.ptr, 1, in_dim, -1, -1, nullptr));
        CHECK(!launch_f16_linear_dual(d_w.ptr, d_tmp.ptr, d_tmp.ptr, d_tmp.ptr, 1, in_dim, 0, out_b, nullptr));
        CHECK(launch_f16_linear_dual(d_w.ptr, d_tmp.ptr, d_tmp.ptr, d_tmp.ptr, 1, in_dim, 0, 0, nullptr));
        std::printf("  reg_f16_linear_dual (3072->16+32, N=1..4/16/fallback + guards): ok\n");
    }

    // (12) M4.0.5 + M4.0.8: GDP conv1d step_mixed_out + snapshot_first_only replay (P=2,3, N=1,2,4) bit-exact
    for (int P : {2, 3}) {
        const int N = 4, H = 4, D = 128, V = 128, conv_k = 4;
        const int q_dim = H * D, k_dim = H * P * D, v_dim = H * P * V;
        const int C = q_dim + k_dim + v_dim;
        const float decay_min = 0.0f;
        std::vector<float> q_in(static_cast<size_t>(N) * q_dim);
        std::vector<float> k_in(static_cast<size_t>(N) * k_dim);
        std::vector<float> v_in(static_cast<size_t>(N) * v_dim);
        std::vector<float> conv_w(static_cast<size_t>(C) * conv_k);
        std::vector<float> init_conv(static_cast<size_t>(conv_k - 1) * C);
        std::vector<float> alpha(static_cast<size_t>(N) * H), beta(static_cast<size_t>(N) * H * P);
        std::vector<float> ssm_a(H), dt_bias(H), init_ssm(static_cast<size_t>(H) * D * V);
        for (auto& x : q_in) x = rand_f32(rng, -0.5f, 0.5f);
        for (auto& x : k_in) x = rand_f32(rng, -0.5f, 0.5f);
        for (auto& x : v_in) x = rand_f32(rng, -0.5f, 0.5f);
        for (auto& x : conv_w) x = rand_f32(rng, -0.4f, 0.4f);
        for (auto& x : init_conv) x = rand_f32(rng, -0.3f, 0.3f);
        for (auto& x : alpha) x = rand_f32(rng, -1.0f, 1.0f);
        for (auto& x : beta) x = rand_f32(rng, -1.0f, 1.0f);
        for (auto& x : ssm_a) x = rand_f32(rng, -1.5f, -0.2f);
        for (auto& x : dt_bias) x = rand_f32(rng, -0.5f, 0.5f);
        for (auto& x : init_ssm) x = rand_f32(rng, -0.2f, 0.2f);

        const size_t ssm_sz = init_ssm.size();
        DevBuf<float> d_q, d_k, d_v, d_cw, d_cstate, d_step_conv, d_mix, d_a, d_b, d_sa, d_dt;
        DevBuf<float> d_ssm_full, d_out_full, d_snaps_full;
        DevBuf<float> d_ssm_fast, d_out_fast, d_snap0, d_rep_mix, d_rep_a, d_rep_b;
        CHECK(d_q.upload(q_in) && d_k.upload(k_in) && d_v.upload(v_in) &&
              d_cw.upload(conv_w) && d_cstate.upload(init_conv) &&
              d_step_conv.alloc(static_cast<size_t>(N) * (conv_k - 1) * C) &&
              d_mix.alloc(static_cast<size_t>(N) * C) &&
              d_a.upload(alpha) && d_b.upload(beta) && d_sa.upload(ssm_a) && d_dt.upload(dt_bias));
        CHECK(d_ssm_full.upload(init_ssm) && d_out_full.alloc(static_cast<size_t>(N) * H * V) &&
              d_snaps_full.alloc(static_cast<size_t>(N) * ssm_sz));
        CHECK(d_ssm_fast.upload(init_ssm) && d_out_fast.alloc(static_cast<size_t>(N) * H * V) &&
              d_snap0.alloc(ssm_sz) &&
              d_rep_mix.alloc(static_cast<size_t>(N - 2) * C) &&
              d_rep_a.alloc(static_cast<size_t>(N - 2) * H) &&
              d_rep_b.alloc(static_cast<size_t>(N - 2) * H * P));

        // Conv1d populates both d_mix and d_rep_mix via step_mixed_out
        CHECK(launch_gdp_conv1d_silu(d_q.ptr, d_k.ptr, d_v.ptr, d_cw.ptr, d_cstate.ptr,
                                     d_mix.ptr, N, q_dim, k_dim, v_dim, conv_k,
                                     true, nullptr, d_step_conv.ptr, d_rep_mix.ptr));
        // Full snapshot run
        CHECK(launch_gdp_recurrence(d_mix.ptr, d_a.ptr, d_b.ptr, d_sa.ptr, d_dt.ptr,
                                    d_ssm_full.ptr, d_out_full.ptr, N, H, D, V, P, decay_min,
                                    true, nullptr, d_snaps_full.ptr, nullptr, false));
        // Compact first-only snapshot + replay-buffer capture run
        CHECK(launch_gdp_recurrence(d_mix.ptr, d_a.ptr, d_b.ptr, d_sa.ptr, d_dt.ptr,
                                    d_ssm_fast.ptr, d_out_fast.ptr, N, H, D, V, P, decay_min,
                                    true, nullptr, d_snap0.ptr, nullptr, true, d_rep_a.ptr, d_rep_b.ptr));
        HIP_OK(hipDeviceSynchronize());

        std::vector<float> full_snaps, got_out_full, got_out_fast;
        CHECK(d_snaps_full.download(full_snaps) && d_out_full.download(got_out_full) &&
              d_out_fast.download(got_out_fast));
        CHECK(got_out_full == got_out_fast);

        // Verify rollback to step_idx = 0, 1, 2 matches full_snaps[step_idx] bit-for-bit
        DevBuf<float> d_restored, d_dummy_out;
        CHECK(d_restored.alloc(ssm_sz) && d_dummy_out.alloc(static_cast<size_t>(N) * H * V));
        for (int step_idx = 0; step_idx <= N - 2; ++step_idx) {
            HIP_OK(hipMemcpy(d_restored.ptr, d_snap0.ptr, ssm_sz * sizeof(float), hipMemcpyDeviceToDevice));
            if (step_idx > 0) {
                CHECK(launch_gdp_recurrence(d_rep_mix.ptr, d_rep_a.ptr, d_rep_b.ptr, d_sa.ptr, d_dt.ptr,
                                            d_restored.ptr, d_dummy_out.ptr, step_idx, H, D, V, P, decay_min,
                                            true, nullptr, nullptr, nullptr, false));
            }
            HIP_OK(hipDeviceSynchronize());
            std::vector<float> got_ssm;
            CHECK(d_restored.download(got_ssm));
            for (size_t i = 0; i < ssm_sz; ++i) {
                CHECK(got_ssm[i] == full_snaps[static_cast<size_t>(step_idx) * ssm_sz + i]);
            }
        }
        // Also verify snapshot_first_only with N=1 and N=2 (no replay buffers)
        for (int nt : {1, 2}) {
            CHECK(d_ssm_fast.upload(init_ssm));
            CHECK(launch_gdp_recurrence(d_mix.ptr, d_a.ptr, d_b.ptr, d_sa.ptr, d_dt.ptr,
                                        d_ssm_fast.ptr, d_dummy_out.ptr, nt, H, D, V, P, decay_min,
                                        true, nullptr, d_snap0.ptr, nullptr, true, nullptr, nullptr));
            HIP_OK(hipDeviceSynchronize());
            std::vector<float> got_ssm, got_snap0;
            CHECK(d_ssm_fast.download(got_ssm) && d_snap0.download(got_snap0));
            const size_t ref_off = static_cast<size_t>(nt - 1) * ssm_sz;
            for (size_t i = 0; i < ssm_sz; ++i) {
                CHECK(got_ssm[i] == full_snaps[ref_off + i]);
                if (nt == 2) CHECK(got_snap0[i] == full_snaps[i]);
            }
        }
        std::printf("  reg_gdp_snapshot_first_only_replay (P=%d, conv step_mixed_out + N=1,2,4 bit-exact): ok\n", P);
    }

    // (13) M4.0.7 + M4.0.8: GDP P=2,3 fused fastpaths vs CPU ref (N=0..4, update=0/1, Vec4=0/1) & P=1 fallback
    {
        const int H = 4, D = 128, V = 64;
        const float decay_min = -4.0f;
        for (int P : {1, 2, 3}) {
            const int q_dim = H * D, k_dim = H * P * D, v_dim = H * P * V;
            const int C = q_dim + k_dim + v_dim;
            std::vector<float> ssm_a(H), dt_bias(H), init_ssm(static_cast<size_t>(H) * D * V);
            for (int hi = 0; hi < H; ++hi) {
                ssm_a[hi] = -std::exp(rand_f32(rng, -2.0f, 0.2f));
                dt_bias[hi] = rand_f32(rng, -1.0f, 0.5f);
            }
            for (auto& x : init_ssm) x = rand_f32(rng, -0.2f, 0.2f);
            DevBuf<float> d_sa, d_dt;
            CHECK(d_sa.upload(ssm_a) && d_dt.upload(dt_bias));

            for (int N : {1, 2, 3, 4}) {
                std::vector<float> mixed(static_cast<size_t>(N) * C);
                std::vector<float> alpha(static_cast<size_t>(N) * H);
                std::vector<float> beta(static_cast<size_t>(N) * H * P);
                for (auto& x : mixed) x = rand_f32(rng, -0.8f, 0.8f);
                for (auto& x : alpha) x = rand_f32(rng, -1.2f, 1.2f);
                for (auto& x : beta) x = rand_f32(rng, -1.2f, 1.2f);

                auto ref_ssm = init_ssm;
                std::vector<float> ref_out;
                cpu_gdp_recurrence_hpd(mixed, alpha, beta, ssm_a, dt_bias, ref_ssm, ref_out,
                                       N, H, D, V, P, decay_min);

                std::vector<float> nan_out(static_cast<size_t>(N) * H * V,
                                           std::numeric_limits<float>::quiet_NaN());
                DevBuf<float> d_mix, d_a, d_b, d_ssm, d_out;
                CHECK(d_mix.upload(mixed) && d_a.upload(alpha) && d_b.upload(beta) &&
                      d_ssm.upload(init_ssm) && d_out.upload(nan_out));
                // First test update_state=false: output matches ref, ssm_state untouched
                CHECK(launch_gdp_recurrence(d_mix.ptr, d_a.ptr, d_b.ptr, d_sa.ptr, d_dt.ptr,
                                            d_ssm.ptr, d_out.ptr, N, H, D, V, P, decay_min,
                                            false, nullptr));
                HIP_OK(hipDeviceSynchronize());
                std::vector<float> got_out, got_ssm;
                CHECK(d_out.download(got_out) && d_ssm.download(got_ssm));
                const Metrics mo0 = compare_vec(got_out, ref_out);
                CHECK(mo0.finite && mo0.max_abs < 1e-5 && mo0.cos > 0.999999);
                CHECK(got_ssm == init_ssm);

                // Clear d_out before update_state=true so output verification is isolated
                CHECK(d_out.upload(nan_out));
                CHECK(launch_gdp_recurrence(d_mix.ptr, d_a.ptr, d_b.ptr, d_sa.ptr, d_dt.ptr,
                                            d_ssm.ptr, d_out.ptr, N, H, D, V, P, decay_min,
                                            true, nullptr));
                HIP_OK(hipDeviceSynchronize());
                CHECK(d_out.download(got_out) && d_ssm.download(got_ssm));
                const Metrics mo1 = compare_vec(got_out, ref_out);
                const Metrics ms1 = compare_vec(got_ssm, ref_ssm);
                CHECK(mo1.finite && mo1.max_abs < 1e-5 && mo1.cos > 0.999999);
                CHECK(ms1.finite && ms1.max_abs < 1e-5);

                // Exercise Vec4=false scalar state load/store path via +1-float unaligned ssm_state
                if ((P == 2 || P == 3) && N == 3) {
                    std::vector<float> pad_ssm(init_ssm.size() + 1, 0.0f);
                    std::copy(init_ssm.begin(), init_ssm.end(), pad_ssm.begin() + 1);
                    DevBuf<float> d_ssm_unaligned;
                    CHECK(d_ssm_unaligned.upload(pad_ssm) && d_out.upload(nan_out));
                    CHECK(launch_gdp_recurrence(d_mix.ptr, d_a.ptr, d_b.ptr, d_sa.ptr, d_dt.ptr,
                                                d_ssm_unaligned.ptr + 1, d_out.ptr, N, H, D, V, P,
                                                decay_min, true, nullptr));
                    HIP_OK(hipDeviceSynchronize());
                    std::vector<float> got_pad;
                    CHECK(d_out.download(got_out) && d_ssm_unaligned.download(got_pad));
                    std::vector<float> got_ssm_u(got_pad.begin() + 1, got_pad.end());
                    const Metrics mou = compare_vec(got_out, ref_out);
                    const Metrics msu = compare_vec(got_ssm_u, ref_ssm);
                    CHECK(mou.finite && mou.max_abs < 1e-5 && mou.cos > 0.999999);
                    CHECK(msu.finite && msu.max_abs < 1e-5);
                }
            }
            // Zero-token guard must succeed without touching state
            DevBuf<float> d_ssm0;
            CHECK(d_ssm0.upload(init_ssm));
            CHECK(launch_gdp_recurrence(d_ssm0.ptr, d_sa.ptr, d_dt.ptr, d_sa.ptr, d_dt.ptr,
                                        d_ssm0.ptr, d_ssm0.ptr, 0, H, D, V, P, decay_min,
                                        true, nullptr));
            HIP_OK(hipDeviceSynchronize());
            std::vector<float> got_ssm0;
            CHECK(d_ssm0.download(got_ssm0));
            CHECK(got_ssm0 == init_ssm);
        }
        std::printf("  reg_gdp_p2_p3_fastpath_and_p1_fallback (N=0..4, update=0/1, Vec4=0/1 vs CPU): ok\n");
    }

    // M5.2: BF16 wide-residual HC streams, BF16 GDP conv1d_silu (prefill tiled + tail), and BK=64 f16_linear
    {
        auto f32_to_bf16 = [](float f) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            u += 0x7FFFu + ((u >> 16) & 1u);
            return static_cast<uint16_t>(u >> 16);
        };
        auto bf16_to_f32 = [](uint16_t h) -> float {
            uint32_t u = static_cast<uint32_t>(h) << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            return f;
        };

        // (a) BF16 HC init + read_pair + write_read + write_read_pair vs FP32 reference
        const int N = 257;
        const int D = 3072;
        const float eps = 1e-6f;
        std::vector<float> h_x(static_cast<size_t>(N) * D), h_upd(static_cast<size_t>(N) * D);
        std::vector<float> h_rw0(3), h_rw1(3), h_ww(3), h_mix(9), h_n0(D), h_n1(D);
        for (auto& v : h_x) v = rand_f32(rng, -1.0f, 1.0f);
        for (auto& v : h_upd) v = rand_f32(rng, -0.5f, 0.5f);
        for (auto& v : h_rw0) v = rand_f32(rng, 0.1f, 0.8f);
        for (auto& v : h_rw1) v = rand_f32(rng, 0.1f, 0.8f);
        for (auto& v : h_ww) v = rand_f32(rng, 0.1f, 0.8f);
        for (auto& v : h_mix) v = rand_f32(rng, -0.3f, 0.6f);
        for (auto& v : h_n0) v = rand_f32(rng, 0.5f, 1.5f);
        for (auto& v : h_n1) v = rand_f32(rng, 0.5f, 1.5f);

        DevBuf<float> d_x, d_upd, d_s32, d_rw0, d_rw1, d_ww, d_mix, d_n0, d_n1;
        DevBuf<float> d_o0_ref, d_o1_ref, d_o0_got, d_o1_got;
        DevBuf<uint16_t> d_s16;
        CHECK(d_x.upload(h_x) && d_upd.upload(h_upd) && d_s32.alloc(static_cast<size_t>(N) * 3u * D) &&
              d_s16.alloc(static_cast<size_t>(N) * 3u * D) && d_rw0.upload(h_rw0) && d_rw1.upload(h_rw1) &&
              d_ww.upload(h_ww) && d_mix.upload(h_mix) && d_n0.upload(h_n0) && d_n1.upload(h_n1) &&
              d_o0_ref.alloc(h_x.size()) && d_o1_ref.alloc(h_x.size()) &&
              d_o0_got.alloc(h_x.size()) && d_o1_got.alloc(h_x.size()));
        CHECK(launch_hc_init_streams(d_x.ptr, d_s32.ptr, N, D, nullptr) &&
              launch_hc_init_streams_bf16(d_x.ptr, d_s16.ptr, N, D, nullptr));
        // Verify each BF16 HC op individually (no overwriting before compare).
        std::vector<float> r0, r1, g0, g1;
        CHECK(launch_hc_read_rmsnorm(d_s32.ptr, d_rw0.ptr, d_n0.ptr, d_o0_ref.ptr, N, D, eps, nullptr) &&
              launch_hc_read_rmsnorm_bf16(d_s16.ptr, d_rw0.ptr, d_n0.ptr, d_o0_got.ptr, N, D, eps, nullptr));
        HIP_OK(hipDeviceSynchronize());
        CHECK(d_o0_ref.download(r0) && d_o0_got.download(g0));
        const Metrics m_read = compare_vec(g0, r0);
        CHECK(m_read.finite && m_read.cos > 0.9999);

        CHECK(launch_hc_read_rmsnorm_pair(d_s32.ptr, d_rw0.ptr, d_n0.ptr, d_o0_ref.ptr,
                                          d_rw1.ptr, d_n1.ptr, d_o1_ref.ptr, N, D, eps, nullptr) &&
              launch_hc_read_rmsnorm_pair_bf16(d_s16.ptr, d_rw0.ptr, d_n0.ptr, d_o0_got.ptr,
                                               d_rw1.ptr, d_n1.ptr, d_o1_got.ptr, N, D, eps, nullptr));
        HIP_OK(hipDeviceSynchronize());
        CHECK(d_o0_ref.download(r0) && d_o1_ref.download(r1) &&
              d_o0_got.download(g0) && d_o1_got.download(g1));
        CHECK(compare_vec(g0, r0).cos > 0.9999 && compare_vec(g1, r1).cos > 0.9999);

        CHECK(launch_hc_write_read_rmsnorm(d_s32.ptr, d_mix.ptr, d_ww.ptr, d_upd.ptr,
                                           d_rw0.ptr, d_n0.ptr, d_o0_ref.ptr, N, D, eps, nullptr) &&
              launch_hc_write_read_rmsnorm_bf16(d_s16.ptr, d_mix.ptr, d_ww.ptr, d_upd.ptr,
                                                d_rw0.ptr, d_n0.ptr, d_o0_got.ptr, N, D, eps, nullptr));
        HIP_OK(hipDeviceSynchronize());
        CHECK(d_o0_ref.download(r0) && d_o0_got.download(g0));
        CHECK(compare_vec(g0, r0).cos > 0.9999);

        CHECK(launch_hc_write_read_rmsnorm_pair(d_s32.ptr, d_mix.ptr, d_ww.ptr, d_upd.ptr,
                                                d_rw0.ptr, d_n0.ptr, d_o0_ref.ptr,
                                                d_rw1.ptr, d_n1.ptr, d_o1_ref.ptr, N, D, eps, nullptr) &&
              launch_hc_write_read_rmsnorm_pair_bf16(d_s16.ptr, d_mix.ptr, d_ww.ptr, d_upd.ptr,
                                                     d_rw0.ptr, d_n0.ptr, d_o0_got.ptr,
                                                     d_rw1.ptr, d_n1.ptr, d_o1_got.ptr, N, D, eps, nullptr));
        HIP_OK(hipDeviceSynchronize());
        CHECK(d_o0_ref.download(r0) && d_o1_ref.download(r1) &&
              d_o0_got.download(g0) && d_o1_got.download(g1));
        const Metrics m0 = compare_vec(g0, r0);
        const Metrics m1 = compare_vec(g1, r1);
        CHECK(m0.finite && m0.cos > 0.9999 && m1.finite && m1.cos > 0.9999);

        // Verify NaN preservation in f32_to_bf16_rne (must never wrap 0x7FFFFFFF / 0x7F800001 into 0 or Inf)
        {
            std::vector<float> h_nan(8, 0.0f);
            const uint32_t nan_bits[4] = {0x7FFFFFFFu, 0xFFFFFFFFu, 0x7F800001u, 0xFF800001u};
            for (int i = 0; i < 4; ++i) std::memcpy(&h_nan[i], &nan_bits[i], 4);
            DevBuf<float> d_nan_in;
            DevBuf<uint16_t> d_nan_out;
            CHECK(d_nan_in.upload(h_nan) && d_nan_out.alloc(24));
            CHECK(launch_hc_init_streams_bf16(d_nan_in.ptr, d_nan_out.ptr, 1, 8, nullptr));
            HIP_OK(hipDeviceSynchronize());
            std::vector<uint16_t> got_nan;
            CHECK(d_nan_out.download(got_nan));
            for (int i = 0; i < 4; ++i) {
                CHECK((got_nan[i] & 0x7FFFu) > 0x7F80u);
            }
        }
        std::printf("  m52_hc_bf16_streams (all 5 ops + NaN, N=257, D=3072): cos0=%.8f cos1=%.8f\n", m0.cos, m1.cos);

        // (b) BF16 GDP conv1d_silu (tiled N=128, non-mult64 tiled N=65, tail N=12) bit-identical to FP32
        for (int nt : {128, 65, 12}) {
            const int qd = 256, kd = 768, vd = 384;
            const int ch = qd + kd + vd;
            std::vector<uint16_t> q16(static_cast<size_t>(nt) * qd), k16(static_cast<size_t>(nt) * kd),
                v16(static_cast<size_t>(nt) * vd);
            std::vector<float> q32(q16.size()), k32(k16.size()), v32(v16.size());
            std::vector<float> cw(static_cast<size_t>(ch) * 4u), st0(static_cast<size_t>(ch) * 3u);
            for (size_t i = 0; i < q16.size(); ++i) { q16[i] = f32_to_bf16(rand_f32(rng, -1.f, 1.f)); q32[i] = bf16_to_f32(q16[i]); }
            for (size_t i = 0; i < k16.size(); ++i) { k16[i] = f32_to_bf16(rand_f32(rng, -1.f, 1.f)); k32[i] = bf16_to_f32(k16[i]); }
            for (size_t i = 0; i < v16.size(); ++i) { v16[i] = f32_to_bf16(rand_f32(rng, -1.f, 1.f)); v32[i] = bf16_to_f32(v16[i]); }
            for (auto& v : cw) v = rand_f32(rng, -0.5f, 0.5f);
            for (auto& v : st0) v = rand_f32(rng, -1.f, 1.f);
            DevBuf<uint16_t> dq16, dk16, dv16;
            DevBuf<float> dq32, dk32, dv32, dcw, dst_ref, dst_got, dm_ref, dm_got;
            CHECK(dq16.upload(q16) && dk16.upload(k16) && dv16.upload(v16) &&
                  dq32.upload(q32) && dk32.upload(k32) && dv32.upload(v32) &&
                  dcw.upload(cw) && dst_ref.upload(st0) && dst_got.upload(st0) &&
                  dm_ref.alloc(static_cast<size_t>(nt) * ch) && dm_got.alloc(static_cast<size_t>(nt) * ch));
            CHECK(launch_gdp_conv1d_silu(dq32.ptr, dk32.ptr, dv32.ptr, dcw.ptr, dst_ref.ptr, dm_ref.ptr,
                                         nt, qd, kd, vd, 4, true, nullptr) &&
                  launch_gdp_conv1d_silu_bf16(dq16.ptr, dk16.ptr, dv16.ptr, dcw.ptr, dst_got.ptr, dm_got.ptr,
                                              nt, qd, kd, vd, 4, true, nullptr));
            HIP_OK(hipDeviceSynchronize());
            std::vector<float> mr, mg, sr, sg;
            CHECK(dm_ref.download(mr) && dm_got.download(mg) && dst_ref.download(sr) && dst_got.download(sg));
            CHECK(compare_vec(mg, mr).max_abs == 0.0 && compare_vec(sg, sr).max_abs == 0.0);
        }
        std::printf("  m52_gdp_conv1d_silu_bf16 (N=128 tiled, N=12 tail): exact\n");

        // (c) Pipelined BK=64 f16_linear and f16_linear_dual at N=257
        {
            const int M = 257, K = 3072, N1 = 512, N2a = 24, N2b = 72;
            std::vector<float> h_a(static_cast<size_t>(M) * K);
            std::vector<uint16_t> h_w1(static_cast<size_t>(N1) * K), h_w2(static_cast<size_t>(N2a + N2b) * K);
            for (auto& v : h_a) v = rand_f32(rng, -0.5f, 0.5f);
            for (auto& v : h_w1) v = f32_to_f16_bits(rand_f32(rng, -0.2f, 0.2f));
            for (auto& v : h_w2) v = f32_to_f16_bits(rand_f32(rng, -0.2f, 0.2f));
            DevBuf<float> da, do1, do2a, do2b;
            DevBuf<uint16_t> dw1, dw2;
            CHECK(da.upload(h_a) && dw1.upload(h_w1) && dw2.upload(h_w2) &&
                  do1.alloc(static_cast<size_t>(M) * N1) &&
                  do2a.alloc(static_cast<size_t>(M) * N2a) &&
                  do2b.alloc(static_cast<size_t>(M) * N2b));
            CHECK(launch_f16_linear(dw1.ptr, da.ptr, do1.ptr, M, K, N1, false, nullptr) &&
                  launch_f16_linear_dual(dw2.ptr, da.ptr, do2a.ptr, do2b.ptr, M, K, N2a, N2b, nullptr));
            HIP_OK(hipDeviceSynchronize());
            std::vector<float> g1, g2a, g2b;
            CHECK(do1.download(g1) && do2a.download(g2a) && do2b.download(g2b));
            // Spot-check first and last rows against CPU FP32 dot
            for (int row : {0, 127, 256}) {
                for (int c = 0; c < N1; c += 31) {
                    double s = 0.0;
                    for (int k = 0; k < K; ++k) s += static_cast<double>(h_a[row * K + k]) * f16_bits_to_f32(h_w1[c * K + k]);
                    CHECK(std::abs(g1[row * N1 + c] - s) < 2e-2);
                }
                for (int c = 0; c < N2a; ++c) {
                    double s = 0.0;
                    for (int k = 0; k < K; ++k) s += static_cast<double>(h_a[row * K + k]) * f16_bits_to_f32(h_w2[c * K + k]);
                    CHECK(std::abs(g2a[row * N2a + c] - s) < 2e-2);
                }
                for (int c = 0; c < N2b; ++c) {
                    double s = 0.0;
                    for (int k = 0; k < K; ++k) s += static_cast<double>(h_a[row * K + k]) * f16_bits_to_f32(h_w2[(N2a + c) * K + k]);
                    CHECK(std::abs(g2b[row * N2b + c] - s) < 2e-2);
                }
            }
            std::printf("  m52_f16_linear_bk64_wmma (N=257, K=3072, single+dual): ok\n");
            // Also verify 32x64x64 tile (out_dim <= 64, N >= 256) and add_to_y=true on BK=64.
            const int N_sm = 32;
            std::vector<uint16_t> h_wsm(static_cast<size_t>(N_sm) * K);
            for (auto& v : h_wsm) v = f32_to_f16_bits(rand_f32(rng, -0.2f, 0.2f));
            std::vector<float> h_init(static_cast<size_t>(M) * N_sm);
            for (auto& v : h_init) v = rand_f32(rng, -1.0f, 1.0f);
            DevBuf<uint16_t> dwsm;
            DevBuf<float> dosm;
            CHECK(dwsm.upload(h_wsm) && dosm.upload(h_init));
            CHECK(launch_f16_linear(dwsm.ptr, da.ptr, dosm.ptr, M, K, N_sm, true, nullptr));
            HIP_OK(hipDeviceSynchronize());
            std::vector<float> gsm;
            CHECK(dosm.download(gsm));
            for (int row : {0, 127, 256}) {
                for (int c = 0; c < N_sm; c += 7) {
                    double s = h_init[row * N_sm + c];
                    for (int k = 0; k < K; ++k) {
                        s += static_cast<double>(h_a[row * K + k]) * f16_bits_to_f32(h_wsm[c * K + k]);
                    }
                    CHECK(std::abs(gsm[row * N_sm + c] - s) < 2e-2);
                }
            }
            std::printf("  m55_f16_linear_32x64x64_add (N=257, out=32, add_to_y=true): ok\n");
        }

        // (c2) M5.5 edge cases: GDP chunkwise partial tail (N=21), indexer causal skip, MQA all--1 skip
        {
            const int N = 21, H = 2, D = 128, V = 64, P = 3;
            const int ch = H * D + H * P * D + H * P * V;
            std::vector<float> mix(static_cast<size_t>(N) * ch), alpha(static_cast<size_t>(N) * H),
                beta(static_cast<size_t>(N) * H * P), sa(H), dt(H), ssm0(static_cast<size_t>(H) * D * V);
            for (auto& v : mix) v = rand_f32(rng, -0.4f, 0.4f);
            for (auto& v : alpha) v = rand_f32(rng, -1.0f, 1.0f);
            for (auto& v : beta) v = rand_f32(rng, -1.0f, 1.0f);
            for (auto& v : sa) v = -std::exp(rand_f32(rng, -2.0f, 0.0f));
            for (auto& v : dt) v = rand_f32(rng, -1.0f, 1.0f);
            for (auto& v : ssm0) v = rand_f32(rng, -0.2f, 0.2f);
            DevBuf<float> dmix, da, db, dsa, ddt, dssm_ref, dssm_got, do_ref, do_got;
            DevBuf<float> du, dg;
            DevBuf<uint16_t> dw, dkt, dqd, daqk;
            const size_t hc = static_cast<size_t>(H) * 2u;
            CHECK(dmix.upload(mix) && da.upload(alpha) && db.upload(beta) && dsa.upload(sa) &&
                  ddt.upload(dt) && dssm_ref.upload(ssm0) && dssm_got.upload(ssm0) &&
                  do_ref.alloc(static_cast<size_t>(N) * H * V) &&
                  do_got.alloc(static_cast<size_t>(N) * H * V) &&
                  du.alloc(hc * 48u * 64u) && dw.alloc(hc * 48u * 128u) &&
                  dkt.alloc(hc * 128u * 48u) && dqd.alloc(hc * 16u * 128u) &&
                  daqk.alloc(hc * 16u * 48u) && dg.alloc(hc));
            GdpChunkScratch sc{du.ptr, dw.ptr, dkt.ptr, dqd.ptr, daqk.ptr, dg.ptr, 2};
            CHECK(launch_gdp_recurrence(dmix.ptr, da.ptr, db.ptr, dsa.ptr, ddt.ptr,
                                        dssm_ref.ptr, do_ref.ptr, N, H, D, V, P, -8.0f, true, nullptr) &&
                  launch_gdp_recurrence(dmix.ptr, da.ptr, db.ptr, dsa.ptr, ddt.ptr,
                                        dssm_got.ptr, do_got.ptr, N, H, D, V, P, -8.0f, true, nullptr,
                                        nullptr, &sc));
            HIP_OK(hipDeviceSynchronize());
            std::vector<float> oref, ogot, sref, sgot;
            CHECK(do_ref.download(oref) && do_got.download(ogot) &&
                  dssm_ref.download(sref) && dssm_got.download(sgot));
            CHECK(compare_vec(ogot, oref).cos > 0.9999 && compare_vec(sgot, sref).cos > 0.9999);

            // MQA FP8 all--1 tile skip (row 0: all -1 -> out == 0; row 1: first 64 = -1, next valid)
            const int n_tok = 2, n_h = 16, hd = 256, kv_len = 96, topk = 128;
            std::vector<float> hq(static_cast<size_t>(n_tok) * n_h * hd),
                hk(static_cast<size_t>(kv_len) * hd), hv(static_cast<size_t>(kv_len) * hd);
            for (auto& v : hq) v = rand_f32(rng, -0.5f, 0.5f);
            for (auto& v : hk) v = rand_f32(rng, -0.5f, 0.5f);
            for (auto& v : hv) v = rand_f32(rng, -0.5f, 0.5f);
            std::vector<int32_t> hidx(static_cast<size_t>(n_tok) * topk, -1);
            for (int j = 64; j < 80; ++j) hidx[topk + j] = j - 64;
            DevBuf<float> dmq, dmk, dmv, dmo;
            DevBuf<uint8_t> dkv_fp8;
            DevBuf<int32_t> didx;
            CHECK(dmq.upload(hq) && dmk.upload(hk) && dmv.upload(hv) &&
                  dmo.alloc(hq.size()) && dkv_fp8.alloc(static_cast<size_t>(kv_len) * 528u) &&
                  didx.upload(hidx));
            CHECK(launch_kv_cache_append_fp8(dmk.ptr, dmv.ptr, dkv_fp8.ptr, 0, kv_len, hd, nullptr));
            CHECK(launch_mqa_attention_fp8(dmq.ptr, dkv_fp8.ptr, didx.ptr, dmo.ptr,
                                           0, n_tok, n_h, hd, topk, 1.0f / std::sqrt(float(hd)),
                                           nullptr, nullptr));
            HIP_OK(hipDeviceSynchronize());
            std::vector<float> gout;
            CHECK(dmo.download(gout));
            for (int i = 0; i < n_h * hd; ++i) CHECK(gout[i] == 0.0f);
            bool any_nz = false;
            for (int i = 0; i < n_h * hd; ++i) {
                CHECK(std::isfinite(gout[n_h * hd + i]));
                if (gout[n_h * hd + i] != 0.0f) any_nz = true;
            }
            CHECK(any_nz);

            // Indexer FP8 causal early-out (pos0=0, n=64, stride=128 -> upper half k >= 64 skipped)
            const int in_n = 64, in_h = 4, in_d = 128, in_stride = 128;
            std::vector<float> hiq(static_cast<size_t>(in_n) * in_h * in_d),
                hiw(static_cast<size_t>(in_n) * in_h), hik(static_cast<size_t>(in_stride) * in_d);
            for (auto& v : hiq) v = rand_f32(rng, -0.5f, 0.5f);
            for (auto& v : hiw) v = rand_f32(rng, 0.1f, 0.5f);
            for (auto& v : hik) v = rand_f32(rng, -0.5f, 0.5f);
            DevBuf<float> diq, diw, dik, dsc;
            DevBuf<uint8_t> dik_fp8;
            CHECK(diq.upload(hiq) && diw.upload(hiw) && dik.upload(hik) &&
                  dik_fp8.alloc(static_cast<size_t>(in_stride) * 132u) &&
                  dsc.alloc(static_cast<size_t>(in_n) * in_stride));
            CHECK(launch_idx_cache_append_fp8(dik.ptr, dik_fp8.ptr, 0, in_stride, in_d, nullptr));
            CHECK(launch_indexer_scores_fp8(diq.ptr, diw.ptr, dik_fp8.ptr, dsc.ptr,
                                            0, in_n, in_h, in_d, in_stride, nullptr, true));
            HIP_OK(hipDeviceSynchronize());
            std::vector<float> sc_got;
            CHECK(dsc.download(sc_got));
            for (int r = 0; r < in_n; ++r) {
                for (int c = 0; c < in_stride; ++c) {
                    const float v = sc_got[static_cast<size_t>(r) * in_stride + c];
                    if (c > r) CHECK(v == -FLT_MAX);
                    else CHECK(std::isfinite(v) && v > -FLT_MAX);
                }
            }
            std::printf("  m55_gdp_tail21_mqa_neg1_and_idx_causal: ok\n");
        }

        // (d) M5.3: launch_set_ptr + indirect GDP conv1d/recurrence shared HIP graph across 2 sessions
        {
            const int N = 3, H = 4, D = 128, V = 64, P = 3;
            const int qd = H * D, kd = H * P * D, vd = H * P * V;
            const int ch = qd + kd + vd;
            const size_t conv_elems = 3u * ch;
            const size_t conv_stride = (conv_elems + 63u) & ~size_t(63u);
            const size_t ssm_elems = static_cast<size_t>(H) * D * V;
            const size_t ssm_stride = (ssm_elems + 63u) & ~size_t(63u);
            const size_t blob_floats = conv_stride + ssm_stride;

            std::vector<float> q(static_cast<size_t>(N) * qd), k(static_cast<size_t>(N) * kd),
                v(static_cast<size_t>(N) * vd), cw(static_cast<size_t>(ch) * 4u),
                alpha(static_cast<size_t>(N) * H), beta(static_cast<size_t>(N) * H * P),
                sa(H), dt(H);
            std::vector<float> blob_a(blob_floats, 0.0f), blob_b(blob_floats, 0.0f);
            for (auto& x : q) x = rand_f32(rng, -0.5f, 0.5f);
            for (auto& x : k) x = rand_f32(rng, -0.5f, 0.5f);
            for (auto& x : v) x = rand_f32(rng, -0.5f, 0.5f);
            for (auto& x : cw) x = rand_f32(rng, -0.3f, 0.3f);
            for (auto& x : alpha) x = rand_f32(rng, -1.0f, 1.0f);
            for (auto& x : beta) x = rand_f32(rng, -1.0f, 1.0f);
            for (auto& x : sa) x = -std::exp(rand_f32(rng, -2.0f, 0.0f));
            for (auto& x : dt) x = rand_f32(rng, -1.0f, 1.0f);
            for (size_t i = 0; i < conv_elems; ++i) {
                blob_a[i] = rand_f32(rng, -0.5f, 0.5f);
                blob_b[i] = rand_f32(rng, -0.5f, 0.5f);
            }
            for (size_t i = 0; i < ssm_elems; ++i) {
                blob_a[conv_stride + i] = rand_f32(rng, -0.2f, 0.2f);
                blob_b[conv_stride + i] = rand_f32(rng, -0.2f, 0.2f);
            }

            DevBuf<float> dq, dk, dv, dcw, dalpha, dbeta, dsa, ddt, dmix, dout_a, dout_b, dout_ref;
            DevBuf<float> dblob_a, dblob_b, dblob_a_ref, dblob_b_ref;
            DevBuf<float*> dptr;
            CHECK(dq.upload(q) && dk.upload(k) && dv.upload(v) && dcw.upload(cw) &&
                  dalpha.upload(alpha) && dbeta.upload(beta) && dsa.upload(sa) && ddt.upload(dt) &&
                  dmix.alloc(static_cast<size_t>(N) * ch) &&
                  dout_a.alloc(static_cast<size_t>(N) * H * V) &&
                  dout_b.alloc(static_cast<size_t>(N) * H * V) &&
                  dout_ref.alloc(static_cast<size_t>(N) * H * V) &&
                  dblob_a.upload(blob_a) && dblob_b.upload(blob_b) &&
                  dblob_a_ref.upload(blob_a) && dblob_b_ref.upload(blob_b) && dptr.alloc(1));

            hipStream_t s = nullptr;
            hipGraph_t g = nullptr;
            hipGraphExec_t ex = nullptr;
            HIP_OK(hipStreamCreate(&s));
            HIP_OK(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
            CHECK(launch_gdp_conv1d_silu(dq.ptr, dk.ptr, dv.ptr, dcw.ptr, nullptr, dmix.ptr,
                                         N, qd, kd, vd, 4, true, s, nullptr, nullptr, dptr.ptr, 0u));
            CHECK(launch_gdp_recurrence(dmix.ptr, dalpha.ptr, dbeta.ptr, dsa.ptr, ddt.ptr,
                                        nullptr, dout_a.ptr, N, H, D, V, P, -8.0f, true, s,
                                        nullptr, nullptr, false, nullptr, nullptr,
                                        dptr.ptr, conv_stride));
            HIP_OK(hipStreamEndCapture(s, &g));
            HIP_OK(hipGraphInstantiate(&ex, g, nullptr, nullptr, 0));
            HIP_OK(hipGraphDestroy(g));

            // Interleaved replay: A -> B -> A using ONE shared graph!
            CHECK(launch_set_ptr(dptr.ptr, dblob_a.ptr, s));
            HIP_OK(hipGraphLaunch(ex, s));
            CHECK(launch_set_ptr(dptr.ptr, dblob_b.ptr, s));
            HIP_OK(hipGraphLaunch(ex, s));
            HIP_OK(hipMemcpyAsync(dout_b.ptr, dout_a.ptr,
                                  static_cast<size_t>(N) * H * V * sizeof(float),
                                  hipMemcpyDeviceToDevice, s));
            CHECK(launch_set_ptr(dptr.ptr, dblob_a.ptr, s));
            HIP_OK(hipGraphLaunch(ex, s));
            HIP_OK(hipStreamSynchronize(s));
            HIP_OK(hipGraphExecDestroy(ex));
            HIP_OK(hipStreamDestroy(s));

            // Direct reference: A (twice) and B (once)
            CHECK(launch_gdp_conv1d_silu(dq.ptr, dk.ptr, dv.ptr, dcw.ptr, dblob_a_ref.ptr, dmix.ptr,
                                         N, qd, kd, vd, 4, true, nullptr));
            CHECK(launch_gdp_recurrence(dmix.ptr, dalpha.ptr, dbeta.ptr, dsa.ptr, ddt.ptr,
                                        dblob_a_ref.ptr + conv_stride, dout_ref.ptr, N, H, D, V, P,
                                        -8.0f, true, nullptr));
            CHECK(launch_gdp_conv1d_silu(dq.ptr, dk.ptr, dv.ptr, dcw.ptr, dblob_a_ref.ptr, dmix.ptr,
                                         N, qd, kd, vd, 4, true, nullptr));
            CHECK(launch_gdp_recurrence(dmix.ptr, dalpha.ptr, dbeta.ptr, dsa.ptr, ddt.ptr,
                                        dblob_a_ref.ptr + conv_stride, dout_ref.ptr, N, H, D, V, P,
                                        -8.0f, true, nullptr));
            HIP_OK(hipDeviceSynchronize());
            std::vector<float> ga, ra, ba_g, ba_r, gb, rb, bb_g, bb_r;
            CHECK(dout_a.download(ga) && dout_ref.download(ra) &&
                  dblob_a.download(ba_g) && dblob_a_ref.download(ba_r));
            CHECK(compare_vec(ga, ra).max_abs == 0.0 && compare_vec(ba_g, ba_r).max_abs == 0.0);

            CHECK(launch_gdp_conv1d_silu(dq.ptr, dk.ptr, dv.ptr, dcw.ptr, dblob_b_ref.ptr, dmix.ptr,
                                         N, qd, kd, vd, 4, true, nullptr));
            CHECK(launch_gdp_recurrence(dmix.ptr, dalpha.ptr, dbeta.ptr, dsa.ptr, ddt.ptr,
                                        dblob_b_ref.ptr + conv_stride, dout_ref.ptr, N, H, D, V, P,
                                        -8.0f, true, nullptr));
            HIP_OK(hipDeviceSynchronize());
            CHECK(dout_b.download(gb) && dout_ref.download(rb) &&
                  dblob_b.download(bb_g) && dblob_b_ref.download(bb_r));
            CHECK(compare_vec(gb, rb).max_abs == 0.0 && compare_vec(bb_g, bb_r).max_abs == 0.0);
            std::printf("  m53_shared_graph_indirect_gdp_blob (A->B->A interleaved): exact\n");
        }
    }

    return true;
}

// The streamed RDMA AllReduce launcher must reject argument sets that could make the kernel touch
// rail-1 slots it was not given, run with fewer than 4 staging slots or misaligned staging. The
// doorbell's abort flag is set, so a launch that is (rightly or wrongly) accepted exits at once.
bool test_rdma_stream_launch_validation() {
    constexpr uint32_t kSlotBytes = 2048u;
    constexpr uint32_t kElems = 4096u;
    void* host_mem = nullptr;
    const size_t staging_bytes = 4u * 4u * kSlotBytes;  // send0, recv0, send1, recv1 x 4 slots
    if (hipHostMalloc(&host_mem, staging_bytes + 4096u,
                      hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess) {
        std::fprintf(stderr, "FAIL rdma stream validation: hipHostMalloc\n");
        return false;
    }
    std::memset(host_mem, 0, staging_bytes + 4096u);
    uint8_t* staging = static_cast<uint8_t*>(host_mem);
    auto* doorbell = reinterpret_cast<RdmaDoorbell*>(staging + staging_bytes);
    auto* ctl = reinterpret_cast<RdmaStreamCtl*>(staging + staging_bytes + 1024u);
    doorbell->abort_flag = 1u;
    void* dev_doorbell = nullptr;
    float* d_buf = nullptr;
    if (hipHostGetDevicePointer(&dev_doorbell, host_mem, 0) != hipSuccess ||
        hipMalloc(&d_buf, kElems * sizeof(float)) != hipSuccess) {
        std::fprintf(stderr, "FAIL rdma stream validation: device pointers\n");
        (void)hipHostFree(host_mem);
        return false;
    }
    uint8_t* dev_staging = static_cast<uint8_t*>(dev_doorbell);
    auto base = [&]() {
        RdmaStreamArgs a{};
        a.buf_a = d_buf;
        a.n_a = kElems;
        a.send0 = dev_staging;
        a.recv0 = dev_staging + 4u * kSlotBytes;
        a.slot_bytes0 = kSlotBytes;
        a.slot_mask = 3u;
        a.chunk_elems = kSlotBytes / 2u;  // BF16 wire
        a.rail0_max_elems = kSlotBytes / 2u;
        a.n_chunks = kElems / a.chunk_elems;
        a.ctl = reinterpret_cast<RdmaStreamCtl*>(dev_staging + staging_bytes + 1024u);
        a.doorbell = reinterpret_cast<RdmaDoorbell*>(dev_staging + staging_bytes);
        return a;
    };
    auto with_rail1 = [&](RdmaStreamArgs a) {
        a.send1 = dev_staging + 8u * kSlotBytes;
        a.recv1 = dev_staging + 12u * kSlotBytes;
        a.slot_bytes1 = kSlotBytes;
        a.stripe_min_elems = 256u;
        return a;
    };
    struct Case {
        const char* name;
        RdmaStreamArgs args;
        bool expect;
    };
    std::vector<Case> cases;
    cases.push_back({"single rail", base(), true});
    cases.push_back({"two rails, striped", with_rail1(base()), true});
    {
        RdmaStreamArgs a = base();
        a.stripe_min_elems = 256u;  // striping without rail-1 slots
        cases.push_back({"stripe without rail 1", a, false});
    }
    {
        RdmaStreamArgs a = with_rail1(base());
        a.slot_bytes1 = 0u;
        cases.push_back({"rail-1 slots too small", a, false});
    }
    {
        RdmaStreamArgs a = base();
        a.slot_mask = 1u;
        cases.push_back({"two slots", a, false});
    }
    {
        RdmaStreamArgs a = base();
        a.slot_mask = 0xFFFFFFFFu;
        cases.push_back({"slot mask wraps", a, false});
    }
    {
        RdmaStreamArgs a = base();
        a.chunk_elems *= 2u;  // overflows rail 0 with no striping configured
        a.n_chunks = kElems / a.chunk_elems;
        cases.push_back({"chunk exceeds rail 0", a, false});
    }
    {
        RdmaStreamArgs a = with_rail1(base());
        a.chunk_elems *= 4u;  // more than both rails hold
        a.n_chunks = kElems / a.chunk_elems;
        cases.push_back({"chunk exceeds both rails", a, false});
    }
    {
        RdmaStreamArgs a = base();
        a.send0 += 1;
        cases.push_back({"misaligned send slot", a, false});
    }
    {
        RdmaStreamArgs a = base();
        a.n_chunks += 1u;
        cases.push_back({"chunk count mismatch", a, false});
    }
    bool ok = true;
    for (const Case& c : cases) {
        const bool got = launch_rdma_allreduce_stream(c.args, true, nullptr);
        if (got != c.expect) {
            std::fprintf(stderr, "FAIL rdma stream validation: %s (accepted=%d)\n", c.name,
                         got ? 1 : 0);
            ok = false;
        }
    }
    if (hipDeviceSynchronize() != hipSuccess) {
        std::fprintf(stderr, "FAIL rdma stream validation: aborted launches did not exit\n");
        ok = false;
    }
    (void)ctl;
    (void)hipFree(d_buf);
    (void)hipHostFree(host_mem);
    if (ok) std::printf("PASS rdma stream launch validation (%zu cases)\n", cases.size());
    return ok;
}

// Runs launch_min_p_candidates on n_rows rows of h (row_stride floats apart) for each cap and
// checks the counts, every written entry and, where the count fits the cap, the exact set.
bool min_p_cands_case(const char* name,
                      const std::vector<float>& h,
                      int vocab,
                      size_t row_stride,
                      int n_rows,
                      const MinPRows& rows,
                      uint32_t id_base,
                      std::initializer_list<uint32_t> caps) {
    uint32_t max_cap = 0u;
    for (uint32_t cap : caps) max_cap = std::max(max_cap, cap);
    DevBuf<float> d_logits;
    DevBuf<MinPCand> d_out;
    CHECK(d_logits.upload(h) && d_out.alloc(static_cast<size_t>(n_rows) * (max_cap + 1u)));
    for (uint32_t cap : caps) {
        const size_t entries = static_cast<size_t>(n_rows) * (cap + 1u);
        HIP_OK(hipMemset(d_out.ptr, 0, entries * sizeof(MinPCand)));
        CHECK(launch_min_p_candidates(d_logits.ptr, vocab, row_stride, n_rows, rows, id_base, cap,
                                      d_out.ptr, nullptr));
        HIP_OK(hipDeviceSynchronize());
        std::vector<MinPCand> out(entries);
        HIP_OK(hipMemcpy(out.data(), d_out.ptr, entries * sizeof(MinPCand), hipMemcpyDeviceToHost));
        for (int r = 0; r < n_rows; ++r) {
            const float* hr = h.data() + static_cast<size_t>(r) * row_stride;
            std::vector<uint32_t> want;
            for (int i = 0; i < vocab; ++i) {
                if ((!std::isnan(hr[i]) && hr[i] >= rows.thresh[r]) || i == rows.force[r]) {
                    want.push_back(id_base + static_cast<uint32_t>(i));
                }
            }
            const MinPCand* blk = out.data() + static_cast<size_t>(r) * (cap + 1u);
            const uint32_t count = blk[0].id;
            if (count != want.size()) {
                std::fprintf(stderr, "FAIL min_p candidates %s: row %d count %u, want %zu (cap=%u)\n",
                             name, r, count, want.size(), cap);
                return false;
            }
            std::vector<uint32_t> got;
            for (uint32_t k = 0; k < std::min(count, cap); ++k) {
                const MinPCand& c = blk[1 + k];
                // The ID range first: a counted slot that was never written holds ID 0.
                if (c.id < id_base || c.id - id_base >= static_cast<uint32_t>(vocab)) {
                    std::fprintf(stderr, "FAIL min_p candidates %s: row %d entry %u out of range\n",
                                 name, r, c.id);
                    return false;
                }
                const float v = hr[c.id - id_base];
                if (std::memcmp(&v, &c.logit, sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL min_p candidates %s: row %d entry %u wrong logit\n",
                                 name, r, c.id);
                    return false;
                }
                got.push_back(c.id);
            }
            std::sort(got.begin(), got.end());
            if (std::adjacent_find(got.begin(), got.end()) != got.end()) {
                std::fprintf(stderr, "FAIL min_p candidates %s: row %d duplicate entries\n", name, r);
                return false;
            }
            if (count <= cap ? got != want
                             : !std::includes(want.begin(), want.end(), got.begin(), got.end())) {
                std::fprintf(stderr, "FAIL min_p candidates %s: row %d wrong candidates (cap=%u)\n",
                             name, r, cap);
                return false;
            }
        }
    }
    return true;
}

// launch_min_p_candidates: exact candidate set per row (logit >= threshold, never NaN, plus the
// forced index), counts beyond the cap, odd and small vocabularies with a wider row stride, and
// argument checks.
bool test_min_p_candidates() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    MinPRows rows{};
    auto reset_rows = [&]() {
        for (int r = 0; r < kMinPMaxRows; ++r) {
            rows.thresh[r] = 0.0f;
            rows.force[r] = -1;
        }
    };

    // 1. All eight rows of an odd-sized vocabulary with a wider stride; the padding between
    // rows lies above every threshold and must never be read.
    {
        constexpr int kVocab = 100003;
        constexpr size_t kStride = 100008u;
        constexpr int kRows = kMinPMaxRows;
        uint64_t seed = 0x31337ull;
        std::vector<float> h(kStride * kRows, 50.0f);
        auto at = [&](int r, int i) -> float& { return h[static_cast<size_t>(r) * kStride + i]; };
        for (int r = 0; r < kRows; ++r) {
            for (int i = 0; i < kVocab; ++i) at(r, i) = rand_f32(seed, -10.0f, 10.0f);
        }
        reset_rows();
        // Row 0: few candidates, a NaN above the threshold, an entry exactly at it, the last
        // entry, and a forced index.
        rows.thresh[0] = 9.9f;
        at(0, 17) = nan;
        at(0, 18) = 9.9f;
        at(0, kVocab - 1) = 9.95f;
        rows.force[0] = 12345;
        // Row 1: about 3500 candidates: the exact set fits cap 4096, cap 64 overflows.
        rows.thresh[1] = 9.3f;
        // Row 2: nothing but the forced index, which lies below the threshold.
        rows.thresh[2] = 100.0f;
        rows.force[2] = 0;
        // Row 3: about 25000 candidates, more than either cap.
        rows.thresh[3] = 5.0f;
        // Row 4: the forced index also passes the threshold (kept once).
        rows.thresh[4] = 9.9f;
        at(4, 7) = 9.99f;
        rows.force[4] = 7;
        // Row 5: the forced index holds NaN and is kept all the same.
        rows.thresh[5] = 9.9f;
        at(5, 99) = nan;
        rows.force[5] = 99;
        // Row 6: threshold -inf keeps every entry but the NaN ones, -inf entries included.
        rows.thresh[6] = -inf;
        for (int i = 0; i < kVocab; i += 7) at(6, i) = nan;
        for (int i = 3; i < kVocab; i += 11) at(6, i) = -inf;
        // Row 7: all NaN but one entry; a force index past the row keeps nothing extra.
        rows.thresh[7] = 2.0f;
        for (int i = 0; i < kVocab; ++i) at(7, i) = nan;
        at(7, 50000) = 3.0f;
        rows.force[7] = kVocab + 5;
        CHECK(min_p_cands_case("8 rows", h, kVocab, kStride, kRows, rows, 131072u, {4096u, 64u}));
        // The same rows one at a time (n_rows = 1, another ID base).
        for (int r = 0; r < kRows; ++r) {
            MinPRows one{};
            one.thresh[0] = rows.thresh[r];
            one.force[0] = rows.force[r];
            std::vector<float> row(h.begin() + static_cast<std::ptrdiff_t>(r * kStride),
                                   h.begin() + static_cast<std::ptrdiff_t>((r + 1) * kStride));
            CHECK(min_p_cands_case("single row", row, kVocab, kStride, 1, one, 7u, {4096u}));
        }
    }
    // 2. Vocabularies smaller than a block and than a wave.
    {
        uint64_t seed = 0x5151ull;
        std::vector<float> h(2u * 40u, 50.0f);
        for (size_t r = 0; r < 2u; ++r) {
            for (size_t i = 0; i < 37u; ++i) h[r * 40u + i] = rand_f32(seed, -1.0f, 1.0f);
        }
        reset_rows();
        rows.thresh[0] = 0.0f;  // about half of the row: overflows cap 8
        rows.thresh[1] = 100.0f;
        rows.force[1] = 36;     // the last entry
        CHECK(min_p_cands_case("vocab 37", h, 37, 40u, 2, rows, 0u, {8u, 64u}));
        std::vector<float> tiny = {0.5f, -2.0f, nan, 0.25f, -0.5f};
        reset_rows();
        rows.thresh[0] = -1.0f;
        CHECK(min_p_cands_case("vocab 5", tiny, 5, 5u, 1, rows, 1000u, {1u, 8u}));
    }
    // 3. Argument checks; IDs up to 2^32 - 1 are fine, one more is not.
    {
        DevBuf<float> d_logits;
        DevBuf<MinPCand> d_out;
        CHECK(d_logits.upload(std::vector<float>(64, 0.0f)) && d_out.alloc(64u));
        reset_rows();
        const float* lg = d_logits.ptr;
        MinPCand* o = d_out.ptr;
        CHECK(!launch_min_p_candidates(lg, 16, 16, kMinPMaxRows + 1, rows, 0u, 4u, o, nullptr));
        CHECK(!launch_min_p_candidates(lg, 16, 16, 0, rows, 0u, 4u, o, nullptr));
        CHECK(!launch_min_p_candidates(lg, 16, 15, 1, rows, 0u, 4u, o, nullptr));
        CHECK(!launch_min_p_candidates(lg, 16, 16, 1, rows, 0u, 0u, o, nullptr));
        CHECK(!launch_min_p_candidates(nullptr, 16, 16, 1, rows, 0u, 4u, o, nullptr));
        CHECK(!launch_min_p_candidates(lg, 16, 16, 1, rows, 0u, 4u, nullptr, nullptr));
        CHECK(!launch_min_p_candidates(lg, 0, 16, 1, rows, 0u, 4u, o, nullptr));
        CHECK(!launch_min_p_candidates(lg, -1, 16, 1, rows, 0u, 4u, o, nullptr));
        CHECK(!launch_min_p_candidates(lg, 16, 16, 1, rows, 0xFFFFFFF1u, 4u, o, nullptr));
        HIP_OK(hipMemset(o, 0, 5u * sizeof(MinPCand)));
        CHECK(launch_min_p_candidates(lg, 16, 16, 1, rows, 0xFFFFFFF0u, 4u, o, nullptr));
        HIP_OK(hipDeviceSynchronize());
    }
    std::printf("PASS min_p sampling candidates (8 rows, small vocabularies, cap overflow, args)\n");
    return true;
}

// NemoChonk-Flash shapes (M7.2): BF16 token embedding at D=5632, BF16 hyper-connection streams at
// D=5632 (6 float4 per thread) against the FP32 path, and the lightning indexer with 8 heads.
bool test_flash_shapes() {
    uint64_t rng = 0x5A5A0F0F12345678ull;
    auto f32_to_bf16 = [](float f) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &f, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        return static_cast<uint16_t>(u >> 16);
    };
    auto bf16_to_f32 = [](uint16_t h) -> float {
        uint32_t u = static_cast<uint32_t>(h) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, 4);
        return f;
    };

    // (a) BF16 embedding lookup, exact, including an out-of-range id (reads zeros).
    {
        const uint32_t V = 64, D = 5632;
        std::vector<uint16_t> table(static_cast<size_t>(V) * D);
        for (auto& v : table) v = f32_to_bf16(rand_f32(rng, -2.0f, 2.0f));
        spule::loader::TensorView tv;
        tv.name = "embed_tokens.weight";
        tv.dtype = spule::loader::DType::BF16;
        tv.shape = {static_cast<int64_t>(V), static_cast<int64_t>(D)};
        tv.data = reinterpret_cast<const uint8_t*>(table.data());
        tv.nbytes = table.size() * sizeof(uint16_t);
        Exl3EmbedGpu emb;
        std::string err;
        CHECK(upload_bf16_embed(tv, V, D, nullptr, emb, err));
        const std::vector<uint32_t> ids = {0u, 63u, 5u, 64u, 17u};
        DevBuf<uint32_t> d_ids;
        DevBuf<float> d_out;
        CHECK(d_ids.upload(ids) && d_out.alloc(ids.size() * D));
        HIP_OK(launch_exl3_embed_lookup(emb, d_ids.ptr, static_cast<uint32_t>(ids.size()), d_out.ptr, nullptr));
        HIP_OK(hipDeviceSynchronize());
        std::vector<float> got;
        CHECK(d_out.download(got));
        for (size_t t = 0; t < ids.size(); ++t) {
            for (uint32_t c = 0; c < D; ++c) {
                const float want = ids[t] < V ? bf16_to_f32(table[static_cast<size_t>(ids[t]) * D + c]) : 0.0f;
                CHECK(got[t * D + c] == want);
            }
        }
        tv.shape[1] = 5630;  // wrong shape is refused
        CHECK(!upload_bf16_embed(tv, V, D, nullptr, emb, err));
        CHECK(emb.d_bf16 != nullptr);  // a refused table leaves the loaded embedding in place
        std::printf("  flash_bf16_embed (V=64, D=5632, out-of-range id): exact\n");
    }

    // (b) BF16 HC streams at D=5632 against the FP32 streams (both kVec=6 since M7.3; the FP32 path
    //     is checked against a CPU reference in (d)).
    {
        const int N = 33;
        const int D = 5632;
        const float eps = 1e-5f;
        std::vector<float> h_x(static_cast<size_t>(N) * D), h_upd(static_cast<size_t>(N) * D);
        std::vector<float> h_rw0(3), h_rw1(3), h_ww(3), h_mix(9), h_n0(D), h_n1(D);
        for (auto& v : h_x) v = rand_f32(rng, -1.0f, 1.0f);
        for (auto& v : h_upd) v = rand_f32(rng, -0.5f, 0.5f);
        for (auto& v : h_rw0) v = rand_f32(rng, 0.1f, 0.8f);
        for (auto& v : h_rw1) v = rand_f32(rng, 0.1f, 0.8f);
        for (auto& v : h_ww) v = rand_f32(rng, 0.1f, 0.8f);
        for (auto& v : h_mix) v = rand_f32(rng, -0.3f, 0.6f);
        for (auto& v : h_n0) v = rand_f32(rng, 0.5f, 1.5f);
        for (auto& v : h_n1) v = rand_f32(rng, 0.5f, 1.5f);
        DevBuf<float> d_x, d_upd, d_s32, d_rw0, d_rw1, d_ww, d_mix, d_n0, d_n1;
        DevBuf<float> d_o0_ref, d_o1_ref, d_o0_got, d_o1_got;
        DevBuf<uint16_t> d_s16;
        CHECK(d_x.upload(h_x) && d_upd.upload(h_upd) && d_s32.alloc(static_cast<size_t>(N) * 3u * D) &&
              d_s16.alloc(static_cast<size_t>(N) * 3u * D) && d_rw0.upload(h_rw0) && d_rw1.upload(h_rw1) &&
              d_ww.upload(h_ww) && d_mix.upload(h_mix) && d_n0.upload(h_n0) && d_n1.upload(h_n1) &&
              d_o0_ref.alloc(h_x.size()) && d_o1_ref.alloc(h_x.size()) &&
              d_o0_got.alloc(h_x.size()) && d_o1_got.alloc(h_x.size()));
        CHECK(launch_hc_init_streams(d_x.ptr, d_s32.ptr, N, D, nullptr) &&
              launch_hc_init_streams_bf16(d_x.ptr, d_s16.ptr, N, D, nullptr));
        std::vector<float> r0, r1, g0, g1;
        CHECK(launch_hc_read_rmsnorm(d_s32.ptr, d_rw0.ptr, d_n0.ptr, d_o0_ref.ptr, N, D, eps, nullptr) &&
              launch_hc_read_rmsnorm_bf16(d_s16.ptr, d_rw0.ptr, d_n0.ptr, d_o0_got.ptr, N, D, eps, nullptr));
        HIP_OK(hipDeviceSynchronize());
        CHECK(d_o0_ref.download(r0) && d_o0_got.download(g0));
        CHECK(compare_vec(g0, r0).finite && compare_vec(g0, r0).cos > 0.9999);
        CHECK(launch_hc_read_rmsnorm_pair(d_s32.ptr, d_rw0.ptr, d_n0.ptr, d_o0_ref.ptr,
                                          d_rw1.ptr, d_n1.ptr, d_o1_ref.ptr, N, D, eps, nullptr) &&
              launch_hc_read_rmsnorm_pair_bf16(d_s16.ptr, d_rw0.ptr, d_n0.ptr, d_o0_got.ptr,
                                               d_rw1.ptr, d_n1.ptr, d_o1_got.ptr, N, D, eps, nullptr));
        HIP_OK(hipDeviceSynchronize());
        CHECK(d_o0_ref.download(r0) && d_o1_ref.download(r1) && d_o0_got.download(g0) && d_o1_got.download(g1));
        CHECK(compare_vec(g0, r0).cos > 0.9999 && compare_vec(g1, r1).cos > 0.9999);
        CHECK(launch_hc_write_read_rmsnorm(d_s32.ptr, d_mix.ptr, d_ww.ptr, d_upd.ptr,
                                           d_rw0.ptr, d_n0.ptr, d_o0_ref.ptr, N, D, eps, nullptr) &&
              launch_hc_write_read_rmsnorm_bf16(d_s16.ptr, d_mix.ptr, d_ww.ptr, d_upd.ptr,
                                                d_rw0.ptr, d_n0.ptr, d_o0_got.ptr, N, D, eps, nullptr));
        HIP_OK(hipDeviceSynchronize());
        CHECK(d_o0_ref.download(r0) && d_o0_got.download(g0));
        CHECK(compare_vec(g0, r0).cos > 0.9999);
        CHECK(launch_hc_write_read_rmsnorm_pair(d_s32.ptr, d_mix.ptr, d_ww.ptr, d_upd.ptr,
                                                d_rw0.ptr, d_n0.ptr, d_o0_ref.ptr,
                                                d_rw1.ptr, d_n1.ptr, d_o1_ref.ptr, N, D, eps, nullptr) &&
              launch_hc_write_read_rmsnorm_pair_bf16(d_s16.ptr, d_mix.ptr, d_ww.ptr, d_upd.ptr,
                                                     d_rw0.ptr, d_n0.ptr, d_o0_got.ptr,
                                                     d_rw1.ptr, d_n1.ptr, d_o1_got.ptr, N, D, eps, nullptr));
        HIP_OK(hipDeviceSynchronize());
        CHECK(d_o0_ref.download(r0) && d_o1_ref.download(r1) && d_o0_got.download(g0) && d_o1_got.download(g1));
        const Metrics m0 = compare_vec(g0, r0);
        const Metrics m1 = compare_vec(g1, r1);
        CHECK(m0.finite && m0.cos > 0.9999 && m1.finite && m1.cos > 0.9999);
        // Cosine misses a uniform scale error (e.g. a lost k>=4 partial sum in the RMS): bound the
        // absolute error too, and compare the written-back streams directly (slots k=4/5).
        CHECK(m0.max_abs < 5e-2 && m1.max_abs < 5e-2);
        {
            std::vector<float> s32;
            std::vector<uint16_t> s16;
            CHECK(d_s32.download(s32) && d_s16.download(s16));
            std::vector<float> s16f(s16.size());
            for (size_t i = 0; i < s16.size(); ++i) s16f[i] = bf16_to_f32(s16[i]);
            const Metrics ms = compare_vec(s16f, s32);
            CHECK(ms.finite && ms.cos > 0.9999 && ms.max_abs < 5e-2);
        }
        CHECK(!launch_hc_read_rmsnorm_bf16(d_s16.ptr, d_rw0.ptr, d_n0.ptr, d_o0_got.ptr, 1, 6152, eps, nullptr));
        std::printf("  flash_hc_bf16_streams (N=33, D=5632): cos0=%.8f cos1=%.8f\n", m0.cos, m1.cos);
    }

    // (c) Lightning indexer with 8 heads (Flash), F16 and FP8 key caches, against the CPU.
    {
        const int heads = 8, dim = 128, kv_len = 300;
        std::vector<float> h_ik(static_cast<size_t>(kv_len) * dim);
        for (auto& x : h_ik) x = rand_f32(rng, -1.0f, 1.0f);
        DevBuf<float> d_ik;
        DevBuf<uint16_t> d_ikc16;
        DevBuf<uint8_t> d_ikc8;
        CHECK(d_ik.upload(h_ik) && d_ikc16.alloc(static_cast<size_t>(kv_len) * dim) &&
              d_ikc8.alloc(static_cast<size_t>(kv_len) * kFp8IdxRowBytes));
        CHECK(launch_idx_cache_append_fp16(d_ik.ptr, d_ikc16.ptr, 0, kv_len, dim, nullptr) &&
              launch_idx_cache_append_fp8(d_ik.ptr, d_ikc8.ptr, 0, kv_len, dim, nullptr));
        HIP_OK(hipDeviceSynchronize());
        std::vector<uint16_t> raw16;
        std::vector<uint8_t> raw8;
        CHECK(d_ikc16.download(raw16) && d_ikc8.download(raw8));
        std::vector<float> k16(raw16.size());
        for (size_t i = 0; i < raw16.size(); ++i) k16[i] = f16_bits_to_f32(raw16[i]);
        const std::vector<float> k8 = cpu_dequant_idx_fp8(raw8, kv_len);
        for (int nt : {1, 2, 3, 8, 37}) {  // F16 tile Queries 1/2/4, WMMA, grid.y > 1
            const int pos0 = kv_len - nt;
            std::vector<float> h_q(static_cast<size_t>(nt) * heads * dim), h_w(static_cast<size_t>(nt) * heads);
            for (auto& x : h_q) x = rand_f32(rng, -0.8f, 0.8f);
            for (auto& x : h_w) x = rand_f32(rng, 0.2f, 1.5f);
            DevBuf<float> d_q, d_w, d_sc;
            CHECK(d_q.upload(h_q) && d_w.upload(h_w) && d_sc.alloc(static_cast<size_t>(nt) * kv_len));
            for (int fp8 = 0; fp8 < 2; ++fp8) {
                const std::vector<float>& keys = fp8 ? k8 : k16;
                // tiled=false: generic kernel; tiled=true: WMMA, for F16 keys only from N=5 on.
                for (bool tiled : {false, true}) {
                    const bool ok = fp8
                        ? launch_indexer_scores_fp8(d_q.ptr, d_w.ptr, d_ikc8.ptr, d_sc.ptr, pos0, nt, heads, dim,
                                                    kv_len, nullptr, tiled)
                        : launch_indexer_scores(d_q.ptr, d_w.ptr, d_ikc16.ptr, d_sc.ptr, pos0, nt, heads, dim,
                                                kv_len, nullptr, tiled);
                    CHECK(ok);
                    HIP_OK(hipDeviceSynchronize());
                    std::vector<float> got;
                    CHECK(d_sc.download(got));
                    double max_diff = 0.0;
                    const bool wmma = tiled && (fp8 || nt >= 5);
                    for (int t = 0; t < nt; ++t) {
                        const std::vector<float> ref =
                            cpu_indexer_row(&h_q[static_cast<size_t>(t) * heads * dim],
                                            &h_w[static_cast<size_t>(t) * heads], keys, pos0 + t + 1, heads, dim, wmma);
                        for (int j = 0; j <= pos0 + t; ++j) {
                            const float g = got[static_cast<size_t>(t) * kv_len + j];
                            CHECK(std::isfinite(g));
                            max_diff = std::max(max_diff, std::fabs(static_cast<double>(g) - ref[j]));
                        }
                        for (int j = pos0 + t + 1; j < kv_len; ++j) {
                            CHECK(got[static_cast<size_t>(t) * kv_len + j] == -FLT_MAX);  // causal mask
                        }
                    }
                    CHECK(max_diff < 1e-5);
                }
            }
        }
        std::printf("  flash_indexer_8_heads (F16 + FP8, N=1/3/8, generic + tile/WMMA, causal mask): ok\n");
    }
    // (d) FP32 norm kernels at D=5632 (6 float4 per thread, M7.3) against a double-precision CPU
    // reference: rmsnorm, add_rmsnorm, hc_read_rmsnorm and the MTP post-attention norms.
    {
        const int N = 5;
        const int D = 5632;
        const float eps = 1e-6f;
        std::vector<float> h_a(static_cast<size_t>(N) * D), h_b(h_a.size()), h_st(static_cast<size_t>(N) * 3 * D);
        std::vector<float> h_w(D), h_w2(D), h_hc(3);
        for (auto& v : h_a) v = rand_f32(rng, -1.5f, 1.5f);
        for (auto& v : h_b) v = rand_f32(rng, -1.0f, 1.0f);
        for (auto& v : h_st) v = rand_f32(rng, -1.0f, 1.0f);
        for (auto& v : h_w) v = rand_f32(rng, 0.5f, 1.5f);
        for (auto& v : h_w2) v = rand_f32(rng, 0.5f, 1.5f);
        for (auto& v : h_hc) v = rand_f32(rng, 0.1f, 0.9f);
        auto ref_norm = [&](const std::vector<double>& x, const std::vector<float>& w) {
            double ss = 0.0;
            for (double v : x) ss += v * v;
            const double inv = 1.0 / std::sqrt(ss / static_cast<double>(x.size()) + eps);
            std::vector<float> o(x.size());
            for (size_t i = 0; i < x.size(); ++i) o[i] = static_cast<float>(x[i] * inv * w[i]);
            return o;
        };
        DevBuf<float> d_a, d_b, d_st, d_w, d_w2, d_hc, d_o1, d_o2, d_o3;
        CHECK(d_a.upload(h_a) && d_b.upload(h_b) && d_st.upload(h_st) && d_w.upload(h_w) && d_w2.upload(h_w2) &&
              d_hc.upload(h_hc) && d_o1.alloc(h_a.size()) && d_o2.alloc(h_a.size()) && d_o3.alloc(h_a.size()));
        std::vector<float> want_rms, want_sum, want_addn, want_hc, want_res, want_ffn, want_sh;
        for (int t = 0; t < N; ++t) {
            std::vector<double> x(D), sum(D), hc(D);
            for (int i = 0; i < D; ++i) {
                const size_t o = static_cast<size_t>(t) * D + i;
                x[i] = h_a[o];
                sum[i] = static_cast<double>(h_a[o]) + h_b[o];
                const size_t so = static_cast<size_t>(t) * 3 * D + i;
                hc[i] = h_hc[0] * static_cast<double>(h_st[so]) + h_hc[1] * static_cast<double>(h_st[so + D]) +
                        h_hc[2] * static_cast<double>(h_st[so + 2 * D]);
            }
            auto r = ref_norm(x, h_w);
            want_rms.insert(want_rms.end(), r.begin(), r.end());
            for (double v : sum) want_sum.push_back(static_cast<float>(v));
            auto an = ref_norm(sum, h_w);
            want_addn.insert(want_addn.end(), an.begin(), an.end());
            auto hn = ref_norm(hc, h_w);
            want_hc.insert(want_hc.end(), hn.begin(), hn.end());
            if (t == 0) {  // MTP post-attn: res = x + upd, ffn = norm(res; w), shortcut = norm(x; w2)
                for (double v : sum) want_res.push_back(static_cast<float>(v));
                want_ffn = an;
                want_sh = ref_norm(x, h_w2);
            }
        }
        auto close = [](const std::vector<float>& got, const std::vector<float>& want, size_t n) {
            for (size_t i = 0; i < n; ++i) {
                if (!std::isfinite(got[i]) || std::fabs(got[i] - want[i]) > 2e-5f * (1.0f + std::fabs(want[i]))) return false;
            }
            return true;
        };
        std::vector<float> g1, g2, g3;
        CHECK(launch_rmsnorm(d_a.ptr, d_w.ptr, d_o1.ptr, N, D, eps, nullptr));
        HIP_OK(hipDeviceSynchronize());
        CHECK(d_o1.download(g1) && close(g1, want_rms, want_rms.size()));
        CHECK(launch_add_rmsnorm(d_a.ptr, d_b.ptr, d_w.ptr, d_o1.ptr, d_o2.ptr, N, D, eps, nullptr));
        HIP_OK(hipDeviceSynchronize());
        CHECK(d_o1.download(g1) && d_o2.download(g2));
        CHECK(close(g1, want_sum, want_sum.size()) && close(g2, want_addn, want_addn.size()));
        CHECK(launch_hc_read_rmsnorm(d_st.ptr, d_hc.ptr, d_w.ptr, d_o1.ptr, N, D, eps, nullptr));
        HIP_OK(hipDeviceSynchronize());
        CHECK(d_o1.download(g1) && close(g1, want_hc, want_hc.size()));
        CHECK(launch_mtp_post_attn_norms(d_a.ptr, d_b.ptr, d_w.ptr, d_w2.ptr, d_o1.ptr, d_o2.ptr, d_o3.ptr,
                                         D, eps, nullptr));
        HIP_OK(hipDeviceSynchronize());
        CHECK(d_o1.download(g1) && d_o2.download(g2) && d_o3.download(g3));
        CHECK(close(g1, want_res, D) && close(g2, want_ffn, D) && close(g3, want_sh, D));
        // FP32 HC write+read ops (kVec=6): outputs and written-back streams against the CPU.
        std::vector<float> h_mix(9), h_ww(3), h_hc2(3);
        for (auto& v : h_mix) v = rand_f32(rng, -0.3f, 0.6f);
        for (auto& v : h_ww) v = rand_f32(rng, 0.1f, 0.8f);
        for (auto& v : h_hc2) v = rand_f32(rng, 0.1f, 0.9f);
        std::vector<double> st_new(h_st.size());
        for (int t = 0; t < N; ++t) {
            for (int i = 0; i < D; ++i) {
                const size_t so = static_cast<size_t>(t) * 3 * D + i;
                const double s0 = h_st[so], s1 = h_st[so + D], s2 = h_st[so + 2 * D];
                const double u = h_b[static_cast<size_t>(t) * D + i];
                for (int r = 0; r < 3; ++r) {
                    st_new[so + static_cast<size_t>(r) * D] =
                        h_mix[r * 3] * s0 + h_mix[r * 3 + 1] * s1 + h_mix[r * 3 + 2] * s2 + h_ww[r] * u;
                }
            }
        }
        auto read_ref = [&](const std::vector<double>& st, const std::vector<float>& hcw,
                            const std::vector<float>& nw) {
            std::vector<float> all;
            for (int t = 0; t < N; ++t) {
                std::vector<double> v(D);
                for (int i = 0; i < D; ++i) {
                    const size_t so = static_cast<size_t>(t) * 3 * D + i;
                    v[i] = hcw[0] * st[so] + hcw[1] * st[so + D] + hcw[2] * st[so + 2 * D];
                }
                auto o = ref_norm(v, nw);
                all.insert(all.end(), o.begin(), o.end());
            }
            return all;
        };
        const std::vector<double> st_old(h_st.begin(), h_st.end());
        const auto want_p0 = read_ref(st_old, h_hc, h_w);
        const auto want_p1 = read_ref(st_old, h_hc2, h_w2);
        const auto want_w0 = read_ref(st_new, h_hc, h_w);
        const auto want_w1 = read_ref(st_new, h_hc2, h_w2);
        std::vector<float> want_st(st_new.begin(), st_new.end());
        DevBuf<float> d_mix, d_ww, d_hc2, d_st2;
        CHECK(d_mix.upload(h_mix) && d_ww.upload(h_ww) && d_hc2.upload(h_hc2));
        CHECK(launch_hc_read_rmsnorm_pair(d_st.ptr, d_hc.ptr, d_w.ptr, d_o1.ptr, d_hc2.ptr, d_w2.ptr, d_o2.ptr,
                                          N, D, eps, nullptr));
        HIP_OK(hipDeviceSynchronize());
        CHECK(d_o1.download(g1) && d_o2.download(g2));
        CHECK(close(g1, want_p0, want_p0.size()) && close(g2, want_p1, want_p1.size()));
        CHECK(d_st2.upload(h_st));
        CHECK(launch_hc_write_read_rmsnorm(d_st2.ptr, d_mix.ptr, d_ww.ptr, d_b.ptr, d_hc.ptr, d_w.ptr, d_o1.ptr,
                                           N, D, eps, nullptr));
        HIP_OK(hipDeviceSynchronize());
        CHECK(d_o1.download(g1) && d_st2.download(g3));
        CHECK(close(g1, want_w0, want_w0.size()) && close(g3, want_st, want_st.size()));
        CHECK(d_st2.upload(h_st));
        CHECK(launch_hc_write_read_rmsnorm_pair(d_st2.ptr, d_mix.ptr, d_ww.ptr, d_b.ptr, d_hc.ptr, d_w.ptr,
                                                d_o1.ptr, d_hc2.ptr, d_w2.ptr, d_o2.ptr, N, D, eps, nullptr));
        HIP_OK(hipDeviceSynchronize());
        CHECK(d_o1.download(g1) && d_o2.download(g2) && d_st2.download(g3));
        CHECK(close(g1, want_w0, want_w0.size()) && close(g2, want_w1, want_w1.size()) &&
              close(g3, want_st, want_st.size()));
        std::printf("  flash_fp32_norms (N=5, D=5632: rmsnorm, add_rmsnorm, hc_read/pair, hc_write_read/pair, "
                    "mtp_post_attn): ok\n");
    }
    std::printf("PASS flash shapes (BF16 embed, BF16 HC at D=5632, 8-head indexer)\n");
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    std::printf("spule_test_nemochonk_ops:\n");
    if (argc > 1 && std::strcmp(argv[1], "--bench-mqa") == 0) return bench_mqa_heads() ? 0 : 1;
    if (!test_f16_linear()) return 1;
    if (!test_hc_and_common_ops()) return 1;
    if (!test_moe_route_topk()) return 1;
    if (!test_gdp()) return 1;
    if (!test_mqa_and_indexer()) return 1;
    if (!test_review_regressions()) return 1;
    if (!test_rdma_stream_launch_validation()) return 1;
    if (!test_min_p_candidates()) return 1;
    if (!test_flash_shapes()) return 1;
    std::printf("ALL NEMOCHONK OPS TESTS PASSED\n");
    return 0;
}
