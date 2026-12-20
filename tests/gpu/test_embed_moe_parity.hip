// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "host_reference.hpp"
#include "kernels/exl3_embed.hpp"
#include "kernels/exl3_moe.hpp"
#include "loader/exl3_loader.hpp"
#include "loader/expert_bank_packer.hpp"
#include "loader/safetensors_mmap.hpp"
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

void host_hadamard(float* v, int dim) {
    for (int stride = 1; stride < dim; stride *= 2) {
        for (int i = 0; i < dim; i += stride * 2) {
            for (int j = 0; j < stride; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + stride];
                v[i + j] = a + b;
                v[i + j + stride] = a - b;
            }
        }
    }
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(dim));
    for (int i = 0; i < dim; ++i) {
        v[i] *= inv_sqrt;
    }
}

void host_embed_row_ref(
    const uint16_t* trellis_row,
    const uint16_t* signs,
    int groups,
    int group_size,
    int K,
    std::vector<float>& out) {
    const int words = 1 + (group_size * K) / 16;
    out.resize(static_cast<size_t>(groups) * group_size);
    std::vector<float> buf(group_size);

    for (int g = 0; g < groups; ++g) {
        const uint16_t* ring = trellis_row + static_cast<size_t>(g) * words;
        const float scale = host_half(ring[0]);
        for (int i = 0; i < group_size; ++i) {
            uint32_t state = 0;
            for (int m = 0; m < 16; ++m) {
                int pos = i - (m / K);
                if (pos < 0) pos += group_size;
                const int sb = pos * K + (m % K);
                const uint32_t bit = (static_cast<uint32_t>(ring[1 + (sb >> 4)]) >> (sb & 15)) & 1u;
                state |= bit << m;
            }
            const float w = host_half(host_codebook(static_cast<uint16_t>(state), STRIX_CODEBOOK_MUL1));
            buf[i] = w * scale;
        }
        host_hadamard(buf.data(), group_size);
        for (int i = 0; i < group_size; ++i) {
            out[static_cast<size_t>(g) * group_size + i] =
                buf[i] * host_half(signs[static_cast<size_t>(g) * group_size + i]);
        }
    }
}

void host_exl3_matvec(
    const uint32_t* trellis,
    const uint16_t* suh,
    const uint16_t* svh,
    int I,
    int N,
    int K,
    int codebook,
    const float* x,
    float* y) {
    std::vector<float> x_rot(I);
    for (int i = 0; i < I; ++i) {
        x_rot[i] = x[i] * host_half(suh[i]);
    }
    for (int blk = 0; blk < I; blk += 128) {
        host_hadamard(&x_rot[blk], 128);
    }

    std::fill(y, y + N, 0.0f);
    const int i_tiles = I / 16;
    const int n_tiles = N / 16;
    const size_t tile_words = static_cast<size_t>(K) * 8;
    for (int ti = 0; ti < i_tiles; ++ti) {
        for (int tn = 0; tn < n_tiles; ++tn) {
            const uint32_t* tile = trellis + (static_cast<size_t>(ti) * n_tiles + tn) * tile_words;
            for (int pos = 0; pos < 256; ++pos) {
                const int lane = pos >> 3;
                const int pair = (pos >> 1) & 3;
                const int r_in = 2 * (lane & 3) + 8 * (pair & 1) + (pos & 1);
                const int c_out = (lane >> 2) + 8 * (pair >> 1);
                const uint16_t state = host_state(tile, K, pos);
                const float w = host_half(host_codebook(state, codebook));
                y[tn * 16 + c_out] += x_rot[ti * 16 + r_in] * w;
            }
        }
    }

    for (int blk = 0; blk < N; blk += 128) {
        host_hadamard(&y[blk], 128);
    }
    for (int n = 0; n < N; ++n) {
        y[n] *= host_half(svh[n]);
    }
}

struct ErrorMetrics {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    double cos = 0.0;
    bool finite = true;
};

ErrorMetrics compare_vecs(const float* got, const float* ref, size_t n) {
    ErrorMetrics m;
    double dot = 0.0;
    double n1 = 0.0;
    double n2 = 0.0;
    double diff2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            m.finite = false;
        }
        const double a = got[i];
        const double b = ref[i];
        const double d = a - b;
        m.max_abs = std::max(m.max_abs, std::fabs(d));
        diff2 += d * d;
        dot += a * b;
        n1 += a * a;
        n2 += b * b;
    }
    m.rel_l2 = std::sqrt(diff2) / (std::sqrt(n2) + 1e-30);
    m.cos = dot / (std::sqrt(n1) * std::sqrt(n2) + 1e-30);
    return m;
}

float host_clamped_relu2(float v, float clamp_limit) {
    if (v <= 0.0f) return 0.0f;
    const float t = (clamp_limit > 0.0f) ? (clamp_limit * std::tanh(v / clamp_limit)) : v;
    return t * t;
}

bool test_synth_embed(int K, hipStream_t stream) {
    const int vocab = 64;
    const int groups = 12;
    const int group_size = 256;
    const int words = 1 + (group_size * K) / 16;
    const int hidden = groups * group_size;

    uint64_t rng = 0xE1234567ull ^ static_cast<uint64_t>(K);
    std::vector<uint16_t> h_trellis(static_cast<size_t>(vocab) * groups * words);
    for (int v = 0; v < vocab; ++v) {
        for (int g = 0; g < groups; ++g) {
            uint16_t* ring = h_trellis.data() + (static_cast<size_t>(v) * groups + g) * words;
            const float scale = 0.05f + 0.2f * static_cast<float>(splitmix64(rng) & 255u) / 255.0f;
            ring[0] = float_to_half_bits(scale);
            for (int w = 1; w < words; ++w) {
                ring[w] = static_cast<uint16_t>(splitmix64(rng) & 0xFFFFu);
            }
        }
    }
    std::vector<uint16_t> h_signs(static_cast<size_t>(groups) * group_size);
    for (size_t i = 0; i < h_signs.size(); ++i) {
        h_signs[i] = float_to_half_bits((splitmix64(rng) & 1u) ? 1.0f : -1.0f);
    }

    spule::loader::TensorView t_view;
    t_view.dtype = spule::loader::DType::I16;
    t_view.shape = {vocab, groups * words};
    t_view.data = reinterpret_cast<const uint8_t*>(h_trellis.data());
    t_view.nbytes = h_trellis.size() * sizeof(uint16_t);

    spule::loader::TensorView s_view;
    s_view.dtype = spule::loader::DType::F16;
    s_view.shape = {groups, group_size};
    s_view.data = reinterpret_cast<const uint8_t*>(h_signs.data());
    s_view.nbytes = h_signs.size() * sizeof(uint16_t);

    spule::loader::Exl3EmbedSpec spec;
    spec.prefix = "synth.embed_tokens";
    spec.vocab_size = vocab;
    spec.hidden_size = hidden;
    spec.groups = groups;
    spec.group_size = group_size;
    spec.stride_i16 = words;
    spec.bits = K;
    spec.trellis = &t_view;
    spec.signs = &s_view;

    spule::kernels::Exl3EmbedGpu gpu_embed;
    std::string err;
    if (!spule::kernels::upload_exl3_embed(spec, stream, gpu_embed, err)) {
        std::fprintf(stderr, "FAIL upload_exl3_embed K=%d: %s\n", K, err.c_str());
        return false;
    }

    const std::vector<uint32_t> h_ids = {0, 1, 7, 15, 31, 42, 62, 63};
    const uint32_t n_tok = static_cast<uint32_t>(h_ids.size());
    uint32_t* d_ids = nullptr;
    float* d_out = nullptr;
    const size_t out_bytes = static_cast<size_t>(n_tok) * hidden * sizeof(float);
    if (hipMalloc(&d_ids, n_tok * sizeof(uint32_t)) != hipSuccess ||
        hipMalloc(&d_out, out_bytes) != hipSuccess ||
        hipMemcpyAsync(d_ids, h_ids.data(), n_tok * sizeof(uint32_t), hipMemcpyHostToDevice, stream) != hipSuccess ||
        spule::kernels::launch_exl3_embed_lookup(gpu_embed, d_ids, n_tok, d_out, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        std::fprintf(stderr, "FAIL launch_exl3_embed_lookup K=%d\n", K);
        (void)hipFree(d_ids);
        (void)hipFree(d_out);
        return false;
    }

    std::vector<float> h_got(static_cast<size_t>(n_tok) * hidden);
    (void)hipMemcpy(h_got.data(), d_out, out_bytes, hipMemcpyDeviceToHost);
    (void)hipFree(d_ids);
    (void)hipFree(d_out);

    std::vector<float> h_ref(static_cast<size_t>(n_tok) * hidden);
    std::vector<float> row_ref;
    for (uint32_t t = 0; t < n_tok; ++t) {
        const uint16_t* row_ptr = h_trellis.data() + static_cast<size_t>(h_ids[t]) * groups * words;
        host_embed_row_ref(row_ptr, h_signs.data(), groups, group_size, K, row_ref);
        std::memcpy(h_ref.data() + static_cast<size_t>(t) * hidden, row_ref.data(), hidden * sizeof(float));
    }

    const ErrorMetrics m = compare_vecs(h_got.data(), h_ref.data(), h_ref.size());
    const bool ok = m.finite && (m.max_abs < 1e-4) && (m.cos > 0.999999);
    std::printf(
        "%s synth_embed K=%d n=%u max_abs=%.3e rel_l2=%.3e cos=%.8f\n",
        ok ? "PASS" : "FAIL",
        K,
        n_tok,
        m.max_abs,
        m.rel_l2,
        m.cos);
    return ok;
}

bool test_synth_moe(
    const char* label,
    int I,
    int H,
    int E,
    const std::vector<int>& expert_bits,
    int top_k,
    int T,
    float clamp_scale,
    float routed_scale,
    hipStream_t stream,
    bool shared_suh = false,
    bool skewed_routing = false) {
    uint64_t rng = 0xBEEF0001ull ^ (static_cast<uint64_t>(I) << 20) ^
                   (static_cast<uint64_t>(E) << 8) ^ static_cast<uint64_t>(T);

    struct SynthLinearData {
        std::vector<uint32_t> trellis;
        std::vector<uint16_t> suh;
        std::vector<uint16_t> svh;
        spule::loader::TensorView tv_trellis;
        spule::loader::TensorView tv_suh;
        spule::loader::TensorView tv_svh;
    };

    auto make_linear = [&](int in_d, int out_d, int K, float scale_mag) {
        SynthLinearData d;
        const size_t words = static_cast<size_t>(in_d / 16) * (out_d / 16) * (K * 8);
        d.trellis.resize(words);
        for (size_t i = 0; i < words; ++i) {
            d.trellis[i] = static_cast<uint32_t>(splitmix64(rng));
        }
        d.suh.resize(in_d);
        d.svh.resize(out_d);
        for (int i = 0; i < in_d; ++i) {
            const float s = (splitmix64(rng) & 1u) ? 1.0f : -1.0f;
            const float mag = 0.75f + 0.5f * static_cast<float>(splitmix64(rng) & 255u) / 255.0f;
            d.suh[i] = float_to_half_bits(s * mag * scale_mag);
        }
        for (int i = 0; i < out_d; ++i) {
            const float s = (splitmix64(rng) & 1u) ? 1.0f : -1.0f;
            const float mag = 0.75f + 0.5f * static_cast<float>(splitmix64(rng) & 255u) / 255.0f;
            d.svh[i] = float_to_half_bits(s * mag * scale_mag);
        }
        return d;
    };

    std::vector<SynthLinearData> w1_data(E);
    std::vector<SynthLinearData> w2_data(E);
    for (int e = 0; e < E; ++e) {
        w1_data[e] = make_linear(I, H, expert_bits[e], 0.14f);
        w2_data[e] = make_linear(H, I, expert_bits[e], 0.14f);
        if (shared_suh && e > 0) {
            w1_data[e].suh = w1_data[0].suh;
        }
    }

    spule::loader::Exl3ExpertGroupSpec g1;
    g1.layer_prefix = label;
    g1.proj_name = "w1";
    g1.num_experts = E;
    spule::loader::Exl3ExpertGroupSpec g2;
    g2.layer_prefix = label;
    g2.proj_name = "w2";
    g2.num_experts = E;

    for (int e = 0; e < E; ++e) {
        auto wire = [&](SynthLinearData& d, int in_d, int out_d, int K, spule::loader::Exl3ExpertGroupSpec& g) {
            d.tv_trellis.dtype = spule::loader::DType::I16;
            d.tv_trellis.shape = {in_d / 16, out_d / 16, K * 16};
            d.tv_trellis.data = reinterpret_cast<const uint8_t*>(d.trellis.data());
            d.tv_trellis.nbytes = d.trellis.size() * sizeof(uint32_t);
            d.tv_suh.dtype = spule::loader::DType::F16;
            d.tv_suh.shape = {in_d};
            d.tv_suh.data = reinterpret_cast<const uint8_t*>(d.suh.data());
            d.tv_suh.nbytes = d.suh.size() * sizeof(uint16_t);
            d.tv_svh.dtype = spule::loader::DType::F16;
            d.tv_svh.shape = {out_d};
            d.tv_svh.data = reinterpret_cast<const uint8_t*>(d.svh.data());
            d.tv_svh.nbytes = d.svh.size() * sizeof(uint16_t);

            spule::loader::Exl3LinearSpec s;
            s.input_dim = in_d;
            s.output_dim = out_d;
            s.bits = static_cast<uint16_t>(K);
            s.codebook = STRIX_CODEBOOK_MUL1;
            s.marker = STRIX_EXL3_MARKER_MUL1;
            s.trellis = &d.tv_trellis;
            s.suh = &d.tv_suh;
            s.svh = &d.tv_svh;
            g.experts.push_back(s);
        };
        wire(w1_data[e], I, H, expert_bits[e], g1);
        wire(w2_data[e], H, I, expert_bits[e], g2);
    }

    spule::loader::ExpertBankGpu bank1;
    spule::loader::ExpertBankGpu bank2;
    std::string err;
    if (!spule::loader::pack_expert_bank_to_gpu(g1, stream, bank1, err) ||
        !spule::loader::pack_expert_bank_to_gpu(g2, stream, bank2, err)) {
        std::fprintf(stderr, "FAIL pack_expert_bank_to_gpu %s: %s\n", label, err.c_str());
        return false;
    }

    std::vector<float> h_x(static_cast<size_t>(T) * I);
    for (size_t i = 0; i < h_x.size(); ++i) {
        const int32_t u = static_cast<int32_t>(splitmix64(rng) & 0xFFFFu) - 32768;
        h_x[i] = static_cast<float>(u) / 32768.0f;
    }

    std::vector<int32_t> h_ids(static_cast<size_t>(T) * top_k);
    std::vector<float> h_wts(static_cast<size_t>(T) * top_k);
    if (skewed_routing && E == 6 && top_k == 2 && T == 500) {
        // Populate all 3 multi-bucket queues simultaneously plus an empty expert:
        // e=0: 300 (t256+t64), e=1: 360 (t256+t128), e=2: 200 (t256), e=3: 100 (t128), e=4: 40 (t64), e=5: 0.
        const int target_counts[6] = {300, 360, 200, 100, 40, 0};
        std::vector<int32_t> flat;
        flat.reserve(static_cast<size_t>(T) * top_k);
        for (int e = 0; e < 6; ++e) {
            for (int c = 0; c < target_counts[e]; ++c) flat.push_back(e);
        }
        for (int t = 0; t < T; ++t) {
            h_ids[static_cast<size_t>(t) * 2 + 0] = flat[t];
            h_ids[static_cast<size_t>(t) * 2 + 1] = flat[T + t];
            float sum = 0.0f;
            for (int s = 0; s < 2; ++s) {
                const float w = 0.1f + 0.9f * static_cast<float>(splitmix64(rng) & 255u) / 255.0f;
                h_wts[static_cast<size_t>(t) * 2 + s] = w;
                sum += w;
            }
            h_wts[static_cast<size_t>(t) * 2 + 0] /= sum;
            h_wts[static_cast<size_t>(t) * 2 + 1] /= sum;
        }
    } else {
        for (int t = 0; t < T; ++t) {
            float sum = 0.0f;
            for (int s = 0; s < top_k; ++s) {
                h_ids[static_cast<size_t>(t) * top_k + s] = (t * 3 + s * 5 + 1) % E;
                const float w = 0.1f + 0.9f * static_cast<float>(splitmix64(rng) & 255u) / 255.0f;
                h_wts[static_cast<size_t>(t) * top_k + s] = w;
                sum += w;
            }
            for (int s = 0; s < top_k; ++s) {
                h_wts[static_cast<size_t>(t) * top_k + s] /= sum;
            }
        }
    }

    float* d_x = nullptr;
    int32_t* d_ids = nullptr;
    float* d_wts = nullptr;
    float* d_y = nullptr;
    void* d_ws = nullptr;
    const size_t ws_bytes = spule::kernels::exl3_moe_workspace_bytes(T, top_k, I, H);
    if (hipMalloc(&d_x, h_x.size() * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_ids, h_ids.size() * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_wts, h_wts.size() * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_y, h_x.size() * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_ws, ws_bytes) != hipSuccess) {
        std::fprintf(stderr, "FAIL hipMalloc in %s\n", label);
        (void)hipFree(d_x);
        (void)hipFree(d_ids);
        (void)hipFree(d_wts);
        (void)hipFree(d_y);
        (void)hipFree(d_ws);
        return false;
    }

    (void)hipMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice, stream);
    (void)hipMemcpyAsync(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice, stream);
    (void)hipMemcpyAsync(d_wts, h_wts.data(), h_wts.size() * sizeof(float), hipMemcpyHostToDevice, stream);

    spule::kernels::Exl3MoeParams p;
    p.w1_bank = &bank1;
    p.w2_bank = &bank2;
    p.d_input = d_x;
    p.d_expert_ids = d_ids;
    p.d_expert_weights = d_wts;
    p.d_output = d_y;
    p.d_workspace = d_ws;
    p.workspace_bytes = ws_bytes;
    p.num_tokens = T;
    p.top_k = top_k;
    p.act_clamp_scale = clamp_scale;
    p.routed_scale = routed_scale;

    const hipError_t rc = spule::kernels::launch_exl3_moe(p, stream);
    std::vector<float> h_got(h_x.size(), 0.0f);
    if (rc != hipSuccess || hipStreamSynchronize(stream) != hipSuccess ||
        hipMemcpy(h_got.data(), d_y, h_got.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
        std::fprintf(stderr, "FAIL launch_exl3_moe %s: %s\n", label, hipGetErrorString(rc));
        (void)hipFree(d_x);
        (void)hipFree(d_ids);
        (void)hipFree(d_wts);
        (void)hipFree(d_y);
        (void)hipFree(d_ws);
        return false;
    }

    (void)hipFree(d_x);
    (void)hipFree(d_ids);
    (void)hipFree(d_wts);
    (void)hipFree(d_y);
    (void)hipFree(d_ws);

    // Host reference
    std::vector<float> h_ref(h_x.size(), 0.0f);
    std::vector<float> mid(H);
    std::vector<float> out_e(I);
    for (int t = 0; t < T; ++t) {
        for (int s = 0; s < top_k; ++s) {
            const int e = h_ids[static_cast<size_t>(t) * top_k + s];
            const float wt = h_wts[static_cast<size_t>(t) * top_k + s] * routed_scale;
            host_exl3_matvec(
                w1_data[e].trellis.data(), w1_data[e].suh.data(), w1_data[e].svh.data(),
                I, H, expert_bits[e], STRIX_CODEBOOK_MUL1, h_x.data() + static_cast<size_t>(t) * I, mid.data());
            for (int h = 0; h < H; ++h) {
                mid[h] = host_clamped_relu2(mid[h], clamp_scale);
            }
            host_exl3_matvec(
                w2_data[e].trellis.data(), w2_data[e].suh.data(), w2_data[e].svh.data(),
                H, I, expert_bits[e], STRIX_CODEBOOK_MUL1, mid.data(), out_e.data());
            for (int i = 0; i < I; ++i) {
                h_ref[static_cast<size_t>(t) * I + i] += out_e[i] * wt;
            }
        }
    }

    const ErrorMetrics m = compare_vecs(h_got.data(), h_ref.data(), h_ref.size());
    const bool ok = m.finite && (m.max_abs < 2e-2) && (m.cos > 0.9999);
    std::printf(
        "%s %s I=%d H=%d E=%d K=%u..%u topk=%d T=%d shared_suh=%d max_abs=%.3e rel_l2=%.3e cos=%.8f\n",
        ok ? "PASS" : "FAIL",
        label,
        I,
        H,
        E,
        static_cast<unsigned>(bank1.layout.min_bits),
        static_cast<unsigned>(bank1.layout.max_bits),
        top_k,
        T,
        static_cast<int>(bank1.layout.shared_suh),
        m.max_abs,
        m.rel_l2,
        m.cos);
    return ok;
}

bool test_real_model(const std::string& model_dir, hipStream_t stream) {
    std::string err;
    spule::loader::SafetensorsArchive archive;
    if (!archive.open(model_dir, err)) {
        std::fprintf(stderr, "FAIL archive.open: %s\n", err.c_str());
        return false;
    }
    spule::loader::Exl3ModelInventory inv;
    if (!spule::loader::build_exl3_inventory(archive, inv, err)) {
        std::fprintf(stderr, "FAIL build_exl3_inventory: %s\n", err.c_str());
        return false;
    }

    bool all_ok = true;

    // 1. Real embed_tokens lookup
    if (inv.embeddings.empty()) {
        std::fprintf(stderr, "FAIL real model has no quantized embeddings\n");
        return false;
    }
    {
        const auto& es = inv.embeddings[0];
        spule::kernels::Exl3EmbedGpu gpu_embed;
        if (!spule::kernels::upload_exl3_embed(es, stream, gpu_embed, err)) {
            std::fprintf(stderr, "FAIL upload_exl3_embed(real): %s\n", err.c_str());
            return false;
        }
        const std::vector<uint32_t> h_ids = {0, 1, 2, 100, 12345, es.vocab_size - 1};
        const uint32_t n_tok = static_cast<uint32_t>(h_ids.size());
        uint32_t* d_ids = nullptr;
        float* d_out = nullptr;
        const size_t out_bytes = static_cast<size_t>(n_tok) * es.hidden_size * sizeof(float);
        (void)hipMalloc(&d_ids, n_tok * sizeof(uint32_t));
        (void)hipMalloc(&d_out, out_bytes);
        (void)hipMemcpyAsync(d_ids, h_ids.data(), n_tok * sizeof(uint32_t), hipMemcpyHostToDevice, stream);
        const hipError_t rc = spule::kernels::launch_exl3_embed_lookup(gpu_embed, d_ids, n_tok, d_out, stream);
        std::vector<float> h_got(static_cast<size_t>(n_tok) * es.hidden_size, 0.0f);
        if (rc != hipSuccess || hipStreamSynchronize(stream) != hipSuccess ||
            hipMemcpy(h_got.data(), d_out, out_bytes, hipMemcpyDeviceToHost) != hipSuccess) {
            std::fprintf(stderr, "FAIL real embed lookup: %s\n", hipGetErrorString(rc));
            all_ok = false;
        } else {
            const auto* tr = reinterpret_cast<const uint16_t*>(es.trellis->data);
            const auto* sg = reinterpret_cast<const uint16_t*>(es.signs->data);
            std::vector<float> h_ref(h_got.size());
            std::vector<float> row_ref;
            for (uint32_t t = 0; t < n_tok; ++t) {
                host_embed_row_ref(
                    tr + static_cast<size_t>(h_ids[t]) * es.groups * es.stride_i16,
                    sg, es.groups, es.group_size, es.bits, row_ref);
                std::memcpy(
                    h_ref.data() + static_cast<size_t>(t) * es.hidden_size,
                    row_ref.data(),
                    es.hidden_size * sizeof(float));
            }
            const ErrorMetrics m = compare_vecs(h_got.data(), h_ref.data(), h_ref.size());
            double ref_norm = 0.0;
            for (float v : h_ref) ref_norm += double(v) * double(v);
            const bool ok = m.finite && ref_norm > 0.0 && (m.max_abs < 1e-4) && (m.cos > 0.999999);
            std::printf(
                "%s real_embed \"%s\" K=%u norm=%.4f max_abs=%.3e rel_l2=%.3e cos=%.8f\n",
                ok ? "PASS" : "FAIL",
                es.prefix.c_str(),
                es.bits,
                std::sqrt(ref_norm),
                m.max_abs,
                m.rel_l2,
                m.cos);
            all_ok &= ok;
        }
        (void)hipFree(d_ids);
        (void)hipFree(d_out);
    }

    // 2. Real dense linear (layers.0.mixer.q_proj)
    {
        const spule::loader::Exl3LinearSpec* qspec = nullptr;
        for (const auto& d : inv.dense_linears) {
            if (d.prefix == "model.language_model.layers.0.mixer.q_proj") {
                qspec = &d;
                break;
            }
        }
        if (!qspec) {
            std::fprintf(stderr, "FAIL real model missing layers.0.mixer.q_proj\n");
            return false;
        }
        strix_context_desc cdesc{};
        cdesc.struct_size = sizeof(cdesc);
        cdesc.abi_version = STRIX_TRELLIS_ABI_VERSION;
        cdesc.device_ordinal = 0;
        strix_context ctx = nullptr;
        strix_weights w = nullptr;
        if (strix_context_create(&cdesc, &ctx) != STRIX_SUCCESS ||
            !spule::loader::prepare_dense_exl3_linear(ctx, *qspec, stream, &w, err)) {
            std::fprintf(stderr, "FAIL prepare real dense q_proj: %s\n", err.c_str());
            if (ctx) (void)strix_context_destroy(ctx);
            return false;
        }

        const int I = qspec->input_dim;
        const int N = qspec->output_dim;
        uint64_t rng = 0x11223344ull;
        std::vector<float> h_x(I);
        for (int i = 0; i < I; ++i) {
            h_x[i] = static_cast<float>(static_cast<int32_t>(splitmix64(rng) & 0xFFFFu) - 32768) / 32768.0f;
        }

        float* d_x = nullptr;
        float* d_y = nullptr;
        (void)hipMalloc(&d_x, I * sizeof(float));
        (void)hipMalloc(&d_y, N * sizeof(float));
        (void)hipMemcpyAsync(d_x, h_x.data(), I * sizeof(float), hipMemcpyHostToDevice, stream);

        strix_matmul_desc md{};
        strix_matmul_desc_init(&md);
        md.weights = w;
        md.input.data = d_x;
        md.input.buffer_bytes = I * sizeof(float);
        md.input.rank = 2;
        md.input.shape[0] = 1;
        md.input.shape[1] = I;
        md.input.strides[0] = I;
        md.input.strides[1] = 1;
        md.output.data = d_y;
        md.output.buffer_bytes = N * sizeof(float);
        md.output.rank = 2;
        md.output.shape[0] = 1;
        md.output.shape[1] = N;
        md.output.strides[0] = N;
        md.output.strides[1] = 1;

        uint64_t ws_bytes = 0;
        (void)strix_matmul_workspace_bytes(ctx, &md, &ws_bytes);
        void* d_ws = nullptr;
        if (ws_bytes > 0) (void)hipMalloc(&d_ws, ws_bytes);
        md.workspace = d_ws;
        md.workspace_bytes = ws_bytes;

        strix_stream ss{};
        ss.struct_size = sizeof(ss);
        ss.abi_version = STRIX_TRELLIS_ABI_VERSION;
        ss.hip_stream = static_cast<void*>(stream);

        const strix_status s_rc = strix_gemv(ctx, &md, &ss);
        std::vector<float> h_got(N, 0.0f);
        if (s_rc != STRIX_SUCCESS || hipStreamSynchronize(stream) != hipSuccess ||
            hipMemcpy(h_got.data(), d_y, N * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
            std::fprintf(stderr, "FAIL strix_gemv(real q_proj): %s\n", strix_status_string(s_rc));
            all_ok = false;
        } else {
            std::vector<float> h_ref(N, 0.0f);
            host_exl3_matvec(
                reinterpret_cast<const uint32_t*>(qspec->trellis->data),
                reinterpret_cast<const uint16_t*>(qspec->suh->data),
                reinterpret_cast<const uint16_t*>(qspec->svh->data),
                I, N, qspec->bits, static_cast<int>(qspec->codebook), h_x.data(), h_ref.data());
            const ErrorMetrics m = compare_vecs(h_got.data(), h_ref.data(), N);
            const bool ok = m.finite && (m.cos > 0.9999);
            std::printf(
                "%s real_dense \"%s\" I=%d N=%d K=%u max_abs=%.3e rel_l2=%.3e cos=%.8f\n",
                ok ? "PASS" : "FAIL",
                qspec->prefix.c_str(),
                I, N, static_cast<unsigned>(qspec->bits),
                m.max_abs, m.rel_l2, m.cos);
            all_ok &= ok;
        }
        (void)hipFree(d_ws);
        (void)hipFree(d_x);
        (void)hipFree(d_y);
        (void)strix_weights_destroy(w);
        (void)strix_context_destroy(ctx);
    }

    // 3. Real 512-expert MoE layer (layers.3.ffn)
    {
        const spule::loader::Exl3ExpertGroupSpec* g1 = nullptr;
        const spule::loader::Exl3ExpertGroupSpec* g2 = nullptr;
        for (const auto& g : inv.expert_groups) {
            if (g.layer_prefix == "model.language_model.layers.3.ffn") {
                if (g.proj_name == "w1") g1 = &g;
                if (g.proj_name == "w2") g2 = &g;
            }
        }
        if (!g1 || !g2) {
            std::fprintf(stderr, "FAIL real model missing layers.3.ffn expert groups\n");
            return false;
        }

        spule::loader::ExpertBankGpu bank1;
        spule::loader::ExpertBankGpu bank2;
        if (!spule::loader::pack_expert_bank_to_gpu(*g1, stream, bank1, err) ||
            !spule::loader::pack_expert_bank_to_gpu(*g2, stream, bank2, err)) {
            std::fprintf(stderr, "FAIL pack real MoE layer 3: %s\n", err.c_str());
            return false;
        }

        const int I = static_cast<int>(bank1.layout.input_dim);
        const int H = static_cast<int>(bank1.layout.output_dim);
        const int top_k = 10;
        const float clamp_scale = 16.0f;
        const float routed_scale = 3.16f;

        uint64_t rng = 0x55667788ull;
        std::vector<float> h_x(I);
        for (int i = 0; i < I; ++i) {
            h_x[i] = static_cast<float>(static_cast<int32_t>(splitmix64(rng) & 0xFFFFu) - 32768) / 32768.0f;
        }
        const std::vector<int32_t> h_ids = {0, 17, 63, 127, 199, 255, 311, 384, 450, 511};
        std::vector<float> h_wts(top_k, 1.0f / static_cast<float>(top_k));

        float* d_x = nullptr;
        int32_t* d_ids = nullptr;
        float* d_wts = nullptr;
        float* d_y = nullptr;
        void* d_ws = nullptr;
        const size_t ws_bytes = spule::kernels::exl3_moe_workspace_bytes(1, top_k, I, H);
        (void)hipMalloc(&d_x, I * sizeof(float));
        (void)hipMalloc(&d_ids, top_k * sizeof(int32_t));
        (void)hipMalloc(&d_wts, top_k * sizeof(float));
        (void)hipMalloc(&d_y, I * sizeof(float));
        (void)hipMalloc(&d_ws, ws_bytes);
        (void)hipMemcpyAsync(d_x, h_x.data(), I * sizeof(float), hipMemcpyHostToDevice, stream);
        (void)hipMemcpyAsync(d_ids, h_ids.data(), top_k * sizeof(int32_t), hipMemcpyHostToDevice, stream);
        (void)hipMemcpyAsync(d_wts, h_wts.data(), top_k * sizeof(float), hipMemcpyHostToDevice, stream);

        spule::kernels::Exl3MoeParams p;
        p.w1_bank = &bank1;
        p.w2_bank = &bank2;
        p.d_input = d_x;
        p.d_expert_ids = d_ids;
        p.d_expert_weights = d_wts;
        p.d_output = d_y;
        p.d_workspace = d_ws;
        p.workspace_bytes = ws_bytes;
        p.num_tokens = 1;
        p.top_k = top_k;
        p.act_clamp_scale = clamp_scale;
        p.routed_scale = routed_scale;

        const hipError_t rc = spule::kernels::launch_exl3_moe(p, stream);
        std::vector<float> h_got(I, 0.0f);
        if (rc != hipSuccess || hipStreamSynchronize(stream) != hipSuccess ||
            hipMemcpy(h_got.data(), d_y, I * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
            std::fprintf(stderr, "FAIL launch_exl3_moe(real layer 3): %s\n", hipGetErrorString(rc));
            all_ok = false;
        } else {
            std::vector<float> h_ref(I, 0.0f);
            std::vector<float> mid(H);
            std::vector<float> out_e(I);
            for (int s = 0; s < top_k; ++s) {
                const int e = h_ids[s];
                const auto& w1 = g1->experts[e];
                const auto& w2 = g2->experts[e];
                const float wt = h_wts[s] * routed_scale;
                host_exl3_matvec(
                    reinterpret_cast<const uint32_t*>(w1.trellis->data),
                    reinterpret_cast<const uint16_t*>(w1.suh->data),
                    reinterpret_cast<const uint16_t*>(w1.svh->data),
                    I, H, w1.bits, static_cast<int>(w1.codebook), h_x.data(), mid.data());
                for (int h = 0; h < H; ++h) {
                    mid[h] = host_clamped_relu2(mid[h], clamp_scale);
                }
                host_exl3_matvec(
                    reinterpret_cast<const uint32_t*>(w2.trellis->data),
                    reinterpret_cast<const uint16_t*>(w2.suh->data),
                    reinterpret_cast<const uint16_t*>(w2.svh->data),
                    H, I, w2.bits, static_cast<int>(w2.codebook), mid.data(), out_e.data());
                for (int i = 0; i < I; ++i) {
                    h_ref[i] += out_e[i] * wt;
                }
            }
            const ErrorMetrics m = compare_vecs(h_got.data(), h_ref.data(), I);
            const bool ok = m.finite && (m.cos > 0.9999);
            std::printf(
                "%s real_moe_layer3 E=%u I=%d H=%d shared_suh=(%d,%d) max_abs=%.3e rel_l2=%.3e cos=%.8f\n",
                ok ? "PASS" : "FAIL",
                bank1.layout.num_experts,
                I, H,
                static_cast<int>(bank1.layout.shared_suh),
                static_cast<int>(bank2.layout.shared_suh),
                m.max_abs, m.rel_l2, m.cos);
            all_ok &= ok;
        }
        (void)hipFree(d_x);
        (void)hipFree(d_ids);
        (void)hipFree(d_wts);
        (void)hipFree(d_y);
        (void)hipFree(d_ws);
    }

    return all_ok;
}

}  // namespace

int main(int argc, char** argv) {
    std::string real_model_dir;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--real-model") == 0 && i + 1 < argc) {
            real_model_dir = argv[++i];
        } else {
            std::fprintf(stderr, "Usage: %s [--real-model <dir>]\n", argv[0]);
            return 2;
        }
    }

    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) {
        std::fprintf(stderr, "hipStreamCreate failed\n");
        return 1;
    }

    bool all_ok = true;
    all_ok &= test_synth_embed(6, stream);
    all_ok &= test_synth_embed(4, stream);
    all_ok &= test_synth_moe(
        "synth_moe_uniform_k4_t1", 768, 4096, 16, std::vector<int>(16, 4), 10, 1, 16.0f, 3.16f, stream);
    all_ok &= test_synth_moe(
        "synth_moe_uniform_k4_t4", 768, 4096, 16, std::vector<int>(16, 4), 10, 4, 16.0f, 3.16f, stream);
    all_ok &= test_synth_moe(
        "synth_moe_uniform_k4_t48", 768, 4096, 16, std::vector<int>(16, 4), 10, 48, 16.0f, 3.16f, stream);
    all_ok &= test_synth_moe(
        "synth_moe_shared_suh_k4_t24", 768, 4096, 16, std::vector<int>(16, 4), 10, 24, 16.0f, 3.16f, stream, true);
    all_ok &= test_synth_moe(
        "synth_moe_uniform_k2_t16", 256, 512, 8, std::vector<int>(8, 2), 4, 16, 16.0f, 3.16f, stream);
    all_ok &= test_synth_moe(
        "synth_moe_uniform_k3_t16", 256, 512, 8, std::vector<int>(8, 3), 4, 16, 16.0f, 3.16f, stream);
    all_ok &= test_synth_moe(
        "synth_moe_uniform_k8_t16", 256, 512, 8, std::vector<int>(8, 8), 4, 16, 16.0f, 3.16f, stream);
    all_ok &= test_synth_moe(
        "synth_moe_mixed_bits", 256, 512, 8, {3, 4, 5, 6, 3, 4, 5, 6}, 4, 2, 16.0f, 3.16f, stream);
    all_ok &= test_synth_moe(
        "synth_moe_wmma_bm64_t80", 256, 512, 8, std::vector<int>(8, 4), 4, 80, 16.0f, 3.16f, stream);
    all_ok &= test_synth_moe(
        "synth_moe_uniform_k4_t6", 256, 512, 8, std::vector<int>(8, 4), 4, 6, 16.0f, 3.16f, stream);
    all_ok &= test_synth_moe(
        "synth_moe_mixed_bits_t70", 128, 256, 4, {3, 4, 5, 6}, 2, 70, 16.0f, 3.16f, stream);
    // M3.5 regression tests: Path A/B1 shared_suh + Split-K w2, low-avg B1, and BM=128 WMMA
    all_ok &= test_synth_moe(
        "synth_moe_shared_suh_k4_t1", 768, 4096, 16, std::vector<int>(16, 4), 10, 1, 16.0f, 3.16f, stream, true);
    all_ok &= test_synth_moe(
        "synth_moe_shared_suh_k4_t4", 768, 4096, 16, std::vector<int>(16, 4), 10, 4, 16.0f, 3.16f, stream, true);
    all_ok &= test_synth_moe(
        "synth_moe_b1_low_avg_t20", 256, 512, 128, std::vector<int>(128, 4), 4, 20, 16.0f, 3.16f, stream);
    all_ok &= test_synth_moe(
        "synth_moe_wmma_bm128_t160", 256, 512, 8, std::vector<int>(8, 4), 4, 160, 16.0f, 3.16f, stream);
    // Fix-pass regression tests: Path B1 split2/nosplit/count=8, Path A nosplit, Path B2 BM=128
    all_ok &= test_synth_moe(
        "synth_moe_b1_w2split2_t2", 256, 512, 8, std::vector<int>(8, 4), 4, 2, 16.0f, 3.16f, stream);
    all_ok &= test_synth_moe(
        "synth_moe_b1_w2nosplit_t3", 256, 512, 8, std::vector<int>(8, 4), 4, 3, 16.0f, 3.16f, stream);
    all_ok &= test_synth_moe(
        "synth_moe_b1_count8_t8", 128, 256, 2, std::vector<int>(2, 4), 2, 8, 16.0f, 3.16f, stream);
    all_ok &= test_synth_moe(
        "synth_moe_t1_nosplit", 256, 512, 70, std::vector<int>(70, 4), 65, 1, 16.0f, 3.16f, stream);
    all_ok &= test_synth_moe(
        "synth_moe_wmma_bm128_t210", 128, 256, 4, std::vector<int>(4, 4), 2, 210, 16.0f, 3.16f, stream);
    // M4.0.5 regression tests: Path B1 grid-stride (n_tasks > 24) and <Bits,4> no-split w2
    all_ok &= test_synth_moe(
        "synth_moe_b1_gridstride_t4", 256, 512, 64, std::vector<int>(64, 4), 10, 4, 16.0f, 3.16f, stream);
    all_ok &= test_synth_moe(
        "synth_moe_b1_w2nosplit_r4_t3", 256, 256, 8, std::vector<int>(8, 4), 4, 3, 16.0f, 3.16f, stream);
    // M4.0.7 regression tests: multi-chunk s_act (>48 w1 tiles and >64 w2 split tiles) across
    // T=1, T=4 (count=1,2,4, shared_suh, grid-stride n_tasks>24), and T=6 (MaxRows=8, >24 w1 tiles)
    all_ok &= test_synth_moe(
        "synth_moe_multichunk_w1_w2_t1", 1024, 4608, 2, std::vector<int>(2, 4), 2, 1, 16.0f, 3.16f, stream, true);
    all_ok &= test_synth_moe(
        "synth_moe_multichunk_w1_w2_t4", 1024, 4608, 2, std::vector<int>(2, 4), 2, 4, 16.0f, 3.16f, stream);
    all_ok &= test_synth_moe(
        "synth_moe_multichunk_gridstride_t4", 1024, 4608, 32, std::vector<int>(32, 4), 8, 4, 16.0f, 3.16f, stream, true);
    all_ok &= test_synth_moe(
        "synth_moe_multichunk_r8_t6", 512, 256, 4, std::vector<int>(4, 4), 2, 6, 16.0f, 3.16f, stream);
    // M5.2/M5.5 regressions: skewed 3-bucket multi-sort (t256+t128+t64+empty, shared_suh=false/true)
    // and single-bucket BM=128 single-buf (avg_rows=70 in 56..79)
    all_ok &= test_synth_moe(
        "synth_moe_3bucket_bk64_t400", 128, 256, 4, std::vector<int>(4, 4), 2, 400, 16.0f, 3.16f, stream);
    all_ok &= test_synth_moe(
        "synth_moe_3bucket_skewed_t500", 128, 256, 6, std::vector<int>(6, 4), 2, 500, 16.0f, 3.16f, stream, false, true);
    all_ok &= test_synth_moe(
        "synth_moe_3bucket_skewed_shared_t500", 128, 256, 6, std::vector<int>(6, 4), 2, 500, 16.0f, 3.16f, stream, true, true);
    all_ok &= test_synth_moe(
        "synth_moe_bm128_single_t140", 128, 256, 4, std::vector<int>(4, 4), 2, 140, 16.0f, 3.16f, stream);

    if (!real_model_dir.empty()) {
        all_ok &= test_real_model(real_model_dir, stream);
    }

    (void)hipStreamDestroy(stream);
    std::printf("test_embed_moe_parity: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
