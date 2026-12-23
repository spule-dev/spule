// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "exl3_codec.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <thread>

#include "host_reference.hpp"

namespace spule::exl3q {

const std::vector<float>& mul1_codebook() {
    static const std::vector<float> lut = [] {
        std::vector<float> v(65536);
        for (uint32_t s = 0; s < 65536u; ++s) v[s] = host_half(host_codebook(static_cast<uint16_t>(s), 2));
        return v;
    }();
    return lut;
}

TileMap::TileMap() {
    for (int pos = 0; pos < 256; ++pos) {
        const int lane = pos >> 3;
        const int pair = (pos >> 1) & 3;
        r[pos] = static_cast<uint8_t>(2 * (lane & 3) + 8 * (pair & 1) + (pos & 1));
        c[pos] = static_cast<uint8_t>((lane >> 2) + 8 * (pair >> 1));
    }
}

const TileMap& tile_map() {
    static const TileMap m;
    return m;
}

uint32_t tile_state(const uint32_t* w, int K, int pos) {
    const int words = 8 * K;
    int start = (pos + 1) * K - 16;
    if (start < 0) start += 256 * K;
    const int wi = start >> 5;
    const int sh = start & 31;
    const uint64_t win = (static_cast<uint64_t>(w[wi]) << 32) | w[(wi + 1 == words) ? 0 : wi + 1];
    return static_cast<uint32_t>((win >> (48 - sh)) & 0xFFFFu);
}

bool tile_state_matches_reference(const uint32_t* w, int K) {
    for (int p = 0; p < 256; ++p) {
        if (tile_state(w, K, p) != host_state(w, K, p)) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------
// Viterbi
// ---------------------------------------------------------------------------------------------

TileEncoder::TileEncoder(int K)
    : K_(K), M_(1 << (16 - K)), cost_(65536), next_(65536), gmin_(static_cast<size_t>(1) << (16 - K)),
      dec_(static_cast<size_t>(256) << (16 - K)) {}

// One Viterbi pass. fixed_mid >= 0 binds the cycle: state 0's upper 16-K bits and the last
// state's lower 16-K bits both equal fixed_mid. Returns the path's squared error (inf if none).
double TileEncoder::pass(const float* x, int fixed_mid, uint16_t* states) {
    const float* cb = mul1_codebook().data();
    const int K = K_, M = M_, T = 1 << K;
    const float inf = std::numeric_limits<float>::infinity();
    for (uint32_t s = 0; s < 65536u; ++s) {
        const float d = x[0] - cb[s];
        cost_[s] = (fixed_mid < 0 || static_cast<int>(s >> K) == fixed_mid) ? d * d : inf;
    }
    for (int p = 1; p < 256; ++p) {
        uint8_t* dec = &dec_[static_cast<size_t>(p) * M];
        for (int m = 0; m < M; ++m) {
            float best = cost_[static_cast<size_t>(m)];
            int bt = 0;
            for (int t = 1; t < T; ++t) {
                const float c = cost_[(static_cast<size_t>(t) << (16 - K)) | static_cast<size_t>(m)];
                if (c < best) {
                    best = c;
                    bt = t;
                }
            }
            gmin_[static_cast<size_t>(m)] = best;
            dec[m] = static_cast<uint8_t>(bt);
        }
        const float xp = x[p];
        for (uint32_t s = 0; s < 65536u; ++s) {
            const float d = xp - cb[s];
            next_[s] = gmin_[s >> K] + d * d;
        }
        cost_.swap(next_);
    }
    uint32_t end = 0;
    float best = inf;
    for (uint32_t s = 0; s < 65536u; ++s) {
        if (fixed_mid >= 0 && static_cast<int>(s & static_cast<uint32_t>(M - 1)) != fixed_mid) continue;
        if (cost_[s] < best) {
            best = cost_[s];
            end = s;
        }
    }
    if (!(best < inf)) return std::numeric_limits<double>::infinity();
    states[255] = static_cast<uint16_t>(end);
    for (int p = 255; p > 0; --p) {
        const uint32_t m = static_cast<uint32_t>(states[p]) >> K;
        states[p - 1] = static_cast<uint16_t>((static_cast<uint32_t>(dec_[static_cast<size_t>(p) * M + m]) << (16 - K)) | m);
    }
    return best;
}

double TileEncoder::encode(const float* x, uint32_t* words) {
    uint16_t st[256];
    if (!std::isfinite(pass(x, -1, st))) return std::numeric_limits<double>::infinity();
    const int fixed = static_cast<int>(st[255] & static_cast<uint16_t>(M_ - 1));
    const double err = pass(x, fixed, st);
    if (!std::isfinite(err)) return err;  // caller treats this as an error
    const int K = K_;
    std::memset(words, 0, static_cast<size_t>(8 * K) * sizeof(uint32_t));
    for (int p = 0; p < 256; ++p) {
        const uint32_t bits = st[p] & ((1u << K) - 1u);
        for (int j = 0; j < K; ++j) {
            const int b = p * K + j;
            const uint32_t bit = (bits >> (K - 1 - j)) & 1u;
            words[b >> 5] |= bit << (31 - (b & 31));
        }
    }
    return err;
}

// ---------------------------------------------------------------------------------------------
// Scalars
// ---------------------------------------------------------------------------------------------

uint16_t f32_to_f16(float f) {  // round to nearest even
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t mant = x & 0x7FFFFFu;
    const int exp = static_cast<int>((x >> 23) & 0xFFu);
    if (exp == 0xFF) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0u));
    const int e = exp - 127 + 15;
    if (e >= 0x1F) return static_cast<uint16_t>(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const int shift = 14 - e;
        uint32_t hm = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (hm & 1u))) ++hm;
        return static_cast<uint16_t>(sign | hm);
    }
    uint32_t h = sign | (static_cast<uint32_t>(e) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return static_cast<uint16_t>(h);
}

float f16_to_f32(uint16_t h) { return host_half(h); }

float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float mxfp4_value(uint8_t nib) {
    static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = mag[nib & 7u];
    return (nib & 8u) ? -v : v;
}

uint64_t name_seed(const std::string& name) {
    uint64_t h = 1469598103934665603ull;  // FNV-1a
    for (unsigned char ch : name) {
        h ^= ch;
        h *= 1099511628211ull;
    }
    return h;
}

namespace {

uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

template <typename F>
void parallel_for(int count, int threads, F&& f) {
    std::atomic<int> next{0};
    auto body = [&](int worker) {
        for (;;) {
            const int i = next.fetch_add(1);
            if (i >= count) break;
            f(i, worker);
        }
    };
    const int n = std::max(1, std::min(threads, count));
    std::vector<std::thread> th;
    for (int w = 1; w < n; ++w) th.emplace_back(body, w);
    body(0);
    for (auto& t : th) t.join();
}

// Hadamard-128 on both sides of a [I, N] matrix (double precision).
void rotate_both(std::vector<double>& A, int I, int N) {
    std::vector<double> col(128);
    for (int i = 0; i < I; ++i) {
        for (int b = 0; b < N; b += 128) hadamard128(&A[static_cast<size_t>(i) * N + b]);
    }
    for (int n = 0; n < N; ++n) {
        for (int b = 0; b < I; b += 128) {
            for (int k = 0; k < 128; ++k) col[static_cast<size_t>(k)] = A[static_cast<size_t>(b + k) * N + n];
            hadamard128(col.data());
            for (int k = 0; k < 128; ++k) A[static_cast<size_t>(b + k) * N + n] = col[static_cast<size_t>(k)];
        }
    }
}

}  // namespace

void hadamard128(double* v) {
    for (int stride = 1; stride < 128; stride *= 2) {
        for (int i = 0; i < 128; i += stride * 2) {
            for (int j = 0; j < stride; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + stride];
                v[i + j] = a + b;
                v[i + j + stride] = a - b;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) v[i] *= inv;
}

// ---------------------------------------------------------------------------------------------
// Incoherence processing
// ---------------------------------------------------------------------------------------------

bool prepare(const std::vector<float>& W, int I, int N, uint64_t seed, double alpha, Prepared& out,
             std::string& err) {
    if (I <= 0 || N <= 0 || I % 128 != 0 || N % 128 != 0 || W.size() != static_cast<size_t>(I) * N) {
        err = "prepare: shape must be multiples of 128 (got " + std::to_string(I) + "x" + std::to_string(N) + ")";
        return false;
    }
    for (float v : W) {
        if (!std::isfinite(v)) {
            err = "prepare: non-finite weight";
            return false;
        }
    }
    // Sinkhorn-style row/column RMS balancing.
    std::vector<double> A(W.begin(), W.end()), r(static_cast<size_t>(I), 1.0), c(static_cast<size_t>(N), 1.0);
    for (int it = 0; it < 3; ++it) {
        for (int i = 0; i < I; ++i) {
            double ss = 0.0;
            for (int n = 0; n < N; ++n) ss += A[static_cast<size_t>(i) * N + n] * A[static_cast<size_t>(i) * N + n];
            const double rms = std::sqrt(ss / N);
            if (rms > 0.0) {
                r[static_cast<size_t>(i)] *= rms;
                for (int n = 0; n < N; ++n) A[static_cast<size_t>(i) * N + n] /= rms;
            }
        }
        std::vector<double> ss(static_cast<size_t>(N), 0.0);
        for (int i = 0; i < I; ++i) {
            for (int n = 0; n < N; ++n) ss[static_cast<size_t>(n)] += A[static_cast<size_t>(i) * N + n] * A[static_cast<size_t>(i) * N + n];
        }
        for (int n = 0; n < N; ++n) {
            const double rms = std::sqrt(ss[static_cast<size_t>(n)] / I);
            if (rms > 0.0) {
                c[static_cast<size_t>(n)] *= rms;
                for (int i = 0; i < I; ++i) A[static_cast<size_t>(i) * N + n] /= rms;
            }
        }
    }
    // Dead (all-zero) rows and columns: excluded from the balancing, decoded as exact zeros.
    std::vector<char> live_r(static_cast<size_t>(I), 0), live_c(static_cast<size_t>(N), 0);
    for (int i = 0; i < I; ++i) {
        for (int n = 0; n < N; ++n) {
            if (W[static_cast<size_t>(i) * N + n] != 0.0f) {
                live_r[static_cast<size_t>(i)] = 1;
                live_c[static_cast<size_t>(n)] = 1;
            }
        }
    }
    // Balance the magnitudes between the two sides (geometric means equal).
    double lr = 0.0, lc = 0.0;
    int nr = 0, nc = 0;
    for (int i = 0; i < I; ++i) if (live_r[static_cast<size_t>(i)]) { lr += std::log(r[static_cast<size_t>(i)]); ++nr; }
    for (int n = 0; n < N; ++n) if (live_c[static_cast<size_t>(n)]) { lc += std::log(c[static_cast<size_t>(n)]); ++nc; }
    const double shift = std::exp(0.5 * ((nc ? lc / nc : 0.0) - (nr ? lr / nr : 0.0)));
    for (double& v : r) v *= shift;
    for (double& v : c) v /= shift;
    // Global scale: Wq's RMS = alpha · codebook RMS.
    double cb_ss = 0.0;
    for (float v : mul1_codebook()) cb_ss += static_cast<double>(v) * v;
    const double cb_rms = std::sqrt(cb_ss / 65536.0);
    double a_ss = 0.0;
    for (double v : A) a_ss += v * v;
    const double a_rms = std::sqrt(a_ss / A.size());
    const double g = (a_rms > 0.0) ? a_rms / (alpha * cb_rms) : 1.0;

    // fp16 normal range, so the inversion below stays exact and well conditioned.
    auto clamp16 = [](double v) { return std::min(std::max(v, 6.103515625e-05), 65504.0); };
    uint64_t s = seed;
    out.I = I;
    out.N = N;
    out.suh.assign(static_cast<size_t>(I), 0);
    out.svh.assign(static_cast<size_t>(N), 0);
    for (int i = 0; i < I; ++i) {
        const double sign = (splitmix64(s) & 1u) ? -1.0 : 1.0;
        double v = r[static_cast<size_t>(i)];
        if (!(v > 0.0) || !live_r[static_cast<size_t>(i)]) v = 1.0;
        out.suh[static_cast<size_t>(i)] = f32_to_f16(static_cast<float>(sign * clamp16(v)));
    }
    for (int n = 0; n < N; ++n) {
        const double sign = (splitmix64(s) & 1u) ? -1.0 : 1.0;
        double v = c[static_cast<size_t>(n)] * g;
        if (!(v > 0.0) || !live_c[static_cast<size_t>(n)]) v = 1.0;
        out.svh[static_cast<size_t>(n)] = f32_to_f16(static_cast<float>(sign * clamp16(v)));
    }
    // Wq = H (W ⊘ (suh ⊗ svh)) H with the rounded scales, so decode inverts it exactly.
    for (int i = 0; i < I; ++i) {
        const double su = f16_to_f32(out.suh[static_cast<size_t>(i)]);
        for (int n = 0; n < N; ++n) {
            const double sv = f16_to_f32(out.svh[static_cast<size_t>(n)]);
            const double den = su * sv;
            if (den == 0.0 || !std::isfinite(den)) {
                err = "prepare: an fp16 scale underflowed or overflowed";
                return false;
            }
            A[static_cast<size_t>(i) * N + n] = W[static_cast<size_t>(i) * N + n] / den;
        }
    }
    rotate_both(A, I, N);
    out.wq.resize(A.size());
    for (size_t k = 0; k < A.size(); ++k) {
        out.wq[k] = static_cast<float>(A[k]);
        if (!std::isfinite(out.wq[k])) {
            err = "prepare: rotated target is not finite";
            return false;
        }
    }
    // Zero scales for dead rows/columns: their decoded weights are exactly 0 (D(suh), D(svh)
    // are the outermost factors, so the rest of the matrix is unaffected).
    for (int i = 0; i < I; ++i) if (!live_r[static_cast<size_t>(i)]) out.suh[static_cast<size_t>(i)] = 0;
    for (int n = 0; n < N; ++n) if (!live_c[static_cast<size_t>(n)]) out.svh[static_cast<size_t>(n)] = 0;
    return true;
}

void reconstruct(const Prepared& p, const std::vector<float>& wq_hat, std::vector<float>& W_hat) {
    std::vector<double> A(wq_hat.begin(), wq_hat.end());
    rotate_both(A, p.I, p.N);
    W_hat.resize(A.size());
    for (int i = 0; i < p.I; ++i) {
        const double su = f16_to_f32(p.suh[static_cast<size_t>(i)]);
        for (int n = 0; n < p.N; ++n) {
            W_hat[static_cast<size_t>(i) * p.N + n] =
                static_cast<float>(A[static_cast<size_t>(i) * p.N + n] * su * f16_to_f32(p.svh[static_cast<size_t>(n)]));
        }
    }
}

void decode_trellis(const uint32_t* words, int I, int N, int K, std::vector<float>& wq) {
    const float* cb = mul1_codebook().data();
    const TileMap& tm = tile_map();
    const int nt = N / 16;
    wq.assign(static_cast<size_t>(I) * N, 0.0f);
    for (int ti = 0; ti < I / 16; ++ti) {
        for (int tn = 0; tn < nt; ++tn) {
            const uint32_t* w = words + (static_cast<size_t>(ti) * nt + tn) * (8u * K);
            for (int p = 0; p < 256; ++p) {
                wq[static_cast<size_t>(ti * 16 + tm.r[p]) * N + tn * 16 + tm.c[p]] = cb[tile_state(w, K, p)];
            }
        }
    }
}

double encode_matrix(const Prepared& p, int K, int threads, std::vector<uint32_t>& words) {
    const int it = p.I / 16, nt = p.N / 16;
    const size_t wpt = 8u * static_cast<size_t>(K);
    words.assign(static_cast<size_t>(it) * nt * wpt, 0u);
    const TileMap& tm = tile_map();
    const int workers = std::max(1, threads);
    std::vector<double> err_sum(static_cast<size_t>(it) * nt, 0.0);
    std::vector<std::unique_ptr<TileEncoder>> enc;
    for (int w = 0; w < workers; ++w) enc.emplace_back(new TileEncoder(K));
    parallel_for(it * nt, workers, [&](int tile, int worker) {
        TileEncoder& e = *enc[static_cast<size_t>(worker)];
        const int ti = tile / nt, tn = tile % nt;
        float x[256];
        for (int q = 0; q < 256; ++q) x[q] = p.wq[static_cast<size_t>(ti * 16 + tm.r[q]) * p.N + tn * 16 + tm.c[q]];
        err_sum[static_cast<size_t>(tile)] = e.encode(x, &words[static_cast<size_t>(tile) * wpt]);
    });
    double tot = 0.0;
    for (double v : err_sum) tot += v;
    return tot / (static_cast<double>(p.I) * p.N);
}

}  // namespace spule::exl3q
