// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0
//
// flash_reference: stage-A parity reference for the NemoChonk family (NemoChonk-Flash first).
//
// An FP32 CPU forward pass of the trunk, computed straight from the EXL3 checkpoint with the
// semantics the engine implements (embedding, 3 wide-residual streams, GDP / sparse-MQA mixers,
// dense / shortcut-MoE FFNs, readout, LM head). The engine writes the matching dump when
// SPULE_DUMP_DIR is set (eager prefill, see dump_begin in core/models/nemochonk_model.cpp), and
// `compare` puts the two side by side block by block.
//
//   flash_reference run --model DIR (--tokens 1,2,3 | --tokens-file F) --out DIR
//                       [--max-blocks N] [--threads 3] [--kv auto|fp8|fp16] [--streams auto|fp32|bf16]
//                       [--gdp-bf16 auto|on|off] [--with-inputs]
//   flash_reference compare REF_DIR ENGINE_DUMP_DIR [--kl-tol 0.01] [--top1-margin 0.5]
//   flash_reference replay --model DIR --engine ENGINE_DUMP_DIR --out DIR [--blocks A:B] [--threads 3]
//                       [--kv auto|fp8|fp16] [--streams auto|fp32|bf16] [--gdp-bf16 auto|on|off]
//                       [--tol 0.01] [--route-gap 0.05] [--route-w-tol 0.01]
//                       [--route-min-same 0.9] [--own-routing]
//   flash_reference self-test
//
// Weights are read from the read-only mmap block by block, and each block's pages are released
// afterwards, so the resident set stays at a few GB for the 422B-parameter checkpoint. The tool
// uses only the CPU; it links spule_core for the loader alone and makes no HIP call.

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

#include "host_reference.hpp"
#include "kernels/fp8_scale.hpp"
#include "loader/hf_config.hpp"
#include "loader/model_archive.hpp"
#include "loader/safetensors_mmap.hpp"

namespace {

using spule::loader::DType;
using spule::loader::HfModelConfig;
using spule::loader::SafetensorsArchive;
using spule::loader::TensorView;

// ---------------------------------------------------------------------------------------------
// Scalar helpers
// ---------------------------------------------------------------------------------------------

float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float round_bf16(float f) {  // round to nearest even, as f32_to_bf16_rne in common_ops.hip
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) return f;
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_f16_bits(float f) {  // round to nearest even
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

float round_f16(float f) { return host_half(f32_to_f16_bits(f)); }

// E4M3 (FN) encode / decode, the host twins of f32_to_e4m3_byte / e4m3_to_f32 in mqa_indexer.hip.
uint8_t f32_to_e4m3(float x) {
    const float m = spule::kernels::kFp8E4m3MaxValue;
    const float c = std::fmin(std::fmax(x, -m), m);
    uint32_t u = 0;
    std::memcpy(&u, &c, sizeof(u));
    const uint32_t sign = (u >> 24) & 0x80u;
    const uint32_t mag = u & 0x7FFFFFFFu;
    if (mag < 0x3C800000u) {
        float fm = 0.0f;
        std::memcpy(&fm, &mag, sizeof(fm));
        return static_cast<uint8_t>(sign | static_cast<uint32_t>(std::nearbyint(fm * 512.0f)));
    }
    const uint32_t rounded = (mag + 0x7FFFFu + ((mag >> 20) & 1u)) & 0xFFF00000u;
    return static_cast<uint8_t>(sign | ((rounded - (120u << 23)) >> 20));
}

float e4m3_to_f32(uint8_t c) {
    const uint32_t mag = c & 0x7Fu;
    const uint32_t sign = static_cast<uint32_t>(c & 0x80u) << 24;
    uint32_t bits = 0;
    if (mag >> 3) {
        bits = (mag << 20) + (120u << 23);
    } else {
        const float sub = static_cast<float>(mag) * 0.001953125f;
        std::memcpy(&bits, &sub, sizeof(bits));
    }
    bits |= sign;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Quantize a group to E4M3 with a UE8M0 scale and return the dequantized values (what the FP8
// KV / indexer-K caches hold).
void fp8_roundtrip_group(float* v, int n, float amax_floor) {
    float amax = 0.0f;
    for (int i = 0; i < n; ++i) amax = std::fmax(amax, std::fabs(v[i]));
    float sc = 0.0f;
    float qsc = 0.0f;
    spule::kernels::ue8m0_scale_from_amax(amax, amax_floor, &sc, &qsc);
    for (int i = 0; i < n; ++i) v[i] = e4m3_to_f32(f32_to_e4m3(v[i] * qsc)) * sc;
}

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// max that keeps a NaN (std::max drops one in its second argument), so verdicts cannot miss it.
double nmax(double a, double b) { return (std::isnan(b) || b > a) ? b : a; }

float clamped_relu_sqr(float x, float c) {  // c <= 0: plain relu^2, as the engine kernels
    if (x <= 0.0f) return 0.0f;
    const float t = c > 0.0f ? c * std::tanh(x / c) : x;
    return t * t;
}

void rmsnorm_row(const float* x, const float* w, float* out, int d, double eps) {
    double ss = 0.0;
    for (int i = 0; i < d; ++i) ss += static_cast<double>(x[i]) * x[i];
    const double inv = 1.0 / std::sqrt(ss / d + eps);
    for (int i = 0; i < d; ++i) out[i] = static_cast<float>(x[i] * inv * w[i]);
}

void layernorm_row(const float* x, const float* w, const float* b, float* out, int d, double eps) {
    double mean = 0.0;
    for (int i = 0; i < d; ++i) mean += x[i];
    mean /= d;
    double var = 0.0;
    for (int i = 0; i < d; ++i) var += (x[i] - mean) * (x[i] - mean);
    const double inv = 1.0 / std::sqrt(var / d + eps);
    for (int i = 0; i < d; ++i) out[i] = static_cast<float>((x[i] - mean) * inv * w[i] + b[i]);
}

void hadamard128(float* v) {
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
    for (int i = 0; i < 128; ++i) v[i] *= inv_sqrt128;
}

// Fault a mapped range in sequentially before it is read in a strided order (EXL3 tile columns),
// so the kernel's readahead streams it instead of serving single random pages.
void prefetch(const uint8_t* p, size_t n) {
    if (p == nullptr || n == 0) return;
    const uintptr_t page = static_cast<uintptr_t>(::sysconf(_SC_PAGESIZE));
    const uintptr_t a = reinterpret_cast<uintptr_t>(p) & ~(page - 1u);
    const uintptr_t b = reinterpret_cast<uintptr_t>(p) + n;
    (void)::madvise(reinterpret_cast<void*>(a), static_cast<size_t>(b - a), MADV_WILLNEED);
    volatile uint8_t sink = 0;
    for (uintptr_t q = a < reinterpret_cast<uintptr_t>(p) ? a + page : a; q < b; q += page) {
        sink = static_cast<uint8_t>(sink + *reinterpret_cast<const uint8_t*>(q));
    }
    sink = static_cast<uint8_t>(sink + p[0]);
    (void)sink;
}

// ---------------------------------------------------------------------------------------------
// Worker pool: run(count, f) calls f(item, worker) for item in [0, count) on `threads` threads.
// ---------------------------------------------------------------------------------------------

class Pool {
public:
    explicit Pool(int threads) : threads_(std::max(1, threads)) {}
    int threads() const { return threads_; }

    template <typename F>
    void run(int count, F&& f) {
        if (count <= 0) return;
        std::atomic<int> next{0};
        auto body = [&](int worker) {
            for (;;) {
                const int i = next.fetch_add(1);
                if (i >= count) break;
                f(i, worker);
            }
        };
        const int n = std::min(threads_, count);
        std::vector<std::thread> th;
        th.reserve(static_cast<size_t>(n - 1));
        for (int w = 1; w < n; ++w) th.emplace_back(body, w);
        body(0);
        for (auto& t : th) t.join();
    }

private:
    int threads_;
};

// ---------------------------------------------------------------------------------------------
// EXL3 linear: y = H128(sum_i H128(x * suh)_i * W[i, :]) * svh, W decoded from the trellis.
// ---------------------------------------------------------------------------------------------

constexpr int kCb3Inst = 0;
constexpr int kCbMcg = 1;
constexpr int kCbMul1 = 2;

std::vector<float> g_lut[3];  // codebook value of each 16-bit state, per codebook

void init_codebooks() {
    for (int cb = 0; cb < 3; ++cb) {
        if (!g_lut[cb].empty()) continue;
        g_lut[cb].resize(65536);
        for (uint32_t s = 0; s < 65536u; ++s) {
            g_lut[cb][s] = host_half(host_codebook(static_cast<uint16_t>(s), cb));
        }
    }
}

// Position p of a 16x16 tile holds W[r_in][c_out] (the layout of test_trellis_parity.hip).
struct TileMap {
    uint8_t r[256];
    uint8_t c[256];
    TileMap() {
        for (int pos = 0; pos < 256; ++pos) {
            const int lane = pos >> 3;
            const int pair = (pos >> 1) & 3;
            r[pos] = static_cast<uint8_t>(2 * (lane & 3) + 8 * (pair & 1) + (pos & 1));
            c[pos] = static_cast<uint8_t>((lane >> 2) + 8 * (pair >> 1));
        }
    }
};
const TileMap kTile;

// The 16 bits that end at bit (pos + 1) * K of the tile's circular bit stream (MSB first per
// 32-bit word): host_state() with a 64-bit window instead of a bit loop.
inline uint32_t tile_state(const uint32_t* w, int words, int K, int pos) {
    int start = (pos + 1) * K - 16;
    if (start < 0) start += 256 * K;
    const int wi = start >> 5;
    const int sh = start & 31;
    const uint64_t win = (static_cast<uint64_t>(w[wi]) << 32) | w[(wi + 1 == words) ? 0 : wi + 1];
    return static_cast<uint32_t>((win >> (48 - sh)) & 0xFFFFu);
}

struct Exl3 {
    std::string name;
    const uint8_t* trellis = nullptr;
    const uint8_t* suh = nullptr;
    const uint8_t* svh = nullptr;
    int I = 0;
    int N = 0;
    int K = 0;
    int cb = kCb3Inst;
};

bool load_exl3(const SafetensorsArchive& a, const std::string& prefix, Exl3& w, std::string& err) {
    const TensorView* t = a.find(prefix + ".trellis");
    const TensorView* su = a.find(prefix + ".suh");
    const TensorView* sv = a.find(prefix + ".svh");
    if (t == nullptr || su == nullptr || sv == nullptr) {
        err = "missing EXL3 linear " + prefix;
        return false;
    }
    if ((t->dtype != DType::I16 && t->dtype != DType::U16) || t->shape.size() != 3 ||
        t->shape[0] <= 0 || t->shape[1] <= 0 || t->shape[2] % 16 != 0) {
        err = "bad trellis " + t->name;
        return false;
    }
    w.name = prefix;
    w.I = static_cast<int>(t->shape[0] * 16);
    w.N = static_cast<int>(t->shape[1] * 16);
    w.K = static_cast<int>(t->shape[2] / 16);
    if (w.K < 1 || w.K > 8 || w.I % 128 != 0 || w.N % 128 != 0 ||
        t->nbytes != static_cast<size_t>(w.I / 16) * (w.N / 16) * 32u * w.K) {
        err = "unsupported trellis shape " + t->name;
        return false;
    }
    if (su->dtype != DType::F16 || su->numel() != w.I || sv->dtype != DType::F16 || sv->numel() != w.N) {
        err = "bad suh/svh for " + prefix;
        return false;
    }
    if (a.find(prefix + ".bias") != nullptr) {
        err = "EXL3 bias not supported by the reference: " + prefix;
        return false;
    }
    w.cb = a.find(prefix + ".mul1") ? kCbMul1 : (a.find(prefix + ".mcg") ? kCbMcg : kCb3Inst);
    w.trellis = t->data;
    w.suh = su->data;
    w.svh = sv->data;
    prefetch(t->data, t->nbytes);
    return true;
}

inline float half_at(const uint8_t* p, size_t i) {
    uint16_t b = 0;
    std::memcpy(&b, p + 2 * i, 2);
    return host_half(b);
}

// Y[T, N] = W(X[T, I]). pool == nullptr runs serially (used inside the per-expert loop).
void exl3_forward(const Exl3& w, const float* X, int T, float* Y, Pool* pool) {
    const int I = w.I;
    const int N = w.N;
    const int K = w.K;
    std::vector<float> xr(static_cast<size_t>(T) * I);
    for (int t = 0; t < T; ++t) {
        float* r = &xr[static_cast<size_t>(t) * I];
        for (int i = 0; i < I; ++i) r[i] = X[static_cast<size_t>(t) * I + i] * half_at(w.suh, i);
        for (int b = 0; b < I; b += 128) hadamard128(r + b);
        static const bool f16_in = std::getenv("FLASHREF_F16_IN") != nullptr;  // debug: FP16 rotated input
        if (f16_in) {
            for (int i = 0; i < I; ++i) r[i] = host_half(f32_to_f16_bits(r[i]));
        }
    }
    const int n_tiles = N / 16;
    const int i_tiles = I / 16;
    const int words = 8 * K;
    const size_t tile_bytes = static_cast<size_t>(words) * 4u;
    const float* lut = g_lut[w.cb].data();
    const int workers = pool ? pool->threads() : 1;
    std::vector<std::vector<float>> acc_buf(static_cast<size_t>(workers));
    auto do_tile_col = [&](int tn, int worker) {
        std::vector<float>& acc = acc_buf[static_cast<size_t>(worker)];
        acc.assign(static_cast<size_t>(T) * 16u, 0.0f);
        uint32_t buf[64];
        float wt[16][16];
        for (int ti = 0; ti < i_tiles; ++ti) {
            std::memcpy(buf, w.trellis + (static_cast<size_t>(ti) * n_tiles + tn) * tile_bytes, tile_bytes);
            for (int pos = 0; pos < 256; ++pos) {
                wt[kTile.r[pos]][kTile.c[pos]] = lut[tile_state(buf, words, K, pos)];
            }
            for (int t = 0; t < T; ++t) {
                const float* xp = &xr[static_cast<size_t>(t) * I + static_cast<size_t>(ti) * 16u];
                float* ap = &acc[static_cast<size_t>(t) * 16u];
                for (int r = 0; r < 16; ++r) {
                    const float xv = xp[r];
                    for (int c = 0; c < 16; ++c) ap[c] += xv * wt[r][c];
                }
            }
        }
        for (int t = 0; t < T; ++t) {
            std::memcpy(Y + static_cast<size_t>(t) * N + static_cast<size_t>(tn) * 16u,
                        &acc[static_cast<size_t>(t) * 16u], 16u * sizeof(float));
        }
    };
    if (pool) {
        pool->run(n_tiles, do_tile_col);
    } else {
        for (int tn = 0; tn < n_tiles; ++tn) do_tile_col(tn, 0);
    }
    for (int t = 0; t < T; ++t) {
        float* y = Y + static_cast<size_t>(t) * N;
        for (int b = 0; b < N; b += 128) hadamard128(y + b);
        for (int n = 0; n < N; ++n) y[n] *= half_at(w.svh, n);
    }
}

// ---------------------------------------------------------------------------------------------
// Plain tensors
// ---------------------------------------------------------------------------------------------

bool vec_f32(const SafetensorsArchive& a, const std::string& name, int64_t expected,
             std::vector<float>& out, std::string& err) {
    const TensorView* t = a.find(name);
    if (t == nullptr) {
        err = "missing tensor " + name;
        return false;
    }
    if (expected >= 0 && t->numel() != expected) {
        err = "size mismatch for " + name + ": " + std::to_string(t->numel()) + " != " +
              std::to_string(expected);
        return false;
    }
    const size_t n = static_cast<size_t>(t->numel());
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        if (t->dtype == DType::F32) {
            std::memcpy(&out[i], t->data + 4 * i, 4);
        } else if (t->dtype == DType::BF16 || t->dtype == DType::F16) {
            uint16_t b = 0;
            std::memcpy(&b, t->data + 2 * i, 2);
            out[i] = (t->dtype == DType::BF16) ? bf16_to_f32(b) : host_half(b);
        } else {
            err = "unsupported dtype for " + name;
            return false;
        }
    }
    return true;
}

struct Mat16 {  // F16 / BF16 matrix [rows, cols], row-major
    const TensorView* t = nullptr;
    int rows = 0;
    int cols = 0;
};

bool load_mat(const SafetensorsArchive& a, const std::string& name, int rows, int cols, Mat16& m,
              std::string& err) {
    const TensorView* t = a.find(name);
    if (t == nullptr || (t->dtype != DType::F16 && t->dtype != DType::BF16) || t->shape.size() != 2 ||
        t->shape[0] != rows || t->shape[1] != cols) {
        err = "missing or mismatched F16/BF16 matrix " + name;
        return false;
    }
    m.t = t;
    m.rows = rows;
    m.cols = cols;
    prefetch(t->data, t->nbytes);
    return true;
}

// Y[T, rows] = X[T, cols] * M^T.
void mat_forward(const Mat16& m, const float* X, int T, float* Y, Pool& pool) {
    const bool bf = m.t->dtype == DType::BF16;
    constexpr int kRowsPerItem = 16;
    const int items = (m.rows + kRowsPerItem - 1) / kRowsPerItem;
    pool.run(items, [&](int it, int) {
        std::vector<float> wrow(static_cast<size_t>(m.cols));
        for (int o = it * kRowsPerItem; o < std::min(m.rows, (it + 1) * kRowsPerItem); ++o) {
            const uint8_t* src = m.t->data + static_cast<size_t>(o) * m.cols * 2u;
            for (int i = 0; i < m.cols; ++i) {
                uint16_t b = 0;
                std::memcpy(&b, src + 2u * i, 2);
                wrow[static_cast<size_t>(i)] = bf ? bf16_to_f32(b) : host_half(b);
            }
            for (int t = 0; t < T; ++t) {
                const float* x = X + static_cast<size_t>(t) * m.cols;
                float s = 0.0f;
                for (int i = 0; i < m.cols; ++i) s += x[i] * wrow[static_cast<size_t>(i)];
                Y[static_cast<size_t>(t) * m.rows + o] = s;
            }
        }
    });
}

// ---------------------------------------------------------------------------------------------
// Dump format shared with the engine: <dir>/index.tsv lines "tag rows cols row0 col0" and one
// <tag>.f32 file of rows x cols little-endian floats per line.
// ---------------------------------------------------------------------------------------------

bool write_dump(const std::string& dir, const std::string& tag, const float* data, int rows, int cols,
                int row0, int col0) {
    const std::string path = dir + "/" + tag + ".f32";
    FILE* f = std::fopen(path.c_str(), "wb");
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    bool ok = f != nullptr && std::fwrite(data, sizeof(float), n, f) == n;
    if (f != nullptr && std::fclose(f) != 0) ok = false;
    FILE* idx = ok ? std::fopen((dir + "/index.tsv").c_str(), "a") : nullptr;
    ok = idx != nullptr && std::fprintf(idx, "%s\t%d\t%d\t%d\t%d\n", tag.c_str(), rows, cols, row0, col0) > 0;
    if (idx != nullptr && std::fclose(idx) != 0) ok = false;
    if (!ok) std::fprintf(stderr, "write failed: %s\n", path.c_str());
    return ok;
}

struct DumpEntry {
    std::string tag;
    int rows = 0;
    int cols = 0;
    int row0 = 0;
    int col0 = 0;
};

std::vector<DumpEntry> read_index(const std::string& dir) {
    std::vector<DumpEntry> out;
    std::ifstream ifs(dir + "/index.tsv");
    std::string line;
    while (std::getline(ifs, line)) {
        std::istringstream ls(line);
        DumpEntry e;
        if (ls >> e.tag >> e.rows >> e.cols >> e.row0 >> e.col0) out.push_back(e);
    }
    return out;
}

bool read_f32(const std::string& path, size_t n, std::vector<float>& out) {
    out.assign(n, 0.0f);
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    const bool ok = std::fread(out.data(), sizeof(float), n, f) == n;
    std::fclose(f);
    return ok;
}

// ---------------------------------------------------------------------------------------------
// Engine dumps (SPULE_DUMP_DIR) and comparison helpers
// ---------------------------------------------------------------------------------------------

struct Chunk {
    std::string dir;
    std::string name;
    unsigned seq = 0;
    int pos0 = 0;
    int n = 0;
};

std::vector<Chunk> list_chunks(const std::string& rank_dir) {
    std::vector<Chunk> out;
    std::error_code ec;
    for (const auto& de : std::filesystem::directory_iterator(rank_dir, ec)) {
        if (!de.is_directory()) continue;
        Chunk c;
        c.name = de.path().filename().string();
        if (std::sscanf(c.name.c_str(), "c%u_p%d_n%d", &c.seq, &c.pos0, &c.n) != 3) continue;
        c.dir = de.path().string();
        out.push_back(c);
    }
    std::sort(out.begin(), out.end(), [](const Chunk& a, const Chunk& b) { return a.seq < b.seq; });
    // The last prompt: from the last chunk at position 0, the contiguous chunks that follow.
    int start = -1;
    for (int i = 0; i < static_cast<int>(out.size()); ++i) {
        if (out[static_cast<size_t>(i)].pos0 == 0) start = i;
    }
    if (start < 0) return {};
    std::vector<Chunk> run{out[static_cast<size_t>(start)]};
    for (size_t i = static_cast<size_t>(start) + 1; i < out.size(); ++i) {
        if (out[i].pos0 != run.back().pos0 + run.back().n) break;
        run.push_back(out[i]);
    }
    return run;
}

// Global [rows, cols] tensor assembled from dump blocks; `have` marks the filled rows.
struct Assembled {
    int rows = 0;
    int cols = 0;
    std::vector<float> v;
    std::vector<uint8_t> have;
};

void place(Assembled& g, const std::string& dir, const DumpEntry& e) {
    std::vector<float> blk;
    if (!read_f32(dir + "/" + e.tag + ".f32", static_cast<size_t>(e.rows) * e.cols, blk)) return;
    for (int r = 0; r < e.rows; ++r) {
        const int gr = e.row0 + r;
        if (gr < 0 || gr >= g.rows || e.col0 < 0 || e.col0 + e.cols > g.cols) continue;
        std::memcpy(&g.v[static_cast<size_t>(gr) * g.cols + e.col0], &blk[static_cast<size_t>(r) * e.cols],
                    static_cast<size_t>(e.cols) * sizeof(float));
        g.have[static_cast<size_t>(gr)] = 1;
    }
}

// The engine's dump of the last prompt: rank directories, their chunks and the token count.
struct EngineDump {
    std::vector<std::string> rank_dirs;
    std::vector<std::vector<Chunk>> chunks;
    int T = 0;

    bool open(const std::string& root) {
        std::error_code ec;
        for (int r = 0; r < 16; ++r) {
            const std::string d = root + "/r" + std::to_string(r);
            if (std::filesystem::is_directory(d, ec)) rank_dirs.push_back(d);
        }
        if (rank_dirs.empty()) rank_dirs.push_back(root);
        for (const auto& d : rank_dirs) chunks.push_back(list_chunks(d));
        if (chunks[0].empty()) return false;
        T = chunks[0].back().pos0 + chunks[0].back().n;
        return true;
    }
    // Numeric modes of the dumped chunks (BF16 streams, BF16 GDP projections, FP8 KV): per mode 0/1
    // when all chunks agree, -2 when they differ, -1 when no chunk recorded it.
    void modes(int out[3]) const {
        for (int i = 0; i < 3; ++i) out[i] = -1;
        for (const Chunk& c : chunks[0]) {
            for (const DumpEntry& e : read_index(c.dir)) {
                std::vector<float> m;
                if (e.tag != "mode" || e.cols != 3 || !read_f32(c.dir + "/mode.f32", 3, m)) continue;
                for (int i = 0; i < 3; ++i) {
                    const int v = m[static_cast<size_t>(i)] != 0.0f ? 1 : 0;
                    out[i] = out[i] == -1 ? v : (out[i] == v ? v : -2);
                }
            }
        }
    }
    // All T rows of a per-token tag (rank 0); false when a row is missing.
    bool rows(const std::string& tag, int cols, std::vector<float>& out) const {
        Assembled g;
        g.rows = T;
        g.cols = cols;
        g.v.assign(static_cast<size_t>(T) * cols, 0.0f);
        g.have.assign(static_cast<size_t>(T), 0);
        for (const Chunk& c : chunks[0]) {
            for (const DumpEntry& e : read_index(c.dir)) {
                if (e.tag == tag && e.cols == cols) place(g, c.dir, e);
            }
        }
        for (uint8_t h : g.have) {
            if (!h) return false;
        }
        out.swap(g.v);
        return true;
    }
};

struct Diff {
    double rel = 0.0;      // ||got - ref|| / ||ref|| over all rows
    double max_row = 0.0;  // largest per-row relative error
};

// A non-finite value on either side makes both numbers NaN, which every verdict treats as a fail.
Diff rel_diff(const std::vector<float>& ref, const std::vector<float>& got, int rows, int cols) {
    Diff d;
    double num = 0.0, den = 0.0;
    for (int r = 0; r < rows; ++r) {
        double rn = 0.0, rd = 0.0;
        for (int i = 0; i < cols; ++i) {
            const size_t k = static_cast<size_t>(r) * cols + i;
            const double e = static_cast<double>(got[k]) - ref[k];
            rn += e * e;
            rd += static_cast<double>(ref[k]) * ref[k];
        }
        num += rn;
        den += rd;
        d.max_row = nmax(d.max_row, std::sqrt(rn / std::max(rd, 1e-30)));
    }
    d.rel = std::sqrt(num / std::max(den, 1e-30));
    if (!std::isfinite(num) || !std::isfinite(den)) {
        d.rel = std::nan("");
        d.max_row = std::nan("");
    }
    return d;
}

// ---------------------------------------------------------------------------------------------
// Forward pass
// ---------------------------------------------------------------------------------------------

struct HcConn {  // wide-residual connection: reader weights, writer weights, 3x3 stream mix
    float rw[3] = {0, 0, 0};
    float ww[3] = {0, 0, 0};
    float mix[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
};

bool load_reader(const SafetensorsArchive& a, const std::string& name, float rw[3], std::string& err) {
    std::vector<float> l;
    if (!vec_f32(a, name, 3, l, err)) return false;
    for (int i = 0; i < 3; ++i) rw[i] = static_cast<float>(sigmoid(l[static_cast<size_t>(i)]));
    return true;
}

// Same parameters as kernels::compute_hc_params.
bool load_conn(const SafetensorsArchive& a, const std::string& prefix, float max_forget, HcConn& c,
               std::string& err) {
    std::vector<float> rl, wl, retl;
    if (!vec_f32(a, prefix + ".reader.read_logit", 3, rl, err) ||
        !vec_f32(a, prefix + ".writer.write_logit", 3, wl, err) ||
        !vec_f32(a, prefix + ".writer.retention_logit", 3, retl, err)) {
        return false;
    }
    for (int i = 0; i < 3; ++i) {
        c.rw[i] = 1.0f / (1.0f + std::exp(-rl[static_cast<size_t>(i)]));
        c.ww[i] = 2.0f * (1.0f / (1.0f + std::exp(-wl[static_cast<size_t>(i)])));
        c.mix[i * 3 + i] = 1.0f - max_forget * (1.0f / (1.0f + std::exp(retl[static_cast<size_t>(i)])));
    }
    return true;
}

// Router agreement with the engine's dumped routing (replay).
struct RouteStats {
    int tokens = 0;
    int same = 0;              // tokens whose expert sets are identical
    double max_flip_gap = 0;   // largest score gap below the reference cutoff of an engine-only expert
    double max_w_err = 0;      // largest relative weight error on tokens with identical sets
};

struct RunOptions {
    std::string model_dir;
    std::string out_dir;
    std::vector<uint32_t> tokens;
    int max_blocks = -1;
    int threads = 3;
    int streams = -1;   // -1 auto (BF16 when T > 8, like the engine), 0 FP32, 1 BF16
    int gdp_bf16 = -1;  // GDP q/k/v/gate projections in BF16: -1 auto (T >= 256 in run, engine's in replay)
    int kv = -1;        // 1 FP8 KV cache, 0 FP16, -1 auto (FP8 in run, engine's in replay)
    bool with_inputs = false;  // also write the replay inputs the engine dumps (s0, in, sc, fin, ids, rw)
};

bool parse_tokens(const std::string& s, std::vector<uint32_t>& out) {
    out.clear();
    std::string cur;
    for (char ch : s + ",") {
        if (ch >= '0' && ch <= '9') {
            cur.push_back(ch);
        } else if (ch == ',' || ch == ' ' || ch == '\n' || ch == '\t' || ch == '\r') {
            if (!cur.empty()) {
                errno = 0;
                const unsigned long v = std::strtoul(cur.c_str(), nullptr, 10);
                if (errno != 0 || v > 0xFFFFFFFFul) return false;
                out.push_back(static_cast<uint32_t>(v));
                cur.clear();
            }
        } else {
            return false;
        }
    }
    return !out.empty();
}

class Reference {
public:
    Reference(const HfModelConfig& cfg, const SafetensorsArchive& a, Pool& pool, const RunOptions& o)
        : cfg_(cfg), a_(a), pool_(pool), opt_(o) {}

    bool run(std::string& err);
    bool replay(const EngineDump& eng, int b0, int b1, bool b1_explicit, double tol, double gap_tol, double w_tol,
                double min_same, bool forced, bool& pass, std::string& err);

private:
    using Rows = std::vector<float>;

    // Wide-residual streams: s_[t][3][D].
    void streams_init(const Rows& x) {
        s_.assign(static_cast<size_t>(T_) * 3u * D_, 0.0f);
        for (int t = 0; t < T_; ++t) {
            for (int r = 0; r < 3; ++r) {
                std::memcpy(&s_[(static_cast<size_t>(t) * 3 + r) * D_], &x[static_cast<size_t>(t) * D_],
                            static_cast<size_t>(D_) * sizeof(float));
            }
        }
    }
    // read: rmsnorm(sum_c rw[c] * s_c) * norm_w.
    void read(const float rw[3], const std::vector<float>& norm_w, Rows& out) const {
        out.assign(static_cast<size_t>(T_) * D_, 0.0f);
        std::vector<float> v(static_cast<size_t>(D_));
        for (int t = 0; t < T_; ++t) {
            const float* st = &s_[static_cast<size_t>(t) * 3u * D_];
            for (int i = 0; i < D_; ++i) {
                v[static_cast<size_t>(i)] = rw[0] * st[i] + rw[1] * st[D_ + i] + rw[2] * st[2 * D_ + i];
            }
            rmsnorm_row(v.data(), norm_w.data(), &out[static_cast<size_t>(t) * D_], D_, eps_);
        }
    }
    // write s_r = sum_c mix[r][c] s_c + ww[r] u, then read the next input (and, for a next MoE
    // block, its shortcut input: the pair kernels) from the unrounded new streams; the BF16
    // kernels store rounded streams but read from the FP32 values.
    void write_read(const HcConn& c, const Rows& u, const float rw[3], const std::vector<float>& norm_w,
                    Rows& out, const float* rw2 = nullptr, const std::vector<float>* norm2 = nullptr,
                    Rows* out2 = nullptr) {
        out.assign(static_cast<size_t>(T_) * D_, 0.0f);
        if (rw2 != nullptr) out2->assign(static_cast<size_t>(T_) * D_, 0.0f);
        std::vector<float> v(static_cast<size_t>(D_));
        std::vector<float> v2(static_cast<size_t>(D_));
        for (int t = 0; t < T_; ++t) {
            float* st = &s_[static_cast<size_t>(t) * 3u * D_];
            const float* ut = &u[static_cast<size_t>(t) * D_];
            for (int i = 0; i < D_; ++i) {
                const float s0 = st[i], s1 = st[D_ + i], s2 = st[2 * D_ + i];
                float n[3];
                for (int r = 0; r < 3; ++r) {
                    n[r] = c.mix[r * 3 + 0] * s0 + c.mix[r * 3 + 1] * s1 + c.mix[r * 3 + 2] * s2 + c.ww[r] * ut[i];
                }
                for (int r = 0; r < 3; ++r) st[r * D_ + i] = bf16_streams_ ? round_bf16(n[r]) : n[r];
                v[static_cast<size_t>(i)] = rw[0] * n[0] + rw[1] * n[1] + rw[2] * n[2];
                if (rw2 != nullptr) v2[static_cast<size_t>(i)] = rw2[0] * n[0] + rw2[1] * n[1] + rw2[2] * n[2];
            }
            rmsnorm_row(v.data(), norm_w.data(), &out[static_cast<size_t>(t) * D_], D_, eps_);
            if (rw2 != nullptr) rmsnorm_row(v2.data(), norm2->data(), &(*out2)[static_cast<size_t>(t) * D_], D_, eps_);
        }
    }

    bool linear(const std::string& prefix, const Rows& x, int in, Rows& y, int out, std::string& err) {
        Exl3 w;
        if (!load_exl3(a_, prefix, w, err)) return false;
        if (w.I != in || w.N != out) {
            err = "shape mismatch for " + prefix + ": " + std::to_string(w.I) + "x" + std::to_string(w.N) +
                  ", expected " + std::to_string(in) + "x" + std::to_string(out);
            return false;
        }
        y.assign(static_cast<size_t>(T_) * out, 0.0f);
        exl3_forward(w, x.data(), T_, y.data(), &pool_);
        return true;
    }

    bool gdp_mixer(const std::string& pfx, const Rows& x, Rows& out, std::string& err);
    bool mqa_mixer(const std::string& pfx, const Rows& x, Rows& out, std::string& err);
    // eng_ids / eng_w: the engine's routing [T, top_k] for RouteStats; forced: compute with it.
    bool moe_ffn(const std::string& pfx, const Rows& ffn_in, const Rows& shortcut, Rows& out, std::string& err,
                 const Rows* eng_ids = nullptr, const Rows* eng_w = nullptr, bool forced = false,
                 RouteStats* rs = nullptr);
    bool dense_ffn(const std::string& pfx, const Rows& ffn_in, Rows& out, std::string& err);
    bool mlp(const std::string& w1, const std::string& w2, const Rows& x, int in, int hidden, Rows& out,
             std::string& err);
    bool dump(const std::string& tag, const Rows& x, int cols) {
        return write_dump(opt_.out_dir, tag, x.data(), T_, cols, 0, 0);
    }

    const HfModelConfig& cfg_;
    const SafetensorsArchive& a_;
    Pool& pool_;
    const RunOptions& opt_;
    int T_ = 0;
    int D_ = 0;
    double eps_ = 1e-5;
    bool bf16_streams_ = false;
    bool gdp_bf16_ = false;
    bool kv_fp8_ = true;
    std::vector<float> s_;
    std::vector<float> last_ids_;  // routing of the last moe_ffn call, [T, top_k]
    std::vector<float> last_wts_;
};

bool Reference::mlp(const std::string& w1, const std::string& w2, const Rows& x, int in, int hidden,
                    Rows& out, std::string& err) {
    Rows h;
    if (!linear(w1, x, in, h, hidden, err)) return false;
    const float c = static_cast<float>(cfg_.squared_relu_tanh_clamp_scale);
    for (float& v : h) v = clamped_relu_sqr(v, c);
    return linear(w2, h, hidden, out, in, err);
}

bool Reference::dense_ffn(const std::string& pfx, const Rows& ffn_in, Rows& out, std::string& err) {
    return mlp(pfx + ".ffn.w1", pfx + ".ffn.w2", ffn_in, D_, static_cast<int>(cfg_.intermediate_size), out, err);
}

bool Reference::gdp_mixer(const std::string& pfx, const Rows& x, Rows& out, std::string& err) {
    const int H = static_cast<int>(cfg_.num_qk_heads);
    const int Dk = static_cast<int>(cfg_.qk_head_dim);
    const int V = static_cast<int>(cfg_.v_head_dim);
    const int P = static_cast<int>(cfg_.num_householder);
    const int kc = static_cast<int>(cfg_.conv_kernel_size);
    if (static_cast<int>(cfg_.num_v_heads) != H) {
        err = "GDP with num_v_heads != num_qk_heads is not supported";
        return false;
    }
    const int q_dim = H * Dk;
    const int k_dim = H * P * Dk;
    const int v_dim = H * P * V;
    const int g_dim = H * V;
    const int C = q_dim + k_dim + v_dim;
    Rows q, k, v, g, alpha, beta;
    Mat16 m_decay, m_beta;
    std::vector<float> conv_w, a_log, dt_bias, o_norm;
    if (!linear(pfx + ".mixer.q_proj", x, D_, q, q_dim, err) ||
        !linear(pfx + ".mixer.k_proj", x, D_, k, k_dim, err) ||
        !linear(pfx + ".mixer.v_proj", x, D_, v, v_dim, err) ||
        !linear(pfx + ".mixer.o_gate_proj", x, D_, g, g_dim, err) ||
        !load_mat(a_, pfx + ".mixer.decay_proj.weight", H, D_, m_decay, err) ||
        !load_mat(a_, pfx + ".mixer.beta_proj.weight", H * P, D_, m_beta, err) ||
        !vec_f32(a_, pfx + ".mixer.conv1d.weight", static_cast<int64_t>(C) * kc, conv_w, err) ||
        !vec_f32(a_, pfx + ".mixer.A_log", H, a_log, err) ||
        !vec_f32(a_, pfx + ".mixer.dt_bias", H, dt_bias, err) ||
        !vec_f32(a_, pfx + ".mixer.o_norm.weight", g_dim, o_norm, err)) {
        return false;
    }
    if (gdp_bf16_) {
        for (Rows* r : {&q, &k, &v, &g}) {
            for (float& val : *r) val = round_bf16(val);
        }
    }
    alpha.assign(static_cast<size_t>(T_) * H, 0.0f);
    beta.assign(static_cast<size_t>(T_) * H * P, 0.0f);
    mat_forward(m_decay, x.data(), T_, alpha.data(), pool_);
    mat_forward(m_beta, x.data(), T_, beta.data(), pool_);

    // Causal depthwise conv over q|k|v channels (zero initial state) + SiLU.
    Rows mixed(static_cast<size_t>(T_) * C);
    pool_.run((C + 255) / 256, [&](int it, int) {
        for (int c = it * 256; c < std::min(C, (it + 1) * 256); ++c) {
            const float* src = nullptr;
            int stride = 0;
            int off = 0;
            if (c < q_dim) {
                src = q.data(); stride = q_dim; off = c;
            } else if (c < q_dim + k_dim) {
                src = k.data(); stride = k_dim; off = c - q_dim;
            } else {
                src = v.data(); stride = v_dim; off = c - q_dim - k_dim;
            }
            for (int t = 0; t < T_; ++t) {
                double acc = 0.0;
                for (int j = 0; j < kc; ++j) {
                    const int ts = t - (kc - 1) + j;
                    if (ts >= 0) acc += static_cast<double>(conv_w[static_cast<size_t>(c) * kc + j]) *
                                        src[static_cast<size_t>(ts) * stride + off];
                }
                mixed[static_cast<size_t>(t) * C + c] = static_cast<float>(acc / (1.0 + std::exp(-acc)));
            }
        }
    });

    // Gated-delta recurrence with P Householder steps per token, state [Dk, V] per head.
    const double lb = cfg_.gdp_decay_lower_bound;
    const double q_scale = 1.0 / std::sqrt(static_cast<double>(Dk));
    const double rms_eps = cfg_.rms_norm_eps;
    Rows o(static_cast<size_t>(T_) * g_dim);
    pool_.run(H, [&](int hi, int) {
        std::vector<double> S(static_cast<size_t>(Dk) * V, 0.0);
        std::vector<double> kn(static_cast<size_t>(Dk));
        std::vector<double> delta(static_cast<size_t>(V));
        const double ssm_a = -std::exp(static_cast<double>(a_log[static_cast<size_t>(hi)]));
        for (int t = 0; t < T_; ++t) {
            const float* mt = &mixed[static_cast<size_t>(t) * C];
            const double xa = static_cast<double>(alpha[static_cast<size_t>(t) * H + hi]) + dt_bias[static_cast<size_t>(hi)];
            const double sp = xa > 20.0 ? xa : std::log1p(std::exp(xa));
            double gl = sp * ssm_a;
            if (lb < 0.0) gl = std::min(std::max(gl, lb), 0.0);
            const double decay = std::exp(gl);
            for (double& sv : S) sv *= decay;
            for (int step = 0; step < P; ++step) {
                const float* k_raw = mt + q_dim + static_cast<size_t>(hi * P + step) * Dk;
                double kn2 = 0.0;
                for (int i = 0; i < Dk; ++i) kn2 += static_cast<double>(k_raw[i]) * k_raw[i];
                const double k_inv = 1.0 / std::sqrt(kn2 + 1e-6);
                for (int i = 0; i < Dk; ++i) kn[static_cast<size_t>(i)] = k_raw[i] * k_inv;
                const double b = sigmoid(beta[static_cast<size_t>(t) * H * P + hi * P + step]);
                const float* v_raw = mt + q_dim + k_dim + static_cast<size_t>(hi * P + step) * V;
                for (int j = 0; j < V; ++j) {
                    double pred = 0.0;
                    for (int i = 0; i < Dk; ++i) pred += S[static_cast<size_t>(i) * V + j] * kn[static_cast<size_t>(i)];
                    delta[static_cast<size_t>(j)] = b * (static_cast<double>(v_raw[j]) - pred);
                }
                for (int i = 0; i < Dk; ++i) {
                    for (int j = 0; j < V; ++j) {
                        S[static_cast<size_t>(i) * V + j] += kn[static_cast<size_t>(i)] * delta[static_cast<size_t>(j)];
                    }
                }
            }
            const float* q_raw = mt + static_cast<size_t>(hi) * Dk;
            double qn2 = 0.0;
            for (int i = 0; i < Dk; ++i) qn2 += static_cast<double>(q_raw[i]) * q_raw[i];
            const double q_inv = (1.0 / std::sqrt(qn2 + 1e-6)) * q_scale;
            // Output, then gate (SiLU) and per-head RMSNorm.
            std::vector<double> ov(static_cast<size_t>(V));
            double ss = 0.0;
            for (int j = 0; j < V; ++j) {
                double acc = 0.0;
                for (int i = 0; i < Dk; ++i) acc += S[static_cast<size_t>(i) * V + j] * (q_raw[i] * q_inv);
                const float of = static_cast<float>(acc);
                const double gv = g[static_cast<size_t>(t) * g_dim + hi * V + j];
                ov[static_cast<size_t>(j)] = of * (gv / (1.0 + std::exp(-gv)));
                ss += ov[static_cast<size_t>(j)] * ov[static_cast<size_t>(j)];
            }
            const double inv = 1.0 / std::sqrt(ss / V + rms_eps);
            for (int j = 0; j < V; ++j) {
                o[static_cast<size_t>(t) * g_dim + hi * V + j] =
                    static_cast<float>(ov[static_cast<size_t>(j)] * inv * o_norm[static_cast<size_t>(hi * V + j)]);
            }
        }
    });
    return linear(pfx + ".mixer.o_proj", o, g_dim, out, D_, err);
}

bool Reference::mqa_mixer(const std::string& pfx, const Rows& x, Rows& out, std::string& err) {
    const int Hq = static_cast<int>(cfg_.num_attention_heads);
    const int hd = static_cast<int>(cfg_.head_dim);
    const int kv_dim = static_cast<int>(cfg_.num_key_value_heads) * hd;
    const int ih = static_cast<int>(cfg_.dsa_n_heads);
    const int id = static_cast<int>(cfg_.dsa_head_dim);
    const int topk = static_cast<int>(cfg_.dsa_topk);
    const double dsa_eps = cfg_.dsa_norm_eps;
    if (kv_dim != hd || hd != 256 || id != 128) {
        err = "MQA reference expects one 256-wide KV head and a 128-wide indexer";
        return false;
    }
    Rows q, k, v, ik;
    Mat16 m_wk, m_wproj;
    std::vector<float> kn_w, kn_b, qn_w, qn_b;
    if (!linear(pfx + ".mixer.q_proj", x, D_, q, Hq * hd, err) ||
        !linear(pfx + ".mixer.k_proj", x, D_, k, kv_dim, err) ||
        !linear(pfx + ".mixer.v_proj", x, D_, v, kv_dim, err) ||
        !load_mat(a_, pfx + ".mixer.indexer_wk.weight", id, D_, m_wk, err) ||
        !load_mat(a_, pfx + ".mixer.indexer_weights_proj.weight", ih, D_, m_wproj, err) ||
        !vec_f32(a_, pfx + ".mixer.indexer_k_norm.weight", id, kn_w, err) ||
        !vec_f32(a_, pfx + ".mixer.indexer_k_norm.bias", id, kn_b, err) ||
        !vec_f32(a_, pfx + ".mixer.indexer_q_input_norm.weight", D_, qn_w, err) ||
        !vec_f32(a_, pfx + ".mixer.indexer_q_input_norm.bias", D_, qn_b, err)) {
        return false;
    }
    ik.assign(static_cast<size_t>(T_) * id, 0.0f);
    mat_forward(m_wk, x.data(), T_, ik.data(), pool_);
    for (int t = 0; t < T_; ++t) {
        float* r = &ik[static_cast<size_t>(t) * id];
        layernorm_row(r, kn_w.data(), kn_b.data(), r, id, dsa_eps);
    }
    // Cache contents: FP8 (E4M3 + UE8M0 per 128 group; indexer K one scale per row) or FP16.
    for (int t = 0; t < T_; ++t) {
        float* kr = &k[static_cast<size_t>(t) * hd];
        float* vr = &v[static_cast<size_t>(t) * hd];
        float* ir = &ik[static_cast<size_t>(t) * id];
        if (kv_fp8_) {
            for (int gi = 0; gi < hd / 128; ++gi) {
                fp8_roundtrip_group(kr + gi * 128, 128, 0.0f);
                fp8_roundtrip_group(vr + gi * 128, 128, 0.0f);
            }
            fp8_roundtrip_group(ir, id, 1e-10f);
        } else {
            for (int i = 0; i < hd; ++i) {
                kr[i] = round_f16(kr[i]);
                vr[i] = round_f16(vr[i]);
            }
            for (int i = 0; i < id; ++i) ir[i] = round_f16(ir[i]);
        }
    }
    // Rows t with t + 1 <= topk attend to every causal key; later rows to the indexer's top-k.
    const int dense_n = std::min(T_, topk);
    const int sparse_n = T_ - dense_n;
    std::vector<std::vector<int>> sel(static_cast<size_t>(sparse_n));
    if (sparse_n > 0) {
        Rows xs(x.begin() + static_cast<std::ptrdiff_t>(dense_n) * D_, x.end());
        Rows xn(xs.size());
        for (int r = 0; r < sparse_n; ++r) {
            layernorm_row(&xs[static_cast<size_t>(r) * D_], qn_w.data(), qn_b.data(), &xn[static_cast<size_t>(r) * D_], D_, dsa_eps);
        }
        Rows iq(static_cast<size_t>(sparse_n) * ih * id), iw(static_cast<size_t>(sparse_n) * ih);
        const std::string wq_b = pfx + ".mixer.indexer_wq_b";
        if (a_.find(wq_b + ".trellis") != nullptr) {
            Exl3 w;
            if (!load_exl3(a_, wq_b, w, err)) return false;
            if (w.I != D_ || w.N != ih * id) {
                err = "indexer_wq_b shape mismatch";
                return false;
            }
            exl3_forward(w, xn.data(), sparse_n, iq.data(), &pool_);
        } else {
            Mat16 m;
            if (!load_mat(a_, wq_b + ".weight", ih * id, D_, m, err)) return false;
            mat_forward(m, xn.data(), sparse_n, iq.data(), pool_);
        }
        mat_forward(m_wproj, xs.data(), sparse_n, iw.data(), pool_);
        const double iscale = 1.0 / std::sqrt(static_cast<double>(ih * id));
        pool_.run(sparse_n, [&](int r, int) {
            const int t = dense_n + r;
            std::vector<std::pair<double, int>> sc(static_cast<size_t>(t + 1));
            for (int j = 0; j <= t; ++j) {
                double total = 0.0;
                for (int h = 0; h < ih; ++h) {
                    double dot = 0.0;
                    const float* qh = &iq[(static_cast<size_t>(r) * ih + h) * id];
                    const float* kj = &ik[static_cast<size_t>(j) * id];
                    for (int d = 0; d < id; ++d) dot += static_cast<double>(qh[d]) * kj[d];
                    if (dot > 0.0) total += dot * (iw[static_cast<size_t>(r) * ih + h] * iscale);
                }
                sc[static_cast<size_t>(j)] = {total, j};
            }
            std::partial_sort(sc.begin(), sc.begin() + topk, sc.end(), [](const auto& l, const auto& rr) {
                return l.first != rr.first ? l.first > rr.first : l.second < rr.second;
            });
            auto& s = sel[static_cast<size_t>(r)];
            s.resize(static_cast<size_t>(topk));
            for (int i = 0; i < topk; ++i) s[static_cast<size_t>(i)] = sc[static_cast<size_t>(i)].second;
        });
    }
    const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
    Rows att(static_cast<size_t>(T_) * Hq * hd);
    pool_.run(T_, [&](int t, int) {
        std::vector<int> keys;
        if (t < dense_n) {
            keys.resize(static_cast<size_t>(t + 1));
            for (int j = 0; j <= t; ++j) keys[static_cast<size_t>(j)] = j;
        } else {
            keys = sel[static_cast<size_t>(t - dense_n)];
        }
        std::vector<double> sc(keys.size());
        std::vector<double> acc(static_cast<size_t>(hd));
        for (int h = 0; h < Hq; ++h) {
            const float* qh = &q[(static_cast<size_t>(t) * Hq + h) * hd];
            double m = -1e300;
            for (size_t i = 0; i < keys.size(); ++i) {
                const float* kp = &k[static_cast<size_t>(keys[i]) * hd];
                double dot = 0.0;
                for (int d = 0; d < hd; ++d) dot += static_cast<double>(qh[d]) * kp[d];
                sc[i] = dot * scale;
                m = std::max(m, sc[i]);
            }
            double l = 0.0;
            std::fill(acc.begin(), acc.end(), 0.0);
            for (size_t i = 0; i < keys.size(); ++i) {
                const double wv = std::exp(sc[i] - m);
                l += wv;
                const float* vp = &v[static_cast<size_t>(keys[i]) * hd];
                for (int d = 0; d < hd; ++d) acc[static_cast<size_t>(d)] += wv * vp[d];
            }
            for (int d = 0; d < hd; ++d) {
                att[(static_cast<size_t>(t) * Hq + h) * hd + d] = static_cast<float>(acc[static_cast<size_t>(d)] / l);
            }
        }
    });
    return linear(pfx + ".mixer.o_proj", att, Hq * hd, out, D_, err);
}

bool Reference::moe_ffn(const std::string& pfx, const Rows& ffn_in, const Rows& shortcut, Rows& out,
                        std::string& err, const Rows* eng_ids, const Rows* eng_w, bool forced, RouteStats* rs) {
    const std::string f = pfx + ".ffn";
    const int E = static_cast<int>(cfg_.num_routed_experts);
    const int topk = static_cast<int>(cfg_.num_experts_per_tok);
    const int L = static_cast<int>(cfg_.moe_expert_latent_dim);
    const int Hx = static_cast<int>(cfg_.moe_expert_hidden_dim);
    const bool bias_on_logits = cfg_.moe_router_bias_space == "logit";
    const double rscale = cfg_.moe_routed_scale;
    Mat16 gate;
    std::vector<float> bias, rnorm;
    if (!load_mat(a_, f + ".gate.weight", E, D_, gate, err) ||
        !vec_f32(a_, f + ".router_biases", E, bias, err) ||
        !vec_f32(a_, f + ".routed_expert_norm.weight", L, rnorm, err)) {
        return false;
    }
    Rows logits(static_cast<size_t>(T_) * E);
    mat_forward(gate, shortcut.data(), T_, logits.data(), pool_);
    std::vector<int> ids(static_cast<size_t>(T_) * topk);
    std::vector<float> wts(static_cast<size_t>(T_) * topk);
    for (int t = 0; t < T_; ++t) {
        std::vector<std::pair<double, int>> cand(static_cast<size_t>(E));
        std::vector<double> pr(static_cast<size_t>(E));
        for (int e = 0; e < E; ++e) {
            const double lg = logits[static_cast<size_t>(t) * E + e];
            pr[static_cast<size_t>(e)] = sigmoid(lg);
            cand[static_cast<size_t>(e)] = {(bias_on_logits ? lg : pr[static_cast<size_t>(e)]) + bias[static_cast<size_t>(e)], e};
        }
        std::partial_sort(cand.begin(), cand.begin() + topk, cand.end(), [](const auto& l, const auto& r) {
            return l.first != r.first ? l.first > r.first : l.second < r.second;
        });
        double wsum = 0.0;
        for (int i = 0; i < topk; ++i) wsum += pr[static_cast<size_t>(cand[static_cast<size_t>(i)].second)];
        for (int i = 0; i < topk; ++i) {
            const int e = cand[static_cast<size_t>(i)].second;
            ids[static_cast<size_t>(t) * topk + i] = e;
            wts[static_cast<size_t>(t) * topk + i] = static_cast<float>(pr[static_cast<size_t>(e)] * (rscale / wsum));
        }
        if (eng_ids != nullptr && eng_w != nullptr && rs != nullptr) {
            ++rs->tokens;
            std::vector<double> score(static_cast<size_t>(E));
            for (const auto& cs : cand) score[static_cast<size_t>(cs.second)] = cs.first;
            const double cutoff = cand[static_cast<size_t>(topk - 1)].first;
            std::map<int, float> mine, theirs;
            for (int i = 0; i < topk; ++i) {
                mine[ids[static_cast<size_t>(t) * topk + i]] = wts[static_cast<size_t>(t) * topk + i];
                const float fid = (*eng_ids)[static_cast<size_t>(t) * topk + i];
                if (!std::isfinite(fid)) {
                    err = "engine routing has a non-finite expert id";
                    return false;
                }
                const int ee = static_cast<int>(fid);
                theirs[ee] = (*eng_w)[static_cast<size_t>(t) * topk + i];
            }
            bool same = mine.size() == theirs.size();
            for (const auto& kv : theirs) {
                if (kv.first < 0 || kv.first >= E) {
                    err = "engine routing has an invalid expert id";
                    return false;
                }
                if (mine.count(kv.first) == 0) {
                    same = false;
                    rs->max_flip_gap = nmax(rs->max_flip_gap, cutoff - score[static_cast<size_t>(kv.first)]);
                }
            }
            if (same) {
                ++rs->same;
                for (const auto& kv : mine) {
                    const double we = theirs[kv.first];
                    rs->max_w_err = nmax(rs->max_w_err, std::fabs(we - kv.second) / std::max(1e-12, std::fabs(static_cast<double>(kv.second))));
                }
            }
        }
    }
    if (forced) {
        for (size_t i = 0; i < ids.size(); ++i) {
            ids[i] = static_cast<int>((*eng_ids)[i]);
            wts[i] = (*eng_w)[i];
        }
    }
    last_ids_.assign(ids.begin(), ids.end());
    last_wts_ = wts;
    Rows lat_in;
    if (!linear(f + ".routed_expert_down_proj", shortcut, D_, lat_in, L, err)) return false;

    // Group the (token, slot) pairs per expert and run each used expert once on its rows.
    std::vector<std::vector<int>> rows_of(static_cast<size_t>(E));
    for (int s = 0; s < T_ * topk; ++s) rows_of[static_cast<size_t>(ids[static_cast<size_t>(s)])].push_back(s);
    std::vector<int> used;
    for (int e = 0; e < E; ++e) {
        if (!rows_of[static_cast<size_t>(e)].empty()) used.push_back(e);
    }
    Rows slot_out(static_cast<size_t>(T_) * topk * L, 0.0f);
    std::vector<std::string> errs(used.size());
    const float c = static_cast<float>(cfg_.squared_relu_tanh_clamp_scale);
    pool_.run(static_cast<int>(used.size()), [&](int ui, int) {
        const int e = used[static_cast<size_t>(ui)];
        const auto& slots = rows_of[static_cast<size_t>(e)];
        const int n = static_cast<int>(slots.size());
        Exl3 w1, w2;
        std::string& e_err = errs[static_cast<size_t>(ui)];
        const std::string ep = f + ".experts." + std::to_string(e);
        if (!load_exl3(a_, ep + ".w1", w1, e_err) || !load_exl3(a_, ep + ".w2", w2, e_err)) return;
        if (w1.I != L || w1.N != Hx || w2.I != Hx || w2.N != L) {
            e_err = "expert shape mismatch " + ep;
            return;
        }
        Rows xe(static_cast<size_t>(n) * L), h(static_cast<size_t>(n) * Hx), oe(static_cast<size_t>(n) * L);
        for (int i = 0; i < n; ++i) {
            const int t = slots[static_cast<size_t>(i)] / topk;
            std::memcpy(&xe[static_cast<size_t>(i) * L], &lat_in[static_cast<size_t>(t) * L], static_cast<size_t>(L) * sizeof(float));
        }
        exl3_forward(w1, xe.data(), n, h.data(), nullptr);
        if (std::getenv("FLASHREF_PROBE_ROWS") != nullptr) {  // pre-activation range per expert
            float mx = 0.0f;
            for (float hv : h) mx = std::max(mx, std::fabs(hv));
            if (mx > 60000.0f) std::printf("probe %s expert %d: |w1 x| max %.4g\n", f.c_str(), e, mx);
        }
        for (float& hv : h) hv = clamped_relu_sqr(hv, c);
        exl3_forward(w2, h.data(), n, oe.data(), nullptr);
        for (int i = 0; i < n; ++i) {
            std::memcpy(&slot_out[static_cast<size_t>(slots[static_cast<size_t>(i)]) * L], &oe[static_cast<size_t>(i) * L],
                        static_cast<size_t>(L) * sizeof(float));
        }
    });
    for (const auto& e : errs) {
        if (!e.empty()) {
            err = e;
            return false;
        }
    }
    Rows lat(static_cast<size_t>(T_) * L, 0.0f);
    for (int t = 0; t < T_; ++t) {
        float* dst = &lat[static_cast<size_t>(t) * L];
        for (int s = 0; s < topk; ++s) {
            const float wv = wts[static_cast<size_t>(t) * topk + s];
            const float* src = &slot_out[(static_cast<size_t>(t) * topk + s) * L];
            for (int i = 0; i < L; ++i) dst[i] += wv * src[i];
        }
        if (std::getenv("FLASHREF_LATENT_RMS") != nullptr) {  // debug: latent rms before the norm
            double ss = 0.0;
            for (int i = 0; i < L; ++i) ss += static_cast<double>(dst[i]) * dst[i];
            std::printf("latent %s row %d rms %.3e\n", f.c_str(), t, std::sqrt(ss / L));
        }
        rmsnorm_row(dst, rnorm.data(), dst, L, eps_);
    }
    Rows routed, shared;
    if (!linear(f + ".routed_expert_up_proj", lat, L, routed, D_, err) ||
        !mlp(f + ".shared_w1", f + ".shared_w2", ffn_in, D_, static_cast<int>(cfg_.moe_expert_hidden_dim), shared, err)) {
        return false;
    }
    out.resize(routed.size());
    for (size_t i = 0; i < out.size(); ++i) out[i] = routed[i] + shared[i];
    // Debug probe (FLASHREF_PROBE_ROWS=t,t,...): for each listed row, the FFN output with one routed
    // slot left out at a time ([top_k, D] in probe.<layer>.t<row>), to find a lost expert contribution.
    if (const char* pr = std::getenv("FLASHREF_PROBE_ROWS"); pr != nullptr && pr[0] != '\0') {
        std::vector<uint32_t> rows;
        if (parse_tokens(pr, rows)) {
            const std::string tag = "probe." + pfx.substr(pfx.rfind('.') + 1);
            for (uint32_t tr : rows) {
                const int t = static_cast<int>(tr);
                if (t >= T_) continue;
                std::printf("probe %s row %d:", f.c_str(), t);
                for (int s2 = 0; s2 < topk; ++s2) {
                    const float* src = &slot_out[(static_cast<size_t>(t) * topk + s2) * L];
                    double mx = 0.0, nn = 0.0;
                    for (int i = 0; i < L; ++i) {
                        mx = std::max(mx, static_cast<double>(std::fabs(src[i])));
                        nn += static_cast<double>(src[i]) * src[i];
                    }
                    std::printf(" [e%d w%.3f max %.3g norm %.3g]", ids[static_cast<size_t>(t) * topk + s2],
                                wts[static_cast<size_t>(t) * topk + s2], mx, std::sqrt(nn));
                }
                std::printf("\n");
                Rows lv(static_cast<size_t>(topk) * L, 0.0f), up;
                for (int drop = 0; drop < topk; ++drop) {
                    float* dst = &lv[static_cast<size_t>(drop) * L];
                    for (int s2 = 0; s2 < topk; ++s2) {
                        if (s2 == drop) continue;
                        const float wv = wts[static_cast<size_t>(t) * topk + s2];
                        const float* src = &slot_out[(static_cast<size_t>(t) * topk + s2) * L];
                        for (int i = 0; i < L; ++i) dst[i] += wv * src[i];
                    }
                    rmsnorm_row(dst, rnorm.data(), dst, L, eps_);
                }
                const int saved_t = T_;
                T_ = topk;
                const bool ok = linear(f + ".routed_expert_up_proj", lv, L, up, D_, err);
                T_ = saved_t;
                if (!ok) return false;
                for (int drop = 0; drop < topk; ++drop) {
                    for (int i = 0; i < D_; ++i) up[static_cast<size_t>(drop) * D_ + i] += shared[static_cast<size_t>(t) * D_ + i];
                }
                (void)write_dump(opt_.out_dir, tag + ".t" + std::to_string(t), up.data(), topk, D_, 0, 0);
                // Swap probe: slot k's expert evaluated on every token's latent input t2 ([top_k * T, D]).
                Rows sw(static_cast<size_t>(topk) * T_ * L, 0.0f);
                for (int k = 0; k < topk; ++k) {
                    const int e = ids[static_cast<size_t>(t) * topk + k];
                    const std::string ep = f + ".experts." + std::to_string(e);
                    Exl3 w1, w2;
                    if (!load_exl3(a_, ep + ".w1", w1, err) || !load_exl3(a_, ep + ".w2", w2, err)) return false;
                    Rows h(static_cast<size_t>(T_) * Hx), oe(static_cast<size_t>(T_) * L);
                    exl3_forward(w1, lat_in.data(), T_, h.data(), &pool_);
                    for (float& hv : h) hv = clamped_relu_sqr(hv, c);
                    exl3_forward(w2, h.data(), T_, oe.data(), &pool_);
                    for (int t2 = 0; t2 < T_; ++t2) {
                        float* dst = &sw[(static_cast<size_t>(k) * T_ + t2) * L];
                        for (int s2 = 0; s2 < topk; ++s2) {
                            const float wv = wts[static_cast<size_t>(t) * topk + s2];
                            const float* src = s2 == k ? &oe[static_cast<size_t>(t2) * L]
                                                       : &slot_out[(static_cast<size_t>(t) * topk + s2) * L];
                            for (int i = 0; i < L; ++i) dst[i] += wv * src[i];
                        }
                        rmsnorm_row(dst, rnorm.data(), dst, L, eps_);
                    }
                }
                Rows swu;
                const int saved_t2 = T_;
                T_ = topk * saved_t2;
                const bool ok2 = linear(f + ".routed_expert_up_proj", sw, L, swu, D_, err);
                T_ = saved_t2;
                if (!ok2) return false;
                for (size_t q = 0; q < static_cast<size_t>(topk) * T_; ++q) {
                    for (int i = 0; i < D_; ++i) swu[q * D_ + i] += shared[static_cast<size_t>(t) * D_ + i];
                }
                (void)write_dump(opt_.out_dir, tag + ".swap.t" + std::to_string(t), swu.data(), topk * T_, D_, 0, 0);
            }
        }
    }
    return true;
}

bool Reference::run(std::string& err) {
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();
    auto secs = [&]() { return std::chrono::duration<double>(Clock::now() - t_start).count(); };
    T_ = static_cast<int>(opt_.tokens.size());
    D_ = static_cast<int>(cfg_.hidden_size);
    eps_ = cfg_.rms_norm_eps;
    bf16_streams_ = opt_.streams < 0 ? (T_ > 8 && (D_ % 8) == 0 && D_ <= 6144) : (opt_.streams == 1);
    gdp_bf16_ = opt_.gdp_bf16 < 0 ? T_ >= 256 : (opt_.gdp_bf16 == 1);
    kv_fp8_ = opt_.kv != 0;
    {
        const float mode[3] = {bf16_streams_ ? 1.0f : 0.0f, gdp_bf16_ ? 1.0f : 0.0f, kv_fp8_ ? 1.0f : 0.0f};
        if (!write_dump(opt_.out_dir, "mode", mode, 1, 3, 0, 0)) {
            err = "cannot write the mode record";
            return false;
        }
    }
    if (cfg_.wide_residual_num_streams != 3) {
        err = "the reference implements 3 wide-residual streams only";
        return false;
    }
    std::vector<spule::loader::LayerSpec> specs;
    if (!spule::loader::parse_hybrid_layer_pattern(cfg_.hybrid_layer_pattern, specs, err)) return false;
    const int n_blocks = opt_.max_blocks >= 0 ? std::min<int>(opt_.max_blocks, static_cast<int>(specs.size()))
                                              : static_cast<int>(specs.size());
    const bool full = n_blocks == static_cast<int>(specs.size());
    std::printf("reference: T=%d D=%d blocks=%d/%zu streams=%s gdp_qkv=%s kv=%s threads=%d\n", T_, D_, n_blocks,
                specs.size(), bf16_streams_ ? "bf16" : "fp32", gdp_bf16_ ? "bf16" : "fp32",
                kv_fp8_ ? "fp8" : "fp16", pool_.threads());

    // Embedding (BF16/F16/F32 table).
    const std::string emb_name = "model.language_model.embed_tokens.weight";
    const TensorView* emb = a_.find(emb_name);
    if (emb == nullptr || emb->shape.size() != 2 || emb->shape[1] != D_ ||
        (emb->dtype != DType::BF16 && emb->dtype != DType::F16 && emb->dtype != DType::F32)) {
        err = "the reference needs an unquantized token embedding " + emb_name;
        return false;
    }
    Rows x(static_cast<size_t>(T_) * D_);
    const size_t esz = spule::loader::dtype_size(emb->dtype);
    for (int t = 0; t < T_; ++t) {
        const uint32_t tok = opt_.tokens[static_cast<size_t>(t)];
        if (tok >= static_cast<uint64_t>(emb->shape[0])) {
            err = "token id out of range: " + std::to_string(tok);
            return false;
        }
        for (int i = 0; i < D_; ++i) {
            const uint8_t* p = emb->data + (static_cast<size_t>(tok) * D_ + i) * esz;
            float val = 0.0f;
            if (emb->dtype == DType::F32) {
                std::memcpy(&val, p, 4);
            } else {
                uint16_t b = 0;
                std::memcpy(&b, p, 2);
                val = emb->dtype == DType::BF16 ? bf16_to_f32(b) : host_half(b);
            }
            x[static_cast<size_t>(t) * D_ + i] = val;
        }
    }
    a_.release_pages(*emb);
    if (bf16_streams_) {
        for (float& val : x) val = round_bf16(val);  // the BF16 stream init stores rounded values
    }
    streams_init(x);

    const float max_forget = static_cast<float>(cfg_.wide_residual_max_forget);
    auto pfx_of = [](int il) { return "model.language_model.layers." + std::to_string(il); };
    // Input of block 0: attention read (+ shortcut read for MoE blocks).
    Rows x_attn, shortcut;
    HcConn attn_c;
    std::vector<float> attn_norm;
    float sc_rw[3];
    std::vector<float> sc_norm;
    auto prep_inputs = [&](int il, std::string& e) -> bool {
        const std::string p = pfx_of(il);
        if (!load_conn(a_, p + ".attention_connection", max_forget, attn_c, e) ||
            !vec_f32(a_, p + ".attention_norm.weight", D_, attn_norm, e)) {
            return false;
        }
        if (specs[static_cast<size_t>(il)].ffn == spule::loader::FfnType::Moe) {
            if (!load_reader(a_, p + ".ffn.shortcut_moe_reader.read_logit", sc_rw, e) ||
                !vec_f32(a_, p + ".ffn.shortcut_moe_pre_norm.weight", D_, sc_norm, e)) {
                return false;
            }
            read(sc_rw, sc_norm, shortcut);
        }
        read(attn_c.rw, attn_norm, x_attn);
        return true;
    };
    if (n_blocks > 0 && !prep_inputs(0, err)) return false;

    float final_rw[3];
    std::vector<float> final_norm;
    if (!load_reader(a_, "model.language_model.wide_residual_readout.read_logit", final_rw, err) ||
        !vec_f32(a_, "model.language_model.norm.weight", D_, final_norm, err)) {
        return false;
    }

    for (int il = 0; il < n_blocks; ++il) {
        const auto& spec = specs[static_cast<size_t>(il)];
        const std::string p = pfx_of(il);
        const std::string bt = "b" + std::to_string(il);
        if (opt_.with_inputs &&
            (!dump(bt + ".s0", s_, 3 * D_) || !dump(bt + ".in", x_attn, D_) ||
             (spec.ffn == spule::loader::FfnType::Moe && !dump(bt + ".sc", shortcut, D_)))) {
            return false;
        }
        Rows mix_out;
        const bool ok = spec.mixer == spule::loader::MixerType::Gdp ? gdp_mixer(p, x_attn, mix_out, err)
                                                                     : mqa_mixer(p, x_attn, mix_out, err);
        if (!ok || !dump("b" + std::to_string(il) + ".mix", mix_out, D_)) return false;

        // Readers that follow this block: the next block's attention input (plus its shortcut
        // input when it is a MoE block) or the final readout.
        const bool last = il + 1 == static_cast<int>(specs.size());
        HcConn next_c;
        std::vector<float> next_norm;
        const float* next_rw = final_rw;
        const std::vector<float>* next_nw = &final_norm;
        float next_sc_rw[3] = {0.0f, 0.0f, 0.0f};
        std::vector<float> next_sc_norm;
        const bool next_moe = !last && specs[static_cast<size_t>(il + 1)].ffn == spule::loader::FfnType::Moe;
        if (!last) {
            const std::string pn = pfx_of(il + 1);
            if (!load_conn(a_, pn + ".attention_connection", max_forget, next_c, err) ||
                !vec_f32(a_, pn + ".attention_norm.weight", D_, next_norm, err)) {
                return false;
            }
            if (next_moe && (!load_reader(a_, pn + ".ffn.shortcut_moe_reader.read_logit", next_sc_rw, err) ||
                             !vec_f32(a_, pn + ".ffn.shortcut_moe_pre_norm.weight", D_, next_sc_norm, err))) {
                return false;
            }
            next_rw = next_c.rw;
            next_nw = &next_norm;
        }
        Rows x_next, sc_next;
        const float* sc_rw_arg = next_moe ? next_sc_rw : nullptr;
        if (spec.ffn == spule::loader::FfnType::None) {
            write_read(attn_c, mix_out, next_rw, *next_nw, x_next, sc_rw_arg, &next_sc_norm, &sc_next);
        } else {
            HcConn ffn_c;
            std::vector<float> ffn_norm;
            if (!load_conn(a_, p + ".ffn_connection", max_forget, ffn_c, err) ||
                !vec_f32(a_, p + ".ffn_norm.weight", D_, ffn_norm, err)) {
                return false;
            }
            Rows ffn_in, ffn_out;
            write_read(attn_c, mix_out, ffn_c.rw, ffn_norm, ffn_in);
            if (opt_.with_inputs && !dump(bt + ".fin", ffn_in, D_)) return false;
            const bool is_moe = spec.ffn == spule::loader::FfnType::Moe;
            const bool fok = is_moe ? moe_ffn(p, ffn_in, shortcut, ffn_out, err) : dense_ffn(p, ffn_in, ffn_out, err);
            if (!fok || !dump(bt + ".ffn", ffn_out, D_)) return false;
            const int topk = static_cast<int>(cfg_.num_experts_per_tok);
            if (opt_.with_inputs && is_moe &&
                (!dump(bt + ".ids", last_ids_, topk) || !dump(bt + ".rw", last_wts_, topk))) {
                return false;
            }
            write_read(ffn_c, ffn_out, next_rw, *next_nw, x_next, sc_rw_arg, &next_sc_norm, &sc_next);
        }
        if (!dump("b" + std::to_string(il) + ".x", x_next, D_)) return false;
        const uint64_t released = a_.release_pages_with_prefix(p + ".");
        std::printf("  block %2d %s%s done  %.1f s  (%.2f GB released)\n", il,
                    spec.mixer == spule::loader::MixerType::Gdp ? "GDP" : "MQA",
                    spec.ffn == spule::loader::FfnType::Moe ? "+MoE"
                    : spec.ffn == spule::loader::FfnType::Dense ? "+dense" : "",
                    secs(), static_cast<double>(released) / 1e9);
        std::fflush(stdout);
        x_attn.swap(x_next);
        if (il + 1 < n_blocks) {
            attn_c = next_c;
            attn_norm = next_norm;
            if (next_moe) shortcut.swap(sc_next);
        }
    }
    if (!full) {
        std::printf("reference: stopped after %d blocks (no logits)  %.1f s\n", n_blocks, secs());
        return true;
    }

    // LM head on the last (at most 64) rows, as the engine dump.
    const int rows = std::min(T_, 64);
    const int r0 = T_ - rows;
    Exl3 head;
    if (!load_exl3(a_, "lm_head", head, err)) return false;
    if (head.I != D_) {
        err = "lm_head input mismatch";
        return false;
    }
    const int Vv = head.N;
    Rows logits(static_cast<size_t>(rows) * Vv);
    exl3_forward(head, &x_attn[static_cast<size_t>(r0) * D_], rows, logits.data(), &pool_);
    a_.release_pages_with_prefix("lm_head.");
    if (!write_dump(opt_.out_dir, "logits", logits.data(), rows, Vv, r0, 0)) return false;

    // Teacher-forced next-token statistics and the last row's top 5.
    int hits = 0;
    int n_pred = 0;
    double nll = 0.0;
    FILE* tf = std::fopen((opt_.out_dir + "/top1.tsv").c_str(), "w");
    for (int r = 0; r < rows; ++r) {
        const float* lg = &logits[static_cast<size_t>(r) * Vv];
        const int pos = r0 + r;
        int best = 0;
        double m = lg[0];
        for (int i = 1; i < Vv; ++i) {
            if (lg[i] > m) {
                m = lg[i];
                best = i;
            }
        }
        double z = 0.0;
        for (int i = 0; i < Vv; ++i) z += std::exp(static_cast<double>(lg[i]) - m);
        if (tf != nullptr) std::fprintf(tf, "%d\t%d\t%.6f\n", pos, best, 1.0 / z);
        if (pos + 1 < T_) {
            const uint32_t tgt = opt_.tokens[static_cast<size_t>(pos + 1)];
            nll += -(static_cast<double>(lg[tgt]) - m - std::log(z));
            hits += (static_cast<uint32_t>(best) == tgt) ? 1 : 0;
            ++n_pred;
        }
    }
    if (tf != nullptr) std::fclose(tf);
    const float* last = &logits[static_cast<size_t>(rows - 1) * Vv];
    std::vector<int> order(static_cast<size_t>(Vv));
    for (int i = 0; i < Vv; ++i) order[static_cast<size_t>(i)] = i;
    std::partial_sort(order.begin(), order.begin() + 5, order.end(),
                      [&](int l, int r) { return last[l] > last[r]; });
    std::printf("reference: done in %.1f s\n", secs());
    if (n_pred > 0) {
        std::printf("teacher-forced: top1 %d/%d  mean NLL %.4f  (ppl %.2f)\n", hits, n_pred, nll / n_pred,
                    std::exp(nll / n_pred));
    }
    std::printf("last row top5:");
    for (int i = 0; i < 5; ++i) std::printf(" %d(%.3f)", order[static_cast<size_t>(i)], last[order[static_cast<size_t>(i)]]);
    std::printf("\n");
    return true;
}

// Block replay: every block in [b0, b1) is computed from the engine's own dumped inputs, and each
// part from the engine's own result of the part before it, so each line isolates one part:
//   mix  mixer on the engine's normed input            fin  HC write + FFN read (+ norm)
//   ffn  FFN on the engine's FFN input / shortcut      x    HC write + next read (+ norm)
//   s    streams after the block vs. the engine's next block streams
// With `forced`, a MoE block uses the engine's routing, so `ffn` checks the expert math and the
// routing is judged on its own (identical sets, or flips only at near ties).
bool Reference::replay(const EngineDump& eng, int b0, int b1, bool b1_explicit, double tol, double gap_tol,
                       double w_tol, double min_same, bool forced, bool& pass, std::string& err) {
    T_ = eng.T;
    D_ = static_cast<int>(cfg_.hidden_size);
    eps_ = cfg_.rms_norm_eps;
    int em[3];
    eng.modes(em);
    for (int i = 0; i < 3; ++i) {
        if (em[i] == -2) std::printf("replay: warning: the engine chunks differ in mode %d; set it explicitly\n", i);
        if (em[i] == -1) std::printf("replay: warning: no mode record in the engine dump, mode %d guessed\n", i);
    }
    bf16_streams_ = opt_.streams >= 0 ? opt_.streams == 1
                    : em[0] >= 0      ? em[0] == 1
                                      : (T_ > 8 && (D_ % 8) == 0 && D_ <= 6144);
    gdp_bf16_ = opt_.gdp_bf16 >= 0 ? opt_.gdp_bf16 == 1 : em[1] >= 0 ? em[1] == 1 : T_ >= 256;
    kv_fp8_ = opt_.kv >= 0 ? opt_.kv == 1 : em[2] >= 0 ? em[2] == 1 : true;
    std::vector<spule::loader::LayerSpec> specs;
    if (!spule::loader::parse_hybrid_layer_pattern(cfg_.hybrid_layer_pattern, specs, err)) return false;
    const int n_specs = static_cast<int>(specs.size());
    b1 = std::min(b1, n_specs);
    const int topk = static_cast<int>(cfg_.num_experts_per_tok);
    const float max_forget = static_cast<float>(cfg_.wide_residual_max_forget);
    auto pfx_of = [](int il) { return "model.language_model.layers." + std::to_string(il); };
    float final_rw[3];
    std::vector<float> final_norm;
    if (!load_reader(a_, "model.language_model.wide_residual_readout.read_logit", final_rw, err) ||
        !vec_f32(a_, "model.language_model.norm.weight", D_, final_norm, err)) {
        return false;
    }
    std::printf("replay: T=%d blocks %d..%d streams=%s gdp_qkv=%s kv=%s routing=%s tol=%.1e\n", T_, b0, b1 - 1,
                bf16_streams_ ? "bf16" : "fp32", gdp_bf16_ ? "bf16" : "fp32", kv_fp8_ ? "fp8" : "fp16",
                forced ? "engine" : "own", tol);
    std::printf("%-5s %-9s %10s %10s %10s %10s %10s  %s\n", "block", "kind", "mix", "fin", "ffn", "x", "s", "routing");
    FILE* tsv = std::fopen((opt_.out_dir + "/replay.tsv").c_str(), "w");
    if (tsv != nullptr) std::fprintf(tsv, "block\tpart\trel_l2\tmax_row\n");
    pass = true;
    for (int il = b0; il < b1; ++il) {
        const auto& spec = specs[static_cast<size_t>(il)];
        const std::string p = pfx_of(il);
        const std::string b = "b" + std::to_string(il);
        const bool moe = spec.ffn == spule::loader::FfnType::Moe;
        const bool has_ffn = spec.ffn != spule::loader::FfnType::None;
        Rows s0, in, sc, mix_e, fin_e, ffn_e, x_e, ids_e, rw_e;
        bool ok = eng.rows(b + ".s0", 3 * D_, s0) && eng.rows(b + ".in", D_, in) &&
                  eng.rows(b + ".mix", D_, mix_e) && eng.rows(b + ".x", D_, x_e);
        if (ok && has_ffn) ok = eng.rows(b + ".fin", D_, fin_e) && eng.rows(b + ".ffn", D_, ffn_e);
        if (ok && moe) ok = eng.rows(b + ".sc", D_, sc) && eng.rows(b + ".ids", topk, ids_e) && eng.rows(b + ".rw", topk, rw_e);
        if (!ok) {
            if (!b1_explicit && il > b0) {
                std::printf("replay: the engine dump ends before block %d (SPULE_DUMP_BLOCKS)\n", il);
                break;
            }
            err = "engine dump lacks the inputs of block " + std::to_string(il) + " (SPULE_DUMP_BLOCKS too small?)";
            return false;
        }
        std::map<std::string, Diff> d;
        auto record = [&](const char* part, const Rows& ref, const Rows& got, int cols) {
            const Diff df = rel_diff(ref, got, T_, cols);
            d[part] = df;
            if (opt_.with_inputs) (void)write_dump(opt_.out_dir, b + "." + part, ref.data(), T_, cols, 0, 0);
            if (tsv != nullptr) std::fprintf(tsv, "%d\t%s\t%.6e\t%.6e\n", il, part, df.rel, df.max_row);
            if (!(df.rel <= tol)) pass = false;  // NaN fails
        };
        // mix: the reference mixer on the engine's input; engine result as reference value.
        Rows mix_r;
        const bool mok = spec.mixer == spule::loader::MixerType::Gdp ? gdp_mixer(p, in, mix_r, err)
                                                                      : mqa_mixer(p, in, mix_r, err);
        if (!mok) return false;
        record("mix", mix_r, mix_e, D_);

        HcConn attn_c;
        if (!load_conn(a_, p + ".attention_connection", max_forget, attn_c, err)) return false;
        const bool last = il + 1 == n_specs;
        const bool next_moe = !last && specs[static_cast<size_t>(il + 1)].ffn == spule::loader::FfnType::Moe;
        HcConn next_c;
        std::vector<float> next_norm, next_sc_norm;
        float next_sc_rw[3] = {0.0f, 0.0f, 0.0f};
        const float* next_rw = final_rw;
        const std::vector<float>* next_nw = &final_norm;
        if (!last) {
            const std::string pn = pfx_of(il + 1);
            if (!load_conn(a_, pn + ".attention_connection", max_forget, next_c, err) ||
                !vec_f32(a_, pn + ".attention_norm.weight", D_, next_norm, err)) {
                return false;
            }
            if (next_moe && (!load_reader(a_, pn + ".ffn.shortcut_moe_reader.read_logit", next_sc_rw, err) ||
                             !vec_f32(a_, pn + ".ffn.shortcut_moe_pre_norm.weight", D_, next_sc_norm, err))) {
                return false;
            }
            next_rw = next_c.rw;
            next_nw = &next_norm;
        }
        const float* sc_rw_arg = next_moe ? next_sc_rw : nullptr;
        s_ = s0;
        Rows x_r, sc_next_r;
        RouteStats rs;
        if (!has_ffn) {
            write_read(attn_c, mix_e, next_rw, *next_nw, x_r, sc_rw_arg, &next_sc_norm, &sc_next_r);
        } else {
            HcConn ffn_c;
            std::vector<float> ffn_norm;
            if (!load_conn(a_, p + ".ffn_connection", max_forget, ffn_c, err) ||
                !vec_f32(a_, p + ".ffn_norm.weight", D_, ffn_norm, err)) {
                return false;
            }
            Rows fin_r, ffn_r;
            write_read(attn_c, mix_e, ffn_c.rw, ffn_norm, fin_r);
            record("fin", fin_r, fin_e, D_);
            const bool fok = moe ? moe_ffn(p, fin_e, sc, ffn_r, err, &ids_e, &rw_e, forced, &rs)
                                 : dense_ffn(p, fin_e, ffn_r, err);
            if (!fok) return false;
            record("ffn", ffn_r, ffn_e, D_);
            write_read(ffn_c, ffn_e, next_rw, *next_nw, x_r, sc_rw_arg, &next_sc_norm, &sc_next_r);
        }
        record("x", x_r, x_e, D_);
        Rows s_next, sc_next_e;
        if (!last && eng.rows("b" + std::to_string(il + 1) + ".s0", 3 * D_, s_next)) {
            record("s", s_, s_next, 3 * D_);
            if (next_moe && eng.rows("b" + std::to_string(il + 1) + ".sc", D_, sc_next_e)) {
                record("sc", sc_next_r, sc_next_e, D_);
            }
        }
        auto cell = [&](const char* part) {
            auto it = d.find(part);
            if (it == d.end()) return std::string("         -");
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%10.2e%s", it->second.rel, !(it->second.rel <= tol) ? "!" : "");
            return std::string(buf);
        };
        std::string route;
        if (moe) {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "%d/%d same, flip gap %.3g, w err %.2e", rs.same, rs.tokens,
                          rs.max_flip_gap, rs.max_w_err);
            route = buf;
            const double same_frac = rs.tokens > 0 ? static_cast<double>(rs.same) / rs.tokens : 0.0;
            if (!(rs.max_flip_gap <= gap_tol) || !(rs.max_w_err <= w_tol) || same_frac < min_same) pass = false;
            if (tsv != nullptr) {
                std::fprintf(tsv, "%d\troute_same\t%d\t%d\n%d\troute_flip_gap\t%.6e\t0\n%d\troute_w_err\t%.6e\t0\n", il,
                             rs.same, rs.tokens, il, rs.max_flip_gap, il, rs.max_w_err);
            }
        }
        std::string kind = spec.mixer == spule::loader::MixerType::Gdp ? "GDP" : "MQA";
        kind += moe ? "+MoE" : (has_ffn ? "+dense" : "");
        std::printf("%-5d %-9s %s %s %s %s %s  %s\n", il, kind.c_str(), cell("mix").c_str(), cell("fin").c_str(),
                    cell("ffn").c_str(), cell("x").c_str(), cell("s").c_str(), route.c_str());
        std::fflush(stdout);
        a_.release_pages_with_prefix(p + ".");
    }
    if (tsv != nullptr) std::fclose(tsv);
    std::printf("replay verdict (every part rel_l2 <= %.1e; routing: >= %.0f%% identical sets, flips within %.3g "
                "of the cutoff, weights within %.1e): %s\n",
                tol, 100.0 * min_same, gap_tol, w_tol, pass ? "PASS" : "FAIL");
    return true;
}

// End-to-end comparison of a `run` dump with the engine dump of the same prompt. The verdict rests
// on the logits (top-1 and KL): the hidden states drift between two correct implementations once a
// near-tie MoE routing decision flips, so their relative errors are reported for information and
// a per-block verdict comes from `replay`, which feeds every block the engine's own inputs.

int run_compare(const std::string& ref_dir, const std::string& eng_root, double kl_tol, double margin_tol) {
    const std::vector<DumpEntry> ref = read_index(ref_dir);
    if (ref.empty()) {
        std::fprintf(stderr, "no reference index in %s\n", ref_dir.c_str());
        return 2;
    }
    EngineDump eng;
    if (!eng.open(eng_root)) {
        std::fprintf(stderr, "no engine chunk dumps in %s\n", eng_root.c_str());
        return 2;
    }
    std::printf("engine: %zu rank dir(s), %zu chunk(s), %d tokens\n", eng.rank_dirs.size(),
                eng.chunks[0].size(), eng.T);
    bool have_logits = false;
    bool pass = true;
    // Same prompt? (The engine dump records each chunk's token ids.)
    {
        std::ifstream tf(ref_dir + "/tokens.csv");
        std::stringstream ss;
        ss << tf.rdbuf();
        std::vector<uint32_t> ref_tok;
        std::vector<float> eng_tok;
        if (!parse_tokens(ss.str(), ref_tok)) {
            std::printf("no tokens.csv in the reference dir\n");
            return 2;
        }
        if (!eng.rows("tokens", 1, eng_tok)) {
            std::printf("warning: the engine dump has no token record; the prompt is not checked\n");
        } else {
            bool same = eng_tok.size() == ref_tok.size();
            for (size_t i = 0; same && i < ref_tok.size(); ++i) same = eng_tok[i] == static_cast<float>(ref_tok[i]);
            if (!same) {
                std::printf("FAIL: the engine prompt (%zu tokens) differs from the reference prompt (%zu tokens)\n",
                            eng_tok.size(), ref_tok.size());
                return 1;
            }
        }
        int em[3];
        eng.modes(em);
        std::vector<float> rm;
        const char* names[3] = {"bf16 streams", "bf16 GDP projections", "fp8 KV"};
        if (read_f32(ref_dir + "/mode.f32", 3, rm)) {
            for (int i = 0; i < 3; ++i) {
                if (em[i] >= 0 && em[i] != (rm[static_cast<size_t>(i)] != 0.0f ? 1 : 0)) {
                    std::printf("warning: %s differs (engine %d, reference %d): rerun the reference with the engine's mode\n",
                                names[i], em[i], rm[static_cast<size_t>(i)] != 0.0f ? 1 : 0);
                }
            }
        }
    }
    std::printf("%-12s %8s %10s %10s %10s\n", "tag", "rows", "rel_l2", "max_row", "cos");
    for (const DumpEntry& re : ref) {
        const bool is_logits = re.tag == "logits";
        Assembled r;
        r.rows = re.row0 + re.rows;
        r.cols = re.cols;
        r.v.assign(static_cast<size_t>(r.rows) * r.cols, 0.0f);
        r.have.assign(static_cast<size_t>(r.rows), 0);
        place(r, ref_dir, re);
        Assembled g = r;
        std::fill(g.v.begin(), g.v.end(), 0.0f);
        std::fill(g.have.begin(), g.have.end(), 0);
        const size_t n_ranks = is_logits ? eng.rank_dirs.size() : 1u;
        std::vector<uint32_t> col_cover(static_cast<size_t>(r.rows), 0);
        for (size_t k = 0; k < n_ranks; ++k) {
            for (const Chunk& c : eng.chunks[k]) {
                for (const DumpEntry& e : read_index(c.dir)) {
                    if (e.tag != re.tag || (!is_logits && e.cols != re.cols)) continue;
                    place(g, c.dir, e);
                    for (int rr = 0; rr < e.rows; ++rr) {
                        const int gr = e.row0 + rr;
                        if (gr >= 0 && gr < r.rows) col_cover[static_cast<size_t>(gr)] += static_cast<uint32_t>(e.cols);
                    }
                }
            }
        }
        double num = 0.0, den = 0.0, dot = 0.0, gn = 0.0, max_row = 0.0;
        int n_rows = 0, top1_ok = 0, top1_bad = 0;
        double kl_sum = 0.0, kl_max = 0.0, worst_margin = 0.0;
        int partial_rows = 0, nonfinite_rows = 0;
        for (int row = re.row0; row < r.rows; ++row) {
            if (!g.have[static_cast<size_t>(row)]) continue;
            if (col_cover[static_cast<size_t>(row)] < static_cast<uint32_t>(r.cols)) {
                ++partial_rows;
                continue;
            }
            const float* a = &r.v[static_cast<size_t>(row) * r.cols];
            const float* b = &g.v[static_cast<size_t>(row) * r.cols];
            bool finite = true;
            for (int i = 0; i < r.cols && finite; ++i) finite = std::isfinite(b[i]);
            if (!finite) {
                ++nonfinite_rows;
                ++n_rows;
                continue;
            }
            double rn = 0.0, rd = 0.0;
            for (int i = 0; i < r.cols; ++i) {
                const double d = static_cast<double>(b[i]) - a[i];
                rn += d * d;
                rd += static_cast<double>(a[i]) * a[i];
                dot += static_cast<double>(a[i]) * b[i];
                gn += static_cast<double>(b[i]) * b[i];
            }
            num += rn;
            den += rd;
            max_row = nmax(max_row, std::sqrt(rn / std::max(rd, 1e-30)));
            ++n_rows;
            if (!is_logits) continue;
            int ia = 0, ib = 0;
            double ma = a[0], mb = b[0];
            for (int i = 1; i < r.cols; ++i) {
                if (a[i] > ma) { ma = a[i]; ia = i; }
                if (b[i] > mb) { mb = b[i]; ib = i; }
            }
            if (ia == ib) {
                ++top1_ok;
            } else {
                // A different top-1 is acceptable only at a near tie in the reference.
                const double margin = ma - a[ib];
                worst_margin = std::max(worst_margin, margin);
                if (margin > margin_tol) ++top1_bad;
            }
            double za = 0.0, zb = 0.0;
            for (int i = 0; i < r.cols; ++i) {
                za += std::exp(a[i] - ma);
                zb += std::exp(b[i] - mb);
            }
            const double lza = std::log(za), lzb = std::log(zb);
            double kl = 0.0;
            for (int i = 0; i < r.cols; ++i) {
                const double la = a[i] - ma - lza;
                const double lb = b[i] - mb - lzb;
                kl += std::exp(la) * (la - lb);
            }
            kl_sum += kl;
            kl_max = nmax(kl_max, kl);
        }
        if (partial_rows > 0) {
            std::printf("%-12s %d row(s) with only part of the vocabulary: copy every rank's dump (r0, r1, ...)\n",
                        re.tag.c_str(), partial_rows);
        }
        if (n_rows == 0) {
            std::printf("%-12s %8s  missing in the engine dump\n", re.tag.c_str(), "-");
            if (is_logits) pass = false;
            continue;
        }
        if (nonfinite_rows > 0) {
            std::printf("%-12s %d row(s) with non-finite engine values\n", re.tag.c_str(), nonfinite_rows);
            pass = false;
        }
        if (n_rows < re.rows) {
            std::printf("%-12s only %d of %d rows in the engine dump\n", re.tag.c_str(), n_rows, re.rows);
            if (is_logits) pass = false;
        }
        const double rel = std::sqrt(num / std::max(den, 1e-30));
        const double cosv = dot / std::sqrt(std::max(den, 1e-30) * std::max(gn, 1e-30));
        std::printf("%-12s %8d %10.3e %10.3e %10.7f", re.tag.c_str(), n_rows, rel, max_row, cosv);
        if (is_logits) {
            have_logits = true;
            const double kl_mean = kl_sum / n_rows;
            std::printf("  top1 %d/%d (worst margin at a mismatch %.3f)  KL mean %.3e max %.3e", top1_ok, n_rows,
                        worst_margin, kl_mean, kl_max);
            if (top1_bad > 0 || !(kl_mean <= kl_tol)) pass = false;
        }
        std::printf("\n");
    }
    if (!have_logits) {
        std::printf("no logits in the reference (partial run): end-to-end verdict needs a full run; use replay\n");
        return 2;
    }
    std::printf("verdict (top-1 mismatches only within %.2f logits of the reference top-1, KL mean <= %.1e): %s\n",
                margin_tol, kl_tol, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

// ---------------------------------------------------------------------------------------------
// self-test (fast, no model): decoder, EXL3 linear, rounding helpers
// ---------------------------------------------------------------------------------------------

uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

float frand(uint64_t& s, float lo, float hi) {
    return lo + (hi - lo) * static_cast<float>((splitmix64(s) >> 40) & 0xFFFFFF) / 16777216.0f;
}

int self_test() {
    init_codebooks();
    int fails = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) {
            std::printf("FAIL: %s\n", what);
            ++fails;
        }
    };
    uint64_t rng = 0x5EED5EED12345678ull;

    // 1. tile_state == host_state for every K and position.
    for (int K = 1; K <= 8; ++K) {
        std::vector<uint32_t> w(static_cast<size_t>(8 * K));
        for (int rep = 0; rep < 8; ++rep) {
            for (auto& x : w) x = static_cast<uint32_t>(splitmix64(rng));
            bool ok = true;
            for (int pos = 0; pos < 256; ++pos) {
                ok = ok && tile_state(w.data(), 8 * K, K, pos) == host_state(w.data(), K, pos);
            }
            check(ok, "tile_state matches host_state");
        }
    }
    // 2. Codebook tables.
    for (int cb = 0; cb < 3; ++cb) {
        bool ok = true;
        for (uint32_t s = 0; s < 65536u; s += 7u) {
            ok = ok && g_lut[cb][s] == host_half(host_codebook(static_cast<uint16_t>(s), cb));
        }
        check(ok, "codebook LUT");
    }
    // 3. EXL3 linear (serial and pooled) against a direct dequantized matmul.
    Pool pool(3);
    for (int K : {2, 3, 5, 6}) {
      for (int cbt : {kCb3Inst, kCbMcg, kCbMul1}) {
        const int I = 256, N = 384, T = 3;
        const int it = I / 16, nt = N / 16, words = 8 * K;
        std::vector<uint32_t> trellis(static_cast<size_t>(it) * nt * words);
        for (auto& x : trellis) x = static_cast<uint32_t>(splitmix64(rng));
        std::vector<uint16_t> suh(static_cast<size_t>(I)), svh(static_cast<size_t>(N));
        for (auto& h : suh) h = f32_to_f16_bits((splitmix64(rng) & 1) ? frand(rng, 0.2f, 0.5f) : -frand(rng, 0.2f, 0.5f));
        for (auto& h : svh) h = f32_to_f16_bits((splitmix64(rng) & 1) ? frand(rng, 0.2f, 0.5f) : -frand(rng, 0.2f, 0.5f));
        std::vector<float> X(static_cast<size_t>(T) * I);
        for (auto& v : X) v = frand(rng, -1.0f, 1.0f);
        Exl3 w;
        w.trellis = reinterpret_cast<const uint8_t*>(trellis.data());
        w.suh = reinterpret_cast<const uint8_t*>(suh.data());
        w.svh = reinterpret_cast<const uint8_t*>(svh.data());
        w.I = I;
        w.N = N;
        w.K = K;
        w.cb = cbt;
        // Direct: W[i][n] from host_state/host_codebook, y = H(H(x*suh) W) * svh in double.
        std::vector<double> Wd(static_cast<size_t>(I) * N);
        for (int ti = 0; ti < it; ++ti) {
            for (int tn = 0; tn < nt; ++tn) {
                const uint32_t* tile = &trellis[(static_cast<size_t>(ti) * nt + tn) * words];
                for (int pos = 0; pos < 256; ++pos) {
                    const int lane = pos >> 3;
                    const int pair = (pos >> 1) & 3;
                    const int r_in = 2 * (lane & 3) + 8 * (pair & 1) + (pos & 1);
                    const int c_out = (lane >> 2) + 8 * (pair >> 1);
                    Wd[static_cast<size_t>(ti * 16 + r_in) * N + tn * 16 + c_out] =
                        host_half(host_codebook(host_state(tile, K, pos), cbt));
                }
            }
        }
        std::vector<float> ref(static_cast<size_t>(T) * N);
        for (int t = 0; t < T; ++t) {
            std::vector<float> xr(static_cast<size_t>(I));
            for (int i = 0; i < I; ++i) xr[static_cast<size_t>(i)] = X[static_cast<size_t>(t) * I + i] * host_half(suh[static_cast<size_t>(i)]);
            for (int b = 0; b < I; b += 128) hadamard128(&xr[static_cast<size_t>(b)]);
            std::vector<float> y(static_cast<size_t>(N));
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int i = 0; i < I; ++i) acc += static_cast<double>(xr[static_cast<size_t>(i)]) * Wd[static_cast<size_t>(i) * N + n];
                y[static_cast<size_t>(n)] = static_cast<float>(acc);
            }
            for (int b = 0; b < N; b += 128) hadamard128(&y[static_cast<size_t>(b)]);
            for (int n = 0; n < N; ++n) ref[static_cast<size_t>(t) * N + n] = y[static_cast<size_t>(n)] * host_half(svh[static_cast<size_t>(n)]);
        }
        for (Pool* p : {static_cast<Pool*>(nullptr), &pool}) {
            std::vector<float> got(static_cast<size_t>(T) * N);
            exl3_forward(w, X.data(), T, got.data(), p);
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < got.size(); ++i) {
                num += (got[i] - ref[i]) * (got[i] - ref[i]);
                den += ref[i] * ref[i];
            }
            const double rel = std::sqrt(num / den);
            std::printf("  exl3 K=%d cb=%d %s: rel_l2 %.2e\n", K, cbt, p ? "pooled" : "serial", rel);
            check(rel < 1e-5, "exl3_forward matches the direct matmul");
        }
      }
    }
    // 4. Rounding helpers.
    {
        bool ok = true;
        for (uint32_t h = 0; h < 65536u; ++h) {
            if (((h >> 10) & 31u) == 31u) continue;  // inf / nan
            ok = ok && f32_to_f16_bits(host_half(static_cast<uint16_t>(h))) == h;
        }
        check(ok, "f16 round trip");
        check(round_f16(1.0f + 0x1.0p-11f) == 1.0f && round_f16(1.0f + 0x1.8p-11f) == 1.0f + 0x1.0p-10f,
              "f16 round to nearest even");
        check(round_bf16(1.0f + 0x1.0p-8f) == 1.0f && round_bf16(1.0f + 0x1.8p-8f) == 1.0f + 0x1.0p-7f,
              "bf16 round to nearest even");
        bool e_ok = true;
        for (int c = 0; c < 256; ++c) {
            if ((c & 0x7F) == 0x7F) continue;  // NaN in E4M3FN
            e_ok = e_ok && f32_to_e4m3(e4m3_to_f32(static_cast<uint8_t>(c))) == c;
        }
        check(e_ok, "e4m3 round trip");
        // Rounding to the nearest code (ties to even) against a scan of all codes.
        bool n_ok = true;
        for (int i = 0; i < 20000; ++i) {
            const float x = frand(rng, -470.0f, 470.0f) * ((i & 1) ? 1.0f : 0.01f);
            const uint8_t got = f32_to_e4m3(x);
            const float xc = std::fmin(std::fmax(x, -448.0f), 448.0f);
            double best = 1e30;
            for (int c = 0; c < 256; ++c) {
                if ((c & 0x7F) == 0x7F) continue;
                best = std::min(best, std::fabs(static_cast<double>(e4m3_to_f32(static_cast<uint8_t>(c))) - xc));
            }
            n_ok = n_ok && std::fabs(static_cast<double>(e4m3_to_f32(got)) - xc) == best;
        }
        check(n_ok, "e4m3 nearest");
    }
    std::printf("flash_reference self-test: %s\n", fails == 0 ? "PASS" : "FAIL");
    return fails == 0 ? 0 : 1;
}

// ---------------------------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------------------------


int usage() {
    std::fprintf(stderr,
                 "usage:\n"
                 "  flash_reference run --model DIR (--tokens 1,2,3 | --tokens-file F) --out DIR\n"
                 "                      [--max-blocks N] [--threads 3] [--kv auto|fp8|fp16] [--streams auto|fp32|bf16]\n"
                 "                      [--gdp-bf16 auto|on|off] [--with-inputs]\n"
                 "  flash_reference compare REF_DIR ENGINE_DUMP_DIR [--kl-tol 0.01] [--top1-margin 0.5]\n"
                 "  flash_reference replay --model DIR --engine ENGINE_DUMP_DIR --out DIR [--blocks A:B] [--threads 3]\n"
                 "                      [--kv auto|fp8|fp16] [--streams auto|fp32|bf16] [--gdp-bf16 auto|on|off]\n"
                 "                      [--tol 0.01] [--route-gap 0.05] [--route-w-tol 0.01] [--route-min-same 0.9]\n"
                 "                      [--own-routing]\n"
                 "  flash_reference self-test\n");
    return 2;
}

int run_main(int argc, char** argv, bool replay) {
    RunOptions o;
    std::string tokens_csv;
    std::string engine_dir;
    int b0 = 0;
    int b1 = 1 << 20;
    double tol = 0.01;
    double gap_tol = 0.05;
    double w_tol = 1e-2;
    double min_same = 0.9;
    bool forced = true;
    bool b1_explicit = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        const bool has = i + 1 < argc;
        if (replay && a == "--engine" && has) {
            engine_dir = argv[++i];
        } else if (replay && a == "--blocks" && has) {
            if (std::sscanf(argv[++i], "%d:%d", &b0, &b1) != 2 || b0 < 0 || b1 <= b0) return usage();
            b1_explicit = true;
        } else if (replay && a == "--tol" && has) {
            tol = std::atof(argv[++i]);
        } else if (replay && a == "--route-gap" && has) {
            gap_tol = std::atof(argv[++i]);
        } else if (replay && a == "--route-w-tol" && has) {
            w_tol = std::atof(argv[++i]);
        } else if (replay && a == "--route-min-same" && has) {
            min_same = std::atof(argv[++i]);
        } else if (replay && a == "--own-routing") {
            forced = false;
        } else if (a == "--model" && has) {
            o.model_dir = argv[++i];
        } else if (a == "--out" && has) {
            o.out_dir = argv[++i];
        } else if (a == "--tokens" && has) {
            tokens_csv = argv[++i];
        } else if (a == "--tokens-file" && has) {
            std::ifstream ifs(argv[++i]);
            std::ostringstream ss;
            ss << ifs.rdbuf();
            tokens_csv = ss.str();
        } else if (a == "--with-inputs") {  // replay: also write the reference parts
            o.with_inputs = true;
        } else if (a == "--max-blocks" && has) {
            o.max_blocks = std::atoi(argv[++i]);
        } else if (a == "--threads" && has) {
            o.threads = std::atoi(argv[++i]);
        } else if (a == "--kv" && has) {
            const std::string v = argv[++i];
            if (v == "auto") o.kv = -1;
            else if (v == "fp8") o.kv = 1;
            else if (v == "fp16") o.kv = 0;
            else return usage();
        } else if (a == "--streams" && has) {
            const std::string v = argv[++i];
            if (v == "auto") o.streams = -1;
            else if (v == "fp32") o.streams = 0;
            else if (v == "bf16") o.streams = 1;
            else return usage();
        } else if (a == "--gdp-bf16" && has) {
            const std::string v = argv[++i];
            if (v == "auto") o.gdp_bf16 = -1;
            else if (v == "off") o.gdp_bf16 = 0;
            else if (v == "on") o.gdp_bf16 = 1;
            else return usage();
        } else {
            return usage();
        }
    }
    if (o.model_dir.empty() || o.out_dir.empty() || o.threads < 1 ||
        (replay ? engine_dir.empty() : !parse_tokens(tokens_csv, o.tokens))) {
        return usage();
    }
    std::error_code ec;
    std::filesystem::create_directories(o.out_dir, ec);
    if (ec || std::filesystem::exists(o.out_dir + (replay ? "/replay.tsv" : "/index.tsv"))) {
        std::fprintf(stderr, "output dir must be new or empty of results: %s\n", o.out_dir.c_str());
        return 2;
    }
    EngineDump eng;
    if (replay && !eng.open(engine_dir)) {
        std::fprintf(stderr, "no engine chunk dumps in %s\n", engine_dir.c_str());
        return 2;
    }
    if (!replay) {
        std::ofstream tf(o.out_dir + "/tokens.csv");
        for (size_t i = 0; i < o.tokens.size(); ++i) tf << (i ? "," : "") << o.tokens[i];
        tf << "\n";
    }
    init_codebooks();
    std::string err;
    HfModelConfig cfg;
    SafetensorsArchive archive;
    if (!spule::loader::load_hf_config(o.model_dir, cfg, err) ||
        !spule::loader::open_model_archive(o.model_dir, cfg, archive, err)) {
        std::fprintf(stderr, "load failed: %s\n", err.c_str());
        return 1;
    }
    Pool pool(o.threads);
    Reference ref(cfg, archive, pool, o);
    if (replay) {
        bool pass = false;
        if (!ref.replay(eng, b0, b1, b1_explicit, tol, gap_tol, w_tol, min_same, forced, pass, err)) {
            std::fprintf(stderr, "replay failed: %s\n", err.c_str());
            return 2;
        }
        return pass ? 0 : 1;
    }
    if (!ref.run(err)) {
        std::fprintf(stderr, "reference failed: %s\n", err.c_str());
        return 1;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) return usage();
    const std::string mode = argv[1];
    if (mode == "self-test") return self_test();
    if (mode == "run") return run_main(argc, argv, false);
    if (mode == "replay") return run_main(argc, argv, true);
    if (mode == "compare") {
        if (argc < 4) return usage();
        double kl_tol = 0.01;
        double margin_tol = 0.5;
        for (int i = 4; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--kl-tol" && i + 1 < argc) {
                kl_tol = std::atof(argv[++i]);
            } else if (a == "--top1-margin" && i + 1 < argc) {
                margin_tol = std::atof(argv[++i]);
            } else {
                return usage();
            }
        }
        return run_compare(argv[2], argv[3], kl_tol, margin_tol);
    }
    return usage();
}
