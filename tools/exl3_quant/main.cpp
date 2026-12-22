// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0
//
// spule_exl3_quant: EXL3 requantization of the NemoChonk-Flash MTP layer (MXFP4 experts and BF16
// linears from model-mtp.safetensors) into spule's EXL3 layout. The CPU encoder is the reference;
// --gpu runs the bit-exact GPU encoder (viterbi_gpu.hip) for the full run.
//
//   spule_exl3_quant self-test
//   spule_exl3_quant gpu-self-test                       (GPU vs CPU encoder, bit-exact, K3..K6)
//   spule_exl3_quant list   --src model-mtp.safetensors
//   spule_exl3_quant encode --src model-mtp.safetensors --out DIR [--k-experts 4] [--k-linear 6]
//                           [--only PREFIX[,PREFIX...]] [--limit N] [--threads 3] [--alpha 1.0] [--gpu]
//                           [--shard i/n]          (unit idx with idx % n == i; one shard per GPU node)
//   spule_exl3_quant bench-prep --src model-mtp.safetensors --only UNIT   (CPU stage times of one unit)
//   spule_exl3_quant check  --src model-mtp.safetensors --out DIR [--only ...] [--limit N] [--min-cos 0.995]
//   spule_exl3_quant merge  --src model-mtp.safetensors --out DIR --file OUT.safetensors
//
// encode writes one file per unit (an expert's w1 / w2 or a linear) to DIR/units (fsynced, then
// renamed) and skips units whose file is complete and was encoded with the same K, so a run can be
// stopped and resumed. With --gpu, loading/preparing the next unit and checking/writing the previous
// one overlap the GPU encode (3 CPU threads). check and merge fail on missing units; for a
// sharded run, copy every shard's units into one DIR first.
#include <fcntl.h>
#include <errno.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "exl3_codec.hpp"
#include "exl3_gpu.hpp"
#include "loader/json_lite.hpp"

namespace fs = std::filesystem;
using namespace spule::exl3q;
using spule::loader::SafetensorsHeaderEntry;

namespace {

// ---------------------------------------------------------------------------------------------
// Safetensors I/O
// ---------------------------------------------------------------------------------------------

class StFile {
public:
    ~StFile() {
        if (base_ != nullptr) ::munmap(const_cast<uint8_t*>(base_), size_);
        if (fd_ >= 0) ::close(fd_);
    }
    bool open(const std::string& path, std::string& err) {
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat st {};
        if (fd_ < 0 || ::fstat(fd_, &st) != 0 || st.st_size < 8) {
            err = "cannot open " + path;
            return false;
        }
        size_ = static_cast<size_t>(st.st_size);
        void* m = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (m == MAP_FAILED) {
            err = "mmap failed on " + path;
            return false;
        }
        base_ = static_cast<const uint8_t*>(m);
        ::close(fd_);  // the mapping stays valid; merge keeps ~1000 files mapped at once
        fd_ = -1;
        uint64_t hl = 0;
        std::memcpy(&hl, base_, 8);
        if (hl == 0 || hl > size_ - 8) {
            err = "bad safetensors header in " + path;
            return false;
        }
        std::vector<SafetensorsHeaderEntry> es;
        if (!spule::loader::parse_safetensors_header(
                std::string_view(reinterpret_cast<const char*>(base_ + 8), static_cast<size_t>(hl)), es, err)) {
            return false;
        }
        data_ = base_ + 8 + hl;
        for (auto& e : es) {
            if (e.offset_end < e.offset_begin || e.offset_end > size_ - 8 - hl) {
                err = "tensor out of range: " + e.name;
                return false;
            }
            index_[e.name] = e;
        }
        return true;
    }
    const SafetensorsHeaderEntry* find(const std::string& n) const {
        auto it = index_.find(n);
        return it == index_.end() ? nullptr : &it->second;
    }
    const uint8_t* data(const SafetensorsHeaderEntry& e) const { return data_ + e.offset_begin; }
    const std::map<std::string, SafetensorsHeaderEntry>& entries() const { return index_; }

private:
    int fd_ = -1;
    size_t size_ = 0;
    const uint8_t* base_ = nullptr;
    const uint8_t* data_ = nullptr;
    std::map<std::string, SafetensorsHeaderEntry> index_;
};

struct OutTensor {
    std::string name, dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
    const uint8_t* view = nullptr;  // used instead of bytes when set (merge copies from mappings)
    size_t view_size = 0;
    size_t size() const { return view != nullptr ? view_size : bytes.size(); }
    const uint8_t* ptr() const { return view != nullptr ? view : bytes.data(); }
};

bool write_safetensors(const std::string& path, const std::vector<OutTensor>& ts,
                       const std::map<std::string, std::string>& meta, std::string& err) {
    std::ostringstream h;
    h << "{";
    bool first = true;
    if (!meta.empty()) {
        h << "\"__metadata__\":{";
        bool f2 = true;
        for (const auto& kv : meta) {
            h << (f2 ? "" : ",") << "\"" << kv.first << "\":\"" << kv.second << "\"";
            f2 = false;
        }
        h << "}";
        first = false;
    }
    uint64_t off = 0;
    for (const auto& t : ts) {
        h << (first ? "" : ",") << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) h << (i ? "," : "") << t.shape[i];
        h << "],\"data_offsets\":[" << off << "," << off + t.size() << "]}";
        off += t.size();
        first = false;
    }
    h << "}";
    std::string hs = h.str();
    while (hs.size() % 8 != 0) hs.push_back(' ');
    // The machine can power off hard (thermal limit): write, fsync, rename, fsync the directory,
    // so an existing unit file is always complete.
    const std::string tmp = path + ".tmp." + std::to_string(::getpid());
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
        err = "cannot create " + tmp + ": " + std::strerror(errno);
        return false;
    }
    auto put = [&](const void* data, size_t n) {
        const char* p = static_cast<const char*>(data);
        while (n > 0) {
            const ssize_t w = ::write(fd, p, n);
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) return false;
            p += w;
            n -= static_cast<size_t>(w);
        }
        return true;
    };
    const uint64_t hl = hs.size();
    bool ok = put(&hl, 8) && put(hs.data(), hs.size());
    for (const auto& t : ts) ok = ok && put(t.ptr(), t.size());
    ok = ok && ::fsync(fd) == 0;
    const int saved = errno;
    ok = (::close(fd) == 0) && ok;
    if (!ok) {
        err = "write failed: " + tmp + ": " + std::strerror(saved);
        ::unlink(tmp.c_str());
        return false;
    }
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) {
        err = "rename failed: " + path + ": " + ec.message();
        ::unlink(tmp.c_str());
        return false;
    }
    const std::string dir = fs::path(path).parent_path().empty() ? "." : fs::path(path).parent_path().string();
    const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd >= 0) {
        (void)::fsync(dfd);
        ::close(dfd);
    }
    return true;
}

template <typename T>
std::vector<uint8_t> as_bytes(const std::vector<T>& v) {
    std::vector<uint8_t> b(v.size() * sizeof(T));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

// ---------------------------------------------------------------------------------------------
// Units: what gets requantized
// ---------------------------------------------------------------------------------------------

struct Unit {
    std::string name;  // output prefix (.trellis/.suh/.svh/.mul1)
    std::string src;   // source tensor (".weight")
    bool mxfp4 = false;
    int K = 0;
};

std::vector<Unit> mtp_units(const StFile& st, int k_experts, int k_linear) {
    std::vector<Unit> u;
    // mtp_linear is not requantized: after incoherence processing its hidden half is heavy-tailed
    // (kurtosis ~18), K6 reaches only cos 0.94, and the engine runs it as F16 instead.
    const char* linears[] = {
        "mtp_layers.0.attention.wq",
        "mtp_layers.0.attention.wk",
        "mtp_layers.0.attention.wv",
        "mtp_layers.0.attention.wo",
        "mtp_layers.0.attention.indexer.wq_b",
        "mtp_layers.0.shared_experts.w1",
        "mtp_layers.0.shared_experts.w2",
        "mtp_layers.0.routed_expert_down_proj",
        "mtp_layers.0.routed_expert_up_proj",
    };
    for (const char* l : linears) {
        if (st.find(std::string(l) + ".weight") != nullptr) u.push_back({l, std::string(l) + ".weight", false, k_linear});
    }
    for (int e = 0;; ++e) {
        const std::string p = "mtp_layers.0.experts." + std::to_string(e);
        if (st.find(p + ".w1.weight") == nullptr) break;
        u.push_back({p + ".w1", p + ".w1.weight", true, k_experts});
        u.push_back({p + ".w2", p + ".w2.weight", true, k_experts});
    }
    return u;
}

uint64_t nbytes(const SafetensorsHeaderEntry& e) { return e.offset_end - e.offset_begin; }

// Shape of the unit's W[I, N] (y = x W) from its [out, in] source, with dtype and byte sizes checked.
bool unit_dims(const StFile& st, const Unit& u, int& I, int& N, std::string& err) {
    const SafetensorsHeaderEntry* e = st.find(u.src);
    if (e == nullptr || e->shape.size() != 2 || e->shape[0] <= 0 || e->shape[1] <= 0 || e->shape[0] > (1 << 20) ||
        e->shape[1] > (1 << 20)) {
        err = "missing or bad 2D tensor " + u.src;
        return false;
    }
    const uint64_t out = static_cast<uint64_t>(e->shape[0]);
    if (u.mxfp4) {
        const SafetensorsHeaderEntry* s = st.find(u.src + "_scale");
        const uint64_t in = static_cast<uint64_t>(e->shape[1]) * 2u;
        if (e->dtype != "U8" || s == nullptr || s->dtype != "U8" || s->shape.size() != 2 ||
            static_cast<uint64_t>(s->shape[0]) != out || static_cast<uint64_t>(s->shape[1]) * 32u != in ||
            nbytes(*e) != out * in / 2u || nbytes(*s) != out * in / 32u) {
            err = "bad MXFP4 tensors for " + u.src;
            return false;
        }
        I = static_cast<int>(in);
    } else {
        const uint64_t in = static_cast<uint64_t>(e->shape[1]);
        if (e->dtype != "BF16" || nbytes(*e) != out * in * 2u) {
            err = "expected a BF16 tensor of matching size for " + u.src;
            return false;
        }
        I = static_cast<int>(in);
    }
    N = static_cast<int>(out);
    return true;
}

bool load_unit(const StFile& st, const Unit& u, std::vector<float>& W, int& I, int& N, std::string& err) {
    if (!unit_dims(st, u, I, N, err)) return false;
    const SafetensorsHeaderEntry* e = st.find(u.src);
    const int out = N;
    const uint8_t* d = st.data(*e);
    if (u.mxfp4) {
        const SafetensorsHeaderEntry* s = st.find(u.src + "_scale");
        const int in = I;
        W.assign(static_cast<size_t>(I) * N, 0.0f);
        const uint8_t* sc = st.data(*s);
        for (int o = 0; o < out; ++o) {
            for (int i = 0; i < in; ++i) {
                const uint8_t byte = d[static_cast<size_t>(o) * (in / 2) + i / 2];
                const uint8_t nib = (i & 1) ? static_cast<uint8_t>(byte >> 4) : static_cast<uint8_t>(byte & 15u);
                const uint8_t ex = sc[static_cast<size_t>(o) * (in / 32) + i / 32];
                if (ex == 255u) {
                    err = "MXFP4 NaN scale in " + u.src;
                    return false;
                }
                W[static_cast<size_t>(i) * N + o] = std::ldexp(mxfp4_value(nib), static_cast<int>(ex) - 127);
            }
        }
        return true;
    }
    const int in = I;
    W.assign(static_cast<size_t>(I) * N, 0.0f);
    for (int o = 0; o < out; ++o) {
        for (int i = 0; i < in; ++i) {
            uint16_t b = 0;
            std::memcpy(&b, d + (static_cast<size_t>(o) * in + i) * 2u, 2);
            W[static_cast<size_t>(i) * N + o] = bf16_to_f32(b);
        }
    }
    return true;
}

std::vector<OutTensor> unit_tensors(const Unit& u, const Prepared& p, const std::vector<uint32_t>& words) {
    std::vector<OutTensor> ts;
    ts.push_back({u.name + ".trellis", "I16", {p.I / 16, p.N / 16, 16 * u.K}, as_bytes(words)});
    ts.push_back({u.name + ".suh", "F16", {p.I}, as_bytes(p.suh)});
    ts.push_back({u.name + ".svh", "F16", {p.N}, as_bytes(p.svh)});
    const int32_t m = static_cast<int32_t>(kMul1Multiplier);
    std::vector<uint8_t> mb(4);
    std::memcpy(mb.data(), &m, 4);
    ts.push_back({u.name + ".mul1", "I32", {}, mb});
    return ts;
}

// Validated view of an encoded unit file (all four tensors, dtypes, shapes, sizes, codebook).
struct EncodedUnit {
    int K = 0;
    const uint8_t* trellis = nullptr;
    const uint8_t* suh = nullptr;
    const uint8_t* svh = nullptr;
};

bool read_encoded(const StFile& enc, const Unit& u, int I, int N, EncodedUnit& out, std::string& err) {
    const auto* t = enc.find(u.name + ".trellis");
    const auto* su = enc.find(u.name + ".suh");
    const auto* sv = enc.find(u.name + ".svh");
    const auto* m1 = enc.find(u.name + ".mul1");
    if (!t || !su || !sv || !m1 || t->dtype != "I16" || su->dtype != "F16" || sv->dtype != "F16" ||
        m1->dtype != "I32" || t->shape.size() != 3 || su->shape.size() != 1 || sv->shape.size() != 1 ||
        !m1->shape.empty() || nbytes(*m1) != 4) {
        err = "incomplete or malformed unit";
        return false;
    }
    const int64_t k16 = t->shape[2];
    if (k16 <= 0 || k16 % 16 != 0 || k16 / 16 > 8 || t->shape[0] * 16 != I || t->shape[1] * 16 != N ||
        su->shape[0] != I || sv->shape[0] != N ||
        nbytes(*t) != static_cast<uint64_t>(I / 16) * static_cast<uint64_t>(N / 16) * static_cast<uint64_t>(k16) * 2u ||
        nbytes(*su) != static_cast<uint64_t>(I) * 2u || nbytes(*sv) != static_cast<uint64_t>(N) * 2u) {
        err = "unit shape or size mismatch";
        return false;
    }
    int32_t mul = 0;
    std::memcpy(&mul, enc.data(*m1), 4);
    if (static_cast<uint32_t>(mul) != kMul1Multiplier) {
        err = "unit has a different codebook";
        return false;
    }
    out.K = static_cast<int>(k16 / 16);
    out.trellis = enc.data(*t);
    out.suh = enc.data(*su);
    out.svh = enc.data(*sv);
    return true;
}

void errors(const std::vector<float>& a, const std::vector<float>& b, double& rel, double& cosv) {
    double num = 0.0, den = 0.0, dot = 0.0, bb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        num += (static_cast<double>(b[i]) - a[i]) * (static_cast<double>(b[i]) - a[i]);
        den += static_cast<double>(a[i]) * a[i];
        dot += static_cast<double>(a[i]) * b[i];
        bb += static_cast<double>(b[i]) * b[i];
    }
    rel = std::sqrt(num / std::max(den, 1e-30));
    cosv = dot / std::sqrt(std::max(den, 1e-30) * std::max(bb, 1e-30));
}

// ---------------------------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------------------------

struct Args {
    std::string src, out, file, only;
    int k_experts = 4, k_linear = 6, threads = 3, limit = -1, shard_i = 0, shard_n = 1;
    double alpha = 1.0, min_cos = 0.995;
    bool gpu = false;
};

bool selected(const Args& a, const Unit& u) {
    if (a.only.empty()) return true;
    std::stringstream ss(a.only);
    std::string p;
    while (std::getline(ss, p, ',')) {
        if (!p.empty() && u.name.compare(0, p.size(), p) == 0) return true;
    }
    return false;
}

int cmd_list(const Args& a) {
    StFile st;
    std::string err;
    if (!st.open(a.src, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    const auto units = mtp_units(st, a.k_experts, a.k_linear);
    double weights = 0.0;
    for (const Unit& u : units) {
        const auto* e = st.find(u.src);
        weights += static_cast<double>(e->shape[0]) * e->shape[1] * (u.mxfp4 ? 2 : 1);
    }
    std::printf("%zu units, %.3f G weights\n", units.size(), weights / 1e9);
    for (size_t i = 0; i < units.size() && i < 14; ++i) {
        const auto* e = st.find(units[i].src);
        std::printf("  %-44s %s [%lld, %lld] K%d\n", units[i].name.c_str(), e->dtype.c_str(),
                    static_cast<long long>(e->shape[0]), static_cast<long long>(e->shape[1]), units[i].K);
    }
    return 0;
}

// One unit through the encoder: load + prepare (CPU), encode (CPU or GPU), check + write (CPU).
struct EncodeJob {
    const Unit* u = nullptr;
    std::vector<float> W;
    int I = 0, N = 0;
    Prepared p;
    std::vector<uint32_t> words;
    double mse = 0.0;
    std::string err;
    std::chrono::steady_clock::time_point t0;
};

bool encode_prep(const StFile& st, const Args& a, EncodeJob& j) {
    j.t0 = std::chrono::steady_clock::now();
    return load_unit(st, *j.u, j.W, j.I, j.N, j.err) && prepare(j.W, j.I, j.N, name_seed(j.u->name), a.alpha, j.p, j.err);
}

bool encode_tiles(const Args& a, EncodeJob& j) {
    j.mse = a.gpu ? encode_matrix_gpu(j.p, j.u->K, j.words, j.err) : encode_matrix(j.p, j.u->K, a.threads, j.words);
    if (!(j.mse >= 0.0) || !std::isfinite(j.mse)) {
        if (j.err.empty()) j.err = "a tile had no valid trellis path";
        return false;
    }
    return true;
}

bool encode_post(const fs::path& dir, EncodeJob& j) {
    const Unit& u = *j.u;
    std::vector<float> wq_hat, W_hat;
    decode_trellis(j.words.data(), j.I, j.N, u.K, wq_hat);
    reconstruct(j.p, wq_hat, W_hat);
    double rel = 0.0, cosv = 0.0;
    errors(j.W, W_hat, rel, cosv);
    char m1[32], m2[32];
    std::snprintf(m1, sizeof(m1), "%.6g", rel);
    std::snprintf(m2, sizeof(m2), "%.6g", j.mse);
    const fs::path path = dir / (u.name + ".safetensors");
    if (!write_safetensors(path.string(), unit_tensors(u, j.p, j.words),
                           {{"K", std::to_string(u.K)}, {"rel_l2", m1}, {"wq_mse", m2}}, j.err)) {
        return false;
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - j.t0).count();
    std::printf("%-44s [%d, %d] K%d  wq_mse %.5f  rel %.5f  cos %.6f  %.1f s\n", u.name.c_str(), j.I, j.N, u.K, j.mse,
                rel, cosv, sec);
    std::fflush(stdout);
    // The unit is written; drop its buffers before the next one is prepared.
    std::vector<float>().swap(j.W);
    std::vector<float>().swap(j.p.wq);
    std::vector<uint32_t>().swap(j.words);
    return true;
}

int cmd_encode(const Args& a) {
    StFile st;
    std::string err;
    if (!st.open(a.src, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    const fs::path dir = fs::path(a.out) / "units";
    std::error_code ec;
    fs::create_directories(dir, ec);
    const std::vector<Unit> all = mtp_units(st, a.k_experts, a.k_linear);
    std::vector<const Unit*> todo;
    for (size_t idx = 0; idx < all.size(); ++idx) {
        const Unit& u = all[idx];
        if (!selected(a, u)) continue;
        // --shard i/n: unit idx belongs to shard idx % n (stable across runs, experts interleave).
        if (static_cast<int>(idx % static_cast<size_t>(a.shard_n)) != a.shard_i) continue;
        if (a.limit >= 0 && static_cast<int>(todo.size()) >= a.limit) break;
        const fs::path path = dir / (u.name + ".safetensors");
        if (fs::exists(path)) {
            // Resume: keep a unit only if it is complete and has the requested K (--alpha is not
            // recorded; delete the units to change it).
            int I = 0, N = 0;
            StFile enc;
            EncodedUnit eu;
            std::string why;
            if (unit_dims(st, u, I, N, why) && enc.open(path.string(), why) && read_encoded(enc, u, I, N, eu, why) &&
                eu.K == u.K) {
                continue;
            }
            std::printf("%-44s re-encoding existing unit (%s)\n", u.name.c_str(), why.empty() ? "different K" : why.c_str());
        }
        todo.push_back(&u);
    }
    std::printf("%zu unit(s) to encode (shard %d/%d)\n", todo.size(), a.shard_i, a.shard_n);
    std::fflush(stdout);
    auto fail = [](const EncodeJob& j) {
        std::fprintf(stderr, "%s: %s\n", j.u->name.c_str(), j.err.c_str());
        return 1;
    };
    if (!a.gpu) {
        // CPU encoder: the tiles already use --threads workers; one unit at a time.
        for (const Unit* u : todo) {
            EncodeJob j;
            j.u = u;
            if (!encode_prep(st, a, j) || !encode_tiles(a, j) || !encode_post(dir, j)) return fail(j);
        }
        std::printf("encoded %zu unit(s)\n", todo.size());
        return 0;
    }
    // GPU encoder: a three-stage pipeline (3 CPU threads at most). While the GPU encodes unit i,
    // one thread prepares unit i + 1 and another checks and writes unit i - 1.
    std::vector<std::unique_ptr<EncodeJob>> jobs(todo.size());
    for (size_t i = 0; i < todo.size(); ++i) {
        jobs[i] = std::make_unique<EncodeJob>();
        jobs[i]->u = todo[i];
    }
    std::future<bool> prep_next, post_prev;
    size_t post_idx = 0;
    if (!jobs.empty()) prep_next = std::async(std::launch::async, [&] { return encode_prep(st, a, *jobs[0]); });
    int rc = 0;
    for (size_t i = 0; i < jobs.size(); ++i) {
        if (!prep_next.get()) {
            rc = fail(*jobs[i]);
            break;
        }
        if (i + 1 < jobs.size()) {
            EncodeJob* nj = jobs[i + 1].get();
            prep_next = std::async(std::launch::async, [&st, &a, nj] { return encode_prep(st, a, *nj); });
        }
        if (!encode_tiles(a, *jobs[i])) {
            rc = fail(*jobs[i]);
            break;
        }
        if (post_prev.valid() && !post_prev.get()) {
            rc = fail(*jobs[post_idx]);
            break;
        }
        post_idx = i;
        EncodeJob* pj = jobs[i].get();
        post_prev = std::async(std::launch::async, [&dir, pj] { return encode_post(dir, *pj); });
        if (i >= 1) jobs[i - 1].reset();
    }
    // Finish the queued stages before returning, also on an error.
    if (prep_next.valid()) (void)prep_next.get();
    if (post_prev.valid() && !post_prev.get() && rc == 0) rc = fail(*jobs[post_idx]);
    if (rc != 0) return rc;
    std::printf("encoded %zu unit(s)\n", todo.size());
    return 0;
}

// Times the CPU stages of one unit (load, prepare, decode + reconstruct + error) without encoding,
// to size the GPU pipeline; the words are random.
int cmd_bench_prep(const Args& a) {
    StFile st;
    std::string err;
    if (!st.open(a.src, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    for (const Unit& u : mtp_units(st, a.k_experts, a.k_linear)) {
        if (!selected(a, u)) continue;
        auto now = [] { return std::chrono::steady_clock::now(); };
        auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
        std::vector<float> W, wq_hat, W_hat;
        int I = 0, N = 0;
        Prepared p;
        const auto t0 = now();
        if (!load_unit(st, u, W, I, N, err)) break;
        const auto t1 = now();
        if (!prepare(W, I, N, name_seed(u.name), a.alpha, p, err)) break;
        const auto t2 = now();
        std::mt19937 rng(7);
        std::vector<uint32_t> words(static_cast<size_t>(I / 16) * (N / 16) * 8u * static_cast<size_t>(u.K));
        for (uint32_t& w : words) w = rng();
        const auto t3 = now();
        decode_trellis(words.data(), I, N, u.K, wq_hat);
        reconstruct(p, wq_hat, W_hat);
        double rel = 0.0, cosv = 0.0;
        errors(W, W_hat, rel, cosv);
        const auto t4 = now();
        std::printf("%s [%d, %d] K%d: load %.0f ms, prepare %.0f ms, decode+reconstruct+check %.0f ms, tiles %d\n",
                    u.name.c_str(), I, N, u.K, ms(t1 - t0), ms(t2 - t1), ms(t4 - t3), (I / 16) * (N / 16));
        return 0;
    }
    std::fprintf(stderr, "no unit selected%s%s\n", err.empty() ? "" : ": ", err.c_str());
    return 1;
}

int cmd_check(const Args& a) {
    StFile st;
    std::string err;
    if (!st.open(a.src, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    int n = 0, missing = 0, bad = 0;
    double worst_cos = 1.0;
    for (const Unit& u : mtp_units(st, a.k_experts, a.k_linear)) {
        if (!selected(a, u)) continue;
        if (a.limit >= 0 && n + missing + bad >= a.limit) break;
        const fs::path path = fs::path(a.out) / "units" / (u.name + ".safetensors");
        if (!fs::exists(path)) {
            ++missing;
            continue;
        }
        std::vector<float> W, wq_hat, W_hat;
        int I = 0, N = 0;
        StFile enc;
        EncodedUnit eu;
        if (!load_unit(st, u, W, I, N, err) || !enc.open(path.string(), err) || !read_encoded(enc, u, I, N, eu, err)) {
            std::printf("%-44s BAD: %s\n", u.name.c_str(), err.c_str());
            ++bad;
            continue;
        }
        Prepared p;
        p.I = I;
        p.N = N;
        p.suh.resize(static_cast<size_t>(I));
        p.svh.resize(static_cast<size_t>(N));
        std::memcpy(p.suh.data(), eu.suh, p.suh.size() * 2);
        std::memcpy(p.svh.data(), eu.svh, p.svh.size() * 2);
        std::vector<uint32_t> words(static_cast<size_t>(I / 16) * (N / 16) * 8 * eu.K);
        std::memcpy(words.data(), eu.trellis, words.size() * 4);
        decode_trellis(words.data(), I, N, eu.K, wq_hat);
        reconstruct(p, wq_hat, W_hat);
        double rel = 0.0, cosv = 0.0;
        errors(W, W_hat, rel, cosv);
        worst_cos = std::min(worst_cos, cosv);
        const bool low = !(cosv >= a.min_cos);
        bad += low ? 1 : 0;
        std::printf("%-44s K%d rel %.5f cos %.6f%s\n", u.name.c_str(), eu.K, rel, cosv, low ? "  BELOW --min-cos" : "");
        ++n;
    }
    std::printf("checked %d unit(s), worst cos %.6f, missing %d, bad %d\n", n, worst_cos, missing, bad);
    return (missing == 0 && bad == 0) ? 0 : 1;
}

// All units of the source (no --only), each validated, streamed from their mappings.
int cmd_merge(const Args& a) {
    StFile st;
    std::string err;
    if (!st.open(a.src, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    std::vector<std::unique_ptr<StFile>> open_units;
    std::vector<OutTensor> all;
    for (const Unit& u : mtp_units(st, a.k_experts, a.k_linear)) {
        const fs::path path = fs::path(a.out) / "units" / (u.name + ".safetensors");
        int I = 0, N = 0;
        EncodedUnit eu;
        auto enc = std::make_unique<StFile>();
        if (!unit_dims(st, u, I, N, err) || !enc->open(path.string(), err) || !read_encoded(*enc, u, I, N, eu, err) ||
            eu.K != u.K) {
            std::fprintf(stderr, "%s: missing or bad unit (%s)\n", u.name.c_str(), err.empty() ? "different K" : err.c_str());
            return 1;
        }
        for (const char* suffix : {".trellis", ".suh", ".svh", ".mul1"}) {
            const SafetensorsHeaderEntry* e = enc->find(u.name + suffix);
            OutTensor t{e->name, e->dtype, e->shape, {}};
            t.view = enc->data(*e);
            t.view_size = nbytes(*e);
            all.push_back(std::move(t));
        }
        open_units.push_back(std::move(enc));
    }
    if (!write_safetensors(a.file, all, {{"format", "pt"}}, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::printf("merged %zu units, %zu tensors -> %s\n", open_units.size(), all.size(), a.file.c_str());
    return 0;
}

// ---------------------------------------------------------------------------------------------
// self-test
// ---------------------------------------------------------------------------------------------

int self_test() {
    int fails = 0;
    auto check = [&](bool ok, const std::string& what) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
        if (!ok) ++fails;
    };
    {  // launch chunking (exl3_gpu.hpp): whole rounds within the target, at least one, capped at what is left
        const bool a = gpu_tiles_per_launch(20, 5.0, 200.0, 43008) == 800;   // 40 rounds of 20 blocks
        const bool b = gpu_tiles_per_launch(20, 500.0, 200.0, 43008) == 20;  // a round over the target: one
        const bool c = gpu_tiles_per_launch(20, 5.0, 200.0, 33) == 33;       // tail
        const bool d = gpu_tiles_per_launch(20, 0.0, 200.0, 100) == 20;      // unmeasured: one round
        const bool e = gpu_tiles_per_launch(20, 1e-9, 200.0, 1 << 30) == 20000000;  // rounds capped, no overflow
        check(a && b && c && d && e, "gpu launch chunking");
    }
    std::mt19937_64 rng(1234);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    // 1. Codebook statistics.
    double m = 0.0, ss = 0.0;
    for (float v : mul1_codebook()) {
        m += v;
        ss += static_cast<double>(v) * v;
    }
    m /= 65536.0;
    const double rms = std::sqrt(ss / 65536.0);
    std::printf("mul1 codebook: mean %.4f rms %.4f\n", m, rms);
    check(std::fabs(m) < 0.05 && rms > 0.8 && rms < 1.2, "mul1 codebook is roughly N(0, 1)");

    // 2. Tile Viterbi: decoded states give the reported error; tail-biting holds by construction.
    const double mse_max[9] = {0, 0, 0.12, 0.04, 0.012, 0, 0, 0, 0};
    for (int K : {2, 3, 4}) {
        TileEncoder enc(K);
        double tot = 0.0;
        bool consistent = true;
        for (int t = 0; t < 4; ++t) {
            float x[256];
            for (float& v : x) v = gauss(rng);
            std::vector<uint32_t> w(static_cast<size_t>(8 * K));
            const double e = enc.encode(x, w.data());
            double e2 = 0.0;
            for (int p = 0; p < 256; ++p) {
                const double d = x[p] - mul1_codebook()[tile_state(w.data(), K, p)];
                e2 += d * d;
                const uint32_t prev = tile_state(w.data(), K, (p + 255) % 256);
                consistent = consistent && (tile_state(w.data(), K, p) >> K) == (prev & ((1u << (16 - K)) - 1u));
            }
            consistent = consistent && std::fabs(e - e2) <= 1e-3 * std::max(1.0, e2) &&
                         tile_state_matches_reference(w.data(), K);
            tot += e2;
        }
        const double mse = tot / (4 * 256);
        std::printf("K%d: Gaussian tile MSE %.5f (SNR %.2f dB)\n", K, mse, -10.0 * std::log10(mse));
        check(consistent, "K" + std::to_string(K) + " decoded bit stream matches the Viterbi path");
        check(mse < mse_max[K], "K" + std::to_string(K) + " MSE below " + std::to_string(mse_max[K]));
    }

    // 3. Matrix: exact inversion of the preprocessing, then a K4 round trip.
    {
        const int I = 128, N = 256;
        std::vector<float> W(static_cast<size_t>(I) * N);
        std::uniform_real_distribution<float> scale(0.2f, 5.0f);
        std::vector<float> rs(static_cast<size_t>(I)), cs(static_cast<size_t>(N));
        for (float& v : rs) v = scale(rng);
        for (float& v : cs) v = 0.01f * scale(rng);
        for (int i = 0; i < I; ++i) {
            for (int n = 0; n < N; ++n) W[static_cast<size_t>(i) * N + n] = gauss(rng) * rs[static_cast<size_t>(i)] * cs[static_cast<size_t>(n)];
        }
        for (int i = 0; i < I; ++i) W[static_cast<size_t>(i) * N + 7] = 0.0f;  // a dead column
        Prepared p;
        std::string err;
        check(prepare(W, I, N, 99, 1.0, p, err), "prepare " + err);
        std::vector<float> W_hat;
        reconstruct(p, p.wq, W_hat);
        double rel = 0.0, cosv = 0.0;
        errors(W, W_hat, rel, cosv);
        check(rel < 1e-5, "preprocessing inverts exactly (rel " + std::to_string(rel) + ")");
        std::vector<uint32_t> words;
        const double mse = encode_matrix(p, 4, 3, words);
        std::vector<float> wq_hat;
        decode_trellis(words.data(), I, N, 4, wq_hat);
        reconstruct(p, wq_hat, W_hat);
        errors(W, W_hat, rel, cosv);
        std::printf("matrix K4: wq_mse %.5f rel %.5f cos %.6f\n", mse, rel, cosv);
        check(rel < 0.12 && cosv > 0.993, "K4 matrix round trip");
        bool dead_zero = p.svh[7] == 0;
        for (int i = 0; i < I; ++i) dead_zero = dead_zero && W_hat[static_cast<size_t>(i) * N + 7] == 0.0f;
        check(dead_zero, "a dead column decodes to exact zeros");

        // Unit file: complete file validates; a truncated one does not.
        const std::string path = (fs::temp_directory_path() / ("spule_exl3q_unit_" + std::to_string(::getpid()) +
                                                               ".safetensors")).string();
        const Unit u{"t", "t.weight", false, 4};
        StFile enc;
        EncodedUnit eu;
        const bool good = write_safetensors(path, unit_tensors(u, p, words), {{"K", "4"}}, err) &&
                          enc.open(path, err) && read_encoded(enc, u, I, N, eu, err) && eu.K == 4 &&
                          std::memcmp(eu.trellis, words.data(), words.size() * 4) == 0;
        check(good, "unit file validates " + err);
        std::error_code ec;
        fs::resize_file(path, fs::file_size(path) - 4, ec);
        StFile cut;
        EncodedUnit eu2;
        std::string why;
        check(!ec && !(cut.open(path, why) && read_encoded(cut, u, I, N, eu2, why)), "truncated unit file is rejected");
        fs::remove(path, ec);
    }

    // 4. MXFP4 nibbles.
    check(mxfp4_value(0x0) == 0.0f && mxfp4_value(0x7) == 6.0f && mxfp4_value(0xA) == -1.0f &&
              mxfp4_value(0x3) == 1.5f,
          "MXFP4 E2M1 values");

    // 5. Safetensors writer round trip.
    {
        const std::string path = (fs::temp_directory_path() / "spule_exl3q_selftest.safetensors").string();
        std::vector<OutTensor> ts = {{"a.trellis", "I16", {1, 1, 64}, std::vector<uint8_t>(128, 7)},
                                     {"a.mul1", "I32", {}, {1, 2, 3, 4}}};
        std::string err;
        StFile s;
        const bool ok = write_safetensors(path, ts, {{"K", "4"}}, err) && s.open(path, err) &&
                        s.find("a.trellis") != nullptr && s.data(*s.find("a.trellis"))[127] == 7 &&
                        s.find("a.mul1") != nullptr && s.data(*s.find("a.mul1"))[3] == 4;
        check(ok, "safetensors writer round trip " + err);
        std::error_code ec;
        fs::remove(path, ec);
    }
    std::printf("self-test: %s\n", fails == 0 ? "PASS" : "FAIL");
    return fails == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: spule_exl3_quant self-test|gpu-self-test|list|encode|bench-prep|check|merge [options]\n");
        return 2;
    }
    const std::string mode = argv[1];
    Args a;
    for (int i = 2; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
        if (k == "--src") a.src = val();
        else if (k == "--out") a.out = val();
        else if (k == "--file") a.file = val();
        else if (k == "--only") a.only = val();
        else if (k == "--k-experts") a.k_experts = std::atoi(val().c_str());
        else if (k == "--k-linear") a.k_linear = std::atoi(val().c_str());
        else if (k == "--threads") a.threads = std::atoi(val().c_str());
        else if (k == "--limit") a.limit = std::atoi(val().c_str());
        else if (k == "--alpha") a.alpha = std::atof(val().c_str());
        else if (k == "--gpu") a.gpu = true;
        else if (k == "--shard") {
            const std::string v = val();
            const size_t slash = v.find('/');
            a.shard_i = slash == std::string::npos ? -1 : std::atoi(v.substr(0, slash).c_str());
            a.shard_n = slash == std::string::npos ? 0 : std::atoi(v.substr(slash + 1).c_str());
        }
        else if (k == "--min-cos") a.min_cos = std::atof(val().c_str());
        else {
            std::fprintf(stderr, "unknown option %s\n", k.c_str());
            return 2;
        }
    }
    // More than 6 busy CPU threads can trip the CPU thermal limit on the target machine.
    if (a.k_experts < 1 || a.k_experts > 8 || a.k_linear < 1 || a.k_linear > 8 || a.threads < 1 || a.threads > 6 ||
        !(a.alpha > 0.0) || a.shard_n < 1 || a.shard_n > 64 || a.shard_i < 0 || a.shard_i >= a.shard_n) {
        std::fprintf(stderr, "invalid K (1..8), threads (1..6), alpha or --shard i/n\n");
        return 2;
    }
    if (mode == "self-test") return self_test();
    if (mode == "gpu-self-test") {
        bool ok = true;
        for (int K = 3; K <= 6; ++K) {
            std::string report;
            const bool pass = gpu_self_test(K, 64, report);
            std::printf("%s %s\n", pass ? "ok  " : "FAIL", report.c_str());
            ok = ok && pass;
        }
        std::printf("gpu-self-test: %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    if (a.gpu && (a.k_experts < 3 || a.k_experts > 6 || a.k_linear < 3 || a.k_linear > 6)) {
        std::fprintf(stderr, "--gpu supports K 3..6\n");
        return 2;
    }
    if ((mode == "list" || mode == "encode" || mode == "check" || mode == "merge" || mode == "bench-prep") &&
        a.src.empty()) {
        std::fprintf(stderr, "--src is required\n");
        return 2;
    }
    if ((mode == "encode" || mode == "check" || mode == "merge") && a.out.empty()) {
        std::fprintf(stderr, "--out is required\n");
        return 2;
    }
    if (mode == "list") return cmd_list(a);
    if (mode == "encode") return cmd_encode(a);
    if (mode == "bench-prep") return cmd_bench_prep(a);
    if (mode == "check") return cmd_check(a);
    if (mode == "merge") {
        if (a.file.empty()) {
            std::fprintf(stderr, "--file is required\n");
            return 2;
        }
        return cmd_merge(a);
    }
    std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 2;
}
