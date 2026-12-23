// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "loader/safetensors_mmap.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <limits>
#include <set>

#include "loader/json_lite.hpp"
#include "loader/staged_upload.hpp"
#include "loader/tensor_name_map.hpp"

namespace spule::loader {

namespace {

constexpr uint64_t kMaxHeaderBytes = 256ull * 1024ull * 1024ull;

uint64_t read_le64(const uint8_t* p) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return v;
}

bool checked_mul(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) {
        return false;
    }
    out = a * b;
    return true;
}

}  // namespace

size_t dtype_size(DType dt) noexcept {
    switch (dt) {
        case DType::F32:
        case DType::I32:
        case DType::U32:
            return 4;
        case DType::F16:
        case DType::BF16:
        case DType::I16:
        case DType::U16:
            return 2;
        case DType::F8_E4M3:
        case DType::F8_E5M2:
        case DType::I8:
        case DType::U8:
        case DType::BOOL:
            return 1;
        case DType::F64:
        case DType::I64:
        case DType::U64:
            return 8;
        case DType::Unknown:
            return 0;
    }
    return 0;
}

const char* dtype_name(DType dt) noexcept {
    switch (dt) {
        case DType::F32: return "F32";
        case DType::F16: return "F16";
        case DType::BF16: return "BF16";
        case DType::F8_E4M3: return "F8_E4M3";
        case DType::F8_E5M2: return "F8_E5M2";
        case DType::F64: return "F64";
        case DType::I64: return "I64";
        case DType::U64: return "U64";
        case DType::I32: return "I32";
        case DType::I16: return "I16";
        case DType::I8: return "I8";
        case DType::U8: return "U8";
        case DType::U16: return "U16";
        case DType::U32: return "U32";
        case DType::BOOL: return "BOOL";
        case DType::Unknown: return "UNKNOWN";
    }
    return "UNKNOWN";
}

DType parse_dtype(std::string_view s) noexcept {
    if (s == "F32") return DType::F32;
    if (s == "F16") return DType::F16;
    if (s == "BF16") return DType::BF16;
    if (s == "F8_E4M3") return DType::F8_E4M3;
    if (s == "F8_E5M2") return DType::F8_E5M2;
    if (s == "F64") return DType::F64;
    if (s == "I64") return DType::I64;
    if (s == "U64") return DType::U64;
    if (s == "I32") return DType::I32;
    if (s == "I16") return DType::I16;
    if (s == "I8") return DType::I8;
    if (s == "U8") return DType::U8;
    if (s == "U16") return DType::U16;
    if (s == "U32") return DType::U32;
    if (s == "BOOL") return DType::BOOL;
    return DType::Unknown;
}

int64_t TensorView::numel() const noexcept {
    uint64_t n = 1;
    for (int64_t d : shape) {
        if (d <= 0) {
            return 0;
        }
    }
    for (int64_t d : shape) {
        if (!checked_mul(n, static_cast<uint64_t>(d), n) ||
            n > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return 0;
        }
    }
    return static_cast<int64_t>(n);
}

SafetensorsArchive::~SafetensorsArchive() {
    close();
}

SafetensorsArchive::SafetensorsArchive(SafetensorsArchive&& other) noexcept
    : model_dir_(std::move(other.model_dir_)),
      shards_(std::move(other.shards_)),
      tensors_(std::move(other.tensors_)),
      index_(std::move(other.index_)),
      owned_(std::move(other.owned_)),
      total_mapped_bytes_(other.total_mapped_bytes_) {
    other.total_mapped_bytes_ = 0;
}

SafetensorsArchive& SafetensorsArchive::operator=(SafetensorsArchive&& other) noexcept {
    if (this != &other) {
        close();
        model_dir_ = std::move(other.model_dir_);
        shards_ = std::move(other.shards_);
        tensors_ = std::move(other.tensors_);
        index_ = std::move(other.index_);
        owned_ = std::move(other.owned_);
        total_mapped_bytes_ = other.total_mapped_bytes_;
        other.total_mapped_bytes_ = 0;
    }
    return *this;
}

void SafetensorsArchive::close() noexcept {
    index_.clear();
    tensors_.clear();
    owned_.clear();
    for (auto& shard : shards_) {
        if (shard.base != nullptr && shard.file_size > 0) {
            unregister_mapped_file(shard.base);
            ::munmap(const_cast<uint8_t*>(shard.base), shard.file_size);
        }
        if (shard.fd >= 0) {
            ::close(shard.fd);
        }
        shard.base = nullptr;
        shard.fd = -1;
        shard.file_size = 0;
    }
    shards_.clear();
    model_dir_.clear();
    total_mapped_bytes_ = 0;
}

bool SafetensorsArchive::map_shard(const std::string& path,
                                   uint32_t shard_index,
                                   const TensorNameMap* names,
                                   const std::vector<std::string>* include_prefixes,
                                   std::string& err) {
    struct ShardGuard {
        int fd = -1;
        void* mapped = MAP_FAILED;
        size_t len = 0;
        ~ShardGuard() {
            if (mapped != MAP_FAILED && len > 0) ::munmap(mapped, len);
            if (fd >= 0) ::close(fd);
        }
    } guard;

    guard.fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (guard.fd < 0) {
        err = "failed to open shard " + path + ": " + std::strerror(errno);
        return false;
    }

    struct stat st{};
    if (::fstat(guard.fd, &st) != 0) {
        err = "fstat failed on " + path + ": " + std::strerror(errno);
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        err = "safetensors shard is not a regular file: " + path;
        return false;
    }
    if (st.st_size < 8) {
        err = "safetensors shard too small (< 8 bytes): " + path;
        return false;
    }

    const size_t file_size = static_cast<size_t>(st.st_size);
    guard.mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, guard.fd, 0);
    if (guard.mapped == MAP_FAILED) {
        err = "mmap failed on " + path + ": " + std::strerror(errno);
        return false;
    }
    guard.len = file_size;

    // The descriptor stays open for posix_fadvise(DONTNEED) in release_pages().
    MappedShard shard;
    shard.path = path;
    shard.fd = guard.fd;
    guard.fd = -1;
    shard.base = static_cast<const uint8_t*>(guard.mapped);
    shard.file_size = file_size;
    shards_.push_back(std::move(shard));
    guard.mapped = MAP_FAILED;
    guard.len = 0;
    // Bulk reads (staged uploads) use pread() on this descriptor instead of faulting the mapping.
    register_mapped_file(shards_.back().base, file_size, shards_.back().fd);
    total_mapped_bytes_ += static_cast<uint64_t>(file_size);

    const uint8_t* base = shards_.back().base;
    const uint64_t header_len = read_le64(base);
    if (header_len == 0 || header_len > kMaxHeaderBytes || header_len > file_size - 8) {
        err = "invalid safetensors header length in " + path;
        return false;
    }

    const uint64_t data_base_offset = 8u + header_len;
    const uint64_t data_region_bytes = file_size - data_base_offset;
    const std::string_view header_json(reinterpret_cast<const char*>(base + 8), static_cast<size_t>(header_len));

    std::vector<SafetensorsHeaderEntry> entries;
    if (!parse_safetensors_header(header_json, entries, err)) {
        err = path + ": " + err;
        return false;
    }

    tensors_.reserve(tensors_.size() + entries.size());
    std::string logical;
    for (auto& e : entries) {
        if (include_prefixes != nullptr) {
            bool keep = false;
            for (const std::string& pre : *include_prefixes) {
                if (e.name.compare(0, pre.size(), pre) == 0) {
                    keep = true;
                    break;
                }
            }
            if (!keep) continue;
        }
        const DType dt = parse_dtype(e.dtype);
        if (dt == DType::Unknown) {
            err = path + ": unsupported dtype '" + e.dtype + "' for tensor '" + e.name + "'";
            return false;
        }
        if (e.offset_begin > e.offset_end || e.offset_end > data_region_bytes) {
            err = path + ": out-of-bounds data_offsets for tensor '" + e.name + "'";
            return false;
        }
        uint64_t elem_count = 1;
        uint64_t nonzero_prod = 1;
        for (int64_t d : e.shape) {
            if (d < 0) {
                err = path + ": negative dimension for tensor '" + e.name + "'";
                return false;
            }
            if (d > 0) {
                if (!checked_mul(nonzero_prod, static_cast<uint64_t>(d), nonzero_prod) ||
                    nonzero_prod > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                    err = path + ": shape overflow for tensor '" + e.name + "'";
                    return false;
                }
            }
            if (!checked_mul(elem_count, static_cast<uint64_t>(d), elem_count)) {
                err = path + ": shape overflow for tensor '" + e.name + "'";
                return false;
            }
        }
        uint64_t expected_bytes = 0;
        if (!checked_mul(elem_count, static_cast<uint64_t>(dtype_size(dt)), expected_bytes)) {
            err = path + ": byte size overflow for tensor '" + e.name + "'";
            return false;
        }
        const uint64_t span_bytes = e.offset_end - e.offset_begin;
        if (span_bytes != expected_bytes) {
            err = path + ": tensor '" + e.name + "' size mismatch (header " +
                  std::to_string(span_bytes) + " vs expected " + std::to_string(expected_bytes) + ")";
            return false;
        }

        TensorView view;
        if (names != nullptr && names->active()) {
            if (!names->map(e.name, logical, err)) {
                err = path + ": " + err;
                return false;
            }
            view.name = std::move(logical);
            logical.clear();
        } else {
            view.name = std::move(e.name);
        }
        view.dtype = dt;
        view.shape = std::move(e.shape);
        view.data = base + data_base_offset + e.offset_begin;
        view.nbytes = static_cast<size_t>(span_bytes);
        view.shard_index = shard_index;
        tensors_.push_back(std::move(view));
    }

    return true;
}

bool SafetensorsArchive::open(const std::string& model_dir, std::string& err) {
    return open(model_dir, ArchiveOpenOptions{}, err);
}

bool SafetensorsArchive::open(const std::string& model_dir, const ArchiveOpenOptions& opts, std::string& err) {
    close();
    namespace fs = std::filesystem;

    const fs::path root(model_dir);
    std::error_code ec;
    if (!fs::is_directory(root, ec) || ec) {
        err = "model path is not a directory: " + model_dir;
        return false;
    }

    std::vector<std::string> shard_paths;
    const fs::path index_path = root / "model.safetensors.index.json";
    if (fs::is_regular_file(index_path, ec) && !ec) {
        JsonValue index_json;
        if (!parse_json_file(index_path.string(), index_json, err)) {
            return false;
        }
        const JsonValue* weight_map = index_json.get("weight_map");
        if (!weight_map || !weight_map->is_object()) {
            err = "model.safetensors.index.json missing object 'weight_map'";
            return false;
        }
        std::set<std::string> unique_shards;
        for (const auto& [tensor_name, shard_val] : weight_map->as_object()) {
            (void)tensor_name;
            if (!shard_val.is_string()) {
                err = "model.safetensors.index.json has non-string shard filename";
                return false;
            }
            const std::string& rel = shard_val.as_string();
            if (rel.empty() || rel.find('\0') != std::string::npos ||
                rel.find('\\') != std::string::npos || fs::path(rel).is_absolute()) {
                err = "model.safetensors.index.json has invalid shard filename";
                return false;
            }
            for (const auto& part : fs::path(rel)) {
                if (part == ".." || part == ".") {
                    err = "model.safetensors.index.json has invalid path component in shard filename";
                    return false;
                }
            }
            unique_shards.insert(rel);
        }
        if (unique_shards.empty()) {
            err = "model.safetensors.index.json lists zero shards";
            return false;
        }
        for (const std::string& rel : unique_shards) {
            shard_paths.push_back((root / rel).string());
        }
    } else {
        ec.clear();
        const fs::path single = root / "model.safetensors";
        if (!fs::is_regular_file(single, ec) || ec) {
            err = "no model.safetensors.index.json or model.safetensors found in " + model_dir;
            return false;
        }
        shard_paths.push_back(single.string());
    }

    model_dir_ = model_dir;
    shards_.reserve(shard_paths.size() + opts.extra_sources.size());
    for (size_t i = 0; i < shard_paths.size(); ++i) {
        if (!map_shard(shard_paths[i], static_cast<uint32_t>(i), opts.names, nullptr, err)) {
            close();
            return false;
        }
    }
    for (const ArchiveExtraSource& src : opts.extra_sources) {
        if (src.include_prefixes.empty()) {
            err = "extra source without include_prefixes: " + src.path;
            close();
            return false;
        }
        const size_t before = tensors_.size();
        if (!map_shard(src.path, static_cast<uint32_t>(shards_.size()), opts.names, &src.include_prefixes, err)) {
            close();
            return false;
        }
        if (tensors_.size() == before) {
            err = "extra source contributes no tensor (check include_prefixes): " + src.path;
            close();
            return false;
        }
    }
    if (opts.names != nullptr && opts.names->active() && !concat_gdp_convs(err)) {
        close();
        return false;
    }

    // Build lookup map only after tensors_ stops growing so string_views stay valid.
    index_.reserve(tensors_.size());
    for (size_t i = 0; i < tensors_.size(); ++i) {
        auto [it, inserted] = index_.emplace(tensors_[i].name, i);
        if (!inserted) {
            err = "duplicate tensor name across shards (or a name collision between sources): " +
                  tensors_[i].name;
            close();
            return false;
        }
    }

    return true;
}

const TensorView* SafetensorsArchive::find(std::string_view name) const noexcept {
    auto it = index_.find(name);
    if (it == index_.end()) {
        return nullptr;
    }
    return &tensors_[it->second];
}

bool SafetensorsArchive::concat_gdp_convs(std::string& err) {
    constexpr std::string_view kQ = ".mixer.q_conv1d.weight";
    std::vector<size_t> drop;
    std::vector<TensorView> made;
    for (size_t i = 0; i < tensors_.size(); ++i) {
        const std::string& qn = tensors_[i].name;
        if (qn.size() <= kQ.size() || qn.compare(qn.size() - kQ.size(), kQ.size(), kQ) != 0) continue;
        const std::string stem = qn.substr(0, qn.size() - kQ.size());
        const std::string kn = stem + ".mixer.k_conv1d.weight";
        const std::string vn = stem + ".mixer.v_conv1d.weight";
        size_t ik = tensors_.size(), iv = tensors_.size();
        for (size_t j = 0; j < tensors_.size(); ++j) {
            if (tensors_[j].name == kn) ik = j;
            else if (tensors_[j].name == vn) iv = j;
        }
        if (ik == tensors_.size() || iv == tensors_.size()) {
            err = "GDP conv parts incomplete for " + stem + " (need q, k and v conv1d)";
            return false;
        }
        const TensorView* parts[3] = {&tensors_[i], &tensors_[ik], &tensors_[iv]};
        int64_t channels = 0;
        const int64_t kernel = parts[0]->shape.size() == 2 ? parts[0]->shape[1] : -1;
        for (const TensorView* t : parts) {
            if (t->dtype != parts[0]->dtype || t->shape.size() != 2 || t->shape[1] != kernel || kernel <= 0 ||
                t->shape[0] <= 0) {
                err = "GDP conv parts must share dtype and be [C, K]: " + t->name;
                return false;
            }
            channels += t->shape[0];
        }
        const size_t bytes = parts[0]->nbytes + parts[1]->nbytes + parts[2]->nbytes;
        auto buf = std::make_unique<uint8_t[]>(bytes);
        size_t off = 0;
        for (const TensorView* t : parts) {
            std::memcpy(buf.get() + off, t->data, t->nbytes);
            off += t->nbytes;
        }
        TensorView v;
        v.name = stem + ".mixer.conv1d.weight";
        v.dtype = parts[0]->dtype;
        v.shape = {channels, 1, kernel};
        v.data = buf.get();
        v.nbytes = bytes;
        v.shard_index = TensorView::kSynthesizedShard;
        owned_.push_back(std::move(buf));
        made.push_back(std::move(v));
        drop.push_back(i);
        drop.push_back(ik);
        drop.push_back(iv);
    }
    // Every conv part must have been consumed: a k/v part without its q part is a mapping gap.
    for (size_t i = 0; i < tensors_.size(); ++i) {
        if (std::find(drop.begin(), drop.end(), i) != drop.end()) continue;
        const std::string& n = tensors_[i].name;
        for (const char* part : {".mixer.k_conv1d.weight", ".mixer.v_conv1d.weight"}) {
            const size_t len = std::strlen(part);
            if (n.size() > len && n.compare(n.size() - len, len, part) == 0) {
                err = "GDP conv part without its q part: " + n;
                return false;
            }
        }
    }
    if (drop.empty()) return true;
    std::sort(drop.begin(), drop.end());
    if (std::adjacent_find(drop.begin(), drop.end()) != drop.end()) {
        err = "GDP conv part used twice";
        return false;
    }
    std::vector<TensorView> kept;
    kept.reserve(tensors_.size() - drop.size() + made.size());
    size_t d = 0;
    for (size_t i = 0; i < tensors_.size(); ++i) {
        if (d < drop.size() && drop[d] == i) {
            ++d;
            continue;
        }
        kept.push_back(std::move(tensors_[i]));
    }
    for (auto& v : made) kept.push_back(std::move(v));
    tensors_ = std::move(kept);
    return true;
}

void SafetensorsArchive::release_pages(const TensorView& tv) const noexcept {
    if (tv.shard_index >= shards_.size() || tv.nbytes == 0) return;
    const MappedShard& sh = shards_[tv.shard_index];
    if (sh.base == nullptr || tv.data < sh.base) return;
    const uintptr_t page = static_cast<uintptr_t>(::sysconf(_SC_PAGESIZE));
    const uintptr_t begin = reinterpret_cast<uintptr_t>(tv.data);
    const uintptr_t end = begin + tv.nbytes;
    const uintptr_t a = begin & ~(page - 1u);
    const uintptr_t b = (end + page - 1u) & ~(page - 1u);
    const uintptr_t lim = reinterpret_cast<uintptr_t>(sh.base) + ((sh.file_size + page - 1u) & ~(page - 1u));
    // MADV_DONTNEED unmaps our view of the pages (a read-only private file mapping re-faults them
    // from the file); FADV_DONTNEED then lets the kernel drop the now unmapped clean cache pages.
    (void)::madvise(reinterpret_cast<void*>(a), static_cast<size_t>(std::min(b, lim) - a), MADV_DONTNEED);
    if (sh.fd >= 0) {
        const off_t off = static_cast<off_t>(begin - reinterpret_cast<uintptr_t>(sh.base));
        (void)::posix_fadvise(sh.fd, off, static_cast<off_t>(tv.nbytes), POSIX_FADV_DONTNEED);
    }
}

uint64_t SafetensorsArchive::release_pages_with_prefix(std::string_view prefix) const noexcept {
    uint64_t bytes = 0;
    for (const TensorView& tv : tensors_) {
        if (tv.shard_index == TensorView::kSynthesizedShard) continue;
        if (tv.name.size() >= prefix.size() && tv.name.compare(0, prefix.size(), prefix) == 0) {
            release_pages(tv);
            bytes += tv.nbytes;
        }
    }
    return bytes;
}

}  // namespace spule::loader
