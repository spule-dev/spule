// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_LOADER_SAFETENSORS_MMAP_HPP
#define SPULE_LOADER_SAFETENSORS_MMAP_HPP

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace spule::loader {

enum class DType : uint8_t {
    Unknown = 0,
    F32,
    F16,
    BF16,
    F8_E4M3,
    F8_E5M2,
    F64,
    I64,
    I32,
    I16,
    I8,
    U64,
    U8,
    U16,
    U32,
    BOOL,
};

size_t dtype_size(DType dt) noexcept;
const char* dtype_name(DType dt) noexcept;
DType parse_dtype(std::string_view s) noexcept;

struct TensorView {
    std::string name;
    DType dtype = DType::Unknown;
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
    uint32_t shard_index = 0;  // kSynthesizedShard for archive-owned (synthesized) tensors

    static constexpr uint32_t kSynthesizedShard = 0xFFFFFFFFu;

    int64_t numel() const noexcept;
};

class TensorNameMap;

// An extra safetensors file whose tensors join the archive when their checkpoint-native name starts
// with one of include_prefixes (all other tensors of the file are ignored and never read).
struct ArchiveExtraSource {
    std::string path;
    std::vector<std::string> include_prefixes;
};

struct ArchiveOpenOptions {
    // Renames checkpoint-native names to logical ones; nullptr or inactive = identity. With an active
    // map, separate GDP conv tensors (mixer.{q,k,v}_conv1d.weight, [C, K] each) are concatenated
    // into one logical mixer.conv1d.weight [Cq + Ck + Cv, 1, K] held in archive-owned memory.
    const TensorNameMap* names = nullptr;
    std::vector<ArchiveExtraSource> extra_sources;
};

class SafetensorsArchive {
public:
    SafetensorsArchive() = default;
    ~SafetensorsArchive();

    SafetensorsArchive(const SafetensorsArchive&) = delete;
    SafetensorsArchive& operator=(const SafetensorsArchive&) = delete;
    SafetensorsArchive(SafetensorsArchive&& other) noexcept;
    SafetensorsArchive& operator=(SafetensorsArchive&& other) noexcept;

    bool open(const std::string& model_dir, std::string& err);
    bool open(const std::string& model_dir, const ArchiveOpenOptions& opts, std::string& err);
    void close() noexcept;

    // Drops the page-cache pages behind a file-backed tensor (madvise + posix_fadvise DONTNEED).
    // Safe at any time: a later read faults the bytes back in from the file. Call it only after the
    // device copies that read the tensor have completed, or the drop is wasted work.
    void release_pages(const TensorView& tv) const noexcept;
    // release_pages for every tensor whose logical name starts with prefix; returns bytes released.
    uint64_t release_pages_with_prefix(std::string_view prefix) const noexcept;

    const TensorView* find(std::string_view name) const noexcept;
    const std::vector<TensorView>& tensors() const noexcept { return tensors_; }
    size_t shard_count() const noexcept { return shards_.size(); }
    uint64_t total_mapped_bytes() const noexcept { return total_mapped_bytes_; }
    const std::string& model_dir() const noexcept { return model_dir_; }

private:
    struct MappedShard {
        std::string path;
        int fd = -1;
        const uint8_t* base = nullptr;
        size_t file_size = 0;
    };

    bool map_shard(const std::string& path,
                   uint32_t shard_index,
                   const TensorNameMap* names,
                   const std::vector<std::string>* include_prefixes,
                   std::string& err);
    bool concat_gdp_convs(std::string& err);

    std::string model_dir_;
    std::vector<MappedShard> shards_;
    std::vector<TensorView> tensors_;
    std::unordered_map<std::string_view, size_t> index_;
    std::vector<std::unique_ptr<uint8_t[]>> owned_;  // backing store of synthesized tensors
    uint64_t total_mapped_bytes_ = 0;
};

}  // namespace spule::loader

#endif  // SPULE_LOADER_SAFETENSORS_MMAP_HPP
