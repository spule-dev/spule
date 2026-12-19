// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_LOADER_SAFETENSORS_MMAP_HPP
#define SPULE_LOADER_SAFETENSORS_MMAP_HPP

#include <cstddef>
#include <cstdint>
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
    uint32_t shard_index = 0;

    int64_t numel() const noexcept;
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
    void close() noexcept;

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

    bool map_shard(const std::string& path, uint32_t shard_index, std::string& err);

    std::string model_dir_;
    std::vector<MappedShard> shards_;
    std::vector<TensorView> tensors_;
    std::unordered_map<std::string_view, size_t> index_;
    uint64_t total_mapped_bytes_ = 0;
};

}  // namespace spule::loader

#endif  // SPULE_LOADER_SAFETENSORS_MMAP_HPP
