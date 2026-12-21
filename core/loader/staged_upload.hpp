// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0
//
// Host-to-device uploads out of the memory-mapped checkpoint go through pinned bounce buffers.
// A direct hipMemcpy from pageable memory makes HIP pin the source pages, and they stay pinned
// after the copy: the loader can then no longer drop them from the page cache (madvise +
// fadvise), and on UMA every uploaded weight would sit in memory twice. Flash (≈ 84 GB per rank)
// cannot load that way; the bounce copy costs one memcpy per byte.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace spule::loader {

class StagedUploader {
public:
    StagedUploader() = default;
    ~StagedUploader();
    StagedUploader(const StagedUploader&) = delete;
    StagedUploader& operator=(const StagedUploader&) = delete;

    // dst <- src[0, bytes), queued on `stream`. src may be reused as soon as this returns.
    bool copy(void* dst, const void* src, size_t bytes, hipStream_t stream, std::string& err);
    // 2D copy (hipMemcpy2DAsync semantics: `height` rows of `width` bytes).
    bool copy_2d(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height,
                 hipStream_t stream, std::string& err);
    // A pinned host buffer of at least `bytes`, valid until the next call or release(); the
    // caller must have finished every device copy out of the previous one.
    void* pinned_scratch(size_t bytes, std::string& err);
    // Waits for the queued copies and frees all pinned memory.
    void release() noexcept;

private:
    static constexpr size_t kChunk = 32u << 20;
    static constexpr int kSlots = 2;
    bool ensure(std::string& err);
    bool take_slot(int& slot, std::string& err);
    bool queued(int slot, hipStream_t stream, std::string& err);

    void* buf_[kSlots] = {nullptr, nullptr};
    hipEvent_t ev_[kSlots] = {nullptr, nullptr};
    bool busy_[kSlots] = {false, false};
    int next_ = 0;
    void* scratch_ = nullptr;
    size_t scratch_bytes_ = 0;
};

// Asks the kernel to read [p, p + bytes) of a mapped file ahead (MADV_WILLNEED). Without it, a copy
// out of a cold mapping faults page by page: a sliced (column-shard) read defeats the readahead and
// the load runs at ≈ 30 MB/s instead of disk speed.
void prefetch_mapped(const void* p, size_t bytes) noexcept;

// The loader's uploader (loading is single-threaded per process).
StagedUploader& staged_uploader();

}  // namespace spule::loader
