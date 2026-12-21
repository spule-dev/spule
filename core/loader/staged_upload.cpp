// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "loader/staged_upload.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>

namespace spule::loader {

void prefetch_mapped(const void* p, size_t bytes) noexcept {
    if (p == nullptr || bytes == 0) return;
    const uintptr_t page = static_cast<uintptr_t>(::sysconf(_SC_PAGESIZE));
    const uintptr_t a = reinterpret_cast<uintptr_t>(p) & ~(page - 1u);
    const uintptr_t b = reinterpret_cast<uintptr_t>(p) + bytes;
    (void)::madvise(reinterpret_cast<void*>(a), static_cast<size_t>(b - a), MADV_WILLNEED);
}

StagedUploader::~StagedUploader() { release(); }

bool StagedUploader::ensure(std::string& err) {
    for (int i = 0; i < kSlots; ++i) {
        if (buf_[i] == nullptr && hipHostMalloc(&buf_[i], kChunk, hipHostMallocDefault) != hipSuccess) {
            buf_[i] = nullptr;
            err = "hipHostMalloc failed for the upload bounce buffer";
            return false;
        }
        if (ev_[i] == nullptr && hipEventCreateWithFlags(&ev_[i], hipEventDisableTiming) != hipSuccess) {
            ev_[i] = nullptr;
            err = "hipEventCreate failed for the upload bounce buffer";
            return false;
        }
    }
    return true;
}

bool StagedUploader::take_slot(int& slot, std::string& err) {
    if (!ensure(err)) return false;
    slot = next_;
    next_ = (next_ + 1) % kSlots;
    if (busy_[slot]) {
        if (hipEventSynchronize(ev_[slot]) != hipSuccess) {
            err = "upload bounce buffer: waiting for an earlier copy failed";
            return false;
        }
        busy_[slot] = false;
    }
    return true;
}

bool StagedUploader::queued(int slot, hipStream_t stream, std::string& err) {
    if (hipEventRecord(ev_[slot], stream) != hipSuccess) {
        err = "upload bounce buffer: hipEventRecord failed";
        return false;
    }
    busy_[slot] = true;
    return true;
}

bool StagedUploader::copy(void* dst, const void* src, size_t bytes, hipStream_t stream, std::string& err) {
    auto* d = static_cast<unsigned char*>(dst);
    const auto* s = static_cast<const unsigned char*>(src);
    prefetch_mapped(src, bytes);
    for (size_t off = 0; off < bytes; off += kChunk) {
        const size_t n = std::min(kChunk, bytes - off);
        int slot = 0;
        if (!take_slot(slot, err)) return false;
        std::memcpy(buf_[slot], s + off, n);
        if (hipMemcpyAsync(d + off, buf_[slot], n, hipMemcpyHostToDevice, stream) != hipSuccess) {
            err = "upload bounce buffer: hipMemcpyAsync failed";
            return false;
        }
        if (!queued(slot, stream, err)) return false;
    }
    return true;
}

bool StagedUploader::copy_2d(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width,
                             size_t height, hipStream_t stream, std::string& err) {
    if (width == 0 || height == 0) return true;
    prefetch_mapped(src, (height - 1) * spitch + width);
    if (width > kChunk) {  // rows larger than a chunk: one plain copy per row
        for (size_t r = 0; r < height; ++r) {
            if (!copy(static_cast<unsigned char*>(dst) + r * dpitch,
                      static_cast<const unsigned char*>(src) + r * spitch, width, stream, err)) {
                return false;
            }
        }
        return true;
    }
    const size_t rows_per_chunk = kChunk / width;
    for (size_t r0 = 0; r0 < height; r0 += rows_per_chunk) {
        const size_t rows = std::min(rows_per_chunk, height - r0);
        int slot = 0;
        if (!take_slot(slot, err)) return false;
        auto* b = static_cast<unsigned char*>(buf_[slot]);
        for (size_t r = 0; r < rows; ++r) {
            std::memcpy(b + r * width, static_cast<const unsigned char*>(src) + (r0 + r) * spitch, width);
        }
        if (hipMemcpy2DAsync(static_cast<unsigned char*>(dst) + r0 * dpitch, dpitch, b, width, width, rows,
                             hipMemcpyHostToDevice, stream) != hipSuccess) {
            err = "upload bounce buffer: hipMemcpy2DAsync failed";
            return false;
        }
        if (!queued(slot, stream, err)) return false;
    }
    return true;
}

void* StagedUploader::pinned_scratch(size_t bytes, std::string& err) {
    if (bytes <= scratch_bytes_) return scratch_;
    if (scratch_ != nullptr) (void)hipHostFree(scratch_);
    scratch_ = nullptr;
    scratch_bytes_ = 0;
    if (hipHostMalloc(&scratch_, bytes, hipHostMallocDefault) != hipSuccess) {
        scratch_ = nullptr;
        err = "hipHostMalloc failed for a " + std::to_string(bytes) + " B upload scratch buffer";
        return nullptr;
    }
    scratch_bytes_ = bytes;
    return scratch_;
}

void StagedUploader::release() noexcept {
    for (int i = 0; i < kSlots; ++i) {
        if (ev_[i] != nullptr) {
            if (busy_[i]) (void)hipEventSynchronize(ev_[i]);
            (void)hipEventDestroy(ev_[i]);
            ev_[i] = nullptr;
        }
        busy_[i] = false;
        if (buf_[i] != nullptr) (void)hipHostFree(buf_[i]);
        buf_[i] = nullptr;
    }
    if (scratch_ != nullptr) (void)hipHostFree(scratch_);
    scratch_ = nullptr;
    scratch_bytes_ = 0;
    next_ = 0;
}

StagedUploader& staged_uploader() {
    // Never destroyed: a static destructor would run after the HIP runtime is gone. The loader
    // calls release() when it is done.
    static StagedUploader* up = new StagedUploader();
    return *up;
}

}  // namespace spule::loader
