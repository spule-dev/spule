// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "loader/staged_upload.hpp"

#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <mutex>

namespace spule::loader {

namespace {

struct MappedFile {
    uintptr_t base;
    size_t bytes;
    int fd;
};

// Never destroyed (like staged_uploader()): an archive closed during static destruction must
// still find them.
std::mutex& files_mu() {
    static auto* mu = new std::mutex();
    return *mu;
}
std::vector<MappedFile>& files() {
    static auto* v = new std::vector<MappedFile>();
    return *v;
}

}  // namespace

void register_mapped_file(const void* base, size_t bytes, int fd) noexcept {
    if (base == nullptr || bytes == 0 || fd < 0) return;
    try {
        std::lock_guard<std::mutex> lk(files_mu());
        files().push_back({reinterpret_cast<uintptr_t>(base), bytes, fd});
    } catch (...) {
        // Without the entry, reads of this file fall back to memcpy out of the mapping.
    }
}

void unregister_mapped_file(const void* base) noexcept {
    std::lock_guard<std::mutex> lk(files_mu());
    const uintptr_t b = reinterpret_cast<uintptr_t>(base);
    auto& v = files();
    v.erase(std::remove_if(v.begin(), v.end(), [b](const MappedFile& f) { return f.base == b; }), v.end());
}

bool read_mapped(void* dst, const void* src, size_t bytes, std::string& err) {
    if (bytes == 0) return true;
    const uintptr_t s = reinterpret_cast<uintptr_t>(src);
    int fd = -1;
    off_t off = 0;
    {
        std::lock_guard<std::mutex> lk(files_mu());
        for (const MappedFile& f : files()) {
            if (s >= f.base && s - f.base <= f.bytes && bytes <= f.bytes - (s - f.base)) {
                fd = f.fd;
                off = static_cast<off_t>(s - f.base);
                break;
            }
        }
    }
    if (fd < 0) {
        std::memcpy(dst, src, bytes);
        return true;
    }
    auto* d = static_cast<unsigned char*>(dst);
    size_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd, d + done, bytes - done, off + static_cast<off_t>(done));
        const int e = errno;
        if (n < 0 && e == EINTR) continue;
        if (n <= 0) {
            err = "checkpoint read failed at file offset " + std::to_string(off + static_cast<off_t>(done)) +
                  (n < 0 ? std::string(": ") + std::strerror(e) : std::string(": unexpected end of file"));
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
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
    for (size_t off = 0; off < bytes; off += kChunk) {
        const size_t n = std::min(kChunk, bytes - off);
        int slot = 0;
        if (!take_slot(slot, err)) return false;
        if (!read_mapped(buf_[slot], s + off, n, err)) return false;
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
        const auto* first = static_cast<const unsigned char*>(src) + r0 * spitch;
        const size_t span = (rows - 1) * spitch + width;
        if (span <= 2 * kChunk) {
            // One large read of the rows' whole range (a column shard reads the other ranks'
            // columns too: twice the bytes for TP=2, but sequential), then pack the rows.
            try {
                if (span_.size() < span) span_.resize(span);
            } catch (...) {
                err = "upload bounce buffer: out of host memory for a " + std::to_string(span) + " B read";
                return false;
            }
            if (!read_mapped(span_.data(), first, span, err)) return false;
            for (size_t r = 0; r < rows; ++r) std::memcpy(b + r * width, span_.data() + r * spitch, width);
        } else {
            // Widely spaced rows: read groups of rows whose range fits the span buffer.
            const size_t group = std::max<size_t>(1u, (2 * kChunk - width) / spitch + 1u);
            try {
                if (span_.size() < (group - 1) * spitch + width) span_.resize((group - 1) * spitch + width);
            } catch (...) {
                err = "upload bounce buffer: out of host memory for a strided read";
                return false;
            }
            for (size_t g0 = 0; g0 < rows; g0 += group) {
                const size_t gr = std::min(group, rows - g0);
                if (!read_mapped(span_.data(), first + g0 * spitch, (gr - 1) * spitch + width, err)) return false;
                for (size_t r = 0; r < gr; ++r) std::memcpy(b + (g0 + r) * width, span_.data() + r * spitch, width);
            }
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
    std::vector<unsigned char>().swap(span_);
    next_ = 0;
}

StagedUploader& staged_uploader() {
    // One uploader per thread: two engines that load at the same time in one process (the
    // in-process TP=2 tests) must not share bounce slots, the span buffer or the pinned scratch,
    // and one load's release() must not free the other's buffers. Never destroyed: a destructor
    // at thread or process exit could run after the HIP runtime is gone. The loader calls
    // release() when it is done; a thread that never does keeps its pinned memory until exit.
    thread_local StagedUploader* up = new StagedUploader();
    return *up;
}

}  // namespace spule::loader
