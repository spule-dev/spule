// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

// Session snapshot files (the disk tier of the prefix cache): one file per saved state and
// rank, named after the caller's 32-byte key. Writes run on a background thread (temporary
// file, fdatasync, rename, page cache dropped), so saving costs the engine thread only the
// device-to-host copy. Loads stream the file and check its CRC-32C at the end. The files hold
// conversations: the directory is private to the user (0700, files 0600), and one process
// at a time owns it (an exclusive lock on ".spule-lock").

#ifndef SPULE_ENGINE_SNAPSHOT_STORE_HPP
#define SPULE_ENGINE_SNAPSHOT_STORE_HPP

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "spule_api.h"

namespace spule::engine {

// CRC-32C (Castagnoli). crc32c_extend(0, p, n) is the CRC of p[0..n); extending that result
// with more bytes gives the CRC of the concatenation.
uint32_t crc32c_extend(uint32_t crc, const void* data, size_t n) noexcept;
// The same without SSE4.2 (the table path, also used on CPUs without it).
uint32_t crc32c_extend_portable(uint32_t crc, const void* data, size_t n) noexcept;

// FNV-1a, 64 bit, for layout fingerprints.
struct Fnv1a64 {
    uint64_t h = 0xCBF29CE484222325ull;
    void mix(const void* data, size_t n) noexcept;
    template <typename T>
    void val(T v) noexcept {
        mix(&v, sizeof(v));
    }
    void str(const std::string& s) noexcept;
};

inline constexpr size_t kSnapshotKeyBytes = SPULE_SNAPSHOT_KEY_BYTES;
inline constexpr uint32_t kSnapshotFormatVersion = 1u;
inline constexpr uint32_t kMaxSnapshotMetaBytes = 64u << 20;
inline constexpr uint32_t kMaxSnapshotRecentTokens = 1u << 16;

inline constexpr uint32_t kSnapFlagPendingLogits = 1u << 0;
inline constexpr uint32_t kSnapFlagPendingToken = 1u << 1;
inline constexpr uint32_t kSnapFlagRngSeeded = 1u << 2;
inline constexpr uint32_t kSnapFlagsAll = kSnapFlagPendingLogits | kSnapFlagPendingToken | kSnapFlagRngSeeded;

// On-disk header (little endian, the host order). The payload follows it directly.
struct SnapshotHeader {
    char magic[8];
    uint32_t format_version;
    uint32_t header_bytes;
    uint64_t fingerprint;    // model and state layout of the rank that wrote it
    uint64_t save_nonce;     // equal in the files every rank wrote for one save
    uint8_t key[kSnapshotKeyBytes];
    uint32_t rank;
    uint32_t world_size;
    uint32_t pos;
    uint32_t mtp_pos;
    uint32_t flags;          // kSnapFlag*
    uint32_t pending_token;
    uint64_t rng_state;
    uint32_t meta_bytes;     // caller metadata at the start of the payload
    uint32_t n_recent;       // recent tokens after the metadata
    uint64_t payload_bytes;
    uint32_t crc32c;         // over the header (this field zero) and the payload
    uint32_t reserved0;
    uint64_t reserved1;
};
static_assert(sizeof(SnapshotHeader) == 128, "SnapshotHeader is 128 bytes on disk");

// A header with the magic, version and size filled in and everything else zero.
SnapshotHeader make_snapshot_header() noexcept;

// Lower-case hex of a key: the file name is "<hex>.spule".
std::string snapshot_key_hex(const uint8_t* key);

// Uninitialised host memory (malloc) for a captured payload; data() is null if allocation failed.
class HostBuffer {
public:
    HostBuffer() noexcept = default;
    explicit HostBuffer(size_t n) noexcept;
    ~HostBuffer();
    HostBuffer(HostBuffer&& o) noexcept;
    HostBuffer& operator=(HostBuffer&& o) noexcept;
    HostBuffer(const HostBuffer&) = delete;
    HostBuffer& operator=(const HostBuffer&) = delete;

    [[nodiscard]] uint8_t* data() noexcept { return p_; }
    [[nodiscard]] const uint8_t* data() const noexcept { return p_; }
    [[nodiscard]] size_t size() const noexcept { return n_; }

private:
    uint8_t* p_ = nullptr;
    size_t n_ = 0;
};

class SnapshotStore {
public:
    // Creates `dir` if needed (missing parents as usual, `dir` itself 0700) and locks it: a
    // directory another process (another rank or server) holds fails to open. Pending writes
    // may hold up to SPULE_SNAPSHOT_PENDING_MB (default 4096) MiB of host memory.
    static std::unique_ptr<SnapshotStore> open(const std::string& dir, std::string& err);
    // Finishes every queued write.
    ~SnapshotStore();

    SnapshotStore(const SnapshotStore&) = delete;
    SnapshotStore& operator=(const SnapshotStore&) = delete;

    [[nodiscard]] const std::string& dir() const noexcept { return dir_; }
    [[nodiscard]] std::string path_for(const uint8_t* key) const;

    // Claims `bytes` of the pending-write budget for a capture; false if they do not fit.
    [[nodiscard]] bool reserve(uint64_t bytes) noexcept;
    // Returns a claim whose capture failed.
    void unreserve(uint64_t bytes) noexcept;
    // Queues a captured snapshot whose payload size was reserved. The writer computes the CRC.
    // False (the claim returned, the payload freed) if the queue cannot grow.
    [[nodiscard]] bool submit(const SnapshotHeader& header, HostBuffer&& payload) noexcept;
    // Waits until every queued write has finished.
    void drain();
    [[nodiscard]] uint64_t failed_writes() const noexcept;
    // Payload bytes claimed and not written yet.
    [[nodiscard]] uint64_t pending_bytes() const noexcept;
    // Payload bytes that can still be claimed.
    [[nodiscard]] uint64_t room_bytes() const noexcept;

    // Deletes every snapshot file whose key is not in keep[0..n) (n keys of kSnapshotKeyBytes)
    // and every leftover temporary file, without waiting for pending writes: a queued write of
    // a key not kept is dropped, one in progress ends without a file. Entries that are not
    // regular files stay, as do other files. SPULE_ERR_IO only if the directory cannot be
    // listed (a file that cannot be deleted is reported on stderr).
    SpuleStatus prune(const uint8_t* keep, size_t n, std::string& err);

    // Sequential reader of one snapshot's payload, checking the CRC at the end.
    class Reader {
    public:
        ~Reader();
        Reader(const Reader&) = delete;
        Reader& operator=(const Reader&) = delete;

        [[nodiscard]] const SnapshotHeader& header() const noexcept { return header_; }
        [[nodiscard]] uint64_t file_bytes() const noexcept { return file_bytes_; }
        // Reads the next n payload bytes into dst.
        [[nodiscard]] bool read(void* dst, size_t n) noexcept;
        // True if the whole payload was read and the CRC matches.
        [[nodiscard]] bool finish() const noexcept;

    private:
        friend class SnapshotStore;
        Reader(int fd, const SnapshotHeader& h, uint64_t file_bytes, uint32_t crc) noexcept;
        int fd_ = -1;
        SnapshotHeader header_{};
        uint64_t file_bytes_ = 0;
        uint64_t remaining_ = 0;
        uint32_t crc_ = 0;
    };

    // Opens the snapshot of `key` and checks magic, version, sizes, key, fingerprint, rank
    // and world size. SPULE_ERR_NOT_FOUND (err says why) if it is missing or does not fit;
    // SPULE_ERR_IO if it exists but cannot be opened (a passing error: keep it).
    SpuleStatus open_reader(const uint8_t* key,
                            uint64_t fingerprint,
                            uint32_t rank,
                            uint32_t world_size,
                            std::unique_ptr<Reader>& out,
                            std::string& err) const;

private:
    struct Job {
        SnapshotHeader header;
        HostBuffer payload;
    };

    SnapshotStore(std::string dir, int dir_fd, int lock_fd, uint64_t budget) noexcept;
    void writer_main();
    // Writes the header and payload to `tmp` in the directory and syncs it.
    bool write_tmp(const Job& job, const std::string& tmp) noexcept;
    // "<hex>.spule" of a key.
    [[nodiscard]] static std::string name_for(const uint8_t* key);
    // Waits until no queued or running write has this key (a read then sees the newest file).
    void wait_for_key(const uint8_t* key) const;

    std::string dir_;
    int dir_fd_ = -1;
    int lock_fd_ = -1;
    uint64_t budget_ = 0;

    mutable std::mutex mu_;
    std::condition_variable work_cv_;
    mutable std::condition_variable idle_cv_;
    std::deque<Job> queue_;
    uint64_t pending_bytes_ = 0;
    uint64_t failed_ = 0;
    bool busy_ = false;
    bool doomed_ = false;  // a prune dropped the write in progress: no rename
    uint8_t busy_key_[kSnapshotKeyBytes] = {};
    bool stop_ = false;
    std::thread writer_;
};

}  // namespace spule::engine

#endif  // SPULE_ENGINE_SNAPSHOT_STORE_HPP
