// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "engine/snapshot_store.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <filesystem>
#include <nmmintrin.h>
#include <string_view>
#include <sys/file.h>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>
#include <unordered_set>
#include <utility>

namespace spule::engine {

namespace {

constexpr char kMagic[8] = {'S', 'P', 'U', 'L', 'S', 'N', 'P', '1'};
constexpr std::string_view kSuffix = ".spule";
constexpr std::string_view kTmpInfix = ".spule.tmp.";
constexpr const char* kLockName = ".spule-lock";
constexpr uint64_t kDefaultPendingMiB = 4096u;

struct Crc32cTable {
    uint32_t t[256];
    constexpr Crc32cTable() : t{} {
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (c >> 1) ^ 0x82F63B78u : (c >> 1);
            t[i] = c;
        }
    }
};
constexpr Crc32cTable kCrcTable{};

uint32_t crc32c_soft(uint32_t c, const uint8_t* p, size_t n) noexcept {
    while (n-- > 0u) c = kCrcTable.t[(c ^ *p++) & 0xFFu] ^ (c >> 8);
    return c;
}

__attribute__((target("sse4.2"))) uint32_t crc32c_sse42(uint32_t c, const uint8_t* p, size_t n) noexcept {
    uint64_t c64 = c;
    while (n >= 8u) {
        uint64_t v;
        std::memcpy(&v, p, sizeof(v));
        c64 = _mm_crc32_u64(c64, v);
        p += 8;
        n -= 8u;
    }
    c = static_cast<uint32_t>(c64);
    while (n-- > 0u) c = _mm_crc32_u8(c, *p++);
    return c;
}

bool has_sse42() noexcept {
    static const bool has = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("sse4.2") != 0;
    }();
    return has;
}

bool is_hex(std::string_view s) noexcept {
    for (const char ch : s) {
        if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'))) return false;
    }
    return true;
}

bool write_all(int fd, const void* data, size_t n) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    while (n > 0u) {
        const ssize_t w = ::write(fd, p, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) {
            errno = EIO;
            return false;
        }
        p += w;
        n -= static_cast<size_t>(w);
    }
    return true;
}

bool read_all(int fd, void* data, size_t n) noexcept {
    auto* p = static_cast<uint8_t*>(data);
    while (n > 0u) {
        const ssize_t r = ::read(fd, p, n);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        p += r;
        n -= static_cast<size_t>(r);
    }
    return true;
}

uint64_t pending_budget_from_env() noexcept {
    const char* v = std::getenv("SPULE_SNAPSHOT_PENDING_MB");
    if (v == nullptr || v[0] == '\0') return kDefaultPendingMiB << 20;
    char* end = nullptr;
    errno = 0;
    const unsigned long long mib = std::strtoull(v, &end, 10);
    if (errno != 0 || end == v || *end != '\0' || mib == 0u || mib > (1ull << 24)) {
        return kDefaultPendingMiB << 20;
    }
    return static_cast<uint64_t>(mib) << 20;
}

}  // namespace

uint32_t crc32c_extend(uint32_t crc, const void* data, size_t n) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    const uint32_t c = ~crc;
    return ~(has_sse42() ? crc32c_sse42(c, p, n) : crc32c_soft(c, p, n));
}

uint32_t crc32c_extend_portable(uint32_t crc, const void* data, size_t n) noexcept {
    return ~crc32c_soft(~crc, static_cast<const uint8_t*>(data), n);
}

void Fnv1a64::mix(const void* data, size_t n) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 0x00000100000001B3ull;
    }
}

void Fnv1a64::str(const std::string& s) noexcept {
    val(static_cast<uint64_t>(s.size()));
    mix(s.data(), s.size());
}

SnapshotHeader make_snapshot_header() noexcept {
    SnapshotHeader h{};
    std::memcpy(h.magic, kMagic, sizeof(kMagic));
    h.format_version = kSnapshotFormatVersion;
    h.header_bytes = static_cast<uint32_t>(sizeof(SnapshotHeader));
    return h;
}

std::string snapshot_key_hex(const uint8_t* key) {
    static constexpr char kDigits[] = "0123456789abcdef";
    std::string s(kSnapshotKeyBytes * 2u, '0');
    for (size_t i = 0; i < kSnapshotKeyBytes; ++i) {
        s[2u * i] = kDigits[key[i] >> 4];
        s[2u * i + 1u] = kDigits[key[i] & 0x0Fu];
    }
    return s;
}

HostBuffer::HostBuffer(size_t n) noexcept {
    if (n == 0u) return;
    p_ = static_cast<uint8_t*>(std::malloc(n));
    if (p_ != nullptr) n_ = n;
}

HostBuffer::~HostBuffer() {
    std::free(p_);
}

HostBuffer::HostBuffer(HostBuffer&& o) noexcept
    : p_(std::exchange(o.p_, nullptr)), n_(std::exchange(o.n_, 0u)) {}

HostBuffer& HostBuffer::operator=(HostBuffer&& o) noexcept {
    if (this != &o) {
        std::free(p_);
        p_ = std::exchange(o.p_, nullptr);
        n_ = std::exchange(o.n_, 0u);
    }
    return *this;
}

std::unique_ptr<SnapshotStore> SnapshotStore::open(const std::string& dir, std::string& err) {
    if (dir.empty()) {
        err = "empty snapshot directory";
        return nullptr;
    }
    // Missing parents are created as usual, the directory itself private to the user.
    std::filesystem::path path = std::filesystem::path(dir).lexically_normal();
    if (!path.has_filename() && path.has_parent_path()) path = path.parent_path();
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path(), ec);
        if (::mkdir(path.c_str(), 0700) != 0 && errno != EEXIST) {
            err = "cannot create snapshot directory " + dir + ": " + std::strerror(errno);
            return nullptr;
        }
    }
    const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open snapshot directory " + dir + ": " + std::strerror(errno);
        return nullptr;
    }
    if (::faccessat(fd, ".", W_OK, 0) != 0) {
        err = "snapshot directory " + dir + " is not writable: " + std::strerror(errno);
        ::close(fd);
        return nullptr;
    }
    // One process per directory: another rank or server would replace and delete its files.
    const int lock_fd = ::openat(fd, kLockName, O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (lock_fd < 0 || ::flock(lock_fd, LOCK_EX | LOCK_NB) != 0) {
        const int e = errno;
        err = e == EWOULDBLOCK
                  ? "snapshot directory " + dir + " is in use by another process (every rank and server needs its own)"
                  : "cannot lock snapshot directory " + dir + ": " + std::strerror(e);
        if (lock_fd >= 0) ::close(lock_fd);
        ::close(fd);
        return nullptr;
    }
    std::unique_ptr<SnapshotStore> store(new SnapshotStore(dir, fd, lock_fd, pending_budget_from_env()));
    store->writer_ = std::thread([s = store.get()] { s->writer_main(); });
    return store;
}

SnapshotStore::SnapshotStore(std::string dir, int dir_fd, int lock_fd, uint64_t budget) noexcept
    : dir_(std::move(dir)), dir_fd_(dir_fd), lock_fd_(lock_fd), budget_(budget) {}

SnapshotStore::~SnapshotStore() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    work_cv_.notify_all();
    if (writer_.joinable()) writer_.join();
    if (lock_fd_ >= 0) ::close(lock_fd_);  // releases the lock
    if (dir_fd_ >= 0) ::close(dir_fd_);
}

std::string SnapshotStore::name_for(const uint8_t* key) {
    return snapshot_key_hex(key) + std::string(kSuffix);
}

std::string SnapshotStore::path_for(const uint8_t* key) const {
    return dir_ + "/" + name_for(key);
}

bool SnapshotStore::reserve(uint64_t bytes) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (bytes > budget_ || pending_bytes_ > budget_ - bytes) return false;
    pending_bytes_ += bytes;
    return true;
}

void SnapshotStore::unreserve(uint64_t bytes) noexcept {
    {
        std::lock_guard<std::mutex> lk(mu_);
        pending_bytes_ -= std::min(pending_bytes_, bytes);
    }
    idle_cv_.notify_all();
}

bool SnapshotStore::submit(const SnapshotHeader& header, HostBuffer&& payload) noexcept {
    const uint64_t bytes = payload.size();
    try {
        std::lock_guard<std::mutex> lk(mu_);
        queue_.push_back(Job{header, std::move(payload)});
    } catch (...) {
        unreserve(bytes);
        return false;
    }
    work_cv_.notify_one();
    return true;
}

void SnapshotStore::drain() {
    std::unique_lock<std::mutex> lk(mu_);
    idle_cv_.wait(lk, [&] { return queue_.empty() && !busy_; });
}

void SnapshotStore::wait_for_key(const uint8_t* key) const {
    std::unique_lock<std::mutex> lk(mu_);
    idle_cv_.wait(lk, [&] {
        if (busy_ && std::memcmp(busy_key_, key, kSnapshotKeyBytes) == 0) return false;
        for (const Job& j : queue_) {
            if (std::memcmp(j.header.key, key, kSnapshotKeyBytes) == 0) return false;
        }
        return true;
    });
}

uint64_t SnapshotStore::pending_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return pending_bytes_;
}

uint64_t SnapshotStore::room_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return budget_ - std::min(budget_, pending_bytes_);
}

uint64_t SnapshotStore::failed_writes() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return failed_;
}

void SnapshotStore::writer_main() {
    std::unique_lock<std::mutex> lk(mu_);
    while (true) {
        work_cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
        if (queue_.empty()) break;  // stop_ with nothing left to write
        Job job = std::move(queue_.front());
        queue_.pop_front();
        busy_ = true;
        doomed_ = false;
        std::memcpy(busy_key_, job.header.key, kSnapshotKeyBytes);
        const uint64_t bytes = job.payload.size();
        lk.unlock();
        std::string tmp, fin;
        bool ok = false;
        try {
            fin = name_for(job.header.key);
            tmp = snapshot_key_hex(job.header.key) + std::string(kTmpInfix) + std::to_string(::getpid());
            ok = write_tmp(job, tmp);
        } catch (...) {
            ok = false;  // no host memory for a name: this write fails, the server goes on
        }
        job.payload = HostBuffer();
        lk.lock();
        // Renamed under the lock: a prune either finds the finished file or drops this write.
        const bool dropped = doomed_;
        bool renamed = false;
        if (ok && !dropped) {
            renamed = ::renameat(dir_fd_, tmp.c_str(), dir_fd_, fin.c_str()) == 0;
            if (!renamed) {
                std::fprintf(stderr, "spule: snapshot %s/%s: rename failed: %s\n", dir_.c_str(), fin.c_str(),
                             std::strerror(errno));
            }
        }
        if (!renamed && !tmp.empty()) (void)::unlinkat(dir_fd_, tmp.c_str(), 0);
        busy_ = false;
        doomed_ = false;
        pending_bytes_ -= std::min(pending_bytes_, bytes);
        if (!renamed && !dropped) ++failed_;
        idle_cv_.notify_all();
        if (renamed) {
            lk.unlock();
            (void)::fsync(dir_fd_);
            lk.lock();
        }
    }
}

bool SnapshotStore::write_tmp(const Job& job, const std::string& tmp) noexcept {
    SnapshotHeader h = job.header;
    h.payload_bytes = job.payload.size();
    h.crc32c = 0u;
    uint32_t crc = crc32c_extend(0u, &h, sizeof(h));
    crc = crc32c_extend(crc, job.payload.data(), job.payload.size());
    h.crc32c = crc;

    const int fd = ::openat(dir_fd_, tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) {
        std::fprintf(stderr, "spule: snapshot %s/%s: cannot create: %s\n", dir_.c_str(), tmp.c_str(),
                     std::strerror(errno));
        return false;
    }
    int failed_errno = 0;
    if (!write_all(fd, &h, sizeof(h)) || !write_all(fd, job.payload.data(), job.payload.size())) {
        failed_errno = errno != 0 ? errno : EIO;
    }
    if (failed_errno == 0 && ::fdatasync(fd) != 0) failed_errno = errno;
    if (failed_errno == 0) (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    if (::close(fd) != 0 && failed_errno == 0) failed_errno = errno;
    if (failed_errno != 0) {
        std::fprintf(stderr, "spule: snapshot %s/%s: write failed: %s\n", dir_.c_str(), tmp.c_str(),
                     std::strerror(failed_errno));
        return false;
    }
    return true;
}

SpuleStatus SnapshotStore::prune(const uint8_t* keep, size_t n, std::string& err) {
    std::unordered_set<std::string> keep_names;
    keep_names.reserve(n);
    for (size_t i = 0; i < n; ++i) keep_names.insert(name_for(keep + i * kSnapshotKeyBytes));
    std::deque<Job> dropped;  // freed after the lock
    std::unique_lock<std::mutex> lk(mu_);
    // Queued writes of keys not kept never happen; the one in progress ends without a file.
    for (auto it = queue_.begin(); it != queue_.end();) {
        if (keep_names.count(name_for(it->header.key)) == 0u) {
            pending_bytes_ -= std::min<uint64_t>(pending_bytes_, it->payload.size());
            dropped.push_back(std::move(*it));
            it = queue_.erase(it);
        } else {
            ++it;
        }
    }
    std::string busy_tmp;  // prefix of the temporary file of the write in progress
    if (busy_) {
        if (keep_names.count(name_for(busy_key_)) == 0u) doomed_ = true;
        busy_tmp = snapshot_key_hex(busy_key_) + std::string(kTmpInfix);
    }
    const int fd = ::openat(dir_fd_, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    DIR* d = fd >= 0 ? ::fdopendir(fd) : nullptr;
    if (d == nullptr) {
        err = "cannot list snapshot directory " + dir_ + ": " + std::strerror(errno);
        if (fd >= 0) ::close(fd);
        lk.unlock();
        idle_cv_.notify_all();
        return SPULE_ERR_IO;
    }
    const size_t hex_len = kSnapshotKeyBytes * 2u;
    size_t undeletable = 0;
    while (const dirent* e = ::readdir(d)) {
        const std::string_view name(e->d_name);
        if (name.size() < hex_len || !is_hex(name.substr(0, hex_len))) continue;
        const std::string_view rest = name.substr(hex_len);
        if (rest == kSuffix) {
            if (keep_names.count(std::string(name)) != 0u) continue;
        } else if (rest.size() > kTmpInfix.size() && rest.substr(0, kTmpInfix.size()) == kTmpInfix) {
            if (!busy_tmp.empty() && name.substr(0, busy_tmp.size()) == busy_tmp) continue;
        } else {
            continue;
        }
        // Only regular files: anything else under such a name is not ours.
        bool regular = e->d_type == DT_REG;
        if (e->d_type == DT_UNKNOWN) {
            struct stat st {};
            regular = ::fstatat(::dirfd(d), e->d_name, &st, AT_SYMLINK_NOFOLLOW) == 0 && S_ISREG(st.st_mode);
        }
        if (regular && ::unlinkat(::dirfd(d), e->d_name, 0) != 0 && errno != ENOENT) ++undeletable;
    }
    ::closedir(d);
    lk.unlock();
    idle_cv_.notify_all();  // readers waiting for a dropped write
    if (undeletable > 0u) {
        std::fprintf(stderr, "spule: snapshot directory %s: %zu files could not be deleted\n", dir_.c_str(),
                     undeletable);
    }
    return SPULE_OK;
}

SnapshotStore::Reader::Reader(int fd, const SnapshotHeader& h, uint64_t file_bytes, uint32_t crc) noexcept
    : fd_(fd), header_(h), file_bytes_(file_bytes), remaining_(h.payload_bytes), crc_(crc) {}

SnapshotStore::Reader::~Reader() {
    if (fd_ >= 0) {
        (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd_);
    }
}

bool SnapshotStore::Reader::read(void* dst, size_t n) noexcept {
    if (n > remaining_) return false;
    if (n == 0u) return true;
    if (!read_all(fd_, dst, n)) return false;
    crc_ = crc32c_extend(crc_, dst, n);
    remaining_ -= n;
    return true;
}

bool SnapshotStore::Reader::finish() const noexcept {
    return remaining_ == 0u && crc_ == header_.crc32c;
}

SpuleStatus SnapshotStore::open_reader(const uint8_t* key,
                                       uint64_t fingerprint,
                                       uint32_t rank,
                                       uint32_t world_size,
                                       std::unique_ptr<Reader>& out,
                                       std::string& err) const {
    out.reset();
    wait_for_key(key);
    const std::string path = path_for(key);
    // No links, and no blocking on a FIFO under the name (the type check follows).
    const int fd = ::openat(dir_fd_, name_for(key).c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) {
        const int e = errno;
        err = "snapshot file " + path + ": " + std::strerror(e);
        return e == ENOENT || e == ELOOP ? SPULE_ERR_NOT_FOUND : SPULE_ERR_IO;
    }
    auto reject = [&](const char* why) {
        err = "snapshot " + path + ": " + why;
        ::close(fd);
        return SPULE_ERR_NOT_FOUND;
    };
    struct stat stbuf {};
    if (::fstat(fd, &stbuf) != 0 || !S_ISREG(stbuf.st_mode)) return reject("not a regular file");
    const uint64_t file_bytes = static_cast<uint64_t>(stbuf.st_size);
    SnapshotHeader h{};
    if (file_bytes < sizeof(h) || !read_all(fd, &h, sizeof(h))) return reject("shorter than its header");
    if (std::memcmp(h.magic, kMagic, sizeof(kMagic)) != 0) return reject("bad magic");
    if (h.format_version != kSnapshotFormatVersion) return reject("other format version");
    if (h.header_bytes != sizeof(SnapshotHeader)) return reject("other header size");
    if (std::memcmp(h.key, key, kSnapshotKeyBytes) != 0) return reject("key does not match its name");
    if (h.fingerprint != fingerprint) return reject("written for another model or layout");
    if (h.rank != rank || h.world_size != world_size) return reject("written by another rank");
    if (h.payload_bytes != file_bytes - sizeof(h)) return reject("truncated or padded");
    if (h.meta_bytes > kMaxSnapshotMetaBytes || h.n_recent > kMaxSnapshotRecentTokens ||
        (h.flags & ~kSnapFlagsAll) != 0u) {
        return reject("header fields out of range");
    }
    SnapshotHeader zeroed = h;
    zeroed.crc32c = 0u;
    const uint32_t crc = crc32c_extend(0u, &zeroed, sizeof(zeroed));
    out.reset(new Reader(fd, h, file_bytes, crc));
    return SPULE_OK;
}

}  // namespace spule::engine
