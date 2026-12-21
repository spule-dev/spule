// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

// SnapshotStore without a GPU: CRC-32C vectors (both paths), a background write read back,
// every header check, damaged and truncated files, the pending-write budget, pruning (which
// drops pending writes instead of waiting for them), the directory lock and permissions,
// failed writes, and names that are not regular files.

#include "engine/snapshot_store.hpp"

#include <algorithm>
#include <cstddef>
#include <system_error>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#define CHECK(expr)                                                                        \
    do {                                                                                   \
        if (!(expr)) {                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);          \
            return 1;                                                                      \
        }                                                                                  \
    } while (0)

namespace {

using spule::engine::HostBuffer;
using spule::engine::SnapshotHeader;
using spule::engine::SnapshotStore;

constexpr uint64_t kFingerprint = 0x1234567890ABCDEFull;

struct TempDir {
    std::string path;
    TempDir() {
        char tmpl[] = "/tmp/spule-snapshot-test-XXXXXX";
        const char* p = ::mkdtemp(tmpl);
        path = p != nullptr ? p : "";
    }
    ~TempDir() {
        std::error_code ec;
        if (!path.empty()) std::filesystem::remove_all(path, ec);
    }
};

void make_key(uint8_t* key, uint8_t seed) {
    for (size_t i = 0; i < spule::engine::kSnapshotKeyBytes; ++i) key[i] = static_cast<uint8_t>(seed * 31u + i);
}

SnapshotHeader header_for(const uint8_t* key, uint32_t meta_bytes, uint64_t payload) {
    SnapshotHeader h = spule::engine::make_snapshot_header();
    h.fingerprint = kFingerprint;
    h.save_nonce = 77u;
    std::memcpy(h.key, key, spule::engine::kSnapshotKeyBytes);
    h.rank = 0u;
    h.world_size = 1u;
    h.pos = 5u;
    h.flags = spule::engine::kSnapFlagPendingToken;
    h.pending_token = 42u;
    h.meta_bytes = meta_bytes;
    h.payload_bytes = payload;
    return h;
}

bool file_exists(const std::string& path) {
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0;
}

// Writes a payload of n bytes (byte i = i * 7 + seed) through the store.
bool write_snapshot(SnapshotStore& store, const uint8_t* key, size_t n, uint8_t seed, uint32_t meta_bytes = 0u) {
    if (!store.reserve(n)) return false;
    HostBuffer buf(n);
    if (n > 0u && buf.data() == nullptr) return false;
    for (size_t i = 0; i < n; ++i) buf.data()[i] = static_cast<uint8_t>(i * 7u + seed);
    return store.submit(header_for(key, meta_bytes, n), std::move(buf));
}

uint32_t file_mode(const std::string& path) {
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0 ? static_cast<uint32_t>(st.st_mode & 0777u) : 0xFFFFFFFFu;
}

bool make_file(const std::string& path) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT, 0644);
    if (fd < 0) return false;
    ::close(fd);
    return true;
}

int test_crc32c() {
    using spule::engine::crc32c_extend;
    CHECK(crc32c_extend(0u, "", 0u) == 0u);
    CHECK(crc32c_extend(0u, "123456789", 9u) == 0xE3069283u);
    std::vector<uint8_t> zeros(32, 0u), ones(32, 0xFFu);
    CHECK(crc32c_extend(0u, zeros.data(), zeros.size()) == 0x8A9136AAu);
    CHECK(crc32c_extend(0u, ones.data(), ones.size()) == 0x62A8AB43u);
    // Extending part by part equals one pass, for every split of an odd-length buffer.
    std::vector<uint8_t> data(1000);
    for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<uint8_t>(i * 131u + 7u);
    const uint32_t whole = crc32c_extend(0u, data.data(), data.size());
    for (size_t cut = 0; cut <= data.size(); cut += 37u) {
        const uint32_t a = crc32c_extend(0u, data.data(), cut);
        CHECK(crc32c_extend(a, data.data() + cut, data.size() - cut) == whole);
    }
    // The table path (CPUs without SSE4.2) agrees, also when mixed with the other one.
    using spule::engine::crc32c_extend_portable;
    CHECK(crc32c_extend_portable(0u, "123456789", 9u) == 0xE3069283u);
    CHECK(crc32c_extend_portable(0u, zeros.data(), zeros.size()) == 0x8A9136AAu);
    CHECK(crc32c_extend_portable(0u, ones.data(), ones.size()) == 0x62A8AB43u);
    CHECK(crc32c_extend_portable(0u, data.data(), data.size()) == whole);
    for (size_t cut = 1; cut < data.size(); cut += 111u) {
        const uint32_t a = crc32c_extend_portable(0u, data.data(), cut);
        CHECK(crc32c_extend(a, data.data() + cut, data.size() - cut) == whole);
    }
    std::printf("  crc32c vectors and splits      : PASS\n");
    return 0;
}

int test_write_and_read() {
    TempDir dir;
    CHECK(!dir.path.empty());
    std::string err;
    auto store = SnapshotStore::open(dir.path + "/cache", err);
    CHECK(store != nullptr);
    uint8_t key[spule::engine::kSnapshotKeyBytes];
    make_key(key, 1u);
    const size_t n = 3u * 1024u * 1024u + 17u;
    CHECK(write_snapshot(*store, key, n, 3u, 16u));
    store->drain();
    CHECK(store->failed_writes() == 0u);
    const std::string path = store->path_for(key);
    CHECK(path == dir.path + "/cache/" + spule::engine::snapshot_key_hex(key) + ".spule");
    CHECK(file_exists(path));

    std::unique_ptr<SnapshotStore::Reader> r;
    CHECK(store->open_reader(key, kFingerprint, 0u, 1u, r, err) == SPULE_OK);
    CHECK(r->header().pos == 5u && r->header().pending_token == 42u && r->header().save_nonce == 77u);
    CHECK(r->header().meta_bytes == 16u && r->header().payload_bytes == n);
    CHECK(r->file_bytes() == n + sizeof(SnapshotHeader));
    std::vector<uint8_t> back(n);
    // Read in uneven pieces; finish() holds only once everything was read.
    size_t off = 0;
    const size_t pieces[] = {1u, 15u, 4096u, 1u << 20};
    for (size_t i = 0; off < n; ++i) {
        const size_t c = std::min(pieces[i % 4u], n - off);
        CHECK(!r->finish());
        CHECK(r->read(back.data() + off, c));
        off += c;
    }
    CHECK(r->finish());
    uint8_t extra = 0u;
    CHECK(!r->read(&extra, 1u));
    for (size_t i = 0; i < n; ++i) CHECK(back[i] == static_cast<uint8_t>(i * 7u + 3u));

    // Every header check rejects with NOT_FOUND.
    uint8_t other[spule::engine::kSnapshotKeyBytes];
    make_key(other, 2u);
    CHECK(store->open_reader(other, kFingerprint, 0u, 1u, r, err) == SPULE_ERR_NOT_FOUND && !r);
    CHECK(store->open_reader(key, kFingerprint + 1u, 0u, 1u, r, err) == SPULE_ERR_NOT_FOUND);
    CHECK(err.find("another model") != std::string::npos);
    CHECK(store->open_reader(key, kFingerprint, 1u, 2u, r, err) == SPULE_ERR_NOT_FOUND);
    // A file renamed to another key's name does not load under that key.
    const std::string other_path = store->path_for(other);
    CHECK(::link(path.c_str(), other_path.c_str()) == 0);
    CHECK(store->open_reader(other, kFingerprint, 0u, 1u, r, err) == SPULE_ERR_NOT_FOUND);
    CHECK(err.find("key does not match") != std::string::npos);
    CHECK(::unlink(other_path.c_str()) == 0);
    std::printf("  write, read back, header checks: PASS\n");
    return 0;
}

int test_damage() {
    TempDir dir;
    std::string err;
    auto store = SnapshotStore::open(dir.path, err);
    CHECK(store != nullptr);
    uint8_t key[spule::engine::kSnapshotKeyBytes];
    make_key(key, 5u);
    const size_t n = 100000u;
    CHECK(write_snapshot(*store, key, n, 9u));
    store->drain();
    const std::string path = store->path_for(key);

    // One flipped payload byte: the header still opens, the CRC fails at the end.
    {
        const int fd = ::open(path.c_str(), O_RDWR);
        CHECK(fd >= 0);
        uint8_t b = 0u;
        const off_t at = static_cast<off_t>(sizeof(SnapshotHeader) + 54321u);
        CHECK(::pread(fd, &b, 1u, at) == 1);
        b ^= 0x10u;
        CHECK(::pwrite(fd, &b, 1u, at) == 1);
        ::close(fd);
    }
    std::unique_ptr<SnapshotStore::Reader> r;
    CHECK(store->open_reader(key, kFingerprint, 0u, 1u, r, err) == SPULE_OK);
    std::vector<uint8_t> back(n);
    CHECK(r->read(back.data(), n));
    CHECK(!r->finish());
    r.reset();

    // A flipped header byte outside the checked fields: only the CRC catches it.
    CHECK(write_snapshot(*store, key, n, 9u));
    store->drain();
    {
        const int fd = ::open(path.c_str(), O_RDWR);
        CHECK(fd >= 0);
        const uint8_t junk = 0x5Au;
        CHECK(::pwrite(fd, &junk, 1u, static_cast<off_t>(offsetof(SnapshotHeader, rng_state))) == 1);
        ::close(fd);
    }
    CHECK(store->open_reader(key, kFingerprint, 0u, 1u, r, err) == SPULE_OK);
    CHECK(r->read(back.data(), n));
    CHECK(!r->finish());
    r.reset();

    // Truncated: rejected before any payload is read.
    CHECK(write_snapshot(*store, key, n, 9u));
    store->drain();
    CHECK(::truncate(path.c_str(), static_cast<off_t>(sizeof(SnapshotHeader) + n - 1u)) == 0);
    CHECK(store->open_reader(key, kFingerprint, 0u, 1u, r, err) == SPULE_ERR_NOT_FOUND);
    CHECK(err.find("truncated") != std::string::npos);
    CHECK(::truncate(path.c_str(), 10) == 0);
    CHECK(store->open_reader(key, kFingerprint, 0u, 1u, r, err) == SPULE_ERR_NOT_FOUND);
    // Rewritten, the snapshot loads again.
    CHECK(write_snapshot(*store, key, n, 9u));
    store->drain();
    CHECK(store->open_reader(key, kFingerprint, 0u, 1u, r, err) == SPULE_OK);
    CHECK(r->read(back.data(), n) && r->finish());
    std::printf("  damaged and truncated files    : PASS\n");
    return 0;
}

int test_budget_and_prune() {
    TempDir dir;
    CHECK(::setenv("SPULE_SNAPSHOT_PENDING_MB", "1", 1) == 0);
    std::string err;
    auto store = SnapshotStore::open(dir.path, err);
    CHECK(::unsetenv("SPULE_SNAPSHOT_PENDING_MB") == 0);
    CHECK(store != nullptr);
    // 1 MiB budget: one claim of 1 MiB fits, nothing more until it is returned.
    CHECK(store->reserve(1u << 20));
    CHECK(!store->reserve(1u));
    store->unreserve(1u << 20);
    CHECK(!store->reserve((1u << 20) + 1u));
    CHECK(store->reserve(600000u));
    CHECK(!store->reserve(600000u));
    store->unreserve(600000u);

    uint8_t a[32], b[32], c[32];
    make_key(a, 10u);
    make_key(b, 11u);
    make_key(c, 12u);
    CHECK(write_snapshot(*store, a, 1000u, 1u));
    CHECK(write_snapshot(*store, b, 1000u, 2u));
    CHECK(write_snapshot(*store, c, 1000u, 3u));
    // Files the store does not own stay, as does a directory under a snapshot's name;
    // leftover temporary files go.
    uint8_t d[32];
    make_key(d, 13u);
    const std::string foreign = dir.path + "/notes.txt";
    const std::string upper = dir.path + "/" + std::string(64, 'A') + ".spule";
    const std::string tmp = store->path_for(d) + ".tmp.999999";
    for (const std::string& p : {foreign, upper, tmp}) CHECK(make_file(p));
    CHECK(::mkdir(store->path_for(d).c_str(), 0700) == 0);
    uint8_t keep[64];
    std::memcpy(keep, a, 32);
    std::memcpy(keep + 32, c, 32);
    // Does not wait for the queued writes: b's is dropped, a's and c's land.
    CHECK(store->prune(keep, 2u, err) == SPULE_OK);
    store->drain();
    CHECK(store->failed_writes() == 0u);
    CHECK(file_exists(store->path_for(a)));
    CHECK(!file_exists(store->path_for(b)));
    CHECK(file_exists(store->path_for(c)));
    CHECK(file_exists(foreign) && file_exists(upper) && file_exists(store->path_for(d)));
    CHECK(!file_exists(tmp));
    CHECK(store->prune(nullptr, 0u, err) == SPULE_OK);
    CHECK(!file_exists(store->path_for(a)) && !file_exists(store->path_for(c)));
    CHECK(file_exists(foreign));
    std::printf("  pending budget and prune       : PASS\n");
    return 0;
}

int test_prune_drops_pending_writes() {
    TempDir dir;
    std::string err;
    auto store = SnapshotStore::open(dir.path, err);
    CHECK(store != nullptr);
    // Enough writes that most are still queued (or running) when the prune comes.
    std::vector<std::vector<uint8_t>> keys(12, std::vector<uint8_t>(32));
    for (size_t i = 0; i < keys.size(); ++i) {
        make_key(keys[i].data(), static_cast<uint8_t>(40u + i));
        CHECK(write_snapshot(*store, keys[i].data(), 16u << 20, static_cast<uint8_t>(i)));
    }
    CHECK(store->prune(keys[5].data(), 1u, err) == SPULE_OK);
    // A reader of a dropped key does not wait for a write that never comes.
    std::unique_ptr<SnapshotStore::Reader> r;
    CHECK(store->open_reader(keys[7].data(), kFingerprint, 0u, 1u, r, err) == SPULE_ERR_NOT_FOUND);
    store->drain();
    CHECK(store->failed_writes() == 0u);
    for (size_t i = 0; i < keys.size(); ++i) {
        // Written before the prune came (and then deleted) or dropped: only the kept one is left.
        CHECK(file_exists(store->path_for(keys[i].data())) == (i == 5u));
    }
    // The budget of the dropped writes is free again.
    CHECK(store->reserve(4000ull << 20));
    store->unreserve(4000ull << 20);
    std::error_code ec;
    size_t entries = 0;
    for (const auto& e : std::filesystem::directory_iterator(dir.path, ec)) {
        (void)e;
        ++entries;
    }
    CHECK(entries == 2u);  // the kept snapshot and the lock file
    std::printf("  prune drops pending writes     : PASS\n");
    return 0;
}

int test_lock_and_permissions() {
    TempDir dir;
    std::string err;
    const std::string sub = dir.path + "/a/b/cache";
    auto first = SnapshotStore::open(sub, err);
    CHECK(first != nullptr);  // parents created
    CHECK(file_mode(sub) == 0700u);
    auto second = SnapshotStore::open(sub + "/", err);
    CHECK(second == nullptr);
    CHECK(err.find("in use by another process") != std::string::npos);
    uint8_t key[32];
    make_key(key, 60u);
    CHECK(write_snapshot(*first, key, 1000u, 1u));
    first->drain();
    CHECK(file_mode(first->path_for(key)) == 0600u);
    first.reset();
    second = SnapshotStore::open(sub, err);  // the lock went with the first store
    CHECK(second != nullptr);
    std::printf("  directory lock, permissions    : PASS\n");
    return 0;
}

int test_header_fields() {
    TempDir dir;
    std::string err;
    auto store = SnapshotStore::open(dir.path, err);
    CHECK(store != nullptr);
    uint8_t key[32];
    make_key(key, 70u);
    struct Field {
        size_t offset;
        uint32_t value;
    };
    const Field fields[] = {
        {offsetof(SnapshotHeader, magic), 0x58585858u},
        {offsetof(SnapshotHeader, format_version), 99u},
        {offsetof(SnapshotHeader, header_bytes), 64u},
        {offsetof(SnapshotHeader, flags), 1u << 9},
        {offsetof(SnapshotHeader, meta_bytes), spule::engine::kMaxSnapshotMetaBytes + 1u},
        {offsetof(SnapshotHeader, n_recent), spule::engine::kMaxSnapshotRecentTokens + 1u},
        {offsetof(SnapshotHeader, world_size), 2u},
    };
    for (const Field& f : fields) {
        CHECK(write_snapshot(*store, key, 4096u, 1u));
        store->drain();
        const int fd = ::open(store->path_for(key).c_str(), O_RDWR);
        CHECK(fd >= 0);
        CHECK(::pwrite(fd, &f.value, sizeof(f.value), static_cast<off_t>(f.offset)) == 4);
        ::close(fd);
        std::unique_ptr<SnapshotStore::Reader> r;
        CHECK(store->open_reader(key, kFingerprint, 0u, 1u, r, err) == SPULE_ERR_NOT_FOUND);
    }
    std::printf("  header field checks            : PASS\n");
    return 0;
}

int test_failed_write_and_odd_names() {
    TempDir dir;
    std::string err;
    auto store = SnapshotStore::open(dir.path, err);
    CHECK(store != nullptr);
    uint8_t key[32], link_key[32], fifo_key[32];
    make_key(key, 80u);
    make_key(link_key, 81u);
    make_key(fifo_key, 82u);
    CHECK(write_snapshot(*store, key, 5000u, 1u));
    store->drain();
    if (::geteuid() != 0) {
        // A write that fails (no permission for the temporary file) counts as failed and
        // leaves the older file of that key as it was.
        CHECK(::chmod(dir.path.c_str(), 0500) == 0);
        CHECK(write_snapshot(*store, key, 5000u, 2u));
        store->drain();
        CHECK(::chmod(dir.path.c_str(), 0700) == 0);
        CHECK(store->failed_writes() == 1u);
        std::unique_ptr<SnapshotStore::Reader> r;
        CHECK(store->open_reader(key, kFingerprint, 0u, 1u, r, err) == SPULE_OK);
        std::vector<uint8_t> back(5000u);
        CHECK(r->read(back.data(), back.size()) && r->finish());
        CHECK(back[10] == static_cast<uint8_t>(10u * 7u + 1u));
    }
    // A link or a FIFO under a snapshot's name is not one (and does not block the reader).
    CHECK(::symlink(store->path_for(key).c_str(), store->path_for(link_key).c_str()) == 0);
    CHECK(::mkfifo(store->path_for(fifo_key).c_str(), 0600) == 0);
    std::unique_ptr<SnapshotStore::Reader> r;
    CHECK(store->open_reader(link_key, kFingerprint, 0u, 1u, r, err) == SPULE_ERR_NOT_FOUND);
    CHECK(store->open_reader(fifo_key, kFingerprint, 0u, 1u, r, err) == SPULE_ERR_NOT_FOUND);
    // Prune leaves them alone and still succeeds.
    CHECK(store->prune(nullptr, 0u, err) == SPULE_OK);
    CHECK(!file_exists(store->path_for(key)));
    struct stat st {};
    CHECK(::lstat(store->path_for(link_key).c_str(), &st) == 0 && S_ISLNK(st.st_mode));
    CHECK(::lstat(store->path_for(fifo_key).c_str(), &st) == 0 && S_ISFIFO(st.st_mode));
    std::printf("  failed write, links and FIFOs  : PASS\n");
    return 0;
}

int test_read_waits_for_write() {
    TempDir dir;
    std::string err;
    auto store = SnapshotStore::open(dir.path, err);
    CHECK(store != nullptr);
    uint8_t key[32];
    make_key(key, 30u);
    const size_t n = 8u << 20;
    CHECK(write_snapshot(*store, key, n, 1u));
    store->drain();
    // Rewrite under the same key and open at once: the reader must see the new file.
    CHECK(write_snapshot(*store, key, n, 2u));
    std::unique_ptr<SnapshotStore::Reader> r;
    CHECK(store->open_reader(key, kFingerprint, 0u, 1u, r, err) == SPULE_OK);
    std::vector<uint8_t> back(n);
    CHECK(r->read(back.data(), n) && r->finish());
    for (size_t i = 0; i < n; i += 4099u) CHECK(back[i] == static_cast<uint8_t>(i * 7u + 2u));
    std::printf("  read waits for a pending write : PASS\n");
    return 0;
}

int test_open_errors() {
    std::string err;
    CHECK(SnapshotStore::open("", err) == nullptr);
    CHECK(SnapshotStore::open("/proc/spule-no-such-dir/x", err) == nullptr);
    CHECK(!err.empty());
    // The destructor finishes queued writes.
    TempDir dir;
    uint8_t key[32];
    make_key(key, 20u);
    std::string path;
    {
        auto store = SnapshotStore::open(dir.path, err);
        CHECK(store != nullptr);
        path = store->path_for(key);
        CHECK(write_snapshot(*store, key, 2u << 20, 4u));
    }
    CHECK(file_exists(path));
    std::printf("  open errors, flush on close    : PASS\n");
    return 0;
}

}  // namespace

int main() {
    std::printf("test_snapshot_store:\n");
    if (test_crc32c() != 0) return 1;
    if (test_write_and_read() != 0) return 1;
    if (test_damage() != 0) return 1;
    if (test_budget_and_prune() != 0) return 1;
    if (test_prune_drops_pending_writes() != 0) return 1;
    if (test_lock_and_permissions() != 0) return 1;
    if (test_header_fields() != 0) return 1;
    if (test_failed_write_and_odd_names() != 0) return 1;
    if (test_read_waits_for_write() != 0) return 1;
    if (test_open_errors() != 0) return 1;
    std::printf("test_snapshot_store: ALL PASS\n");
    return 0;
}
