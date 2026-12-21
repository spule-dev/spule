// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "dist/rdma_comm.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <thread>
#include <vector>

#if defined(SPULE_HAVE_RDMA) && SPULE_HAVE_RDMA
#include <arpa/inet.h>
#include <fcntl.h>
#include <infiniband/verbs.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include "kernels/comm_ops.hpp"

namespace spule::dist {

#if !defined(SPULE_HAVE_RDMA) || !SPULE_HAVE_RDMA

SpuleStatus make_rdma_comm(
    const RdmaCommConfig& /*cfg*/,
    std::unique_ptr<RdmaComm>& out,
    std::string& err) {
    out.reset();
    err = "RDMA support is disabled in this build (SPULE_HAVE_RDMA=0)";
    return SPULE_ERR_RDMA;
}

#else

namespace {

constexpr uint32_t kHandshakeMagic = 0x53505244u;  // "SPRD"
constexpr uint32_t kHandshakeVersion = 3u;
constexpr uint32_t kHandshakeFlagDoorbell = 1u << 0;
constexpr uint32_t kHandshakeFlagWireBf16 = 1u << 1;
constexpr uint32_t kRingSlots = 4u;
constexpr uint32_t kRingMask = kRingSlots - 1u;
constexpr uint32_t kHostSlots = 4u;
constexpr uint32_t kHostMask = kHostSlots - 1u;
constexpr uint32_t kMaxRails = 2u;
constexpr size_t kSlotBytes = 128u * 1024u;              // 128 KiB per doorbell slot (up to 32K FP32 / 64K BF16)
constexpr size_t kSingleRailChunkBytes = 512u * 1024u;   // 512 KiB x 4 slots x 2 dirs = 4 MiB host staging (1 rail)
constexpr size_t kDualRailChunkBytes = 256u * 1024u;     // 256 KiB/rail x 2 rails = 512 KiB/chunk (2 MiB/rail -> 5 MiB total)
constexpr size_t kDualRailMinBytes = 64u * 1024u;        // Stripe chunks >= 64 KiB across both rails
constexpr uint32_t kRecvDepth = 32u;
constexpr uint32_t kCqDepth = 64u;
constexpr uint8_t kIbPort = 1u;

constexpr size_t kSendRingOffset = 0u;
constexpr size_t kRecvRingOffset = kSendRingOffset + kRingSlots * kSlotBytes;
constexpr size_t kDoorbellOffset = kRecvRingOffset + kRingSlots * kSlotBytes;
constexpr size_t kHostBaseOffset = kDoorbellOffset + 4096u;  // 1028 KiB (4 KiB page-aligned)
// Streamed AllReduce flags share the doorbell page.
constexpr size_t kStreamCtlOffset = kDoorbellOffset + 1024u;
static_assert(sizeof(spule::kernels::RdmaDoorbell) <= 1024u, "doorbell must fit below the stream flags");
static_assert(1024u + sizeof(spule::kernels::RdmaStreamCtl) <= 4096u,
              "stream flags must fit in the doorbell page");
// Single-rail host region: [kHostBaseOffset, kHostBaseOffset + 4 MiB) -> 2 MiB send + 2 MiB recv
constexpr size_t kSingleHostSendOffset = kHostBaseOffset;
constexpr size_t kSingleHostRecvOffset = kSingleHostSendOffset + kHostSlots * kSingleRailChunkBytes;
// Dual-rail disjoint host regions (so MR0 + MR1 pinned bytes == 5 MiB + 4 KiB < 8 MiB RLIMIT_MEMLOCK):
//   MR0 registers [0, kHostBaseOffset + 2 MiB): ring + doorbell + rail0 send(1 MiB) + rail0 recv(1 MiB)
//   MR1 registers [kHostBaseOffset + 2 MiB, kHostBaseOffset + 4 MiB): rail1 send(1 MiB) + rail1 recv(1 MiB)
constexpr size_t kDualRail0SendOffset = kHostBaseOffset;
constexpr size_t kDualRail0RecvOffset = kDualRail0SendOffset + kHostSlots * kDualRailChunkBytes;
constexpr size_t kDualRail1BaseOffset = kDualRail0RecvOffset + kHostSlots * kDualRailChunkBytes;
constexpr size_t kDualRail1SendOffset = kDualRail1BaseOffset;
constexpr size_t kDualRail1RecvOffset = kDualRail1SendOffset + kHostSlots * kDualRailChunkBytes;
constexpr size_t kDualRail1RegBytes = 2u * kHostSlots * kDualRailChunkBytes;
constexpr size_t kTotalUmaBytes = kHostBaseOffset + 2u * kHostSlots * kSingleRailChunkBytes;

struct RdmaHandshake {
    uint32_t magic = 0;
    uint32_t version = 0;
    uint32_t rank = 0;
    uint32_t num_rails = 1;
    uint32_t lid[kMaxRails] = {};
    uint32_t qpn_doorbell = 0;
    uint32_t psn_doorbell = 0;
    uint32_t qpn_host[kMaxRails] = {};
    uint32_t psn_host[kMaxRails] = {};
    uint32_t rkey[kMaxRails] = {};
    uint32_t flags = 0;
    uint32_t reserved = 0;
    uint64_t remote_base_addr = 0;
    uint64_t model_fingerprint = 0;
    uint8_t gid[kMaxRails][16] = {};
};
static_assert(sizeof(RdmaHandshake) == 112u, "RdmaHandshake wire layout must stay 112 bytes");

inline uint64_t now_ns() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

bool env_flag_enabled(const char* name, bool default_val) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return default_val;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 &&
           std::strcmp(v, "FALSE") != 0;
}

bool parse_host_port(const std::string& spec, std::string& host, int& port) {
    if (spec.empty()) return false;
    const size_t colon = spec.rfind(':');
    if (colon == std::string::npos || colon + 1 >= spec.size()) return false;
    host = spec.substr(0, colon);
    if (host.size() >= 2 && host.front() == '[' && host.back() == ']') {
        host = host.substr(1, host.size() - 2);
    }
    char* endp = nullptr;
    const long p = std::strtol(spec.c_str() + colon + 1, &endp, 10);
    if (!endp || *endp != '\0' || p <= 0 || p > 65535) return false;
    port = static_cast<int>(p);
    return true;
}

bool send_all_tcp(int fd, const void* data, size_t bytes) {
    const auto* p = static_cast<const uint8_t*>(data);
    while (bytes > 0) {
        const ssize_t n = ::send(fd, p, bytes, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        p += static_cast<size_t>(n);
        bytes -= static_cast<size_t>(n);
    }
    return true;
}

bool recv_all_tcp(int fd, void* data, size_t bytes) {
    auto* p = static_cast<uint8_t*>(data);
    while (bytes > 0) {
        const ssize_t n = ::recv(fd, p, bytes, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        p += static_cast<size_t>(n);
        bytes -= static_cast<size_t>(n);
    }
    return true;
}

void set_tcp_nodelay(int fd) {
    int one = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

void set_socket_timeouts_ms(int fd, uint32_t timeout_ms) {
    timeval tv{};
    tv.tv_sec = static_cast<time_t>(timeout_ms / 1000u);
    tv.tv_usec = static_cast<suseconds_t>((timeout_ms % 1000u) * 1000u);
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

int tcp_listen_and_accept(const std::string& bind_host, int port, uint32_t timeout_ms, std::string& err) {
    const int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) {
        err = std::string("socket() failed: ") + std::strerror(errno);
        return -1;
    }
    int one = 1;
    (void)::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (bind_host.empty() || bind_host == "0.0.0.0" || bind_host == "*") {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (::inet_pton(AF_INET, bind_host.c_str(), &addr.sin_addr) != 1) {
        ::close(lfd);
        err = "invalid bind IPv4 address: " + bind_host;
        return -1;
    }

    if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        err = std::string("bind(") + bind_host + ":" + std::to_string(port) +
              ") failed: " + std::strerror(errno);
        ::close(lfd);
        return -1;
    }
    if (::listen(lfd, 1) != 0) {
        err = std::string("listen() failed: ") + std::strerror(errno);
        ::close(lfd);
        return -1;
    }

    timeval tv{};
    tv.tv_sec = static_cast<time_t>(timeout_ms / 1000u);
    tv.tv_usec = static_cast<suseconds_t>((timeout_ms % 1000u) * 1000u);
    (void)::setsockopt(lfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    const int cfd = ::accept(lfd, nullptr, nullptr);
    const int saved = errno;
    ::close(lfd);
    if (cfd < 0) {
        err = std::string("accept() failed: ") + std::strerror(saved);
        return -1;
    }
    set_tcp_nodelay(cfd);
    return cfd;
}

int tcp_connect_retry(const std::string& host, int port, uint32_t timeout_ms, std::string& err) {
    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    const std::string port_s = std::to_string(port);
    const int gai = ::getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res);
    if (gai != 0 || !res) {
        err = std::string("getaddrinfo(") + host + ":" + port_s + ") failed: " + gai_strerror(gai);
        return -1;
    }

    const uint64_t deadline = now_ns() + static_cast<uint64_t>(timeout_ms) * 1000000ull;
    int last_err = ECONNREFUSED;
    int fd = -1;
    while (now_ns() < deadline) {
        for (addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
            const int s = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
            if (s < 0) {
                last_err = errno;
                continue;
            }
            const int fl = ::fcntl(s, F_GETFL, 0);
            if (fl >= 0) (void)::fcntl(s, F_SETFL, fl | O_NONBLOCK);
            int crc = ::connect(s, ai->ai_addr, ai->ai_addrlen);
            if (crc != 0 && errno == EINPROGRESS) {
                const uint64_t now = now_ns();
                const int rem_ms = (now < deadline)
                    ? static_cast<int>(std::min<uint64_t>((deadline - now) / 1000000ull, 2000ull))
                    : 0;
                pollfd pfd{};
                pfd.fd = s;
                pfd.events = POLLOUT;
                const int prc = ::poll(&pfd, 1, std::max(1, rem_ms));
                if (prc > 0) {
                    int so_err = 0;
                    socklen_t len = sizeof(so_err);
                    if (::getsockopt(s, SOL_SOCKET, SO_ERROR, &so_err, &len) == 0 && so_err == 0) {
                        crc = 0;
                    } else {
                        errno = (so_err != 0) ? so_err : ECONNREFUSED;
                    }
                } else {
                    errno = (prc == 0) ? ETIMEDOUT : errno;
                }
            }
            if (crc == 0) {
                if (fl >= 0) (void)::fcntl(s, F_SETFL, fl);
                fd = s;
                break;
            }
            last_err = errno;
            ::close(s);
        }
        if (fd >= 0) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    ::freeaddrinfo(res);
    if (fd < 0) {
        err = std::string("connect(") + host + ":" + port_s +
              ") timed out: " + std::strerror(last_err);
        return -1;
    }
    set_tcp_nodelay(fd);
    return fd;
}

bool is_ipv4_mapped_gid(const ibv_gid& g) noexcept {
    for (int i = 0; i < 10; ++i) {
        if (g.raw[i] != 0u) return false;
    }
    return g.raw[10] == 0xFFu && g.raw[11] == 0xFFu &&
           (g.raw[12] | g.raw[13] | g.raw[14] | g.raw[15]) != 0u;
}

bool is_nonzero_gid(const ibv_gid& g) noexcept {
    uint8_t acc = 0u;
    for (int i = 0; i < 16; ++i) acc |= g.raw[i];
    return acc != 0u;
}

bool select_gid_index(ibv_context* ctx, int override_idx, int& out_idx, ibv_gid& out_gid, std::string& err) {
    if (override_idx >= 0) {
        if (ibv_query_gid(ctx, kIbPort, override_idx, &out_gid) != 0 || !is_nonzero_gid(out_gid)) {
            err = "requested RDMA gid_index " + std::to_string(override_idx) + " is invalid or zero";
            return false;
        }
        out_idx = override_idx;
        return true;
    }
    int fallback_idx = -1;
    ibv_gid fallback_gid{};
    for (int idx = 0; idx < 16; ++idx) {
        ibv_gid g{};
        if (ibv_query_gid(ctx, kIbPort, idx, &g) != 0) break;
        if (is_ipv4_mapped_gid(g)) {
            out_idx = idx;
            out_gid = g;
            return true;
        }
        if (fallback_idx < 0 && is_nonzero_gid(g)) {
            fallback_idx = idx;
            fallback_gid = g;
        }
    }
    if (fallback_idx >= 0) {
        out_idx = fallback_idx;
        out_gid = fallback_gid;
        return true;
    }
    err = "no active non-zero GID found on RDMA port 1";
    return false;
}

struct OpenedUsb4Rail {
    ibv_context* ctx = nullptr;
    std::string name;
    ibv_port_attr port_attr{};
};

bool open_active_usb4_devices(
    const std::string& override_dev,
    uint32_t max_rails,
    std::vector<OpenedUsb4Rail>& out_rails,
    std::string& err) {
    out_rails.clear();
    int n_devs = 0;
    ibv_device** list = ibv_get_device_list(&n_devs);
    if (!list || n_devs <= 0) {
        if (list) ibv_free_device_list(list);
        err = "ibv_get_device_list returned no RDMA devices";
        return false;
    }

    struct Candidate {
        std::string name;
        ibv_device* dev;
    };
    std::vector<Candidate> cands;
    for (int i = 0; i < n_devs; ++i) {
        const char* nm = ibv_get_device_name(list[i]);
        if (!nm) continue;
        std::string s(nm);
        if (!override_dev.empty()) {
            if (s == override_dev) cands.push_back({s, list[i]});
        } else if (s.rfind("usb4_rdma", 0) == 0) {
            cands.push_back({s, list[i]});
        }
    }
    auto usb4_suffix_num = [](const std::string& name, uint64_t& num_out) -> bool {
        constexpr const char* kPrefix = "usb4_rdma";
        constexpr size_t kLen = 9u;
        if (name.size() <= kLen || name.compare(0u, kLen, kPrefix) != 0) return false;
        uint64_t val = 0u;
        for (size_t i = kLen; i < name.size(); ++i) {
            if (name[i] < '0' || name[i] > '9') return false;
            val = val * 10u + static_cast<uint64_t>(name[i] - '0');
        }
        num_out = val;
        return true;
    };
    std::sort(cands.begin(), cands.end(), [&](const Candidate& a, const Candidate& b) {
        uint64_t na = 0u, nb = 0u;
        const bool ha = usb4_suffix_num(a.name, na);
        const bool hb = usb4_suffix_num(b.name, nb);
        if (ha && hb && na != nb) return na < nb;
        return a.name < b.name;
    });

    const uint32_t cap = std::max<uint32_t>(1u, std::min<uint32_t>(max_rails, kMaxRails));
    for (const auto& c : cands) {
        if (out_rails.size() >= cap) break;
        ibv_context* ctx = ibv_open_device(c.dev);
        if (!ctx) continue;
        ibv_port_attr pa{};
        if (ibv_query_port(ctx, kIbPort, &pa) == 0 && pa.state == IBV_PORT_ACTIVE) {
            out_rails.push_back({ctx, c.name, pa});
        } else {
            ibv_close_device(ctx);
        }
    }
    ibv_free_device_list(list);

    if (out_rails.empty()) {
        if (!override_dev.empty()) {
            err = "RDMA device '" + override_dev + "' not found or port 1 not ACTIVE";
        } else {
            err = "no ACTIVE usb4_rdma* device found under /sys/class/infiniband";
        }
        return false;
    }
    return true;
}

bool transition_rc_qp(
    ibv_qp* qp,
    int gid_index,
    uint32_t local_psn,
    uint32_t remote_qpn,
    uint32_t remote_psn,
    uint16_t remote_lid,
    const uint8_t remote_gid[16],
    std::string& err) {
    ibv_qp_attr attr{};
    attr.qp_state = IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = kIbPort;
    attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
    if (ibv_modify_qp(
            qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
        err = std::string("ibv_modify_qp(INIT) failed: ") + std::strerror(errno);
        return false;
    }

    std::memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = IBV_MTU_4096;
    attr.dest_qp_num = remote_qpn;
    attr.rq_psn = remote_psn;
    attr.max_dest_rd_atomic = 1;
    attr.min_rnr_timer = 12;
    attr.ah_attr.is_global = 1;
    std::memcpy(&attr.ah_attr.grh.dgid, remote_gid, 16);
    attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(gid_index);
    attr.ah_attr.grh.hop_limit = 1;
    attr.ah_attr.dlid = remote_lid;
    attr.ah_attr.port_num = kIbPort;
    if (ibv_modify_qp(
            qp,
            &attr,
            IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
        err = std::string("ibv_modify_qp(RTR) failed: ") + std::strerror(errno);
        return false;
    }

    std::memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTS;
    attr.timeout = 14;
    attr.retry_cnt = 7;
    attr.rnr_retry = 7;
    attr.sq_psn = local_psn;
    attr.max_rd_atomic = 1;
    if (ibv_modify_qp(
            qp,
            &attr,
            IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
        err = std::string("ibv_modify_qp(RTS) failed: ") + std::strerror(errno);
        return false;
    }
    return true;
}

bool post_empty_recv(ibv_qp* qp, uint64_t wr_id) {
    ibv_recv_wr wr{};
    ibv_recv_wr* bad = nullptr;
    wr.wr_id = wr_id;
    return ibv_post_recv(qp, &wr, &bad) == 0;
}

class DonnerkeuleRdmaComm final : public RdmaComm {
public:
    DonnerkeuleRdmaComm() = default;
    ~DonnerkeuleRdmaComm() override { shutdown(); }

    DonnerkeuleRdmaComm(const DonnerkeuleRdmaComm&) = delete;
    DonnerkeuleRdmaComm& operator=(const DonnerkeuleRdmaComm&) = delete;

    SpuleStatus init(const RdmaCommConfig& cfg, std::string& err) {
        if (cfg.world_size != 2u || cfg.rank >= 2u || cfg.peer.empty()) {
            err = "RdmaComm requires world_size=2, rank in {0,1}, and non-empty peer";
            return SPULE_ERR_INVALID_ARG;
        }
        rank_ = cfg.rank;
        timeout_ms_ = cfg.timeout_ms ? cfg.timeout_ms : 10000u;
        if (const char* tv = std::getenv("SPULE_RDMA_TIMEOUT_MS"); tv && tv[0]) {
            const long ms = std::strtol(tv, nullptr, 10);
            if (ms > 0) timeout_ms_ = static_cast<uint32_t>(ms);
        }
        wire_bf16_ = cfg.wire_bf16 && !env_flag_enabled("SPULE_RDMA_FP32", false);
        use_doorbell_ = !cfg.force_host_sync && !env_flag_enabled("SPULE_RDMA_HOST_SYNC", false);
        use_stream_ = env_flag_enabled("SPULE_RDMA_STREAM", true);
        doorbell_send_wait_ = env_flag_enabled("SPULE_RDMA_SEND_WAIT", false);

        std::string dev_override = cfg.device_override;
        if (dev_override.empty()) {
            if (const char* dv = std::getenv("SPULE_RDMA_DEV"); dv && dv[0]) {
                dev_override = dv;
            }
        }
        int gid_override = cfg.gid_index_override;
        if (gid_override < 0) {
            if (const char* gv = std::getenv("SPULE_RDMA_GID_INDEX"); gv && gv[0]) {
                gid_override = std::atoi(gv);
            }
        }

        // 1. Open active usb4_rdma* device(s) and pick RoCEv2 GIDs (honoring cfg.rails / SPULE_RDMA_RAILS).
        if (cfg.rails > kMaxRails) {
            err = "invalid rdma_rails=" + std::to_string(cfg.rails) +
                  " (expected 0=auto, 1, or " + std::to_string(kMaxRails) + ")";
            return SPULE_ERR_INVALID_ARG;
        }
        uint32_t req_rails = cfg.rails;
        if (req_rails == 0u) {
            if (const char* rv = std::getenv("SPULE_RDMA_RAILS"); rv && rv[0]) {
                errno = 0;
                char* end = nullptr;
                const long n = std::strtol(rv, &end, 10);
                if (errno != 0 || end == rv || *end != '\0' || n < 0 ||
                    n > static_cast<long>(kMaxRails)) {
                    err = std::string("invalid SPULE_RDMA_RAILS='") + rv +
                          "' (expected 0, 1, or " + std::to_string(kMaxRails) + ")";
                    return SPULE_ERR_INVALID_ARG;
                }
                req_rails = static_cast<uint32_t>(n);
            }
        }
        const uint32_t max_open =
            !dev_override.empty() ? 1u : (req_rails == 0u ? kMaxRails : req_rails);
        std::vector<OpenedUsb4Rail> opened;
        if (!open_active_usb4_devices(dev_override, max_open, opened, err)) {
            return SPULE_ERR_RDMA;
        }
        if (req_rails >= 2u && opened.size() < 2u) {
            for (auto& r : opened) ibv_close_device(r.ctx);
            err = "requested " + std::to_string(req_rails) +
                  " RDMA rails but only " + std::to_string(opened.size()) + " active usb4_rdma* HCA(s) found";
            return SPULE_ERR_RDMA;
        }
        num_rails_ = static_cast<uint32_t>(opened.size());
        ibv_port_attr port_attr[kMaxRails]{};
        ibv_gid local_gid[kMaxRails]{};
        // Transfer ownership of every opened ibv_context to ctx_[] before any fallible call.
        for (uint32_t r = 0u; r < num_rails_; ++r) {
            ctx_[r] = opened[r].ctx;
            port_attr[r] = opened[r].port_attr;
        }
        for (uint32_t r = 0u; r < num_rails_; ++r) {
            if (!select_gid_index(ctx_[r], gid_override, gid_index_[r], local_gid[r], err)) {
                shutdown();
                return SPULE_ERR_RDMA;
            }
            if (r > 0u) dev_name_ += "+";
            dev_name_ += opened[r].name;
        }

        // 2. Allocate coherent pinned UMA staging memory (host + GPU mapped) and register disjoint MRs
        // so aggregate RLIMIT_MEMLOCK pinned bytes stay <= 5 MiB + 4 KiB even with 2 rails.
        const unsigned int hip_flags = hipHostMallocMapped | hipHostMallocCoherent;
        hipError_t hrc = hipHostMalloc(&uma_host_, kTotalUmaBytes, hip_flags);
        if (hrc != hipSuccess) {
            err = std::string("hipHostMalloc(coherent UMA RDMA staging) failed: ") +
                  hipGetErrorString(hrc);
            shutdown();
            return SPULE_ERR_OUT_OF_MEMORY;
        }
        hrc = hipHostGetDevicePointer(&uma_dev_, uma_host_, 0);
        if (hrc != hipSuccess) {
            err = std::string("hipHostGetDevicePointer failed: ") + hipGetErrorString(hrc);
            shutdown();
            return SPULE_ERR_HIP;
        }
        std::memset(uma_host_, 0, kTotalUmaBytes);
        doorbell_host_ = reinterpret_cast<kernels::RdmaDoorbell*>(
            static_cast<uint8_t*>(uma_host_) + kDoorbellOffset);
        doorbell_dev_ = reinterpret_cast<kernels::RdmaDoorbell*>(
            static_cast<uint8_t*>(uma_dev_) + kDoorbellOffset);
        stream_ctl_host_ = new (static_cast<uint8_t*>(uma_host_) + kStreamCtlOffset)
            kernels::RdmaStreamCtl{};
        stream_ctl_dev_ = reinterpret_cast<kernels::RdmaStreamCtl*>(
            static_cast<uint8_t*>(uma_dev_) + kStreamCtlOffset);
        if (hipEventCreateWithFlags(&ev_stream_order_, hipEventDisableTiming) != hipSuccess) {
            err = "hipEventCreateWithFlags failed for RDMA stream ordering";
            shutdown();
            return SPULE_ERR_HIP;
        }

        for (uint32_t s = 0u; s < kHostSlots; ++s) {
            if (hipEventCreateWithFlags(&ev_pack_[s], hipEventDisableTiming) != hipSuccess ||
                hipEventCreateWithFlags(&ev_unpack_[s], hipEventDisableTiming) != hipSuccess) {
                err = "hipEventCreateWithFlags failed for RDMA ping-pong staging";
                shutdown();
                return SPULE_ERR_HIP;
            }
            unpack_pending_[s] = false;
        }
        if (hipEventCreateWithFlags(&ev_doorbell_order_, hipEventDisableTiming) != hipSuccess) {
            err = "hipEventCreateWithFlags failed for RDMA doorbell ordering";
            shutdown();
            return SPULE_ERR_HIP;
        }

        auto make_qp = [](ibv_pd* pd, ibv_cq* cq) -> ibv_qp* {
            ibv_qp_init_attr init_attr{};
            init_attr.send_cq = cq;
            init_attr.recv_cq = cq;
            init_attr.qp_type = IBV_QPT_RC;
            init_attr.cap.max_send_wr = 32;
            init_attr.cap.max_recv_wr = kRecvDepth;
            init_attr.cap.max_send_sge = 1;
            init_attr.cap.max_recv_sge = 1;
            return ibv_create_qp(pd, &init_attr);
        };

        for (uint32_t r = 0u; r < num_rails_; ++r) {
            pd_[r] = ibv_alloc_pd(ctx_[r]);
            cq_host_[r] = ibv_create_cq(ctx_[r], static_cast<int>(kCqDepth), nullptr, nullptr, 0);
            if (r == 0u) {
                cq_doorbell_ = ibv_create_cq(ctx_[0], static_cast<int>(kCqDepth), nullptr, nullptr, 0);
            }
            if (!pd_[r] || !cq_host_[r] || (r == 0u && !cq_doorbell_)) {
                err = "ibv_alloc_pd / ibv_create_cq failed";
                shutdown();
                return SPULE_ERR_RDMA;
            }
            uint8_t* reg_base = (r == 0u)
                ? static_cast<uint8_t*>(uma_host_)
                : (static_cast<uint8_t*>(uma_host_) + kDualRail1BaseOffset);
            const size_t reg_len = (num_rails_ == 1u)
                ? kTotalUmaBytes
                : ((r == 0u) ? kDualRail1BaseOffset : kDualRail1RegBytes);
            mr_[r] = ibv_reg_mr_iova2(
                pd_[r],
                reg_base,
                reg_len,
                reinterpret_cast<uintptr_t>(reg_base),
                IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);
            if (!mr_[r]) {
                err = std::string("ibv_reg_mr_iova2(coherent UMA rail ") + std::to_string(r) +
                      ") failed: " + std::strerror(errno);
                shutdown();
                return SPULE_ERR_RDMA;
            }
            qp_host_[r] = make_qp(pd_[r], cq_host_[r]);
            if (r == 0u) {
                qp_doorbell_ = make_qp(pd_[0], cq_doorbell_);
            }
            if (!qp_host_[r] || (r == 0u && !qp_doorbell_)) {
                err = "ibv_create_qp failed";
                shutdown();
                return SPULE_ERR_RDMA;
            }
        }

        // 3. TCP bootstrap connection (rank 1 listens, rank 0 connects with retry).
        std::string host;
        int port = 0;
        if (!parse_host_port(cfg.peer, host, port)) {
            err = "invalid rdma_peer format (expected host:port or :port): " + cfg.peer;
            shutdown();
            return SPULE_ERR_INVALID_ARG;
        }
        if (rank_ == 1u) {
            tcp_fd_ = tcp_listen_and_accept(host, port, 30000u, err);
        } else {
            tcp_fd_ = tcp_connect_retry(host, port, 30000u, err);
        }
        if (tcp_fd_ < 0) {
            shutdown();
            return SPULE_ERR_RDMA;
        }

        // Bound handshake send/recv so a wedged peer never stalls bootstrap indefinitely.
        set_socket_timeouts_ms(tcp_fd_, 15000u);

        // 4. Exchange QP / MR / GID metadata over TCP.
        const uint32_t seed_psn = static_cast<uint32_t>(now_ns() & 0xFFFFFFu);
        RdmaHandshake local{};
        local.magic = kHandshakeMagic;
        local.version = kHandshakeVersion;
        local.rank = rank_;
        local.num_rails = num_rails_;
        local.qpn_doorbell = qp_doorbell_->qp_num;
        local.psn_doorbell = seed_psn;
        for (uint32_t r = 0u; r < num_rails_; ++r) {
            local.lid[r] = port_attr[r].lid;
            local.qpn_host[r] = qp_host_[r]->qp_num;
            local.psn_host[r] = (seed_psn + 0x101u * (r + 1u)) & 0xFFFFFFu;
            local.rkey[r] = mr_[r]->rkey;
            std::memcpy(local.gid[r], &local_gid[r], 16);
        }
        local.flags = (use_doorbell_ ? kHandshakeFlagDoorbell : 0u) |
                      (wire_bf16_ ? kHandshakeFlagWireBf16 : 0u);
        local.remote_base_addr = reinterpret_cast<uintptr_t>(uma_host_);
        local.model_fingerprint = cfg.model_fingerprint;

        RdmaHandshake remote{};
        bool xchg_ok = false;
        if (rank_ == 0u) {
            xchg_ok = send_all_tcp(tcp_fd_, &local, sizeof(local)) &&
                      recv_all_tcp(tcp_fd_, &remote, sizeof(remote));
        } else {
            xchg_ok = recv_all_tcp(tcp_fd_, &remote, sizeof(remote)) &&
                      send_all_tcp(tcp_fd_, &local, sizeof(local));
        }
        if (!xchg_ok) {
            err = "TCP RDMA handshake exchange failed";
            shutdown();
            return SPULE_ERR_RDMA;
        }
        if (remote.magic != kHandshakeMagic || remote.version != kHandshakeVersion) {
            err = "RDMA handshake magic/version mismatch";
            shutdown();
            return SPULE_ERR_RDMA;
        }
        if (remote.rank == rank_ || remote.rank >= 2u) {
            err = "RDMA handshake rank conflict with peer";
            shutdown();
            return SPULE_ERR_RDMA;
        }
        if (remote.num_rails != local.num_rails || remote.num_rails == 0u || remote.num_rails > kMaxRails) {
            err = "RDMA handshake rail count mismatch (local=" + std::to_string(local.num_rails) +
                  ", remote=" + std::to_string(remote.num_rails) +
                  "; pass matching --rdma-rails or SPULE_RDMA_RAILS on both nodes)";
            shutdown();
            return SPULE_ERR_RDMA;
        }
        if (remote.flags != local.flags) {
            err = "RDMA handshake transport mode mismatch between ranks (local flags=" +
                  std::to_string(local.flags) + ", remote flags=" + std::to_string(remote.flags) +
                  "; ensure SPULE_RDMA_HOST_SYNC and SPULE_RDMA_FP32 match on both nodes)";
            shutdown();
            return SPULE_ERR_RDMA;
        }
        if (cfg.model_fingerprint != 0 && remote.model_fingerprint != 0 &&
            remote.model_fingerprint != cfg.model_fingerprint) {
            err = "RDMA handshake model/runtime fingerprint mismatch between rank 0 and rank 1 "
                  "(different spule builds, model, quant, engine flags or SPULE_* settings)";
            shutdown();
            return SPULE_ERR_RDMA;
        }
        if (remote.remote_base_addr == 0u ||
            remote.remote_base_addr > UINT64_MAX - static_cast<uint64_t>(kTotalUmaBytes)) {
            err = "RDMA handshake invalid remote_base_addr";
            shutdown();
            return SPULE_ERR_RDMA;
        }
        if (remote.qpn_doorbell == 0u) {
            err = "RDMA handshake invalid zero remote doorbell QPN";
            shutdown();
            return SPULE_ERR_RDMA;
        }
        for (uint32_t r = 0u; r < num_rails_; ++r) {
            if (remote.qpn_host[r] == 0u) {
                err = "RDMA handshake invalid zero remote host QPN on rail " + std::to_string(r);
                shutdown();
                return SPULE_ERR_RDMA;
            }
            ibv_gid rg{};
            std::memcpy(rg.raw, remote.gid[r], 16);
            if (!is_nonzero_gid(rg)) {
                err = "RDMA handshake zero remote GID on rail " + std::to_string(r);
                shutdown();
                return SPULE_ERR_RDMA;
            }
            if (std::memcmp(local_gid[r].raw, rg.raw, 16) == 0) {
                err = "RDMA handshake identical local and remote GID on rail " + std::to_string(r);
                shutdown();
                return SPULE_ERR_RDMA;
            }
            if (is_ipv4_mapped_gid(local_gid[r]) && is_ipv4_mapped_gid(rg)) {
                if (local_gid[r].raw[12] != rg.raw[12] || local_gid[r].raw[13] != rg.raw[13] ||
                    local_gid[r].raw[14] != rg.raw[14]) {
                    err = "RDMA handshake IPv4 /24 subnet mismatch on rail " + std::to_string(r) +
                          " (crossed USB4 cables or mismatched rail ordering)";
                    shutdown();
                    return SPULE_ERR_RDMA;
                }
            }
        }

        for (uint32_t r = 0u; r < num_rails_; ++r) {
            remote_rkey_[r] = remote.rkey[r];
        }
        remote_base_addr_ = remote.remote_base_addr;

        // 5. Transition all QPs INIT -> RTR -> RTS and pre-post recv WQEs BEFORE peer sends.
        if (!transition_rc_qp(
                qp_doorbell_,
                gid_index_[0],
                local.psn_doorbell,
                remote.qpn_doorbell,
                remote.psn_doorbell,
                static_cast<uint16_t>(remote.lid[0]),
                remote.gid[0],
                err)) {
            shutdown();
            return SPULE_ERR_RDMA;
        }
        for (uint32_t r = 0u; r < num_rails_; ++r) {
            if (!transition_rc_qp(
                    qp_host_[r],
                    gid_index_[r],
                    local.psn_host[r],
                    remote.qpn_host[r],
                    remote.psn_host[r],
                    static_cast<uint16_t>(remote.lid[r]),
                    remote.gid[r],
                    err)) {
                shutdown();
                return SPULE_ERR_RDMA;
            }
        }

        for (uint32_t i = 0; i < kRecvDepth; ++i) {
            if (!post_empty_recv(qp_doorbell_, i)) {
                err = "initial doorbell ibv_post_recv failed";
                shutdown();
                return SPULE_ERR_RDMA;
            }
            for (uint32_t r = 0u; r < num_rails_; ++r) {
                if (!post_empty_recv(qp_host_[r], i)) {
                    err = "initial host ibv_post_recv failed";
                    shutdown();
                    return SPULE_ERR_RDMA;
                }
            }
        }

        // Synchronize READY byte over TCP so both sides have RTS QPs and recv WQEs posted.
        uint8_t ready_tx = 0xA5u;
        uint8_t ready_rx = 0u;
        const bool ready_ok = (rank_ == 0u)
            ? (send_all_tcp(tcp_fd_, &ready_tx, 1) && recv_all_tcp(tcp_fd_, &ready_rx, 1))
            : (recv_all_tcp(tcp_fd_, &ready_rx, 1) && send_all_tcp(tcp_fd_, &ready_tx, 1));
        if (!ready_ok || ready_rx != 0xA5u) {
            err = "RDMA post-RTS TCP readiness sync failed";
            shutdown();
            return SPULE_ERR_RDMA;
        }
        // Clear bootstrap socket timeouts so control layer configures its own timeouts.
        set_socket_timeouts_ms(tcp_fd_, 0u);

        // 6. Start CPU doorbell proxy thread when GPU-doorbell mode is enabled.
        if (use_doorbell_) {
            proxy_thread_ = std::thread([this]() { proxy_loop(); });
        }

        return SPULE_OK;
    }

    uint32_t rank() const noexcept override { return rank_; }
    uint32_t world_size() const noexcept override { return 2u; }
    const char* backend_name() const noexcept override {
        return use_doorbell_ ? "donnerkeule-doorbell" : "donnerkeule-hostsync";
    }
    bool supports_graph_capture() const noexcept override { return use_doorbell_; }
    size_t graph_max_bytes() const noexcept override { return use_doorbell_ ? kSlotBytes : 0u; }
    bool wire_bf16() const noexcept override { return wire_bf16_; }
    const std::string& device_name() const noexcept override { return dev_name_; }
    int gid_index() const noexcept override { return gid_index_[0]; }
    bool doorbell_enabled() const noexcept override { return use_doorbell_; }
    uint32_t timeout_ms() const noexcept override { return timeout_ms_; }
    int control_fd() const noexcept override { return tcp_fd_; }

    SpuleStatus all_reduce_bf16(void* buf, size_t n_elems, void* stream) override {
        if (n_elems == 0) return SPULE_OK;
        if (buf == nullptr) return SPULE_ERR_INVALID_ARG;
        if (failed_.load(std::memory_order_acquire)) return SPULE_ERR_RDMA;
        // Raw BF16 buffer path (host-sync): copy D2H into rail-0 staging, exchange, accumulate on host, H2D.
        auto* hip_s = static_cast<hipStream_t>(stream);
        if (hipStreamSynchronize(hip_s) != hipSuccess) return SPULE_ERR_HIP;
        auto* dev_ptr = static_cast<uint16_t*>(buf);
        size_t done = 0;
        const size_t chunk_elems = rail0_chunk_bytes() / sizeof(uint16_t);
        while (done < n_elems) {
            const size_t cur = std::min(chunk_elems, n_elems - done);
            const size_t bytes = cur * sizeof(uint16_t);
            const uint32_t slot = next_host_slot();
            if (const SpuleStatus dst = drain_stream(); dst != SPULE_OK) {
                abort_doorbell();
                return dst;
            }
            if (!drain_host_slot(slot)) {
                abort_doorbell();
                return SPULE_ERR_HIP;
            }
            auto* send_p = reinterpret_cast<uint16_t*>(rail_send_ptr(0u, slot));
            auto* recv_p = reinterpret_cast<uint16_t*>(rail_recv_ptr(0u, slot));
            if (hipMemcpy(send_p, dev_ptr + done, bytes, hipMemcpyDeviceToHost) != hipSuccess) {
                abort_doorbell();
                return SPULE_ERR_HIP;
            }
            const SpuleStatus st = exchange_host_qp_striped(slot, bytes, 0u);
            if (st != SPULE_OK) return st;
            for (size_t i = 0; i < cur; ++i) {
                uint32_t ua = static_cast<uint32_t>(send_p[i]) << 16;
                uint32_t ub = static_cast<uint32_t>(recv_p[i]) << 16;
                float fa = 0.0f, fb = 0.0f;
                std::memcpy(&fa, &ua, 4);
                std::memcpy(&fb, &ub, 4);
                float sum = fa + fb;
                uint32_t us = 0;
                std::memcpy(&us, &sum, 4);
                if ((us & 0x7F800000u) == 0x7F800000u) {
                    if ((us & 0x007FFFFFu) != 0u) us |= 0x00400000u;
                } else {
                    us += 0x00007FFFu + ((us >> 16) & 1u);
                }
                send_p[i] = static_cast<uint16_t>(us >> 16);
            }
            if (hipMemcpy(dev_ptr + done, send_p, bytes, hipMemcpyHostToDevice) != hipSuccess) {
                abort_doorbell();
                return SPULE_ERR_HIP;
            }
            done += cur;
        }
        return SPULE_OK;
    }

    SpuleStatus all_reduce_fp32(float* buf, size_t n_elems, void* stream) override {
        return all_reduce_f32_pair(buf, n_elems, nullptr, 0, false, stream);
    }

    SpuleStatus all_reduce_f32_pair(
        float* buf_a,
        size_t n_a,
        float* buf_b,
        size_t n_b,
        bool use_bf16_wire,
        void* stream) override {
        if (n_a > SIZE_MAX - n_b) return SPULE_ERR_INVALID_ARG;
        const size_t total = n_a + n_b;
        if (total == 0u) return SPULE_OK;
        if ((n_a > 0u && buf_a == nullptr) || (n_b > 0u && buf_b == nullptr)) {
            return SPULE_ERR_INVALID_ARG;
        }
        if (failed_.load(std::memory_order_acquire)) {
            return SPULE_ERR_RDMA;
        }

        auto* hip_s = static_cast<hipStream_t>(stream);
        const size_t elem_bytes = use_bf16_wire ? sizeof(uint16_t) : sizeof(float);
        if (total > SIZE_MAX / elem_bytes) return SPULE_ERR_INVALID_ARG;
        const size_t total_bytes = total * elem_bytes;

        hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
        const bool capturing =
            (hipStreamIsCapturing(hip_s, &cap_status) == hipSuccess &&
             cap_status != hipStreamCaptureStatusNone);

        // Fast path (HIP-Graph-capturable): single-block coherent UMA GPU doorbell.
        if (use_doorbell_ && total_bytes <= kSlotBytes) {
            if (!capturing && ev_doorbell_order_ && last_doorbell_stream_ != nullptr &&
                last_doorbell_stream_ != hip_s) {
                if (hipStreamWaitEvent(hip_s, ev_doorbell_order_, 0) != hipSuccess) {
                    abort_doorbell();
                    return SPULE_ERR_HIP;
                }
            }
            const bool ok = kernels::launch_rdma_allreduce_doorbell(
                buf_a,
                n_a,
                buf_b,
                n_b,
                static_cast<uint8_t*>(uma_dev_) + kSendRingOffset,
                static_cast<const uint8_t*>(uma_dev_) + kRecvRingOffset,
                kSlotBytes,
                kRingMask,
                doorbell_dev_,
                use_bf16_wire,
                hip_s);
            if (!ok) {
                abort_doorbell();
                return SPULE_ERR_HIP;
            }
            if (!capturing && ev_doorbell_order_) {
                if (hipEventRecord(ev_doorbell_order_, hip_s) != hipSuccess) {
                    abort_doorbell();
                    return SPULE_ERR_HIP;
                }
                last_doorbell_stream_ = hip_s;
            }
            return SPULE_OK;
        }

        // Refuse non-capturable host-sync fallback while a HIP graph capture is active.
        if (capturing) {
            return SPULE_ERR_INVALID_ARG;
        }
        if (use_stream_ && total <= 0xFFFFFFFFu) {
            return all_reduce_stream(buf_a, n_a, buf_b, n_b, use_bf16_wire, hip_s);
        }
        if (const SpuleStatus dst = drain_stream(); dst != SPULE_OK) {
            abort_doorbell();
            return dst;
        }

        // 4-slot, depth-2 in-flight pipelined, optionally 2-rail striped large-buffer AllReduce.
        // Invariant: before posting exchange seq (slot = seq & 3), we drain (slot + 2) & 3 so
        // peer (with <= 2 in-flight ops) cannot post seq + 2 into recv[(slot+2)&3] while our
        // GPU unpack_add on that slot is still running.
        const size_t max_chunk_bytes =
            (num_rails_ == 2u) ? (2u * kDualRailChunkBytes) : kSingleRailChunkBytes;
        const size_t max_chunk_elems = max_chunk_bytes / elem_bytes;
        const size_t rail0_max_elems = rail0_chunk_bytes() / elem_bytes;

        auto slice_pair = [&](size_t off, size_t len,
                              float*& ca, size_t& cna, float*& cb, size_t& cnb) {
            ca = nullptr;
            cna = 0u;
            cb = nullptr;
            cnb = 0u;
            if (len == 0u) return;
            if (off < n_a) {
                ca = buf_a + off;
                cna = std::min(len, n_a - off);
                if (cna < len && n_b > 0u) {
                    cb = buf_b;
                    cnb = std::min(len - cna, n_b);
                }
            } else {
                cb = buf_b + (off - n_a);
                cnb = std::min(len, total - off);
            }
        };

        auto split_rails = [&](size_t chunk_elems, size_t& n0, size_t& n1) {
            const size_t chunk_bytes = chunk_elems * elem_bytes;
            if (num_rails_ == 2u && chunk_bytes >= kDualRailMinBytes) {
                n0 = ((chunk_elems / 2u) + 3u) & ~size_t(3u);
                if (n0 > rail0_max_elems) n0 = rail0_max_elems;
                if (n0 > chunk_elems) n0 = chunk_elems;
                n1 = chunk_elems - n0;
            } else {
                n0 = std::min(chunk_elems, rail0_max_elems);
                n1 = chunk_elems - n0;
            }
        };

        auto enqueue_pack = [&](size_t off, size_t chunk_elems, uint32_t slot) -> bool {
            size_t n0 = 0u, n1 = 0u;
            split_rails(chunk_elems, n0, n1);
            float* ca = nullptr;
            float* cb = nullptr;
            size_t cna = 0u, cnb = 0u;
            slice_pair(off, n0, ca, cna, cb, cnb);
            if (!kernels::launch_rdma_pack_pair(
                    ca, cna, cb, cnb, rail_send_dev_ptr(0u, slot), use_bf16_wire, hip_s)) {
                return false;
            }
            if (n1 > 0u) {
                slice_pair(off + n0, n1, ca, cna, cb, cnb);
                if (!kernels::launch_rdma_pack_pair(
                        ca, cna, cb, cnb, rail_send_dev_ptr(1u, slot), use_bf16_wire, hip_s)) {
                    return false;
                }
            }
            return hipEventRecord(ev_pack_[slot], hip_s) == hipSuccess;
        };

        auto enqueue_unpack = [&](size_t off, size_t chunk_elems, uint32_t slot) -> bool {
            size_t n0 = 0u, n1 = 0u;
            split_rails(chunk_elems, n0, n1);
            float* ca = nullptr;
            float* cb = nullptr;
            size_t cna = 0u, cnb = 0u;
            slice_pair(off, n0, ca, cna, cb, cnb);
            if (!kernels::launch_rdma_unpack_add_pair(
                    ca, cna, cb, cnb, rail_recv_dev_ptr(0u, slot), use_bf16_wire, hip_s)) {
                return false;
            }
            if (n1 > 0u) {
                slice_pair(off + n0, n1, ca, cna, cb, cnb);
                if (!kernels::launch_rdma_unpack_add_pair(
                        ca, cna, cb, cnb, rail_recv_dev_ptr(1u, slot), use_bf16_wire, hip_s)) {
                    return false;
                }
            }
            if (hipEventRecord(ev_unpack_[slot], hip_s) != hipSuccess) return false;
            unpack_pending_[slot] = true;
            return true;
        };

        constexpr size_t kMaxInFlight = 2u;
        struct InFlight {
            uint32_t slot;
            uint64_t seq0;
            uint64_t seq1;
            bool use_r1;
            size_t off;
            size_t chunk;
        };
        InFlight ring[kMaxInFlight]{};
        size_t q_head = 0u;
        size_t q_tail = 0u;

        const uint64_t base_seq = host_seq_[0];
        const size_t n_chunks = (total + max_chunk_elems - 1u) / max_chunk_elems;
        size_t call_bytes = 0u;
        const uint64_t t_call0 = now_ns();
        uint64_t first_ns = 0u;
        uint64_t gpu_ns = 0u;
        uint64_t net_ns = 0u;

        // Prime first up to 2 chunks' GPU packs (slots are guaranteed free by prior drain).
        for (size_t pi = 0u; pi < std::min<size_t>(kMaxInFlight, n_chunks); ++pi) {
            const size_t poff = pi * max_chunk_elems;
            const size_t pchunk = std::min(max_chunk_elems, total - poff);
            const uint32_t pslot = static_cast<uint32_t>((base_seq + pi + 1ull) & kHostMask);
            if (!enqueue_pack(poff, pchunk, pslot)) {
                abort_doorbell();
                return SPULE_ERR_HIP;
            }
        }

        for (size_t ci = 0u; ci < n_chunks; ++ci) {
            const size_t off = ci * max_chunk_elems;
            const size_t chunk = std::min(max_chunk_elems, total - off);
            const uint32_t slot = static_cast<uint32_t>((base_seq + ci + 1ull) & kHostMask);

            const uint64_t t_sync0 = now_ns();
            if (hipEventSynchronize(ev_pack_[slot]) != hipSuccess) {
                abort_doorbell();
                return SPULE_ERR_HIP;
            }
            const uint64_t t_sync1 = now_ns();
            (ci == 0u ? first_ns : gpu_ns) += t_sync1 - t_sync0;

            size_t n0 = 0u, n1 = 0u;
            split_rails(chunk, n0, n1);
            const size_t bytes0 = n0 * elem_bytes;
            const size_t bytes1 = n1 * elem_bytes;
            uint64_t seq0 = 0u, seq1 = 0u;
            bool use_r1 = false;
            // The post drains older slots' GPU unpacks first.
            const SpuleStatus pst = post_host_qp_striped(slot, bytes0, bytes1, seq0, seq1, use_r1);
            if (pst != SPULE_OK) return pst;
            gpu_ns += now_ns() - t_sync1;
            call_bytes += bytes0 + bytes1;
            ring[q_tail++ & (kMaxInFlight - 1u)] = {slot, seq0, seq1, use_r1, off, chunk};

            if (q_tail - q_head == kMaxInFlight) {
                const InFlight cur = ring[q_head++ & (kMaxInFlight - 1u)];
                const uint64_t t_net0 = now_ns();
                const SpuleStatus wst = wait_host_qp_striped(cur.seq0, cur.seq1, cur.use_r1);
                if (wst != SPULE_OK) return wst;
                net_ns += now_ns() - t_net0;
                if (!enqueue_unpack(cur.off, cur.chunk, cur.slot)) {
                    abort_doorbell();
                    return SPULE_ERR_HIP;
                }
                const size_t next_pack_ci = ci + 1u;
                if (next_pack_ci < n_chunks && next_pack_ci >= kMaxInFlight) {
                    const size_t poff = next_pack_ci * max_chunk_elems;
                    const size_t pchunk = std::min(max_chunk_elems, total - poff);
                    const uint32_t pslot =
                        static_cast<uint32_t>((base_seq + next_pack_ci + 1ull) & kHostMask);
                    if (!enqueue_pack(poff, pchunk, pslot)) {
                        abort_doorbell();
                        return SPULE_ERR_HIP;
                    }
                }
            }
        }
        while (q_head < q_tail) {
            const InFlight cur = ring[q_head++ & (kMaxInFlight - 1u)];
            const uint64_t t_net0 = now_ns();
            const SpuleStatus wst = wait_host_qp_striped(cur.seq0, cur.seq1, cur.use_r1);
            if (wst != SPULE_OK) return wst;
            net_ns += now_ns() - t_net0;
            if (!enqueue_unpack(cur.off, cur.chunk, cur.slot)) {
                abort_doorbell();
                return SPULE_ERR_HIP;
            }
        }
        const uint64_t t_call1 = now_ns();
        stat_ar_calls_.fetch_add(1u, std::memory_order_relaxed);
        stat_ar_bytes_.fetch_add(call_bytes, std::memory_order_relaxed);
        stat_ar_wait_ns_.fetch_add(t_call1 - t_call0, std::memory_order_relaxed);
        stat_ar_first_ns_.fetch_add(first_ns, std::memory_order_relaxed);
        stat_ar_gpu_ns_.fetch_add(gpu_ns, std::memory_order_relaxed);
        stat_ar_net_ns_.fetch_add(net_ns, std::memory_order_relaxed);
        return SPULE_OK;
    }

    SpuleStatus all_gather(
        const void* send_buf,
        void* recv_buf,
        size_t bytes_per_rank,
        void* stream) override {
        if (bytes_per_rank == 0u) return SPULE_OK;
        if (!send_buf || !recv_buf) return SPULE_ERR_INVALID_ARG;
        if (failed_.load(std::memory_order_acquire)) return SPULE_ERR_RDMA;
        auto* hip_s = static_cast<hipStream_t>(stream);
        if (hipStreamSynchronize(hip_s) != hipSuccess) return SPULE_ERR_HIP;
        std::vector<uint8_t> h_send(bytes_per_rank);
        std::vector<uint8_t> h_recv(bytes_per_rank * 2u);
        if (hipMemcpy(h_send.data(), send_buf, bytes_per_rank, hipMemcpyDeviceToHost) != hipSuccess) {
            return SPULE_ERR_HIP;
        }
        const SpuleStatus st = all_gather_host(h_send.data(), h_recv.data(), bytes_per_rank);
        if (st != SPULE_OK) return st;
        if (hipMemcpy(recv_buf, h_recv.data(), bytes_per_rank * 2u, hipMemcpyHostToDevice) !=
            hipSuccess) {
            return SPULE_ERR_HIP;
        }
        return SPULE_OK;
    }

    SpuleStatus all_gather_host(
        const void* send_buf,
        void* recv_buf,
        size_t bytes_per_rank) override {
        if (bytes_per_rank == 0u) return SPULE_OK;
        if (!send_buf || !recv_buf) return SPULE_ERR_INVALID_ARG;
        if (failed_.load(std::memory_order_acquire)) return SPULE_ERR_RDMA;

        const uint64_t t0 = now_ns();
        auto* dst_self = static_cast<uint8_t*>(recv_buf) + static_cast<size_t>(rank_) * bytes_per_rank;
        auto* dst_peer =
            static_cast<uint8_t*>(recv_buf) + static_cast<size_t>(1u - rank_) * bytes_per_rank;
        if (dst_self != send_buf) {
            std::memmove(dst_self, send_buf, bytes_per_rank);
        }

        size_t off = 0u;
        const size_t max_chunk = rail0_chunk_bytes();
        while (off < bytes_per_rank) {
            const size_t chunk = std::min(max_chunk, bytes_per_rank - off);
            const uint32_t slot = next_host_slot();
            if (const SpuleStatus dst = drain_stream(); dst != SPULE_OK) {
                abort_doorbell();
                return dst;
            }
            if (!drain_host_slot(slot)) {
                abort_doorbell();
                return SPULE_ERR_HIP;
            }
            // Read from dst_self (already moved above) so multi-chunk in-place aliasing stays safe.
            std::memcpy(rail_send_ptr(0u, slot), dst_self + off, chunk);
            const SpuleStatus st = exchange_host_qp_striped(slot, chunk, 0u);
            if (st != SPULE_OK) return st;
            std::memcpy(dst_peer + off, rail_recv_ptr(0u, slot), chunk);
            off += chunk;
        }
        const uint64_t t1 = now_ns();
        stat_hc_calls_.fetch_add(1u, std::memory_order_relaxed);
        stat_hc_ns_.fetch_add(t1 - t0, std::memory_order_relaxed);
        return SPULE_OK;
    }

    SpuleStatus broadcast_host(void* buf, size_t bytes, uint32_t root_rank) override {
        if (root_rank >= 2u || (bytes > 0u && !buf)) return SPULE_ERR_INVALID_ARG;
        if (bytes == 0u) return SPULE_OK;
        if (failed_.load(std::memory_order_acquire)) return SPULE_ERR_RDMA;

        const uint64_t t0 = now_ns();
        size_t off = 0u;
        const size_t max_chunk = rail0_chunk_bytes();
        while (off < bytes) {
            const size_t chunk = std::min(max_chunk, bytes - off);
            const uint32_t slot = next_host_slot();
            if (const SpuleStatus dst = drain_stream(); dst != SPULE_OK) {
                abort_doorbell();
                return dst;
            }
            if (!drain_host_slot(slot)) {
                abort_doorbell();
                return SPULE_ERR_HIP;
            }
            const size_t send_bytes = (rank_ == root_rank) ? chunk : 0u;
            if (rank_ == root_rank) {
                std::memcpy(rail_send_ptr(0u, slot), static_cast<const uint8_t*>(buf) + off, chunk);
            }
            const SpuleStatus st = exchange_host_qp_striped(slot, send_bytes, 0u);
            if (st != SPULE_OK) return st;
            if (rank_ != root_rank) {
                std::memcpy(static_cast<uint8_t*>(buf) + off, rail_recv_ptr(0u, slot), chunk);
            }
            off += chunk;
        }
        const uint64_t t1 = now_ns();
        stat_hc_calls_.fetch_add(1u, std::memory_order_relaxed);
        stat_hc_ns_.fetch_add(t1 - t0, std::memory_order_relaxed);
        return SPULE_OK;
    }

    SpuleStatus barrier() override {
        if (failed_.load(std::memory_order_acquire)) return SPULE_ERR_RDMA;
        // Its exchange advances the ring like any other: streamed unpacks must be finished first.
        if (const SpuleStatus dst = drain_stream(); dst != SPULE_OK) {
            abort_doorbell();
            return dst;
        }
        return exchange_host_qp_striped(next_host_slot(), 0u, 0u);
    }

    SpuleStatus check_device_error() noexcept override {
        if (failed_.load(std::memory_order_acquire)) return SPULE_ERR_RDMA;
        if (doorbell_host_) {
            const uint32_t gerr = __atomic_load_n(&doorbell_host_->gpu_error, __ATOMIC_ACQUIRE);
            if (gerr != 0u) return SPULE_ERR_RDMA;
        }
        return SPULE_OK;
    }

    void reset_stats() noexcept override {
        stat_ar_calls_.store(0u, std::memory_order_relaxed);
        stat_ar_bytes_.store(0u, std::memory_order_relaxed);
        stat_ar_wait_ns_.store(0u, std::memory_order_relaxed);
        stat_ar_first_ns_.store(0u, std::memory_order_relaxed);
        stat_ar_gpu_ns_.store(0u, std::memory_order_relaxed);
        stat_ar_net_ns_.store(0u, std::memory_order_relaxed);
        stat_ar_recv_ns_.store(0u, std::memory_order_relaxed);
        stat_ar_db_calls_.store(0u, std::memory_order_relaxed);
        stat_ar_send_ns_.store(0u, std::memory_order_relaxed);
        stat_hc_calls_.store(0u, std::memory_order_relaxed);
        stat_hc_ns_.store(0u, std::memory_order_relaxed);
    }

    CommStats stats() const noexcept override {
        CommStats s{};
        s.all_reduce_calls = stat_ar_calls_.load(std::memory_order_relaxed);
        s.all_reduce_doorbell_calls = stat_ar_db_calls_.load(std::memory_order_relaxed);
        s.all_reduce_bytes = stat_ar_bytes_.load(std::memory_order_relaxed);
        s.all_reduce_wait_ms =
            static_cast<double>(stat_ar_wait_ns_.load(std::memory_order_relaxed)) / 1e6;
        s.all_reduce_first_ms =
            static_cast<double>(stat_ar_first_ns_.load(std::memory_order_relaxed)) / 1e6;
        s.all_reduce_gpu_ms =
            static_cast<double>(stat_ar_gpu_ns_.load(std::memory_order_relaxed)) / 1e6;
        s.all_reduce_net_ms =
            static_cast<double>(stat_ar_net_ns_.load(std::memory_order_relaxed)) / 1e6;
        s.all_reduce_recv_ms =
            static_cast<double>(stat_ar_recv_ns_.load(std::memory_order_relaxed)) / 1e6;
        s.all_reduce_send_ms =
            static_cast<double>(stat_ar_send_ns_.load(std::memory_order_relaxed)) / 1e6;
        s.host_collective_calls = stat_hc_calls_.load(std::memory_order_relaxed);
        s.host_collective_ms =
            static_cast<double>(stat_hc_ns_.load(std::memory_order_relaxed)) / 1e6;
        return s;
    }

private:
    uint32_t next_host_slot() const noexcept {
        return static_cast<uint32_t>((host_seq_[0] + 1ull) & kHostMask);
    }
    size_t rail0_chunk_bytes() const noexcept {
        return (num_rails_ == 2u) ? kDualRailChunkBytes : kSingleRailChunkBytes;
    }
    size_t rail_send_offset(uint32_t rail, uint32_t slot) const noexcept {
        if (num_rails_ == 1u) {
            return kSingleHostSendOffset + static_cast<size_t>(slot) * kSingleRailChunkBytes;
        }
        return ((rail == 0u) ? kDualRail0SendOffset : kDualRail1SendOffset) +
               static_cast<size_t>(slot) * kDualRailChunkBytes;
    }
    size_t rail_recv_offset(uint32_t rail, uint32_t slot) const noexcept {
        if (num_rails_ == 1u) {
            return kSingleHostRecvOffset + static_cast<size_t>(slot) * kSingleRailChunkBytes;
        }
        return ((rail == 0u) ? kDualRail0RecvOffset : kDualRail1RecvOffset) +
               static_cast<size_t>(slot) * kDualRailChunkBytes;
    }
    uint8_t* send_slot_ptr(uint32_t slot) noexcept {
        return static_cast<uint8_t*>(uma_host_) + kSendRingOffset +
               static_cast<size_t>(slot) * kSlotBytes;
    }
    uint8_t* rail_send_ptr(uint32_t rail, uint32_t slot) noexcept {
        return static_cast<uint8_t*>(uma_host_) + rail_send_offset(rail, slot);
    }
    uint8_t* rail_recv_ptr(uint32_t rail, uint32_t slot) noexcept {
        return static_cast<uint8_t*>(uma_host_) + rail_recv_offset(rail, slot);
    }
    void* rail_send_dev_ptr(uint32_t rail, uint32_t slot) noexcept {
        return static_cast<uint8_t*>(uma_dev_) + rail_send_offset(rail, slot);
    }
    const void* rail_recv_dev_ptr(uint32_t rail, uint32_t slot) noexcept {
        return static_cast<const uint8_t*>(uma_dev_) + rail_recv_offset(rail, slot);
    }

    // Wait until every block of the streamed AllReduce kernels has packed chunk pack_need and
    // unpacked chunk unpack_need (exchange sequence numbers; 0 = no requirement). SPULE_ERR_HIP if
    // the stream that runs the kernel reports an error, SPULE_ERR_RDMA on failure or timeout.
    SpuleStatus wait_stream_lanes(uint64_t pack_need, uint64_t unpack_need) noexcept {
        if (stream_ctl_host_ == nullptr) return SPULE_ERR_RDMA;
        auto ready = [&]() noexcept {
            for (uint32_t b = 0u; b < kernels::kRdmaStreamBlocks; ++b) {
                const kernels::RdmaStreamLane& l = stream_ctl_host_->lane[b];
                if (__atomic_load_n(&l.pack_seq, __ATOMIC_ACQUIRE) < pack_need ||
                    __atomic_load_n(&l.unpack_seq, __ATOMIC_ACQUIRE) < unpack_need) {
                    return false;
                }
            }
            return true;
        };
        if (ready()) return SPULE_OK;
        const uint64_t t0 = now_ns();
        const uint64_t deadline = t0 + static_cast<uint64_t>(timeout_ms_) * 1000000ull;
        uint64_t next_query = t0 + 1000000ull;
        while (!ready()) {
            if (failed_.load(std::memory_order_acquire)) return SPULE_ERR_RDMA;
            const uint64_t t = now_ns();
            if (t >= next_query && ev_stream_order_ != nullptr) {
                next_query = t + 1000000ull;
                const hipError_t qe = hipEventQuery(ev_stream_order_);
                if (qe != hipSuccess && qe != hipErrorNotReady) {
                    std::fprintf(stderr, "spule rdma[rank=%u]: streamed AllReduce stream error: %s\n",
                                 rank_, hipGetErrorString(qe));
                    return SPULE_ERR_HIP;
                }
            }
            if (t >= deadline) {
                std::fprintf(stderr,
                             "spule rdma[rank=%u]: streamed AllReduce GPU timeout (pack %llu, unpack %llu)\n",
                             rank_, static_cast<unsigned long long>(pack_need),
                             static_cast<unsigned long long>(unpack_need));
                return SPULE_ERR_RDMA;
            }
            __builtin_ia32_pause();
        }
        return SPULE_OK;
    }

    // Before a host-path exchange reuses the staging: wait for the last streamed kernel's unpacks.
    SpuleStatus drain_stream() noexcept {
        if (stream_last_seq_ == 0u) return SPULE_OK;
        const SpuleStatus st = wait_stream_lanes(0u, stream_last_seq_);
        if (st != SPULE_OK) return st;
        stream_last_seq_ = 0u;
        return SPULE_OK;
    }

    // Large AllReduce with one GPU kernel (launch_rdma_allreduce_stream) doing every chunk's pack and
    // unpack; this thread posts each chunk once all blocks packed it and reports completions back.
    // Same exchanges, slots and depth-2 rule as the chunked path in all_reduce_f32_pair.
    SpuleStatus all_reduce_stream(float* buf_a, size_t n_a, float* buf_b, size_t n_b,
                                  bool use_bf16_wire, hipStream_t hip_s) {
        const size_t elem_bytes = use_bf16_wire ? sizeof(uint16_t) : sizeof(float);
        const size_t total = n_a + n_b;
        const size_t max_chunk_bytes =
            (num_rails_ == 2u) ? (2u * kDualRailChunkBytes) : kSingleRailChunkBytes;
        kernels::RdmaStreamArgs args{};
        args.buf_a = buf_a;
        args.buf_b = buf_b;
        args.n_a = static_cast<uint32_t>(n_a);
        args.n_b = static_cast<uint32_t>(n_b);
        args.send0 = static_cast<uint8_t*>(rail_send_dev_ptr(0u, 0u));
        args.recv0 = static_cast<const uint8_t*>(rail_recv_dev_ptr(0u, 0u));
        args.slot_bytes0 = static_cast<uint32_t>(rail0_chunk_bytes());
        if (num_rails_ == 2u) {
            args.send1 = static_cast<uint8_t*>(rail_send_dev_ptr(1u, 0u));
            args.recv1 = static_cast<const uint8_t*>(rail_recv_dev_ptr(1u, 0u));
            args.slot_bytes1 = static_cast<uint32_t>(kDualRailChunkBytes);
            args.stripe_min_elems = static_cast<uint32_t>(kDualRailMinBytes / elem_bytes);
        }
        args.slot_mask = kHostMask;
        args.chunk_elems = static_cast<uint32_t>(max_chunk_bytes / elem_bytes);
        args.rail0_max_elems = static_cast<uint32_t>(rail0_chunk_bytes() / elem_bytes);
        args.n_chunks = static_cast<uint32_t>((total + args.chunk_elems - 1u) / args.chunk_elems);
        args.base_seq = host_seq_[0];
        args.ctl = stream_ctl_dev_;
        args.doorbell = doorbell_dev_;

        // Keep the lanes monotonic: never run two streamed kernels at once.
        if (last_stream_hip_ != nullptr && last_stream_hip_ != hip_s &&
            hipStreamWaitEvent(hip_s, ev_stream_order_, 0) != hipSuccess) {
            abort_doorbell();
            return SPULE_ERR_HIP;
        }
        if (!kernels::launch_rdma_allreduce_stream(args, use_bf16_wire, hip_s) ||
            hipEventRecord(ev_stream_order_, hip_s) != hipSuccess) {
            abort_doorbell();
            return SPULE_ERR_HIP;
        }
        last_stream_hip_ = hip_s;
        const uint64_t base_seq = args.base_seq;
        const uint64_t prev_last = stream_last_seq_;
        stream_last_seq_ = base_seq + args.n_chunks;

        struct InFlight {
            uint64_t seq0;
            uint64_t seq1;
            bool use_r1;
        };
        constexpr size_t kMaxInFlight = 2u;
        InFlight ring[kMaxInFlight]{};
        size_t q_head = 0u;
        size_t q_tail = 0u;
        size_t call_bytes = 0u;
        uint64_t first_ns = 0u;
        uint64_t gpu_ns = 0u;
        uint64_t net_ns = 0u;
        const uint64_t t_call0 = now_ns();
        auto complete_oldest = [&]() -> SpuleStatus {
            const InFlight cur = ring[q_head++ & (kMaxInFlight - 1u)];
            const uint64_t t_net0 = now_ns();
            const SpuleStatus wst = wait_host_qp_striped(cur.seq0, cur.seq1, cur.use_r1);
            if (wst != SPULE_OK) return wst;
            net_ns += now_ns() - t_net0;
            __atomic_store_n(&stream_ctl_host_->recv_seq, cur.seq0, __ATOMIC_RELEASE);
            return SPULE_OK;
        };
        for (uint32_t ci = 0u; ci < args.n_chunks; ++ci) {
            const uint64_t seq = base_seq + ci + 1u;
            const uint32_t slot = static_cast<uint32_t>(seq & kHostMask);
            // The peer may write seq + 2 into the slot of seq - 2 once we post seq: the newest
            // streamed chunk at or before seq - 2 must be unpacked (host-path chunks are consumed
            // synchronously).
            uint64_t unpack_need = 0u;
            if (seq >= 3u) {
                unpack_need = seq - 2u;
                if (unpack_need <= base_seq && unpack_need > prev_last) unpack_need = prev_last;
            }
            const uint64_t t_sync0 = now_ns();
            if (const SpuleStatus wst = wait_stream_lanes(seq, unpack_need); wst != SPULE_OK) {
                abort_doorbell();
                return wst;
            }
            const uint64_t t_post0 = now_ns();
            (ci == 0u ? first_ns : gpu_ns) += t_post0 - t_sync0;

            const uint32_t off = ci * args.chunk_elems;
            const uint32_t len = std::min<uint32_t>(args.chunk_elems,
                                                    static_cast<uint32_t>(total) - off);
            uint32_t n0 = 0u, n1 = 0u;
            kernels::rdma_stream_split(len, args.rail0_max_elems, args.stripe_min_elems, n0, n1);
            uint64_t seq0 = 0u, seq1 = 0u;
            bool use_r1 = false;
            const SpuleStatus pst = post_host_qp_striped(slot, n0 * elem_bytes, n1 * elem_bytes,
                                                         seq0, seq1, use_r1);
            if (pst != SPULE_OK) return pst;
            gpu_ns += now_ns() - t_post0;  // as on the chunked path, posting counts as GPU-side time
            if (seq0 != seq) {
                std::fprintf(stderr, "spule rdma[rank=%u]: streamed AllReduce seq %llu != %llu\n",
                             rank_, static_cast<unsigned long long>(seq0),
                             static_cast<unsigned long long>(seq));
                abort_doorbell();
                return SPULE_ERR_RDMA;
            }
            call_bytes += static_cast<size_t>(len) * elem_bytes;
            ring[q_tail++ & (kMaxInFlight - 1u)] = {seq0, seq1, use_r1};
            if (q_tail - q_head == kMaxInFlight) {
                const SpuleStatus wst = complete_oldest();
                if (wst != SPULE_OK) return wst;
            }
        }
        while (q_head < q_tail) {
            const SpuleStatus wst = complete_oldest();
            if (wst != SPULE_OK) return wst;
        }
        const uint64_t t_call1 = now_ns();
        stat_ar_calls_.fetch_add(1u, std::memory_order_relaxed);
        stat_ar_bytes_.fetch_add(call_bytes, std::memory_order_relaxed);
        stat_ar_wait_ns_.fetch_add(t_call1 - t_call0, std::memory_order_relaxed);
        stat_ar_first_ns_.fetch_add(first_ns, std::memory_order_relaxed);
        stat_ar_gpu_ns_.fetch_add(gpu_ns, std::memory_order_relaxed);
        stat_ar_net_ns_.fetch_add(net_ns, std::memory_order_relaxed);
        return SPULE_OK;
    }

    bool drain_host_slot(uint32_t slot) noexcept {
        if (!unpack_pending_[slot]) return true;
        if (hipEventSynchronize(ev_unpack_[slot]) != hipSuccess) return false;
        unpack_pending_[slot] = false;
        return true;
    }

    // Non-blocking post of one symmetric RDMA_WRITE_WITH_IMM exchange on rail 0 (and rail 1 when
    // bytes1 > 0 and num_rails_ == 2). Drains the chunked path's pending unpacks of both
    // (slot + 1) & 3 and (slot + 2) & 3 before posting so peer with up to 2 in-flight ops can never
    // overwrite an in-flight GPU unpack on recv. Streamed unpacks are not tracked here: every
    // caller first runs drain_stream() or, in all_reduce_stream, waits for them itself.
    SpuleStatus post_host_qp_striped(
        uint32_t slot,
        size_t bytes0,
        size_t bytes1,
        uint64_t& out_seq0,
        uint64_t& out_seq1,
        bool& out_use_r1) {
        if (failed_.load(std::memory_order_acquire)) return SPULE_ERR_RDMA;
        if (!drain_host_slot((slot + 1u) & kHostMask) ||
            !drain_host_slot((slot + 2u) & kHostMask)) {
            abort_doorbell();
            return SPULE_ERR_HIP;
        }

        const bool use_r1 = (bytes1 > 0u && num_rails_ >= 2u);
        const uint64_t seq0 = ++host_seq_[0];
        const uint64_t seq1 = use_r1 ? ++host_seq_[1] : host_seq_[1];

        auto post_rail = [&](uint32_t r, uint64_t seq, size_t bytes) -> int {
            ibv_sge sge{};
            sge.addr = reinterpret_cast<uintptr_t>(rail_send_ptr(r, slot));
            sge.length = static_cast<uint32_t>(bytes);
            sge.lkey = mr_[r]->lkey;

            ibv_send_wr wr{};
            ibv_send_wr* bad = nullptr;
            wr.wr_id = seq;
            wr.sg_list = (bytes > 0u) ? &sge : nullptr;
            wr.num_sge = (bytes > 0u) ? 1 : 0;
            wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
            wr.send_flags = IBV_SEND_SIGNALED;
            wr.imm_data = htonl(static_cast<uint32_t>(seq));
            wr.wr.rdma.remote_addr = remote_base_addr_ + rail_recv_offset(r, slot);
            wr.wr.rdma.rkey = remote_rkey_[r];
            return ibv_post_send(qp_host_[r], &wr, &bad);
        };

        int prc = post_rail(0u, seq0, bytes0);
        if (prc == 0 && use_r1) {
            prc = post_rail(1u, seq1, bytes1);
        }
        if (prc != 0) {
            std::fprintf(stderr, "spule rdma[rank=%u]: host ibv_post_send failed (rc=%d)\n",
                         rank_, prc);
            abort_doorbell();
            return SPULE_ERR_RDMA;
        }
        out_seq0 = seq0;
        out_seq1 = seq1;
        out_use_r1 = use_r1;
        return SPULE_OK;
    }

    SpuleStatus wait_host_qp_striped(uint64_t seq0, uint64_t seq1, bool use_r1) {
        if (failed_.load(std::memory_order_acquire)) return SPULE_ERR_RDMA;

        auto poll_rail = [&](uint32_t r) -> SpuleStatus {
            ibv_wc wcs[4];
            const int n = ibv_poll_cq(cq_host_[r], 4, wcs);
            if (n < 0) {
                std::fprintf(stderr, "spule rdma[rank=%u]: host rail %u ibv_poll_cq failed\n",
                             rank_, r);
                abort_doorbell();
                return SPULE_ERR_RDMA;
            }
            for (int i = 0; i < n; ++i) {
                const ibv_wc& wc = wcs[i];
                if (wc.status != IBV_WC_SUCCESS) {
                    std::fprintf(stderr,
                                 "spule rdma[rank=%u]: host rail %u wc error status=%d (%s) opcode=%d\n",
                                 rank_, r, static_cast<int>(wc.status), ibv_wc_status_str(wc.status),
                                 static_cast<int>(wc.opcode));
                    abort_doorbell();
                    return SPULE_ERR_RDMA;
                }
                if (wc.opcode == IBV_WC_RDMA_WRITE) {
                    if (wc.wr_id != host_send_hi_[r] + 1ull) {
                        std::fprintf(stderr,
                                     "spule rdma[rank=%u]: host rail %u send wr_id=%llu expected=%llu\n",
                                     rank_, r, static_cast<unsigned long long>(wc.wr_id),
                                     static_cast<unsigned long long>(host_send_hi_[r] + 1ull));
                        abort_doorbell();
                        return SPULE_ERR_RDMA;
                    }
                    host_send_hi_[r] = wc.wr_id;
                } else if (wc.opcode == IBV_WC_RECV_RDMA_WITH_IMM) {
                    const uint32_t got_imm = ntohl(wc.imm_data);
                    const uint32_t exp_imm = static_cast<uint32_t>(host_recv_hi_[r] + 1ull);
                    if (!(wc.wc_flags & IBV_WC_WITH_IMM) || got_imm != exp_imm) {
                        std::fprintf(stderr,
                                     "spule rdma[rank=%u]: host rail %u recv imm=%u expected=%u\n",
                                     rank_, r, got_imm, exp_imm);
                        abort_doorbell();
                        return SPULE_ERR_RDMA;
                    }
                    ++host_recv_hi_[r];
                    if (!post_empty_recv(qp_host_[r], host_recv_hi_[r])) {
                        std::fprintf(stderr, "spule rdma[rank=%u]: host rail %u repost recv failed\n",
                                     rank_, r);
                        abort_doorbell();
                        return SPULE_ERR_RDMA;
                    }
                } else {
                    std::fprintf(stderr, "spule rdma[rank=%u]: host rail %u unexpected wc opcode=%d\n",
                                 rank_, r, static_cast<int>(wc.opcode));
                    abort_doorbell();
                    return SPULE_ERR_RDMA;
                }
            }
            return SPULE_OK;
        };

        const uint64_t deadline = now_ns() + static_cast<uint64_t>(timeout_ms_) * 1000000ull;
        while (host_send_hi_[0] < seq0 || host_recv_hi_[0] < seq0 ||
               (use_r1 && (host_send_hi_[1] < seq1 || host_recv_hi_[1] < seq1))) {
            if (host_send_hi_[0] < seq0 || host_recv_hi_[0] < seq0) {
                const SpuleStatus st = poll_rail(0u);
                if (st != SPULE_OK) return st;
            }
            if (use_r1 && (host_send_hi_[1] < seq1 || host_recv_hi_[1] < seq1)) {
                const SpuleStatus st = poll_rail(1u);
                if (st != SPULE_OK) return st;
            }
            if (host_send_hi_[0] < seq0 || host_recv_hi_[0] < seq0 ||
                (use_r1 && (host_send_hi_[1] < seq1 || host_recv_hi_[1] < seq1))) {
                if (now_ns() >= deadline) {
                    std::fprintf(stderr,
                                 "spule rdma[rank=%u]: host exchange timeout seq0=%llu(%llu/%llu) seq1=%llu(%llu/%llu)\n",
                                 rank_, static_cast<unsigned long long>(seq0),
                                 static_cast<unsigned long long>(host_send_hi_[0]),
                                 static_cast<unsigned long long>(host_recv_hi_[0]),
                                 static_cast<unsigned long long>(seq1),
                                 static_cast<unsigned long long>(host_send_hi_[1]),
                                 static_cast<unsigned long long>(host_recv_hi_[1]));
                    abort_doorbell();
                    return SPULE_ERR_RDMA;
                }
            }
        }
        return SPULE_OK;
    }

    SpuleStatus exchange_host_qp_striped(uint32_t slot, size_t bytes0, size_t bytes1) {
        uint64_t seq0 = 0u, seq1 = 0u;
        bool use_r1 = false;
        const SpuleStatus pst = post_host_qp_striped(slot, bytes0, bytes1, seq0, seq1, use_r1);
        if (pst != SPULE_OK) return pst;
        return wait_host_qp_striped(seq0, seq1, use_r1);
    }

    // Dedicated low-latency proxy loop serving GPU-doorbell AllReduce requests inside HIP graphs.
    // Tracks send_hi / recv_hi monotonically so an early peer seq+1 RDMA_WRITE_WITH_IMM into the
    // next ring slot (kRingSlots == 4) is smoothly absorbed instead of failing seq matching.
    void proxy_loop() {
        uint64_t last_seq = 0ull;
        uint64_t send_hi = 0ull;
        uint64_t recv_hi = 0ull;
        uint64_t last_active_ns = now_ns();
        uint64_t t_req[kRingSlots] = {};  // request time per ring slot, for the send-time stat
        constexpr uint64_t kSpinWindowNs = 50ull * 1000000ull;  // stay hot 50 ms after last op
        // Drain up to 4 doorbell completions. `req` is only used in error messages.
        auto poll_cq = [&](uint64_t req) -> bool {
            ibv_wc wcs[4];
            const int n = ibv_poll_cq(cq_doorbell_, 4, wcs);
            if (n < 0) {
                std::fprintf(stderr, "spule rdma[rank=%u]: doorbell ibv_poll_cq failed\n", rank_);
                return false;
            }
            for (int i = 0; i < n; ++i) {
                const ibv_wc& wc = wcs[i];
                if (wc.status != IBV_WC_SUCCESS) {
                    std::fprintf(stderr,
                                 "spule rdma[rank=%u]: doorbell wc error status=%d (%s) opcode=%d\n",
                                 rank_, static_cast<int>(wc.status), ibv_wc_status_str(wc.status),
                                 static_cast<int>(wc.opcode));
                    return false;
                }
                if (wc.opcode == IBV_WC_RDMA_WRITE) {
                    if (wc.wr_id != send_hi + 1ull) {
                        std::fprintf(stderr,
                                     "spule rdma[rank=%u]: doorbell send wr_id=%llu exp=%llu\n",
                                     rank_, static_cast<unsigned long long>(wc.wr_id),
                                     static_cast<unsigned long long>(send_hi + 1ull));
                        return false;
                    }
                    send_hi = wc.wr_id;
                    stat_ar_send_ns_.fetch_add(
                        now_ns() - t_req[static_cast<uint32_t>(send_hi) & kRingMask],
                        std::memory_order_relaxed);
                } else if (wc.opcode == IBV_WC_RECV_RDMA_WITH_IMM) {
                    const uint32_t got_imm = ntohl(wc.imm_data);
                    const uint32_t exp_imm = static_cast<uint32_t>(recv_hi + 1ull);
                    if (!(wc.wc_flags & IBV_WC_WITH_IMM) || got_imm != exp_imm) {
                        std::fprintf(stderr,
                                     "spule rdma[rank=%u]: doorbell recv imm=%u exp=%u req=%llu\n",
                                     rank_, got_imm, exp_imm,
                                     static_cast<unsigned long long>(req));
                        return false;
                    }
                    ++recv_hi;
                    if (!post_empty_recv(qp_doorbell_, recv_hi)) {
                        std::fprintf(stderr,
                                     "spule rdma[rank=%u]: doorbell repost recv failed\n",
                                     rank_);
                        return false;
                    }
                } else {
                    std::fprintf(stderr, "spule rdma[rank=%u]: doorbell unexpected wc opcode=%d\n",
                                 rank_, static_cast<int>(wc.opcode));
                    return false;
                }
            }
            return true;
        };

        while (!stop_proxy_.load(std::memory_order_acquire) &&
               !failed_.load(std::memory_order_acquire)) {
            const uint64_t req = __atomic_load_n(&doorbell_host_->req_seq, __ATOMIC_ACQUIRE);
            if (req <= last_seq) {
                // Collect our own outstanding write completions while idle: a failed write shows
                // up now instead of a few requests later, and the send-time stat stays honest.
                if (send_hi < last_seq && !poll_cq(last_seq)) {
                    abort_doorbell();
                    break;
                }
                if (now_ns() - last_active_ns > kSpinWindowNs) {
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                } else {
                    #if defined(__x86_64__) || defined(__i386__)
                    __builtin_ia32_pause();
                    #endif
                }
                continue;
            }

            const uint64_t t0 = now_ns();
            t_req[static_cast<uint32_t>(req) & kRingMask] = t0;
            const uint32_t op_kind = __atomic_load_n(&doorbell_host_->op_kind, __ATOMIC_RELAXED);
            const uint32_t n_elems = __atomic_load_n(&doorbell_host_->n_elems, __ATOMIC_RELAXED);
            const size_t bytes = static_cast<size_t>(n_elems) * ((op_kind == 0u) ? 2u : 4u);
            const uint32_t slot = static_cast<uint32_t>(req) & kRingMask;

            if (op_kind > 1u || bytes == 0u || bytes > kSlotBytes || req != last_seq + 1ull) {
                std::fprintf(stderr,
                             "spule rdma[rank=%u]: invalid doorbell req=%llu last=%llu op=%u bytes=%zu\n",
                             rank_, static_cast<unsigned long long>(req),
                             static_cast<unsigned long long>(last_seq), op_kind, bytes);
                abort_doorbell();
                break;
            }

            ibv_sge sge{};
            sge.addr = reinterpret_cast<uintptr_t>(send_slot_ptr(slot));
            sge.length = static_cast<uint32_t>(bytes);
            sge.lkey = mr_[0]->lkey;

            ibv_send_wr wr{};
            ibv_send_wr* bad = nullptr;
            wr.wr_id = req;
            wr.sg_list = &sge;
            wr.num_sge = 1;
            wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
            wr.send_flags = IBV_SEND_SIGNALED;
            wr.imm_data = htonl(static_cast<uint32_t>(req));
            wr.wr.rdma.remote_addr =
                remote_base_addr_ + kRecvRingOffset + static_cast<size_t>(slot) * kSlotBytes;
            wr.wr.rdma.rkey = remote_rkey_[0];

            const int db_rc = ibv_post_send(qp_doorbell_, &wr, &bad);
            if (db_rc != 0) {
                std::fprintf(stderr,
                             "spule rdma[rank=%u]: doorbell ibv_post_send failed (rc=%d)\n",
                             rank_, db_rc);
                abort_doorbell();
                break;
            }

            const uint64_t deadline = t0 + static_cast<uint64_t>(timeout_ms_) * 1000000ull;
            // The GPU packs request req + 1 into the slot that request req + 1 - kRingSlots used, so
            // its write must have completed before done_seq = req is published. The write of req
            // itself may still be in flight: the peer's data is all this request needs.
            // This relies on doorbell kernels running one at a time (kernel req + 1 packs only after
            // done_seq >= req), which the GPU counter scheme in comm_ops.hip requires anyway.
            const uint64_t send_need =
                doorbell_send_wait_ ? req : ((req >= kRingSlots - 1u) ? req - (kRingSlots - 1u) : 0ull);
            bool ok = true;
            bool recv_noted = (recv_hi >= req);
            while (send_hi < send_need || recv_hi < req) {
                if (stop_proxy_.load(std::memory_order_acquire) ||
                    failed_.load(std::memory_order_acquire)) {
                    ok = false;
                    break;
                }
                if (!poll_cq(req)) {
                    ok = false;
                    break;
                }
                if (!recv_noted && recv_hi >= req) {
                    recv_noted = true;
                    stat_ar_recv_ns_.fetch_add(now_ns() - t0, std::memory_order_relaxed);
                }
                if ((send_hi < send_need || recv_hi < req) && now_ns() >= deadline) {
                    std::fprintf(stderr,
                                 "spule rdma[rank=%u]: doorbell timeout req=%llu send_hi=%llu recv_hi=%llu\n",
                                 rank_, static_cast<unsigned long long>(req),
                                 static_cast<unsigned long long>(send_hi),
                                 static_cast<unsigned long long>(recv_hi));
                    ok = false;
                    break;
                }
            }

            if (!ok) {
                abort_doorbell();
                break;
            }

            // Publish completion to GPU kernel (release guarantees recv_slot bytes are visible).
            __atomic_store_n(&doorbell_host_->done_seq, req, __ATOMIC_RELEASE);
            last_seq = req;
            const uint64_t t1 = now_ns();
            last_active_ns = t1;
            stat_ar_calls_.fetch_add(1u, std::memory_order_relaxed);
            stat_ar_db_calls_.fetch_add(1u, std::memory_order_relaxed);
            stat_ar_bytes_.fetch_add(bytes, std::memory_order_relaxed);
            stat_ar_wait_ns_.fetch_add(t1 - t0, std::memory_order_relaxed);
        }

        // On a clean stop, let our last writes complete before shutdown() destroys the QP, so the
        // peer's final AllReduce is not cut off.
        if (!failed_.load(std::memory_order_acquire)) {
            const uint64_t drain_deadline = now_ns() + 200ull * 1000000ull;
            while (send_hi < last_seq && now_ns() < drain_deadline) {
                if (!poll_cq(last_seq)) break;
            }
        }
    }

    void abort_doorbell() noexcept {
        failed_.store(true, std::memory_order_release);
        if (doorbell_host_) {
            __atomic_store_n(&doorbell_host_->abort_flag, 1u, __ATOMIC_RELEASE);
        }
    }

    void shutdown() noexcept {
        stop_proxy_.store(true, std::memory_order_release);
        if (doorbell_host_) {
            __atomic_store_n(&doorbell_host_->abort_flag, 1u, __ATOMIC_RELEASE);
        }
        if (proxy_thread_.joinable()) {
            proxy_thread_.join();
        }
        if (uma_host_) {
            // Ensure any in-flight GPU doorbell or pipelined unpack kernel has completed
            // before deregistering MRs or freeing coherent UMA staging memory.
            (void)hipDeviceSynchronize();
        }
        if (ev_doorbell_order_) {
            (void)hipEventDestroy(ev_doorbell_order_);
            ev_doorbell_order_ = nullptr;
        }
        last_doorbell_stream_ = nullptr;
        if (ev_stream_order_) {
            (void)hipEventDestroy(ev_stream_order_);
            ev_stream_order_ = nullptr;
        }
        last_stream_hip_ = nullptr;
        stream_last_seq_ = 0u;
        for (uint32_t s = 0u; s < kHostSlots; ++s) {
            if (ev_pack_[s]) {
                (void)hipEventDestroy(ev_pack_[s]);
                ev_pack_[s] = nullptr;
            }
            if (ev_unpack_[s]) {
                (void)hipEventDestroy(ev_unpack_[s]);
                ev_unpack_[s] = nullptr;
            }
            unpack_pending_[s] = false;
        }
        if (qp_doorbell_) {
            (void)ibv_destroy_qp(qp_doorbell_);
            qp_doorbell_ = nullptr;
        }
        for (uint32_t r = 0u; r < kMaxRails; ++r) {
            if (qp_host_[r]) {
                (void)ibv_destroy_qp(qp_host_[r]);
                qp_host_[r] = nullptr;
            }
        }
        for (uint32_t r = 0u; r < kMaxRails; ++r) {
            if (mr_[r]) {
                (void)ibv_dereg_mr(mr_[r]);
                mr_[r] = nullptr;
            }
        }
        if (cq_doorbell_) {
            (void)ibv_destroy_cq(cq_doorbell_);
            cq_doorbell_ = nullptr;
        }
        for (uint32_t r = 0u; r < kMaxRails; ++r) {
            if (cq_host_[r]) {
                (void)ibv_destroy_cq(cq_host_[r]);
                cq_host_[r] = nullptr;
            }
            if (pd_[r]) {
                (void)ibv_dealloc_pd(pd_[r]);
                pd_[r] = nullptr;
            }
            if (ctx_[r]) {
                (void)ibv_close_device(ctx_[r]);
                ctx_[r] = nullptr;
            }
        }
        if (uma_host_) {
            (void)hipHostFree(uma_host_);
            uma_host_ = nullptr;
            uma_dev_ = nullptr;
            doorbell_host_ = nullptr;
            doorbell_dev_ = nullptr;
            stream_ctl_host_ = nullptr;
            stream_ctl_dev_ = nullptr;
        }
        if (tcp_fd_ >= 0) {
            ::close(tcp_fd_);
            tcp_fd_ = -1;
        }
    }

    uint32_t rank_ = 0;
    uint32_t timeout_ms_ = 10000u;
    uint32_t num_rails_ = 1u;
    bool wire_bf16_ = true;
    bool use_doorbell_ = true;
    // Doorbell AllReduce: hold done_seq until this rank's own RDMA write has completed (the old
    // behaviour, one extra ACK round trip per call). By default only the peer's data and the
    // completion of the write that last used the next ring slot are waited for.
    bool doorbell_send_wait_ = false;
    std::string dev_name_;
    int gid_index_[kMaxRails] = {-1, -1};

    int tcp_fd_ = -1;
    ibv_context* ctx_[kMaxRails] = {};
    ibv_pd* pd_[kMaxRails] = {};
    ibv_cq* cq_doorbell_ = nullptr;
    ibv_cq* cq_host_[kMaxRails] = {};
    ibv_qp* qp_doorbell_ = nullptr;
    ibv_qp* qp_host_[kMaxRails] = {};
    ibv_mr* mr_[kMaxRails] = {};
    uint32_t remote_rkey_[kMaxRails] = {};
    uint64_t remote_base_addr_ = 0;

    void* uma_host_ = nullptr;
    void* uma_dev_ = nullptr;
    kernels::RdmaDoorbell* doorbell_host_ = nullptr;
    kernels::RdmaDoorbell* doorbell_dev_ = nullptr;
    bool use_stream_ = true;  // SPULE_RDMA_STREAM (default on): large AllReduces via all_reduce_stream
    kernels::RdmaStreamCtl* stream_ctl_host_ = nullptr;
    kernels::RdmaStreamCtl* stream_ctl_dev_ = nullptr;
    hipEvent_t ev_stream_order_ = nullptr;
    hipStream_t last_stream_hip_ = nullptr;
    uint64_t stream_last_seq_ = 0;  // last chunk a streamed kernel unpacks (0: all drained)
    hipEvent_t ev_doorbell_order_ = nullptr;
    hipStream_t last_doorbell_stream_ = nullptr;
    hipEvent_t ev_pack_[kHostSlots] = {};
    hipEvent_t ev_unpack_[kHostSlots] = {};
    bool unpack_pending_[kHostSlots] = {};

    uint64_t host_seq_[kMaxRails] = {};
    uint64_t host_send_hi_[kMaxRails] = {};
    uint64_t host_recv_hi_[kMaxRails] = {};
    std::atomic<bool> stop_proxy_{false};
    std::atomic<bool> failed_{false};
    std::thread proxy_thread_;

    std::atomic<uint64_t> stat_ar_calls_{0};
    std::atomic<uint64_t> stat_ar_bytes_{0};
    std::atomic<uint64_t> stat_ar_wait_ns_{0};
    std::atomic<uint64_t> stat_ar_first_ns_{0};
    std::atomic<uint64_t> stat_ar_gpu_ns_{0};
    std::atomic<uint64_t> stat_ar_net_ns_{0};
    std::atomic<uint64_t> stat_ar_db_calls_{0};
    std::atomic<uint64_t> stat_ar_recv_ns_{0};
    std::atomic<uint64_t> stat_ar_send_ns_{0};
    std::atomic<uint64_t> stat_hc_calls_{0};
    std::atomic<uint64_t> stat_hc_ns_{0};
};

}  // namespace

SpuleStatus make_rdma_comm(
    const RdmaCommConfig& cfg,
    std::unique_ptr<RdmaComm>& out,
    std::string& err) {
    out.reset();
    auto comm = std::make_unique<DonnerkeuleRdmaComm>();
    const SpuleStatus st = comm->init(cfg, err);
    if (st != SPULE_OK) {
        return st;
    }
    out = std::move(comm);
    return SPULE_OK;
}

#endif  // SPULE_HAVE_RDMA

}  // namespace spule::dist
