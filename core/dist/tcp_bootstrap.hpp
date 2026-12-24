// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

// TCP side of the TP=2 bootstrap that needs neither HIP nor libibverbs, so CPU tests cover it.

#ifndef SPULE_DIST_TCP_BOOTSTRAP_HPP
#define SPULE_DIST_TCP_BOOTSTRAP_HPP

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <string>
#include <sys/socket.h>
#include <unistd.h>

namespace spule::dist {

// How long one connection may take to send its handshake. The leader sends it right after
// connecting; a silent stranger must not use up the time the worker waits for the leader.
inline constexpr uint32_t kHandshakeRecvTimeoutMs = 3000u;

// Dead-peer detection of a control connection: idle for 10 s, then a probe every 5 s; given up
// when nothing came back for 30 s (kKeepProbes only counts where TCP_USER_TIMEOUT is missing).
inline constexpr int kKeepIdleSec = 10;
inline constexpr int kKeepIntervalSec = 5;
inline constexpr int kKeepProbes = 4;
inline constexpr unsigned int kPeerSilentMs = 30000u;

inline int bootstrap_remaining_ms(std::chrono::steady_clock::time_point deadline) noexcept {
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
        deadline - std::chrono::steady_clock::now()).count();
    return static_cast<int>(std::clamp<long long>(left, 0, 1000 * 1000));
}

// Reads exactly `bytes` before `deadline`, also from a peer that sends them one by one.
inline bool recv_until(int fd, void* data, size_t bytes, std::chrono::steady_clock::time_point deadline) {
    auto* p = static_cast<uint8_t*>(data);
    while (bytes > 0) {
        pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
        const int prc = ::poll(&pfd, 1, bootstrap_remaining_ms(deadline));
        if (prc < 0 && errno == EINTR) continue;
        if (prc <= 0) return false;
        const ssize_t n = ::recv(fd, p, bytes, MSG_DONTWAIT);
        if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        if (n <= 0) return false;
        p += static_cast<size_t>(n);
        bytes -= static_cast<size_t>(n);
    }
    return true;
}

inline int tcp_listen(const std::string& bind_host, int port, std::string& err) {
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
    if (::listen(lfd, 16) != 0) {
        err = std::string("listen() failed: ") + std::strerror(errno);
        ::close(lfd);
        return -1;
    }
    return lfd;
}

// Takes connections one after the other until one of them sends a message of `bytes` bytes
// that starts with `magic`, and returns that connection with the message in `msg`. Everything
// else that reaches the port (a port scan, a health probe) is closed without an answer.
// Returns -1 when `timeout_ms` is over. Does not close `lfd`.
inline int accept_handshake(int lfd, uint32_t magic, void* msg, size_t bytes, uint32_t timeout_ms,
                            std::string& err) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (true) {
        const int left = bootstrap_remaining_ms(deadline);
        pollfd pfd{};
        pfd.fd = lfd;
        pfd.events = POLLIN;
        const int prc = (left > 0) ? ::poll(&pfd, 1, left) : 0;
        if (prc < 0 && errno == EINTR) continue;
        if (prc < 0) {
            err = std::string("poll() failed: ") + std::strerror(errno);
            return -1;
        }
        if (prc == 0) {
            err = "no TP leader connected within " + std::to_string(timeout_ms / 1000u) + " s";
            return -1;
        }
        const int cfd = ::accept(lfd, nullptr, nullptr);
        if (cfd < 0) {
            // The connection may be gone again before it is accepted; accept(2) also reports
            // network errors of that connection, which say nothing about the listening socket.
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK || errno == ECONNABORTED ||
                errno == EPROTO || errno == ENETDOWN || errno == ENETUNREACH || errno == EHOSTDOWN ||
                errno == EHOSTUNREACH) {
                continue;
            }
            err = std::string("accept() failed: ") + std::strerror(errno);
            return -1;
        }
        const auto msg_deadline = std::min(
            deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(kHandshakeRecvTimeoutMs));
        uint32_t got_magic = 0;
        if (recv_until(cfd, msg, bytes, msg_deadline)) std::memcpy(&got_magic, msg, sizeof(got_magic));
        if (got_magic == magic) return cfd;
        ::close(cfd);
        std::fprintf(stderr, "spule: dropped a connection to the worker port that is no TP leader\n");
    }
}

// Lets a blocking recv() on an idle connection fail about 30 s after the peer machine is gone
// without closing it (power loss, kernel crash, cable). The kernel default is over two hours.
// For the worker end: it only sends small replies, so a full send window never trips the
// limit for unacknowledged data.
inline bool enable_dead_peer_detection(int fd) noexcept {
    const int one = 1;
    bool ok = ::setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one)) == 0;
    ok &= ::setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &kKeepIdleSec, sizeof(kKeepIdleSec)) == 0;
    ok &= ::setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &kKeepIntervalSec, sizeof(kKeepIntervalSec)) == 0;
    ok &= ::setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &kKeepProbes, sizeof(kKeepProbes)) == 0;
    ok &= ::setsockopt(fd, IPPROTO_TCP, TCP_USER_TIMEOUT, &kPeerSilentMs, sizeof(kPeerSilentMs)) == 0;
    return ok;
}

}  // namespace spule::dist

#endif  // SPULE_DIST_TCP_BOOTSTRAP_HPP
