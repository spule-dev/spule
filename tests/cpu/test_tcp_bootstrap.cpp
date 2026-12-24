// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

// TP=2 bootstrap over TCP on 127.0.0.1: stray connections must not end the worker's wait for
// its leader, and the worker's control socket must notice a leader that is gone.

#include "dist/tcp_bootstrap.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <thread>

#define CHECK(expr)                                                                        \
    do {                                                                                   \
        if (!(expr)) {                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);          \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

namespace {

using Clock = std::chrono::steady_clock;
constexpr uint32_t kMagic = 0x53505244u;
using Message = std::array<uint8_t, 112>;

int connect_to(int port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    CHECK(fd >= 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<uint16_t>(port));
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    CHECK(::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0);
    return fd;
}

int listen_any(int& port) {
    std::string err;
    const int lfd = spule::dist::tcp_listen("127.0.0.1", 0, err);
    CHECK(lfd >= 0);
    sockaddr_in a{};
    socklen_t len = sizeof(a);
    CHECK(::getsockname(lfd, reinterpret_cast<sockaddr*>(&a), &len) == 0);
    port = ntohs(a.sin_port);
    return lfd;
}

Message leader_message() {
    Message m{};
    std::memcpy(m.data(), &kMagic, sizeof(kMagic));
    m[111] = 0x7Eu;
    return m;
}

void stray_connections_do_not_end_the_wait() {
    int port = 0;
    const int lfd = listen_any(port);
    std::thread clients([port] {
        ::close(connect_to(port));  // port scan
        const int http = connect_to(port);  // enough bytes, wrong protocol
        const Message junk = [] { Message m{}; m.fill('G'); return m; }();
        CHECK(::send(http, junk.data(), junk.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(junk.size()));
        const int silent = connect_to(port);  // stays open and says nothing
        const int leader = connect_to(port);
        const Message m = leader_message();
        // In two parts, as TCP may deliver it.
        CHECK(::send(leader, m.data(), 50, MSG_NOSIGNAL) == 50);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        CHECK(::send(leader, m.data() + 50, 62, MSG_NOSIGNAL) == 62);
        // The strangers are closed without an answer, the leader gets one.
        uint8_t b = 0;
        CHECK(::recv(http, &b, 1, 0) <= 0);
        CHECK(::recv(silent, &b, 1, 0) <= 0);
        CHECK(::recv(leader, &b, 1, 0) == 1 && b == 0x42u);
        ::close(http);
        ::close(silent);
        ::close(leader);
    });
    std::string err;
    Message got{};
    const int fd = spule::dist::accept_handshake(lfd, kMagic, got.data(), got.size(), 20000u, err);
    CHECK(fd >= 0);
    CHECK(got == leader_message());
    const uint8_t b = 0x42u;
    CHECK(::send(fd, &b, 1, MSG_NOSIGNAL) == 1);
    clients.join();
    ::close(fd);
    ::close(lfd);
}

void waits_no_longer_than_asked() {
    int port = 0;
    const int lfd = listen_any(port);
    const int silent = connect_to(port);
    std::string err;
    Message got{};
    const auto t0 = Clock::now();
    CHECK(spule::dist::accept_handshake(lfd, kMagic, got.data(), got.size(), 1000u, err) < 0);
    const auto took = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
    CHECK(took >= 900 && took < 2500);
    CHECK(err.find("no TP leader connected within 1 s") != std::string::npos);
    ::close(silent);
    ::close(lfd);
}

int int_option(int fd, int level, int name) {
    int v = -1;
    socklen_t len = sizeof(v);
    CHECK(::getsockopt(fd, level, name, &v, &len) == 0);
    return v;
}

void control_socket_is_set_to_notice_a_dead_leader() {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    CHECK(fd >= 0);
    CHECK(spule::dist::enable_dead_peer_detection(fd));
    CHECK(int_option(fd, SOL_SOCKET, SO_KEEPALIVE) == 1);
    // Without these the first probe goes out after net.ipv4.tcp_keepalive_time (2 h).
    CHECK(int_option(fd, IPPROTO_TCP, TCP_KEEPIDLE) <= 30);
    CHECK(int_option(fd, IPPROTO_TCP, TCP_KEEPINTVL) <= 10);
    const int silent_ms = int_option(fd, IPPROTO_TCP, TCP_USER_TIMEOUT);
    CHECK(silent_ms > 0 && silent_ms <= 60000);
    ::close(fd);
}

}  // namespace

int main() {
    stray_connections_do_not_end_the_wait();
    waits_no_longer_than_asked();
    control_socket_is_set_to_notice_a_dead_leader();
    std::printf("tcp_bootstrap: PASS\n");
    return 0;
}
