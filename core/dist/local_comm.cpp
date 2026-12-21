// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "dist/local_comm.hpp"

#include <hip/hip_runtime.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace spule::dist {
namespace {

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) u |= 0x00400000u;
        return static_cast<uint16_t>(u >> 16);
    }
    u += 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint64_t now_ns() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

inline uint64_t mix_tag_u64(uint64_t h, uint64_t v) noexcept {
    h ^= v;
    h *= 0x100000001B3ull;
    return h;
}

inline size_t make_op_tag(uint64_t op, uint64_t a, uint64_t b, uint64_t c = 0) noexcept {
    uint64_t h = 0xCBF29CE484222325ull;
    h = mix_tag_u64(h, op);
    h = mix_tag_u64(h, a);
    h = mix_tag_u64(h, b);
    h = mix_tag_u64(h, c);
    return static_cast<size_t>(h);
}

struct LocalTwoRankHub {
    std::mutex mu;
    std::condition_variable cv;
    bool aborted = false;
    uint64_t epoch = 0;
    int arrived = 0;
    std::vector<uint8_t> slot[2];
    size_t op_tag[2] = {0, 0};

    void abort() noexcept {
        std::lock_guard<std::mutex> lk(mu);
        aborted = true;
        cv.notify_all();
    }

    // Two-phase symmetric rendezvous: each rank stores its payload in slot[rank]
    // before waiting for both ranks to enter, copies peer data out, then waits
    // for both ranks to finish reading before advancing the next epoch.
    template <typename CopyOutFn>
    SpuleStatus exchange(uint32_t rank, size_t tag, std::vector<uint8_t>&& send_buf, CopyOutFn&& copy_out) {
        std::unique_lock<std::mutex> lk(mu);
        if (aborted) return SPULE_ERR_RDMA;

        const uint64_t my_epoch = epoch;
        slot[rank] = std::move(send_buf);
        op_tag[rank] = tag;
        ++arrived;
        if (arrived == 2) {
            if (op_tag[0] != op_tag[1]) {
                aborted = true;
                cv.notify_all();
                return SPULE_ERR_RDMA;
            }
            cv.notify_all();
        } else {
            cv.wait(lk, [&]() { return aborted || arrived >= 2; });
        }
        if (aborted) return SPULE_ERR_RDMA;

        // Both ranks have populated slot[0] and slot[1]; copy peer payload out in parallel.
        const uint32_t peer = 1u - rank;
        lk.unlock();
        const SpuleStatus copy_st = copy_out(slot[peer]);
        lk.lock();
        if (copy_st != SPULE_OK) {
            aborted = true;
            cv.notify_all();
            return copy_st;
        }

        // Leave barrier so neither rank overwrites slot[rank] before peer finishes reading.
        ++arrived;
        if (arrived == 4) {
            arrived = 0;
            ++epoch;
            cv.notify_all();
        } else {
            cv.wait(lk, [&]() { return aborted || epoch != my_epoch; });
        }
        if (aborted) return SPULE_ERR_RDMA;
        return copy_st;
    }
};

class LocalTwoRankComm final : public Comm {
public:
    LocalTwoRankComm(uint32_t rank, bool wire_bf16, std::shared_ptr<LocalTwoRankHub> hub)
        : rank_(rank), wire_bf16_(wire_bf16), hub_(std::move(hub)) {}

    ~LocalTwoRankComm() override {
        if (hub_) hub_->abort();
    }

    uint32_t rank() const noexcept override { return rank_; }
    uint32_t world_size() const noexcept override { return 2u; }
    const char* backend_name() const noexcept override { return "local-2rank"; }
    bool supports_graph_capture() const noexcept override { return false; }
    size_t graph_max_bytes() const noexcept override { return 0u; }
    bool wire_bf16() const noexcept override { return wire_bf16_; }

    SpuleStatus all_reduce_bf16(void* buf, size_t n_elems, void* stream) override {
        if (n_elems == 0u) return SPULE_OK;
        if (!buf) {
            hub_->abort();
            return SPULE_ERR_INVALID_ARG;
        }
        auto* hip_s = static_cast<hipStream_t>(stream);
        if (hipStreamSynchronize(hip_s) != hipSuccess) {
            hub_->abort();
            return SPULE_ERR_HIP;
        }
        const size_t bytes = n_elems * sizeof(uint16_t);
        std::vector<uint8_t> send_b(bytes);
        if (hipMemcpy(send_b.data(), buf, bytes, hipMemcpyDeviceToHost) != hipSuccess) {
            hub_->abort();
            return SPULE_ERR_HIP;
        }
        std::vector<uint16_t> self_u16(n_elems);
        std::memcpy(self_u16.data(), send_b.data(), bytes);
        std::vector<uint16_t> out_u16(n_elems);
        const SpuleStatus st = hub_->exchange(
            rank_, make_op_tag(1u, bytes, 0u), std::move(send_b),
            [&](const std::vector<uint8_t>& peer_b) -> SpuleStatus {
                if (peer_b.size() != bytes) return SPULE_ERR_RDMA;
                const auto* peer_u16 = reinterpret_cast<const uint16_t*>(peer_b.data());
                for (size_t i = 0; i < n_elems; ++i) {
                    out_u16[i] = f32_to_bf16_rne(bf16_to_f32(self_u16[i]) + bf16_to_f32(peer_u16[i]));
                }
                return SPULE_OK;
            });
        if (st != SPULE_OK) return st;
        if (hipMemcpy(buf, out_u16.data(), bytes, hipMemcpyHostToDevice) != hipSuccess) {
            hub_->abort();
            return SPULE_ERR_HIP;
        }
        return SPULE_OK;
    }

    SpuleStatus all_reduce_fp32(float* buf, size_t n_elems, void* stream) override {
        return all_reduce_f32_pair(buf, n_elems, nullptr, 0u, false, stream);
    }

    SpuleStatus all_reduce_f32_pair(
        float* buf_a,
        size_t n_a,
        float* buf_b,
        size_t n_b,
        bool use_bf16_wire,
        void* stream) override {
        const size_t total = n_a + n_b;
        if (total == 0u) return SPULE_OK;
        if ((n_a > 0u && !buf_a) || (n_b > 0u && !buf_b)) {
            hub_->abort();
            return SPULE_ERR_INVALID_ARG;
        }
        auto* hip_s = static_cast<hipStream_t>(stream);
        if (hipStreamSynchronize(hip_s) != hipSuccess) {
            hub_->abort();
            return SPULE_ERR_HIP;
        }

        const uint64_t t0 = now_ns();
        std::vector<float> h_a(n_a);
        std::vector<float> h_b(n_b);
        if (n_a > 0u &&
            hipMemcpy(h_a.data(), buf_a, n_a * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
            hub_->abort();
            return SPULE_ERR_HIP;
        }
        if (n_b > 0u &&
            hipMemcpy(h_b.data(), buf_b, n_b * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
            hub_->abort();
            return SPULE_ERR_HIP;
        }

        const size_t wire_bytes = total * (use_bf16_wire ? sizeof(uint16_t) : sizeof(float));
        std::vector<uint8_t> send_b(wire_bytes);
        if (use_bf16_wire) {
            auto* dst = reinterpret_cast<uint16_t*>(send_b.data());
            for (size_t i = 0; i < n_a; ++i) dst[i] = f32_to_bf16_rne(h_a[i]);
            for (size_t i = 0; i < n_b; ++i) dst[n_a + i] = f32_to_bf16_rne(h_b[i]);
        } else {
            auto* dst = reinterpret_cast<float*>(send_b.data());
            if (n_a > 0u) std::memcpy(dst, h_a.data(), n_a * sizeof(float));
            if (n_b > 0u) std::memcpy(dst + n_a, h_b.data(), n_b * sizeof(float));
        }

        const size_t tag = make_op_tag(2u, use_bf16_wire ? 1u : 0u, n_a, n_b);
        const SpuleStatus st = hub_->exchange(
            rank_, tag, std::move(send_b),
            [&](const std::vector<uint8_t>& peer_b) -> SpuleStatus {
                if (peer_b.size() != wire_bytes) return SPULE_ERR_RDMA;
                if (use_bf16_wire) {
                    const auto* src = reinterpret_cast<const uint16_t*>(peer_b.data());
                    // Own partial rounded like the sent one: both ranks get bf16(x0) + bf16(x1).
                    for (size_t i = 0; i < n_a; ++i) h_a[i] = bf16_to_f32(f32_to_bf16_rne(h_a[i])) + bf16_to_f32(src[i]);
                    for (size_t i = 0; i < n_b; ++i) h_b[i] = bf16_to_f32(f32_to_bf16_rne(h_b[i])) + bf16_to_f32(src[n_a + i]);
                } else {
                    const auto* src = reinterpret_cast<const float*>(peer_b.data());
                    for (size_t i = 0; i < n_a; ++i) h_a[i] += src[i];
                    for (size_t i = 0; i < n_b; ++i) h_b[i] += src[n_a + i];
                }
                return SPULE_OK;
            });
        if (st != SPULE_OK) return st;

        if (n_a > 0u &&
            hipMemcpy(buf_a, h_a.data(), n_a * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
            hub_->abort();
            return SPULE_ERR_HIP;
        }
        if (n_b > 0u &&
            hipMemcpy(buf_b, h_b.data(), n_b * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
            hub_->abort();
            return SPULE_ERR_HIP;
        }
        const uint64_t t1 = now_ns();
        stat_ar_calls_.fetch_add(1u, std::memory_order_relaxed);
        stat_ar_bytes_.fetch_add(wire_bytes, std::memory_order_relaxed);
        stat_ar_wait_ns_.fetch_add(t1 - t0, std::memory_order_relaxed);
        return SPULE_OK;
    }

    SpuleStatus all_gather(
        const void* send_buf,
        void* recv_buf,
        size_t bytes_per_rank,
        void* stream) override {
        if (bytes_per_rank == 0u) return SPULE_OK;
        if (!send_buf || !recv_buf) {
            hub_->abort();
            return SPULE_ERR_INVALID_ARG;
        }
        auto* hip_s = static_cast<hipStream_t>(stream);
        if (hipStreamSynchronize(hip_s) != hipSuccess) {
            hub_->abort();
            return SPULE_ERR_HIP;
        }
        std::vector<uint8_t> hs(bytes_per_rank);
        std::vector<uint8_t> hr(bytes_per_rank * 2u);
        if (hipMemcpy(hs.data(), send_buf, bytes_per_rank, hipMemcpyDeviceToHost) != hipSuccess) {
            hub_->abort();
            return SPULE_ERR_HIP;
        }
        const SpuleStatus st = all_gather_host(hs.data(), hr.data(), bytes_per_rank);
        if (st != SPULE_OK) return st;
        if (hipMemcpy(recv_buf, hr.data(), bytes_per_rank * 2u, hipMemcpyHostToDevice) != hipSuccess) {
            hub_->abort();
            return SPULE_ERR_HIP;
        }
        return SPULE_OK;
    }

    SpuleStatus all_gather_host(
        const void* send_buf,
        void* recv_buf,
        size_t bytes_per_rank) override {
        if (bytes_per_rank == 0u) return SPULE_OK;
        if (!send_buf || !recv_buf) {
            hub_->abort();
            return SPULE_ERR_INVALID_ARG;
        }
        const uint64_t t0 = now_ns();
        std::vector<uint8_t> send_b(bytes_per_rank);
        std::memcpy(send_b.data(), send_buf, bytes_per_rank);
        auto* dst_self = static_cast<uint8_t*>(recv_buf) + static_cast<size_t>(rank_) * bytes_per_rank;
        auto* dst_peer =
            static_cast<uint8_t*>(recv_buf) + static_cast<size_t>(1u - rank_) * bytes_per_rank;
        if (dst_self != send_buf) {
            std::memmove(dst_self, send_buf, bytes_per_rank);
        }
        const SpuleStatus st = hub_->exchange(
            rank_, make_op_tag(3u, bytes_per_rank, 0u), std::move(send_b),
            [&](const std::vector<uint8_t>& peer_b) -> SpuleStatus {
                if (peer_b.size() != bytes_per_rank) return SPULE_ERR_RDMA;
                std::memcpy(dst_peer, peer_b.data(), bytes_per_rank);
                return SPULE_OK;
            });
        const uint64_t t1 = now_ns();
        stat_hc_calls_.fetch_add(1u, std::memory_order_relaxed);
        stat_hc_ns_.fetch_add(t1 - t0, std::memory_order_relaxed);
        return st;
    }

    SpuleStatus broadcast_host(void* buf, size_t bytes, uint32_t root_rank) override {
        if (root_rank >= 2u || (bytes > 0u && !buf)) {
            hub_->abort();
            return SPULE_ERR_INVALID_ARG;
        }
        if (bytes == 0u) return SPULE_OK;
        const uint64_t t0 = now_ns();
        std::vector<uint8_t> send_b;
        if (rank_ == root_rank) {
            send_b.resize(bytes);
            std::memcpy(send_b.data(), buf, bytes);
        }
        const SpuleStatus st = hub_->exchange(
            rank_, make_op_tag(4u, root_rank, bytes),
            std::move(send_b),
            [&](const std::vector<uint8_t>& peer_b) -> SpuleStatus {
                if (rank_ != root_rank) {
                    if (peer_b.size() != bytes) return SPULE_ERR_RDMA;
                    std::memcpy(buf, peer_b.data(), bytes);
                }
                return SPULE_OK;
            });
        const uint64_t t1 = now_ns();
        stat_hc_calls_.fetch_add(1u, std::memory_order_relaxed);
        stat_hc_ns_.fetch_add(t1 - t0, std::memory_order_relaxed);
        return st;
    }

    SpuleStatus barrier() override {
        std::vector<uint8_t> empty;
        return hub_->exchange(rank_, make_op_tag(5u, 0u, 0u), std::move(empty),
                              [](const std::vector<uint8_t>&) { return SPULE_OK; });
    }

    void reset_stats() noexcept override {
        stat_ar_calls_.store(0u, std::memory_order_relaxed);
        stat_ar_bytes_.store(0u, std::memory_order_relaxed);
        stat_ar_wait_ns_.store(0u, std::memory_order_relaxed);
        stat_hc_calls_.store(0u, std::memory_order_relaxed);
        stat_hc_ns_.store(0u, std::memory_order_relaxed);
    }

    CommStats stats() const noexcept override {
        CommStats s{};
        s.all_reduce_calls = stat_ar_calls_.load(std::memory_order_relaxed);
        s.all_reduce_bytes = stat_ar_bytes_.load(std::memory_order_relaxed);
        s.all_reduce_wait_ms =
            static_cast<double>(stat_ar_wait_ns_.load(std::memory_order_relaxed)) / 1e6;
        s.host_collective_calls = stat_hc_calls_.load(std::memory_order_relaxed);
        s.host_collective_ms =
            static_cast<double>(stat_hc_ns_.load(std::memory_order_relaxed)) / 1e6;
        return s;
    }

private:
    uint32_t rank_ = 0;
    bool wire_bf16_ = true;
    std::shared_ptr<LocalTwoRankHub> hub_;
    std::atomic<uint64_t> stat_ar_calls_{0};
    std::atomic<uint64_t> stat_ar_bytes_{0};
    std::atomic<uint64_t> stat_ar_wait_ns_{0};
    std::atomic<uint64_t> stat_hc_calls_{0};
    std::atomic<uint64_t> stat_hc_ns_{0};
};

}  // namespace

std::pair<std::unique_ptr<Comm>, std::unique_ptr<Comm>> make_local_two_rank_comms(bool wire_bf16) {
    auto hub = std::make_shared<LocalTwoRankHub>();
    return {
        std::make_unique<LocalTwoRankComm>(0u, wire_bf16, hub),
        std::make_unique<LocalTwoRankComm>(1u, wire_bf16, hub),
    };
}

}  // namespace spule::dist
