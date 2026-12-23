// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include "dist/rdma_comm.hpp"

namespace {

uint16_t host_f32_to_bf16_rne(float v);
float host_bf16_to_f32(uint16_t b);
// BF16 wire: every rank sums bf16(own) + bf16(peer), so the result is bit-identical on both ranks.
inline float bfr(float v) { return host_bf16_to_f32(host_f32_to_bf16_rne(v)); }

uint16_t host_f32_to_bf16_rne(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
        return static_cast<uint16_t>(u >> 16);
    }
    u += 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float host_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

float gen_val(uint32_t rank, uint32_t iter, size_t idx) {
    uint64_t x = (static_cast<uint64_t>(rank + 1u) << 48) ^
                 (static_cast<uint64_t>(iter + 1u) << 24) ^ static_cast<uint64_t>(idx);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    const int32_t s = static_cast<int32_t>(x & 0xFFFFu) - 32768;
    return static_cast<float>(s) / 4096.0f;
}

void usage(const char* prog) {
    std::fprintf(
        stderr,
        "Usage: %s --rank 0|1 --peer <host:port|:port> [--dev <usb4_rdmaX>] [--rails <0|1|2>]\n"
        "          [--host-sync] [--fp32] [--iters <N>] [--graph-iters <N>]\n",
        prog);
}

double now_us() {
    return std::chrono::duration<double, std::micro>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

}  // namespace

int main(int argc, char** argv) {
    spule::dist::RdmaCommConfig cfg{};
    cfg.world_size = 2;
    bool have_rank = false;
    int bench_iters = 500;
    int graph_iters = 200;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--rank") == 0 && i + 1 < argc) {
            cfg.rank = static_cast<uint32_t>(std::atoi(argv[++i]));
            have_rank = true;
        } else if (std::strcmp(argv[i], "--peer") == 0 && i + 1 < argc) {
            cfg.peer = argv[++i];
        } else if (std::strcmp(argv[i], "--dev") == 0 && i + 1 < argc) {
            cfg.device_override = argv[++i];
        } else if (std::strcmp(argv[i], "--rails") == 0 && i + 1 < argc) {
            char* end = nullptr;
            const long v = std::strtol(argv[++i], &end, 10);
            if (!end || *end != '\0' || v < 0 || v > 2) {
                std::fprintf(stderr, "invalid --rails value (expected 0, 1, or 2)\n");
                return 2;
            }
            cfg.rails = static_cast<uint32_t>(v);
        } else if (std::strcmp(argv[i], "--host-sync") == 0) {
            cfg.force_host_sync = true;
        } else if (std::strcmp(argv[i], "--fp32") == 0) {
            cfg.wire_bf16 = false;
        } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            bench_iters = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--graph-iters") == 0 && i + 1 < argc) {
            graph_iters = std::atoi(argv[++i]);
        } else {
            usage(argv[0]);
            return 2;
        }
    }
    if (!have_rank || cfg.peer.empty() || bench_iters <= 0 || graph_iters <= 0) {
        usage(argv[0]);
        return 2;
    }

    if (hipSetDevice(0) != hipSuccess) {
        std::fprintf(stderr, "hipSetDevice(0) failed\n");
        return 1;
    }
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) {
        std::fprintf(stderr, "hipStreamCreate failed\n");
        return 1;
    }

    std::unique_ptr<spule::dist::RdmaComm> comm;
    std::string err;
    const SpuleStatus open_st = spule::dist::make_rdma_comm(cfg, comm, err);
    if (open_st != SPULE_OK) {
        std::fprintf(stderr, "make_rdma_comm failed (%s): %s\n", spule_status_str(open_st), err.c_str());
        (void)hipStreamDestroy(stream);
        return 1;
    }
    std::printf(
        "rank=%u connected dev=%s gid=%d backend=%s wire=%s\n",
        comm->rank(),
        comm->device_name().c_str(),
        comm->gid_index(),
        comm->backend_name(),
        comm->wire_bf16() ? "bf16" : "fp32");
    std::fflush(stdout);

    auto fail = [&](const char* msg) -> int {
        std::fprintf(stderr, "FAIL[rank=%u]: %s\n", comm->rank(), msg);
        comm.reset();
        (void)hipStreamDestroy(stream);
        return 1;
    };

    // 1. Verify host collectives: barrier, all_gather_host (16 B & 512 KiB), broadcast_host.
    if (comm->barrier() != SPULE_OK) return fail("initial barrier");
    {
        uint64_t send_tag[2] = {0x11110000ull + comm->rank(), 0x22220000ull + comm->rank()};
        uint64_t recv_tag[4] = {};
        if (comm->all_gather_host(send_tag, recv_tag, sizeof(send_tag)) != SPULE_OK) {
            return fail("all_gather_host 16B");
        }
        if (recv_tag[0] != 0x11110000ull || recv_tag[1] != 0x22220000ull ||
            recv_tag[2] != 0x11110001ull || recv_tag[3] != 0x22220001ull) {
            return fail("all_gather_host 16B mismatch");
        }

        const size_t n_floats = 131072u;  // 512 KiB (half lm_head vocab)
        std::vector<float> h_s(n_floats), h_r(n_floats * 2u, 0.0f);
        for (size_t i = 0; i < n_floats; ++i) h_s[i] = gen_val(comm->rank(), 77, i);
        if (comm->all_gather_host(h_s.data(), h_r.data(), n_floats * sizeof(float)) != SPULE_OK) {
            return fail("all_gather_host 512KiB");
        }
        for (uint32_t r = 0; r < 2u; ++r) {
            for (size_t i = 0; i < n_floats; ++i) {
                if (h_r[r * n_floats + i] != gen_val(r, 77, i)) {
                    return fail("all_gather_host 512KiB value mismatch");
                }
            }
        }

        uint32_t bcast_val = (comm->rank() == 0u) ? 0xCAFEBABEu : 0u;
        if (comm->broadcast_host(&bcast_val, sizeof(bcast_val), 0u) != SPULE_OK ||
            bcast_val != 0xCAFEBABEu) {
            return fail("broadcast_host 4B");
        }
        if (comm->rank() == 0u) std::printf("PASS host collectives (16B/512KiB all_gather + broadcast)\n");
    }

    // 2. Verify all_reduce_f32_pair correctness (FP32 exact & BF16 RNE exact) across decode + prefill sizes.
    struct TestShape {
        const char* label;
        size_t n_a;
        size_t n_b;
        bool wire_bf16;
    };
    const TestShape shapes[] = {
        {"decode_n1_fp32", 3072, 0, false},
        {"decode_n1_bf16", 3072, 0, true},
        {"decode_n1_pair_fp32", 3072, 768, false},
        {"decode_n1_pair_bf16", 3072, 768, true},
        {"decode_n4_pair_fp32", 4 * 3072, 4 * 768, false},
        {"decode_n4_pair_bf16", 4 * 3072, 4 * 768, true},
        {"prefill_16_bf16_db", 16 * 3072, 0, true},
        {"prefill_48_1chunk", 48 * 3072, 0, true},
        {"prefill_128_bf16", 128 * 3072, 0, true},
        {"prefill_200_bf16", 200 * 3072, 0, true},
        {"prefill_342_4chunk", 342 * 3072, 0, true},
        {"prefill_pair_cross", 170 * 3072, 170 * 768, true},
        {"prefill_350_bf16", 350 * 3072, 0, true},
        {"prefill_512_bf16", 512 * 3072, 0, true},
        {"prefill_512_fp32", 512 * 3072, 0, false},
        {"prefill_8k_bf16", 8192 * 3072, 0, true},
        // NemoChonk-Flash (D 5632, latent 1536): decode rows 1/4/8 (8 rows fill 115 KB of a 128 KiB
        // doorbell slot on the BF16 wire), a prefill chunk of 8192 rows.
        {"flash_n1_bf16", 5632, 0, true},
        {"flash_n1_pair_bf16", 5632, 1536, true},
        {"flash_n4_pair_fp32", 4 * 5632, 4 * 1536, false},
        {"flash_n4_pair_bf16", 4 * 5632, 4 * 1536, true},
        {"flash_n8_pair_bf16", 8 * 5632, 8 * 1536, true},
        {"flash_prefill_200_pair", 200 * 5632, 200 * 1536, true},
        {"flash_prefill_8k_bf16", 8192 * 5632, 0, true},
    };
    const size_t max_n_a = 8192u * 5632u;
    const size_t max_n_b = 200u * 1536u;
    float* d_a = nullptr;
    float* d_b = nullptr;
    if (hipMalloc(&d_a, max_n_a * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_b, max_n_b * sizeof(float)) != hipSuccess) {
        return fail("hipMalloc d_a/d_b");
    }

    for (const auto& sh : shapes) {
        std::vector<float> h_a(sh.n_a), h_b(sh.n_b);
        for (size_t i = 0; i < sh.n_a; ++i) h_a[i] = gen_val(comm->rank(), 11, i);
        for (size_t i = 0; i < sh.n_b; ++i) h_b[i] = gen_val(comm->rank(), 22, i);
        if (hipMemcpy(d_a, h_a.data(), sh.n_a * sizeof(float), hipMemcpyHostToDevice) != hipSuccess ||
            (sh.n_b > 0 &&
             hipMemcpy(d_b, h_b.data(), sh.n_b * sizeof(float), hipMemcpyHostToDevice) != hipSuccess)) {
            return fail("H2D copy");
        }
        if (comm->all_reduce_f32_pair(d_a, sh.n_a, sh.n_b ? d_b : nullptr, sh.n_b, sh.wire_bf16, stream) !=
            SPULE_OK) {
            return fail("all_reduce_f32_pair launch");
        }
        if (hipStreamSynchronize(stream) != hipSuccess || comm->check_device_error() != SPULE_OK) {
            return fail("all_reduce_f32_pair sync/device error");
        }
        std::vector<float> got_a(sh.n_a), got_b(sh.n_b);
        if (hipMemcpy(got_a.data(), d_a, sh.n_a * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess ||
            (sh.n_b > 0 &&
             hipMemcpy(got_b.data(), d_b, sh.n_b * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess)) {
            return fail("D2H copy");
        }
        double max_err = 0.0;
        const uint32_t peer = 1u - comm->rank();
        for (size_t i = 0; i < sh.n_a; ++i) {
            const float pv = gen_val(peer, 11, i);
            const float exp_v = sh.wire_bf16 ? bfr(h_a[i]) + bfr(pv) : h_a[i] + pv;
            max_err = std::max(max_err, std::fabs(static_cast<double>(got_a[i]) - static_cast<double>(exp_v)));
        }
        for (size_t i = 0; i < sh.n_b; ++i) {
            const float pv = gen_val(peer, 22, i);
            const float exp_v = sh.wire_bf16 ? bfr(h_b[i]) + bfr(pv) : h_b[i] + pv;
            max_err = std::max(max_err, std::fabs(static_cast<double>(got_b[i]) - static_cast<double>(exp_v)));
        }
        if (max_err != 0.0) {
            std::fprintf(stderr, "FAIL %s max_err=%.3e\n", sh.label, max_err);
            return fail("all_reduce_f32_pair bit mismatch");
        }
        if (comm->rank() == 0u) {
            std::printf("PASS %-20s (n_a=%zu n_b=%zu wire=%s bit-exact)\n",
                        sh.label, sh.n_a, sh.n_b, sh.wire_bf16 ? "bf16" : "fp32");
        }
    }

    // 2b. Verify async cross-stream back-to-back AllReduces (both doorbell and multi-chunk host-QP)
    // without intervening hipStreamSynchronize, interleaved with host collectives.
    {
        hipStream_t stream2 = nullptr;
        if (hipStreamCreate(&stream2) != hipSuccess) return fail("hipStreamCreate stream2");
        const size_t n_db_a = 16u * 3072u;   // 96 KiB BF16 (doorbell)
        const size_t n_db_b = 16u * 768u;    // 24 KiB BF16 (doorbell)
        const size_t n_lg_a = 200u * 3072u;  // 1.2 MiB BF16 (3 host chunks)
        const size_t n_lg_b = 170u * 768u;   // 255 KiB BF16 (1 host chunk)
        std::vector<float> h_a(n_lg_a), h_b(n_lg_b), g_a(n_lg_a), g_b(n_lg_b);
        for (size_t i = 0; i < n_lg_a; ++i) h_a[i] = gen_val(comm->rank(), 301, i);
        for (size_t i = 0; i < n_lg_b; ++i) h_b[i] = gen_val(comm->rank(), 302, i);
        if (hipMemcpy(d_a, h_a.data(), n_lg_a * sizeof(float), hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(d_b, h_b.data(), n_lg_b * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
            (void)hipStreamDestroy(stream2);
            return fail("2-stream H2D");
        }
        // Back-to-back cross-stream doorbell (tests ev_doorbell_order_ serialization), then
        // back-to-back cross-stream host-QP, then immediate barrier + all_gather_host.
        if (comm->all_reduce_f32_pair(d_a, n_db_a, nullptr, 0, true, stream) != SPULE_OK ||
            comm->all_reduce_f32_pair(d_b, n_db_b, nullptr, 0, true, stream2) != SPULE_OK ||
            comm->all_reduce_f32_pair(d_a, n_lg_a, nullptr, 0, true, stream) != SPULE_OK ||
            comm->all_reduce_f32_pair(d_b, n_lg_b, nullptr, 0, true, stream2) != SPULE_OK ||
            comm->barrier() != SPULE_OK) {
            (void)hipStreamDestroy(stream2);
            return fail("2-stream interleaved all_reduce");
        }
        uint64_t tag_s = 0x55AA0000ull + comm->rank();
        uint64_t tag_r[2] = {};
        if (comm->all_gather_host(&tag_s, tag_r, sizeof(tag_s)) != SPULE_OK ||
            tag_r[0] != 0x55AA0000ull || tag_r[1] != 0x55AA0001ull ||
            hipStreamSynchronize(stream) != hipSuccess ||
            hipStreamSynchronize(stream2) != hipSuccess ||
            comm->check_device_error() != SPULE_OK) {
            (void)hipStreamDestroy(stream2);
            return fail("2-stream interleaved sync/gather");
        }
        (void)hipStreamDestroy(stream2);
        if (hipMemcpy(g_a.data(), d_a, n_lg_a * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(g_b.data(), d_b, n_lg_b * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
            return fail("2-stream D2H");
        }
        const uint32_t peer = 1u - comm->rank();
        for (size_t i = 0; i < n_lg_a; ++i) {
            float x = h_a[i], y = gen_val(peer, 301, i);
            if (i < n_db_a) {
                const float xw = host_bf16_to_f32(host_f32_to_bf16_rne(x));
                const float yw = host_bf16_to_f32(host_f32_to_bf16_rne(y));
                x = xw + yw;
                y = yw + xw;
            }
            const float exp_v = bfr(x) + bfr(y);
            if (g_a[i] != exp_v) return fail("2-stream d_a mismatch");
        }
        for (size_t i = 0; i < n_lg_b; ++i) {
            float x = h_b[i], y = gen_val(peer, 302, i);
            if (i < n_db_b) {
                const float xw = host_bf16_to_f32(host_f32_to_bf16_rne(x));
                const float yw = host_bf16_to_f32(host_f32_to_bf16_rne(y));
                x = xw + yw;
                y = yw + xw;
            }
            const float exp_v = bfr(x) + bfr(y);
            if (g_b[i] != exp_v) return fail("2-stream d_b mismatch");
        }
        if (comm->rank() == 0u) {
            std::printf("PASS 2-stream async doorbell + host-QP + host-collective interleaving (bit-exact)\n");
        }
    }

    // 2c. Multi-chunk AllReduces separated only by barriers (one of them back to back), on two
    // streams and without stream syncs: a barrier's exchange must not let the peer overwrite a
    // receive slot whose (streamed) unpack is still running.
    {
        hipStream_t stream2 = nullptr;
        if (hipStreamCreate(&stream2) != hipSuccess) return fail("hipStreamCreate stream2 (barrier)");
        const size_t n1 = 200u * 3072u;  // 1.2 MiB BF16: 3 host chunks
        const size_t n2 = 150u * 3072u;  // 0.9 MiB BF16: 2 host chunks
        const size_t n3 = 180u * 3072u;  // 1.05 MiB BF16: 3 host chunks
        const size_t ns[3] = {n1, n2, n3};
        float* ds[3] = {d_a, d_a + n1, d_a + n1 + n2};
        std::vector<float> hs[3];
        for (int k = 0; k < 3; ++k) {
            hs[k].resize(ns[k]);
            for (size_t i = 0; i < ns[k]; ++i) hs[k][i] = gen_val(comm->rank(), 401 + k, i);
            if (hipMemcpy(ds[k], hs[k].data(), ns[k] * sizeof(float), hipMemcpyHostToDevice) !=
                hipSuccess) {
                (void)hipStreamDestroy(stream2);
                return fail("barrier-interleave H2D");
            }
        }
        if (comm->all_reduce_f32_pair(ds[0], n1, nullptr, 0, true, stream) != SPULE_OK ||
            comm->barrier() != SPULE_OK ||
            comm->all_reduce_f32_pair(ds[1], n2, nullptr, 0, true, stream) != SPULE_OK ||
            comm->barrier() != SPULE_OK || comm->barrier() != SPULE_OK ||
            comm->all_reduce_f32_pair(ds[2], n3, nullptr, 0, true, stream2) != SPULE_OK ||
            comm->barrier() != SPULE_OK) {
            (void)hipStreamDestroy(stream2);
            return fail("barrier-interleaved all_reduce");
        }
        if (hipStreamSynchronize(stream) != hipSuccess ||
            hipStreamSynchronize(stream2) != hipSuccess ||
            comm->check_device_error() != SPULE_OK) {
            (void)hipStreamDestroy(stream2);
            return fail("barrier-interleaved sync");
        }
        (void)hipStreamDestroy(stream2);
        const uint32_t peer = 1u - comm->rank();
        for (int k = 0; k < 3; ++k) {
            std::vector<float> g(ns[k]);
            if (hipMemcpy(g.data(), ds[k], ns[k] * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
                return fail("barrier-interleave D2H");
            }
            for (size_t i = 0; i < ns[k]; ++i) {
                const float y = gen_val(peer, 401 + k, i);
                const float exp_v = bfr(hs[k][i]) + bfr(y);
                if (g[i] != exp_v) return fail("barrier-interleaved mismatch");
            }
        }
        if (comm->rank() == 0u) {
            std::printf("PASS multi-chunk AllReduce + barrier interleaving on 2 streams (bit-exact)\n");
        }
    }

    // 3. Verify HIP-Graph capture + multi-replay (8 back-to-back AllReduces in ONE hipGraphExec_t),
    //    for Nano verify rows (4 x 3072 + 4 x 768) and Flash verify rows (8 x 5632 + 8 x 1536 on the BF16
    //    wire, 4 rows on the FP32 wire: both just below the 128 KiB doorbell slot).
    for (int graph_shape = 0; graph_shape < 2 && comm->supports_graph_capture(); ++graph_shape) {
        const bool bf16 = comm->wire_bf16();
        const size_t flash_rows = bf16 ? 8u : 4u;
        const size_t na = graph_shape == 0 ? 4u * 3072u : flash_rows * 5632u;
        const size_t nb = graph_shape == 0 ? 4u * 768u : flash_rows * 1536u;
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        if (hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) != hipSuccess) {
            return fail("hipStreamBeginCapture");
        }
        for (int k = 0; k < 8; ++k) {
            if (comm->all_reduce_f32_pair(d_a, na, d_b, nb, bf16, stream) != SPULE_OK) {
                (void)hipStreamEndCapture(stream, &graph);
                return fail("graph capture all_reduce_f32_pair");
            }
        }
        if (hipStreamEndCapture(stream, &graph) != hipSuccess ||
            hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != hipSuccess) {
            return fail("hipGraphInstantiate");
        }
        (void)hipGraphDestroy(graph);

        std::vector<float> h_a(na), h_b(nb), got_a(na), got_b(nb);
        for (int it = 0; it < graph_iters; ++it) {
            for (size_t i = 0; i < na; ++i) h_a[i] = gen_val(comm->rank(), static_cast<uint32_t>(it + 100), i);
            for (size_t i = 0; i < nb; ++i) h_b[i] = gen_val(comm->rank(), static_cast<uint32_t>(it + 500), i);
            if (hipMemcpyAsync(d_a, h_a.data(), na * sizeof(float), hipMemcpyHostToDevice, stream) != hipSuccess ||
                hipMemcpyAsync(d_b, h_b.data(), nb * sizeof(float), hipMemcpyHostToDevice, stream) != hipSuccess ||
                hipGraphLaunch(exec, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess ||
                comm->check_device_error() != SPULE_OK) {
                (void)hipGraphExecDestroy(exec);
                return fail("graph replay failed");
            }
            if (it == 0 || it == graph_iters - 1 || (it % 50) == 0) {
                if (hipMemcpy(got_a.data(), d_a, na * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess ||
                    hipMemcpy(got_b.data(), d_b, nb * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
                    (void)hipGraphExecDestroy(exec);
                    return fail("graph replay D2H");
                }
                // After 8 sequential AllReduces of (a0, a1):
                // Each step does a_r <- w(a_r) + w(a_{1-r}), w = bf16 rounding on a BF16 wire. Exact.
                const uint32_t peer = 1u - comm->rank();
                auto sim8 = [&](float self_v, float peer_v) {
                    float x = self_v;
                    float y = peer_v;
                    for (int k = 0; k < 8; ++k) {
                        const float x_w = bf16 ? host_bf16_to_f32(host_f32_to_bf16_rne(x)) : x;
                        const float y_w = bf16 ? host_bf16_to_f32(host_f32_to_bf16_rne(y)) : y;
                        const float nx = x_w + y_w;
                        const float ny = y_w + x_w;
                        x = nx;
                        y = ny;
                    }
                    return x;
                };
                for (size_t i = 0; i < na; ++i) {
                    const float exp_v = sim8(h_a[i], gen_val(peer, static_cast<uint32_t>(it + 100), i));
                    if (got_a[i] != exp_v) {
                        std::fprintf(stderr, "FAIL graph replay it=%d a[%zu] got=%.6f exp=%.6f\n",
                                     it, i, got_a[i], exp_v);
                        (void)hipGraphExecDestroy(exec);
                        return fail("graph replay value mismatch");
                    }
                }
                for (size_t i = 0; i < nb; ++i) {
                    const float exp_v = sim8(h_b[i], gen_val(peer, static_cast<uint32_t>(it + 500), i));
                    if (got_b[i] != exp_v) {
                        std::fprintf(stderr, "FAIL graph replay it=%d b[%zu] got=%.6f exp=%.6f\n",
                                     it, i, got_b[i], exp_v);
                        (void)hipGraphExecDestroy(exec);
                        return fail("graph replay value mismatch");
                    }
                }
            }
        }
        (void)hipGraphExecDestroy(exec);
        if (comm->rank() == 0u) {
            std::printf("PASS HIP-Graph replay %s (%d iters x 8 back-to-back AllReduces = %d ops bit-exact)\n",
                        graph_shape == 0 ? "nano 4 rows" : "flash", graph_iters, graph_iters * 8);
        }
    }

    // 4. Latency & bandwidth microbenchmarks (matched to NemoChonk decode & prefill).
    if (comm->barrier() != SPULE_OK) return fail("pre-bench barrier");
    struct BenchCase {
        const char* label;
        size_t n_a;
        size_t n_b;
        bool wire_bf16;
        int iters;
    };
    const BenchCase benches[] = {
        {"6KiB_decode_n1_bf16", 3072, 0, true, bench_iters},
        {"7.5KiB_me_pair_n1_bf16", 3072, 768, true, bench_iters},
        {"24KiB_decode_n4_bf16", 4 * 3072, 0, true, bench_iters},
        {"30KiB_me_pair_n4_bf16", 4 * 3072, 4 * 768, true, bench_iters},
        {"12KiB_decode_n1_fp32", 3072, 0, false, bench_iters},
        {"60KiB_me_pair_n4_fp32", 4 * 3072, 4 * 768, false, bench_iters},
        {"3MiB_prefill_512_bf16", 512 * 3072, 0, true, 40},
        {"12MiB_prefill_8k_lat", 8192 * 768, 0, true, 16},
        {"48MiB_prefill_8k_bf16", 8192 * 3072, 0, true, 10},
    };
    for (const auto& b : benches) {
        // Warmup
        for (int w = 0; w < 10; ++w) {
            if (comm->all_reduce_f32_pair(d_a, b.n_a, b.n_b ? d_b : nullptr, b.n_b, b.wire_bf16, stream) !=
                SPULE_OK) {
                return fail("bench warmup");
            }
        }
        if (hipStreamSynchronize(stream) != hipSuccess || comm->barrier() != SPULE_OK) {
            return fail("bench warmup sync");
        }

        // Measure batched inside a single HIP graph (if doorbell & decode size) to reflect real 72-call decode!
        const size_t wire_bytes = (b.n_a + b.n_b) * (b.wire_bf16 ? 2u : 4u);
        if (comm->supports_graph_capture() && wire_bytes <= 128u * 1024u) {
            constexpr int kBatch = 32;
            hipGraph_t g = nullptr;
            hipGraphExec_t ex = nullptr;
            if (hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) != hipSuccess) {
                return fail("bench capture");
            }
            for (int k = 0; k < kBatch; ++k) {
                if (comm->all_reduce_f32_pair(
                        d_a, b.n_a, b.n_b ? d_b : nullptr, b.n_b, b.wire_bf16, stream) != SPULE_OK) {
                    (void)hipStreamEndCapture(stream, &g);
                    return fail("bench capture op");
                }
            }
            if (hipStreamEndCapture(stream, &g) != hipSuccess ||
                hipGraphInstantiate(&ex, g, nullptr, nullptr, 0) != hipSuccess) {
                return fail("bench instantiate");
            }
            (void)hipGraphDestroy(g);
            const int reps = std::max(5, b.iters / kBatch);
            std::vector<double> per_op_us;
            per_op_us.reserve(reps);
            if (comm->barrier() != SPULE_OK) {
                (void)hipGraphExecDestroy(ex);
                return fail("bench pre-graph barrier");
            }
            comm->reset_stats();
            for (int r = 0; r < reps; ++r) {
                const double t0 = now_us();
                if (hipGraphLaunch(ex, stream) != hipSuccess || hipStreamSynchronize(stream) != hipSuccess ||
                    comm->check_device_error() != SPULE_OK) {
                    (void)hipGraphExecDestroy(ex);
                    return fail("bench graph launch");
                }
                per_op_us.push_back((now_us() - t0) / static_cast<double>(kBatch));
            }
            (void)hipGraphExecDestroy(ex);
            std::sort(per_op_us.begin(), per_op_us.end());
            const double p50 = per_op_us[per_op_us.size() / 2];
            const double p95 = per_op_us[(per_op_us.size() * 95) / 100];
            const auto st = comm->stats();
            const double proxy_us =
                st.all_reduce_calls ? (st.all_reduce_wait_ms * 1000.0 / st.all_reduce_calls) : 0.0;
            if (comm->rank() == 0u) {
                std::printf(
                    "BENCH %-24s wire=%7zuB | graph_p50=%6.2f us  p95=%6.2f us  proxy_mean=%6.2f us "
                    "(recv %6.2f send %6.2f)  72x=%5.2f ms\n",
                    b.label, wire_bytes, p50, p95, proxy_us,
                    st.all_reduce_doorbell_calls ? st.all_reduce_recv_ms * 1000.0 / st.all_reduce_doorbell_calls : 0.0,
                    st.all_reduce_doorbell_calls ? st.all_reduce_send_ms * 1000.0 / st.all_reduce_doorbell_calls : 0.0,
                    p50 * 72.0 / 1000.0);
            }
        } else {
            std::vector<double> lat_us;
            lat_us.reserve(b.iters);
            for (int r = 0; r < b.iters; ++r) {
                const double t0 = now_us();
                if (comm->all_reduce_f32_pair(
                        d_a, b.n_a, b.n_b ? d_b : nullptr, b.n_b, b.wire_bf16, stream) != SPULE_OK ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return fail("bench hostsync");
                }
                lat_us.push_back(now_us() - t0);
            }
            std::sort(lat_us.begin(), lat_us.end());
            const double p50 = lat_us[lat_us.size() / 2];
            const double p95 = lat_us[(lat_us.size() * 95) / 100];
            const double gbps = (static_cast<double>(wire_bytes) * 8.0) / (p50 * 1000.0);
            if (comm->rank() == 0u) {
                std::printf(
                    "BENCH %-24s wire=%7zuB | sync_p50=%7.2f us  p95=%7.2f us  unidir=%5.2f Gb/s\n",
                    b.label, wire_bytes, p50, p95, gbps);
            }
        }
    }

    (void)comm->barrier();
    (void)hipFree(d_a);
    (void)hipFree(d_b);
    comm.reset();
    (void)hipStreamDestroy(stream);
    std::printf("test_rdma_comm[rank=%u]: PASS\n", cfg.rank);
    return 0;
}
