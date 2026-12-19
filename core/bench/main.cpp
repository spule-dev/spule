// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <cstdio>
#include <cstring>

#include "spule_api.h"

namespace {

constexpr double kBytesPerGiB = 1024.0 * 1024.0 * 1024.0;

void print_usage(const char* prog) {
    std::fprintf(stderr, "Usage: %s [--probe] [--hip-selftest]\n", prog);
}

int run_probe() {
    const uint32_t ver = spule_api_version();
    std::printf(
        "spule_core_bench: api_version=%u.%u.%u (0x%08x)\n",
        (ver >> 16) & 0xFFFFu,
        (ver >> 8) & 0xFFu,
        ver & 0xFFu,
        ver);

    SpuleDeviceInfo dev{};
    SpuleStatus st = spule_probe_device(&dev);
    if (st != SPULE_OK) {
        std::fprintf(stderr, "spule_probe_device failed: %s\n", spule_status_str(st));
        return 1;
    }

    std::printf(
        "device: count=%u active=%d name=\"%s\" arch=\"%s\" cus=%u warp=%u "
        "total=%.2f GiB free=%.2f GiB hip=%u rdma=%u\n",
        dev.device_count,
        dev.active_device,
        dev.device_name,
        dev.gcn_arch_name,
        dev.compute_units,
        dev.warp_size,
        static_cast<double>(dev.total_memory_bytes) / kBytesPerGiB,
        static_cast<double>(dev.free_memory_bytes) / kBytesPerGiB,
        static_cast<unsigned>(dev.has_hip),
        static_cast<unsigned>(dev.has_rdma));

    SpuleEngineConfig cfg{};
    spule_engine_config_init(&cfg);
    cfg.model_path = "stub://m0";
    cfg.max_context = 4096;

    SpuleEngine* engine = nullptr;
    st = spule_open(&cfg, &engine);
    if (st != SPULE_OK) {
        std::fprintf(stderr, "spule_open(stub://m0) failed: %s\n", spule_status_str(st));
        return 1;
    }

    SpuleEngineInfo info{};
    st = spule_info(engine, &info);
    if (st != SPULE_OK) {
        std::fprintf(stderr, "spule_info failed: %s\n", spule_status_str(st));
        spule_close(engine);
        return 1;
    }

    std::printf(
        "stub: model_name=\"%s\" model_type=\"%s\" vocab_size=%u max_context=%u world_size=%u\n",
        info.model_name,
        info.model_type,
        info.vocab_size,
        info.max_context,
        info.world_size);

    SpuleSession* s1 = nullptr;
    SpuleSession* s2 = nullptr;
    if (spule_session_create(engine, &s1) != SPULE_OK ||
        spule_session_fork(engine, s1, &s2) != SPULE_OK ||
        spule_session_reset(s2) != SPULE_OK) {
        std::fprintf(stderr, "stub session lifecycle failed\n");
        spule_session_destroy(s2);
        spule_session_destroy(s1);
        spule_close(engine);
        return 1;
    }

    spule_session_destroy(s2);
    spule_session_destroy(s1);
    spule_close(engine);
    std::printf("stub lifecycle: ok\n");
    return 0;
}

int run_hip_selftest() {
    uint32_t magic = 0;
    const SpuleStatus st = spule_hip_selftest(&magic);
    if (st != SPULE_OK || magic != SPULE_HIP_SELFTEST_MAGIC) {
        std::fprintf(
            stderr,
            "hip selftest failed: status=%s magic=0x%08x (expected 0x%08x)\n",
            spule_status_str(st),
            magic,
            SPULE_HIP_SELFTEST_MAGIC);
        return 1;
    }
    std::printf("hip selftest: ok (magic=0x%08x)\n", magic);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool do_probe = false;
    bool do_selftest = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--probe") == 0) {
            do_probe = true;
        } else if (std::strcmp(argv[i], "--hip-selftest") == 0) {
            do_selftest = true;
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    if (!do_probe && !do_selftest) {
        do_probe = true;
    }

    if (do_probe && run_probe() != 0) {
        return 1;
    }
    if (do_selftest && run_hip_selftest() != 0) {
        return 1;
    }
    return 0;
}
