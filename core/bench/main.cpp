// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>

#include "loader/exl3_loader.hpp"
#include "loader/expert_bank_packer.hpp"
#include "loader/hf_config.hpp"
#include "loader/safetensors_mmap.hpp"
#include "spule_api.h"

namespace {

constexpr double kBytesPerGiB = 1024.0 * 1024.0 * 1024.0;
constexpr double kBytesPerMiB = 1024.0 * 1024.0;

void print_usage(const char* prog) {
    std::fprintf(
        stderr,
        "Usage: %s [--probe] [--hip-selftest] [--inspect-model <dir>] [--pack-one-moe]\n",
        prog);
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

int run_inspect_model(const std::string& model_dir, bool pack_one_moe) {
    using Clock = std::chrono::steady_clock;
    auto ms_since = [](Clock::time_point t0, Clock::time_point t1) {
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    std::string err;
    const auto t0 = Clock::now();

    spule::loader::HfModelConfig cfg;
    if (!spule::loader::load_hf_config(model_dir, cfg, err)) {
        std::fprintf(stderr, "load_hf_config failed: %s\n", err.c_str());
        return 1;
    }
    const auto t1 = Clock::now();

    spule::loader::SafetensorsArchive archive;
    if (!archive.open(model_dir, err)) {
        std::fprintf(stderr, "SafetensorsArchive::open failed: %s\n", err.c_str());
        return 1;
    }
    const auto t2 = Clock::now();

    spule::loader::Exl3ModelInventory inv;
    if (!spule::loader::build_exl3_inventory(archive, inv, err)) {
        std::fprintf(stderr, "build_exl3_inventory failed: %s\n", err.c_str());
        return 1;
    }
    const auto t3 = Clock::now();

    std::printf(
        "inspect-model: type=\"%s\" vocab=%u hidden=%u layers=%u max_ctx=%u "
        "experts=%u topk=%u pattern=\"%s\"\n",
        cfg.model_type.c_str(),
        cfg.vocab_size,
        cfg.hidden_size,
        cfg.num_hidden_layers,
        cfg.max_position_embeddings,
        cfg.num_routed_experts,
        cfg.num_experts_per_tok,
        cfg.hybrid_layer_pattern.c_str());
    std::printf(
        "quant: present=%d method=\"%s\" ver=\"%s\" bits=%.2f head=%d vision=%d mtp=%d codebook=\"%s\" out_scales=\"%s\"\n",
        static_cast<int>(cfg.quant.present),
        cfg.quant.quant_method.c_str(),
        cfg.quant.version.c_str(),
        cfg.quant.bits,
        cfg.quant.head_bits,
        cfg.quant.vision_bits,
        cfg.quant.mtp_bits,
        cfg.quant.codebook.c_str(),
        cfg.quant.out_scales.c_str());
    std::printf(
        "timing: config=%.2f ms mmap+parse=%.2f ms inventory=%.2f ms total=%.2f ms\n",
        ms_since(t0, t1),
        ms_since(t1, t2),
        ms_since(t2, t3),
        ms_since(t0, t3));
    std::printf(
        "archive: shards=%zu tensors=%zu mapped=%.2f GiB\n",
        archive.shard_count(),
        inv.total_tensors,
        static_cast<double>(archive.total_mapped_bytes()) / kBytesPerGiB);

    std::map<uint16_t, size_t> dense_by_k;
    for (const auto& lin : inv.dense_linears) {
        dense_by_k[lin.bits]++;
    }
    std::printf("dense_exl3_linears: %zu", inv.dense_linears.size());
    for (const auto& [k, cnt] : dense_by_k) {
        std::printf(" [K=%u:%zu]", static_cast<unsigned>(k), cnt);
    }
    std::printf("\n");

    std::printf("quantized_embeddings: %zu\n", inv.embeddings.size());
    for (const auto& es : inv.embeddings) {
        std::printf(
            "  embed \"%s\": vocab=%u hidden=%u groups=%u group_size=%u stride_i16=%u bits=%u bytes=%.2f MiB\n",
            es.prefix.c_str(),
            es.vocab_size,
            es.hidden_size,
            es.groups,
            es.group_size,
            es.stride_i16,
            es.bits,
            static_cast<double>(es.trellis->nbytes + es.signs->nbytes) / kBytesPerMiB);
    }

    std::printf("expert_groups: %zu\n", inv.expert_groups.size());
    size_t shared_suh_count = 0;
    for (size_t gi = 0; gi < inv.expert_groups.size(); ++gi) {
        const auto& grp = inv.expert_groups[gi];
        spule::loader::ExpertBankLayout layout;
        if (!spule::loader::compute_expert_bank_layout(grp, layout, err)) {
            std::fprintf(stderr, "compute_expert_bank_layout failed: %s\n", err.c_str());
            return 1;
        }
        if (layout.shared_suh) {
            ++shared_suh_count;
        }
        if (gi < 4 || gi + 2 >= inv.expert_groups.size()) {
            std::printf(
                "  group[%zu] \"%s.%s\": experts=%u shape=[%u->%u] bits=%u..%u shared_suh=%d trellis=%.2f MiB\n",
                gi,
                grp.layer_prefix.c_str(),
                grp.proj_name.c_str(),
                layout.num_experts,
                layout.input_dim,
                layout.output_dim,
                static_cast<unsigned>(layout.min_bits),
                static_cast<unsigned>(layout.max_bits),
                static_cast<int>(layout.shared_suh),
                static_cast<double>(layout.total_trellis_bytes) / kBytesPerMiB);
        }
    }
    std::printf(
        "expert_groups_summary: total=%zu shared_suh=%zu\n",
        inv.expert_groups.size(),
        shared_suh_count);
    std::printf("companion_tensors: %zu\n", inv.companions.size());

    if (pack_one_moe && !inv.expert_groups.empty()) {
        // Pack first layer's expert groups sharing the same layer_prefix (e.g. w1 + w2).
        const std::string target_layer = inv.expert_groups[0].layer_prefix;
        hipStream_t stream = nullptr;
        if (hipStreamCreate(&stream) != hipSuccess) {
            std::fprintf(stderr, "hipStreamCreate failed\n");
            return 1;
        }
        double total_pack_ms = 0.0;
        uint64_t total_pack_bytes = 0;
        for (const auto& grp : inv.expert_groups) {
            if (grp.layer_prefix != target_layer) {
                continue;
            }
            const auto tp0 = Clock::now();
            spule::loader::ExpertBankGpu bank;
            if (!spule::loader::pack_expert_bank_to_gpu(grp, stream, bank, err)) {
                std::fprintf(stderr, "pack_expert_bank_to_gpu failed: %s\n", err.c_str());
                (void)hipStreamDestroy(stream);
                return 1;
            }
            const auto tp1 = Clock::now();
            const double dt = ms_since(tp0, tp1);
            const uint64_t bytes = bank.layout.total_trellis_bytes + bank.layout.total_suh_bytes +
                                   bank.layout.total_svh_bytes;
            total_pack_ms += dt;
            total_pack_bytes += bytes;
            std::printf(
                "pack-one-moe: \"%s.%s\" %.2f MiB in %.2f ms (%.2f GiB/s) shared_suh=%d\n",
                grp.layer_prefix.c_str(),
                grp.proj_name.c_str(),
                static_cast<double>(bytes) / kBytesPerMiB,
                dt,
                (static_cast<double>(bytes) / kBytesPerGiB) / (dt / 1000.0),
                static_cast<int>(bank.layout.shared_suh));
        }
        std::printf(
            "pack-one-moe total: layer=\"%s\" %.2f MiB in %.2f ms (%.2f GiB/s)\n",
            target_layer.c_str(),
            static_cast<double>(total_pack_bytes) / kBytesPerMiB,
            total_pack_ms,
            (static_cast<double>(total_pack_bytes) / kBytesPerGiB) / (total_pack_ms / 1000.0));
        (void)hipStreamDestroy(stream);
    }

    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool do_probe = false;
    bool do_selftest = false;
    bool pack_one_moe = false;
    std::string inspect_model_dir;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--probe") == 0) {
            do_probe = true;
        } else if (std::strcmp(argv[i], "--hip-selftest") == 0) {
            do_selftest = true;
        } else if (std::strcmp(argv[i], "--pack-one-moe") == 0) {
            pack_one_moe = true;
        } else if (std::strcmp(argv[i], "--inspect-model") == 0 && i + 1 < argc) {
            inspect_model_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    if (!do_probe && !do_selftest && inspect_model_dir.empty()) {
        do_probe = true;
    }

    if (do_probe && run_probe() != 0) {
        return 1;
    }
    if (do_selftest && run_hip_selftest() != 0) {
        return 1;
    }
    if (!inspect_model_dir.empty() && run_inspect_model(inspect_model_dir, pack_one_moe) != 0) {
        return 1;
    }
    return 0;
}
