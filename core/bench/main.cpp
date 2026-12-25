// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "loader/exl3_loader.hpp"
#include "loader/expert_bank_packer.hpp"
#include "loader/hf_config.hpp"
#include "loader/model_archive.hpp"
#include "loader/safetensors_mmap.hpp"
#include "spule_api.h"

namespace {

constexpr double kBytesPerGiB = 1024.0 * 1024.0 * 1024.0;
constexpr double kBytesPerMiB = 1024.0 * 1024.0;

void print_usage(const char* prog) {
    std::fprintf(
        stderr,
        "Usage: %s [--probe] [--hip-selftest] [--inspect-model <dir>] [--pack-one-moe]\n"
        "          [--run-model <dir>] [--prompt-tokens <csv>] [--prompt-file <path>] [--prefill-len <N>]\n"
        "          [--max-tokens <N>] [--max-context <N>] [--mtp <drafts>] [--prefix-cache-len <N>]\n"
        "          [--eos-token <id>] [--kv-fp16] [--verify-mtp] [--test-fork] [--test-prefix-fork K[,K]] [--test-reseed]\n"
        "          [--test-stop] [--temperature <T>] [--min-p <P>] [--top-k <K>] [--top-p <P>]\n"
        "          [--seed <S>] [--disk-cache-dir <dir>] [--test-snapshot]\n"
        "          [--enable-vision] [--image-ppm <path>]\n"
        "          [--world-size <1|2>] [--rank <0|1>] [--rdma-peer <host:port|:port>]\n"
        "          [--rdma-rails <N>] [--worker] [--repeat <N>]\n",
        prog);
}

// Sampling flags must parse completely: no sign, no leading space, no trailing junk, in range.
bool parse_flag_float(const char* name, const char* arg, float max_value, float& out) {
    if (arg[0] == '\0' || std::isspace(static_cast<unsigned char>(arg[0])) || arg[0] == '-' ||
        arg[0] == '+') {
        std::fprintf(stderr, "Invalid %s: %s\n", name, arg);
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const float val = std::strtof(arg, &end);
    if (errno == ERANGE || end == arg || *end != '\0' || !std::isfinite(val) || val > max_value) {
        std::fprintf(stderr, "Invalid %s: %s\n", name, arg);
        return false;
    }
    out = val;
    return true;
}

bool parse_flag_u64(const char* name, const char* arg, uint64_t max_value, uint64_t& out) {
    if (arg[0] == '\0' || std::isspace(static_cast<unsigned char>(arg[0])) || arg[0] == '-' ||
        arg[0] == '+') {
        std::fprintf(stderr, "Invalid %s: %s\n", name, arg);
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long val = std::strtoull(arg, &end, 10);
    if (errno == ERANGE || end == arg || *end != '\0' ||
        val > static_cast<unsigned long long>(max_value)) {
        std::fprintf(stderr, "Invalid %s: %s\n", name, arg);
        return false;
    }
    out = static_cast<uint64_t>(val);
    return true;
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

int run_inspect_model(const std::string& model_dir, bool pack_one_moe, uint32_t world_size) {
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
    if (!spule::loader::open_model_archive(model_dir, cfg, archive, err)) {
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
        dense_by_k[lin.bits_x2]++;
    }
    std::printf("dense_exl3_linears: %zu", inv.dense_linears.size());
    for (const auto& [k, cnt] : dense_by_k) {
        std::printf(" [K=%g:%zu]", 0.5 * k, cnt);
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
                "  group[%zu] \"%s.%s\": experts=%u shape=[%u->%u] bits=%g..%g shared_suh=%d trellis=%.2f MiB\n",
                gi,
                grp.layer_prefix.c_str(),
                grp.proj_name.c_str(),
                layout.num_experts,
                layout.input_dim,
                layout.output_dim,
                0.5 * layout.min_bits_x2,
                0.5 * layout.max_bits_x2,
                static_cast<int>(layout.shared_suh),
                static_cast<double>(layout.total_trellis_bytes) / kBytesPerMiB);
        }
    }
    std::printf(
        "expert_groups_summary: total=%zu shared_suh=%zu\n",
        inv.expert_groups.size(),
        shared_suh_count);
    std::printf("companion_tensors: %zu\n", inv.companions.size());

    if (cfg.dialect == spule::loader::ConfigDialect::MistralLarge5) {
        std::printf(
            "dialect: mistral_large5 blocks=%u dsa_sharing=\"%s\" fp8_indexer=%d fp8_kv=%d mtp_fp8_kv=%d "
            "renorm=\"%s\" routed_scale=%.4f latent_norm=%d shortcut_pos1=%d mtp_shortcut=%d unemb_fp32=%d\n",
            cfg.num_hidden_layers,
            cfg.dsa_sharing_modes.c_str(),
            static_cast<int>(cfg.dsa_fp8_indexer),
            static_cast<int>(cfg.dsa_fp8_kv_cache),
            static_cast<int>(cfg.mtp_fp8_kv_cache),
            cfg.moe_renorm_strategy.c_str(),
            cfg.moe_routed_scale,
            static_cast<int>(cfg.moe_expert_latent_rms_norm),
            static_cast<int>(cfg.moe_shortcut_pos1),
            static_cast<int>(cfg.mtp_shortcut_moe),
            static_cast<int>(cfg.unemb_logits_in_fp32));
        std::printf(
            "vision: present=%d layers=%u hidden=%u heads=%u patch=%u image=%u merge=%u\n",
            static_cast<int>(cfg.has_vision),
            cfg.vision_num_layers,
            cfg.vision_hidden_size,
            cfg.vision_num_heads,
            cfg.vision_patch_size,
            cfg.vision_image_size,
            cfg.spatial_merge_size);
        std::vector<std::string> problems;
        const bool roles_ok = spule::loader::check_flash_roles(archive, cfg, problems);
        std::printf("roles: %s (%zu problems)\n", roles_ok ? "ok" : "FAILED", problems.size());
        for (size_t i = 0; i < problems.size() && i < 40; ++i) {
            std::printf("  %s\n", problems[i].c_str());
        }
        if (!roles_ok) return 1;
    }
    {
        const uint32_t tp = world_size == 0 ? 1u : world_size;
        const auto b = spule::loader::estimate_weight_budget(archive, tp, cfg.mtp_num_hidden_layers > 0, cfg.has_vision);
        std::printf(
            "budget: tp=%u trunk=%.2f GiB experts=%.2f GiB embed=%.2f GiB mtp=%.2f GiB vision=%.2f GiB "
            "replicated=%.2f GiB sharded=%.2f GiB per_rank>=%.2f GiB (weights only, before runtime buffers)\n",
            tp,
            static_cast<double>(b.trunk_bytes) / kBytesPerGiB,
            static_cast<double>(b.experts_bytes) / kBytesPerGiB,
            static_cast<double>(b.embed_bytes) / kBytesPerGiB,
            static_cast<double>(b.mtp_bytes) / kBytesPerGiB,
            static_cast<double>(b.vision_bytes) / kBytesPerGiB,
            static_cast<double>(b.replicated_bytes) / kBytesPerGiB,
            static_cast<double>(b.sharded_bytes) / kBytesPerGiB,
            static_cast<double>(b.per_rank_bytes) / kBytesPerGiB);
    }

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

struct RunModelOptions {
    std::string model_dir;
    std::string prompt_csv;
    std::string prompt_file;
    std::string rdma_peer;
    std::string image_ppm;
    size_t prefill_len = 0;
    uint32_t max_tokens = 32;
    uint32_t max_context = 4096;
    uint32_t mtp_drafts = 0;
    uint32_t world_size = 1;
    uint32_t rank = 0;
    uint32_t rdma_rails = 0;
    uint32_t repeat = 1;
    size_t prefix_cache_len = 0;
    int64_t eos_token = -1;
    bool kv_fp8 = true;
    bool verify_mtp = false;
    bool test_fork = false;
    std::vector<uint32_t> prefix_forks;  // --test-prefix-fork K[,K..]: forks inside the prefill
    bool test_reseed = false;
    bool test_stop = false;  // --verify-mtp: the MTP run stops at its most frequent token
    bool test_snapshot = false;  // needs disk_cache_dir (on the worker too)
    std::string disk_cache_dir;
    bool enable_vision = false;
    bool worker = false;
    // Sampling of the measured decode (--temperature etc.); greedy by default.
    float temperature = 0.0f;
    float min_p = 0.0f;
    float top_p = 1.0f;
    uint32_t top_k = 0u;
    uint64_t seed = 0u;
};

struct LoadedPpm {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgb;
};

bool load_ppm_p6(const std::string& path, LoadedPpm& out, std::string& err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        err = "failed to open PPM file: " + path;
        return false;
    }
    auto next_tok = [&](std::string& tok, bool allow_trailing_comment) -> bool {
        tok.clear();
        char ch = 0;
        while (ifs.get(ch)) {
            if (ch == '#') {
                while (ifs.get(ch) && ch != '\n') {}
                continue;
            }
            if (!std::isspace(static_cast<unsigned char>(ch))) {
                tok.push_back(ch);
                break;
            }
        }
        if (tok.empty()) return false;
        while (ifs.get(ch)) {
            if (std::isspace(static_cast<unsigned char>(ch))) {
                return true;
            }
            if (ch == '#') {
                if (!allow_trailing_comment) return false;
                while (ifs.get(ch) && ch != '\n') {}
                return true;
            }
            if (tok.size() >= 32u) return false;
            tok.push_back(ch);
        }
        // Require a delimiter whitespace byte after maxval before raw binary pixels.
        return allow_trailing_comment;
    };
    std::string magic, w_s, h_s, max_s;
    if (!next_tok(magic, true) || magic != "P6" ||
        !next_tok(w_s, true) || !next_tok(h_s, true) || !next_tok(max_s, false)) {
        err = "invalid P6 PPM header in " + path;
        return false;
    }
    auto parse_u32_strict = [](const std::string& s, uint32_t& val) -> bool {
        if (s.empty()) return false;
        uint32_t tmp = 0u;
        const char* first = s.data();
        const char* last = s.data() + s.size();
        const auto res = std::from_chars(first, last, tmp, 10);
        if (res.ec != std::errc{} || res.ptr != last) return false;
        val = tmp;
        return true;
    };
    uint32_t w = 0u, h = 0u, maxv = 0u;
    if (!parse_u32_strict(w_s, w) || !parse_u32_strict(h_s, h) || !parse_u32_strict(max_s, maxv) ||
        w == 0u || h == 0u || maxv != 255u || w > 16384u || h > 16384u) {
        err = "unsupported PPM dimensions/maxval in " + path;
        return false;
    }
    const size_t rgb_bytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 3u;
    const std::streampos data_pos = ifs.tellg();
    ifs.seekg(0, std::ios::end);
    const std::streampos end_pos = ifs.tellg();
    if (data_pos < 0 || end_pos < data_pos ||
        static_cast<uint64_t>(end_pos - data_pos) < static_cast<uint64_t>(rgb_bytes)) {
        err = "truncated PPM pixel data in " + path;
        return false;
    }
    ifs.seekg(data_pos);
    out.width = w;
    out.height = h;
    out.rgb.resize(rgb_bytes);
    ifs.read(reinterpret_cast<char*>(out.rgb.data()), static_cast<std::streamsize>(rgb_bytes));
    if (!ifs || static_cast<size_t>(ifs.gcount()) != rgb_bytes) {
        err = "truncated PPM pixel data in " + path;
        return false;
    }
    return true;
}

std::vector<uint32_t> parse_csv_tokens(const std::string& csv) {
    std::vector<uint32_t> out;
    if (csv.empty()) return out;
    const char* p = csv.c_str();
    while (*p != '\0') {
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',') ++p;
        if (*p == '\0') break;
        char* end = nullptr;
        const unsigned long val = std::strtoul(p, &end, 10);
        if (end == p) break;
        out.push_back(static_cast<uint32_t>(val));
        p = end;
    }
    return out;
}

// SPULE_SAMPLING_FLAG_RESEED: two forks that share the cache state but carry different
// random states must sample the same tokens once both reseed with the same seed (the
// server relies on this when a request continues the end state of a sampled request).
// Also times a fork into fresh buffers against one into buffers a destroyed session left.
int run_reseed_check(SpuleEngine* engine, const SpuleSession* base, uint32_t n_tokens) {
    using Clock = std::chrono::steady_clock;
    std::vector<SpuleSession*> live;
    auto cleanup = [&]() {
        for (SpuleSession* s : live) spule_session_destroy(s);
        live.clear();
    };
    auto fork_timed = [&](const SpuleSession* src, double* ms) -> SpuleSession* {
        SpuleSession* out = nullptr;
        const auto t0 = Clock::now();
        const SpuleStatus st = spule_session_fork(engine, src, &out);
        *ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (st != SPULE_OK) {
            std::fprintf(stderr, "reseed-check: fork failed: %s\n", spule_status_str(st));
            return nullptr;
        }
        live.push_back(out);
        return out;
    };
    auto decode_n = [&](SpuleSession* s, SpuleSamplingParams p, bool reseed_first, uint32_t n,
                        uint32_t max_out, std::vector<uint32_t>& out) -> bool {
        out.clear();
        bool first = true;
        while (out.size() < n) {
            uint32_t buf[8] = {};
            uint32_t got = 0;
            p.flags = (first && reseed_first) ? SPULE_SAMPLING_FLAG_RESEED : 0u;
            const uint32_t want =
                std::min<uint32_t>(max_out, n - static_cast<uint32_t>(out.size()));
            const SpuleStatus st = spule_decode_step(s, &p, buf, want, &got, nullptr, nullptr);
            if (st != SPULE_OK || got == 0) {
                std::fprintf(stderr, "reseed-check: decode failed: %s\n", spule_status_str(st));
                return false;
            }
            first = false;
            out.insert(out.end(), buf, buf + got);
        }
        out.resize(n);
        return true;
    };

    // top_k = 1 samples the argmax, whatever the seed.
    SpuleSamplingParams warm{};
    spule_sampling_params_init(&warm);
    warm.temperature = 1.0f;
    warm.top_k = 1u;
    SpuleSamplingParams hot{};
    spule_sampling_params_init(&hot);
    hot.temperature = 1.0f;
    hot.min_p = 0.005f;
    hot.seed = 0x5EED5EEDull;

    double fresh_ms = 0.0, ms = 0.0;
    SpuleSession* x = fork_timed(base, &fresh_ms);
    SpuleSession* y = x ? fork_timed(base, &ms) : nullptr;
    std::vector<uint32_t> gx, gy;
    warm.seed = 1111u;
    bool ok = y != nullptr && decode_n(x, warm, false, 1u, 1u, gx);
    warm.seed = 2222u;
    ok = ok && decode_n(y, warm, false, 1u, 1u, gy);
    if (ok && gx != gy) {
        std::fprintf(stderr, "reseed-check: argmax branches differ (%u vs %u)\n", gx[0], gy[0]);
        ok = false;
    }
    // Same state and pending token now, different random states. Copies that never
    // reseed serve as the control.
    SpuleSession* x2 = ok ? fork_timed(x, &ms) : nullptr;
    SpuleSession* y2 = x2 ? fork_timed(y, &ms) : nullptr;
    std::vector<uint32_t> tx, ty, tx2, ty2;
    ok = ok && y2 != nullptr && decode_n(x, hot, true, n_tokens, 8u, tx) &&
         decode_n(y, hot, true, n_tokens, 8u, ty) && decode_n(x2, hot, false, n_tokens, 8u, tx2) &&
         decode_n(y2, hot, false, n_tokens, 8u, ty2);
    cleanup();
    if (!ok) return 1;

    // The destroyed sessions left their buffers to the engine; this fork reuses them.
    double recycled_ms = 0.0;
    if (fork_timed(base, &recycled_ms) == nullptr) return 1;
    cleanup();

    size_t matched = 0;
    while (matched < tx.size() && tx[matched] == ty[matched]) ++matched;
    const bool pass = matched == tx.size();
    std::printf(
        "reseed-check: %s (%zu/%zu tokens matched; without reseed the streams %s) "
        "fork_ms fresh=%.2f recycled=%.2f\n",
        pass ? "PASS" : "FAIL", matched, tx.size(), tx2 == ty2 ? "matched" : "differed",
        fresh_ms, recycled_ms);
    return pass ? 0 : 1;
}

// Snapshot key of the bench: a hash of a tag and the prompt.
void bench_snapshot_key(uint8_t* key, uint32_t tag, const std::vector<uint32_t>& tokens) {
    uint64_t h = 0xCBF29CE484222325ull ^ tag;
    for (uint32_t t : tokens) {
        h ^= t;
        h *= 0x100000001B3ull;
    }
    for (size_t i = 0; i < SPULE_SNAPSHOT_KEY_BYTES; ++i) {
        h += 0x9E3779B97F4A7C15ull;
        uint64_t z = h;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        key[i] = static_cast<uint8_t>(z ^ (z >> 31));
    }
}

std::string bench_snapshot_path(const std::string& dir, const uint8_t* key) {
    static const char* kHex = "0123456789abcdef";
    std::string p = dir + "/";
    for (size_t i = 0; i < SPULE_SNAPSHOT_KEY_BYTES; ++i) {
        p.push_back(kHex[key[i] >> 4]);
        p.push_back(kHex[key[i] & 15u]);
    }
    return p + ".spule";
}

// --test-snapshot: spule_session_save / spule_session_load_into through the disk cache.
// A loaded session must decode like the saved one (from the prompt end: first_tokens, which
// the caller compares with the parent's tokens; and from the middle of a decode, against a
// fork), and a load of a foreign, missing, damaged or (TP=2) mismatched snapshot must fail
// with SPULE_ERR_NOT_FOUND and leave an empty session on every rank: a prompt prefill then
// decodes exactly like the parent did.
int run_snapshot_check(SpuleEngine* engine,
                       const SpuleSession* base,
                       const std::vector<uint32_t>& prompt,
                       const SpuleSamplingParams& sparams,
                       uint32_t n_tokens,
                       const std::string& dir,
                       uint32_t world_size,
                       std::vector<uint32_t>& first_tokens) {
    using Clock = std::chrono::steady_clock;
    std::vector<SpuleSession*> live;
    auto cleanup = [&]() {
        for (SpuleSession* s : live) spule_session_destroy(s);
        live.clear();
    };
    auto fail = [&](const char* what, SpuleStatus st) {
        std::fprintf(stderr, "snapshot-check: FAIL %s (%s)\n", what, spule_status_str(st));
        cleanup();
        return 1;
    };
    auto make = [&]() -> SpuleSession* {
        SpuleSession* s = nullptr;
        if (spule_session_create(engine, &s) != SPULE_OK) return nullptr;
        live.push_back(s);
        return s;
    };
    auto decode_n = [&](SpuleSession* s, uint32_t n, std::vector<uint32_t>& out) -> bool {
        out.clear();
        while (out.size() < n) {
            uint32_t buf[8] = {};
            uint32_t got = 0;
            const uint32_t want = std::min<uint32_t>(8u, n - static_cast<uint32_t>(out.size()));
            const SpuleStatus st = spule_decode_step(s, &sparams, buf, want, &got, nullptr, nullptr);
            if (st != SPULE_OK || got == 0) return false;
            out.insert(out.end(), buf, buf + got);
        }
        out.resize(n);
        return true;
    };
    // After a failed load the session must act as a fresh one.
    auto empty_check = [&](SpuleSession* s, const char* what) -> bool {
        std::vector<uint32_t> t;
        if (spule_prefill(s, prompt.data(), prompt.size(), nullptr, nullptr) != SPULE_OK ||
            !decode_n(s, n_tokens, t)) {
            std::fprintf(stderr, "snapshot-check: prefill or decode after %s failed\n", what);
            return false;
        }
        if (t != first_tokens) {
            std::fprintf(stderr, "snapshot-check: session not empty after %s\n", what);
            return false;
        }
        return true;
    };
    auto ms = [](Clock::time_point a) {
        return std::chrono::duration<double, std::milli>(Clock::now() - a).count();
    };

    uint8_t k1[SPULE_SNAPSHOT_KEY_BYTES], k2[SPULE_SNAPSHOT_KEY_BYTES], k3[SPULE_SNAPSHOT_KEY_BYTES];
    bench_snapshot_key(k1, 1u, prompt);
    bench_snapshot_key(k2, 2u, prompt);
    bench_snapshot_key(k3, 3u, prompt);
    static const char kMeta1[] = "bench snapshot at the prompt end";
    static const char kMeta2[] = "bench snapshot inside a decode";

    // 1. Prompt end into a fresh session; the load waits for the background write.
    uint64_t file1 = 0;
    auto t0 = Clock::now();
    SpuleStatus st = spule_session_save(base, k1, kMeta1, sizeof(kMeta1), &file1);
    const double save_ms = ms(t0);
    if (st != SPULE_OK) return fail("save at the prompt end", st);
    SpuleSession* a = make();
    if (a == nullptr) return fail("session create", SPULE_ERR_INTERNAL);
    t0 = Clock::now();
    st = spule_session_load_into(a, k1, kMeta1, sizeof(kMeta1));
    const double load_ms = ms(t0);
    if (st != SPULE_OK) return fail("load at the prompt end", st);
    char mbuf[64] = {};
    size_t mlen = 0;
    uint64_t mfile = 0;
    st = spule_snapshot_meta(engine, k1, mbuf, sizeof(mbuf), &mlen, &mfile);
    if (st != SPULE_OK || mlen != sizeof(kMeta1) || std::memcmp(mbuf, kMeta1, mlen) != 0 || mfile != file1) {
        return fail("snapshot meta", st);
    }
    st = spule_snapshot_meta(engine, k1, mbuf, 4u, &mlen, &mfile);
    if (st != SPULE_ERR_INVALID_ARG || mlen != sizeof(kMeta1)) return fail("snapshot meta too small", st);
    if (!decode_n(a, n_tokens, first_tokens)) return fail("decode after load", SPULE_ERR_INTERNAL);

    // 2. Inside a decode: pending token, MTP rows and random stream; against a fork.
    st = spule_session_save(a, k2, kMeta2, sizeof(kMeta2), nullptr);
    if (st != SPULE_OK) return fail("save inside a decode", st);
    SpuleSession* b = make();
    SpuleSession* f = nullptr;
    if (b == nullptr || spule_session_fork(engine, a, &f) != SPULE_OK) return fail("create or fork", SPULE_ERR_INTERNAL);
    live.push_back(f);
    st = spule_session_load_into(b, k2, kMeta2, sizeof(kMeta2));
    if (st != SPULE_OK) return fail("load inside a decode", st);
    std::vector<uint32_t> tb, tf;
    if (!decode_n(b, n_tokens, tb) || !decode_n(f, n_tokens, tf)) return fail("decode inside", SPULE_ERR_INTERNAL);
    if (tb != tf) {
        std::fprintf(stderr, "snapshot-check: FAIL mid-decode load and fork decode differently\n");
        cleanup();
        return 1;
    }

    // 3. Clean misses, each from a loaded session.
    uint32_t misses = 0;
    st = spule_session_load_into(b, k2, kMeta1, sizeof(kMeta1));
    if (st != SPULE_ERR_NOT_FOUND) return fail("load with foreign meta", st);
    if (!empty_check(b, "a foreign meta")) return fail("foreign meta", st);
    ++misses;
    if ((st = spule_session_load_into(b, k2, kMeta2, sizeof(kMeta2))) != SPULE_OK) return fail("reload", st);
    st = spule_session_load_into(b, k3, kMeta1, sizeof(kMeta1));
    if (st != SPULE_ERR_NOT_FOUND) return fail("load of a missing key", st);
    if (!empty_check(b, "a missing key")) return fail("missing key", st);
    ++misses;
    if ((st = spule_session_load_into(b, k2, kMeta2, sizeof(kMeta2))) != SPULE_OK) return fail("reload", st);
    {
        // One flipped bit in the last cache row of rank 0's file.
        const std::string p2 = bench_snapshot_path(dir, k2);
        const int fd = ::open(p2.c_str(), O_RDWR);
        struct stat sb {};
        uint8_t byte = 0;
        const bool ok = fd >= 0 && ::fstat(fd, &sb) == 0 && sb.st_size > 0 &&
                        ::pread(fd, &byte, 1u, sb.st_size - 1) == 1 &&
                        (byte ^= 0x01u, ::pwrite(fd, &byte, 1u, sb.st_size - 1) == 1);
        if (fd >= 0) ::close(fd);
        if (!ok) return fail("corrupting a snapshot file", SPULE_ERR_IO);
    }
    st = spule_session_load_into(b, k2, kMeta2, sizeof(kMeta2));
    if (st != SPULE_ERR_NOT_FOUND) return fail("load of a damaged file", st);
    if (!empty_check(b, "a damaged file")) return fail("damaged file", st);
    ++misses;
    {
        // Rank 0's file from an earlier save than the other ranks' files: TP=2 must refuse it,
        // TP=1 loads the (complete) older file.
        const std::string p1 = bench_snapshot_path(dir, k1);
        std::ifstream in(p1, std::ios::binary);
        std::vector<char> old((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        in.close();
        if (old.size() != file1) return fail("reading rank 0's file", SPULE_ERR_IO);
        if ((st = spule_session_save(base, k1, kMeta1, sizeof(kMeta1), nullptr)) != SPULE_OK) {
            return fail("second save", st);
        }
        // The meta read waits for the write. A session that decodes from the new save ...
        if ((st = spule_snapshot_meta(engine, k1, mbuf, sizeof(mbuf), &mlen, nullptr)) != SPULE_OK) {
            return fail("meta after the second save", st);
        }
        if ((st = spule_session_load_into(b, k2, kMeta2, sizeof(kMeta2))) != SPULE_ERR_NOT_FOUND) {
            return fail("load of the damaged file again", st);
        }
        if ((st = spule_session_load_into(b, k1, kMeta1, sizeof(kMeta1))) != SPULE_OK) return fail("reload k1", st);
        std::vector<uint32_t> t;
        if (!decode_n(b, 1u, t)) return fail("decode before the mismatch", SPULE_ERR_INTERNAL);
        // ... then loads rank 0's older file next to the other ranks' newer ones.
        const std::string tmp = p1 + ".bench";
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out.write(old.data(), static_cast<std::streamsize>(old.size()));
        out.close();
        if (!out || std::rename(tmp.c_str(), p1.c_str()) != 0) return fail("restoring rank 0's file", SPULE_ERR_IO);
        st = spule_session_load_into(b, k1, kMeta1, sizeof(kMeta1));
        if (world_size > 1u) {
            if (st != SPULE_ERR_NOT_FOUND) return fail("load of mismatched rank files", st);
            if (!empty_check(b, "mismatched rank files")) return fail("mismatched rank files", st);
            ++misses;
            // A new save makes the ranks' files agree again (the prune below keeps its
            // pending write, and the load after it waits for that write).
            if ((st = spule_session_save(base, k1, kMeta1, sizeof(kMeta1), nullptr)) != SPULE_OK) {
                return fail("third save", st);
            }
        } else {
            if (st != SPULE_OK) return fail("load of the restored file", st);
            if (!decode_n(b, n_tokens, t) || t != first_tokens) return fail("decode of the restored file", st);
        }
    }

    // 4. Prune keeps k1 only; an empty session round-trips.
    if ((st = spule_snapshot_prune(engine, k1, 1u)) != SPULE_OK) return fail("prune", st);
    struct stat sb {};
    if (::stat(bench_snapshot_path(dir, k2).c_str(), &sb) == 0) return fail("pruned file still there", SPULE_OK);
    if ((st = spule_session_load_into(b, k1, kMeta1, sizeof(kMeta1))) != SPULE_OK) return fail("load after prune", st);
    {
        std::vector<uint32_t> t;
        if (!decode_n(b, n_tokens, t) || t != first_tokens) return fail("decode after prune", SPULE_ERR_INTERNAL);
    }
    SpuleSession* e = make();
    uint64_t file3 = 0;
    if (e == nullptr || (st = spule_session_save(e, k3, nullptr, 0u, &file3)) != SPULE_OK) return fail("save empty", st);
    if ((st = spule_session_load_into(b, k3, nullptr, 0u)) != SPULE_OK) return fail("load empty", st);
    if (!empty_check(b, "loading an empty snapshot")) return fail("empty snapshot", st);
    if ((st = spule_snapshot_prune(engine, nullptr, 0u)) != SPULE_OK) return fail("prune all", st);
    if (::stat(bench_snapshot_path(dir, k1).c_str(), &sb) == 0) return fail("file left after prune all", SPULE_OK);
    cleanup();
    std::printf(
        "snapshot-check: loads at the prompt end and inside a decode match, %u clean misses, prune ok; "
        "save_ms=%.2f load_ms=%.2f file=%.2f MiB empty_file=%llu B\n",
        misses, save_ms, load_ms, static_cast<double>(file1) / kBytesPerMiB,
        static_cast<unsigned long long>(file3));
    return 0;
}

int run_decode_once(
    SpuleEngine* engine,
    const std::vector<uint32_t>& prompt,
    const std::vector<SpuleImageInput>& images,
    uint32_t max_tokens,
    size_t prefix_cache_len,
    int64_t eos_token,
    bool test_fork,
    bool test_reseed,
    const std::string* snapshot_dir,  // --test-snapshot: the rank-0 cache directory
    uint32_t world_size,
    int64_t stop_token,
    const SpuleSamplingParams& base_sparams,
    std::vector<uint32_t>& out_tokens,
    SpuleDecodeStats& total_stats,
    double& wall_decode_ms,
    uint32_t& decode_steps,
    const std::vector<uint32_t>* prefix_forks = nullptr) {
    SpuleSession* sess = nullptr;
    SpuleDecodeStats pf_stats{};
    std::vector<SpuleSession*> pforks;
    struct ForkGuard {
        std::vector<SpuleSession*>& v;
        ~ForkGuard() {
            for (SpuleSession* f : v) spule_session_destroy(f);
        }
    } fork_guard{pforks};
    if (prefix_cache_len > 0 && prefix_cache_len < prompt.size() && images.empty()) {
        SpuleSession* base = nullptr;
        if (spule_session_create(engine, &base) != SPULE_OK) {
            std::fprintf(stderr, "spule_session_create (base) failed\n");
            return 1;
        }
        SpuleDecodeStats base_pf{};
        const SpuleStatus bpst =
            spule_prefill(base, prompt.data(), prefix_cache_len, nullptr, &base_pf);
        if (bpst != SPULE_OK) {
            std::fprintf(stderr, "spule_prefill (prefix) failed: %s\n", spule_status_str(bpst));
            spule_session_destroy(base);
            return 1;
        }
        const SpuleStatus fst = spule_session_fork(engine, base, &sess);
        spule_session_destroy(base);
        if (fst != SPULE_OK) {
            std::fprintf(stderr, "spule_session_fork (prefix) failed: %s\n", spule_status_str(fst));
            return 1;
        }
        std::printf("  prefix-cache: cached=%zu prefix_prefill_ms=%.2f suffix_len=%zu\n",
                    prefix_cache_len, base_pf.prefill_ms, prompt.size() - prefix_cache_len);
        const SpuleStatus pst = spule_prefill(
            sess, prompt.data() + prefix_cache_len, prompt.size() - prefix_cache_len,
            nullptr, &pf_stats);
        if (pst != SPULE_OK) {
            std::fprintf(stderr, "spule_prefill (suffix) failed: %s\n", spule_status_str(pst));
            spule_session_destroy(sess);
            return 1;
        }
    } else {
        if (spule_session_create(engine, &sess) != SPULE_OK) {
            std::fprintf(stderr, "spule_session_create failed\n");
            return 1;
        }
        if (prefix_forks != nullptr && !prefix_forks->empty()) {
            pforks.assign(prefix_forks->size(), nullptr);
            const SpuleStatus ast = spule_session_arm_prefix_forks(
                engine, sess, prefix_forks->data(), prefix_forks->size(), pforks.data());
            if (ast != SPULE_OK) {
                std::fprintf(stderr, "spule_session_arm_prefix_forks failed: %s\n", spule_status_str(ast));
                pforks.clear();
                spule_session_destroy(sess);
                return 1;
            }
        }
        const SpuleStatus pst = images.empty()
            ? spule_prefill(sess, prompt.data(), prompt.size(), nullptr, &pf_stats)
            : spule_prefill_multimodal(sess, prompt.data(), prompt.size(),
                                       images.data(), images.size(), nullptr, &pf_stats);
        if (pst != SPULE_OK) {
            std::fprintf(stderr, "spule_prefill failed: %s\n", spule_status_str(pst));
            spule_session_destroy(sess);
            return 1;
        }
    }

    SpuleSamplingParams sparams = base_sparams;
    if (stop_token >= 0) {
        sparams.n_stop_tokens = 1u;
        sparams.stop_tokens[0] = static_cast<uint32_t>(stop_token);
    }

    if (test_reseed && run_reseed_check(engine, sess, std::min<uint32_t>(24u, max_tokens)) != 0) {
        spule_session_destroy(sess);
        return 1;
    }

    std::vector<uint32_t> snapshot_tokens;
    if (snapshot_dir != nullptr &&
        run_snapshot_check(engine, sess, prompt, sparams, std::min<uint32_t>(8u, max_tokens), *snapshot_dir,
                           world_size, snapshot_tokens) != 0) {
        spule_session_destroy(sess);
        return 1;
    }

    std::vector<uint32_t> fork_tokens;
    if (test_fork) {
        SpuleSession* fs = nullptr;
        if (spule_session_fork(engine, sess, &fs) != SPULE_OK) {
            std::fprintf(stderr, "spule_session_fork failed\n");
            spule_session_destroy(sess);
            return 1;
        }
        const uint32_t want = std::min<uint32_t>(8u, max_tokens);
        bool fork_hit_eos = false;
        while (fork_tokens.size() < want && !fork_hit_eos) {
            uint32_t buf[8] = {};
            uint32_t got = 0;
            const uint32_t remain = want - static_cast<uint32_t>(fork_tokens.size());
            if (spule_decode_step(fs, &sparams, buf, std::min<uint32_t>(8u, remain), &got, nullptr, nullptr) != SPULE_OK || got == 0) {
                std::fprintf(stderr, "fork decode failed\n");
                spule_session_destroy(fs);
                spule_session_destroy(sess);
                return 1;
            }
            for (uint32_t i = 0; i < got; ++i) {
                fork_tokens.push_back(buf[i]);
                if (eos_token >= 0 && buf[i] == static_cast<uint32_t>(eos_token)) {
                    fork_hit_eos = true;
                    break;
                }
            }
        }
        spule_session_destroy(fs);
    }

    out_tokens.clear();
    total_stats = pf_stats;
    decode_steps = 0;
    const auto t0 = std::chrono::steady_clock::now();
    bool hit_eos = false;
    uint32_t stop_hits = 0, stop_mid_step = 0;
    while (out_tokens.size() < max_tokens && !hit_eos) {
        uint32_t buf[8] = {};
        uint32_t got = 0;
        SpuleDecodeStats st{};
        const uint32_t remain = max_tokens - static_cast<uint32_t>(out_tokens.size());
        const SpuleStatus dst =
            spule_decode_step(sess, &sparams, buf, std::min<uint32_t>(8u, remain), &got, nullptr, &st);
        if (dst != SPULE_OK || got == 0) {
            std::fprintf(stderr, "spule_decode_step failed: %s\n", spule_status_str(dst));
            spule_session_destroy(sess);
            return 1;
        }
        ++decode_steps;
        total_stats.decode_ms += st.decode_ms;
        total_stats.mtp_drafts_proposed += st.mtp_drafts_proposed;
        total_stats.mtp_drafts_accepted += st.mtp_drafts_accepted;
        for (uint32_t i = 0; i < got; ++i) {
            out_tokens.push_back(buf[i]);
            if (stop_token >= 0 && buf[i] == static_cast<uint32_t>(stop_token)) {
                ++stop_hits;
                // The core must end a step at a stop token (nothing after it in the step).
                if (i + 1u < got) ++stop_mid_step;
            }
            if (eos_token >= 0 && buf[i] == static_cast<uint32_t>(eos_token)) {
                hit_eos = true;
                break;
            }
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    wall_decode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    spule_session_destroy(sess);

    // Each prefix fork continues with the rest of the prompt; its greedy tokens must match the
    // parent's (or those of a session whose prefill was split at the same point).
    for (size_t fi = 0; fi < pforks.size(); ++fi) {
        const uint32_t k = (*prefix_forks)[fi];
        const uint32_t want = std::min<uint32_t>(8u, max_tokens);
        auto continue_and_decode = [&](SpuleSession* s, std::vector<uint32_t>& toks) -> bool {
            if (spule_prefill(s, prompt.data() + k, prompt.size() - k, nullptr, nullptr) != SPULE_OK) {
                return false;
            }
            while (toks.size() < want) {
                uint32_t buf[8] = {};
                uint32_t got = 0;
                const uint32_t remain = want - static_cast<uint32_t>(toks.size());
                if (spule_decode_step(s, &sparams, buf, std::min<uint32_t>(8u, remain), &got, nullptr, nullptr) !=
                        SPULE_OK ||
                    got == 0) {
                    return false;
                }
                for (uint32_t i = 0; i < got && toks.size() < want; ++i) toks.push_back(buf[i]);
            }
            return true;
        };
        std::vector<uint32_t> fork_toks, split_toks;
        const bool ready = spule_session_ready(pforks[fi]) != 0;
        if (!ready || !continue_and_decode(pforks[fi], fork_toks)) {
            std::fprintf(stderr, "prefix-fork-check: FAIL (fork at %u %s)\n", k, ready ? "decode failed" : "not ready");
            return 1;
        }
        SpuleSession* ref = nullptr;
        if (spule_session_create(engine, &ref) != SPULE_OK ||
            spule_prefill(ref, prompt.data(), k, nullptr, nullptr) != SPULE_OK || !continue_and_decode(ref, split_toks)) {
            std::fprintf(stderr, "prefix-fork-check: FAIL (split reference at %u failed)\n", k);
            spule_session_destroy(ref);
            return 1;
        }
        spule_session_destroy(ref);
        auto matched = [&](const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
            size_t m = 0;
            while (m < a.size() && m < b.size() && a[m] == b[m]) ++m;
            return m;
        };
        const size_t cmp = std::min<size_t>(want, out_tokens.size());
        const size_t m_parent = matched(fork_toks, out_tokens);
        const size_t m_split = matched(fork_toks, split_toks);
        const bool ok = cmp > 0 && (m_parent >= cmp || m_split >= fork_toks.size());
        std::printf("prefix-fork-check: %s (at %u: fork vs parent %zu/%zu, fork vs split %zu/%zu)\n",
                    ok ? "PASS" : "FAIL", k, m_parent, cmp, m_split, fork_toks.size());
        if (!ok) return 1;
    }
    if (stop_token >= 0) {
        std::printf("stop-check: %s (stop token %lld seen %u times, %u inside a step)\n",
                    stop_mid_step == 0u ? "PASS" : "FAIL", static_cast<long long>(stop_token),
                    stop_hits, stop_mid_step);
        if (stop_mid_step != 0u) return 1;
    }

    if (test_fork) {
        const size_t cmp = std::min(fork_tokens.size(), out_tokens.size());
        bool ok = (cmp > 0);
        for (size_t i = 0; i < cmp; ++i) {
            if (fork_tokens[i] != out_tokens[i]) {
                ok = false;
                std::fprintf(stderr, "FORK MISMATCH at %zu: fork=%u parent=%u\n",
                             i, fork_tokens[i], out_tokens[i]);
                break;
            }
        }
        std::printf("fork-check: %s (%zu/%zu tokens matched)\n",
                    ok ? "PASS" : "FAIL", ok ? cmp : 0u, cmp);
        if (!ok) return 1;
    }
    if (snapshot_dir != nullptr) {
        // The parent may stop at EOS early; compare what both produced.
        const size_t cmp = std::min(snapshot_tokens.size(), out_tokens.size());
        size_t matched = 0;
        while (matched < cmp && snapshot_tokens[matched] == out_tokens[matched]) ++matched;
        const bool ok = cmp > 0 && matched == cmp;
        std::printf("snapshot-check: %s (%zu/%zu tokens of the loaded session match the parent)\n",
                    ok ? "PASS" : "FAIL", matched, cmp);
        if (!ok) return 1;
    }
    return 0;
}

int run_model(const RunModelOptions& opt) {
    using Clock = std::chrono::steady_clock;
    auto ms_since = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };

    std::vector<uint32_t> prompt;
    if (!opt.prompt_file.empty()) {
        std::ifstream ifs(opt.prompt_file);
        if (!ifs) {
            std::fprintf(stderr, "Failed to open prompt file: %s\n", opt.prompt_file.c_str());
            return 1;
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        prompt = parse_csv_tokens(oss.str());
    } else {
        prompt = parse_csv_tokens(opt.prompt_csv);
    }
    if (prompt.empty()) {
        prompt.push_back(1u);
    }
    if (opt.prefill_len > 0) {
        std::vector<uint32_t> expanded;
        expanded.reserve(opt.prefill_len);
        expanded.push_back(prompt[0]);
        while (expanded.size() < opt.prefill_len) {
            const size_t idx = expanded.size() - 1u;
            const uint32_t seed_tok = (prompt.size() > 1)
                ? prompt[1u + (idx % (prompt.size() - 1u))]
                : static_cast<uint32_t>(2000u + (idx % 4096u));
            expanded.push_back(seed_tok);
        }
        prompt = std::move(expanded);
    }

    LoadedPpm ppm;
    std::vector<SpuleImageInput> images;
    const bool enable_vision = opt.enable_vision || !opt.image_ppm.empty();
    if (!opt.image_ppm.empty() && opt.worker) {
        std::fprintf(stderr, "--image-ppm cannot be combined with --worker (pass --enable-vision on worker)\n");
        return 1;
    }
    if (!opt.image_ppm.empty() && opt.prefix_cache_len > 0) {
        std::fprintf(stderr, "--image-ppm cannot be combined with --prefix-cache-len\n");
        return 1;
    }
    if (!opt.image_ppm.empty()) {
        std::string perr;
        if (!load_ppm_p6(opt.image_ppm, ppm, perr)) {
            std::fprintf(stderr, "%s\n", perr.c_str());
            return 1;
        }
        spule::loader::HfModelConfig hcfg;
        if (!spule::loader::load_hf_config(opt.model_dir, hcfg, perr) || !hcfg.has_vision) {
            std::fprintf(stderr, "model does not support vision: %s\n", perr.c_str());
            return 1;
        }
        const uint32_t eff = hcfg.vision_patch_size * hcfg.spatial_merge_size;
        if (eff == 0 || (ppm.width % eff) != 0 || (ppm.height % eff) != 0 ||
            ppm.width > hcfg.vision_image_size || ppm.height > hcfg.vision_image_size) {
            std::fprintf(stderr, "PPM %ux%u must be divisible by %u and <= %u\n",
                         ppm.width, ppm.height, eff, hcfg.vision_image_size);
            return 1;
        }
        const uint32_t hm = ppm.height / eff;
        const uint32_t wm = ppm.width / eff;
        std::vector<uint32_t> img_seq;
        img_seq.reserve(static_cast<size_t>(hm) * (wm + 1u));
        for (uint32_t r = 0; r < hm; ++r) {
            for (uint32_t c = 0; c < wm; ++c) img_seq.push_back(hcfg.image_token_id);
            img_seq.push_back((r + 1u < hm) ? hcfg.image_break_token_id : hcfg.image_end_token_id);
        }
        // Replace single image_token_id placeholder in prompt, or insert after BOS.
        size_t pos = prompt.size();
        size_t img_tok_count = 0u;
        for (size_t i = 0; i < prompt.size(); ++i) {
            if (prompt[i] == hcfg.image_token_id) {
                if (img_tok_count == 0u) pos = i;
                ++img_tok_count;
            }
        }
        if (img_tok_count > 1u) {
            std::fprintf(stderr, "prompt contains %zu image_token_id placeholders; --image-ppm supports at most 1\n",
                         img_tok_count);
            return 1;
        }
        if (pos < prompt.size()) {
            prompt.erase(prompt.begin() + static_cast<std::ptrdiff_t>(pos));
            prompt.insert(prompt.begin() + static_cast<std::ptrdiff_t>(pos),
                          img_seq.begin(), img_seq.end());
        } else {
            pos = std::min<size_t>(1u, prompt.size());
            prompt.insert(prompt.begin() + static_cast<std::ptrdiff_t>(pos),
                          img_seq.begin(), img_seq.end());
        }
        if (pos > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            std::fprintf(stderr, "image token offset exceeds uint32_t range\n");
            return 1;
        }
        SpuleImageInput im{};
        im.rgb_bytes = ppm.rgb.data();
        im.width = ppm.width;
        im.height = ppm.height;
        im.token_offset = static_cast<uint32_t>(pos);
        images.push_back(im);
    }

    if (opt.test_snapshot && (opt.disk_cache_dir.empty() || !images.empty() || opt.prefix_cache_len > 0)) {
        std::fprintf(stderr, "--test-snapshot needs --disk-cache-dir and a text prompt without --prefix-cache-len\n");
        return 2;
    }
    const char* coupled_env = std::getenv("SPULE_COUPLED_SAMPLING");
    if (opt.verify_mtp && opt.mtp_drafts > 0 && opt.temperature > 0.0f && coupled_env &&
        std::strcmp(coupled_env, "0") == 0) {
        std::fprintf(stderr, "--verify-mtp with --temperature needs coupled sampling; "
                             "drop SPULE_COUPLED_SAMPLING=0\n");
        return 2;
    }

    if (opt.worker) {
        auto run_worker_once = [&](uint32_t drafts) -> int {
            SpuleEngineConfig cfg{};
            spule_engine_config_init(&cfg);
            cfg.model_path = opt.model_dir.c_str();
            cfg.max_context = opt.max_context;
            cfg.world_size = 2u;
            cfg.rank = 1u;
            cfg.rdma_peer = opt.rdma_peer.c_str();
            cfg.rdma_rails = opt.rdma_rails;
            cfg.kv_fp8 = opt.kv_fp8 ? 1u : 0u;
            cfg.enable_mtp = drafts > 0 ? 1u : 0u;
            cfg.enable_vision = enable_vision ? 1u : 0u;
            cfg.mtp_drafts = drafts;
            cfg.disk_cache_dir = opt.disk_cache_dir.empty() ? nullptr : opt.disk_cache_dir.c_str();
            const SpuleStatus wst = spule_run_worker(&cfg);
            if (wst != SPULE_OK) {
                std::fprintf(stderr, "spule_run_worker failed: %s\n", spule_status_str(wst));
                return 1;
            }
            return 0;
        };
        if (opt.verify_mtp && opt.mtp_drafts > 0) {
            if (run_worker_once(0u) != 0) return 1;
            return run_worker_once(opt.mtp_drafts);
        }
        return run_worker_once(opt.mtp_drafts);
    }

    SpuleSamplingParams sparams{};
    spule_sampling_params_init(&sparams);
    sparams.temperature = opt.temperature;
    sparams.min_p = opt.min_p;
    sparams.top_p = opt.top_p;
    sparams.top_k = opt.top_k;
    sparams.seed = opt.seed;
    if (sparams.temperature > 0.0f) {
        std::printf("run-model sampling: temperature=%g min_p=%g top_p=%g top_k=%u seed=%llu\n",
                    static_cast<double>(sparams.temperature), static_cast<double>(sparams.min_p),
                    static_cast<double>(sparams.top_p), sparams.top_k,
                    static_cast<unsigned long long>(sparams.seed));
    } else {
        std::printf("run-model sampling: greedy\n");
    }

    auto exec_cfg = [&](uint32_t drafts, bool test_fork, bool test_reseed, int64_t stop_token,
                        std::vector<uint32_t>& out_toks, SpuleDecodeStats& stats,
                        double& wall_dec_ms) -> int {
        SpuleEngineConfig cfg{};
        spule_engine_config_init(&cfg);
        cfg.model_path = opt.model_dir.c_str();
        cfg.max_context = opt.max_context;
        cfg.world_size = opt.world_size;
        cfg.rank = opt.rank;
        cfg.rdma_peer = opt.rdma_peer.empty() ? nullptr : opt.rdma_peer.c_str();
        cfg.rdma_rails = opt.rdma_rails;
        cfg.kv_fp8 = opt.kv_fp8 ? 1u : 0u;
        cfg.enable_mtp = drafts > 0 ? 1u : 0u;
        cfg.enable_vision = enable_vision ? 1u : 0u;
        cfg.mtp_drafts = drafts;
        cfg.disk_cache_dir = opt.disk_cache_dir.empty() ? nullptr : opt.disk_cache_dir.c_str();

        const auto tl0 = Clock::now();
        SpuleEngine* engine = nullptr;
        const SpuleStatus ost = spule_open(&cfg, &engine);
        if (ost != SPULE_OK) {
            std::fprintf(stderr, "spule_open failed: %s\n", spule_status_str(ost));
            return 1;
        }
        const auto tl1 = Clock::now();

        SpuleEngineInfo info{};
        (void)spule_info(engine, &info);
        std::printf(
            "run-model: name=\"%s\" type=\"%s\" vocab=%u max_ctx=%u tp=%u/%u kv_fp8=%u has_mtp=%u has_vision=%u drafts=%u "
            "load_ms=%.2f weight_bytes=%.2f GiB pool_bytes=%.2f GiB\n",
            info.model_name, info.model_type, info.vocab_size, info.max_context,
            info.rank, info.world_size,
            static_cast<unsigned>(info.kv_fp8), static_cast<unsigned>(info.has_mtp),
            static_cast<unsigned>(info.has_vision), drafts,
            ms_since(tl0, tl1),
            static_cast<double>(info.weight_bytes) / kBytesPerGiB,
            static_cast<double>(info.pool_bytes) / kBytesPerGiB);

        int rc = 0;
        std::vector<uint32_t> first_toks;
        for (uint32_t rep = 0; rep < opt.repeat; ++rep) {
            uint32_t decode_steps = 0;
            rc = run_decode_once(
                engine, prompt, images, opt.max_tokens, opt.prefix_cache_len, opt.eos_token,
                test_fork && rep == 0, test_reseed && rep == 0,
                opt.test_snapshot && rep == 0 ? &opt.disk_cache_dir : nullptr, opt.world_size, stop_token,
                sparams, out_toks,
                stats, wall_dec_ms, decode_steps,
                (rep == 0 && drafts > 0) ? &opt.prefix_forks : nullptr);
            if (rc != 0) break;
            // Later repeats run on sessions made from recycled buffers: same tokens.
            if (rep == 0) {
                first_toks = out_toks;
            } else if (out_toks != first_toks) {
                std::fprintf(stderr, "repeat-check: FAIL (repeat %u differs from the first run)\n", rep);
                rc = 1;
                break;
            } else if (rep + 1u == opt.repeat) {
                std::printf("repeat-check: PASS (%u runs, %zu tokens each)\n", opt.repeat, first_toks.size());
            }

            const double pp_tps = stats.prefill_ms > 0.0
                ? (static_cast<double>(prompt.size()) / (stats.prefill_ms / 1000.0))
                : 0.0;
            const size_t suffix_len = (opt.prefix_cache_len > 0 && opt.prefix_cache_len < prompt.size())
                ? (prompt.size() - opt.prefix_cache_len)
                : prompt.size();
            const double suffix_pp_tps = stats.prefill_ms > 0.0
                ? (static_cast<double>(suffix_len) / (stats.prefill_ms / 1000.0))
                : 0.0;
            const double tg_tps = wall_dec_ms > 0.0
                ? (static_cast<double>(out_toks.size()) / (wall_dec_ms / 1000.0))
                : 0.0;
            if (opt.prefix_cache_len > 0 && opt.prefix_cache_len < prompt.size()) {
                std::printf(
                    "  prompt_len=%zu cached=%zu suffix=%zu gen=%zu steps=%u prefill_ms=%.2f pp_tok_s=%.2f "
                    "suffix_pp_tok_s=%.2f decode_ms=%.2f tg_tok_s=%.2f mtp_proposed=%u mtp_accepted=%u\n",
                    prompt.size(), opt.prefix_cache_len, suffix_len, out_toks.size(), decode_steps,
                    stats.prefill_ms, pp_tps, suffix_pp_tps,
                    wall_dec_ms, tg_tps, stats.mtp_drafts_proposed, stats.mtp_drafts_accepted);
            } else {
                std::printf(
                    "  prompt_len=%zu gen=%zu steps=%u prefill_ms=%.2f pp_tok_s=%.2f decode_ms=%.2f tg_tok_s=%.2f "
                    "mtp_proposed=%u mtp_accepted=%u\n",
                    prompt.size(), out_toks.size(), decode_steps, stats.prefill_ms, pp_tps,
                    wall_dec_ms, tg_tps, stats.mtp_drafts_proposed, stats.mtp_drafts_accepted);
            }
            if (rep == 0) {
                std::printf("  tokens=[");
                for (size_t i = 0; i < out_toks.size(); ++i) {
                    if (i > 0) std::printf(",");
                    std::printf("%u", out_toks[i]);
                }
                std::printf("]\n");
            }
        }
        spule_close(engine);
        return rc;
    };

    // With --temperature both runs sample from the same seed, and coupled sampling gives them the
    // same tokens, as in greedy decoding.
    if (opt.verify_mtp && opt.mtp_drafts > 0) {
        std::vector<uint32_t> base_toks, mtp_toks;
        SpuleDecodeStats base_st{}, mtp_st{};
        double base_ms = 0.0, mtp_ms = 0.0;
        if (exec_cfg(0u, opt.test_fork, false, -1, base_toks, base_st, base_ms) != 0) return 1;
        // --test-stop: the MTP run treats the most frequent generated token as a stop
        // token, so steps must end at each of its occurrences without changing the tokens.
        // That cuts steps short, so accept and speedup are then lower than in real use.
        // The reseed check runs with MTP drafts, i.e. on the speculative sampling path.
        int64_t stop_token = -1;
        if (opt.test_stop) {
            std::map<uint32_t, uint32_t> freq;
            for (uint32_t t : base_toks) ++freq[t];
            uint32_t best = 0;
            for (const auto& [tok, n] : freq) {
                if (n > best && (opt.eos_token < 0 || tok != static_cast<uint32_t>(opt.eos_token))) {
                    best = n;
                    stop_token = tok;
                }
            }
        }
        if (exec_cfg(opt.mtp_drafts, false, opt.test_reseed, stop_token, mtp_toks, mtp_st, mtp_ms) != 0) {
            return 1;
        }
        const size_t n = std::min(base_toks.size(), mtp_toks.size());
        size_t exact_matches = 0;
        size_t prefix_matches = 0;
        bool in_prefix = true;
        for (size_t i = 0; i < n; ++i) {
            if (base_toks[i] == mtp_toks[i]) {
                ++exact_matches;
                if (in_prefix) ++prefix_matches;
            } else {
                in_prefix = false;
            }
        }
        const double speedup = mtp_ms > 0.0 ? (base_ms / mtp_ms) : 0.0;
        const double acc_rate = mtp_st.mtp_drafts_proposed > 0
            ? (100.0 * static_cast<double>(mtp_st.mtp_drafts_accepted) /
               static_cast<double>(mtp_st.mtp_drafts_proposed))
            : 0.0;
        std::printf(
            "verify-mtp: prefix_match=%zu/%zu exact_match=%zu/%zu accept=%.1f%% speedup=%.2fx\n",
            prefix_matches, n, exact_matches, n, acc_rate, speedup);
        return 0;
    }

    std::vector<uint32_t> toks;
    SpuleDecodeStats st{};
    double dec_ms = 0.0;
    return exec_cfg(opt.mtp_drafts, opt.test_fork, opt.test_reseed, -1, toks, st, dec_ms);
}

int main(int argc, char** argv) {
    bool do_probe = false;
    bool do_selftest = false;
    bool pack_one_moe = false;
    std::string inspect_model_dir;
    RunModelOptions run_opt;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--probe") == 0) {
            do_probe = true;
        } else if (std::strcmp(argv[i], "--hip-selftest") == 0) {
            do_selftest = true;
        } else if (std::strcmp(argv[i], "--pack-one-moe") == 0) {
            pack_one_moe = true;
        } else if (std::strcmp(argv[i], "--inspect-model") == 0 && i + 1 < argc) {
            inspect_model_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--run-model") == 0 && i + 1 < argc) {
            run_opt.model_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--prompt-tokens") == 0 && i + 1 < argc) {
            run_opt.prompt_csv = argv[++i];
        } else if (std::strcmp(argv[i], "--prompt-file") == 0 && i + 1 < argc) {
            run_opt.prompt_file = argv[++i];
        } else if (std::strcmp(argv[i], "--prefill-len") == 0 && i + 1 < argc) {
            run_opt.prefill_len = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) {
            run_opt.max_tokens = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--max-context") == 0 && i + 1 < argc) {
            run_opt.max_context = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--mtp") == 0 && i + 1 < argc) {
            run_opt.mtp_drafts = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--prefix-cache-len") == 0 && i + 1 < argc) {
            run_opt.prefix_cache_len = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--eos-token") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing argument for --eos-token\n");
                return 2;
            }
            const char* arg = argv[++i];
            if (arg[0] == '\0' || std::isspace(static_cast<unsigned char>(arg[0])) ||
                arg[0] == '-' || arg[0] == '+') {
                std::fprintf(stderr, "Invalid --eos-token: %s\n", arg);
                return 2;
            }
            errno = 0;
            char* end = nullptr;
            const unsigned long long val = std::strtoull(arg, &end, 10);
            if (errno == ERANGE || end == arg || *end != '\0' ||
                val > static_cast<unsigned long long>(std::numeric_limits<uint32_t>::max())) {
                std::fprintf(stderr, "Invalid --eos-token: %s\n", arg);
                return 2;
            }
            run_opt.eos_token = static_cast<int64_t>(val);
        } else if (std::strcmp(argv[i], "--kv-fp16") == 0) {
            run_opt.kv_fp8 = false;
        } else if (std::strcmp(argv[i], "--verify-mtp") == 0) {
            run_opt.verify_mtp = true;
        } else if (std::strcmp(argv[i], "--test-fork") == 0) {
            run_opt.test_fork = true;
        } else if (std::strcmp(argv[i], "--test-prefix-fork") == 0 && i + 1 < argc) {
            const char* p = argv[++i];
            while (*p != '\0') {
                char* end = nullptr;
                const unsigned long v = std::strtoul(p, &end, 10);
                if (end == p || v == 0ul || v > 0xFFFFFFFFul || run_opt.prefix_forks.size() >= 4u) {
                    std::fprintf(stderr, "Invalid --test-prefix-fork: %s\n", argv[i]);
                    return 2;
                }
                run_opt.prefix_forks.push_back(static_cast<uint32_t>(v));
                p = (*end == ',') ? end + 1 : end;
            }
        } else if (std::strcmp(argv[i], "--test-reseed") == 0) {
            run_opt.test_reseed = true;
        } else if (std::strcmp(argv[i], "--test-stop") == 0) {
            run_opt.test_stop = true;
        } else if (std::strcmp(argv[i], "--test-snapshot") == 0) {
            run_opt.test_snapshot = true;
        } else if (std::strcmp(argv[i], "--disk-cache-dir") == 0 && i + 1 < argc) {
            run_opt.disk_cache_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--enable-vision") == 0) {
            run_opt.enable_vision = true;
        } else if (std::strcmp(argv[i], "--image-ppm") == 0 && i + 1 < argc) {
            run_opt.image_ppm = argv[++i];
            run_opt.enable_vision = true;
        } else if (std::strcmp(argv[i], "--world-size") == 0 && i + 1 < argc) {
            run_opt.world_size = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--rank") == 0 && i + 1 < argc) {
            run_opt.rank = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--rdma-peer") == 0 && i + 1 < argc) {
            run_opt.rdma_peer = argv[++i];
        } else if (std::strcmp(argv[i], "--rdma-rails") == 0 && i + 1 < argc) {
            run_opt.rdma_rails = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--worker") == 0) {
            run_opt.worker = true;
            run_opt.world_size = 2u;
            run_opt.rank = 1u;
        } else if (std::strcmp(argv[i], "--temperature") == 0 && i + 1 < argc) {
            if (!parse_flag_float("--temperature", argv[++i], 1.0e4f, run_opt.temperature)) return 2;
        } else if (std::strcmp(argv[i], "--min-p") == 0 && i + 1 < argc) {
            if (!parse_flag_float("--min-p", argv[++i], 1.0f, run_opt.min_p)) return 2;
        } else if (std::strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
            if (!parse_flag_float("--top-p", argv[++i], 1.0f, run_opt.top_p)) return 2;
        } else if (std::strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            uint64_t k = 0;
            if (!parse_flag_u64("--top-k", argv[++i], std::numeric_limits<uint32_t>::max(), k)) {
                return 2;
            }
            run_opt.top_k = static_cast<uint32_t>(k);
        } else if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            if (!parse_flag_u64("--seed", argv[++i], std::numeric_limits<uint64_t>::max(),
                                run_opt.seed)) {
                return 2;
            }
        } else if (std::strcmp(argv[i], "--repeat") == 0 && i + 1 < argc) {
            const unsigned long rep = std::strtoul(argv[++i], nullptr, 10);
            run_opt.repeat = rep > 0 ? static_cast<uint32_t>(rep) : 1u;
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    if (!do_probe && !do_selftest && inspect_model_dir.empty() && run_opt.model_dir.empty()) {
        do_probe = true;
    }

    if (do_probe && run_probe() != 0) {
        return 1;
    }
    if (do_selftest && run_hip_selftest() != 0) {
        return 1;
    }
    if (!inspect_model_dir.empty() && run_inspect_model(inspect_model_dir, pack_one_moe, run_opt.world_size) != 0) {
        return 1;
    }
    if (!run_opt.model_dir.empty() && run_model(run_opt) != 0) {
        return 1;
    }
    return 0;
}
