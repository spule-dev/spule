// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "loader/exl3_loader.hpp"
#include "loader/expert_bank_packer.hpp"
#include "loader/hf_config.hpp"
#include "loader/json_lite.hpp"
#include "loader/safetensors_mmap.hpp"
#include "loader/staged_upload.hpp"

#define SPULE_CHECK(expr)                                                         \
    do {                                                                          \
        if (!(expr)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            return 1;                                                             \
        }                                                                         \
    } while (0)

namespace {

struct SynthTensor {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

void write_le64(std::ostream& os, uint64_t v) {
    uint8_t buf[8];
    for (int i = 0; i < 8; ++i) {
        buf[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
    }
    os.write(reinterpret_cast<const char*>(buf), 8);
}

void write_text_file(const std::filesystem::path& path, const std::string& content) {
    std::ofstream os(path, std::ios::binary);
    os.write(content.data(), static_cast<std::streamsize>(content.size()));
}

bool write_safetensors_shard(
    const std::filesystem::path& path,
    const std::vector<SynthTensor>& tensors) {
    std::ostringstream hdr;
    hdr << "{\"__metadata__\":{\"format\":\"pt\"}";
    uint64_t offset = 0;
    for (const auto& t : tensors) {
        hdr << ",\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) {
            if (i > 0) hdr << ",";
            hdr << t.shape[i];
        }
        const uint64_t begin = offset;
        const uint64_t end = offset + static_cast<uint64_t>(t.bytes.size());
        offset = end;
        hdr << "],\"data_offsets\":[" << begin << "," << end << "]}";
    }
    hdr << "}";
    const std::string header_str = hdr.str();

    std::ofstream os(path, std::ios::binary);
    if (!os) return false;
    write_le64(os, static_cast<uint64_t>(header_str.size()));
    os.write(header_str.data(), static_cast<std::streamsize>(header_str.size()));
    for (const auto& t : tensors) {
        if (!t.bytes.empty()) {
            os.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
        }
    }
    return os.good();
}

std::vector<uint8_t> make_le32_bytes(uint32_t v) {
    return {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8) & 0xFFu),
        static_cast<uint8_t>((v >> 16) & 0xFFu),
        static_cast<uint8_t>((v >> 24) & 0xFFu),
    };
}

void add_exl3_linear(
    std::vector<SynthTensor>& shard,
    const std::string& prefix,
    int64_t in_dim,
    int64_t out_dim,
    int64_t k_bits_x2,
    uint8_t suh_pattern) {
    const int64_t i_tiles = in_dim / 16;
    const int64_t n_tiles = out_dim / 16;
    const int64_t k_dim = k_bits_x2 * 8;

    shard.push_back({
        prefix + ".trellis",
        "I16",
        {i_tiles, n_tiles, k_dim},
        std::vector<uint8_t>(static_cast<size_t>(i_tiles * n_tiles * k_dim * 2), 0x11u),
    });
    shard.push_back({
        prefix + ".suh",
        "F16",
        {in_dim},
        std::vector<uint8_t>(static_cast<size_t>(in_dim * 2), suh_pattern),
    });
    shard.push_back({
        prefix + ".svh",
        "F16",
        {out_dim},
        std::vector<uint8_t>(static_cast<size_t>(out_dim * 2), 0x3Cu),
    });
    shard.push_back({
        prefix + ".mul1",
        "I32",
        {},
        make_le32_bytes(STRIX_EXL3_MARKER_MUL1),
    });
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "spule_m1_synthetic";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(dir, e);
        }
    } cleanup{tmp_dir};

    // Write config.json and quantization_config.json
    write_text_file(
        tmp_dir / "config.json",
        R"({"model_type":"nemochonk","architectures":["NemoChonkForConditionalGeneration"],"vocab_size":16,"hidden_size":3072,"num_hidden_layers":2,"max_position_embeddings":4096,"num_routed_experts":8,"num_experts_per_tok":2})");
    write_text_file(
        tmp_dir / "quantization_config.json",
        R"({"quant_method":"exl3","version":"1.7.4","bits":4.12,"head_bits":5,"codebook":"mul1","out_scales":"auto","vision_bits":6,"mtp_bits":4})");

    std::vector<SynthTensor> shard1;
    std::vector<SynthTensor> shard2;

    // 2 dense EXL3 linears (K=6, K=8)
    add_exl3_linear(shard1, "model.language_model.layers.0.mlp.w1", 128, 256, 12, 0x3C);
    add_exl3_linear(shard1, "model.language_model.layers.0.self_attn.q_proj", 128, 128, 16, 0x3C);

    // 1 quantized embedding ([16, 1164] I16 + [12, 256] F16)
    shard1.push_back({
        "model.language_model.embed_tokens.trellis",
        "I16",
        {16, 1164},
        std::vector<uint8_t>(16u * 1164u * 2u, 0x22u),
    });
    shard1.push_back({
        "model.language_model.embed_tokens.signs",
        "F16",
        {12, 256},
        std::vector<uint8_t>(12u * 256u * 2u, 0x3Cu),
    });

    // 2 companion BF16 tensors
    shard1.push_back({
        "model.language_model.layers.0.input_layernorm.weight",
        "BF16",
        {3072},
        std::vector<uint8_t>(3072u * 2u, 0x3Fu),
    });
    shard2.push_back({
        "model.language_model.norm.weight",
        "BF16",
        {3072},
        std::vector<uint8_t>(3072u * 2u, 0x3Fu),
    });

    // 8 routed experts x 2 projections (w1 shared suh, w2 distinct suh), split across shards
    for (int e = 0; e < 8; ++e) {
        const std::string p = "model.language_model.layers.1.mlp.experts." + std::to_string(e);
        auto& dst = (e < 4) ? shard1 : shard2;
        add_exl3_linear(dst, p + ".w1", 768, 4096, 8, 0x3Cu);
        add_exl3_linear(dst, p + ".w2", 4096, 768, 8, static_cast<uint8_t>(0x30u + e));
    }

    SPULE_CHECK(write_safetensors_shard(tmp_dir / "model-00001-of-00002.safetensors", shard1));
    SPULE_CHECK(write_safetensors_shard(tmp_dir / "model-00002-of-00002.safetensors", shard2));

    // Write index json
    std::ostringstream idx;
    idx << "{\"metadata\":{},\"weight_map\":{";
    bool first = true;
    for (const auto& t : shard1) {
        if (!first) idx << ",";
        first = false;
        idx << "\"" << t.name << "\":\"model-00001-of-00002.safetensors\"";
    }
    for (const auto& t : shard2) {
        if (!first) idx << ",";
        first = false;
        idx << "\"" << t.name << "\":\"model-00002-of-00002.safetensors\"";
    }
    idx << "}}";
    write_text_file(tmp_dir / "model.safetensors.index.json", idx.str());

    // Load and validate
    std::string err;
    spule::loader::HfModelConfig cfg;
    SPULE_CHECK(spule::loader::load_hf_config(tmp_dir.string(), cfg, err));
    SPULE_CHECK(cfg.model_type == "nemochonk");
    SPULE_CHECK(cfg.quant.present);
    SPULE_CHECK(cfg.quant.codebook == "mul1");
    SPULE_CHECK(cfg.quant.head_bits == 5);
    SPULE_CHECK(cfg.num_routed_experts == 8);

    spule::loader::SafetensorsArchive archive;
    SPULE_CHECK(archive.open(tmp_dir.string(), err));
    SPULE_CHECK(archive.shard_count() == 2);
    const size_t expected_total = 2 * 4 + 2 + 2 + 8 * 2 * 4;
    SPULE_CHECK(archive.tensors().size() == expected_total);

    // read_mapped(): ranges inside a mapped shard come back through pread() (counted in rchar),
    // byte-identical to the mapping; other host memory is copied.
    {
        auto rchar = []() -> long long {
            std::ifstream io("/proc/self/io");
            std::string key;
            long long v = -1;
            while (io >> key >> v) {
                if (key == "rchar:") return v;
            }
            return -1;
        };
        const auto* emb_t = archive.find("model.language_model.embed_tokens.trellis");
        SPULE_CHECK(emb_t != nullptr && emb_t->nbytes == 16u * 1164u * 2u);
        const size_t offs[3] = {0, 1, 4093};
        for (size_t off : offs) {
            const size_t n = emb_t->nbytes - off - 3;
            std::vector<uint8_t> got(n, 0);
            const long long before = rchar();
            SPULE_CHECK(spule::loader::read_mapped(got.data(), emb_t->data + off, n, err));
            const long long after = rchar();
            SPULE_CHECK(std::memcmp(got.data(), emb_t->data + off, n) == 0);
            SPULE_CHECK(before < 0 || after - before >= static_cast<long long>(n));
        }
        std::vector<uint8_t> heap(100, 0x5A), dst(100, 0);
        SPULE_CHECK(spule::loader::read_mapped(dst.data(), heap.data(), heap.size(), err));
        SPULE_CHECK(dst == heap);

        // Two engines may load at the same time in one process (the in-process TP=2 tests): each
        // loading thread must get its own uploader (bounce slots, span buffer, pinned scratch,
        // release()), and read_mapped() must stay correct while two threads read concurrently.
        // Constructing an uploader makes no HIP call.
        spule::loader::StagedUploader* up_main = &spule::loader::staged_uploader();
        SPULE_CHECK(up_main == &spule::loader::staged_uploader());
        spule::loader::StagedUploader* up_thread[2] = {nullptr, nullptr};
        bool reads_ok[2] = {false, false};
        {
            std::vector<std::thread> threads;
            for (int t = 0; t < 2; ++t) {
                threads.emplace_back([&, t]() {
                    up_thread[t] = &spule::loader::staged_uploader();
                    bool ok = up_thread[t] == &spule::loader::staged_uploader();
                    std::string terr;
                    for (int it = 0; it < 64 && ok; ++it) {
                        const size_t off = static_cast<size_t>((it * 37 + t * 11) % 512);
                        const size_t n = emb_t->nbytes - off - static_cast<size_t>(it % 7);
                        std::vector<uint8_t> got(n, 0);
                        ok = spule::loader::read_mapped(got.data(), emb_t->data + off, n, terr) &&
                             std::memcmp(got.data(), emb_t->data + off, n) == 0;
                    }
                    reads_ok[t] = ok;
                });
            }
            for (auto& th : threads) th.join();
        }
        SPULE_CHECK(reads_ok[0] && reads_ok[1]);
        SPULE_CHECK(up_thread[0] != nullptr && up_thread[1] != nullptr);
        SPULE_CHECK(up_thread[0] != up_thread[1]);
        SPULE_CHECK(up_thread[0] != up_main && up_thread[1] != up_main);
    }

    spule::loader::Exl3ModelInventory inv;
    SPULE_CHECK(spule::loader::build_exl3_inventory(archive, inv, err));
    SPULE_CHECK(inv.dense_linears.size() == 2);
    SPULE_CHECK(inv.embeddings.size() == 1);
    SPULE_CHECK(inv.expert_groups.size() == 2);
    SPULE_CHECK(inv.companions.size() == 2);

    // Check embedding metadata
    const auto& emb = inv.embeddings[0];
    SPULE_CHECK(emb.vocab_size == 16);
    SPULE_CHECK(emb.groups == 12);
    SPULE_CHECK(emb.group_size == 256);
    SPULE_CHECK(emb.hidden_size == 3072);
    SPULE_CHECK(emb.stride_i16 == 97);
    SPULE_CHECK(emb.bits == 6);

    // The embedding must match config.json: a wider table would write past the hidden-state buffer.
    SPULE_CHECK(spule::loader::validate_exl3_embed(emb, cfg.vocab_size, cfg.hidden_size, err));
    {
        spule::loader::Exl3EmbedSpec other = emb;
        other.groups = 13;
        other.hidden_size = 13u * 256u;
        std::string shape_err;
        SPULE_CHECK(!spule::loader::validate_exl3_embed(other, cfg.vocab_size, cfg.hidden_size, shape_err));
        SPULE_CHECK(shape_err.find("[16, 3328]") != std::string::npos);
        other = emb;
        other.vocab_size = 15;
        SPULE_CHECK(!spule::loader::validate_exl3_embed(other, cfg.vocab_size, cfg.hidden_size, shape_err));
    }

    // Check dense linears K values
    bool saw_k6 = false, saw_k8 = false;
    for (const auto& d : inv.dense_linears) {
        SPULE_CHECK(d.codebook == STRIX_CODEBOOK_MUL1);
        SPULE_CHECK(d.marker == STRIX_EXL3_MARKER_MUL1);
        if (d.bits_x2 == 12) saw_k6 = true;
        if (d.bits_x2 == 16) saw_k8 = true;
    }
    SPULE_CHECK(saw_k6 && saw_k8);

    // Check expert bank layout and shared_suh detection
    bool saw_w1 = false, saw_w2 = false;
    for (const auto& g : inv.expert_groups) {
        spule::loader::ExpertBankLayout layout;
        SPULE_CHECK(spule::loader::compute_expert_bank_layout(g, layout, err));
        SPULE_CHECK(layout.num_experts == 8);
        SPULE_CHECK(layout.uniform_bits);
        SPULE_CHECK(layout.min_bits_x2 == 8 && layout.max_bits_x2 == 8);
        for (const auto& desc : layout.descriptors) {
            SPULE_CHECK((desc.trellis_byte_offset % 256u) == 0u);
        }
        if (g.proj_name == "w1") {
            SPULE_CHECK(layout.input_dim == 768 && layout.output_dim == 4096);
            SPULE_CHECK(layout.shared_suh);
            // Verify TP=2 ColumnParallel sharding and bad divisibility rejection.
            spule::loader::ExpertBankLayout sh_col;
            SPULE_CHECK(spule::loader::compute_expert_bank_layout(
                g, sh_col, err, {spule::loader::ShardMode::ColumnParallel, 1, 2}));
            SPULE_CHECK(sh_col.input_dim == 768 && sh_col.output_dim == 2048);
            SPULE_CHECK(sh_col.shared_suh);
            SPULE_CHECK(!spule::loader::compute_expert_bank_layout(
                g, sh_col, err, {spule::loader::ShardMode::ColumnParallel, 0, 3}));
            SPULE_CHECK(!spule::loader::compute_expert_bank_layout(
                g, sh_col, err, {static_cast<spule::loader::ShardMode>(99), 0, 2}));
            saw_w1 = true;
        } else if (g.proj_name == "w2") {
            SPULE_CHECK(layout.input_dim == 4096 && layout.output_dim == 768);
            SPULE_CHECK(!layout.shared_suh);
            // Verify TP=2 RowParallel sharding halves input_dim and keeps distinct suh.
            spule::loader::ExpertBankLayout sh_row;
            SPULE_CHECK(spule::loader::compute_expert_bank_layout(
                g, sh_row, err, {spule::loader::ShardMode::RowParallel, 1, 2}));
            SPULE_CHECK(sh_row.input_dim == 2048 && sh_row.output_dim == 768);
            SPULE_CHECK(!sh_row.shared_suh);
            SPULE_CHECK(!spule::loader::compute_expert_bank_layout(
                g, sh_row, err, {spule::loader::ShardMode::RowParallel, 2, 2}));
            saw_w2 = true;
        }
    }
    SPULE_CHECK(saw_w1 && saw_w2);

    // Verify embedded quantization_config in config.json skips quantization_config.json
    write_text_file(
        tmp_dir / "config.json",
        R"({"model_type":"nemochonk","vocab_size":16,"hidden_size":3072,"hybrid_layer_pattern":"M-ME","quantization_config":{"quant_method":"exl3","bits":4.12,"codebook":"mul1","head_bits":5}})");
    write_text_file(tmp_dir / "quantization_config.json", "{ invalid json that must be skipped");
    spule::loader::HfModelConfig cfg2;
    SPULE_CHECK(spule::loader::load_hf_config(tmp_dir.string(), cfg2, err));
    SPULE_CHECK(cfg2.quant.present);
    SPULE_CHECK(cfg2.quant.codebook == "mul1");
    SPULE_CHECK(cfg2.num_hidden_layers == 2);

    // Review regression tests:
    // (1) Deep JSON (>128 nesting) rejected.
    {
        const std::string deep = std::string(140, '[') + std::string(140, ']');
        spule::loader::JsonValue jv;
        std::string jerr;
        SPULE_CHECK(!spule::loader::parse_json(deep, jv, jerr));
    }

    // (2) JsonValue::as_int on 1e30 returns fallback.
    {
        spule::loader::JsonValue jv;
        std::string jerr;
        SPULE_CHECK(spule::loader::parse_json("1e30", jv, jerr));
        SPULE_CHECK(jv.as_int(-42) == -42);
    }

    // (3) Path traversal in weight_map rejected (../escape.safetensors and /etc/passwd).
    for (const char* bad_shard : {"../escape.safetensors", "/etc/passwd"}) {
        const fs::path bad_dir = tmp_dir / (bad_shard[0] == '/' ? "bad_abs" : "bad_rel");
        fs::create_directories(bad_dir, ec);
        write_text_file(bad_dir / "config.json", R"({"model_type":"nemochonk"})");
        write_text_file(
            bad_dir / "model.safetensors.index.json",
            std::string(R"({"metadata":{},"weight_map":{"x.weight":")") + bad_shard + R"("}})");
        spule::loader::SafetensorsArchive bad_arch;
        std::string aerr;
        SPULE_CHECK(!bad_arch.open(bad_dir.string(), aerr));
    }

    // (4) Zero-dim huge shape [4611686018427387904, 2, 0] rejected.
    {
        const fs::path huge_dir = tmp_dir / "huge_zero";
        fs::create_directories(huge_dir, ec);
        std::vector<SynthTensor> t = {
            {"huge.zero", "U8", {4611686018427387904LL, 2, 0}, {}},
        };
        SPULE_CHECK(write_safetensors_shard(huge_dir / "model.safetensors", t));
        spule::loader::SafetensorsArchive huge_arch;
        std::string aerr;
        SPULE_CHECK(!huge_arch.open(huge_dir.string(), aerr));
    }

    // (5) Expert .bias rejected in compute_expert_bank_layout.
    {
        SPULE_CHECK(!inv.expert_groups.empty());
        spule::loader::Exl3ExpertGroupSpec bad_group = inv.expert_groups[0];
        bad_group.experts[0].bias = &archive.tensors()[0];
        spule::loader::ExpertBankLayout bad_layout;
        std::string berr;
        SPULE_CHECK(!spule::loader::compute_expert_bank_layout(bad_group, bad_layout, berr));
    }

    // (6) Embedding .mul1 accepted and .mcg rejected.
    {
        const fs::path emb_mul1_dir = tmp_dir / "emb_mul1";
        fs::create_directories(emb_mul1_dir, ec);
        std::vector<SynthTensor> t = {
            {"embed.trellis", "I16", {4, 194}, std::vector<uint8_t>(4u * 194u * 2u, 0x22u)},
            {"embed.signs", "F16", {2, 256}, std::vector<uint8_t>(2u * 256u * 2u, 0x3Cu)},
            {"embed.mul1", "I32", {}, make_le32_bytes(STRIX_EXL3_MARKER_MUL1)},
        };
        SPULE_CHECK(write_safetensors_shard(emb_mul1_dir / "model.safetensors", t));
        spule::loader::SafetensorsArchive ea;
        spule::loader::Exl3ModelInventory ei;
        std::string eerr;
        SPULE_CHECK(ea.open(emb_mul1_dir.string(), eerr));
        SPULE_CHECK(spule::loader::build_exl3_inventory(ea, ei, eerr));
        SPULE_CHECK(ei.embeddings.size() == 1);
        SPULE_CHECK(ei.embeddings[0].codebook == STRIX_CODEBOOK_MUL1);
        SPULE_CHECK(ei.companions.empty());

        const fs::path emb_mcg_dir = tmp_dir / "emb_mcg";
        fs::create_directories(emb_mcg_dir, ec);
        t[2].name = "embed.mcg";
        t[2].bytes = make_le32_bytes(STRIX_EXL3_MARKER_MCG);
        SPULE_CHECK(write_safetensors_shard(emb_mcg_dir / "model.safetensors", t));
        spule::loader::SafetensorsArchive ea2;
        spule::loader::Exl3ModelInventory ei2;
        SPULE_CHECK(ea2.open(emb_mcg_dir.string(), eerr));
        SPULE_CHECK(!spule::loader::build_exl3_inventory(ea2, ei2, eerr));
    }

    // (7) Unaligned (odd byte offset) F16 and BF16 linear .bias accepted.
    {
        const fs::path bias_dir = tmp_dir / "unaligned_bias";
        fs::create_directories(bias_dir, ec);
        std::vector<SynthTensor> t;
        t.push_back({"pad.byte", "U8", {1}, {0x00u}});
        t.push_back({"lin16.bias", "F16", {128}, std::vector<uint8_t>(128u * 2u, 0x3Cu)});
        t.push_back({"linbf16.bias", "BF16", {128}, std::vector<uint8_t>(128u * 2u, 0x3Fu)});
        add_exl3_linear(t, "lin16", 128, 128, 8, 0x3Cu);
        add_exl3_linear(t, "linbf16", 128, 128, 8, 0x3Cu);
        SPULE_CHECK(write_safetensors_shard(bias_dir / "model.safetensors", t));
        spule::loader::SafetensorsArchive ba;
        spule::loader::Exl3ModelInventory bi;
        std::string berr;
        SPULE_CHECK(ba.open(bias_dir.string(), berr));
        SPULE_CHECK(spule::loader::build_exl3_inventory(ba, bi, berr));
        SPULE_CHECK(bi.dense_linears.size() == 2);
        bool saw_f16 = false, saw_bf16 = false;
        for (const auto& d : bi.dense_linears) {
            SPULE_CHECK(d.bias != nullptr);
            SPULE_CHECK((reinterpret_cast<uintptr_t>(d.bias->data) & 1u) == 1u);
            if (d.prefix == "lin16" && d.bias->dtype == spule::loader::DType::F16) saw_f16 = true;
            if (d.prefix == "linbf16" && d.bias->dtype == spule::loader::DType::BF16) saw_bf16 = true;
        }
        SPULE_CHECK(saw_f16 && saw_bf16);
    }

    // (7b) Low-bit experts: half rates and rates that differ inside one bank, whole and sharded.
    {
        const fs::path mix_dir = tmp_dir / "mixed_rates";
        fs::create_directories(mix_dir, ec);
        const uint16_t rates_x2[4] = {2, 3, 4, 5};  // K = 1, 1.5, 2, 2.5
        std::vector<SynthTensor> t;
        for (int e = 0; e < 4; ++e) {
            const std::string p = "model.layers.0.mlp.experts." + std::to_string(e);
            add_exl3_linear(t, p + ".w1", 256, 512, rates_x2[e], 0x3Cu);
            add_exl3_linear(t, p + ".w2", 512, 256, 3, 0x3Cu);
        }
        SPULE_CHECK(write_safetensors_shard(mix_dir / "model.safetensors", t));
        spule::loader::SafetensorsArchive ma;
        spule::loader::Exl3ModelInventory mi;
        std::string merr;
        SPULE_CHECK(ma.open(mix_dir.string(), merr));
        SPULE_CHECK(spule::loader::build_exl3_inventory(ma, mi, merr));
        SPULE_CHECK(mi.expert_groups.size() == 2);
        for (const auto& g : mi.expert_groups) {
            const bool is_w1 = (g.proj_name == "w1");
            const spule::loader::ShardMode mode =
                is_w1 ? spule::loader::ShardMode::ColumnParallel : spule::loader::ShardMode::RowParallel;
            for (const uint32_t world : {1u, 2u}) {
                spule::loader::ExpertBankLayout l;
                SPULE_CHECK(spule::loader::compute_expert_bank_layout(g, l, merr, {mode, world - 1u, world}));
                SPULE_CHECK(l.uniform_bits == !is_w1);
                SPULE_CHECK(l.min_bits_x2 == (is_w1 ? 2 : 3) && l.max_bits_x2 == (is_w1 ? 5 : 3));
                SPULE_CHECK(l.descriptors.size() == 4);
                uint64_t want = 0;
                for (int e = 0; e < 4; ++e) {
                    const uint16_t r = is_w1 ? rates_x2[e] : uint16_t{3};
                    SPULE_CHECK(l.descriptors[e].bits_x2 == r);
                    SPULE_CHECK(l.descriptors[e].trellis_byte_offset == want);
                    // 32 x 16 tiles of 16 * r bytes, each expert padded to 256 bytes.
                    want += ((512ull / world) * 16u * r + 255u) / 256u * 256u;
                }
                SPULE_CHECK(l.total_trellis_bytes == want);
            }
        }

        // Half rates need the mul1 codebook and are for routed experts only; there is no K = 4.5.
        struct BadRate { const char* name; const char* prefix; uint16_t bits_x2; bool mul1; const char* why; };
        const BadRate bad_rates[] = {
            {"half_3inst", "model.layers.0.mlp.experts.0.w1", 3, false, "mul1"},
            {"half_k45", "model.layers.0.mlp.experts.0.w1", 9, true, "out of supported range"},
            {"half_dense", "model.layers.0.mlp.w1", 5, true, "routed experts only"},
        };
        for (const BadRate& bad : bad_rates) {
            const fs::path bad_dir = tmp_dir / bad.name;
            fs::create_directories(bad_dir, ec);
            std::vector<SynthTensor> bt;
            add_exl3_linear(bt, bad.prefix, 256, 512, bad.bits_x2, 0x3Cu);
            if (!bad.mul1) bt.pop_back();
            SPULE_CHECK(write_safetensors_shard(bad_dir / "model.safetensors", bt));
            spule::loader::SafetensorsArchive ba;
            spule::loader::Exl3ModelInventory bi;
            std::string berr;
            SPULE_CHECK(ba.open(bad_dir.string(), berr));
            SPULE_CHECK(!spule::loader::build_exl3_inventory(ba, bi, berr));
            SPULE_CHECK(berr.find(bad.why) != std::string::npos);
        }
    }

    // (8) Vision config + preprocessor_config.json parsing, negative ID fallback, longest_edge override,
    // and malformed preprocessor_config.json rejection.
    {
        const fs::path vis_dir = tmp_dir / "vision_cfg";
        fs::create_directories(vis_dir, ec);
        write_text_file(
            vis_dir / "config.json",
            R"({"model_type":"nemochonk","vocab_size":100,"hidden_size":3072,"spatial_merge_size":2,"image_token_id":-1,"image_break_token_id":12,"image_end_token_id":13,"vision_config":{"hidden_size":2048,"intermediate_size":4096,"num_hidden_layers":30,"num_attention_heads":16,"head_dim":128,"patch_size":14,"image_size":1540,"image_token_id":10,"rope_theta":10000.0,"rms_norm_eps":1e-5}})");
        write_text_file(
            vis_dir / "preprocessor_config.json",
            R"({"size":{"longest_edge":2016},"image_mean":[0.5,0.4,0.3],"image_std":[0.2,0.25,0.3]})");
        spule::loader::HfModelConfig vcfg;
        std::string verr;
        SPULE_CHECK(spule::loader::load_hf_config(vis_dir.string(), vcfg, verr));
        SPULE_CHECK(vcfg.has_vision);
        SPULE_CHECK(vcfg.vision_hidden_size == 2048);
        SPULE_CHECK(vcfg.vision_patch_size == 14);
        SPULE_CHECK(vcfg.spatial_merge_size == 2);
        // Negative root image_token_id=-1 must fall back to vision_config.image_token_id=10 (not 0).
        SPULE_CHECK(vcfg.image_token_id == 10);
        SPULE_CHECK(vcfg.image_break_token_id == 12);
        SPULE_CHECK(vcfg.image_end_token_id == 13);
        // preprocessor_config.json longest_edge overrides config.json image_size (even when larger).
        SPULE_CHECK(vcfg.vision_image_size == 2016);
        SPULE_CHECK(vcfg.vision_image_mean[0] > 0.49f && vcfg.vision_image_mean[0] < 0.51f);
        SPULE_CHECK(vcfg.vision_image_std[2] > 0.29f && vcfg.vision_image_std[2] < 0.31f);

        // Malformed preprocessor_config.json (bad image_std length) must fail load_hf_config.
        write_text_file(
            vis_dir / "preprocessor_config.json",
            R"({"image_std":[0.2,0.3]})");
        spule::loader::HfModelConfig vcfg_bad;
        SPULE_CHECK(!spule::loader::load_hf_config(vis_dir.string(), vcfg_bad, verr));

        // Corrupt JSON in preprocessor_config.json must also fail load_hf_config.
        write_text_file(vis_dir / "preprocessor_config.json", "{ not valid json");
        SPULE_CHECK(!spule::loader::load_hf_config(vis_dir.string(), vcfg_bad, verr));
    }

    std::printf("test_loader_synthetic: PASS\n");
    return 0;
}
