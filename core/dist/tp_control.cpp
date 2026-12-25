// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "dist/tp_control.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <unordered_map>
#include <utility>
#include <vector>

#include "dist/tcp_bootstrap.hpp"

namespace spule::dist {

namespace {

constexpr uint32_t kCtrlReqMagic = 0x53504354u;  // "SPCT"
constexpr uint32_t kCtrlRepMagic = 0x53504352u;  // "SPCR"
constexpr uint8_t kLoadStatusOk = 0x5Au;
constexpr uint8_t kLoadStatusFail = 0xEEu;
// Ranks finish loading at different times (page cache, swap, disk): NemoChonk-Flash takes 9-16 min
// per rank, and minutes of skew between the ranks are normal.
constexpr uint32_t kLoadReadyTimeoutSec = 900u;

void set_ctrl_timeout_sec(int fd, uint32_t sec) noexcept {
    if (fd < 0) return;
    struct timeval tv{};
    tv.tv_sec = static_cast<time_t>(sec);
    tv.tv_usec = 0;
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

void mix_env_flag(uint64_t& h, const char* name, bool default_val) noexcept;
void mix_env_str(uint64_t& h, const char* name) noexcept;
void mix_env_present(uint64_t& h, const char* name) noexcept;

enum class ControlOp : uint32_t {
    CreateSession = 1u,
    ForkSession = 2u,
    ResetSession = 3u,
    DestroySession = 4u,
    Prefill = 5u,
    DecodeStep = 6u,
    Close = 7u,
    PrefillMultimodal = 8u,
    ReserveSession = 9u,  // grow a session's KV caches to arg0 rows before a compute op
    SaveSession = 10u,    // arg0 nonce, payload the snapshot key
    LoadSession = 11u,    // payload WireLoadSession
    PruneSnapshots = 12u, // arg0 key count, payload the keys to keep
    ArmPrefixForks = 13u, // sid the source, arg0 count, payload WirePrefixFork[count]
};

// Bump with every change to the control wire format (an opcode, a header or payload
// layout): it is part of the TP fingerprint, so ranks that speak different formats
// refuse each other at the handshake instead of failing on the first request that differs.
constexpr uint32_t kControlWireVersion = 4u;

// Bump when a kernel changes the bits of a result that every rank computes for itself: the indexer
// (its scores pick the positions the heads of a rank attend to). Also part of the fingerprint.
constexpr uint32_t kReplicatedKernelRevision = 2u;

constexpr size_t kMaxTpImages = 64u;
constexpr uint64_t kMaxPruneKeys = 1u << 20;
constexpr uint64_t kMaxTpMultimodalBytes = 256ull * 1024ull * 1024ull;

struct WirePrefixFork {
    uint32_t at = 0u;
    uint32_t pad = 0u;
    uint64_t dst_sid = 0u;
};
static_assert(sizeof(WirePrefixFork) == 16, "WirePrefixFork size mismatch");

struct WireImageDesc {
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t token_offset = 0u;
    uint32_t rgb_bytes_len = 0u;
};
static_assert(sizeof(WireImageDesc) == 16, "WireImageDesc size mismatch");

struct WireLoadSession {
    uint8_t key[spule::engine::kSnapshotKeyBytes];
    uint64_t nonce = 0u;
    uint32_t pos = 0u;
    uint32_t mtp_pos = 0u;
    uint32_t flags = 0u;
    uint32_t reserved = 0u;
};
static_assert(sizeof(WireLoadSession) == 56, "WireLoadSession size mismatch");

struct ControlMsgHeader {
    uint32_t magic = kCtrlReqMagic;
    uint32_t op = 0u;
    uint64_t sid = 0u;
    uint64_t arg0 = 0u;
    uint32_t payload_bytes = 0u;
    uint32_t reserved = 0u;
};
static_assert(sizeof(ControlMsgHeader) == 32, "ControlMsgHeader size mismatch");

struct ControlReply {
    uint32_t magic = kCtrlRepMagic;
    int32_t status = static_cast<int32_t>(SPULE_OK);
};
static_assert(sizeof(ControlReply) == 8, "ControlReply size mismatch");

bool send_all_ctrl(int fd, const void* buf, size_t len) {
    const auto* p = static_cast<const uint8_t*>(buf);
    while (len > 0u) {
        const ssize_t n = ::send(fd, p, len, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        p += static_cast<size_t>(n);
        len -= static_cast<size_t>(n);
    }
    return true;
}

bool recv_all_ctrl(int fd, void* buf, size_t len) {
    auto* p = static_cast<uint8_t*>(buf);
    while (len > 0u) {
        const ssize_t n = ::recv(fd, p, len, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        p += static_cast<size_t>(n);
        len -= static_cast<size_t>(n);
    }
    return true;
}

inline void fnv1a_mix(uint64_t& h, const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 0x00000100000001B3ull;
    }
}

template <typename T>
inline void fnv1a_val(uint64_t& h, T v) noexcept {
    fnv1a_mix(h, &v, sizeof(v));
}

inline void fnv1a_str(uint64_t& h, const std::string& s) noexcept {
    fnv1a_val(h, static_cast<uint64_t>(s.size()));
    fnv1a_mix(h, s.data(), s.size());
}

void mix_env_flag(uint64_t& h, const char* name, bool default_val) noexcept {
    const char* v = std::getenv(name);
    const bool enabled = (!v || !v[0])
        ? default_val
        : (std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "FALSE") != 0);
    fnv1a_val(h, static_cast<uint8_t>(enabled ? 1u : 0u));
}

void mix_env_str(uint64_t& h, const char* name) noexcept {
    const char* v = std::getenv(name);
    const size_t n = (v && v[0]) ? std::strlen(v) : 0u;
    fnv1a_val(h, static_cast<uint64_t>(n));
    if (n > 0u) fnv1a_mix(h, v, n);
}

// Only whether the variable is set (non-empty): its value may be a node-local path.
void mix_env_present(uint64_t& h, const char* name) noexcept {
    const char* v = std::getenv(name);
    fnv1a_val(h, static_cast<uint8_t>((v && v[0]) ? 1u : 0u));
}

}  // namespace

uint64_t compute_tp_model_fingerprint(
    const SpuleEngineConfig& cfg,
    const loader::HfModelConfig& mcfg) noexcept {
    uint64_t h = 0xCBF29CE484222325ull;
    // Builds that differ in the C ABI (whose structs cross the wire) or the control format.
    fnv1a_val(h, static_cast<uint32_t>(SPULE_API_VERSION));
    fnv1a_val(h, kControlWireVersion);
    fnv1a_val(h, kReplicatedKernelRevision);
    fnv1a_str(h, mcfg.model_type);
    fnv1a_str(h, mcfg.hybrid_layer_pattern);
    fnv1a_val(h, mcfg.vocab_size);
    fnv1a_val(h, mcfg.hidden_size);
    fnv1a_val(h, mcfg.num_hidden_layers);
    fnv1a_val(h, mcfg.intermediate_size);
    fnv1a_val(h, mcfg.num_attention_heads);
    fnv1a_val(h, mcfg.num_key_value_heads);
    fnv1a_val(h, mcfg.head_dim);
    fnv1a_val(h, mcfg.num_qk_heads);
    fnv1a_val(h, mcfg.num_v_heads);
    fnv1a_val(h, mcfg.qk_head_dim);
    fnv1a_val(h, mcfg.v_head_dim);
    fnv1a_val(h, mcfg.num_householder);
    fnv1a_val(h, mcfg.num_routed_experts);
    fnv1a_val(h, mcfg.num_experts_per_tok);
    fnv1a_val(h, mcfg.moe_expert_latent_dim);
    fnv1a_val(h, mcfg.moe_expert_hidden_dim);
    fnv1a_val(h, mcfg.dsa_n_heads);
    fnv1a_val(h, mcfg.dsa_head_dim);
    fnv1a_val(h, mcfg.dsa_topk);
    fnv1a_val(h, mcfg.mtp_dsa_topk);
    fnv1a_val(h, mcfg.mtp_num_hidden_layers);
    fnv1a_val(h, static_cast<uint8_t>(mcfg.mtp_is_moe ? 1u : 0u));

    // Quantization metadata so two different EXL3 quants of the same model never pair silently.
    fnv1a_val(h, static_cast<uint8_t>(mcfg.quant.present ? 1u : 0u));
    fnv1a_str(h, mcfg.quant.quant_method);
    fnv1a_str(h, mcfg.quant.version);
    fnv1a_val(h, mcfg.quant.bits);
    fnv1a_val(h, mcfg.quant.head_bits);
    fnv1a_val(h, mcfg.quant.vision_bits);
    fnv1a_val(h, mcfg.quant.mtp_bits);
    fnv1a_str(h, mcfg.quant.codebook);
    fnv1a_str(h, mcfg.quant.out_scales);

    // Engine config fields that control scratch / MTP / KV cache / vision layout.
    fnv1a_val(h, cfg.max_context);
    fnv1a_val(h, static_cast<uint8_t>(cfg.kv_fp8 ? 1u : 0u));
    fnv1a_val(h, static_cast<uint8_t>(cfg.enable_mtp ? 1u : 0u));
    fnv1a_val(h, cfg.enable_mtp ? cfg.mtp_drafts : 0u);
    fnv1a_val(h, static_cast<uint8_t>(cfg.enable_vision ? 1u : 0u));
    fnv1a_val(h, static_cast<uint8_t>(mcfg.has_vision ? 1u : 0u));
    if (mcfg.has_vision && cfg.enable_vision) {
        fnv1a_val(h, mcfg.vision_hidden_size);
        fnv1a_val(h, mcfg.vision_intermediate_size);
        fnv1a_val(h, mcfg.vision_num_layers);
        fnv1a_val(h, mcfg.vision_num_heads);
        fnv1a_val(h, mcfg.vision_head_dim);
        fnv1a_val(h, mcfg.vision_patch_size);
        fnv1a_val(h, mcfg.vision_image_size);
        fnv1a_val(h, mcfg.spatial_merge_size);
        fnv1a_val(h, mcfg.image_token_id);
        fnv1a_val(h, mcfg.image_break_token_id);
        fnv1a_val(h, mcfg.image_end_token_id);
        fnv1a_val(h, mcfg.vision_rope_theta);
        fnv1a_val(h, mcfg.vision_rms_norm_eps);
        fnv1a_val(h, static_cast<uint8_t>(mcfg.add_pre_mm_projector_layer_norm ? 1u : 0u));
        fnv1a_val(h, static_cast<uint8_t>(mcfg.adapter_bias ? 1u : 0u));
        for (int c = 0; c < 3; ++c) {
            fnv1a_val(h, mcfg.vision_image_mean[c]);
            fnv1a_val(h, mcfg.vision_image_std[c]);
        }
    }

    // Runtime env knobs that alter the count or shape of RDMA collectives / MTP loop iterations.
    mix_env_flag(h, "SPULE_NO_AUX_STREAM", false);
    mix_env_flag(h, "SPULE_NO_DMB", false);
    mix_env_flag(h, "SPULE_DMB_REFERENCE", false);
    mix_env_flag(h, "SPULE_PROFILE", false);
    mix_env_flag(h, "SPULE_NO_Q1S_DRAFT", false);
    mix_env_flag(h, "SPULE_MTP_ADAPTIVE", true);
    mix_env_flag(h, "SPULE_COUPLED_SAMPLING", true);
    mix_env_flag(h, "SPULE_RDMA_FP32", false);
    mix_env_flag(h, "SPULE_RDMA_STREAM", true);
    mix_env_flag(h, "SPULE_RDMA_HOST_SYNC", false);
    // Sampling with or without the min_p device filter issues different collectives. The extra
    // byte also keeps builds from before the filter (other collectives) from pairing with this one.
    mix_env_flag(h, "SPULE_SAMPLE_HOST", false);
    mix_env_str(h, "SPULE_PREFILL_CHUNK");
    mix_env_str(h, "SPULE_FOREIGN_ROWS");  // skips the MTP draft collectives
    mix_env_str(h, "SPULE_KV_GRANULE");
    mix_env_str(h, "SPULE_MTP_GAMMA");
    // Parity dumps turn the DMB prefill off on the rank that dumps, which changes its collective
    // sequence; a dump on one node only would hang. The paths differ per node, so only presence.
    mix_env_present(h, "SPULE_DUMP_DIR");
    // Other kernels for the replicated k/v projections of the attention.
    mix_env_flag(h, "SPULE_NO_GDP_GROUP", false);
    // The 64 KiB fused GEMV selects other kernels for the replicated EXL3 indexer: a per-node
    // difference would make the ranks' top-k diverge. Hashed as the engine resolves it (default
    // on for Flash), so "1" and "true", or unset and the explicit default, still pair.
    mix_env_flag(h, "SPULE_FUSED_BOTH_LDS64", mcfg.dialect == loader::ConfigDialect::MistralLarge5);
    return h;
}

TpControlLeader::TpControlLeader(int fd, uint32_t rdma_timeout_ms) noexcept
    : fd_(fd),
      rpc_timeout_sec_(std::max<uint32_t>(30u, (rdma_timeout_ms + 999u) / 1000u + 10u)),
      broken_(fd < 0) {
    apply_rpc_timeouts();
}

void TpControlLeader::apply_rpc_timeouts() noexcept {
    set_ctrl_timeout_sec(fd_, rpc_timeout_sec_);
    timeout_overridden_ = false;
}

void TpControlLeader::mark_broken() noexcept {
    if (!broken_ && fd_ >= 0) {
        (void)::shutdown(fd_, SHUT_RDWR);
    }
    broken_ = true;
}

SpuleStatus TpControlLeader::exchange_load_ready(bool local_ok, std::string& err) {
    if (is_broken()) {
        err = "TP control channel is broken";
        return SPULE_ERR_RDMA;
    }
    set_ctrl_timeout_sec(fd_, kLoadReadyTimeoutSec);
    const uint8_t tx = local_ok ? kLoadStatusOk : kLoadStatusFail;
    uint8_t rx = 0u;
    const bool io_ok = send_all_ctrl(fd_, &tx, 1u) && recv_all_ctrl(fd_, &rx, 1u);
    apply_rpc_timeouts();
    if (!io_ok) {
        mark_broken();
        err = "failed to exchange post-load readiness with TP worker";
        return SPULE_ERR_RDMA;
    }
    if (!local_ok) {
        mark_broken();
        return SPULE_ERR_INTERNAL;
    }
    if (rx != kLoadStatusOk) {
        mark_broken();
        err = "TP worker failed to load model";
        return SPULE_ERR_RDMA;
    }
    return SPULE_OK;
}

SpuleStatus TpControlLeader::recv_reply(std::string& err) {
    if (is_broken()) {
        err = "TP control channel is broken";
        return SPULE_ERR_RDMA;
    }
    ControlReply rep{};
    const bool ok = recv_all_ctrl(fd_, &rep, sizeof(rep));
    if (timeout_overridden_) {
        apply_rpc_timeouts();
    }
    if (!ok || rep.magic != kCtrlRepMagic) {
        mark_broken();
        err = "failed to receive TP worker control reply";
        return SPULE_ERR_RDMA;
    }
    const auto st = static_cast<SpuleStatus>(rep.status);
    if (st != SPULE_OK) {
        err = std::string("TP worker returned error: ") + spule_status_str(st);
    }
    return st;
}

SpuleStatus TpControlLeader::create_session(uint64_t sid, std::string& err) {
    if (is_broken()) {
        err = "TP control channel is broken";
        return SPULE_ERR_RDMA;
    }
    ControlMsgHeader hdr{};
    hdr.op = static_cast<uint32_t>(ControlOp::CreateSession);
    hdr.sid = sid;
    if (!send_all_ctrl(fd_, &hdr, sizeof(hdr))) {
        mark_broken();
        err = "failed to send CreateSession to TP worker";
        return SPULE_ERR_RDMA;
    }
    return recv_reply(err);
}

SpuleStatus TpControlLeader::fork_session(uint64_t src_sid, uint64_t dst_sid, std::string& err) {
    if (is_broken()) {
        err = "TP control channel is broken";
        return SPULE_ERR_RDMA;
    }
    ControlMsgHeader hdr{};
    hdr.op = static_cast<uint32_t>(ControlOp::ForkSession);
    hdr.sid = dst_sid;
    hdr.arg0 = src_sid;
    if (!send_all_ctrl(fd_, &hdr, sizeof(hdr))) {
        mark_broken();
        err = "failed to send ForkSession to TP worker";
        return SPULE_ERR_RDMA;
    }
    return recv_reply(err);
}

SpuleStatus TpControlLeader::arm_prefix_forks(uint64_t src_sid,
                                              const uint32_t* at,
                                              const uint64_t* dst_sids,
                                              size_t n,
                                              std::string& err) {
    if (is_broken()) {
        err = "TP control channel is broken";
        return SPULE_ERR_RDMA;
    }
    if (n == 0u || n > models::NemoChonkEngine::kMaxPrefixForks) {
        err = "prefix fork count out of range";
        return SPULE_ERR_INVALID_ARG;
    }
    WirePrefixFork forks[models::NemoChonkEngine::kMaxPrefixForks];
    for (size_t i = 0; i < n; ++i) {
        forks[i].at = at[i];
        forks[i].dst_sid = dst_sids[i];
    }
    ControlMsgHeader hdr{};
    hdr.op = static_cast<uint32_t>(ControlOp::ArmPrefixForks);
    hdr.sid = src_sid;
    hdr.arg0 = n;
    hdr.payload_bytes = static_cast<uint32_t>(n * sizeof(WirePrefixFork));
    if (!send_all_ctrl(fd_, &hdr, sizeof(hdr)) || !send_all_ctrl(fd_, forks, n * sizeof(WirePrefixFork))) {
        mark_broken();
        err = "failed to send ArmPrefixForks to TP worker";
        return SPULE_ERR_RDMA;
    }
    return recv_reply(err);
}

SpuleStatus TpControlLeader::reset_session(uint64_t sid, std::string& err) {
    if (is_broken()) {
        err = "TP control channel is broken";
        return SPULE_ERR_RDMA;
    }
    ControlMsgHeader hdr{};
    hdr.op = static_cast<uint32_t>(ControlOp::ResetSession);
    hdr.sid = sid;
    if (!send_all_ctrl(fd_, &hdr, sizeof(hdr))) {
        mark_broken();
        err = "failed to send ResetSession to TP worker";
        return SPULE_ERR_RDMA;
    }
    return recv_reply(err);
}

SpuleStatus TpControlLeader::reserve_session(uint64_t sid, uint32_t rows, std::string& err) {
    if (is_broken()) {
        err = "TP control channel is broken";
        return SPULE_ERR_RDMA;
    }
    ControlMsgHeader hdr{};
    hdr.op = static_cast<uint32_t>(ControlOp::ReserveSession);
    hdr.sid = sid;
    hdr.arg0 = rows;
    if (!send_all_ctrl(fd_, &hdr, sizeof(hdr))) {
        mark_broken();
        err = "failed to send ReserveSession to TP worker";
        return SPULE_ERR_RDMA;
    }
    return recv_reply(err);
}

SpuleStatus TpControlLeader::destroy_session(uint64_t sid, std::string& err) {
    if (is_broken()) {
        err = "TP control channel is broken";
        return SPULE_ERR_RDMA;
    }
    ControlMsgHeader hdr{};
    hdr.op = static_cast<uint32_t>(ControlOp::DestroySession);
    hdr.sid = sid;
    if (!send_all_ctrl(fd_, &hdr, sizeof(hdr))) {
        mark_broken();
        err = "failed to send DestroySession to TP worker";
        return SPULE_ERR_RDMA;
    }
    return recv_reply(err);
}

void TpControlLeader::send_close() noexcept {
    if (is_broken()) return;
    ControlMsgHeader hdr{};
    hdr.op = static_cast<uint32_t>(ControlOp::Close);
    if (send_all_ctrl(fd_, &hdr, sizeof(hdr))) {
        ControlReply rep{};
        (void)recv_all_ctrl(fd_, &rep, sizeof(rep));
    }
    broken_ = true;
}

SpuleStatus TpControlLeader::send_save_session(uint64_t sid,
                                               const uint8_t* key,
                                               uint64_t nonce,
                                               std::string& err) {
    if (is_broken()) {
        err = "TP control channel is broken";
        return SPULE_ERR_RDMA;
    }
    ControlMsgHeader hdr{};
    hdr.op = static_cast<uint32_t>(ControlOp::SaveSession);
    hdr.sid = sid;
    hdr.arg0 = nonce;
    hdr.payload_bytes = static_cast<uint32_t>(spule::engine::kSnapshotKeyBytes);
    if (!send_all_ctrl(fd_, &hdr, sizeof(hdr)) || !send_all_ctrl(fd_, key, spule::engine::kSnapshotKeyBytes)) {
        mark_broken();
        err = "failed to send SaveSession to TP worker";
        return SPULE_ERR_RDMA;
    }
    return SPULE_OK;
}

SpuleStatus TpControlLeader::send_load_session(uint64_t sid,
                                               const uint8_t* key,
                                               const models::NemoChonkEngine::SnapshotInfo& rank0,
                                               std::string& err) {
    if (is_broken()) {
        err = "TP control channel is broken";
        return SPULE_ERR_RDMA;
    }
    WireLoadSession req{};
    std::memcpy(req.key, key, spule::engine::kSnapshotKeyBytes);
    req.nonce = rank0.nonce;
    req.pos = rank0.pos;
    req.mtp_pos = rank0.mtp_pos;
    req.flags = rank0.flags;
    ControlMsgHeader hdr{};
    hdr.op = static_cast<uint32_t>(ControlOp::LoadSession);
    hdr.sid = sid;
    hdr.payload_bytes = static_cast<uint32_t>(sizeof(req));
    if (!send_all_ctrl(fd_, &hdr, sizeof(hdr)) || !send_all_ctrl(fd_, &req, sizeof(req))) {
        mark_broken();
        err = "failed to send LoadSession to TP worker";
        return SPULE_ERR_RDMA;
    }
    return SPULE_OK;
}

SpuleStatus TpControlLeader::send_prune_snapshots(const uint8_t* keys, size_t n, std::string& err) {
    if (is_broken()) {
        err = "TP control channel is broken";
        return SPULE_ERR_RDMA;
    }
    if (n > kMaxPruneKeys) {
        err = "too many snapshot keys to keep";
        return SPULE_ERR_INVALID_ARG;
    }
    ControlMsgHeader hdr{};
    hdr.op = static_cast<uint32_t>(ControlOp::PruneSnapshots);
    hdr.arg0 = n;
    hdr.payload_bytes = static_cast<uint32_t>(n * spule::engine::kSnapshotKeyBytes);
    if (!send_all_ctrl(fd_, &hdr, sizeof(hdr)) ||
        (n > 0u && !send_all_ctrl(fd_, keys, n * spule::engine::kSnapshotKeyBytes))) {
        mark_broken();
        err = "failed to send PruneSnapshots to TP worker";
        return SPULE_ERR_RDMA;
    }
    return SPULE_OK;
}

SpuleStatus TpControlLeader::send_prefill(
    uint64_t sid,
    const uint32_t* tokens,
    size_t n_tokens,
    std::string& err) {
    if (is_broken()) {
        err = "TP control channel is broken";
        return SPULE_ERR_RDMA;
    }
    if (n_tokens > (1u << 26)) {
        err = "prefill token count exceeds TP control limit";
        return SPULE_ERR_INVALID_ARG;
    }
    ControlMsgHeader hdr{};
    hdr.op = static_cast<uint32_t>(ControlOp::Prefill);
    hdr.sid = sid;
    hdr.arg0 = static_cast<uint64_t>(n_tokens);
    hdr.payload_bytes = static_cast<uint32_t>(n_tokens * sizeof(uint32_t));
    if (!send_all_ctrl(fd_, &hdr, sizeof(hdr)) ||
        (hdr.payload_bytes > 0u && !send_all_ctrl(fd_, tokens, hdr.payload_bytes))) {
        mark_broken();
        err = "failed to send Prefill command to TP worker";
        return SPULE_ERR_RDMA;
    }
    return SPULE_OK;
}

SpuleStatus TpControlLeader::send_prefill_multimodal(
    uint64_t sid,
    const uint32_t* tokens,
    size_t n_tokens,
    const SpuleImageInput* images,
    size_t n_images,
    std::string& err) {
    if (n_images == 0u) {
        return send_prefill(sid, tokens, n_tokens, err);
    }
    if (is_broken()) {
        err = "TP control channel is broken";
        return SPULE_ERR_RDMA;
    }
    if (n_tokens > (1u << 26) || n_images > kMaxTpImages || !images) {
        err = "multimodal prefill exceeds TP control limits";
        return SPULE_ERR_INVALID_ARG;
    }

    std::vector<WireImageDesc> descs(n_images);
    uint64_t total_payload = static_cast<uint64_t>(n_tokens) * sizeof(uint32_t) +
                             static_cast<uint64_t>(n_images) * sizeof(WireImageDesc);
    if (total_payload > kMaxTpMultimodalBytes) {
        err = "multimodal prefill metadata exceeds TP control byte limit";
        return SPULE_ERR_INVALID_ARG;
    }
    for (size_t i = 0; i < n_images; ++i) {
        const SpuleImageInput& im = images[i];
        if (!im.rgb_bytes || im.width == 0u || im.height == 0u) {
            err = "invalid image input for TP multimodal prefill";
            return SPULE_ERR_INVALID_ARG;
        }
        const uint64_t px = static_cast<uint64_t>(im.width) * static_cast<uint64_t>(im.height);
        if (px > kMaxTpMultimodalBytes / 3ull) {
            err = "multimodal prefill image dimensions exceed TP control byte limit";
            return SPULE_ERR_INVALID_ARG;
        }
        const uint64_t rgb_len = px * 3ull;
        if (rgb_len > kMaxTpMultimodalBytes - total_payload) {
            err = "multimodal prefill payload exceeds TP control byte limit";
            return SPULE_ERR_INVALID_ARG;
        }
        descs[i].width = im.width;
        descs[i].height = im.height;
        descs[i].token_offset = im.token_offset;
        descs[i].rgb_bytes_len = static_cast<uint32_t>(rgb_len);
        total_payload += rgb_len;
    }

    // Scale RPC timeout to cover multi-image vision encoding on the worker rank.
    const uint32_t mm_timeout =
        std::max<uint32_t>(rpc_timeout_sec_, 60u + static_cast<uint32_t>(n_images) * 5u);
    set_ctrl_timeout_sec(fd_, mm_timeout);
    timeout_overridden_ = true;

    ControlMsgHeader hdr{};
    hdr.op = static_cast<uint32_t>(ControlOp::PrefillMultimodal);
    hdr.sid = sid;
    hdr.arg0 = static_cast<uint64_t>(n_tokens);
    hdr.payload_bytes = static_cast<uint32_t>(total_payload);
    hdr.reserved = static_cast<uint32_t>(n_images);

    if (!send_all_ctrl(fd_, &hdr, sizeof(hdr)) ||
        (n_tokens > 0u && !send_all_ctrl(fd_, tokens, n_tokens * sizeof(uint32_t))) ||
        !send_all_ctrl(fd_, descs.data(), descs.size() * sizeof(WireImageDesc))) {
        apply_rpc_timeouts();
        mark_broken();
        err = "failed to send PrefillMultimodal header/metadata to TP worker";
        return SPULE_ERR_RDMA;
    }
    for (size_t i = 0; i < n_images; ++i) {
        if (!send_all_ctrl(fd_, images[i].rgb_bytes, descs[i].rgb_bytes_len)) {
            apply_rpc_timeouts();
            mark_broken();
            err = "failed to send PrefillMultimodal image bytes to TP worker";
            return SPULE_ERR_RDMA;
        }
    }
    return SPULE_OK;
}

SpuleStatus TpControlLeader::send_decode_step(
    uint64_t sid,
    const SpuleSamplingParams& params,
    uint32_t max_out,
    std::string& err) {
    if (is_broken()) {
        err = "TP control channel is broken";
        return SPULE_ERR_RDMA;
    }
    ControlMsgHeader hdr{};
    hdr.op = static_cast<uint32_t>(ControlOp::DecodeStep);
    hdr.sid = sid;
    hdr.arg0 = static_cast<uint64_t>(max_out);
    hdr.payload_bytes = static_cast<uint32_t>(sizeof(SpuleSamplingParams));
    if (!send_all_ctrl(fd_, &hdr, sizeof(hdr)) ||
        !send_all_ctrl(fd_, &params, sizeof(SpuleSamplingParams))) {
        mark_broken();
        err = "failed to send DecodeStep command to TP worker";
        return SPULE_ERR_RDMA;
    }
    return SPULE_OK;
}

SpuleStatus tp_worker_exchange_load_ready(
    int control_fd,
    bool local_ok,
    std::string& err) {
    if (control_fd < 0) {
        err = "invalid TP worker control_fd";
        return SPULE_ERR_INVALID_ARG;
    }
    // A leader that still loads answers the probes; one that is gone does not.
    (void)enable_dead_peer_detection(control_fd);
    set_ctrl_timeout_sec(control_fd, kLoadReadyTimeoutSec);
    uint8_t rx = 0u;
    const uint8_t tx = local_ok ? kLoadStatusOk : kLoadStatusFail;
    const bool io_ok = recv_all_ctrl(control_fd, &rx, 1u) && send_all_ctrl(control_fd, &tx, 1u);
    set_ctrl_timeout_sec(control_fd, 0u);
    if (!io_ok) {
        err = "failed to exchange post-load readiness with TP leader";
        return SPULE_ERR_RDMA;
    }
    if (!local_ok) {
        return SPULE_ERR_INTERNAL;
    }
    if (rx != kLoadStatusOk) {
        err = "TP leader failed to load model";
        return SPULE_ERR_RDMA;
    }
    return SPULE_OK;
}

SpuleStatus run_tp_worker_loop(
    models::NemoChonkEngine& engine,
    int control_fd,
    std::string& err) {
    if (control_fd < 0) {
        err = "invalid TP worker control_fd";
        return SPULE_ERR_INVALID_ARG;
    }

    // The loop below waits for commands without a time limit.
    (void)enable_dead_peer_detection(control_fd);

    std::unordered_map<uint64_t, std::unique_ptr<models::NemoChonkSession>> sessions;
    std::vector<uint32_t> token_buf;
    std::vector<uint32_t> out_tok_buf;
    std::vector<uint8_t> rgb_arena;
    constexpr size_t kRgbArenaKeepCap = 32u * 1024u * 1024u;

    // Guarantee GPU stream drain and graph/session teardown on every exit path (normal or error).
    struct WorkerCleanupGuard {
        models::NemoChonkEngine& eng;
        std::unordered_map<uint64_t, std::unique_ptr<models::NemoChonkSession>>& sess;
        ~WorkerCleanupGuard() noexcept {
            for (auto& kv : sess) {
                eng.on_session_destroy(kv.second.get());
            }
            eng.sync_stream();
            sess.clear();
        }
    } cleanup_guard{engine, sessions};

    auto send_reply = [&](SpuleStatus st) -> bool {
        ControlReply rep{};
        rep.magic = kCtrlRepMagic;
        rep.status = static_cast<int32_t>(st);
        return send_all_ctrl(control_fd, &rep, sizeof(rep));
    };

    while (true) {
        ControlMsgHeader hdr{};
        if (!recv_all_ctrl(control_fd, &hdr, sizeof(hdr))) {
            err = "TP control connection closed unexpectedly by leader";
            return SPULE_ERR_RDMA;
        }
        if (hdr.magic != kCtrlReqMagic) {
            err = "TP control header magic mismatch";
            return SPULE_ERR_RDMA;
        }
        const auto op = static_cast<ControlOp>(hdr.op);
        if (op == ControlOp::Close) {
            for (auto& kv : sessions) {
                engine.on_session_destroy(kv.second.get());
            }
            engine.sync_stream();
            sessions.clear();
            // Snapshot files are complete on disk once the leader sees the reply.
            engine.drain_snapshots();
            (void)send_reply(SPULE_OK);
            return SPULE_OK;
        }

        SpuleStatus st = SPULE_OK;
        std::string op_err;

        switch (op) {
            case ControlOp::CreateSession: {
                std::unique_ptr<models::NemoChonkSession> s;
                st = engine.create_session(s, op_err);
                if (st == SPULE_OK) {
                    sessions[hdr.sid] = std::move(s);
                }
                break;
            }
            case ControlOp::ForkSession: {
                auto it = sessions.find(hdr.arg0);
                if (it == sessions.end() || !it->second) {
                    st = SPULE_ERR_INVALID_ARG;
                    op_err = "unknown source session id in ForkSession";
                } else {
                    std::unique_ptr<models::NemoChonkSession> s;
                    st = engine.fork_session(*it->second, s, op_err);
                    if (st == SPULE_OK) {
                        sessions[hdr.sid] = std::move(s);
                    }
                }
                break;
            }
            case ControlOp::ArmPrefixForks: {
                const uint64_t n = hdr.arg0;
                if (n == 0u || n > models::NemoChonkEngine::kMaxPrefixForks ||
                    hdr.payload_bytes != n * sizeof(WirePrefixFork)) {
                    err = "TP ArmPrefixForks payload mismatch";
                    return SPULE_ERR_RDMA;
                }
                WirePrefixFork forks[models::NemoChonkEngine::kMaxPrefixForks];
                if (!recv_all_ctrl(control_fd, forks, static_cast<size_t>(n) * sizeof(WirePrefixFork))) {
                    err = "TP ArmPrefixForks payload receive failed";
                    return SPULE_ERR_RDMA;
                }
                auto it = sessions.find(hdr.sid);
                if (it == sessions.end() || !it->second) {
                    st = SPULE_ERR_INVALID_ARG;
                    op_err = "unknown source session id in ArmPrefixForks";
                    break;
                }
                uint32_t at[models::NemoChonkEngine::kMaxPrefixForks];
                for (size_t i = 0; i < n; ++i) at[i] = forks[i].at;
                std::vector<std::unique_ptr<models::NemoChonkSession>> made;
                st = engine.arm_prefix_forks(*it->second, at, static_cast<size_t>(n), made, op_err);
                if (st == SPULE_OK) {
                    for (size_t i = 0; i < made.size(); ++i) {
                        sessions[forks[i].dst_sid] = std::move(made[i]);
                    }
                }
                break;
            }
            case ControlOp::ResetSession: {
                auto it = sessions.find(hdr.sid);
                if (it == sessions.end() || !it->second) {
                    st = SPULE_ERR_INVALID_ARG;
                    op_err = "unknown session id in ResetSession";
                } else {
                    st = engine.reset_session(*it->second, op_err);
                }
                break;
            }
            case ControlOp::ReserveSession: {
                auto it = sessions.find(hdr.sid);
                if (it == sessions.end() || !it->second || hdr.arg0 > UINT32_MAX) {
                    st = SPULE_ERR_INVALID_ARG;
                    op_err = "invalid session id or row count in ReserveSession";
                } else {
                    st = engine.reserve_kv(*it->second, static_cast<uint32_t>(hdr.arg0), op_err);
                }
                break;
            }
            case ControlOp::DestroySession: {
                auto it = sessions.find(hdr.sid);
                if (it != sessions.end()) {
                    engine.release_session(std::move(it->second));
                    sessions.erase(it);
                }
                st = SPULE_OK;
                break;
            }
            case ControlOp::SaveSession: {
                uint8_t key[spule::engine::kSnapshotKeyBytes];
                if (hdr.payload_bytes != sizeof(key) || !recv_all_ctrl(control_fd, key, sizeof(key))) {
                    err = "TP SaveSession payload mismatch";
                    return SPULE_ERR_RDMA;
                }
                auto it = sessions.find(hdr.sid);
                if (it == sessions.end() || !it->second) {
                    st = SPULE_ERR_INVALID_ARG;
                    op_err = "unknown session id in SaveSession";
                } else {
                    st = engine.save_snapshot(*it->second, key, hdr.arg0, nullptr, 0u, nullptr, op_err);
                }
                break;
            }
            case ControlOp::LoadSession: {
                WireLoadSession req{};
                if (hdr.payload_bytes != sizeof(req) || !recv_all_ctrl(control_fd, &req, sizeof(req))) {
                    err = "TP LoadSession payload mismatch";
                    return SPULE_ERR_RDMA;
                }
                auto it = sessions.find(hdr.sid);
                if (it == sessions.end() || !it->second) {
                    st = SPULE_ERR_INVALID_ARG;
                    op_err = "unknown session id in LoadSession";
                } else {
                    models::NemoChonkEngine::SnapshotExpect expect;
                    expect.check_peer = true;
                    expect.peer.nonce = req.nonce;
                    expect.peer.pos = req.pos;
                    expect.peer.mtp_pos = req.mtp_pos;
                    expect.peer.flags = req.flags;
                    st = engine.load_snapshot(*it->second, req.key, expect, op_err);
                }
                break;
            }
            case ControlOp::PruneSnapshots: {
                const uint64_t n = hdr.arg0;
                if (n > kMaxPruneKeys || hdr.payload_bytes != n * spule::engine::kSnapshotKeyBytes) {
                    err = "TP PruneSnapshots payload mismatch";
                    return SPULE_ERR_RDMA;
                }
                std::vector<uint8_t> keys(static_cast<size_t>(n) * spule::engine::kSnapshotKeyBytes);
                if (!keys.empty() && !recv_all_ctrl(control_fd, keys.data(), keys.size())) {
                    err = "TP PruneSnapshots payload receive failed";
                    return SPULE_ERR_RDMA;
                }
                st = engine.prune_snapshots(keys.data(), static_cast<size_t>(n), op_err);
                break;
            }
            case ControlOp::Prefill: {
                const size_t n_tokens = static_cast<size_t>(hdr.arg0);
                if (hdr.payload_bytes != n_tokens * sizeof(uint32_t)) {
                    err = "TP Prefill payload byte length mismatch";
                    return SPULE_ERR_RDMA;
                }
                token_buf.resize(n_tokens);
                if (hdr.payload_bytes > 0u &&
                    !recv_all_ctrl(control_fd, token_buf.data(), hdr.payload_bytes)) {
                    err = "failed to receive Prefill tokens from leader";
                    return SPULE_ERR_RDMA;
                }
                auto it = sessions.find(hdr.sid);
                if (it == sessions.end() || !it->second) {
                    st = SPULE_ERR_INVALID_ARG;
                    op_err = "unknown session id in Prefill";
                } else {
                    SpuleDecodeStats dummy_stats{};
                    st = engine.prefill(*it->second, token_buf.data(), n_tokens,
                                        nullptr, &dummy_stats, op_err);
                }
                break;
            }
            case ControlOp::PrefillMultimodal: {
                const size_t n_tokens = static_cast<size_t>(hdr.arg0);
                const size_t n_images = static_cast<size_t>(hdr.reserved);
                if (n_tokens > (1u << 26) || n_images == 0u || n_images > kMaxTpImages ||
                    hdr.payload_bytes > kMaxTpMultimodalBytes) {
                    err = "TP PrefillMultimodal limits exceeded";
                    return SPULE_ERR_RDMA;
                }
                const uint64_t header_bytes =
                    static_cast<uint64_t>(n_tokens) * sizeof(uint32_t) +
                    static_cast<uint64_t>(n_images) * sizeof(WireImageDesc);
                if (header_bytes > kMaxTpMultimodalBytes || hdr.payload_bytes < header_bytes) {
                    err = "TP PrefillMultimodal payload shorter than metadata";
                    return SPULE_ERR_RDMA;
                }
                token_buf.resize(n_tokens);
                if (n_tokens > 0u &&
                    !recv_all_ctrl(control_fd, token_buf.data(), n_tokens * sizeof(uint32_t))) {
                    err = "failed to receive PrefillMultimodal tokens from leader";
                    return SPULE_ERR_RDMA;
                }
                std::vector<WireImageDesc> descs(n_images);
                if (!recv_all_ctrl(control_fd, descs.data(), descs.size() * sizeof(WireImageDesc))) {
                    err = "failed to receive PrefillMultimodal image descriptors from leader";
                    return SPULE_ERR_RDMA;
                }
                uint64_t total_rgb = 0ull;
                for (size_t i = 0; i < n_images; ++i) {
                    if (descs[i].width == 0u || descs[i].height == 0u) {
                        err = "TP PrefillMultimodal image has zero dimension";
                        return SPULE_ERR_RDMA;
                    }
                    const uint64_t px =
                        static_cast<uint64_t>(descs[i].width) * static_cast<uint64_t>(descs[i].height);
                    if (px > kMaxTpMultimodalBytes / 3ull) {
                        err = "TP PrefillMultimodal image dimensions overflow byte limit";
                        return SPULE_ERR_RDMA;
                    }
                    const uint64_t exp_rgb = px * 3ull;
                    if (exp_rgb != static_cast<uint64_t>(descs[i].rgb_bytes_len) ||
                        exp_rgb > kMaxTpMultimodalBytes - header_bytes - total_rgb) {
                        err = "TP PrefillMultimodal image descriptor mismatch";
                        return SPULE_ERR_RDMA;
                    }
                    total_rgb += exp_rgb;
                }
                if (header_bytes + total_rgb != static_cast<uint64_t>(hdr.payload_bytes)) {
                    err = "TP PrefillMultimodal payload byte length mismatch";
                    return SPULE_ERR_RDMA;
                }
                rgb_arena.resize(static_cast<size_t>(total_rgb));
                if (total_rgb > 0ull &&
                    !recv_all_ctrl(control_fd, rgb_arena.data(), static_cast<size_t>(total_rgb))) {
                    err = "failed to receive PrefillMultimodal image bytes from leader";
                    return SPULE_ERR_RDMA;
                }
                std::vector<SpuleImageInput> imgs(n_images);
                size_t rgb_off = 0u;
                for (size_t i = 0; i < n_images; ++i) {
                    imgs[i].rgb_bytes = rgb_arena.data() + rgb_off;
                    imgs[i].width = descs[i].width;
                    imgs[i].height = descs[i].height;
                    imgs[i].token_offset = descs[i].token_offset;
                    rgb_off += static_cast<size_t>(descs[i].rgb_bytes_len);
                }
                auto it = sessions.find(hdr.sid);
                if (it == sessions.end() || !it->second) {
                    st = SPULE_ERR_INVALID_ARG;
                    op_err = "unknown session id in PrefillMultimodal";
                } else {
                    SpuleDecodeStats dummy_stats{};
                    st = engine.prefill_multimodal(*it->second, token_buf.data(), n_tokens,
                                                   imgs.data(), n_images,
                                                   nullptr, &dummy_stats, op_err);
                }
                if (rgb_arena.capacity() > kRgbArenaKeepCap) {
                    std::vector<uint8_t>().swap(rgb_arena);
                }
                break;
            }
            case ControlOp::DecodeStep: {
                if (hdr.payload_bytes != sizeof(SpuleSamplingParams)) {
                    err = "TP DecodeStep payload byte length mismatch";
                    return SPULE_ERR_RDMA;
                }
                SpuleSamplingParams params{};
                if (!recv_all_ctrl(control_fd, &params, sizeof(params))) {
                    err = "failed to receive DecodeStep params from leader";
                    return SPULE_ERR_RDMA;
                }
                const uint32_t max_out = static_cast<uint32_t>(hdr.arg0);
                auto it = sessions.find(hdr.sid);
                if (it == sessions.end() || !it->second || max_out == 0u) {
                    st = SPULE_ERR_INVALID_ARG;
                    op_err = "invalid session id or max_out in DecodeStep";
                } else {
                    out_tok_buf.resize(max_out);
                    uint32_t n_out = 0u;
                    SpuleDecodeStats dummy_stats{};
                    st = engine.decode_step(*it->second, params, out_tok_buf.data(),
                                            max_out, &n_out, nullptr, &dummy_stats, op_err);
                }
                break;
            }
            default: {
                err = "unknown TP control opcode: " + std::to_string(hdr.op);
                return SPULE_ERR_RDMA;
            }
        }

        if (st != SPULE_OK) {
            std::fprintf(stderr, "tp_worker op=%u failed (%s): %s\n",
                         hdr.op, spule_status_str(st), op_err.c_str());
        }
        if (!send_reply(st)) {
            err = "failed to send TP control reply to leader";
            return SPULE_ERR_RDMA;
        }
    }
}

}  // namespace spule::dist
