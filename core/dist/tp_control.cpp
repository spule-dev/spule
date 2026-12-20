// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "dist/tp_control.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <unordered_map>
#include <vector>

namespace spule::dist {

namespace {

constexpr uint32_t kCtrlReqMagic = 0x53504354u;  // "SPCT"
constexpr uint32_t kCtrlRepMagic = 0x53504352u;  // "SPCR"
constexpr uint8_t kLoadStatusOk = 0x5Au;
constexpr uint8_t kLoadStatusFail = 0xEEu;
constexpr uint32_t kLoadReadyTimeoutSec = 300u;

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

enum class ControlOp : uint32_t {
    CreateSession = 1u,
    ForkSession = 2u,
    ResetSession = 3u,
    DestroySession = 4u,
    Prefill = 5u,
    DecodeStep = 6u,
    Close = 7u,
};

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

}  // namespace

uint64_t compute_tp_model_fingerprint(
    const SpuleEngineConfig& cfg,
    const loader::HfModelConfig& mcfg) noexcept {
    uint64_t h = 0xCBF29CE484222325ull;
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

    // Engine config fields that control scratch / MTP / KV cache layout.
    fnv1a_val(h, cfg.max_context);
    fnv1a_val(h, static_cast<uint8_t>(cfg.kv_fp8 ? 1u : 0u));
    fnv1a_val(h, static_cast<uint8_t>(cfg.enable_mtp ? 1u : 0u));
    fnv1a_val(h, cfg.enable_mtp ? cfg.mtp_drafts : 0u);

    // Runtime env knobs that alter the count or shape of RDMA collectives / MTP loop iterations.
    mix_env_flag(h, "SPULE_NO_AUX_STREAM", false);
    mix_env_flag(h, "SPULE_PROFILE", false);
    mix_env_flag(h, "SPULE_NO_Q1S_DRAFT", false);
    mix_env_flag(h, "SPULE_MTP_ADAPTIVE", true);
    mix_env_flag(h, "SPULE_RDMA_FP32", false);
    mix_env_flag(h, "SPULE_RDMA_HOST_SYNC", false);
    mix_env_str(h, "SPULE_PREFILL_CHUNK");
    mix_env_str(h, "SPULE_MTP_DRAFT_COST");
    mix_env_str(h, "SPULE_MTP_VERIFY_SLOPE");
    mix_env_str(h, "SPULE_MTP_VERIFY_BASE");
    mix_env_str(h, "SPULE_MTP_GAMMA");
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
    if (!recv_all_ctrl(fd_, &rep, sizeof(rep)) || rep.magic != kCtrlRepMagic) {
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

    int one = 1;
    (void)::setsockopt(control_fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));

    std::unordered_map<uint64_t, std::unique_ptr<models::NemoChonkSession>> sessions;
    std::vector<uint32_t> token_buf;
    std::vector<uint32_t> out_tok_buf;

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
            case ControlOp::DestroySession: {
                auto it = sessions.find(hdr.sid);
                if (it != sessions.end()) {
                    engine.on_session_destroy(it->second.get());
                    engine.sync_stream();
                    sessions.erase(it);
                }
                st = SPULE_OK;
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
