// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "dist/tp_control.hpp"

#include <cerrno>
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

}  // namespace

uint64_t compute_tp_model_fingerprint(
    const SpuleEngineConfig& cfg,
    const loader::HfModelConfig& mcfg) noexcept {
    uint64_t h = 0xCBF29CE484222325ull;
    fnv1a_mix(h, mcfg.model_type.data(), mcfg.model_type.size());
    fnv1a_mix(h, mcfg.hybrid_layer_pattern.data(), mcfg.hybrid_layer_pattern.size());
    fnv1a_val(h, mcfg.vocab_size);
    fnv1a_val(h, mcfg.hidden_size);
    fnv1a_val(h, mcfg.num_hidden_layers);
    fnv1a_val(h, mcfg.intermediate_size);
    fnv1a_val(h, mcfg.num_attention_heads);
    fnv1a_val(h, mcfg.head_dim);
    fnv1a_val(h, mcfg.num_qk_heads);
    fnv1a_val(h, mcfg.num_v_heads);
    fnv1a_val(h, mcfg.num_householder);
    fnv1a_val(h, mcfg.num_routed_experts);
    fnv1a_val(h, mcfg.num_experts_per_tok);
    fnv1a_val(h, mcfg.moe_expert_latent_dim);
    fnv1a_val(h, mcfg.moe_expert_hidden_dim);
    fnv1a_val(h, cfg.max_context);
    fnv1a_val(h, static_cast<uint8_t>(cfg.kv_fp8 ? 1u : 0u));
    fnv1a_val(h, static_cast<uint8_t>(cfg.enable_mtp ? 1u : 0u));
    fnv1a_val(h, cfg.enable_mtp ? cfg.mtp_drafts : 0u);
    return h;
}

TpControlLeader::TpControlLeader(int fd) noexcept : fd_(fd) {
    if (fd_ >= 0) {
        // Bounded reply timeout so a dead peer never stalls Rank 0 indefinitely.
        struct timeval tv{};
        tv.tv_sec = 30;
        tv.tv_usec = 0;
        (void)::setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        (void)::setsockopt(fd_, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    }
}

SpuleStatus TpControlLeader::recv_reply(std::string& err) {
    if (fd_ < 0) {
        err = "TP control socket not open";
        return SPULE_ERR_RDMA;
    }
    ControlReply rep{};
    if (!recv_all_ctrl(fd_, &rep, sizeof(rep)) || rep.magic != kCtrlRepMagic) {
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
    ControlMsgHeader hdr{};
    hdr.op = static_cast<uint32_t>(ControlOp::CreateSession);
    hdr.sid = sid;
    if (!send_all_ctrl(fd_, &hdr, sizeof(hdr))) {
        err = "failed to send CreateSession to TP worker";
        return SPULE_ERR_RDMA;
    }
    return recv_reply(err);
}

SpuleStatus TpControlLeader::fork_session(uint64_t src_sid, uint64_t dst_sid, std::string& err) {
    ControlMsgHeader hdr{};
    hdr.op = static_cast<uint32_t>(ControlOp::ForkSession);
    hdr.sid = dst_sid;
    hdr.arg0 = src_sid;
    if (!send_all_ctrl(fd_, &hdr, sizeof(hdr))) {
        err = "failed to send ForkSession to TP worker";
        return SPULE_ERR_RDMA;
    }
    return recv_reply(err);
}

SpuleStatus TpControlLeader::reset_session(uint64_t sid, std::string& err) {
    ControlMsgHeader hdr{};
    hdr.op = static_cast<uint32_t>(ControlOp::ResetSession);
    hdr.sid = sid;
    if (!send_all_ctrl(fd_, &hdr, sizeof(hdr))) {
        err = "failed to send ResetSession to TP worker";
        return SPULE_ERR_RDMA;
    }
    return recv_reply(err);
}

SpuleStatus TpControlLeader::destroy_session(uint64_t sid, std::string& err) {
    ControlMsgHeader hdr{};
    hdr.op = static_cast<uint32_t>(ControlOp::DestroySession);
    hdr.sid = sid;
    if (!send_all_ctrl(fd_, &hdr, sizeof(hdr))) {
        err = "failed to send DestroySession to TP worker";
        return SPULE_ERR_RDMA;
    }
    return recv_reply(err);
}

void TpControlLeader::send_close() noexcept {
    if (fd_ < 0) return;
    ControlMsgHeader hdr{};
    hdr.op = static_cast<uint32_t>(ControlOp::Close);
    if (send_all_ctrl(fd_, &hdr, sizeof(hdr))) {
        ControlReply rep{};
        (void)recv_all_ctrl(fd_, &rep, sizeof(rep));
    }
}

SpuleStatus TpControlLeader::send_prefill(
    uint64_t sid,
    const uint32_t* tokens,
    size_t n_tokens,
    std::string& err) {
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
    ControlMsgHeader hdr{};
    hdr.op = static_cast<uint32_t>(ControlOp::DecodeStep);
    hdr.sid = sid;
    hdr.arg0 = static_cast<uint64_t>(max_out);
    hdr.payload_bytes = static_cast<uint32_t>(sizeof(SpuleSamplingParams));
    if (!send_all_ctrl(fd_, &hdr, sizeof(hdr)) ||
        !send_all_ctrl(fd_, &params, sizeof(SpuleSamplingParams))) {
        err = "failed to send DecodeStep command to TP worker";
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

    std::unordered_map<uint64_t, std::unique_ptr<models::NemoChonkSession>> sessions;
    std::vector<uint32_t> token_buf;
    std::vector<uint32_t> out_tok_buf;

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
