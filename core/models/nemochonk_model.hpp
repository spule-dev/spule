// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_MODELS_NEMOCHONK_MODEL_HPP
#define SPULE_MODELS_NEMOCHONK_MODEL_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <hip/hip_runtime.h>

#include "dist/comm.hpp"
#include "engine/snapshot_store.hpp"
#include "kernels/common_ops.hpp"
#include "kernels/exl3_embed.hpp"
#include "kernels/exl3_q1s_head.hpp"
#include "kernels/gdp.hpp"
#include "kernels/mqa_indexer.hpp"
#include "loader/expert_bank_packer.hpp"
#include "loader/hf_config.hpp"
#include "models/nemochonk_vision.hpp"
#include "models/sampling_ops.hpp"
#include "spule_api.h"
#include "strix_trellis.h"

namespace spule::models {

struct MqaLayerWeights {
    strix_weights q_proj = nullptr;
    strix_weights k_proj = nullptr;
    strix_weights v_proj = nullptr;
    strix_weights o_proj = nullptr;
    float* idx_q_in_norm_w = nullptr;
    float* idx_q_in_norm_b = nullptr;
    float* idx_k_norm_w = nullptr;
    float* idx_k_norm_b = nullptr;
    uint16_t* idx_wq_b_f16 = nullptr;
    strix_weights idx_wq_b = nullptr;  // EXL3 (NemoChonk-Flash), replicated; set instead of idx_wq_b_f16
    uint16_t* idx_wk_f16 = nullptr;
    uint16_t* idx_wproj_f16 = nullptr;
};

struct GdpLayerWeights {
    strix_weights q_proj = nullptr;
    strix_weights k_proj = nullptr;
    strix_weights v_proj = nullptr;
    strix_weights o_gate_proj = nullptr;
    strix_weights o_proj = nullptr;
    uint16_t* decay_beta_f16 = nullptr;  // [H + H*P, D] contiguous F16
    float* conv1d_w = nullptr;   // [channels, 4] F32
    float* ssm_a = nullptr;      // [n_heads] F32 (-expf(A_log))
    float* dt_bias = nullptr;    // [n_heads] F32
    float* o_norm = nullptr;     // [n_heads * v_head_dim] F32
};

struct MoeLayerWeights {
    float* shortcut_read_w = nullptr;    // [3] F32 (trunk only)
    float* shortcut_pre_norm = nullptr;  // [D] F32
    uint16_t* gate_f16 = nullptr;        // [E, D] F16
    float* router_biases = nullptr;      // [E] F32
    float* routed_norm = nullptr;        // [latent_dim] F32
    strix_weights routed_down = nullptr;
    strix_weights routed_up = nullptr;
    strix_weights shared_w1 = nullptr;
    strix_weights shared_w2 = nullptr;
    loader::ExpertBankGpu w1_bank;
    loader::ExpertBankGpu w2_bank;
};

struct TrunkLayer {
    loader::LayerSpec spec;
    int gdp_slot = -1;
    int mqa_slot = -1;
    int moe_slot = -1;

    float* attn_read_w = nullptr;   // [3]
    float* attn_write_w = nullptr;  // [3]
    float* attn_mix = nullptr;      // [9]
    float* attn_norm = nullptr;     // [D]

    GdpLayerWeights gdp;
    MqaLayerWeights mqa;

    float* ffn_read_w = nullptr;   // [3]
    float* ffn_write_w = nullptr;  // [3]
    float* ffn_mix = nullptr;      // [9]
    float* ffn_norm = nullptr;     // [D]
    strix_weights dense_w1 = nullptr;
    strix_weights dense_w2 = nullptr;
    MoeLayerWeights moe;
};

struct MtpWeights {
    bool present = false;
    float* pre_fc_norm_embed = nullptr;  // [D]
    float* pre_fc_norm_hidden = nullptr; // [D]
    strix_weights fc = nullptr;          // [2*D -> D]
    // NemoChonk-Flash keeps fc unquantized: F16 [D, local 2*D/tp] (this rank's input columns),
    // set instead of fc. Its EXL3 requant clips the outliers of the hidden half (cos 0.94 at K6).
    uint16_t* fc_f16 = nullptr;
    float* attn_norm = nullptr;          // [D]
    MqaLayerWeights mqa;
    float* ffn_norm = nullptr;           // [D]
    bool is_moe = false;
    // NemoChonk-Flash: the MoE is a plain FFN MoE (router + routed experts on the ffn_norm output);
    // NemoChonk routes on the pre-attention shortcut input.
    bool moe_on_ffn_input = false;
    strix_weights dense_w1 = nullptr;
    strix_weights dense_w2 = nullptr;
    MoeLayerWeights moe;
    float* final_norm = nullptr;         // [D]
};

struct MqaCacheBuf {
    uint8_t* kv_fp8 = nullptr;     // [max_ctx, 528]
    uint8_t* idx_fp8 = nullptr;    // [max_ctx, 132]
    uint16_t* k_fp16 = nullptr;    // [max_ctx, head_dim]
    uint16_t* v_fp16 = nullptr;    // [max_ctx, head_dim]
    uint16_t* idx_fp16 = nullptr;  // [max_ctx, idx_dim]
};

struct SessionGraphSet {
    bool ready = false;
    std::vector<hipGraphExec_t> segs;
};

// Adaptive MTP depth, in units of a one-row decode step: row_cost[n] is the extra verify cost of
// n+1 rows over n rows (n = 1..7, [0] unused), step_cost one draft call.
struct MtpCostParams {
    float row_cost[8] = {0.0f, 0.16f, 0.16f, 0.16f, 0.16f, 0.16f, 0.16f, 0.16f};
    float step_cost = 0.11f;
    float gamma = 1.3f;
};

struct MtpCostState {
    float e = 1.0f;
    float p = 1.0f;
    float c = 1.0f;
};

struct NemoChonkSession {
    float* d_gdp_blob = nullptr;         // single contiguous allocation for all GDP conv+ssm states
    std::vector<float*> gdp_conv_state;  // non-owning views into d_gdp_blob: [n_gdp][3 * channels]
    std::vector<float*> gdp_ssm_state;   // non-owning views into d_gdp_blob: [n_gdp][H * D * V]
    std::vector<MqaCacheBuf> mqa_cache;  // [n_mqa]
    MqaCacheBuf mtp_cache;
    uint32_t kv_capacity = 0;        // rows (token positions) allocated in mqa_cache[*] and mtp_cache

    float* d_last_hidden = nullptr;  // [D]
    float* d_last_logits = nullptr;  // [vocab_size]

    uint32_t max_context = 0;
    uint32_t pos = 0;
    uint32_t mtp_pos = 0;
    bool kv_fp8 = true;
    bool has_mtp = false;
    bool has_pending_logits = false;
    bool has_pending_token = false;
    bool rng_seeded = false;
    bool poisoned = false;
    uint32_t pending_token = 0;
    // Key of the sampling noise (sampling::PositionNoise); with SPULE_COUPLED_SAMPLING=0 the state
    // of the session's random stream.
    uint64_t rng_state = 0x9E3779B97F4A7C15ull;
    std::vector<uint32_t> recent_tokens;

    ~NemoChonkSession();
};

class NemoChonkEngine {
public:
    // Default prefill chunk; SPULE_PREFILL_CHUNK may raise it up to kMaxPrefillChunk.
    static constexpr int kDefaultPrefillChunk = 8192;
    static constexpr int kMaxPrefillChunk = 16384;
    static constexpr int kMaxIndexRows = 128;  // rows scored and selected per step (d_idx_scores_)
    static constexpr int kMaxVerifyTokens = 8;
    static_assert(sizeof(MtpCostParams::row_cost) / sizeof(float) == kMaxVerifyTokens,
                  "MtpCostParams::row_cost needs one entry per verify size");

    NemoChonkEngine() = default;
    ~NemoChonkEngine();

    NemoChonkEngine(const NemoChonkEngine&) = delete;
    NemoChonkEngine& operator=(const NemoChonkEngine&) = delete;

    SpuleStatus load(const SpuleEngineConfig& cfg,
                     std::string& err,
                     dist::Comm* comm = nullptr);

    const loader::HfModelConfig& config() const noexcept { return cfg_; }
    uint32_t max_context() const noexcept { return max_context_; }
    uint32_t tp_rank() const noexcept { return tp_rank_; }
    uint32_t tp_size() const noexcept { return tp_size_; }
    uint64_t weight_bytes() const noexcept { return weight_bytes_; }
    uint64_t pool_bytes() const noexcept { return pool_bytes_ + vision_.scratch_bytes(); }
    bool has_mtp() const noexcept { return mtp_.present; }
    bool has_vision() const noexcept { return vision_.loaded(); }
    bool kv_fp8() const noexcept { return kv_fp8_; }
    uint32_t mtp_drafts() const noexcept { return mtp_drafts_; }
    void sync_stream() noexcept;
    [[nodiscard]] bool is_poisoned() const noexcept { return engine_poisoned_; }
    void poison() noexcept { engine_poisoned_ = true; }
    void on_session_destroy(const NemoChonkSession* session) noexcept;

    SpuleStatus create_session(std::unique_ptr<NemoChonkSession>& out, std::string& err);
    SpuleStatus fork_session(const NemoChonkSession& src,
                             std::unique_ptr<NemoChonkSession>& out,
                             std::string& err);
    SpuleStatus reset_session(NemoChonkSession& session, std::string& err);

    // Prefix snapshots inside one prefill (instead of splitting the prefill there): out[i]
    // becomes the state of `src` after at[i] more tokens of its next prefill call. at must be
    // strictly ascending; that call must pass more than at.back() tokens. Until that prefill
    // succeeds the new sessions are poisoned. They stay so if src changes before it (a decode,
    // a reset) or that prefill fails; destroying src or one of them disarms all. Needs the MTP
    // layer (its chunk hidden buffer supplies last_hidden), else SPULE_ERR_NOT_IMPLEMENTED.
    SpuleStatus arm_prefix_forks(NemoChonkSession& src,
                                 const uint32_t* at,
                                 size_t n_at,
                                 std::vector<std::unique_ptr<NemoChonkSession>>& out,
                                 std::string& err);
    static constexpr size_t kMaxPrefixForks = 4;

    // Ends a session (instead of destroying it directly): its device buffers are parked
    // for the next create/fork, which then skips hipMalloc, or freed when the pool is full
    // or the session's KV caches are large.
    void release_session(std::unique_ptr<NemoChonkSession> session) noexcept;
    // Frees all parked session buffers. Returns false if there were none.
    bool trim_session_pool() noexcept;
    [[nodiscard]] size_t pooled_sessions() const noexcept { return session_pool_.size(); }

    // Session snapshots on disk (see spule_session_save). They need SpuleEngineConfig's
    // disk_cache_dir; each call works on this rank alone (the C ABI drives the ranks).
    struct SnapshotInfo {
        uint64_t nonce = 0;
        uint64_t file_bytes = 0;
        uint32_t pos = 0;
        uint32_t mtp_pos = 0;
        uint32_t flags = 0;
    };
    // What a load must find besides the fingerprint: rank 0 compares the caller's meta,
    // rank 1 the nonce, positions and flags of rank 0's file.
    struct SnapshotExpect {
        bool check_meta = false;
        const void* meta = nullptr;
        size_t meta_len = 0;
        bool check_peer = false;
        SnapshotInfo peer;
    };
    [[nodiscard]] bool has_snapshot_store() const noexcept { return snapshot_store_ != nullptr; }
    // Host memory held by snapshots not written yet.
    [[nodiscard]] uint64_t snapshot_pending_bytes() const noexcept {
        return snapshot_store_ ? snapshot_store_->pending_bytes() : 0u;
    }
    // How much more the snapshot store takes now.
    [[nodiscard]] uint64_t snapshot_room_bytes() const noexcept {
        return snapshot_store_ ? snapshot_store_->room_bytes() : 0u;
    }
    // Model, layout and rank identity a snapshot file must carry to load here.
    [[nodiscard]] uint64_t snapshot_fingerprint() const noexcept;
    // Copies the session's state to host memory (on the engine stream) and queues the write.
    // The session is unchanged; *file_bytes (optional) receives the file size.
    SpuleStatus save_snapshot(const NemoChonkSession& session,
                              const uint8_t* key,
                              uint64_t nonce,
                              const void* meta,
                              size_t meta_len,
                              uint64_t* file_bytes,
                              std::string& err);
    // Reads a snapshot's header and, if meta is non-null, its meta (payload CRC unchecked).
    SpuleStatus peek_snapshot(const uint8_t* key,
                              std::vector<uint8_t>* meta,
                              SnapshotInfo& info,
                              std::string& err) const;
    // Replaces the session's state with the snapshot's. Every failure except SPULE_ERR_HIP
    // leaves the session reset (empty).
    SpuleStatus load_snapshot(NemoChonkSession& session,
                              const uint8_t* key,
                              const SnapshotExpect& expect,
                              std::string& err);
    SpuleStatus prune_snapshots(const uint8_t* keep, size_t n_keep, std::string& err);
    // Finishes every queued snapshot write.
    void drain_snapshots() noexcept;

    // A session's KV caches hold only the rows (token positions) it has needed so far
    // and grow geometrically, so creating or forking one costs time and memory in
    // proportion to its length rather than to max_context. Prefill and decode grow them
    // on demand; a failed growth returns SPULE_ERR_OUT_OF_MEMORY with the session as it
    // was. With TP the leader grows every rank first (reserve_kv over the control
    // channel), so that no rank runs out of memory in the middle of a collective.
    // Rows a session must hold before a prefill of n_tokens / before a decode step.
    [[nodiscard]] uint32_t kv_rows_for_prefill(const NemoChonkSession& s, size_t n_tokens) const noexcept;
    [[nodiscard]] uint32_t kv_rows_for_decode(const NemoChonkSession& s) const noexcept;
    // Index of the first token id at or past the vocabulary size, or n_tokens if none is.
    [[nodiscard]] size_t first_token_out_of_vocab(const uint32_t* tokens, size_t n_tokens) const noexcept;
    // Rows to grow to from `have` to hold `needed`: at least double, granule-rounded, capped.
    [[nodiscard]] uint32_t kv_grow_target(uint32_t have, uint32_t needed) const noexcept;
    // `needed` rows, granule-rounded and capped (a reservation for a known length).
    [[nodiscard]] uint32_t kv_round_rows(uint32_t needed) const noexcept;
    // Rows create_session (pos 0) and fork_session (the source's position) allocate.
    [[nodiscard]] uint32_t kv_initial_rows(uint32_t pos) const noexcept;
    // Device memory of a session whose KV caches hold `rows` rows.
    [[nodiscard]] uint64_t session_bytes(uint32_t rows) const noexcept;
    // Grows the session's KV caches to at least `rows` (capped at max_context).
    SpuleStatus reserve_kv(NemoChonkSession& session, uint32_t rows, std::string& err);

    SpuleStatus prefill(NemoChonkSession& session,
                        const uint32_t* tokens,
                        size_t n_tokens,
                        uint8_t* cancel,
                        SpuleDecodeStats* stats,
                        std::string& err);

    SpuleStatus validate_prefill_multimodal(const NemoChonkSession& session,
                                            const uint32_t* tokens,
                                            size_t n_tokens,
                                            const SpuleImageInput* images,
                                            size_t n_images,
                                            std::string& err) const;

    SpuleStatus prefill_multimodal(NemoChonkSession& session,
                                   const uint32_t* tokens,
                                   size_t n_tokens,
                                   const SpuleImageInput* images,
                                   size_t n_images,
                                   uint8_t* cancel,
                                   SpuleDecodeStats* stats,
                                   std::string& err);

    SpuleStatus decode_step(NemoChonkSession& session,
                            const SpuleSamplingParams& params,
                            uint32_t* out_tokens,
                            uint32_t max_out,
                            uint32_t* n_out,
                            uint8_t* cancel,
                            SpuleDecodeStats* stats,
                            std::string& err);

    // min_p device filter since load, per sampling call: calls served from the filtered
    // candidates, eligible calls that sampled from the full logits instead, and how many of
    // those found more candidates than the cap.
    struct MinPFilterCounts {
        uint64_t filtered = 0;
        uint64_t full = 0;
        uint64_t overflow = 0;
    };
    [[nodiscard]] MinPFilterCounts min_p_filter_counts() const noexcept { return min_p_counts_; }
    // As SPULE_SAMPLE_HOST=1 (true): sample every step from the full logits. For tests; every
    // rank of a TP group must switch at the same point of its call sequence.
    void set_sample_host(bool on) noexcept { sample_host_ = on; }
    bool coupled_sampling() const noexcept { return coupled_sampling_; }

private:
    bool alloc_scratch(std::string& err);
    bool ensure_strix_ws(size_t need_bytes, std::string& err);
    bool ensure_idx_scores_cap(size_t need_floats, std::string& err);

    // Elementwise / per-head input operation folded into a fused-input GEMV (see
    // strix_trellis::FusedInputPrologue): kind 1 clamped relu^2, kind 2 GDP gate+rmsnorm.
    struct DensePrologue {
        int kind = 0;
        float clamp = 0.0f;
        const float* gate = nullptr;
        const float* norm = nullptr;
        float eps = 0.0f;
    };
    // True when run_dense_prologue() will take the fused path for w [in_dim -> out_dim].
    bool prologue_ready(strix_weights w, int rows, int in_dim, int out_dim, bool on_aux) const;
    // Launches w with the prologue when prepared and eligible. Always overwrites d_out
    // (alpha 1, beta 0), so it only replaces beta=0 launches. launched=false means the caller
    // must run the standalone prologue kernel plus run_dense_exl3 instead.
    bool run_dense_prologue(strix_weights w, const float* d_in, float* d_out, int rows,
                            int in_dim, int out_dim, const DensePrologue& pro, bool on_aux,
                            bool& launched, std::string& err);
    bool ensure_prologue_counters(strix_weights w, int rows, std::string& err);
    // One fused_both launch for up to 4 projections of the same input on stream_ (GDP q/k/v/o_gate,
    // attention q/k/v). launched=false: the weights do not fit together, run them one by one.
    bool launch_dense_group(const strix_weights* ws, float* const* outs, const int* out_dims, int count,
                            const float* d_in, int in_dim, int n_tokens, bool& launched,
                            std::string& err);

    struct LinearPlanKey {
        strix_weights w = nullptr;
        const float* d_in = nullptr;
        float* d_out = nullptr;
        int rows = 0;
        bool add_out = false;
        bool on_aux = false;
        bool operator==(const LinearPlanKey& o) const noexcept {
            return w == o.w && d_in == o.d_in && d_out == o.d_out &&
                   rows == o.rows && add_out == o.add_out && on_aux == o.on_aux;
        }
    };
    struct LinearPlanKeyHash {
        size_t operator()(const LinearPlanKey& k) const noexcept {
            size_t h = reinterpret_cast<uintptr_t>(k.w);
            h ^= reinterpret_cast<uintptr_t>(k.d_in) * 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
            h ^= reinterpret_cast<uintptr_t>(k.d_out) * 0xBF58476D1CE4E5B9ull + (h << 6) + (h >> 2);
            const size_t flags = (static_cast<size_t>(k.rows) << 2) |
                                 (static_cast<size_t>(k.add_out) << 1) |
                                 static_cast<size_t>(k.on_aux);
            h ^= flags * 0x94D049BB133111EBull + (h << 6) + (h >> 2);
            return h;
        }
    };

    // MTP fc over d_mtp_concat_ -> d_mtp_x_ (rows tokens): EXL3, or F16 for Flash.
    bool run_mtp_fc(int rows, std::string& err);
    bool run_dense_exl3(strix_weights w,
                        const float* d_in,
                        float* d_out,
                        int rows,
                        int in_dim,
                        int out_dim,
                        std::string& err,
                        bool allow_plan = true,
                        float beta = 0.0f,
                        bool on_aux = false);

    // Indexer query projection [rows, D] (d_tmp_d_) -> [rows, heads * head_dim] (d_idx_q_), F16 or EXL3.
    // The EXL3 variant always runs on stream_.
    bool run_idx_q_proj(const MqaLayerWeights& w, int rows, hipStream_t s, std::string& err);

    bool all_reduce_pair_checked(float* a,
                                 size_t na,
                                 float* b,
                                 size_t nb,
                                 const char* tag,
                                 std::string& err,
                                 bool on_aux = false);

    // Decode with the aux stream: the routed experts of a layer read the input of the layer, not the
    // output of its mixer, so they run on aux_stream_ next to the mixer and the shared expert.
    bool routed_moe_on_aux(const TrunkLayer& L, int n_tokens) const noexcept;

    // The part of a layer behind its mixer. With routed_on_aux the routed branch is already on its
    // way on aux_stream_; its last steps go there too, and the layer can be cut at the join with that
    // stream: kUntilJoin ends with the wait for ev_join_, kAfterJoin starts behind it. routed_ready:
    // d_latent_out_ is complete (TP>1 without the aux stream reduces it with the mixer output).
    enum class PostMixerPart { kAll, kUntilJoin, kAfterJoin };
    bool run_trunk_layer_post_mixer(size_t il,
                                    int n_tokens,
                                    std::string& err,
                                    bool routed_on_aux = false,
                                    bool* aux_joined = nullptr,
                                    bool routed_ready = false,
                                    PostMixerPart part = PostMixerPart::kAll);
    // Reduced latent sum -> norm (TP>1; TP=1 has done it with the experts) -> routed_up into d_out.
    bool launch_routed_up(const MoeLayerWeights& w, int n_tokens, float* d_out, float beta, bool on_aux,
                          std::string& err);
    // Last steps of the routed branch on aux_stream_: latent AllReduce behind the mixer's one
    // (ev_mixer_sent_), then launch_routed_up into d_routed_up_. Records ev_join_.
    bool launch_routed_tail(const MoeLayerWeights& w, int n_tokens, std::string& err);

    // Attention layer with its routed experts on aux_stream_, up to the join. The graph of the next
    // segment starts behind the join.
    bool launch_mqa_moe_layer(NemoChonkSession& session, size_t il, int pos0, int n_tokens,
                              std::string& err);

    bool run_trunk_segment(NemoChonkSession* session,
                           size_t seg_idx,
                           int n_tokens,
                           bool compute_logits,
                           bool all_logits,
                           bool record_gdp_steps,
                           float* d_logits_out,
                           float* d_hidden_out,
                           std::string& err);

    bool ensure_decode_plans(int n_tokens, bool all_logits, std::string& err);

    bool ensure_trunk_graphs(int n_tokens,
                             bool all_logits,
                             bool record_gdp_steps,
                             std::string& err);

    bool bind_graph_session(const NemoChonkSession& session, std::string& err);
    bool warmup_graphs_if_needed(std::string& err);

    // Takes a parked session's buffers or allocates new ones; on running out of memory it
    // frees the other parked sessions and tries once more.
    SpuleStatus alloc_session_buffers(std::unique_ptr<NemoChonkSession>& out,
                                      bool zero_gdp,
                                      uint32_t kv_rows,
                                      std::string& err);
    SpuleStatus alloc_session_buffers_once(std::unique_ptr<NemoChonkSession>& out,
                                           bool zero_gdp,
                                           uint32_t kv_rows,
                                           std::string& err);
    SpuleStatus ensure_kv(NemoChonkSession& session, uint32_t needed, std::string& err);

    bool forward_trunk_decode(NemoChonkSession& session,
                              const uint32_t* host_tokens,
                              int n_tokens,
                              bool all_logits,
                              bool record_gdp_steps,
                              float* d_logits_out,
                              float* d_hidden_out,
                              std::string& err);

    bool run_mtp_front(const float* d_h_in, std::string& err);
    bool ensure_mtp_front_graph(int front_slot, std::string& err);
    bool run_mtp_tail(int slot, std::string& err);
    bool ensure_mtp_tail_graph(int slot, std::string& err);

    bool run_mqa_block(const MqaLayerWeights& w,
                       const float* d_x,
                       const MqaCacheBuf& cache,
                       float* d_out,
                       int pos0,
                       int n_tokens,
                       int top_k,
                       bool cache_only,
                       std::string& err,
                       bool skip_all_reduce = false,
                       bool index_launched = false);
    // Indexer half of an attention layer: the keys of the new rows go into the index cache, and rows
    // with more than top_k positions behind them get their scores and top_k positions. With an F16
    // query projection it shares no buffer with q/k/v, so decode can run it on index_stream_.
    bool launch_mqa_index(const MqaLayerWeights& w, const float* d_x, const MqaCacheBuf& cache,
                          int pos0, int n_tokens, int top_k, bool cache_only, hipStream_t s,
                          std::string& err);

    bool run_fused_ffn_pair(strix_weights w1,
                            strix_weights w2,
                            const float* d_in,
                            float* d_out,
                            int n_tokens,
                            int in_dim,
                            int mid_dim,
                            int out_dim,
                            float clamp_scale,
                            float beta,
                            std::string& err);

    bool run_dense_exl3_batch(const strix_weights* ws,
                              float* const* outs,
                              const int* out_dims,
                              int count,
                              const float* d_in,
                              int n_tokens,
                              int in_dim,
                              std::string& err,
                              bool* out_is_bf16 = nullptr,
                              bool allow_plan = true);

    bool launch_moe_routed_branch(const MoeLayerWeights& w,
                                  const float* d_shortcut_in,
                                  int n_tokens,
                                  int moe_slot,
                                  bool on_aux,
                                  std::string& err,
                                  bool apply_routed_norm = true,
                                  hipEvent_t experts_after = nullptr);  // on_aux: hold the experts

    bool run_moe_block(const MoeLayerWeights& w,
                       const float* d_shared_in,
                       const float* d_shortcut_in,
                       float* d_out,
                       int n_tokens,
                       std::string& err,
                       int moe_slot = -1,
                       bool allow_aux = true);

    bool aux_stream_enabled() const noexcept {
        return use_aux_stream_ && aux_stream_ != nullptr && d_strix_ws_aux_ != nullptr;
    }

    struct EncodedImageSpan {
        const float* d_embeds = nullptr;
        size_t token_offset = 0;  // offset in effective prefill token sequence
        int hm = 0;
        int wm = 0;
    };

    bool scatter_image_spans(float* d_cur,
                             size_t chunk_off,
                             int chunk_len,
                             const EncodedImageSpan* img_spans,
                             size_t n_img_spans,
                             std::string& err);

    bool forward_trunk_chunk(NemoChonkSession& session,
                             const uint32_t* host_tokens,
                             int n_tokens,
                             bool compute_logits,
                             bool all_logits,
                             bool record_gdp_steps,
                             float* d_logits_out,
                             float* d_hidden_out,
                             std::string& err,
                             const EncodedImageSpan* img_spans = nullptr,
                             size_t n_img_spans = 0,
                             size_t chunk_off = 0);

    // SPULE_DUMP_DIR (debug aid for the CPU parity reference tests/cpu/flash_reference.cpp): each
    // eager prefill chunk writes its per-block hidden states, the inputs a block replay needs
    // (streams, normed inputs, MoE routing) and the logits of its last rows as raw float32 files
    // plus an index.tsv into <dir>/r<rank>/c<seq>_p<pos0>_n<n_tokens>/. SPULE_DUMP_BLOCKS=N keeps
    // the per-block files to the first N blocks.
    bool dump_begin(int pos0, int n_tokens, std::string& err);
    bool dump_host(const std::string& tag, const float* host, int rows, int cols,
                   int row0, int col0, std::string& err);
    bool dump_rows(const std::string& tag, const float* d_src, int rows, int cols,
                   int row0, int col0, std::string& err);
    bool dump_streams(const std::string& tag, bool bf16, int n_tokens, int pos0, std::string& err);
    bool dump_routing(const std::string& pfx, int n_tokens, int pos0, std::string& err);
    bool dump_chunk_logits(int pos0, int n_tokens, std::string& err);
    bool dump_chunk_meta(int pos0, int n_tokens, bool bf16_streams, std::string& err);

    // Pieces of the prefill trunk shared by forward_trunk_chunk and forward_trunk_dmb.
    bool trunk_prologue(const uint32_t* host_tokens,
                        int n_tokens,
                        bool use_bf16_streams,
                        const EncodedImageSpan* img_spans,
                        size_t n_img_spans,
                        size_t chunk_off,
                        std::string& err);
    bool hc_write_and_prep_next(const float* mix,
                                const float* write_w,
                                size_t next_il,
                                int n_tokens,
                                bool use_bf16_streams,
                                std::string& err);
    bool run_gdp_mixer_chunk(const TrunkLayer& L,
                             size_t il,
                             NemoChonkSession& session,
                             int n_tokens,
                             bool record_gdp_steps,
                             std::string& err,
                             int abs_pos0 = -1);
    // Copies this layer's GDP conv/ssm state of `src` into every armed prefix fork at `pos`.
    bool capture_gdp_state(const TrunkLayer& L, const NemoChonkSession& src, uint32_t pos,
                           std::string& err);
    bool finalize_prefix_forks(NemoChonkSession& session, std::string& err);

    // Dual micro-batch TP prefill: a chunk is split into two micro-batches that run one
    // AllReduce apart on two streams, so each one's AllReduce overlaps the other's compute.
    // The second micro-batch has its own copy of the per-chunk buffers (dmb_b_), which is
    // swapped into the engine members while its work is enqueued.
    struct ChunkBufs {
        hipStream_t stream = nullptr;
        uint32_t* d_tokens = nullptr;
        float* d_streams = nullptr;
        float* d_cur = nullptr;
        float* d_upd = nullptr;
        float* d_shortcut = nullptr;
        float* d_tmp_d = nullptr;
        float* d_q = nullptr;
        float* d_k = nullptr;
        float* d_v = nullptr;
        float* d_gate = nullptr;
        float* d_alpha = nullptr;
        float* d_beta = nullptr;
        float* d_gdp_mixed = nullptr;
        float* d_gdp_out = nullptr;
        kernels::GdpChunkScratch gdp_chunk_scratch{};
        float* d_mqa_q = nullptr;
        float* d_mqa_k = nullptr;
        float* d_mqa_v = nullptr;
        float* d_mqa_out = nullptr;
        float* d_idx_q = nullptr;
        float* d_idx_k = nullptr;
        float* d_idx_w = nullptr;
        int32_t* d_topk_idx = nullptr;
        float* d_idx_scores = nullptr;
        size_t idx_scores_cap_floats = 0;
        kernels::MqaSplitScratch mqa_split_scratch{};
        float* d_ffn_mid = nullptr;
        float* d_router_logits = nullptr;
        int32_t* d_moe_ids = nullptr;
        float* d_moe_w = nullptr;
        float* d_latent_in = nullptr;
        float* d_latent_out = nullptr;
        float* d_latent_shard = nullptr;
        void* d_moe_ws = nullptr;
        size_t moe_ws_bytes = 0;
        void* d_strix_ws = nullptr;
        size_t strix_ws_bytes = 0;
    };
    enum class DmbPhase : uint8_t { Mixer, Ffn, PostFfn };
    struct DmbMicro {
        bool is_b = false;
        int row0 = 0;
        int n = 0;
        int pos0 = 0;
        size_t il = 0;
        DmbPhase phase = DmbPhase::Mixer;
        uint32_t steps = 0;  // dmb_advance calls so far
        bool done = false;
        float* d_hidden_out = nullptr;
        float* ar_a = nullptr;
        size_t ar_na = 0;
        float* ar_b = nullptr;
        size_t ar_nb = 0;
        const char* ar_tag = "";
    };
    // Smallest chunk split into micro-batches: below ~4k tokens the second pass over the expert
    // weights costs more than the hidden AllReduce saves (measured on M1+M2).
    static constexpr int kDmbMinTokens = 4096;
    // GDP prefill sub-tile (tokens per gdp_chunk pass); micro-batch splits stay aligned to it.
    static constexpr int kGdpSubTileTp1 = 128;
    static constexpr int kGdpSubTileTp = 256;
    int gdp_tile_tokens() const noexcept { return tp_size_ > 1u ? kGdpSubTileTp : kGdpSubTileTp1; }
    bool alloc_chunk_scratch(size_t N, std::string& err);
    SpuleStatus init_dmb(std::string& err);
    void swap_chunk_bufs(ChunkBufs& b) noexcept;
    void dmb_bind(bool second) noexcept;
    bool dmb_eligible(int n_tokens) const noexcept;
    int dmb_split(int n_tokens) const noexcept;
    bool dmb_advance(DmbMicro& m, NemoChonkSession& session, std::string& err);
    bool forward_trunk_dmb(NemoChonkSession& session,
                           const uint32_t* host_tokens,
                           int n_tokens,
                           bool compute_logits,
                           float* d_logits_out,
                           float* d_hidden_out,
                           std::string& err,
                           const EncodedImageSpan* img_spans,
                           size_t n_img_spans,
                           size_t chunk_off);

    bool restore_gdp_step(NemoChonkSession& session, int step_idx, std::string& err);

    bool forward_mtp_cache_only(NemoChonkSession& session,
                                const uint32_t* host_tokens,
                                int n_tokens,
                                const float* d_h_in,
                                std::string& err,
                                const EncodedImageSpan* img_spans = nullptr,
                                size_t n_img_spans = 0,
                                size_t chunk_off = 0);

    SpuleStatus prefill_impl(NemoChonkSession& session,
                             const uint32_t* tokens,
                             size_t n_tokens,
                             const SpuleImageInput* images,
                             size_t n_images,
                             uint8_t* cancel,
                             SpuleDecodeStats* stats,
                             std::string& err);

    // One draft pass over token: the draft is the head's arg-max, or with `coupled` params a draw
    // with the noise of draft_pos, the draft's position in the sequence (coupled_drafts_ready_).
    bool forward_mtp_draft(NemoChonkSession& session,
                           uint32_t token,
                           const float* d_h_in,
                           float* d_h_out,
                           int slot,
                           const SpuleSamplingParams* coupled,
                           uint32_t draft_pos,
                           uint32_t* out_token,
                           float* out_prob,
                           std::string& err);

    // Samples the token at position pos of the sequence.
    bool sample_logits(NemoChonkSession& session,
                       const float* d_logits,
                       const SpuleSamplingParams& params,
                       uint32_t pos,
                       uint32_t* out_token,
                       std::string& err);

    // first_pos: position of the token that row 0 predicts.
    bool verify_mtp_sampled(NemoChonkSession& session,
                            const float* d_logits,
                            const uint32_t* verify_tokens,
                            uint32_t k_drafted,
                            const SpuleSamplingParams& params,
                            uint32_t first_pos,
                            uint32_t* out_tokens,
                            uint32_t* out_accepted,
                            std::string& err);

    // min_p-only sampling without copying every logit to the host: per-row arg-max on the
    // device, a max exchange between TP ranks, then a device filter that keeps only the tokens
    // that can survive the min_p cut. Fills max_raw and best_id of min_p_rows_ on every rank and
    // their candidates on rank 0 (or TP=1). Sets *use_fast = false when this call must sample
    // from the full logits instead (a row whose maximum is not usable, more candidates than
    // kMinPCandCap on any rank, or the back-off after such an overflow); every rank of a TP
    // group reaches the same decision. Returns false on a HIP or collective failure.
    bool gather_min_p_candidates(const float* d_logits,
                                 uint32_t n_rows,
                                 const SpuleSamplingParams& params,
                                 bool* use_fast,
                                 std::string& err);
    bool min_p_fast_eligible(const SpuleSamplingParams& params) const noexcept;

    bool argmax_gpu(const float* d_logits, uint32_t* out_token, std::string& err);
    bool read_argmax_conf(uint32_t* out_token, float* out_prob, std::string& err);
    bool read_argmax_conf_batch(int n_rows,
                                uint32_t* out_tokens,
                                float* out_probs,
                                std::string& err);
    // Draws the draft for draft_pos from the draft head's candidates of all ranks, after a draft pass
    // over `token`.
    bool read_coupled_draft(const NemoChonkSession& session,
                            uint32_t token,
                            const SpuleSamplingParams& params,
                            uint32_t draft_pos,
                            uint32_t* out_token,
                            float* out_prob,
                            std::string& err);

    template <typename T>
    bool alloc_dev(T*& ptr, size_t count, bool track_weight, std::string& err);

    bool alloc_mqa_cache(MqaCacheBuf& c, size_t rows, std::string& err);
    void free_mqa_cache(MqaCacheBuf& c) noexcept;
    bool copy_mqa_rows(MqaCacheBuf& dst, const MqaCacheBuf& src, uint32_t rows) noexcept;

    enum ProfCat : int {
        PROF_EMBED_HC = 0,
        PROF_GDP_DENSE,
        PROF_GDP_REC,
        PROF_MQA_DENSE,
        PROF_MQA_IDX_ATTN,
        PROF_DENSE_FFN,
        PROF_MOE_ROUTER_SHARED,
        PROF_MOE_ROUTED,
        PROF_LM_HEAD,
        PROF_MTP_DRAFT,
        PROF_MTP_CACHE,
        PROF_RDMA,
        PROF_VISION,
        PROF_COUNT
    };
    struct ProfEventPair {
        int cat = 0;
        hipEvent_t start = nullptr;
        hipEvent_t stop = nullptr;
    };

    void prof_begin(int cat);
    void prof_end();
    void prof_flush();
    void prof_reset_totals();
    void prof_print(const char* tag, uint32_t steps, uint32_t toks) const;

    struct DecodeTelemetry {
        uint64_t steps = 0;
        uint64_t toks = 0;
        uint64_t draft_calls = 0;
        uint64_t proposed = 0;
        uint64_t accepted = 0;
        uint64_t verify_n_sum = 0;
        uint64_t uniq_exp_sum = 0;
        double draft_ms = 0.0;
        double verify_ms = 0.0;
        double post_ms = 0.0;
        double wall_ms = 0.0;
        uint64_t dense_bytes = 0;
        uint64_t routed_bytes = 0;
        uint64_t lm_head_bytes = 0;
        uint64_t draft_bytes = 0;
        uint64_t n_steps[kMaxVerifyTokens + 1]{};
        double n_verify_ms[kMaxVerifyTokens + 1]{};
        uint64_t n_uniq_exp_sum[kMaxVerifyTokens + 1]{};
        uint64_t sampled_fast = 0;  // sampled steps that took the min_p device filter
        uint64_t sampled_full = 0;  // sampled steps that copied every logit
    };

    void telem_record_verify(const NemoChonkSession* session,
                             uint32_t n_verify,
                             uint32_t draft_calls,
                             uint32_t proposed,
                             uint32_t accepted,
                             uint32_t emitted,
                             double draft_ms,
                             double verify_ms,
                             double post_ms,
                             double wall_ms);
    void telem_print_and_reset();

    loader::HfModelConfig cfg_;
    std::unique_ptr<dist::Comm> owned_noop_comm_;
    // Disk snapshots (null without a disk cache directory).
    std::unique_ptr<engine::SnapshotStore> snapshot_store_;
    // Names, sizes and modification times of the model files (part of the snapshot fingerprint).
    uint64_t model_files_id_ = 0;
    // Bytes of one token row of one attention layer's caches in a snapshot.
    [[nodiscard]] uint64_t snapshot_row_bytes() const noexcept;
    // A header's positions: within the context, the MTP cache not ahead of the history.
    [[nodiscard]] bool snapshot_positions_fit(uint32_t pos, uint32_t mtp_pos) const noexcept;
    // Payload size of a snapshot with these header fields.
    [[nodiscard]] uint64_t snapshot_payload_bytes(uint32_t pos,
                                                  uint32_t mtp_pos,
                                                  uint32_t flags,
                                                  uint64_t meta_bytes,
                                                  uint64_t n_recent) const noexcept;
    dist::Comm* comm_ = nullptr;
    uint32_t tp_rank_ = 0;
    uint32_t tp_size_ = 1;
    bool rdma_wire_bf16_ = true;
    uint32_t local_gdp_heads_ = 0;
    uint32_t local_mqa_heads_ = 0;
    uint32_t local_n_ff_ = 0;
    uint32_t local_moe_h_ = 0;
    uint32_t local_routed_up_in_ = 0;
    uint32_t local_mtp_fc_in_ = 0;
    uint32_t local_vocab_ = 0;
    uint32_t vocab_offset_ = 0;
    uint32_t max_context_ = 4096;
    uint32_t prefill_chunk_ = kDefaultPrefillChunk;
    uint32_t n_gdp_ = 0;
    uint32_t n_mqa_ = 0;
    uint32_t n_moe_ = 0;
    uint32_t gdp_channels_ = 0;
    uint32_t mtp_drafts_ = 0;
    bool kv_fp8_ = true;
    uint64_t weight_bytes_ = 0;
    uint64_t pool_bytes_ = 0;

    int telemetry_level_ = 0;
    uint64_t trunk_dense_bytes_ = 0;
    uint64_t lm_head_bytes_ = 0;
    uint64_t mtp_dense_bytes_ = 0;
    uint64_t mtp_routed_per_tok_bytes_ = 0;
    std::vector<uint64_t> moe_expert_bytes_;
    int32_t* d_telem_moe_ids_ = nullptr;
    std::vector<int32_t> telem_host_ids_;
    std::vector<uint8_t> telem_seen_;
    const NemoChonkSession* telem_session_ = nullptr;
    DecodeTelemetry telem_{};

    bool profile_enabled_ = false;
    int prof_depth_ = 0;
    int prof_open_slot_ = -1;
    size_t prof_used_ = 0;
    std::vector<ProfEventPair> prof_slots_;
    double prof_ms_[PROF_COUNT]{};
    uint32_t prof_dec_steps_ = 0;
    uint32_t prof_dec_toks_ = 0;

    bool use_graphs_ = true;
    bool use_aux_stream_ = true;
    bool use_q1s_draft_ = true;
    // TP drafts: -1 not checked yet, 0 rank 0 decides and broadcasts, 1 every rank decides the same
    // from the gathered shard results (checked once: equal cost parameters and math on all ranks).
    int mtp_local_decision_ = -1;
    // Sampled tokens are drawn with noise that belongs to their position (sampling::PositionNoise),
    // and so are their drafts if every rank has a draft head that returns candidates.
    bool coupled_sampling_ = true;
    bool coupled_drafts_ready_ = false;
    uint32_t last_draft_ = 0;  // the last draft of any session, for the check in read_coupled_draft
    // Counts distributed arg-max gathers; both ranks tag their shard stats with it.
    uint32_t argmax_gather_seq_ = 0;
    bool use_dense_group_ = true;
    bool use_prologue_fusion_ = true;
    // Completion counters for prologue launches, per weights, indexed by rows (1..4).
    std::unordered_map<strix_weights, std::array<uint32_t*, 5>> prologue_counters_;
    bool capturing_graph_ = false;
    bool engine_poisoned_ = false;
    std::vector<size_t> mqa_layer_indices_;
    std::vector<size_t> gdp_layer_indices_;
    std::unordered_map<LinearPlanKey, strix_linear_plan, LinearPlanKeyHash> linear_plans_;

    bool mtp_adaptive_ = true;
    // Test aid SPULE_FOREIGN_ROWS (2..kMaxVerifyTokens): rows of a greedy MTP verify; 0 = off.
    uint32_t foreign_rows_ = 0;
    MtpCostParams mtp_cost_{};

    hipStream_t stream_ = nullptr;
    hipStream_t aux_stream_ = nullptr;
    // Decode: the indexer of an attention layer next to q/k/v (launch_mqa_moe_layer); null if unused.
    hipStream_t index_stream_ = nullptr;
    hipEvent_t ev_fork_ = nullptr;
    hipEvent_t ev_q_ready_ = nullptr;
    hipEvent_t ev_join_ = nullptr;
    hipEvent_t ev_index_join_ = nullptr;
    hipEvent_t ev_mixer_sent_ = nullptr;  // the AllReduce behind the mixer is through
    // Dual micro-batch TP prefill (see forward_trunk_dmb); dmb_b_.stream is the second stream.
    ChunkBufs dmb_b_{};
    bool dmb_b_bound_ = false;
    bool dmb_enabled_ = false;
    bool dmb_reference_ = false;
    bool prefill_trace_ = false;
    // SPULE_DUMP_DIR state (see dump_begin): root directory, chunk counter, current chunk directory
    // (empty when the chunk is not dumped) and a device buffer for the dumped logits rows.
    std::string dump_dir_;
    int dump_blocks_ = -1;  // SPULE_DUMP_BLOCKS, -1 = every block
    uint32_t dump_seq_ = 0;
    std::string dump_cur_;
    float* d_dump_logits_ = nullptr;
    bool dump_gdp_bf16_ = false;  // a GDP block of the dumped chunk ran its projections in BF16
    // SPULE_PREFILL_TRACE: GPU time of the dual micro-batch steps (timing events, read per chunk).
    std::vector<hipEvent_t> trace_ev_;
    size_t trace_ev_used_ = 0;
    std::vector<std::pair<size_t, int>> trace_steps_;  // (first event index, micro-batch)
    double trace_step_ms_[2] = {0.0, 0.0};
    hipEvent_t trace_take_event();
    void trace_collect();
    hipEvent_t ev_dmb_fork_ = nullptr;
    hipEvent_t ev_dmb_join_ = nullptr;
    hipEvent_t ev_dmb_step_[2] = {nullptr, nullptr};  // end of each micro-batch's latest step
    strix_context strix_ctx_ = nullptr;
    kernels::Exl3EmbedGpu embed_;
    float* d_final_read_w_ = nullptr;
    float* d_final_norm_ = nullptr;
    strix_weights lm_head_ = nullptr;
    std::vector<TrunkLayer> layers_;
    MtpWeights mtp_;
    NemoChonkVisionTower vision_;

    std::vector<void*> owned_weight_allocs_;
    std::vector<strix_weights> owned_strix_weights_;
    std::vector<void*> owned_scratch_allocs_;

    // Reusable scratch buffers
    uint32_t* d_tokens_ = nullptr;
    float* d_streams_ = nullptr;
    float* d_cur_ = nullptr;
    float* d_upd_ = nullptr;
    float* d_shortcut_ = nullptr;
    float* d_tmp_d_ = nullptr;

    // GDP scratch
    float* d_q_ = nullptr;
    float* d_k_ = nullptr;
    float* d_v_ = nullptr;
    float* d_gate_ = nullptr;
    float* d_alpha_ = nullptr;
    float* d_beta_ = nullptr;
    float* d_gdp_mixed_ = nullptr;
    float* d_gdp_out_ = nullptr;
    kernels::GdpChunkScratch gdp_chunk_scratch_{};

    // MQA + DSA scratch
    float* d_mqa_q_ = nullptr;
    float* d_mqa_k_ = nullptr;
    float* d_mqa_v_ = nullptr;
    float* d_mqa_out_ = nullptr;
    float* d_idx_q_ = nullptr;
    float* d_idx_k_ = nullptr;
    float* d_idx_w_ = nullptr;
    int32_t* d_topk_idx_ = nullptr;
    float* d_idx_scores_ = nullptr;
    size_t idx_scores_cap_floats_ = 0;
    kernels::MqaSplitScratch mqa_split_scratch_{};

    // FFN / MoE scratch
    float* d_ffn_mid_ = nullptr;
    float* d_router_logits_ = nullptr;
    int32_t* d_moe_ids_ = nullptr;
    float* d_moe_w_ = nullptr;
    float* d_latent_in_ = nullptr;
    float* d_latent_out_ = nullptr;
    float* d_latent_shard_ = nullptr;
    float* d_routed_up_ = nullptr;  // decode only: kMaxVerifyTokens rows
    void* d_moe_ws_ = nullptr;
    size_t moe_ws_bytes_ = 0;

    // strix-trellis dynamic workspace (primary + decode aux stream)
    void* d_strix_ws_ = nullptr;
    size_t strix_ws_bytes_ = 0;
    void* d_strix_ws_aux_ = nullptr;
    size_t strix_ws_aux_bytes_ = 0;

    // Logits & argmax
    float* d_logits_ = nullptr;
    kernels::ArgmaxScratch argmax_scratch_{};
    // Pinned host staging for the per-draft token upload and the arg-max read-back: pageable
    // copies go through a runtime bounce buffer. Every user (or its caller's failure path)
    // syncs the stream before reuse.
    struct PinnedArgmax {
        uint32_t token;
        int32_t ids[kMaxVerifyTokens];
        float probs[kMaxVerifyTokens];
        float max[kMaxVerifyTokens];
        float sum[kMaxVerifyTokens];
        kernels::Q1sCand cands[kernels::Exl3Q1sHead::kTopCands];
    };
    PinnedArgmax* h_pin_ = nullptr;
    kernels::Exl3Q1sHead q1s_head_;
    std::vector<float> host_local_logits_;
    std::vector<float> host_gathered_logits_;
    sampling::SamplingScratch sampling_scratch_;
    sampling::FilteredDist sampling_dist_;
    std::vector<sampling::LogitCand> draft_cands_;
    sampling::FilteredDist draft_dist_;

    // min_p device filter (gather_min_p_candidates). A row block holds the count, then up to
    // kMinPCandCap candidates; 1024 covers min_p = 0.005 unless the distribution is very flat.
    static constexpr uint32_t kMinPCandCap = 1024u;
    static constexpr size_t kMinPRowEntries = static_cast<size_t>(kMinPCandCap) + 1u;
    bool sample_host_ = false;  // SPULE_SAMPLE_HOST=1: always sample from the full logits
    kernels::MinPCand* d_min_p_buf_ = nullptr;   // [kMaxVerifyTokens * kMinPRowEntries]
    std::vector<kernels::MinPCand> min_p_host_;  // this rank's rows
    std::vector<kernels::MinPCand> min_p_gathered_;  // both ranks' rows (TP=2)
    struct MinPRow {
        float max_raw = 0.0f;
        uint32_t best_id = 0u;
        std::vector<sampling::LogitCand> cands;
    };
    MinPRow min_p_rows_[kMaxVerifyTokens];
    // After an overflow the next kMinPBackoffCalls eligible calls skip the filter: a flat
    // distribution tends to stay flat for a while, and an overflow pays for the filter and the
    // full copy. Every rank sees the same overflow and counts the same calls.
    static constexpr uint32_t kMinPBackoffCalls = 16u;
    uint32_t min_p_backoff_ = 0;
    MinPFilterCounts min_p_counts_;
    uint8_t step_sample_path_ = 0;  // telemetry, this step: 0 greedy, 1 device filter, 2 full logits

    // Shared engine-owned decode & MTP HIP graphs + session indirection
    SessionGraphSet trunk_graphs_[8];
    hipGraphExec_t mtp_front_graph_[3] = {nullptr, nullptr, nullptr};
    hipGraphExec_t mtp_tail_graph_[2] = {nullptr, nullptr};
    float** d_active_gdp_blob_ = nullptr;
    float* d_active_last_hidden_ = nullptr;
    const float* active_gdp_blob_ptr_ = nullptr;
    size_t gdp_conv_stride_floats_ = 0;
    size_t gdp_ssm_stride_floats_ = 0;
    size_t gdp_ssm_base_floats_ = 0;
    size_t gdp_blob_bytes_ = 0;

    // Armed prefix forks (arm_prefix_forks): `pos` is the absolute position, set when the
    // prefill of armed_src_ starts; gdp_caps_live_ is true only inside that prefill.
    struct PrefixFork {
        uint32_t at = 0;
        uint32_t pos = 0;
        NemoChonkSession* dst = nullptr;
        bool hidden_done = false;
    };
    const NemoChonkSession* armed_src_ = nullptr;
    uint32_t armed_pos0_ = 0;
    bool armed_pending_ = false;
    std::vector<PrefixFork> armed_forks_;
    bool gdp_caps_live_ = false;
    void disarm_prefix_forks() noexcept;

    // Released sessions whose device buffers the next create/fork reuses (see release_session).
    // Two cover a request's evict-then-fork pairs. Sessions with KV caches past
    // kPoolMaxKvRows are freed instead, so the pool holds at most about 0.75 GiB of KV
    // (fp8; 1.4 GiB with fp16) plus two GDP blobs. The engine frees it before it gives up
    // allocating a session, KV growth, a workspace or image embeddings.
    static constexpr size_t kSessionPoolMax = 2;
    static constexpr uint32_t kPoolMaxKvRows = 65536u;
    std::vector<std::unique_ptr<NemoChonkSession>> session_pool_;

    // Session KV growth (see kv_grow_target). Headroom covers the verify rows of a decode
    // step and the MTP cache, which runs at most one draft block ahead of pos.
    static constexpr uint32_t kKvGranuleDefault = 8192u;
    static constexpr uint32_t kKvHeadroom = 2u * static_cast<uint32_t>(kMaxVerifyTokens);
    uint32_t kv_granule_ = kKvGranuleDefault;  // SPULE_KV_GRANULE overrides (tests)

    // MTP scratch
    float* d_mtp_concat_ = nullptr;
    float* d_mtp_x_ = nullptr;
    float* d_mtp_res_ = nullptr;
    float* d_mtp_h_a_ = nullptr;
    float* d_mtp_h_b_ = nullptr;
    float* d_chunk_h_ = nullptr;
    float* d_step_conv_ = nullptr;
    float* d_step_ssm_ = nullptr;
    float* d_step_mixed_ = nullptr;
    float* d_step_alpha_ = nullptr;
    float* d_step_beta_ = nullptr;
};

}  // namespace spule::models

#endif  // SPULE_MODELS_NEMOCHONK_MODEL_HPP
