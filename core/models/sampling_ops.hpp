// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_MODELS_SAMPLING_OPS_HPP
#define SPULE_MODELS_SAMPLING_OPS_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "spule_api.h"

namespace spule::models::sampling {

inline uint64_t xorshift64star(uint64_t& s) noexcept {
    if (s == 0) s = 0x9E3779B97F4A7C15ull;
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 0x2545F4914F6CDD1Dull;
}

// Uniform double strictly in [0.0, 1.0).
inline double rand_uniform01(uint64_t& s) noexcept {
    return static_cast<double>(xorshift64star(s) >> 11) * (1.0 / 9007199254740992.0);
}

// Finalizer of SplitMix64: every input bit affects every output bit.
inline uint64_t mix64(uint64_t z) noexcept {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// Coupled sampling: the noise of one token position.
//
// Every token id has one exponential variate E = -log(u) per position, a pure function of
// (key, position, id). The token at a position is the one with the smallest E / p. That is an
// exact draw from p: of independent exponential clocks with rates p_i, clock i rings first with
// probability p_i / sum(p). (-log(E / p) = log(p) + Gumbel noise: the Gumbel-max trick.)
//
// The token depends on the key, the position and the distribution only, not on earlier draws or
// on what was drafted, so a speculative step emits the tokens that decoding one at a time would.
// Drafts are drawn with the same noise. The draft head then finds the target's token about as
// often as greedy drafting finds the target's arg-max; an arg-max draft under sampling would be
// accepted with probability p(draft) only.
class PositionNoise {
public:
    PositionNoise(uint64_t key, uint32_t pos) noexcept
        : row_(mix64(key + kStep * (static_cast<uint64_t>(pos) + 1u))) {}

    // u, uniform in (0, 1): 52 random bits plus half a step, so never 0 or 1.
    double uniform(uint32_t id) const noexcept {
        const uint64_t h = mix64(row_ + kStep * (static_cast<uint64_t>(id) + 1u));
        return (static_cast<double>(h >> 12) + 0.5) * 0x1p-52;
    }

private:
    static constexpr uint64_t kStep = 0x9E3779B97F4A7C15ull;
    uint64_t row_;
};

struct LogitCand {
    uint32_t id = 0u;
    float logit = 0.0f;
};

struct SamplingScratch {
    std::vector<LogitCand> cands;
    std::vector<uint32_t> rp_uniq;
};

// Filtered, normalized discrete probability distribution over vocabulary IDs,
// ordered by descending logit (ties broken by ascending token ID).
struct FilteredDist {
    std::vector<uint32_t> ids;
    std::vector<double> probs;

    uint32_t sample(uint64_t& rng_state) const noexcept {
        if (ids.empty()) return 0u;
        if (ids.size() == 1u) {
            // Still advance RNG consistently when sampling a 1-element distribution.
            (void)rand_uniform01(rng_state);
            return ids[0];
        }
        const double r = rand_uniform01(rng_state);
        double acc = 0.0;
        for (size_t i = 0; i < ids.size(); ++i) {
            acc += probs[i];
            if (acc >= r) return ids[i];
        }
        return ids.back();
    }

    // Index into ids of the token drawn with a position's noise: the smallest E / p.
    size_t draw(const PositionNoise& noise) const noexcept {
        size_t best = 0u;
        double best_t = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < ids.size(); ++i) {
            const double p = probs[i];
            if (!(p > 0.0)) continue;
            const double u = noise.uniform(ids[i]);
            // -log(u) >= 1 - u: settles most of a long list without the logarithm.
            if (1.0 - u >= best_t * p) continue;
            const double t = -std::log(u) / p;
            if (t < best_t) {
                best_t = t;
                best = i;
            }
        }
        return best;
    }

    uint32_t draw_token(const PositionNoise& noise) const noexcept {
        return ids.empty() ? 0u : ids[draw(noise)];
    }

    double prob_of(uint32_t tok) const noexcept {
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] == tok) return probs[i];
        }
        return 0.0;
    }

    // Samples from the exact residual distribution p'(x) = p(x) / (1 - p(excluded))
    // for x != excluded, p'(excluded) = 0.
    uint32_t sample_excluding(uint32_t excluded_tok, uint64_t& rng_state) const noexcept {
        if (ids.empty()) return 0u;
        double rem = 0.0;
        uint32_t last_valid = ids[0];
        bool has_valid = false;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] == excluded_tok) continue;
            rem += probs[i];
            last_valid = ids[i];
            has_valid = true;
        }
        if (!has_valid || rem <= 0.0) {
            return ids[0];
        }
        const double r = rand_uniform01(rng_state) * rem;
        double acc = 0.0;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] == excluded_tok) continue;
            acc += probs[i];
            if (acc >= r) return ids[i];
        }
        return last_valid;
    }

    // Exact speculative sampling verification (Leviathan et al. 2023, Theorem 1) for a
    // deterministic (one-hot) draft distribution q = delta_{draft_tok}:
    //   Accept draft_tok with probability p(draft_tok);
    //   otherwise reject and sample from p'(x) = p(x) / (1 - p(draft_tok)) for x != draft_tok.
    // Returns true iff draft_tok was accepted; writes the accepted or resampled token to out_tok.
    bool accept_or_resample_draft(uint32_t draft_tok,
                                  uint64_t& rng_state,
                                  uint32_t& out_tok) const noexcept {
        const double p_draft = prob_of(draft_tok);
        const double u = rand_uniform01(rng_state);
        if (u < p_draft) {
            out_tok = draft_tok;
            return true;
        }
        out_tok = sample_excluding(draft_tok, rng_state);
        return false;
    }
};

// Candidate order of FilteredDist: descending logit (NaN ranks as -inf), ties broken by
// ascending ID.
inline bool cand_better(const LogitCand& a, const LogitCand& b) noexcept {
    const float va = std::isnan(a.logit) ? -std::numeric_limits<float>::infinity() : a.logit;
    const float vb = std::isnan(b.logit) ? -std::numeric_limits<float>::infinity() : b.logit;
    if (va != vb) return va > vb;
    return a.id < b.id;
}

// Turns the first `count` candidates (sorted by cand_better) into the filtered distribution:
// weights exp(l / T - max_l), cut at min_p (relative to the first) and at top_p (cumulative mass
// against z_denom), then renormalized over the kept tokens. Falls back to best_id alone.
inline void finalize_sorted_cands(const std::vector<LogitCand>& cands,
                                  size_t count,
                                  double z_denom,
                                  double inv_t,
                                  double max_l,
                                  bool has_min_p,
                                  double min_p_d,
                                  bool has_top_p,
                                  double top_p_d,
                                  uint32_t best_id,
                                  FilteredDist& out) {
    out.ids.clear();
    out.probs.clear();
    out.ids.reserve(std::min<size_t>(count, 256u));
    out.probs.reserve(std::min<size_t>(count, 256u));
    double cum_norm = 0.0;
    double keep_sum = 0.0;
    const double inv_z = (z_denom > 0.0) ? (1.0 / z_denom) : 0.0;
    for (size_t i = 0; i < count; ++i) {
        const float lv = cands[i].logit;
        const double w = std::isnan(lv) ? 0.0 : std::exp(static_cast<double>(lv) * inv_t - max_l);
        if (has_min_p && i > 0u && w < min_p_d) {
            break;
        }
        out.ids.push_back(cands[i].id);
        out.probs.push_back(w);
        keep_sum += w;
        cum_norm += w * inv_z;
        if (has_top_p && cum_norm >= top_p_d) {
            break;
        }
    }
    if (out.ids.empty() || keep_sum <= 0.0 || !std::isfinite(keep_sum)) {
        out.ids.assign(1u, best_id);
        out.probs.assign(1u, 1.0);
        return;
    }
    const double inv_keep = 1.0 / keep_sum;
    for (double& p : out.probs) {
        p *= inv_keep;
    }
}

// True when params select the min_p-only distribution (temperature > 0, min_p > 0, no top_k,
// no top_p). It depends only on the tokens near the maximum logit, which is what lets the
// sampler filter the candidates on the device instead of copying every logit to the host.
inline bool is_min_p_only(const SpuleSamplingParams& params, size_t vocab) noexcept {
    const bool has_top_k = (params.top_k > 0u && params.top_k < vocab);
    const bool has_top_p = (params.top_p > 0.0f && params.top_p < 1.0f);
    return params.temperature > 0.0f && params.min_p > 0.0f && !has_top_k && !has_top_p;
}

// Lowest logit that can survive the min_p cut, given the maximum logit max_raw. The 1e-3 slack
// keeps every token the exact (double precision) cut in finalize_sorted_cands might keep.
inline float min_p_candidate_threshold(float max_raw, const SpuleSamplingParams& params) noexcept {
    const double margin =
        (std::log(static_cast<double>(params.min_p)) - 1e-3) * static_cast<double>(params.temperature);
    return std::isfinite(margin) ? static_cast<float>(static_cast<double>(max_raw) + margin)
                                 : -std::numeric_limits<float>::infinity();
}

// True when the min_p-only distribution has candidates to weigh, i.e. the maximum logit stays
// finite after scaling by 1 / temperature. Otherwise build_filtered_dist returns the arg-max alone.
inline bool min_p_max_usable(float max_raw, const SpuleSamplingParams& params) noexcept {
    const double inv_t = 1.0 / static_cast<double>(params.temperature);
    return std::isfinite(static_cast<double>(max_raw) * inv_t);
}

// Builds the min_p-only distribution from its candidates, in any order: every token whose logit
// is at least min_p_candidate_threshold(max_raw, params), plus best_id (the smallest ID holding
// the maximum). Requires min_p_max_usable(max_raw, params). The result equals build_filtered_dist
// over the full logits; sorts cands in place.
inline void build_min_p_dist_from_cands(std::vector<LogitCand>& cands,
                                        uint32_t best_id,
                                        float max_raw,
                                        const SpuleSamplingParams& params,
                                        FilteredDist& out) {
    const double inv_t = 1.0 / static_cast<double>(params.temperature);
    const double max_l = static_cast<double>(max_raw) * inv_t;
    std::sort(cands.begin(), cands.end(), cand_better);
    finalize_sorted_cands(cands, cands.size(), 1.0, inv_t, max_l, true,
                          static_cast<double>(params.min_p), false, 0.0, best_id, out);
}

struct DraftPick {
    uint32_t id = 0u;
    float conf = 0.0f;  // estimated probability that the target draws the same token
};

// Draws a draft token from the draft head's best candidates (sorted in place) through the
// target's filters and with the noise of the draft's position. dist is scratch.
//
// Sampling at temperature T is greedy decoding on the logits l + T * G, G being the Gumbel noise,
// so conf is what it is for a greedy draft: the softmax probability of the winner, here among the
// noisy logits. The adaptive depth's calibration then holds for every temperature. Tokens the
// filters drop count with their plain logit, and so does a token that is left alone (no draw).
inline DraftPick pick_draft(std::vector<LogitCand>& cands,
                            const SpuleSamplingParams& params,
                            const PositionNoise& noise,
                            FilteredDist& dist) {
    DraftPick out;
    if (cands.empty()) return out;
    std::sort(cands.begin(), cands.end(), cand_better);
    out.id = cands[0].id;
    if (!min_p_max_usable(cands[0].logit, params)) return out;

    const double temp = static_cast<double>(params.temperature);
    const double inv_t = 1.0 / temp;
    const double max_l = static_cast<double>(cands[0].logit) * inv_t;
    const size_t count =
        params.top_k > 0u ? std::min<size_t>(params.top_k, cands.size()) : cands.size();
    const bool has_top_p = params.top_p > 0.0f && params.top_p < 1.0f;
    double z = 0.0;  // top_p's total: the candidates stand for the whole vocabulary
    for (size_t i = 0; has_top_p && i < count; ++i) {
        const double w = std::exp(static_cast<double>(cands[i].logit) * inv_t - max_l);
        if (!std::isnan(w)) z += w;
    }
    finalize_sorted_cands(cands, count, z, inv_t, max_l, params.min_p > 0.0f,
                          static_cast<double>(params.min_p), has_top_p,
                          static_cast<double>(params.top_p), cands[0].id, dist);

    // dist holds a prefix of cands.
    const size_t kept = dist.ids.size();
    const size_t win = kept > 1u ? dist.draw(noise) : 0u;
    auto noisy_logit = [&](size_t i) {
        double l = static_cast<double>(cands[i].logit);
        if (kept > 1u && i < kept) l -= temp * std::log(-std::log(noise.uniform(cands[i].id)));
        return l;
    };
    const double l_win = noisy_logit(win);
    double sum = 1.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        if (i == win || std::isnan(cands[i].logit)) continue;
        sum += std::exp(noisy_logit(i) - l_win);
    }
    out.id = dist.ids[win];
    out.conf = static_cast<float>(1.0 / sum);
    return out;
}

// Verifies k drafts for the positions first_pos, first_pos + 1, ... by drawing the target's own
// tokens. row(i) returns the target distribution after the first i drafts; it is called for
// i = 0, 1, ... with out[0 .. i-1] already written. Returns n, the number of accepted drafts;
// out[0 .. n-1] are those and out[n] is the token that ends the step: the target's token where it
// is not the draft, a stop token (even if drafted), or the token after the last draft.
template <typename Row, typename IsStop>
uint32_t verify_coupled(const uint32_t* drafts,
                        uint32_t k,
                        uint64_t key,
                        uint32_t first_pos,
                        Row&& row,
                        IsStop&& is_stop,
                        uint32_t* out) {
    for (uint32_t i = 0u;; ++i) {
        const FilteredDist& target = row(i);
        const uint32_t tok = target.draw_token(PositionNoise(key, first_pos + i));
        out[i] = tok;
        if (i == k || tok != drafts[i] || is_stop(tok)) return i;
    }
}

// The same step with rejection sampling and one random stream: a draft is accepted with its target
// probability, otherwise a draw from the other tokens replaces it. Advances rng_state.
template <typename Row, typename IsStop>
uint32_t verify_rejection(const uint32_t* drafts,
                          uint32_t k,
                          uint64_t& rng_state,
                          Row&& row,
                          IsStop&& is_stop,
                          uint32_t* out) {
    for (uint32_t i = 0u; i < k; ++i) {
        const FilteredDist& target = row(i);
        if (!target.accept_or_resample_draft(drafts[i], rng_state, out[i]) || is_stop(out[i])) {
            return i;
        }
    }
    out[k] = row(k).sample(rng_state);
    return k;
}

// Applies repeat_penalty in-place across two contiguous vocabulary shards:
// shard0 covers [0, n0) and shard1 covers [n0, n0 + n1).
inline void apply_repeat_penalty_shards(float* shard0,
                                        size_t n0,
                                        float* shard1,
                                        size_t n1,
                                        const uint32_t* recent,
                                        size_t n_recent,
                                        uint32_t repeat_last_n,
                                        float repeat_penalty,
                                        std::vector<uint32_t>& uniq_scratch) {
    if (repeat_penalty == 1.0f || n_recent == 0u || !recent) return;
    const size_t win = (repeat_last_n > 0u) ? std::min<size_t>(repeat_last_n, n_recent) : n_recent;
    const size_t start = n_recent - win;
    uniq_scratch.assign(recent + start, recent + n_recent);
    std::sort(uniq_scratch.begin(), uniq_scratch.end());
    uniq_scratch.erase(std::unique(uniq_scratch.begin(), uniq_scratch.end()), uniq_scratch.end());
    for (uint32_t tok : uniq_scratch) {
        if (tok < n0) {
            if (shard0) {
                float& lv = shard0[tok];
                lv = (lv > 0.0f) ? (lv / repeat_penalty) : (lv * repeat_penalty);
            }
        } else if (static_cast<size_t>(tok) - n0 < n1) {
            if (shard1) {
                float& lv = shard1[static_cast<size_t>(tok) - n0];
                lv = (lv > 0.0f) ? (lv / repeat_penalty) : (lv * repeat_penalty);
            }
        }
    }
}

// Builds the exact filtered target distribution over (shard0[0..n0), shard1[0..n1))
// for params.temperature > 0 without sorting the full vocabulary in the common case.
inline void build_filtered_dist(const float* shard0,
                                size_t n0,
                                const float* shard1,
                                size_t n1,
                                const SpuleSamplingParams& params,
                                SamplingScratch& scratch,
                                FilteredDist& out) {
    out.ids.clear();
    out.probs.clear();
    const size_t vocab = n0 + n1;
    if (vocab == 0u) {
        out.ids.push_back(0u);
        out.probs.push_back(1.0);
        return;
    }

    // Pass 1: find global max logit and its canonical smallest token ID.
    uint32_t best_id = 0u;
    float max_raw = -std::numeric_limits<float>::infinity();
    bool found_valid = false;
    auto scan_max = [&](const float* s, size_t n, uint32_t base) {
        if (!s) return;
        for (size_t i = 0; i < n; ++i) {
            const float v = s[i];
            if (std::isnan(v)) continue;
            if (!found_valid || v > max_raw) {
                max_raw = v;
                best_id = base + static_cast<uint32_t>(i);
                found_valid = true;
            }
        }
    };
    scan_max(shard0, n0, 0u);
    scan_max(shard1, n1, static_cast<uint32_t>(n0));

    const double temp_d = static_cast<double>(params.temperature);
    const double inv_t = 1.0 / temp_d;
    const double max_l = static_cast<double>(max_raw) * inv_t;
    if (!found_valid || !std::isfinite(max_l)) {
        out.ids.push_back(found_valid ? best_id : 0u);
        out.probs.push_back(1.0);
        return;
    }

    const bool has_top_k = (params.top_k > 0u && params.top_k < vocab);
    const bool has_min_p = (params.min_p > 0.0f);
    const bool has_top_p = (params.top_p > 0.0f && params.top_p < 1.0f);
    const double min_p_d = static_cast<double>(params.min_p);
    const double top_p_d = static_cast<double>(params.top_p);

    auto collect_above = [&](float thresh, bool force_best) {
        scratch.cands.clear();
        auto scan = [&](const float* s, size_t n, uint32_t base) {
            if (!s) return;
            for (size_t i = 0; i < n; ++i) {
                const float v = s[i];
                const uint32_t id = base + static_cast<uint32_t>(i);
                if ((!std::isnan(v) && v >= thresh) || (force_best && id == best_id)) {
                    scratch.cands.push_back(LogitCand{id, v});
                }
            }
        };
        scan(shard0, n0, 0u);
        scan(shard1, n1, static_cast<uint32_t>(n0));
    };

    auto collect_all = [&]() {
        scratch.cands.clear();
        scratch.cands.reserve(vocab);
        if (shard0) {
            for (size_t i = 0; i < n0; ++i) {
                scratch.cands.push_back(LogitCand{static_cast<uint32_t>(i), shard0[i]});
            }
        }
        if (shard1) {
            const uint32_t base = static_cast<uint32_t>(n0);
            for (size_t i = 0; i < n1; ++i) {
                scratch.cands.push_back(LogitCand{base + static_cast<uint32_t>(i), shard1[i]});
            }
        }
    };

    auto finalize_from_sorted = [&](size_t count, double z_denom) {
        finalize_sorted_cands(scratch.cands, count, z_denom, inv_t, max_l, has_min_p, min_p_d,
                              has_top_p, top_p_d, best_id, out);
    };

    // Fast Path 1: min_p only (no top_k, no top_p) — exact official NemoChonk path
    // (temperature=1.0, top_p=1.0, min_p=0.005). Because pn < min_p * p0 <=> exp(l/T - max_l) < min_p,
    // the full partition function cancels out completely and only min_p survivors are sorted.
    if (!has_top_k && has_min_p && !has_top_p) {
        collect_above(min_p_candidate_threshold(max_raw, params), true);
        build_min_p_dist_from_cands(scratch.cands, best_id, max_raw, params, out);
        return;
    }

    // Fast Path 2: top_k enabled — pre-filter high-probability tail before nth_element.
    if (has_top_k) {
        const size_t k = params.top_k;
        const double margin = -16.0 * temp_d;
        const float c_thresh = std::isfinite(margin)
            ? static_cast<float>(static_cast<double>(max_raw) + margin)
            : -std::numeric_limits<float>::infinity();
        collect_above(c_thresh, true);
        if (scratch.cands.size() < k) {
            collect_all();
        }
        if (scratch.cands.size() > k) {
            std::nth_element(
                scratch.cands.begin(),
                scratch.cands.begin() + static_cast<std::ptrdiff_t>(k),
                scratch.cands.end(),
                cand_better);
            scratch.cands.resize(k);
        }
        std::sort(scratch.cands.begin(), scratch.cands.end(), cand_better);
        double z_topk = 0.0;
        for (const auto& c : scratch.cands) {
            if (!std::isnan(c.logit)) {
                z_topk += std::exp(static_cast<double>(c.logit) * inv_t - max_l);
            }
        }
        finalize_from_sorted(scratch.cands.size(), z_topk);
        return;
    }

    // Fast Path 3: no top_k, with top_p < 1.0 and/or min_p == 0.
    // Compute exact z_full (skipping entries below max_raw - 38*T where exp < 3.1e-17) and
    // collect high-probability candidates in one linear pass.
    const double z_margin = -38.0 * temp_d;
    const float z_thresh = std::isfinite(z_margin)
        ? static_cast<float>(static_cast<double>(max_raw) + z_margin)
        : -std::numeric_limits<float>::infinity();
    const double cand_log = has_min_p ? (std::log(min_p_d) - 1e-3) : -16.0;
    const double cand_margin = cand_log * temp_d;
    const float c_thresh = std::isfinite(cand_margin)
        ? static_cast<float>(static_cast<double>(max_raw) + cand_margin)
        : -std::numeric_limits<float>::infinity();

    scratch.cands.clear();
    double z_full = 0.0;
    auto scan_z_and_cands = [&](const float* s, size_t n, uint32_t base) {
        if (!s) return;
        for (size_t i = 0; i < n; ++i) {
            const float v = s[i];
            const uint32_t id = base + static_cast<uint32_t>(i);
            if (!std::isnan(v) && v >= z_thresh) {
                z_full += std::exp(static_cast<double>(v) * inv_t - max_l);
                if (v >= c_thresh || id == best_id) {
                    scratch.cands.push_back(LogitCand{id, v});
                }
            } else if (id == best_id) {
                z_full += 1.0;
                scratch.cands.push_back(LogitCand{id, v});
            }
        }
    };
    scan_z_and_cands(shard0, n0, 0u);
    scan_z_and_cands(shard1, n1, static_cast<uint32_t>(n0));

    std::sort(scratch.cands.begin(), scratch.cands.end(), cand_better);

    // Check whether the pre-filtered candidate set is guaranteed complete.
    bool complete = has_min_p || (scratch.cands.size() == vocab);
    if (!complete && has_top_p && z_full > 0.0) {
        double mass = 0.0;
        for (const auto& c : scratch.cands) {
            mass += std::exp(static_cast<double>(c.logit) * inv_t - max_l);
        }
        if (mass / z_full >= top_p_d) {
            complete = true;
        }
    }
    if (!complete) {
        // Rare fallback (flat/near-uniform logits or pure untruncated temperature with wide tail).
        collect_above(z_thresh, true);
        if (scratch.cands.empty()) {
            collect_all();
        }
        std::sort(scratch.cands.begin(), scratch.cands.end(), cand_better);
    }
    finalize_from_sorted(scratch.cands.size(), z_full);
}

}  // namespace spule::models::sampling

#endif  // SPULE_MODELS_SAMPLING_OPS_HPP
