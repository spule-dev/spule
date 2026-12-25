// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "models/sampling_ops.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#define CHECK(expr)                                                                        \
    do {                                                                                   \
        if (!(expr)) {                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);          \
            return 1;                                                                      \
        }                                                                                  \
    } while (0)

namespace {

using namespace spule::models::sampling;

// Brute-force full-sort reference matching the original sample_logits semantics.
FilteredDist brute_force_ref(const std::vector<float>& logits, const SpuleSamplingParams& params) {
    const size_t vocab = logits.size();
    std::vector<uint32_t> order(vocab);
    std::iota(order.begin(), order.end(), 0u);
    auto cmp = [&](uint32_t a, uint32_t b) {
        const float va = std::isnan(logits[a]) ? -std::numeric_limits<float>::infinity() : logits[a];
        const float vb = std::isnan(logits[b]) ? -std::numeric_limits<float>::infinity() : logits[b];
        if (va != vb) return va > vb;
        return a < b;
    };
    const size_t k = (params.top_k > 0 && params.top_k < vocab) ? params.top_k : vocab;
    if (k < vocab) {
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k), order.end(), cmp);
    } else {
        std::sort(order.begin(), order.end(), cmp);
    }
    const double inv_t = 1.0 / static_cast<double>(params.temperature);
    const double max_l = static_cast<double>(logits[order[0]]) * inv_t;
    FilteredDist out;
    if (!std::isfinite(max_l)) {
        out.ids = {order[0]};
        out.probs = {1.0};
        return out;
    }
    std::vector<double> weights(k);
    double sum = 0.0;
    for (size_t i = 0; i < k; ++i) {
        const float lv = logits[order[i]];
        const double w = std::isnan(lv) ? 0.0 : std::exp(static_cast<double>(lv) * inv_t - max_l);
        weights[i] = w;
        sum += w;
    }
    const double p0 = (sum > 0.0) ? (weights[0] / sum) : 1.0;
    double cum = 0.0;
    double keep_sum = 0.0;
    for (size_t i = 0; i < k; ++i) {
        const double pn = (sum > 0.0) ? (weights[i] / sum) : 0.0;
        if (params.min_p > 0.0f && i > 0u && pn < static_cast<double>(params.min_p) * p0) {
            break;
        }
        out.ids.push_back(order[i]);
        out.probs.push_back(weights[i]);
        keep_sum += weights[i];
        cum += pn;
        if (params.top_p > 0.0f && params.top_p < 1.0f &&
            cum >= static_cast<double>(params.top_p)) {
            break;
        }
    }
    for (double& p : out.probs) p /= keep_sum;
    return out;
}

int verify_parity_case(const char* name,
                       const std::vector<float>& logits,
                       const SpuleSamplingParams& params,
                       bool two_shards) {
    const FilteredDist ref = brute_force_ref(logits, params);
    SamplingScratch sc;
    FilteredDist got;
    if (two_shards) {
        const size_t n0 = logits.size() / 2u;
        const size_t n1 = logits.size() - n0;
        build_filtered_dist(logits.data(), n0, logits.data() + n0, n1, params, sc, got);
    } else {
        build_filtered_dist(logits.data(), logits.size(), nullptr, 0u, params, sc, got);
    }

    // Compare total variation distance over full support (exact IDs and probabilities).
    CHECK(!got.ids.empty());
    double sum_p = 0.0;
    for (double p : got.probs) {
        CHECK(std::isfinite(p) && p >= 0.0);
        sum_p += p;
    }
    CHECK(std::fabs(sum_p - 1.0) < 1e-10);

    // Check every token in ref matches got within tight numerical tolerance.
    double max_diff = 0.0;
    for (size_t i = 0; i < ref.ids.size(); ++i) {
        const double gp = got.prob_of(ref.ids[i]);
        max_diff = std::max(max_diff, std::fabs(ref.probs[i] - gp));
    }
    for (size_t i = 0; i < got.ids.size(); ++i) {
        const double rp = ref.prob_of(got.ids[i]);
        max_diff = std::max(max_diff, std::fabs(got.probs[i] - rp));
    }
    if (max_diff > 1e-9) {
        std::fprintf(stderr, "FAIL parity %s: max_diff=%.3e (ref_n=%zu got_n=%zu)\n",
                     name, max_diff, ref.ids.size(), got.ids.size());
        return 1;
    }
    std::printf("  parity %-32s: PASS (support=%zu max_diff=%.2e)\n", name, got.ids.size(), max_diff);
    return 0;
}

int test_distribution_parity() {
    std::mt19937 rng(1337u);
    std::normal_distribution<float> dist(0.0f, 3.0f);
    constexpr size_t V = 8192u;
    std::vector<float> logits(V);
    for (float& x : logits) x = dist(rng);
    // Inject a few high peaks + NaN + -inf
    logits[42] = 14.5f;
    logits[5000] = 13.8f;
    logits[123] = 12.2f;
    logits[7000] = 10.1f;
    logits[7] = std::numeric_limits<float>::quiet_NaN();
    logits[8] = -std::numeric_limits<float>::infinity();

    auto mk = [](float t, float top_p, uint32_t top_k, float min_p) {
        SpuleSamplingParams p{};
        spule_sampling_params_init(&p);
        p.temperature = t;
        p.top_p = top_p;
        p.top_k = top_k;
        p.min_p = min_p;
        return p;
    };

    if (verify_parity_case("nemochonk_official_1shard", logits, mk(1.0f, 1.0f, 0u, 0.005f), false)) return 1;
    if (verify_parity_case("nemochonk_official_2shards", logits, mk(1.0f, 1.0f, 0u, 0.005f), true)) return 1;
    if (verify_parity_case("top_p_09_only", logits, mk(0.8f, 0.9f, 0u, 0.0f), true)) return 1;
    if (verify_parity_case("top_p_095_min_p_002", logits, mk(1.0f, 0.95f, 0u, 0.02f), true)) return 1;
    if (verify_parity_case("top_k_20_top_p_095", logits, mk(1.0f, 0.95f, 20u, 0.0f), true)) return 1;
    if (verify_parity_case("top_k_50_min_p_005", logits, mk(1.2f, 1.0f, 50u, 0.05f), true)) return 1;
    if (verify_parity_case("pure_temperature_no_trunc", logits, mk(1.0f, 1.0f, 0u, 0.0f), true)) return 1;
    if (verify_parity_case("min_p_1_exact_mode", logits, mk(1.0f, 1.0f, 0u, 1.0f), true)) return 1;

    // Flat uniform logits (stresses fallback path when top_p < 1)
    std::vector<float> flat(512u, 2.5f);
    if (verify_parity_case("flat_uniform_top_p_05", flat, mk(1.0f, 0.5f, 0u, 0.0f), true)) return 1;

    // Extreme values: +inf and all-NaN must not produce NaN or crash
    std::vector<float> inf_logits = logits;
    inf_logits[999] = std::numeric_limits<float>::infinity();
    SamplingScratch sc;
    FilteredDist got;
    build_filtered_dist(inf_logits.data(), inf_logits.size(), nullptr, 0u, mk(1.0f, 1.0f, 0u, 0.005f), sc, got);
    CHECK(got.ids.size() == 1u && got.ids[0] == 999u && got.probs[0] == 1.0);

    std::vector<float> nan_logits(64u, std::numeric_limits<float>::quiet_NaN());
    build_filtered_dist(nan_logits.data(), nan_logits.size(), nullptr, 0u, mk(1.0f, 1.0f, 0u, 0.005f), sc, got);
    CHECK(got.ids.size() == 1u && got.ids[0] == 0u && got.probs[0] == 1.0);

    // Repeat penalty across two shards (positive & negative logits, deduplicated history, repeat_last_n)
    std::vector<float> rp_a = {4.0f, -2.0f, 6.0f, 1.0f};
    std::vector<float> rp_b = {8.0f, -3.0f, 5.0f, 2.0f};
    std::vector<uint32_t> hist = {0u, 1u, 1u, 4u, 5u, 4u};  // last 4 = {1, 4, 5, 4} -> {1, 4, 5}
    std::vector<uint32_t> uniq;
    apply_repeat_penalty_shards(rp_a.data(), rp_a.size(), rp_b.data(), rp_b.size(),
                                hist.data(), hist.size(), 4u, 2.0f, uniq);
    CHECK(rp_a[0] == 4.0f);   // outside repeat_last_n=4
    CHECK(rp_a[1] == -4.0f);  // negative * 2.0
    CHECK(rp_b[0] == 4.0f);   // id 4: positive / 2.0 (applied once despite duplicate)
    CHECK(rp_b[1] == -6.0f);  // id 5: negative * 2.0
    std::printf("  repeat_penalty_shards                 : PASS\n");
    return 0;
}

int test_speculative_sampling_exactness() {
    // Verify Leviathan et al. Theorem 1 exactness empirically across 400,000 trials
    // for draft tokens covering p=0.0, p=0.05, p=0.55, and p=1.0!
    FilteredDist target;
    target.ids = {10u, 20u, 30u, 40u, 50u};
    target.probs = {0.55, 0.25, 0.12, 0.05, 0.03};

    constexpr size_t N = 400000u;
    uint64_t rng = 0x123456789ABCDEF1ull;
    for (uint32_t draft_tok : {10u, 40u, 999u}) {
        size_t counts[5] = {};
        size_t accepted = 0;
        for (size_t t = 0; t < N; ++t) {
            uint32_t out = 0u;
            if (target.accept_or_resample_draft(draft_tok, rng, out)) {
                ++accepted;
            }
            bool found = false;
            for (size_t j = 0; j < 5; ++j) {
                if (out == target.ids[j]) {
                    ++counts[j];
                    found = true;
                    break;
                }
            }
            CHECK(found);
        }
        double tv = 0.0;
        for (size_t j = 0; j < 5; ++j) {
            const double emp = static_cast<double>(counts[j]) / static_cast<double>(N);
            tv += 0.5 * std::fabs(emp - target.probs[j]);
        }
        const double exp_acc = target.prob_of(draft_tok);
        const double emp_acc = static_cast<double>(accepted) / static_cast<double>(N);
        CHECK(std::fabs(emp_acc - exp_acc) < 0.005);
        CHECK(tv < 0.004);
        std::printf("  speculative_exactness (draft=%3u, p=%.2f): PASS (emp_acc=%.4f TV=%.5f)\n",
                    draft_tok, exp_acc, emp_acc, tv);
    }

    // Degenerate p=1.0 draft must ALWAYS accept and never touch excluded resampling.
    FilteredDist one;
    one.ids = {77u};
    one.probs = {1.0};
    for (int t = 0; t < 1000; ++t) {
        uint32_t out = 0u;
        CHECK(one.accept_or_resample_draft(77u, rng, out));
        CHECK(out == 77u);
    }
    return 0;
}

int test_262k_speed() {
    // Realistic 262,144-vocab NemoChonk official sampling latency check.
    constexpr size_t V = 262144u;
    std::mt19937 rng(2026u);
    std::normal_distribution<float> dist(0.0f, 2.5f);
    std::vector<float> logits(V);
    for (float& x : logits) x = dist(rng);
    logits[12345] = 18.0f;
    logits[200000] = 17.2f;
    logits[54321] = 16.0f;

    SpuleSamplingParams p{};
    spule_sampling_params_init(&p);
    p.temperature = 1.0f;
    p.top_p = 1.0f;
    p.min_p = 0.005f;

    SamplingScratch sc;
    FilteredDist out;
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int kIters = 100;
    for (int i = 0; i < kIters; ++i) {
        build_filtered_dist(logits.data(), V / 2u, logits.data() + V / 2u, V / 2u, p, sc, out);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double avg_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(kIters);
    std::printf("  262k_vocab_min_p_0005 speed           : %.3f ms/tok (support=%zu)\n",
                avg_ms, out.ids.size());
    CHECK(avg_ms < 2.0);
    return 0;
}

// The engine's min_p device filter: the per-shard arg-max (smallest ID among equal maxima) merged
// across shards, the candidate threshold, then build_min_p_dist_from_cands on the candidates in
// arbitrary order must reproduce build_filtered_dist on the full logits bit for bit.
int min_p_cands_case(const char* name,
                     const std::vector<float>& logits,
                     const SpuleSamplingParams& params,
                     size_t n0,
                     std::mt19937& rng) {
    const size_t n1 = logits.size() - n0;
    SamplingScratch sc;
    FilteredDist ref;
    build_filtered_dist(logits.data(), n0, n1 > 0u ? logits.data() + n0 : nullptr, n1, params, sc, ref);

    struct ShardMax {
        uint32_t id;
        float val;
    };
    auto shard_max = [&](size_t begin, size_t end) {
        ShardMax m{static_cast<uint32_t>(begin), -std::numeric_limits<float>::infinity()};
        bool found = false;
        for (size_t i = begin; i < end; ++i) {
            const float v = logits[i];
            if (std::isnan(v)) continue;
            if (!found || v > m.val) {
                m = ShardMax{static_cast<uint32_t>(i), v};
                found = true;
            }
        }
        return m;
    };
    ShardMax g = shard_max(0u, n0);
    if (n1 > 0u) {
        const ShardMax o = shard_max(n0, logits.size());
        if (o.val > g.val || (o.val == g.val && o.id < g.id)) g = o;
    }
    if (!min_p_max_usable(g.val, params)) {
        std::printf("  min_p cands %-28s: fallback (max not usable)\n", name);
        return 0;
    }
    const float thresh = min_p_candidate_threshold(g.val, params);
    std::vector<LogitCand> cands;
    for (size_t i = 0; i < logits.size(); ++i) {
        const float v = logits[i];
        if ((!std::isnan(v) && v >= thresh) || i == g.id) {
            cands.push_back(LogitCand{static_cast<uint32_t>(i), v});
        }
    }
    std::shuffle(cands.begin(), cands.end(), rng);
    const size_t n_cands = cands.size();
    FilteredDist got;
    build_min_p_dist_from_cands(cands, g.id, g.val, params, got);

    CHECK(got.ids == ref.ids);
    CHECK(got.probs.size() == ref.probs.size());
    for (size_t i = 0; i < got.probs.size(); ++i) {
        CHECK(std::memcmp(&got.probs[i], &ref.probs[i], sizeof(double)) == 0);
    }
    std::printf("  min_p cands %-28s: PASS (candidates=%zu support=%zu)\n", name, n_cands,
                got.ids.size());
    return 0;
}

int test_min_p_candidates() {
    std::mt19937 rng(4242u);
    std::normal_distribution<float> normal(0.0f, 3.0f);
    constexpr size_t V = 262144u;
    std::vector<float> logits(V);
    SpuleSamplingParams p{};
    spule_sampling_params_init(&p);

    const float temps[] = {1.0f, 0.7f, 1.6f};
    const float min_ps[] = {0.005f, 0.05f, 0.4f};
    int n = 0;
    for (float t : temps) {
        for (float mp : min_ps) {
            for (float& x : logits) x = normal(rng);
            p.temperature = t;
            p.min_p = mp;
            char name[64];
            std::snprintf(name, sizeof(name), "normal T=%.1f min_p=%.3f", t, mp);
            if (min_p_cands_case(name, logits, p, (n++ % 2 == 0) ? V / 2u : V, rng) != 0) return 1;
        }
    }

    p.temperature = 1.0f;
    p.min_p = 0.005f;
    // Peaked: one dominant token, maximum in the second shard.
    for (float& x : logits) x = normal(rng);
    logits[200001] = 40.0f;
    if (min_p_cands_case("peaked, max in shard 1", logits, p, V / 2u, rng) != 0) return 1;
    // Ties at the maximum across both shards (the smaller ID wins), NaN and -inf entries.
    for (float& x : logits) x = normal(rng);
    logits[7] = 25.0f;
    logits[150000] = 25.0f;
    logits[150001] = 25.0f;
    for (size_t i = 0; i < V; i += 97u) logits[i + 1u] = std::numeric_limits<float>::quiet_NaN();
    for (size_t i = 0; i < V; i += 89u) logits[i + 2u] = -std::numeric_limits<float>::infinity();
    if (min_p_cands_case("ties across shards + NaN/-inf", logits, p, V / 2u, rng) != 0) return 1;
    // Entries exactly at the candidate threshold must be kept.
    for (float& x : logits) x = normal(rng) - 10.0f;
    logits[1000] = 12.0f;
    const float th = min_p_candidate_threshold(12.0f, p);
    logits[2000] = th;
    logits[140000] = th;
    logits[3000] = std::nextafter(th, -std::numeric_limits<float>::infinity());
    if (min_p_cands_case("entries at the threshold", logits, p, V / 2u, rng) != 0) return 1;
    // Shard 0 all NaN: the maximum comes from shard 1.
    for (size_t i = 0; i < V / 2u; ++i) logits[i] = std::numeric_limits<float>::quiet_NaN();
    for (size_t i = V / 2u; i < V; ++i) logits[i] = normal(rng);
    if (min_p_cands_case("shard 0 all NaN", logits, p, V / 2u, rng) != 0) return 1;
    // All -inf, or a +inf maximum: no usable maximum (the engine samples from the full logits).
    const float inf = std::numeric_limits<float>::infinity();
    std::fill(logits.begin(), logits.end(), -inf);
    if (min_p_cands_case("all -inf", logits, p, V / 2u, rng) != 0) return 1;
    for (float& x : logits) x = normal(rng);
    logits[123] = inf;
    if (min_p_cands_case("+inf maximum", logits, p, V / 2u, rng) != 0) return 1;
    CHECK(!min_p_max_usable(inf, p));
    CHECK(!min_p_max_usable(-inf, p));
    CHECK(!min_p_max_usable(std::numeric_limits<float>::quiet_NaN(), p));
    CHECK(min_p_max_usable(3.0f, p));
    // min_p = 1 keeps only ties of the maximum; the candidate slack lets a near-tie through
    // to the exact cut, which drops it.
    p.min_p = 1.0f;
    for (float& x : logits) x = normal(rng);
    logits[10] = 30.0f;
    logits[200000] = 30.0f;
    logits[11] = std::nextafter(30.0f, -inf);
    if (min_p_cands_case("min_p=1, ties and a near-tie", logits, p, V / 2u, rng) != 0) return 1;
    // A small temperature narrows the cut to a sliver below the maximum.
    p.min_p = 0.005f;
    p.temperature = 0.05f;
    for (float& x : logits) x = normal(rng);
    logits[777] = 12.0f;
    logits[150777] = 11.9f;
    logits[778] = 11.85f;
    if (min_p_cands_case("T=0.05", logits, p, V / 2u, rng) != 0) return 1;
    p.temperature = 1.0f;

    // The device filter applies to the min_p-only configuration alone.
    p.top_k = 40u;
    CHECK(!is_min_p_only(p, V));
    p.top_k = 0u;
    p.top_p = 0.9f;
    CHECK(!is_min_p_only(p, V));
    p.top_p = 1.0f;
    p.min_p = 0.0f;
    CHECK(!is_min_p_only(p, V));
    p.min_p = 0.005f;
    p.top_k = static_cast<uint32_t>(V);  // top_k >= vocab is no top_k
    CHECK(is_min_p_only(p, V));
    return 0;
}

double pearson(const std::vector<double>& a, const std::vector<double>& b) {
    const double n = static_cast<double>(a.size());
    const double ma = std::accumulate(a.begin(), a.end(), 0.0) / n;
    const double mb = std::accumulate(b.begin(), b.end(), 0.0) / n;
    double sab = 0.0, saa = 0.0, sbb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        sab += (a[i] - ma) * (b[i] - mb);
        saa += (a[i] - ma) * (a[i] - ma);
        sbb += (b[i] - mb) * (b[i] - mb);
    }
    return sab / std::sqrt(saa * sbb);
}

int test_position_noise() {
    // Uniform along each of its three inputs, and neighbours are uncorrelated.
    constexpr size_t N = 1u << 20;
    constexpr size_t kBins = 64u;
    struct Axis {
        const char* name;
        double (*at)(size_t i);
    };
    const Axis axes[] = {
        {"id", [](size_t i) { return PositionNoise(42u, 7u).uniform(static_cast<uint32_t>(i)); }},
        {"position",
         [](size_t i) { return PositionNoise(42u, static_cast<uint32_t>(i)).uniform(1234u); }},
        {"key", [](size_t i) { return PositionNoise(i, 7u).uniform(1234u); }},
    };
    for (const Axis& ax : axes) {
        std::vector<double> u(N);
        std::vector<size_t> bins(kBins, 0u);
        for (size_t i = 0; i < N; ++i) {
            u[i] = ax.at(i);
            CHECK(u[i] > 0.0 && u[i] < 1.0);
            ++bins[static_cast<size_t>(u[i] * static_cast<double>(kBins))];
        }
        const double expect = static_cast<double>(N) / static_cast<double>(kBins);
        double chi2 = 0.0;
        for (size_t c : bins) {
            const double d = static_cast<double>(c) - expect;
            chi2 += d * d / expect;
        }
        const std::vector<double> a(u.begin(), u.end() - 1), b(u.begin() + 1, u.end());
        const double r = pearson(a, b);
        std::printf("  position_noise along %-17s: chi2=%.1f (63 dof) neighbour r=%+.5f\n", ax.name,
                    chi2, r);
        CHECK(chi2 < 63.0 + 6.0 * std::sqrt(2.0 * 63.0));
        CHECK(std::fabs(r) < 5.0 / std::sqrt(static_cast<double>(N)));
    }
    return 0;
}

int test_draw_exactness() {
    FilteredDist target;
    target.ids = {10u, 20u, 30u, 40u, 50u};
    target.probs = {0.55, 0.25, 0.12, 0.05, 0.03};
    constexpr size_t N = 400000u;
    for (int over_keys = 0; over_keys < 2; ++over_keys) {
        size_t counts[5] = {};
        size_t pairs[5][5] = {};
        size_t prev = 0u;
        for (size_t t = 0; t < N; ++t) {
            const PositionNoise noise = over_keys ? PositionNoise(t * 0x1234567ull, 99u)
                                                  : PositionNoise(99u, static_cast<uint32_t>(t));
            const size_t i = target.draw(noise);
            CHECK(i < 5u);
            ++counts[i];
            if (t > 0u) ++pairs[prev][i];
            prev = i;
        }
        double tv = 0.0, tv2 = 0.0;
        for (size_t i = 0; i < 5; ++i) {
            tv += 0.5 * std::fabs(static_cast<double>(counts[i]) / N - target.probs[i]);
            for (size_t j = 0; j < 5; ++j) {
                tv2 += 0.5 * std::fabs(static_cast<double>(pairs[i][j]) / (N - 1u) -
                                       target.probs[i] * target.probs[j]);
            }
        }
        std::printf("  draw_exactness over %-18s: TV=%.5f, consecutive pairs TV=%.5f\n",
                    over_keys ? "keys" : "positions", tv, tv2);
        CHECK(tv < 0.004);
        CHECK(tv2 < 0.008);
    }

    // The skip of the logarithm never changes the winner: against arg-max of log(p) + Gumbel.
    std::mt19937 rng(77u);
    std::normal_distribution<double> normal(0.0, 3.0);
    for (uint32_t t = 0; t < 4000u; ++t) {
        FilteredDist d;
        const size_t n = 1u + rng() % 600u;
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            d.ids.push_back(static_cast<uint32_t>(rng() % 262144u));
            d.probs.push_back(i % 17u == 5u ? 0.0 : std::exp(normal(rng)));
            sum += d.probs.back();
        }
        for (double& p : d.probs) p /= sum;
        const PositionNoise noise(t, t * 3u);
        size_t ref = 0u;
        double ref_v = -std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < n; ++i) {
            const double v = std::log(d.probs[i]) - std::log(-std::log(noise.uniform(d.ids[i])));
            if (v > ref_v) {
                ref_v = v;
                ref = i;
            }
        }
        CHECK(d.ids[d.draw(noise)] == d.ids[ref]);
    }
    CHECK(FilteredDist{}.draw_token(PositionNoise(1u, 2u)) == 0u);
    return 0;
}

int test_pick_draft() {
    // A draft head that agrees with the target finds its token under every filter.
    std::mt19937 rng(4242u);
    std::normal_distribution<float> normal(0.0f, 2.0f);
    SamplingScratch sc;
    FilteredDist target, dist;
    size_t cases = 0u;
    for (float temp : {0.2f, 0.7f, 1.0f, 1.6f}) {
        for (float min_p : {0.0f, 0.005f, 0.1f}) {
            for (uint32_t top_k : {0u, 1u, 5u}) {
                for (float top_p : {1.0f, 0.5f, 0.9f}) {
                    SpuleSamplingParams p{};
                    spule_sampling_params_init(&p);
                    p.temperature = temp;
                    p.min_p = min_p;
                    p.top_k = top_k;
                    p.top_p = top_p;
                    for (uint32_t t = 0; t < 200u; ++t) {
                        std::vector<float> logits(16u);
                        std::vector<LogitCand> cands;
                        for (uint32_t i = 0; i < 16u; ++i) {
                            logits[i] = normal(rng);
                            cands.push_back(LogitCand{i, logits[i]});
                        }
                        std::shuffle(cands.begin(), cands.end(), rng);
                        build_filtered_dist(logits.data(), 16u, nullptr, 0u, p, sc, target);
                        const PositionNoise noise(t, 1000u + t);
                        const DraftPick pick = pick_draft(cands, p, noise, dist);
                        CHECK(pick.id == target.draw_token(noise));
                        CHECK(pick.conf > 0.0f && pick.conf <= 1.0f);
                        ++cases;
                    }
                }
            }
        }
    }

    // Without a draw, and as T goes to 0, the confidence is the arg-max's softmax probability.
    const std::vector<LogitCand> three = {{5u, 2.0f}, {6u, 1.0f}, {7u, 0.0f}};
    const double greedy_conf = 1.0 / (1.0 + std::exp(-1.0) + std::exp(-2.0));
    SpuleSamplingParams p{};
    spule_sampling_params_init(&p);
    p.temperature = 1.0f;
    p.top_k = 1u;
    std::vector<LogitCand> c = three;
    DraftPick pick = pick_draft(c, p, PositionNoise(3u, 4u), dist);
    CHECK(pick.id == 5u && std::fabs(pick.conf - greedy_conf) < 1e-6);
    p.top_k = 0u;
    p.min_p = 0.0f;
    p.temperature = 1e-3f;
    for (uint32_t t = 0; t < 100u; ++t) {
        c = three;
        pick = pick_draft(c, p, PositionNoise(3u, t), dist);
        CHECK(pick.id == 5u && std::fabs(pick.conf - greedy_conf) < 0.02);
    }

    // Unusable candidates give a zero confidence, which keeps no draft; NaN never wins.
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    p.temperature = 1.0f;
    p.min_p = 0.005f;
    c.clear();
    CHECK(pick_draft(c, p, PositionNoise(1u, 1u), dist).conf == 0.0f);
    c = {{1u, nan}, {2u, nan}};
    CHECK(pick_draft(c, p, PositionNoise(1u, 1u), dist).conf == 0.0f);
    c = {{1u, -inf}, {2u, -inf}};
    CHECK(pick_draft(c, p, PositionNoise(1u, 1u), dist).conf == 0.0f);
    c = {{1u, 0.0f}, {2u, inf}};
    CHECK(pick_draft(c, p, PositionNoise(1u, 1u), dist).conf == 0.0f);
    for (float top_p : {1.0f, 0.9f}) {
        p.top_p = top_p;
        for (uint32_t t = 0; t < 100u; ++t) {
            c = {{1u, nan}, {2u, 1.0f}, {3u, -inf}, {4u, 0.5f}};
            pick = pick_draft(c, p, PositionNoise(5u, t), dist);
            CHECK(pick.id == 2u || pick.id == 4u);
            CHECK(pick.conf > 0.0f && pick.conf <= 1.0f);
        }
    }
    c = {{9u, -3.0f}};
    pick = pick_draft(c, p, PositionNoise(1u, 1u), dist);
    CHECK(pick.id == 9u && pick.conf == 1.0f);
    std::printf("  pick_draft agrees with the target    : PASS (%zu cases)\n", cases);
    return 0;
}

// A toy language model: the logits depend on the last two tokens. The draft model sees the same
// logits with an error of its own per context and token.
constexpr uint32_t kToyVocab = 400u;

void toy_logits(uint32_t t1, uint32_t t0, float draft_error, std::vector<float>& out) {
    const uint64_t ctx = mix64((static_cast<uint64_t>(t1) << 32) | t0);
    auto normal = [](uint64_t h) {
        const double u = PositionNoise(h, 0u).uniform(1u);
        const double v = PositionNoise(h, 0u).uniform(2u);
        return static_cast<float>(std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v));
    };
    out.resize(kToyVocab);
    for (uint32_t i = 0; i < kToyVocab; ++i) {
        out[i] = 3.0f * normal(ctx + i);
        if (draft_error > 0.0f) out[i] += draft_error * normal(ctx + 1000003u * (i + 1u));
    }
}

struct ToyRun {
    std::vector<uint32_t> tokens;
    size_t drafted = 0u;   // drafts the verification looked at
    size_t accepted = 0u;
    double conf_sum = 0.0;  // of those
};

enum class ToyMode { kPlain, kCoupled, kArgMax };

ToyRun toy_generate(ToyMode mode, const SpuleSamplingParams& p, uint64_t key, size_t n_tokens) {
    ToyRun run;
    std::vector<uint32_t> seq = {1u, 2u};
    std::vector<float> logits;
    SamplingScratch sc;
    FilteredDist target, dist;
    std::mt19937 depth_rng(5u);
    uint64_t rejection_state = key;
    auto is_stop = [](uint32_t tok) { return tok % 50u == 7u; };

    while (seq.size() < n_tokens + 2u) {
        const uint32_t first_pos = static_cast<uint32_t>(seq.size());
        const uint32_t k = mode == ToyMode::kPlain ? 0u : depth_rng() % 8u;
        uint32_t drafts[7] = {};
        float confs[7] = {};
        std::vector<uint32_t> ctx = seq;
        for (uint32_t j = 0; j < k; ++j) {
            toy_logits(ctx[ctx.size() - 2u], ctx.back(), 0.8f, logits);
            std::vector<LogitCand> cands;
            for (uint32_t i = 0; i < kToyVocab; ++i) cands.push_back(LogitCand{i, logits[i]});
            std::partial_sort(cands.begin(), cands.begin() + 16, cands.end(), cand_better);
            cands.resize(16u);
            const DraftPick pick =
                pick_draft(cands, p, PositionNoise(key, first_pos + j), dist);
            drafts[j] = mode == ToyMode::kArgMax ? cands[0].id : pick.id;
            confs[j] = pick.conf;
            ctx.push_back(drafts[j]);
        }
        uint32_t out[8] = {};
        std::vector<uint32_t> hist = seq;
        auto row = [&](uint32_t i) -> const FilteredDist& {
            if (i > 0u) hist.push_back(out[i - 1u]);
            toy_logits(hist[hist.size() - 2u], hist.back(), 0.0f, logits);
            apply_repeat_penalty_shards(logits.data(), logits.size(), nullptr, 0u, hist.data(),
                                        hist.size(), p.repeat_last_n, p.repeat_penalty, sc.rp_uniq);
            build_filtered_dist(logits.data(), logits.size(), nullptr, 0u, p, sc, target);
            return target;
        };
        const uint32_t n =
            mode == ToyMode::kArgMax
                ? verify_rejection(drafts, k, rejection_state, row, is_stop, out)
                : verify_coupled(drafts, k, key, first_pos, row, is_stop, out);
        seq.insert(seq.end(), out, out + n + 1u);
        run.accepted += n;
        const uint32_t looked_at = std::min(n + 1u, k);
        run.drafted += looked_at;
        for (uint32_t j = 0; j < looked_at; ++j) run.conf_sum += confs[j];
    }
    run.tokens.assign(seq.begin() + 2, seq.begin() + 2 + static_cast<std::ptrdiff_t>(n_tokens));
    return run;
}

int test_coupled_speculation() {
    constexpr size_t kTokens = 6000u;
    struct Case {
        const char* name;
        float temp, min_p, top_p, repeat_penalty;
        uint32_t top_k;
    };
    const Case cases[] = {
        {"T=1 min_p=.005", 1.0f, 0.005f, 1.0f, 1.0f, 0u},
        {"T=.6 top_k=40 top_p=.95", 0.6f, 0.0f, 0.95f, 1.0f, 40u},
        {"T=1 repeat_penalty=1.2", 1.0f, 0.005f, 1.0f, 1.2f, 0u},
    };
    for (const Case& cs : cases) {
        SpuleSamplingParams p{};
        spule_sampling_params_init(&p);
        p.temperature = cs.temp;
        p.min_p = cs.min_p;
        p.top_p = cs.top_p;
        p.top_k = cs.top_k;
        p.repeat_penalty = cs.repeat_penalty;
        p.repeat_last_n = 64u;
        const ToyRun plain = toy_generate(ToyMode::kPlain, p, 2026u, kTokens);
        const ToyRun coupled = toy_generate(ToyMode::kCoupled, p, 2026u, kTokens);
        const ToyRun argmax = toy_generate(ToyMode::kArgMax, p, 2026u, kTokens);
        CHECK(plain.tokens == coupled.tokens);
        CHECK(plain.tokens != toy_generate(ToyMode::kPlain, p, 2027u, kTokens).tokens);
        const double ac = static_cast<double>(coupled.accepted) / static_cast<double>(coupled.drafted);
        const double aa = static_cast<double>(argmax.accepted) / static_cast<double>(argmax.drafted);
        std::printf("  coupled = plain, %-20s: PASS (accept %.3f, conf %.3f; arg-max draft %.3f)\n",
                    cs.name, ac, coupled.conf_sum / static_cast<double>(coupled.drafted), aa);
        CHECK(ac > aa + 0.03);
    }
    return 0;
}

int test_verify_step_ends() {
    // Every row is certain of token 10 + i.
    FilteredDist one;
    one.probs = {1.0};
    auto row = [&](uint32_t i) -> const FilteredDist& {
        one.ids = {10u + i};
        return one;
    };
    auto never = [](uint32_t) { return false; };
    auto stop_11 = [](uint32_t tok) { return tok == 11u; };
    const uint32_t good[3] = {10u, 11u, 12u};
    const uint32_t bad[3] = {10u, 99u, 12u};
    for (int coupled = 0; coupled < 2; ++coupled) {
        uint64_t state = 9u;
        uint32_t out[4] = {};
        auto run = [&](const uint32_t* d, uint32_t k, auto&& stop) {
            std::fill(out, out + 4, 0u);
            return coupled ? verify_coupled(d, k, 9u, 100u, row, stop, out)
                           : verify_rejection(d, k, state, row, stop, out);
        };
        CHECK(run(good, 3u, never) == 3u);
        CHECK(out[0] == 10u && out[1] == 11u && out[2] == 12u && out[3] == 13u);
        CHECK(run(bad, 3u, never) == 1u);
        CHECK(out[0] == 10u && out[1] == 11u && out[2] == 0u);
        // A drafted stop token ends the step as its pending token.
        CHECK(run(good, 3u, stop_11) == 1u);
        CHECK(out[0] == 10u && out[1] == 11u && out[2] == 0u);
        CHECK(run(good, 0u, never) == 0u);
        CHECK(out[0] == 10u && out[1] == 0u);
    }
    return 0;
}

int test_262k_draw_speed() {
    // The unfiltered distribution keeps the whole vocabulary.
    constexpr size_t V = 262144u;
    std::mt19937 rng(11u);
    std::normal_distribution<double> normal(0.0, 2.5);
    FilteredDist d;
    for (size_t i = 0; i < V; ++i) {
        d.ids.push_back(static_cast<uint32_t>(i));
        d.probs.push_back(std::exp(normal(rng)) / static_cast<double>(V));
    }
    constexpr int kIters = 50;
    size_t sink = 0u;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) sink += d.draw(PositionNoise(3u, static_cast<uint32_t>(i)));
    const auto t1 = std::chrono::steady_clock::now();
    const double avg_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters;
    std::printf("  262k-token draw speed                 : %.3f ms/tok (%zu)\n", avg_ms, sink % 10u);
    CHECK(avg_ms < 5.0);
    return 0;
}

}  // namespace

int main() {
    std::printf("Running sampling & speculative verify CPU tests...\n");
    if (test_distribution_parity() != 0) return 1;
    if (test_speculative_sampling_exactness() != 0) return 1;
    if (test_262k_speed() != 0) return 1;
    if (test_min_p_candidates() != 0) return 1;
    if (test_position_noise() != 0) return 1;
    if (test_draw_exactness() != 0) return 1;
    if (test_pick_draft() != 0) return 1;
    if (test_verify_step_ends() != 0) return 1;
    if (test_coupled_speculation() != 0) return 1;
    if (test_262k_draw_speed() != 0) return 1;
    std::printf("test_sampling_speculative: ALL PASS\n");
    return 0;
}
