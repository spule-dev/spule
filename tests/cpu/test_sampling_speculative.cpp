// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#include "models/sampling_ops.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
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

}  // namespace

int main() {
    std::printf("Running sampling & speculative verify CPU tests...\n");
    if (test_distribution_parity() != 0) return 1;
    if (test_speculative_sampling_exactness() != 0) return 1;
    if (test_262k_speed() != 0) return 1;
    std::printf("test_sampling_speculative: ALL PASS\n");
    return 0;
}
