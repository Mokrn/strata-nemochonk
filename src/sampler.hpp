#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <utility>
#include <vector>

struct SamplingParams {
    float temperature = 0.0f;
    float top_p = 1.0f;
    int32_t top_k = 0;
    float min_p = 0.0f;
    float repeat_penalty = 1.0f;
    int32_t repeat_last_n = 64;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    uint64_t seed = 0;

    bool is_greedy() const {
        return temperature <= 0.0f
            && repeat_penalty == 1.0f
            && presence_penalty == 0.0f
            && frequency_penalty == 0.0f;
    }
};

inline int32_t sample_logits(
        float * logits,
        int V,
        const SamplingParams & p,
        const std::vector<int32_t> & recent_toks,
        std::mt19937_64 & rng) {
    // 1. Apply repetition / presence / frequency penalties over recent window
    const bool has_pen = (p.repeat_penalty != 1.0f || p.presence_penalty != 0.0f || p.frequency_penalty != 0.0f);
    if (has_pen && !recent_toks.empty() && p.repeat_last_n > 0) {
        int win = std::min((int)recent_toks.size(), (int)p.repeat_last_n);
        int start = (int)recent_toks.size() - win;
        // Deduplicate counts with a small flat vector (win is typically <= 256)
        std::vector<std::pair<int32_t, int32_t>> counts;
        counts.reserve(win);
        for (int i = start; i < (int)recent_toks.size(); ++i) {
            int32_t t = recent_toks[i];
            if (t < 0 || t >= V) continue;
            bool found = false;
            for (auto & kv : counts) {
                if (kv.first == t) { ++kv.second; found = true; break; }
            }
            if (!found) counts.emplace_back(t, 1);
        }
        for (const auto & kv : counts) {
            float & l = logits[kv.first];
            if (p.repeat_penalty != 1.0f) {
                l = (l <= 0.0f) ? (l * p.repeat_penalty) : (l / p.repeat_penalty);
            }
            l -= p.presence_penalty;
            l -= p.frequency_penalty * (float)kv.second;
        }
    }

    // 2. Fast argmax if temperature <= 0
    if (p.temperature <= 0.0f) {
        int32_t best_i = 0;
        float best_v = logits[0];
        for (int i = 1; i < V; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best_i = i; }
        }
        return best_i;
    }

    // 3. Find max logit and prune tail (< max_logit - 20.0f)
    float max_l = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < V; ++i) {
        if (logits[i] > max_l) max_l = logits[i];
    }
    const float prune = max_l - 20.0f;
    static thread_local std::vector<std::pair<float, int32_t>> cands;
    cands.clear();
    if (cands.capacity() < 1024) cands.reserve(1024);
    for (int i = 0; i < V; ++i) {
        float lv = logits[i];
        if (lv >= prune) cands.emplace_back(lv, i);
    }
    if (cands.empty()) return 0;

    // 4. Optional top_k truncation
    if (p.top_k > 0 && (int)cands.size() > p.top_k) {
        std::nth_element(
            cands.begin(), cands.begin() + p.top_k, cands.end(),
            [](const auto & a, const auto & b) { return a.first > b.first; });
        cands.resize((size_t)p.top_k);
    }

    // 5. Sort descending and compute softmax weights
    std::sort(cands.begin(), cands.end(),
              [](const auto & a, const auto & b) { return a.first > b.first; });
    const float inv_t = 1.0f / p.temperature;
    const float top_l = cands[0].first;
    std::vector<float> probs(cands.size());
    double sum_p = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        float w = std::exp((cands[i].first - top_l) * inv_t);
        probs[i] = w;
        sum_p += (double)w;
    }
    if (sum_p <= 0.0) return cands[0].second;

    // 6. Apply min_p & top_p cutoffs (always keep at least 1)
    size_t keep = cands.size();
    if (p.min_p > 0.0f) {
        const float thresh = probs[0] * p.min_p;
        size_t k = 1;
        while (k < keep && probs[k] >= thresh) ++k;
        keep = k;
    }
    double kept_sum = 0.0;
    if (p.top_p < 1.0f && p.top_p > 0.0f) {
        double target = (double)p.top_p * sum_p;
        size_t k = 0;
        while (k < keep) {
            kept_sum += (double)probs[k];
            ++k;
            if (kept_sum >= target) break;
        }
        keep = std::max<size_t>(1, k);
    } else {
        for (size_t i = 0; i < keep; ++i) kept_sum += (double)probs[i];
    }

    // 7. Sample uniformly from [0, kept_sum)
    std::uniform_real_distribution<double> dist(0.0, kept_sum);
    double r = dist(rng);
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += (double)probs[i];
        if (r <= acc) return cands[i].second;
    }
    return cands[keep - 1].second;
}
