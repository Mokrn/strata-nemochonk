#include "engine.hpp"
#include "serve_mode.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {
std::vector<int32_t> parse_int_array(const std::string & json, const std::string & key, size_t start_pos) {
    std::vector<int32_t> out;
    size_t p = json.find("\"" + key + "\"", start_pos);
    if (p == std::string::npos) return out;
    p = json.find("[", p);
    size_t q = json.find("]", p);
    std::string sub = json.substr(p + 1, q - p - 1);
    std::stringstream ss(sub);
    int v;
    char ch;
    while (ss >> v) {
        out.push_back(v);
        ss >> ch;
    }
    return out;
}

std::vector<std::pair<int32_t, float>> parse_top16(const std::string & json, const std::string & key, size_t start_pos) {
    std::vector<std::pair<int32_t, float>> out;
    size_t p = json.find("\"" + key + "\"", start_pos);
    if (p == std::string::npos) return out;
    p = json.find("[[", p);
    size_t q = json.find("]]", p);
    std::string sub = json.substr(p + 2, q - p - 2);
    size_t cur = 0;
    while (cur < sub.size()) {
        size_t c = sub.find(",", cur);
        if (c == std::string::npos) break;
        int32_t id = std::atoi(sub.substr(cur, c - cur).c_str());
        size_t e = sub.find("],[", c + 1);
        float val = (float)std::atof(sub.substr(c + 1, (e == std::string::npos ? sub.size() : e) - c - 1).c_str());
        out.push_back({id, val});
        if (e == std::string::npos) break;
        cur = e + 3;
    }
    return out;
}

void verify_one(NemoEngine & eng, const std::string & json, const std::string & section) {
    size_t sec = json.find("\"" + section + "\":");
    if (sec == std::string::npos) { std::fprintf(stderr, "Missing section %s\n", section.c_str()); return; }
    auto ptoks = parse_int_array(json, "prompt_tokens", sec);
    auto gtoks = parse_int_array(json, "gen_tokens", sec);
    auto top16 = parse_top16(json, "top16_after_prompt", sec);

    eng.reset_state();
    int32_t pos = 0;
    int32_t next = 0;
    std::vector<float> logits(eng.hparams().n_vocab);
    for (size_t i = 0; i < ptoks.size(); ++i) {
        bool last = (i + 1 == ptoks.size());
        next = eng.step(ptoks[i], pos++, last ? logits.data() : nullptr);
    }

    double max_abs = 0.0, sum_sq_ref = 0.0, sum_sq_got = 0.0, dot = 0.0;
    std::fprintf(stderr, "\n=== Verify [%s] after prompt (len=%zu) ===\n", section.c_str(), ptoks.size());
    std::fprintf(stderr, "  Golden argmax=%d (logit=%.4f), Got argmax=%d (logit=%.4f)\n",
                 top16[0].first, top16[0].second, next, logits[next]);
    for (size_t i = 0; i < top16.size(); ++i) {
        int id = top16[i].first;
        float ref = top16[i].second;
        float got = logits[id];
        double diff = std::fabs((double)got - (double)ref);
        max_abs = std::max(max_abs, diff);
        dot += (double)ref * got;
        sum_sq_ref += (double)ref * ref;
        sum_sq_got += (double)got * got;
        if (i < 5) {
            std::fprintf(stderr, "    rank %zu: tok=%6d ref=%9.4f got=%9.4f diff=%8.4f\n", i, id, ref, got, diff);
        }
    }
    double cos = (sum_sq_ref > 0 && sum_sq_got > 0) ? dot / std::sqrt(sum_sq_ref * sum_sq_got) : 0.0;
    std::fprintf(stderr, "  Top-16 cosine=%.6f, max_abs_diff=%.4f\n", cos, max_abs);

    int matched = 0;
    int32_t cur = next;
    std::fprintf(stderr, "  Golden gen: ");
    for (size_t i = 0; i < gtoks.size(); ++i) std::fprintf(stderr, "%d ", gtoks[i]);
    std::fprintf(stderr, "\n  Got    gen: ");
    for (size_t i = 0; i < gtoks.size(); ++i) {
        if (cur == gtoks[i]) ++matched;
        std::fprintf(stderr, "%d ", cur);
        if (i + 1 < gtoks.size()) cur = eng.step(cur, pos++, nullptr);
    }
    std::fprintf(stderr, "\n  Greedy match: %d / %zu\n", matched, gtoks.size());
}

void verify_prefill_one(NemoEngine & eng, const std::string & json, const std::string & name) {
    size_t sec = json.find("\"" + name + "\":");
    if (sec == std::string::npos) return;
    auto ptoks = parse_int_array(json, "prompt_tokens", sec);
    auto gtoks = parse_int_array(json, "gen_tokens", sec);
    auto t16 = parse_top16(json, "top16_after_prompt", sec);

    eng.reset_state();
    std::vector<float> logits(eng.hparams().n_vocab, 0.0f);
    int32_t next_tok = eng.prefill(ptoks.data(), (int)ptoks.size(), 0, logits.data());

    double dot = 0.0, s_ref = 0.0, s_got = 0.0, max_abs = 0.0;
    for (auto & p : t16) {
        double rv = p.second;
        double gv = logits[p.first];
        dot += rv * gv; s_ref += rv * rv; s_got += gv * gv;
        max_abs = std::max(max_abs, std::fabs(rv - gv));
    }
    double cos_v = (s_ref > 0 && s_got > 0) ? dot / std::sqrt(s_ref * s_got) : 0.0;
    int got_max_idx = 0;
    for (int i = 1; i < (int)logits.size(); ++i) {
        if (logits[i] > logits[got_max_idx]) got_max_idx = i;
    }
    std::fprintf(stderr, "\n=== Verify PREFILL [%s] after prompt (len=%zu) ===\n", name.c_str(), ptoks.size());
    std::fprintf(stderr, "  Golden argmax=%d (logit=%.4f), Got argmax=%d (logit=%.4f), Top-16 cosine=%.6f, max_abs_diff=%.4f\n",
                 t16[0].first, t16[0].second, got_max_idx, logits[got_max_idx], cos_v, max_abs);

    int32_t cur = next_tok;
    int32_t pos = (int32_t)ptoks.size();
    int matched = 0;
    for (size_t i = 0; i < gtoks.size(); ++i) {
        if (cur == gtoks[i]) ++matched;
        if (i + 1 < gtoks.size()) cur = eng.step(cur, pos++, nullptr);
    }
    std::fprintf(stderr, "  Prefill+Decode greedy match: %d / %zu\n", matched, gtoks.size());
}
} // namespace

int main(int argc, char ** argv) {
    EngineConfig cfg;
    cfg.model_path = "/data/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-MXFP4-DenseQ4KM.gguf";
    std::string ref_path;
    int bench_tg = 0;
    int bench_mtp = 0;
    std::vector<int> bench_pps;
    std::vector<int> bench_ctxs;
    std::vector<int> bench_ctxs_real;
    std::string eval_in_path, eval_out_path;
    std::string eval_mixed_path;
    int eval_mixed_max = 256;
    bool serve_mode = false;
    int cache_slots = 8;
    size_t cache_ram_mb = 4096;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) cfg.model_path = argv[++i];
        else if (a == "--verify-ref" && i + 1 < argc) ref_path = argv[++i];
        else if (a == "--bench-tg" && i + 1 < argc) bench_tg = std::atoi(argv[++i]);
        else if (a == "--bench-mtp" && i + 1 < argc) bench_mtp = std::atoi(argv[++i]);
        else if (a == "--bench-pp" && i + 1 < argc) bench_pps.push_back(std::atoi(argv[++i]));
        else if (a == "--bench-ctx" && i + 1 < argc) bench_ctxs.push_back(std::atoi(argv[++i]));
        else if (a == "--bench-ctx-real" && i + 1 < argc) bench_ctxs_real.push_back(std::atoi(argv[++i]));
        else if (a == "--eval-jsonl" && i + 2 < argc) { eval_in_path = argv[++i]; eval_out_path = argv[++i]; }
        else if (a == "--eval-mixed" && i + 2 < argc) { eval_mixed_path = argv[++i]; eval_mixed_max = std::atoi(argv[++i]); }
        else if (a == "--serve") serve_mode = true;
        else if (a == "--cache-slots" && i + 1 < argc) cache_slots = std::atoi(argv[++i]);
        else if (a == "--cache-ram-mb" && i + 1 < argc) cache_ram_mb = (size_t)std::atoll(argv[++i]);
        else if (a == "--no-graph") cfg.use_graph = false;
        else if (a == "--fp32-ar") cfg.use_fp16_ar = false;
        else if (a == "--f32-router") cfg.f16_router = false;
        else if (a == "--no-lru") cfg.enable_lru = false;
        else if (a == "--no-indexer") cfg.use_indexer = false;
        else if (a == "--mtp" && i + 1 < argc) cfg.n_mtp_draft = std::atoi(argv[++i]);
        else if (a == "--max-ctx" && i + 1 < argc) cfg.max_ctx = std::atoi(argv[++i]);
        else if (a == "--vram-reserve-mib" && i + 1 < argc) cfg.vram_reserve_mib = std::atoi(argv[++i]);
    }

    std::fprintf(stderr, "strata-nemochonk M4: graph=%d fp16_ar=%d f16_router=%d lru=%d reserve=%d MiB\n",
                 cfg.use_graph, cfg.use_fp16_ar, cfg.f16_router, cfg.enable_lru, cfg.vram_reserve_mib);

    NemoEngine eng;
    if (!eng.load(cfg)) return 1;
    if (serve_mode) { run_serve_mode(eng, cache_slots, cache_ram_mb); return 0; }

    if (!ref_path.empty()) {
        std::ifstream ifs(ref_path);
        std::stringstream ss;
        ss << ifs.rdbuf();
        std::string json = ss.str();
        verify_one(eng, json, "math");
        verify_one(eng, json, "code");
        verify_prefill_one(eng, json, "math");
        verify_prefill_one(eng, json, "code");
    }


    if (cfg.n_mtp_draft > 0 && !ref_path.empty()) {
        std::ifstream ifs(ref_path);
        std::stringstream ss; ss << ifs.rdbuf();
        std::string json = ss.str();
        for (int pass = 0; pass < 2; ++pass)
        for (std::string sec_name : {"math", "code"}) {
            size_t sec = json.find("\"" + sec_name + "\":");
            auto ptoks = parse_int_array(json, "prompt_tokens", sec);
            auto gtoks = parse_int_array(json, "gen_tokens", sec);
            eng.reset_state();
            int32_t pos = 0, cur = 0;
            for (size_t i = 0; i < ptoks.size(); ++i) {
                cur = eng.step(ptoks[i], pos++, nullptr);
                if (i + 1 < ptoks.size()) {
                    eng.save_last_h_to_mtp();
                    eng.step_mtp_draft(ptoks[i + 1], (int32_t)i, false);
                }
            }
            eng.save_last_h_to_mtp();
            std::vector<int32_t> out;
            out.reserve(gtoks.size() + 4);
            out.push_back(cur);
            int rounds = 0, total_draft = 0, total_acc = 0;
            auto t0 = std::chrono::steady_clock::now();
            while (out.size() < gtoks.size()) {
                int nd = cfg.n_mtp_draft;
                int32_t inp[3] = {cur, 0, 0};
                int32_t dt = eng.step_mtp_draft(cur, pos, false);
                inp[1] = dt;
                if (nd == 2) inp[2] = eng.step_mtp_draft(dt, pos + 1, true);
                total_draft += nd;
                int32_t preds[3] = {0, 0, 0};
                eng.verify_batch(inp, pos, 1 + nd, preds);
                int n_acc = 0;
                out.push_back(preds[0]);
                if (preds[0] == inp[1]) {
                    n_acc = 1;
                    out.push_back(preds[1]);
                    if (nd == 2 && preds[1] == inp[2]) {
                        n_acc = 2;
                        out.push_back(preds[2]);
                    }
                }
                if (n_acc < nd) eng.rollback_gdp(n_acc);
                total_acc += n_acc;
                ++rounds;
                pos += (1 + n_acc);
                cur = preds[n_acc];
                eng.copy_trunk_h_to_mtp(n_acc);
            }
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            int matched = 0;
            for (size_t i = 0; i < gtoks.size(); ++i) if (out[i] == gtoks[i]) ++matched;
            double gen_n = (double)(out.size() - 1);
            std::printf("MTP-%d [p%d %s]: match=%d/%zu | rounds=%d | accept=%d/%d (%.1f%%) | mean_len=%.2f | %.2f ms (%.3f ms/tok, %.2f tok/s)\n",
                        cfg.n_mtp_draft, pass, sec_name.c_str(), matched, gtoks.size(),
                        rounds, total_acc, total_draft, 100.0 * total_acc / std::max(1, total_draft),
                        (double)(rounds + total_acc) / std::max(1, rounds),
                        ms, ms / gen_n, 1000.0 * gen_n / ms);
        }
    }

    if (cfg.n_mtp_draft > 0 && bench_mtp > 0) {
        std::string json;
        if (!ref_path.empty()) {
            std::ifstream ifs(ref_path);
            std::stringstream ss; ss << ifs.rdbuf();
            json = ss.str();
        }
        auto run_mtp_rollout = [&](const std::vector<int32_t> & ptoks, int target_gen,
                                   int & rounds, int & total_draft, int & total_acc, double & ms, int & gen_out) {
            eng.reset_state();
            int32_t pos = 0, cur = 0;
            for (size_t i = 0; i < ptoks.size(); ++i) {
                cur = eng.step(ptoks[i], pos++, nullptr);
                if (i + 1 < ptoks.size()) {
                    eng.save_last_h_to_mtp();
                    eng.step_mtp_draft(ptoks[i + 1], (int32_t)i, false);
                }
            }
            eng.save_last_h_to_mtp();
            eng.reset_stats();
            std::vector<int32_t> out;
            out.reserve(target_gen + 8);
            out.push_back(cur);
            rounds = 0; total_draft = 0; total_acc = 0;
            auto t0 = std::chrono::steady_clock::now();
            while ((int)out.size() - 1 < target_gen) {
                int nd = cfg.n_mtp_draft;
                int32_t inp[3] = {cur, 0, 0};
                int32_t dt = eng.step_mtp_draft(cur, pos, false);
                inp[1] = dt;
                if (nd == 2) inp[2] = eng.step_mtp_draft(dt, pos + 1, true);
                total_draft += nd;
                int32_t preds[3] = {0, 0, 0};
                eng.verify_batch(inp, pos, 1 + nd, preds);
                int n_acc = 0;
                out.push_back(preds[0]);
                if (preds[0] == inp[1]) {
                    n_acc = 1;
                    out.push_back(preds[1]);
                    if (nd == 2 && preds[1] == inp[2]) {
                        n_acc = 2;
                        out.push_back(preds[2]);
                    }
                }
                if (n_acc < nd) eng.rollback_gdp(n_acc);
                total_acc += n_acc;
                ++rounds;
                pos += (1 + n_acc);
                cur = preds[n_acc];
                eng.copy_trunk_h_to_mtp(n_acc);
            }
            ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            gen_out = (int)out.size() - 1;
        };
        for (std::string sec_name : {"math", "code"}) {
            std::vector<int32_t> ptoks = {1};
            if (!json.empty()) {
                size_t sec = json.find("\"" + sec_name + "\":");
                if (sec != std::string::npos) ptoks = parse_int_array(json, "prompt_tokens", sec);
            }
            int w_r, w_d, w_a, w_g; double w_ms;
            run_mtp_rollout(ptoks, 32, w_r, w_d, w_a, w_ms, w_g);
            int r, d, a, g_n; double ms;
            run_mtp_rollout(ptoks, bench_mtp, r, d, a, ms, g_n);
            int nd = cfg.n_mtp_draft;
            double total_req = (double)r * (nd * 20.0 + (1.0 + nd) * 28.0 * 20.0);
            double hit_pct = 100.0 * (1.0 - (double)eng.total_misses() / std::max(1.0, total_req));
            std::printf("BENCH MTP-%d [%s %d tok]: %.2f ms | %.3f ms/tok | %.2f tok/s | rounds=%d accept=%d/%d (%.1f%%) mean_len=%.2f | hit=%.2f%% misses=%lu swaps=%lu\n",
                        nd, sec_name.c_str(), g_n, ms, ms / g_n, 1000.0 * g_n / ms,
                        r, a, d, 100.0 * a / std::max(1, d), (double)(r + a) / std::max(1, r),
                        hit_pct, (unsigned long)eng.total_misses(), (unsigned long)eng.total_swaps());
        }
    }

    for (int pp_n : bench_pps) {
        if (pp_n <= 0) continue;
        std::vector<int32_t> ptoks(pp_n);
        for (int i = 0; i < pp_n; ++i) ptoks[i] = 100 + (i % 1000);
        // Warmup (64 tok)
        eng.reset_state();
        eng.prefill(ptoks.data(), std::min(64, pp_n), 0, nullptr);
        // Timed prefill
        eng.reset_state();
        auto t0 = std::chrono::steady_clock::now();
        int32_t last = eng.prefill(ptoks.data(), pp_n, 0, nullptr);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("BENCH pp%d: %.2f ms | %.3f ms/tok | %.2f tok/s | last_tok=%d\n",
                    pp_n, ms, ms / pp_n, 1000.0 * pp_n / ms, last);
    }

    for (int ctx_k : bench_ctxs) {
        if (ctx_k <= 0 || ctx_k + 160 >= cfg.max_ctx) {
            std::fprintf(stderr, "Skipping ctx=%d (max_ctx=%d)\n", ctx_k, cfg.max_ctx);
            continue;
        }
        eng.reset_state();
        eng.clear_kv_cache();
        int32_t tok = 1;
        int32_t pos = ctx_k;
        for (int i = 0; i < 32; ++i) tok = eng.step(tok, pos++);
        eng.reset_stats();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 128; ++i) tok = eng.step(tok, pos++);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        double total_req = 128.0 * 28.0 * 10.0 * 2.0;
        double hit_pct = 100.0 * (1.0 - (double)eng.total_misses() / total_req);
        std::printf("BENCH ctx%d tg128: %.2f ms | %.3f ms/tok | %.2f tok/s | hit=%.2f%% misses=%lu swaps=%lu\n",
                    ctx_k, ms, ms / 128.0, 128000.0 / ms,
                    hit_pct, (unsigned long)eng.total_misses(), (unsigned long)eng.total_swaps());
    }

    for (int ctx_k : bench_ctxs_real) {
        if (ctx_k <= 64 || ctx_k + 160 >= cfg.max_ctx) {
            std::fprintf(stderr, "Skipping ctx-real=%d (max_ctx=%d)\n", ctx_k, cfg.max_ctx);
            continue;
        }
        eng.fill_realistic_kv_cache(ctx_k);
        int32_t tok = 1;
        int32_t pos = ctx_k;
        for (int i = 0; i < 32; ++i) tok = eng.step(tok, pos++);
        eng.reset_stats();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 128; ++i) tok = eng.step(tok, pos++);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        double total_req = 128.0 * 28.0 * 10.0 * 2.0;
        double hit_pct = 100.0 * (1.0 - (double)eng.total_misses() / total_req);
        std::printf("BENCH ctx%d-real tg128: %.2f ms | %.3f ms/tok | %.2f tok/s | hit=%.2f%% misses=%lu swaps=%lu\n",
                    ctx_k, ms, ms / 128.0, 128000.0 / ms,
                    hit_pct, (unsigned long)eng.total_misses(), (unsigned long)eng.total_swaps());
    }

    if (bench_tg > 0) {
        eng.reset_state();
        int32_t tok = 1;
        int32_t pos = 0;
        // Warmup 32 steps (captures CUDA Graph + populates hot experts into VRAM)
        for (int i = 0; i < 32; ++i) {
            tok = eng.step(tok, pos++);
        }
        eng.reset_stats();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < bench_tg; ++i) {
            tok = eng.step(tok, pos++);
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        double total_req = (double)bench_tg * 28.0 * 10.0 * 2.0;
        double hit_pct = 100.0 * (1.0 - (double)eng.total_misses() / total_req);
        std::printf("BENCH tg%d: %.2f ms | %.3f ms/tok | %.2f tok/s | hit=%.2f%% misses=%lu swaps=%lu | last_tok=%d\n",
                    bench_tg, ms, ms / bench_tg, 1000.0 * bench_tg / ms,
                    hit_pct, (unsigned long)eng.total_misses(), (unsigned long)eng.total_swaps(), tok);
        // 2nd warm pass (after LRU settles on active working set)
        eng.reset_stats();
        auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < bench_tg; ++i) {
            tok = eng.step(tok, pos++);
        }
        double ms2 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        double hit2 = 100.0 * (1.0 - (double)eng.total_misses() / total_req);
        std::printf("BENCH tg%d (warm2): %.2f ms | %.3f ms/tok | %.2f tok/s | hit=%.2f%% misses=%lu swaps=%lu | last_tok=%d\n",
                    bench_tg, ms2, ms2 / bench_tg, 1000.0 * bench_tg / ms2,
                    hit2, (unsigned long)eng.total_misses(), (unsigned long)eng.total_swaps(), tok);
    }
    if (!eval_in_path.empty() && !eval_out_path.empty()) {
        std::ifstream ifs(eval_in_path);
        std::ofstream ofs(eval_out_path);
        if (!ifs || !ofs) {
            std::fprintf(stderr, "ERROR: cannot open eval-jsonl files %s / %s\n", eval_in_path.c_str(), eval_out_path.c_str());
            return 1;
        }
        auto parse_str_field = [](const std::string & line, const std::string & key) -> std::string {
            size_t p = line.find("\"" + key + "\":");
            if (p == std::string::npos) return "";
            p = line.find("\"", p + key.size() + 3);
            if (p == std::string::npos) return "";
            size_t q = line.find("\"", p + 1);
            if (q == std::string::npos) return "";
            return line.substr(p + 1, q - p - 1);
        };
        auto parse_int_field = [](const std::string & line, const std::string & key, int def_v) -> int {
            size_t p = line.find("\"" + key + "\":");
            if (p == std::string::npos) return def_v;
            p += key.size() + 3;
            while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
            return std::atoi(line.c_str() + p);
        };

        std::string line;
        while (std::getline(ifs, line)) {
            if (line.size() < 5) continue;
            std::string cid = parse_str_field(line, "id");
            int max_tok = parse_int_field(line, "max_tokens", 512);
            int eos_id  = parse_int_field(line, "eos", 2);
            auto ptoks = parse_int_array(line, "tokens", 0);
            if (ptoks.empty()) continue;

            eng.reset_state();
            std::vector<int32_t> gtoks;
            gtoks.reserve(max_tok + 4);
            double pf_ms = 0.0, gen_ms = 0.0;
            int rounds = 0, total_draft = 0, total_acc = 0;
            std::string stop_reason = "length";

            if (cfg.n_mtp_draft == 0) {
                auto t0 = std::chrono::steady_clock::now();
                int32_t cur = eng.prefill(ptoks.data(), (int)ptoks.size(), 0, nullptr);
                pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                int32_t pos = (int32_t)ptoks.size();
                auto tg0 = std::chrono::steady_clock::now();
                for (int i = 0; i < max_tok; ++i) {
                    gtoks.push_back(cur);
                    if (cur == eos_id) { stop_reason = "stop"; break; }
                    if (i + 1 < max_tok) cur = eng.step(cur, pos++, nullptr);
                }
                gen_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
            } else {
                // Prime both trunk and MTP layer (for short prompts <= 1024 tokens)
                auto t0 = std::chrono::steady_clock::now();
                int32_t pos = 0, cur = 0;
                for (size_t i = 0; i < ptoks.size(); ++i) {
                    cur = eng.step(ptoks[i], pos++, nullptr);
                    if (i + 1 < ptoks.size()) {
                        eng.save_last_h_to_mtp();
                        eng.step_mtp_draft(ptoks[i + 1], (int32_t)i, false);
                    }
                }
                eng.save_last_h_to_mtp();
                pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                auto tg0 = std::chrono::steady_clock::now();
                gtoks.push_back(cur);
                if (cur == eos_id) {
                    stop_reason = "stop";
                } else {
                    while ((int)gtoks.size() < max_tok) {
                        int32_t inp[2] = {cur, eng.step_mtp_draft(cur, pos, false)};
                        total_draft += 1;
                        int32_t preds[2] = {0, 0};
                        eng.verify_batch(inp, pos, 2, preds);
                        int n_acc = 0;
                        gtoks.push_back(preds[0]);
                        if (preds[0] == eos_id) { stop_reason = "stop"; break; }
                        if (preds[0] == inp[1] && (int)gtoks.size() < max_tok) {
                            n_acc = 1;
                            gtoks.push_back(preds[1]);
                            if (preds[1] == eos_id) { stop_reason = "stop"; break; }
                        }
                        if (n_acc == 0) eng.rollback_gdp(0);
                        total_acc += n_acc;
                        ++rounds;
                        pos += (1 + n_acc);
                        cur = preds[n_acc];
                        eng.copy_trunk_h_to_mtp(n_acc);
                    }
                }
                gen_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
            }

            double pf_tps = (pf_ms > 0.0) ? (1000.0 * ptoks.size() / pf_ms) : 0.0;
            double gen_tps = (gen_ms > 0.0 && gtoks.size() > 1) ? (1000.0 * (gtoks.size() - 1) / gen_ms) : 0.0;
            double acc_rate = (total_draft > 0) ? (100.0 * total_acc / total_draft) : 0.0;
            std::fprintf(stderr, "EVAL [%s] np=%zu pf=%.1fms (%.1f tok/s) ng=%zu gen=%.1fms (%.2f tok/s) acc=%.1f%% (%s)\n",
                         cid.c_str(), ptoks.size(), pf_ms, pf_tps, gtoks.size(), gen_ms, gen_tps, acc_rate, stop_reason.c_str());

            ofs << "{\"id\":\"" << cid << "\",\"n_prompt\":" << ptoks.size()
                << ",\"prefill_ms\":" << pf_ms << ",\"prefill_tps\":" << pf_tps
                << ",\"n_gen\":" << gtoks.size() << ",\"gen_ms\":" << gen_ms
                << ",\"gen_tps\":" << gen_tps << ",\"accept_rate\":" << acc_rate
                << ",\"stop_reason\":\"" << stop_reason << "\",\"gen_tokens\":[";
            for (size_t i = 0; i < gtoks.size(); ++i) {
                if (i) ofs << ",";
                ofs << gtoks[i];
            }
            ofs << "]}\n";
            ofs.flush();
        }
    }

    if (!eval_mixed_path.empty()) {
        std::ifstream ifs(eval_mixed_path, std::ios::binary);
        if (!ifs) { std::fprintf(stderr, "ERROR: cannot open %s\n", eval_mixed_path.c_str()); return 1; }
        int32_t hdr[4] = {0, 0, 0, 0};
        ifs.read(reinterpret_cast<char *>(hdr), sizeof(hdr));
        if (hdr[0] != 0x564D4958) { std::fprintf(stderr, "ERROR: bad VMIX magic\n"); return 1; }
        const int n_seq = hdr[1], n_img = hdr[2], n_embd = hdr[3];
        std::vector<int32_t> seq_ids(n_seq);
        std::vector<float> img_embds((size_t)n_img * n_embd);
        ifs.read(reinterpret_cast<char *>(seq_ids.data()), seq_ids.size() * sizeof(int32_t));
        ifs.read(reinterpret_cast<char *>(img_embds.data()), img_embds.size() * sizeof(float));

        eng.reset_state();
        auto t0 = std::chrono::steady_clock::now();
        int32_t cur = eng.prefill_mixed(seq_ids.data(), n_seq, img_embds.data(), n_img, 0, nullptr);
        double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        std::vector<int32_t> gtoks;
        int32_t pos = n_seq;
        auto tg0 = std::chrono::steady_clock::now();
        for (int i = 0; i < eval_mixed_max; ++i) {
            gtoks.push_back(cur);
            if (cur == 2) break;
            if (i + 1 < eval_mixed_max) cur = eng.step(cur, pos++, nullptr);
        }
        double gen_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
        double pf_tps = (pf_ms > 0) ? (1000.0 * n_seq / pf_ms) : 0.0;
        double gen_tps = (gen_ms > 0 && gtoks.size() > 1) ? (1000.0 * (gtoks.size() - 1) / gen_ms) : 0.0;
        std::fprintf(stderr, "MIXED: n_seq=%d (n_img=%d) pf=%.1fms (%.1f tok/s) ng=%zu gen=%.1fms (%.2f tok/s)\n",
                     n_seq, n_img, pf_ms, pf_tps, gtoks.size(), gen_ms, gen_tps);
        std::printf("[");
        for (size_t i = 0; i < gtoks.size(); ++i) {
            if (i) std::printf(",");
            std::printf("%d", gtoks[i]);
        }
        std::printf("]\n");
    }
    return 0;
}
