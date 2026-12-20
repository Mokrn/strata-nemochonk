#pragma once
#include "engine.hpp"
#include "prefix_cache.hpp"
#include "sampler.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <mutex>
#include <queue>
#include <random>
#include <string>
#include <thread>
#include <vector>

#pragma pack(push, 1)
struct SncReqHeader {
    uint32_t magic;            // 0x534E4352 "SNCR"
    uint32_t max_new;
    uint32_t n_seq;
    uint32_t n_img;
    uint32_t n_eos;
    float temperature;
    float top_p;
    float min_p;
    float repeat_penalty;
    float presence_penalty;
    float frequency_penalty;
    int32_t top_k;
    int32_t repeat_last_n;
    uint64_t seed;
};
#pragma pack(pop)

static inline void run_serve_mode(NemoEngine & eng, int cache_slots, size_t cache_ram_mb) {
    const auto & hp = eng.hparams();
    const int V = hp.n_vocab;
    const int E = hp.n_embd;

    float * h_logits = nullptr;
    if (cudaHostAlloc(&h_logits, (size_t)V * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
        std::fprintf(stderr, "ERROR: cudaHostAlloc h_logits failed\n");
        std::exit(1);
    }

    // Warm up decode CUDA Graph once so first user request pays zero capture overhead
    {
        eng.reset_state();
        int32_t dummy[1] = {1};
        eng.prefill(dummy, 1, 0, nullptr);
        eng.step(1, 1, h_logits);
        eng.reset_state();
    }

    PrefixCache cache(cache_slots, cache_ram_mb);
    std::atomic<bool> cancel_req{false};

    std::mutex q_mu;
    std::condition_variable q_cv;
    std::queue<std::string> cmd_q;
    std::thread reader([&]() {
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line == "STOP") {
                cancel_req.store(true, std::memory_order_release);
                continue;
            }
            {
                std::lock_guard<std::mutex> lk(q_mu);
                cmd_q.push(std::move(line));
            }
            q_cv.notify_one();
        }
        cancel_req.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(q_mu);
            cmd_q.push("QUIT");
        }
        q_cv.notify_one();
    });

    std::printf("READY ctx=%d vocab=%d vram_slots=%d cold_slots=%d mtp=%d\n",
                eng.max_ctx(), V, eng.n_vram_slots(), eng.n_cold_slots(), eng.has_mtp() ? 1 : 0);
    std::fflush(stdout);

    auto pop_cmd = [&]() -> std::string {
        std::unique_lock<std::mutex> lk(q_mu);
        q_cv.wait(lk, [&]() { return !cmd_q.empty(); });
        std::string c = std::move(cmd_q.front());
        cmd_q.pop();
        return c;
    };

    while (true) {
        std::string cmd = pop_cmd();
        if (cmd == "QUIT") {
            break;
        } else if (cmd == "RESET") {
            cache.clear();
            eng.reset_state();
            std::printf("OK\n");
            std::fflush(stdout);
        } else if (cmd == "STATS") {
            std::printf("STATS %s\n", cache.stats_json().c_str());
            std::fflush(stdout);
        } else if (cmd.rfind("GEN ", 0) == 0) {
            std::string path = cmd.substr(4);
            std::ifstream ifs(path, std::ios::binary);
            if (!ifs) {
                std::printf("ERR cannot open request file %s\n", path.c_str());
                std::fflush(stdout);
                continue;
            }
            SncReqHeader hdr{};
            ifs.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
            if (!ifs || hdr.magic != 0x534E4352U) {
                std::printf("ERR bad request header\n");
                std::fflush(stdout);
                continue;
            }
            std::vector<int32_t> eos_ids(hdr.n_eos);
            std::vector<int32_t> seq_ids(hdr.n_seq);
            std::vector<uint64_t> cache_keys(hdr.n_seq);
            std::vector<float> img_embds((size_t)hdr.n_img * (size_t)E);
            if (hdr.n_eos) ifs.read(reinterpret_cast<char *>(eos_ids.data()), eos_ids.size() * sizeof(int32_t));
            if (hdr.n_seq) {
                ifs.read(reinterpret_cast<char *>(seq_ids.data()), seq_ids.size() * sizeof(int32_t));
                ifs.read(reinterpret_cast<char *>(cache_keys.data()), cache_keys.size() * sizeof(uint64_t));
            }
            if (hdr.n_img) {
                ifs.read(reinterpret_cast<char *>(img_embds.data()), img_embds.size() * sizeof(float));
            }
            ifs.close();

            if (hdr.n_seq == 0 || (int)hdr.n_seq >= eng.max_ctx()) {
                std::printf("ERR invalid prompt length %u (max_ctx=%d)\n", hdr.n_seq, eng.max_ctx());
                std::fflush(stdout);
                continue;
            }

            SamplingParams sp;
            sp.temperature = hdr.temperature;
            sp.top_p = hdr.top_p;
            sp.min_p = hdr.min_p;
            sp.repeat_penalty = hdr.repeat_penalty;
            sp.presence_penalty = hdr.presence_penalty;
            sp.frequency_penalty = hdr.frequency_penalty;
            sp.top_k = hdr.top_k;
            sp.repeat_last_n = hdr.repeat_last_n;
            sp.seed = hdr.seed;
            const bool want_logits = !sp.is_greedy();
            std::mt19937_64 rng(sp.seed != 0 ? sp.seed : std::random_device{}());

            cancel_req.store(false, std::memory_order_release);
            eng.reset_stats();

            auto t_pf0 = std::chrono::steady_clock::now();
            int slot_id = 0;
            int32_t matched = cache.prepare(eng, cache_keys, slot_id);
            std::printf("RESUME %d %u %d\n", matched, hdr.n_seq, slot_id);
            std::fflush(stdout);

            const int32_t rem = (int32_t)hdr.n_seq - matched;
            int32_t prev_done = 0;
            bool cancelled = false;
            int32_t cur_tok = eng.prefill_mixed_cb(
                seq_ids.data() + matched,
                rem,
                hdr.n_img ? img_embds.data() : nullptr,
                (int)hdr.n_img,
                matched,
                want_logits ? h_logits : nullptr,
                [&](int32_t done_rel, int32_t abs_pos) {
                    int32_t chunk_len = done_rel - prev_done;
                    bool is_last = (done_rel >= rem);
                    cache.record_prefill_chunk(
                        eng, cache_keys.data() + matched + prev_done, chunk_len, abs_pos, is_last);
                    prev_done = done_rel;
                    double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_pf0).count();
                    std::printf("PP %d %u %.1f\n", matched + done_rel, hdr.n_seq, ms);
                    std::fflush(stdout);
                },
                &cancel_req,
                &cancelled);
            double pf_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_pf0).count();

            if (cancelled) {
                std::printf("DONE 0 %.1f 0.0 stopped %d %llu %llu\n",
                            pf_ms, matched,
                            (unsigned long long)eng.total_misses(),
                            (unsigned long long)eng.total_swaps());
                std::fflush(stdout);
                continue;
            }

            std::vector<int32_t> recent_toks;
            if (sp.repeat_last_n > 0) {
                int w = std::min((int)hdr.n_seq, (int)sp.repeat_last_n);
                recent_toks.reserve(w + hdr.max_new);
                for (int i = (int)hdr.n_seq - w; i < (int)hdr.n_seq; ++i) {
                    if (seq_ids[i] >= 0) recent_toks.push_back(seq_ids[i]);
                }
            }
            if (want_logits) {
                cur_tok = sample_logits(h_logits, V, sp, recent_toks, rng);
            }

            auto is_eos = [&](int32_t t) {
                for (int32_t e : eos_ids) if (t == e) return true;
                return false;
            };

            std::vector<int32_t> forwarded_toks;
            forwarded_toks.reserve(hdr.max_new);
            int32_t pos = (int32_t)hdr.n_seq;
            int32_t n_gen = 0;
            const char * reason = "length";
            auto t_dg0 = std::chrono::steady_clock::now();

            for (uint32_t g = 0; g < hdr.max_new; ++g) {
                std::printf("T %d\n", cur_tok);
                std::fflush(stdout);
                ++n_gen;
                if (is_eos(cur_tok)) { reason = "eos"; break; }
                if (g + 1 >= hdr.max_new) { reason = "length"; break; }
                if (pos >= eng.max_ctx() - 1) { reason = "length"; break; }
                if (cancel_req.load(std::memory_order_acquire)) { reason = "stopped"; break; }

                int32_t next_t = eng.step(cur_tok, pos, want_logits ? h_logits : nullptr);
                forwarded_toks.push_back(cur_tok);
                if (sp.repeat_last_n > 0) recent_toks.push_back(cur_tok);
                ++pos;
                if (want_logits) {
                    cur_tok = sample_logits(h_logits, V, sp, recent_toks, rng);
                } else {
                    cur_tok = next_t;
                }
            }
            double dec_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_dg0).count();

            // Record ONLY actually-forwarded tokens into prefix cache + checkpoint
            cache.record_decoded_tokens(eng, forwarded_toks, pos);

            std::printf("DONE %d %.1f %.1f %s %d %llu %llu\n",
                        n_gen, pf_ms, dec_ms, reason, matched,
                        (unsigned long long)eng.total_misses(),
                        (unsigned long long)eng.total_swaps());
            std::fflush(stdout);
        } else {
            std::printf("ERR unknown command\n");
            std::fflush(stdout);
        }
    }

    cudaFreeHost(h_logits);
    if (reader.joinable()) reader.detach();
}
