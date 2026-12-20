#pragma once
#include "engine.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <vector>

class PrefixCache {
public:
    static constexpr int32_t kCkptInterval = 4096;
    static constexpr size_t  kMaxLiveCkpts = 48;
    static constexpr size_t  kMaxParkedCkpts = 4;
    static constexpr size_t  kMinParkTokens = 2048;
    static constexpr int64_t kMinParkGain = 2048;
    static constexpr int32_t kSwitchGainTokens = 256;

    explicit PrefixCache(int max_slots = 8, size_t max_ram_mb = 4096)
        : max_slots_(std::max(0, max_slots)),
          max_ram_bytes_(max_ram_mb * 1024ULL * 1024ULL) {}

    struct ParkedSlot {
        int id = 0;
        uint64_t last_tick = 0;
        std::vector<uint64_t> keys;
        std::vector<NemoEngine::GdpSnapshot> ckpts;
        NemoEngine::KvSnapshot kv;

        size_t total_bytes() const {
            size_t b = keys.size() * sizeof(uint64_t) + kv.bytes();
            for (const auto & c : ckpts) b += c.bytes();
            return b;
        }
    };

    int32_t prepare(NemoEngine & eng, const std::vector<uint64_t> & req_keys, int & out_slot_id) {
        ++tick_;
        out_slot_id = 0;
        if (req_keys.size() <= 1) {
            maybe_park_live(eng);
            eng.reset_state();
            live_keys_.clear();
            live_ckpts_.clear();
            return 0;
        }
        const int32_t max_reuse = (int32_t)req_keys.size() - 1;

        // 1. Live prefix match
        const int32_t live_lcp = lcp_len(live_keys_, req_keys);
        int live_ci = find_best_ckpt(live_ckpts_, std::min(live_lcp, max_reuse));
        int32_t best_live_pos = (live_ci >= 0) ? live_ckpts_[live_ci].pos : 0;

        // 2. Parked LRU pool match
        int best_pi = -1;
        int best_pci = -1;
        int32_t best_park_pos = 0;
        for (int i = 0; i < (int)parked_.size(); ++i) {
            const int32_t plcp = lcp_len(parked_[i].keys, req_keys);
            int ci = find_best_ckpt(parked_[i].ckpts, std::min(plcp, max_reuse));
            if (ci >= 0 && parked_[i].ckpts[ci].pos > best_park_pos) {
                best_park_pos = parked_[i].ckpts[ci].pos;
                best_pi = i;
                best_pci = ci;
            }
        }

        // Case A: Parked slot beats live significantly -> park live, restore target
        if (best_pi >= 0 && best_park_pos > best_live_pos + kSwitchGainTokens) {
            ParkedSlot target = std::move(parked_[best_pi]);
            parked_.erase(parked_.begin() + best_pi);

            maybe_park_live(eng);

            eng.restore_kv_snapshot(target.kv);
            eng.restore_gdp_snapshot(target.ckpts[best_pci]);

            std::fprintf(stderr, "[cache] restored slot #%d (%d/%zu toks)\n",
                         target.id, best_park_pos, req_keys.size());
            std::fflush(stderr);

            live_keys_ = std::move(target.keys);
            live_ckpts_ = std::move(target.ckpts);
            truncate_live(best_park_pos);
            out_slot_id = target.id;
            ++hits_;
            ++parked_hits_;
            reused_tokens_ += (uint64_t)best_park_pos;
            return best_park_pos;
        }

        // Case B: Live hit (zero KV copy!) — park live first if discarding >= kMinParkGain tokens!
        if (best_live_pos > 0) {
            const int64_t discarded = (int64_t)live_keys_.size() - (int64_t)best_live_pos;
            if (discarded >= kMinParkGain && live_keys_.size() >= kMinParkTokens && !live_ckpts_.empty()) {
                park_live_copy(eng);
            }
            eng.restore_gdp_snapshot(live_ckpts_[live_ci]);
            truncate_live(best_live_pos);
            out_slot_id = 0;
            ++hits_;
            reused_tokens_ += (uint64_t)best_live_pos;
            return best_live_pos;
        }

        // Case C: Miss -> park live if large enough, reset state
        maybe_park_live(eng);
        eng.reset_state();
        live_keys_.clear();
        live_ckpts_.clear();
        ++misses_;
        return 0;
    }

    void record_prefill_chunk(
            NemoEngine & eng,
            const uint64_t * chunk_keys,
            int B,
            int32_t abs_pos,
            bool force_ckpt) {
        if (B > 0 && chunk_keys) {
            live_keys_.insert(live_keys_.end(), chunk_keys, chunk_keys + B);
        }
        bool need_ckpt = force_ckpt;
        if (!need_ckpt) {
            int32_t last_pos = live_ckpts_.empty() ? 0 : live_ckpts_.back().pos;
            if (abs_pos - last_pos >= kCkptInterval) need_ckpt = true;
        }
        if (need_ckpt && abs_pos > 0) {
            capture_live_ckpt(eng, abs_pos);
        }
    }

    // IMPORTANT: forwarded_toks must ONLY include tokens actually fed through eng.step()!
    void record_decoded_tokens(
            NemoEngine & eng,
            const std::vector<int32_t> & forwarded_toks,
            int32_t abs_pos) {
        if (forwarded_toks.empty()) return;
        for (int32_t t : forwarded_toks) {
            live_keys_.push_back((uint64_t)(uint32_t)t);
        }
        if (abs_pos > 0) {
            capture_live_ckpt(eng, abs_pos);
        }
    }

    void clear() {
        live_keys_.clear();
        live_ckpts_.clear();
        parked_.clear();
    }

    std::string stats_json() const {
        size_t parked_b = 0;
        for (const auto & s : parked_) parked_b += s.total_bytes();
        size_t live_b = live_keys_.size() * sizeof(uint64_t);
        for (const auto & c : live_ckpts_) live_b += c.bytes();
        std::ostringstream oss;
        oss << "{\"live_tokens\":" << live_keys_.size()
            << ",\"live_ckpts\":" << live_ckpts_.size()
            << ",\"live_mb\":" << (double)live_b / (1024.0 * 1024.0)
            << ",\"parked_slots\":" << parked_.size()
            << ",\"max_slots\":" << max_slots_
            << ",\"parked_mb\":" << (double)parked_b / (1024.0 * 1024.0)
            << ",\"max_ram_mb\":" << (double)max_ram_bytes_ / (1024.0 * 1024.0)
            << ",\"hits\":" << hits_
            << ",\"parked_hits\":" << parked_hits_
            << ",\"misses\":" << misses_
            << ",\"reused_tokens\":" << reused_tokens_
            << "}";
        return oss.str();
    }

private:
    static int32_t lcp_len(const std::vector<uint64_t> & a, const std::vector<uint64_t> & b) {
        size_t n = std::min(a.size(), b.size());
        size_t i = 0;
        while (i < n && a[i] == b[i]) ++i;
        return (int32_t)i;
    }

    static int find_best_ckpt(const std::vector<NemoEngine::GdpSnapshot> & ckpts, int32_t limit) {
        int best = -1;
        for (int i = 0; i < (int)ckpts.size(); ++i) {
            if (ckpts[i].pos <= limit) best = i;
        }
        return best;
    }

    void truncate_live(int32_t pos) {
        if ((size_t)pos < live_keys_.size()) live_keys_.resize((size_t)pos);
        while (!live_ckpts_.empty() && live_ckpts_.back().pos > pos) {
            live_ckpts_.pop_back();
        }
    }

    // Smart thinning: preserve earliest checkpoints (system prompt boundaries) and last 4 turns
    void capture_live_ckpt(NemoEngine & eng, int32_t pos) {
        if (!live_ckpts_.empty() && live_ckpts_.back().pos == pos) return;
        NemoEngine::GdpSnapshot snap;
        eng.capture_gdp_snapshot(pos, snap);
        live_ckpts_.push_back(std::move(snap));
        if (live_ckpts_.size() > kMaxLiveCkpts && live_ckpts_.size() > 6) {
            size_t best_i = 1;
            int32_t best_span = live_ckpts_[2].pos - live_ckpts_[0].pos;
            const size_t hi = live_ckpts_.size() - 5;
            for (size_t i = 2; i <= hi; ++i) {
                int32_t span = live_ckpts_[i + 1].pos - live_ckpts_[i - 1].pos;
                if (span < best_span) {
                    best_span = span;
                    best_i = i;
                }
            }
            live_ckpts_.erase(live_ckpts_.begin() + best_i);
        }
    }

    size_t parked_bytes() const {
        size_t b = 0;
        for (const auto & s : parked_) b += s.total_bytes();
        return b;
    }

    void insert_parked_slot(ParkedSlot && slot) {
        // Deduplicate: skip if an existing slot covers slot; erase any shorter slot covered by slot
        for (auto it = parked_.begin(); it != parked_.end(); ) {
            const int32_t lcp = lcp_len(it->keys, slot.keys);
            if (lcp == (int32_t)slot.keys.size()) {
                // Existing slot already strictly covers this prefix -> skip redundant copy
                return;
            }
            if (lcp == (int32_t)it->keys.size()) {
                it = parked_.erase(it);
                continue;
            }
            ++it;
        }

        const size_t new_b = slot.total_bytes();
        if (new_b > max_ram_bytes_) {
            return;
        }
        while (!parked_.empty() &&
               ((int)parked_.size() >= max_slots_ || parked_bytes() + new_b > max_ram_bytes_)) {
            auto oldest = std::min_element(
                parked_.begin(), parked_.end(),
                [](const auto & a, const auto & b) { return a.last_tick < b.last_tick; });
            parked_.erase(oldest);
        }
        const int id = slot.id;
        const int32_t n_pos = slot.ckpts.back().pos;
        const double mb = (double)new_b / (1024.0 * 1024.0);
        parked_.push_back(std::move(slot));
        std::fprintf(stderr, "[cache] parked slot #%d (%d toks, %.1f MiB, total_parked=%zu)\n",
                     id, n_pos, mb, parked_.size());
        std::fflush(stderr);
    }

    void park_live_copy(NemoEngine & eng) {
        if (max_slots_ <= 0 || max_ram_bytes_ == 0) return;
        if (live_keys_.size() < kMinParkTokens || live_ckpts_.empty()) return;

        ParkedSlot slot;
        slot.id = next_slot_id_++;
        slot.last_tick = tick_;
        slot.keys = live_keys_;
        const size_t n_copy = std::min(live_ckpts_.size(), kMaxParkedCkpts);
        slot.ckpts.assign(live_ckpts_.end() - n_copy, live_ckpts_.end());
        eng.capture_kv_snapshot(slot.ckpts.back().pos, slot.kv);
        insert_parked_slot(std::move(slot));
    }

    void maybe_park_live(NemoEngine & eng) {
        if (max_slots_ <= 0 || max_ram_bytes_ == 0) return;
        if (live_keys_.size() < kMinParkTokens || live_ckpts_.empty()) return;

        ParkedSlot slot;
        slot.id = next_slot_id_++;
        slot.last_tick = tick_;
        slot.keys = std::move(live_keys_);
        if (live_ckpts_.size() > kMaxParkedCkpts) {
            slot.ckpts.assign(
                std::make_move_iterator(live_ckpts_.end() - kMaxParkedCkpts),
                std::make_move_iterator(live_ckpts_.end()));
        } else {
            slot.ckpts = std::move(live_ckpts_);
        }
        live_keys_.clear();
        live_ckpts_.clear();
        eng.capture_kv_snapshot(slot.ckpts.back().pos, slot.kv);
        insert_parked_slot(std::move(slot));
    }

    int max_slots_ = 8;
    size_t max_ram_bytes_ = 4096ULL * 1024ULL * 1024ULL;
    uint64_t tick_ = 0;
    int next_slot_id_ = 1;
    std::vector<uint64_t> live_keys_;
    std::vector<NemoEngine::GdpSnapshot> live_ckpts_;
    std::vector<ParkedSlot> parked_;

    uint64_t hits_ = 0;
    uint64_t parked_hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t reused_tokens_ = 0;
};
