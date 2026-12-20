#pragma once
#include "gguf.hpp"
#include "tp_nvlink.cuh"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <functional>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

struct LayerWeightsDev {
    bool is_mqa = false;
    bool has_dense_ffn = false;
    bool has_moe_ffn = false;
    int moe_idx = -1;

    float * hc_attn_read = nullptr;
    float * hc_attn_write = nullptr;
    half  * hc_attn_mix = nullptr;
    float * hc_ffn_read = nullptr;
    float * hc_ffn_write = nullptr;
    half  * hc_ffn_mix = nullptr;
    float * hc_moe_read = nullptr;
    float * attn_norm = nullptr;
    float * ffn_norm = nullptr;
    float * ffn_pre_exp_norm = nullptr;

    // Packed Q4_K co-input projections sharing xq
    void  * w_packed_q4k = nullptr;
    int     packed_rows = 0;
    int     off_q = 0, off_k = 0, off_v = 0, off_g = 0, off_alpha = 0, off_beta = 0, off_idx_k = -1;
    void  * idx_wq = nullptr;       // Q4_K [3072, 512]
    float * idx_proj = nullptr;     // F32  [3072, 4]
    float * idx_k_norm_w = nullptr; // F32  [128]
    float * idx_k_norm_b = nullptr; // F32  [128]
    float * idx_q_norm_w = nullptr; // F32  [3072]
    float * idx_q_norm_b = nullptr; // F32  [3072]
    bool    wv_packed = false;
    void  * wv_extra = nullptr;
    uint32_t wv_type = GGML_T_Q4_K;

    void  * wo = nullptr;

    float * ssm_a = nullptr;
    float * ssm_dt_b = nullptr;
    float * ssm_norm = nullptr;
    float * conv_w = nullptr;

    void  * ffn_up = nullptr;
    void  * ffn_down = nullptr;

    void  * ffn_gate_inp = nullptr; // F16 (or F32 if --f32-router)
    float * ffn_exp_probs_b = nullptr;
    void  * ffn_latent_down = nullptr;
    void  * ffn_latent_up_half = nullptr; // TP=2 col-split: [768 -> 1536]
    float * ffn_routed_norm = nullptr;
    void  * ffn_up_shexp = nullptr;
    void  * ffn_down_shexp = nullptr;
    uint32_t shexp_down_type = GGML_T_Q6_K;
};

struct MtpWeightsDev {
    bool loaded = false;
    float * enorm = nullptr;
    float * hnorm = nullptr;
    float * shared_head_norm = nullptr;
    void  * eh_proj_half = nullptr; // Q4_K [3072, 3072] (col-split: rank0=e_norm, rank1=h_norm)
    float * attn_norm = nullptr;
    void  * w_packed_q4k = nullptr; // q_half(2048) + k(256)
    int     packed_rows = 0;
    int     off_q = 0, off_k = 0;
    void  * wv = nullptr;           // Q6_K [3072, 256]
    void  * wo = nullptr;           // Q4_K [2048, 3072]
    float * ffn_norm = nullptr;
    float * ffn_pre_exp_norm = nullptr;
    void  * ffn_gate_inp = nullptr; // F16 [3072, 512]
    float * ffn_exp_probs_b = nullptr;
    void  * ffn_latent_down = nullptr;
    void  * ffn_latent_up_half = nullptr;
    float * ffn_routed_norm = nullptr;
    void  * ffn_up_shexp = nullptr;
    void  * ffn_down_shexp = nullptr;
    uint32_t shexp_down_type = GGML_T_Q6_K;
    int moe_idx = 28;
};

struct GpuState {
    int rank = 0;
    int device = 0;
    cudaStream_t stream = nullptr;

    void * tok_embd_host = nullptr; // pinned Zero-Copy host RAM
    void * tok_embd_dev  = nullptr;
    void * output_w = nullptr;
    float * output_norm = nullptr;
    float * hc_head_read = nullptr;

    std::vector<LayerWeightsDev> layers;
    MtpWeightsDev mtp;

    uint8_t * exp_vram_pool = nullptr;
    uint8_t * exp_cold_host = nullptr;
    uint8_t * exp_cold_dev  = nullptr;
    uint8_t * tmp_swap_host = nullptr;
    int32_t * d_slot_map    = nullptr;
    std::vector<int32_t> h_slot_map;
    std::vector<int32_t> vram_owner;       // key at each vram slot
    std::vector<uint32_t> slot_last_hit;   // tick when slot was last hit or promoted
    size_t slot_stride = 0;
    int n_vram_slots = 0;
    int n_cold_slots = 0;
    int n_cold_cap   = 0;

    int32_t * d_miss_log = nullptr;
    int32_t * d_miss_cnt = nullptr;
    int32_t * d_used_exps = nullptr; // [3 * 29 * 10] on GPU 0
    static constexpr int kMissCap = 256;

    std::vector<float *> conv_state;
    std::vector<float *> ssm_state;
    static constexpr int kHotKvLocal = 16384; // 32,768 total recent tokens in VRAM ring
    static constexpr int kIdxPfSub = 64;
    static constexpr int kIdxPfSplits = 2;
    // Interleaved contiguous KvEntryQ8 (576 B) DDR4 Zero-Copy 1M MQA KV backing store
    std::vector<void *> kv_ddr;
    std::vector<void *> kv_ddr_host;
    // Hot VRAM ring for recent 32K MQA KV (power-of-2 mask kHotKvLocal - 1)
    std::vector<int8_t *> k_qs_hot;
    std::vector<half *>   k_sc_hot;
    std::vector<int8_t *> v_qs_hot;
    std::vector<half *>   v_sc_hot;
    // VRAM Indexer K-Cache (Q8_0: 128 int8 + 4 half scales per local position)
    std::vector<int8_t *> idx_k_qs;
    std::vector<half *>   idx_k_sc;
    // Lightning Indexer Decode & Prefill scratch
    void     * d_idx_qx_q8 = nullptr;
    float    * d_idx_q = nullptr;
    float    * d_idx_w = nullptr;
    uint16_t * d_idx_scores = nullptr;
    uint32_t * d_idx_hist = nullptr;
    uint32_t * peer_idx_hist = nullptr;
    uint32_t * d_idx_hist2 = nullptr;
    uint32_t * peer_idx_hist2 = nullptr;
    int32_t  * d_idx_cut = nullptr;
    int32_t  * d_idx_sel = nullptr;
    uint32_t * d_pf_idx_hist = nullptr;
    uint32_t * peer_pf_idx_hist = nullptr;
    uint32_t * d_pf_idx_hist2 = nullptr;
    uint32_t * peer_pf_idx_hist2 = nullptr;
    int32_t  * d_pf_idx_cut = nullptr;
    int32_t  * d_pf_idx_sel = nullptr;
    int32_t  * d_pf_idx_sel_cnt = nullptr;
    float    * d_pf_sp_part_m = nullptr;
    float    * d_pf_sp_part_l = nullptr;
    float    * d_pf_sp_part_o = nullptr;
    std::vector<float *> conv_snap; // [2 * ch_local * 3] per GDP layer
    std::vector<float *> ssm_snap;  // [2 * 12 * 64 * 128] per GDP layer
    int8_t * k_qs_mtp = nullptr;
    half   * k_sc_mtp = nullptr;
    int8_t * v_qs_mtp = nullptr;
    half   * v_sc_mtp = nullptr;

    float * d_streams = nullptr;
    float * d_x_f32 = nullptr;
    void  * d_x_q8 = nullptr;
    float * d_shortcut_f32 = nullptr;
    void  * d_shortcut_q8 = nullptr;
    float * d_qkv_packed = nullptr; // [9264] max (GDP 1536+4608+2304+768+12+36)
    float * d_v_extra = nullptr;    // [2304] if wv is Q6_K
    float * d_mqa_part_m = nullptr;
    float * d_mqa_part_l = nullptr;
    float * d_mqa_part_o = nullptr;
    float * d_mqa_q_all = nullptr;     // [16 * 256]
    float * peer_mqa_q_all = nullptr;
    float * d_mqa_mlo_loc = nullptr;   // [8 * 258]
    float * d_mqa_mlo_rem = nullptr;   // [8 * 258]
    float * peer_mqa_mlo_rem = nullptr;
    void  * d_attn_q8 = nullptr;
    float * d_proj = nullptr;
    float * d_ffn_mid = nullptr;
    void  * d_ffn_q8 = nullptr;
    float * d_router_logits = nullptr;
    int32_t * d_topk_ids = nullptr;
    float * d_topk_w = nullptr;
    float * d_latent = nullptr;
    void  * d_latent_q8 = nullptr;
    void  * d_exp_act_q8 = nullptr;
    float * d_shared_out = nullptr;
    float * d_logits = nullptr;
    float * d_arg_part_val = nullptr; // [64]
    int32_t * d_arg_part_idx = nullptr; // [64]
    float * d_max_val = nullptr;
    int32_t * d_max_idx = nullptr;
    int32_t * d_tok_in = nullptr;
    int32_t * d_pos_in = nullptr;
    int32_t * d_tok_out = nullptr;

    TpNvlinkState tp;

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    // MTP & batched verify (T <= 3) buffers
    float * d_h_b = nullptr;         // [3 * 3072]
    float * d_streams_b = nullptr;   // [3 * 3 * 3072]
    float * d_x_f32_b = nullptr;     // [3 * 3072]
    void  * d_x_q8_b = nullptr;      // [3 * 96 * 36]
    float * d_short_f32_b = nullptr; // [3 * 3072]
    void  * d_short_q8_b = nullptr;  // [3 * 96 * 36]
    float * d_qkv_b = nullptr;       // [3 * 9264]
    float * d_v_extra_b = nullptr;   // [3 * 2304]
    void  * d_attn_q8_b = nullptr;   // [3 * 64 * 36]
    float * d_proj_b = nullptr;      // [3 * 3072]
    float * d_ffn_mid_b = nullptr;   // [3 * 6144]
    void  * d_ffn_q8_b = nullptr;    // [3 * 192 * 36]
    float * d_router_b = nullptr;    // [3 * 512]
    int32_t * d_topk_ids_b = nullptr;// [3 * 10]
    float * d_topk_w_b = nullptr;    // [3 * 10]
    float * d_latent_b = nullptr;    // [3 * 768]
    void  * d_latent_q8_b = nullptr; // [3 * 24 * 36]
    void  * d_exp_act_q8_b = nullptr;// [3 * 10 * 64 * 36]
    float * d_shared_b = nullptr;    // [3 * 3072]
    float * d_logits_b = nullptr;    // [3 * 131072]
    int32_t * d_tok_in_b = nullptr;  // [3]
    int32_t * d_pos_in_b = nullptr;  // [3]
    int32_t * d_tok_out_b = nullptr; // [3]
    float * d_mtp_h_in = nullptr;    // [3072]
    float * d_mtp_h_out = nullptr;   // [3072]
    float * d_mtp_e = nullptr;       // [3072]
    float * d_mtp_res = nullptr;     // [3072]
    cudaGraph_t graph_t2 = nullptr;
    cudaGraphExec_t graph_exec_t2 = nullptr;
    cudaGraph_t graph_t3 = nullptr;
    cudaGraphExec_t graph_exec_t3 = nullptr;
    cudaGraph_t graph_mtp = nullptr;
    cudaGraphExec_t graph_exec_mtp = nullptr;

    // Batched Chunked Prefill (B <= 2048) + Aliased Arena + 4x16 Cold DMA Staging Ring
    static constexpr int kPrefillChunk = 2048;
    static constexpr int kColdStageBufs  = 4;
    static constexpr int kColdStagePairs = 16; // 16 expert pairs (32 halves) per buffer
    cublasHandle_t cublas = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t  ev_cnt_ready = nullptr;
    cudaEvent_t  ev_copy_done[kColdStageBufs] = {nullptr};
    cudaEvent_t  ev_comp_done[kColdStageBufs] = {nullptr};
    int32_t * h_pf_exp_cnt = nullptr;     // pinned [512]
    uint8_t * d_cold_stage[kColdStageBufs] = {nullptr};
    int32_t * d_staged_exps[kColdStageBufs] = {nullptr};
    uint8_t * d_pf_arena = nullptr;       // aliased attn / ffn-moe scratch

    half    * d_w_f16 = nullptr;          // [9264 * 3072] reused for dense dequant
    float   * d_pf_streams = nullptr;     // [B * 3 * 3072]
    half    * d_pf_x_f16 = nullptr;       // [B * 6144]
    half    * d_pf_short_f16 = nullptr;   // [B * 3072]
    float   * d_pf_qkv = nullptr;         // aliased attn view
    float   * d_pf_v_extra = nullptr;     // aliased attn view
    float   * d_pf_conv_out = nullptr;    // aliased attn view
    float   * d_pf_gdp_raw = nullptr;     // aliased attn view
    float   * d_pf_proj = nullptr;        // [B * 3072]
    float   * d_pf_ffn_mid = nullptr;     // aliased moe view
    float   * d_pf_router = nullptr;      // aliased moe view
    int32_t * d_pf_topk_ids = nullptr;    // [B * 10]
    float   * d_pf_topk_w = nullptr;      // [B * 10]
    int32_t * d_pf_exp_cnt = nullptr;     // [512]
    int32_t * d_pf_exp_off = nullptr;     // [513]
    int32_t * d_pf_exp_cur = nullptr;     // [512]
    int32_t * d_pf_bucket_tok = nullptr;  // [B * 10]
    float   * d_pf_bucket_w = nullptr;    // [B * 10]
    float   * d_pf_latent = nullptr;      // aliased moe view
    half    * d_pf_latent_f16 = nullptr;  // aliased moe view [B * 768]
    half    * d_pf_exp_act_f16 = nullptr; // aliased moe view [B * 10 * 2048]
    int32_t * d_pf_toks = nullptr;        // [B]
    half    * d_pf_ar_buf = nullptr;      // [B * 3072]
    half    * peer_pf_ar_buf = nullptr;
};

struct EngineConfig {
    std::string model_path;
    int max_ctx = 262144;
    int vram_reserve_mib = 220;
    bool use_graph = true;
    bool use_fp16_ar = true;
    bool f16_router = true;
    bool enable_lru = true;
    int n_mtp_draft = 0; // 0, 1, or 2
    bool use_indexer = true;
};

class NemoEngine {
public:
    NemoEngine() = default;
    ~NemoEngine();

    bool load(const EngineConfig & cfg);
    void reset_state();
    int32_t step(int32_t tok, int32_t pos, float * out_logits = nullptr);
    void save_last_h_to_mtp();
    int32_t step_mtp_draft(int32_t tok, int32_t pos, bool use_prev_mtp_h);
    void verify_batch(const int32_t * toks, int32_t pos, int T, int32_t * out_preds);
    void rollback_gdp(int snap_idx);
    void copy_trunk_h_to_mtp(int t_idx);
    int32_t prefill(const int32_t * toks, int n_toks, int32_t start_pos, float * out_logits = nullptr);
    struct GdpSnapshot {
        int32_t pos = 0;
        std::vector<float> conv[2];
        std::vector<float> ssm[2];
        size_t bytes() const {
            return (conv[0].size() + conv[1].size() + ssm[0].size() + ssm[1].size()) * sizeof(float);
        }
    };
    struct KvSnapshot {
        int32_t n_pos = 0;
        std::vector<uint8_t>  kv_ddr[2];
        std::vector<int8_t>   idx_k_qs[2];
        std::vector<uint16_t> idx_k_sc[2];
        size_t bytes() const {
            size_t b = 0;
            for (int r = 0; r < 2; ++r) {
                b += kv_ddr[r].size() + idx_k_qs[r].size() + idx_k_sc[r].size() * sizeof(uint16_t);
            }
            return b;
        }
    };

    int32_t prefill_mixed(const int32_t * toks, int n_toks, const float * img_embds, int n_img_embds, int32_t start_pos, float * out_logits = nullptr);
    int32_t prefill_mixed_cb(
        const int32_t * toks, int n_toks,
        const float * img_embds, int n_img_embds,
        int32_t start_pos, float * out_logits,
        const std::function<void(int32_t done_rel, int32_t abs_pos)> & on_chunk,
        const std::atomic<bool> * cancel_flag,
        bool * out_cancelled = nullptr);
    void capture_gdp_snapshot(int32_t pos, GdpSnapshot & out);
    void restore_gdp_snapshot(const GdpSnapshot & in);
    void capture_kv_snapshot(int32_t n_pos, KvSnapshot & out);
    void restore_kv_snapshot(const KvSnapshot & in);
    int max_ctx() const { return cfg_.max_ctx; }
    int n_vram_slots() const { return gpu_[0].n_vram_slots; }
    int n_cold_slots() const { return gpu_[0].n_cold_slots; }
    bool has_mtp() const { return cfg_.n_mtp_draft > 0; }
    void clear_kv_cache();
    void fill_realistic_kv_cache(int n_ctx);
    const NemoHparams & hparams() const { return gguf_.hparams(); }
    uint64_t total_misses() const { return total_misses_; }
    uint64_t total_swaps() const { return total_swaps_; }
    void reset_stats() { total_misses_ = 0; total_swaps_ = 0; }

private:
    void init_rank(int rank);
    void build_decode_ops(GpuState & g);
    void build_mtp_draft_ops(GpuState & g);
    template <int T> void build_verify_ops(GpuState & g);
    void run_prefill_chunk(GpuState & g, int B, int start_pos, bool do_logits);
    void destroy_rank(int rank);
    void worker_loop(int rank);
    void handle_misses(int n_tokens_used = 1, bool include_mtp = false);

    EngineConfig cfg_;
    GgufFile gguf_;
    GpuState gpu_[2];

    // Persistent worker threads
    std::thread workers_[2];
    std::atomic<bool> stop_workers_{false};
    std::atomic<uint64_t> work_seq_{0};
    std::atomic<int> done_cnt_{0};
    std::mutex work_mu_;
    std::condition_variable work_cv_;
    std::atomic<int> sleeping_workers_{0};
    inline void wake_workers() {
        work_seq_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(work_mu_);
            work_cv_.notify_all();
        }
    }
    float * cur_out_logits_ = nullptr;
    int32_t cur_tok_ = 0;
    int32_t cur_pos_ = 0;
    bool cur_allow_graph_ = true;
    int cur_mode_ = 0; // 0=t1, 1=mtp_draft, 2=verify_t2, 3=verify_t3
    int32_t cur_toks_b_[3] = {0,0,0};
    bool cur_use_prev_mtp_h_ = false;
    const int32_t * cur_pf_toks_ = nullptr;
    const float * cur_pf_img_dev_[2] = {nullptr, nullptr};
    int cur_pf_B_ = 0;
    bool cur_pf_logits_ = false;

    // Lockstep LRU promotion state
    uint32_t step_tick_ = 0;
    int victim_cursor_ = 0;
    std::vector<int> free_cold_slots_;
    uint64_t total_misses_ = 0;
    uint64_t total_swaps_ = 0;
};
