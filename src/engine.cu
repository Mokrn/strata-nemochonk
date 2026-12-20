#include "engine.hpp"
#include "quant_turing.cuh"
#include "ops_nemochonk.cuh"
#include "indexer_kernels.cuh"
static void configure_prefill_kernel_attrs();
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <immintrin.h>

#define CK(call) do { \
    cudaError_t e__ = (call); \
    if (e__ != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s (%s)\n", __FILE__, __LINE__, cudaGetErrorString(e__), #call); \
        std::exit(1); \
    } \
} while (0)

namespace {

template <typename T>
T * upload_raw(const void * src, size_t bytes) {
    T * dst = nullptr;
    CK(cudaMalloc(&dst, bytes));
    CK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
    return dst;
}

void * upload_rows_slice(const GgufFile & gguf, const TensorInfo & t, uint64_t r0, uint64_t nr) {
    size_t bytes = GgufFile::row_bytes(t.type, t.dims[0]) * nr;
    std::vector<uint8_t> tmp(bytes);
    gguf.copy_rows(t, r0, nr, tmp.data());
    return upload_raw<uint8_t>(tmp.data(), bytes);
}

void * upload_cols_slice(const GgufFile & gguf, const TensorInfo & t, uint64_t c0, uint64_t nc) {
    size_t bytes = GgufFile::row_bytes(t.type, nc) * t.dims[1];
    std::vector<uint8_t> tmp(bytes);
    gguf.copy_cols(t, c0, nc, tmp.data());
    return upload_raw<uint8_t>(tmp.data(), bytes);
}

void append_rows_slice(std::vector<uint8_t> & buf, const TensorInfo & t, uint64_t r0, uint64_t nr) {
    size_t rb = GgufFile::row_bytes(t.type, t.dims[0]);
    size_t old = buf.size();
    buf.resize(old + nr * rb);
    std::memcpy(buf.data() + old, t.data + r0 * rb, nr * rb);
}

void append_uh_slice(std::vector<uint8_t> & buf, const TensorInfo & t, int h_total, int h0, int nh, int width, int r) {
    size_t rb = GgufFile::row_bytes(t.type, t.dims[0]);
    size_t total_rows = (size_t)r * nh * width;
    size_t old = buf.size();
    buf.resize(old + total_rows * rb);
    uint8_t * dst = buf.data() + old;
    for (int u = 0; u < r; ++u) {
        uint64_t r0 = (uint64_t)(u * h_total + h0) * width;
        uint64_t nr = (uint64_t)nh * width;
        std::memcpy(dst, t.data + r0 * rb, nr * rb);
        dst += nr * rb;
    }
}

void repack_mxfp4_soa(const uint8_t * src_bytes, uint8_t * dst_soa, int n_blocks) {
    const auto * src = reinterpret_cast<const block_mxfp4 *>(src_bytes);
    uint8_t * dst_qs = dst_soa;
    uint8_t * dst_e  = dst_soa + kMxfp4SoaEOffset;
    for (int i = 0; i < n_blocks; ++i) {
        std::memcpy(dst_qs + (size_t)i * 16, src[i].qs, 16);
        dst_e[i] = src[i].e;
    }
}

void launch_gemv_dispatch(uint32_t type, const void * W, const block_q8_1 * xq, float * y,
                          int M, int K, const float * add_res, cudaStream_t stream) {
    if (type == GGML_T_Q4_K) {
        if (K == 3072 && add_res == nullptr) {
            constexpr int NW = 8;
            gemv_q4k_k3072_kernel<NW><<<(M + NW - 1) / NW, dim3(32, NW), 0, stream>>>(
                reinterpret_cast<const block_q4_K *>(W), xq, y, M);
        } else {
            constexpr int NW = 4;
            gemv_q4k_kernel<NW><<<(M + NW - 1) / NW, dim3(32, NW), 0, stream>>>(
                reinterpret_cast<const block_q4_K *>(W), xq, y, M, K, add_res);
        }
    } else if (type == GGML_T_Q6_K) {
        if (K == 3072 && add_res == nullptr) {
            constexpr int NW = 8;
            gemv_q6k_k3072_kernel<NW><<<(M + NW - 1) / NW, dim3(32, NW), 0, stream>>>(
                reinterpret_cast<const block_q6_K *>(W), xq, y, M);
        } else {
            constexpr int NW = 4;
            gemv_q6k_kernel<NW><<<(M + NW - 1) / NW, dim3(32, NW), 0, stream>>>(
                reinterpret_cast<const block_q6_K *>(W), xq, y, M, K, add_res);
        }
    } else {
        std::fprintf(stderr, "Unsupported GEMV type %u\n", type);
        std::exit(1);
    }
}

void launch_allreduce(GpuState & g, float * buf, int n_elems) {
    if (g.tp.use_fp16) {
        tp_nvlink_allreduce_fp16_kernel<<<1, 1024, 0, g.stream>>>(
            buf, g.tp.my_buf, g.tp.peer_buf, g.tp.my_flag, g.tp.peer_flag, g.tp.d_step, n_elems);
    } else {
        tp_nvlink_allreduce_fp32_kernel<<<1, 1024, 0, g.stream>>>(
            buf, g.tp.my_buf, g.tp.peer_buf, g.tp.my_flag, g.tp.peer_flag, g.tp.d_step, n_elems);
    }
}

void launch_allreduce_hc_write(GpuState & g, float * buf, const half * mix, const float * w, int E) {
    if (g.tp.use_fp16) {
        tp_nvlink_allreduce_fp16_hc_write_kernel<<<1, 1024, 0, g.stream>>>(
            buf, g.d_streams, mix, w,
            g.tp.my_buf, g.tp.peer_buf, g.tp.my_flag, g.tp.peer_flag, g.tp.d_step, E);
    } else {
        tp_nvlink_allreduce_fp32_kernel<<<1, 1024, 0, g.stream>>>(
            buf, g.tp.my_buf, g.tp.peer_buf, g.tp.my_flag, g.tp.peer_flag, g.tp.d_step, E);
        hc_write_mix_kernel<<<(E + 255) / 256, 256, 0, g.stream>>>(
            g.d_streams, mix, w, buf, E);
    }
}

} // namespace

NemoEngine::~NemoEngine() {
    if (workers_[0].joinable()) {
        stop_workers_.store(true, std::memory_order_seq_cst);
        wake_workers();
        for (int r = 0; r < 2; ++r) {
            if (workers_[r].joinable()) workers_[r].join();
        }
    }
    for (int r = 0; r < 2; ++r) destroy_rank(r);
}

void NemoEngine::destroy_rank(int r) {
    GpuState & g = gpu_[r];
    CK(cudaSetDevice(g.device));
    if (g.graph_exec) { cudaGraphExecDestroy(g.graph_exec); g.graph_exec = nullptr; }
    if (g.graph_exec_t2) { cudaGraphExecDestroy(g.graph_exec_t2); g.graph_exec_t2 = nullptr; }
    if (g.graph_exec_t3) { cudaGraphExecDestroy(g.graph_exec_t3); g.graph_exec_t3 = nullptr; }
    if (g.cublas) { cublasDestroy(g.cublas); g.cublas = nullptr; }
    if (g.graph_exec_mtp) { cudaGraphExecDestroy(g.graph_exec_mtp); g.graph_exec_mtp = nullptr; }
    if (g.graph) { cudaGraphDestroy(g.graph); g.graph = nullptr; }
    if (g.tmp_swap_host) { cudaFreeHost(g.tmp_swap_host); g.tmp_swap_host = nullptr; }
    if (g.exp_cold_host) { cudaFreeHost(g.exp_cold_host); g.exp_cold_host = nullptr; }
    if (g.tok_embd_host) { cudaFreeHost(g.tok_embd_host); g.tok_embd_host = nullptr; }
    for (auto & p : g.kv_ddr_host) if (p) { cudaFreeHost(p); p = nullptr; }
    for (auto & p : g.k_qs_hot) if (p) { cudaFree(p); p = nullptr; }
    for (auto & p : g.k_sc_hot) if (p) { cudaFree(p); p = nullptr; }
    for (auto & p : g.v_qs_hot) if (p) { cudaFree(p); p = nullptr; }
    for (auto & p : g.v_sc_hot) if (p) { cudaFree(p); p = nullptr; }
    for (auto & p : g.idx_k_qs) if (p) { cudaFree(p); p = nullptr; }
    for (auto & p : g.idx_k_sc) if (p) { cudaFree(p); p = nullptr; }
    if (g.exp_vram_pool) { cudaFree(g.exp_vram_pool); g.exp_vram_pool = nullptr; }
    if (g.stream) { cudaStreamDestroy(g.stream); g.stream = nullptr; }
}

bool NemoEngine::load(const EngineConfig & cfg) {
    cfg_ = cfg;
    auto t0 = std::chrono::steady_clock::now();
    if (!gguf_.open(cfg.model_path)) return false;

    int can01 = 0, can10 = 0;
    CK(cudaDeviceCanAccessPeer(&can01, 0, 1));
    CK(cudaDeviceCanAccessPeer(&can10, 1, 0));
    std::fprintf(stderr, "NVLink/P2P canAccess: 0->1=%d, 1->0=%d\n", can01, can10);
    if (!can01 || !can10) return false;
    CK(cudaSetDevice(0));
    cudaError_t pe0 = cudaDeviceEnablePeerAccess(1, 0);
    if (pe0 != cudaSuccess && pe0 != cudaErrorPeerAccessAlreadyEnabled) CK(pe0);
    CK(cudaSetDevice(1));
    cudaError_t pe1 = cudaDeviceEnablePeerAccess(0, 0);
    if (pe1 != cudaSuccess && pe1 != cudaErrorPeerAccessAlreadyEnabled) CK(pe1);

    // Put tok_embd (630 MiB Q6_K) in pinned Zero-Copy host RAM once, shared by both GPUs!
    const auto & t_emb = gguf_.require("token_embd.weight");
    void * emb_host = nullptr;
    void * emb_dev0 = nullptr;
    CK(cudaSetDevice(0));
    CK(cudaHostAlloc(&emb_host, t_emb.nbytes, cudaHostAllocMapped));
    std::memcpy(emb_host, t_emb.data, t_emb.nbytes);
    CK(cudaHostGetDevicePointer(&emb_dev0, emb_host, 0));
    gpu_[0].tok_embd_host = emb_host;
    gpu_[0].tok_embd_dev  = emb_dev0;
    CK(cudaSetDevice(1));
    void * emb_dev1 = nullptr;
    CK(cudaHostGetDevicePointer(&emb_dev1, emb_host, 0));
    gpu_[1].tok_embd_host = nullptr; // owned by gpu_[0]
    gpu_[1].tok_embd_dev  = emb_dev1;

    init_rank(0);
    init_rank(1);

    for (int r = 0; r < 2; ++r) {
        int p = 1 - r;
        gpu_[r].tp.peer_buf    = gpu_[p].tp.my_buf;
        gpu_[r].tp.peer_flag   = gpu_[p].tp.my_flag;
        gpu_[r].tp.peer_argmax = gpu_[p].tp.my_argmax;
        gpu_[r].peer_pf_ar_buf = gpu_[p].d_pf_ar_buf;
        gpu_[r].peer_mqa_q_all = gpu_[p].d_mqa_q_all;
        gpu_[r].peer_mqa_mlo_rem = gpu_[p].d_mqa_mlo_rem;
        gpu_[r].peer_idx_hist    = gpu_[p].d_idx_hist;
        gpu_[r].peer_idx_hist2   = gpu_[p].d_idx_hist2;
        gpu_[r].peer_pf_idx_hist = gpu_[p].d_pf_idx_hist;
        gpu_[r].peer_pf_idx_hist2= gpu_[p].d_pf_idx_hist2;
    }

    const auto & hp = gguf_.hparams();
    int n_moe_layers = 0;
    std::vector<int> moe_layer_ids;
    for (int il = 0; il < hp.n_layer; ++il) {
        if (il < (int)hp.n_ff_exp.size() && hp.n_ff_exp[il] > 0) {
            ++n_moe_layers;
            moe_layer_ids.push_back(il);
        }
    }
    if (cfg_.n_mtp_draft > 0 && hp.n_layer_all > hp.n_layer && hp.n_ff_exp[hp.n_layer] > 0) {
        ++n_moe_layers;
        moe_layer_ids.push_back(hp.n_layer); // blk.40 as moe_idx = 28
    }
    const int total_half_exps = n_moe_layers * hp.n_expert * 2;
    const int ff_half = hp.n_ff_exp[3] / 2; // 2048
    const size_t slot_stride = (size_t)ff_half * GgufFile::row_bytes(GGML_T_MXFP4, hp.moe_latent_size);
    const int n_blocks_half = (ff_half * hp.moe_latent_size) / 32; // 49152

    size_t free0 = 0, tot0 = 0, free1 = 0, tot1 = 0;
    CK(cudaSetDevice(0)); CK(cudaMemGetInfo(&free0, &tot0));
    CK(cudaSetDevice(1)); CK(cudaMemGetInfo(&free1, &tot1));
    size_t reserve_b = (size_t)cfg.vram_reserve_mib * 1024ull * 1024ull;
    size_t usable = std::min(free0, free1);
    if (usable <= reserve_b) { std::fprintf(stderr, "ERROR: insufficient VRAM\n"); return false; }
    usable -= reserve_b;
    int n_vram = (int)std::min<size_t>(total_half_exps, usable / slot_stride);
    int n_cold = total_half_exps - n_vram;
    std::fprintf(stderr, "Expert pool (SOA-MXFP4): slot=%zu B, total=%d, VRAM=%d (%.2f GiB/GPU, %.1f%%), Cold=%d (%.2f GiB/GPU)\n",
                 slot_stride, total_half_exps, n_vram, (double)n_vram * slot_stride / (1024.0*1024*1024),
                 100.0 * n_vram / total_half_exps, n_cold, (double)n_cold * slot_stride / (1024.0*1024*1024));

    auto fill_pool = [&](int r) {
        GpuState & g = gpu_[r];
        CK(cudaSetDevice(g.device));
        g.slot_stride = slot_stride;
        g.n_vram_slots = n_vram;
        g.n_cold_slots = n_cold;
        g.n_cold_cap   = (n_cold > 0) ? (n_cold + 16) : 0;
        CK(cudaMalloc(&g.exp_vram_pool, (size_t)n_vram * slot_stride));
        if (n_cold > 0) {
            CK(cudaHostAlloc(&g.exp_cold_host, (size_t)g.n_cold_cap * slot_stride, cudaHostAllocMapped));
            CK(cudaHostGetDevicePointer(&g.exp_cold_dev, g.exp_cold_host, 0));
            g.tmp_swap_host = nullptr;
            if (r == 0) {
                free_cold_slots_.clear();
                for (int s = 0; s < 16; ++s) free_cold_slots_.push_back(n_cold + s);
            }
        }
        g.h_slot_map.assign(total_half_exps, 0);
        g.vram_owner.assign(n_vram, -1);
        g.slot_last_hit.assign(n_vram, 0);

        std::vector<uint8_t> raw_stage(slot_stride);
        std::vector<uint8_t> soa_stage(slot_stride);
        int v_idx = 0, c_idx = 0;

        // Pre-fetch tensor pointers
        std::vector<const TensorInfo *> t_ups(n_moe_layers), t_dns(n_moe_layers);
        for (int m = 0; m < n_moe_layers; ++m) {
            int il = moe_layer_ids[m];
            t_ups[m] = &gguf_.require("blk." + std::to_string(il) + ".ffn_up_exps.weight");
            t_dns[m] = &gguf_.require("blk." + std::to_string(il) + ".ffn_down_exps.weight");
        }

        // BALANCED fill: expert OUTER, layer INNER -> every MoE layer gets ~86% VRAM residency!
        for (int e = 0; e < hp.n_expert; ++e) {
            for (int m = 0; m < n_moe_layers; ++m) {
                for (int is_dn = 0; is_dn < 2; ++is_dn) {
                    int map_pos = (m * 2 + is_dn) * hp.n_expert + e;
                    if (is_dn == 0) gguf_.copy_expert_rows(*t_ups[m], e, (uint64_t)r * ff_half, ff_half, raw_stage.data());
                    else            gguf_.copy_expert_cols(*t_dns[m], e, (uint64_t)r * ff_half, ff_half, raw_stage.data());
                    repack_mxfp4_soa(raw_stage.data(), soa_stage.data(), n_blocks_half);

                    if (v_idx < n_vram) {
                        CK(cudaMemcpyAsync(g.exp_vram_pool + (size_t)v_idx * slot_stride,
                                           soa_stage.data(), slot_stride, cudaMemcpyHostToDevice, g.stream));
                        g.h_slot_map[map_pos] = v_idx;
                        g.vram_owner[v_idx] = map_pos;
                        ++v_idx;
                    } else {
                        std::memcpy(g.exp_cold_host + (size_t)c_idx * slot_stride, soa_stage.data(), slot_stride);
                        g.h_slot_map[map_pos] = ~c_idx;
                        ++c_idx;
                    }
                }
            }
            if ((e & 15) == 15) CK(cudaStreamSynchronize(g.stream));
        }
        CK(cudaStreamSynchronize(g.stream));
        CK(cudaMalloc(&g.d_slot_map, (size_t)total_half_exps * sizeof(int32_t)));
        CK(cudaMemcpy(g.d_slot_map, g.h_slot_map.data(), (size_t)total_half_exps * sizeof(int32_t), cudaMemcpyHostToDevice));
    };

    std::thread th0(fill_pool, 0);
    std::thread th1(fill_pool, 1);
    th0.join();
    th1.join();

    reset_state();

    // Launch persistent worker threads (rank 0 and rank 1)
    stop_workers_.store(false);
    work_seq_.store(0);
    done_cnt_.store(0);
    sleeping_workers_.store(0);
    workers_[0] = std::thread(&NemoEngine::worker_loop, this, 0);
    workers_[1] = std::thread(&NemoEngine::worker_loop, this, 1);

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "NemoEngine loaded in %.2f s\n", dt);
    return true;
}

void NemoEngine::init_rank(int r) {
    GpuState & g = gpu_[r];
    g.rank = r;
    g.device = r;
    CK(cudaSetDevice(g.device));
    CK(cudaStreamCreateWithFlags(&g.stream, cudaStreamNonBlocking));

    const auto & hp = gguf_.hparams();
    const int E = hp.n_embd;
    const int n_vocab_half = hp.n_vocab / 2;

    const auto & t_out = gguf_.require("output.weight");
    g.output_w = upload_rows_slice(gguf_, t_out, (uint64_t)r * n_vocab_half, n_vocab_half);
    const auto & t_on = gguf_.require("output_norm.weight");
    g.output_norm = upload_raw<float>(t_on.data, t_on.nbytes);
    const auto & t_hr = gguf_.require("hc_head_read.weight");
    g.hc_head_read = upload_raw<float>(t_hr.data, t_hr.nbytes);

    g.layers.resize(hp.n_layer);
    g.conv_state.assign(hp.n_layer, nullptr);
    g.ssm_state.assign(hp.n_layer, nullptr);
    g.kv_ddr.assign(hp.n_layer, nullptr);
    g.kv_ddr_host.assign(hp.n_layer, nullptr);
    g.k_qs_hot.assign(hp.n_layer, nullptr);
    g.k_sc_hot.assign(hp.n_layer, nullptr);
    g.v_qs_hot.assign(hp.n_layer, nullptr);
    g.v_sc_hot.assign(hp.n_layer, nullptr);
    g.idx_k_qs.assign(hp.n_layer, nullptr);
    g.idx_k_sc.assign(hp.n_layer, nullptr);

    const int h_total = hp.ssm_n_group;
    const int h_local = h_total / 2;
    const int d_ssm = hp.ssm_d_state;
    const int v_ssm = hp.ssm_d_inner / h_total;
    const int R = hp.ssm_r;
    const int ch_local = h_local * (d_ssm + R * (d_ssm + v_ssm));
    int moe_idx = 0;

    for (int il = 0; il < hp.n_layer; ++il) {
        auto & lw = g.layers[il];
        std::string p = "blk." + std::to_string(il) + ".";
        lw.is_mqa = (hp.n_head_kv[il] > 0);
        lw.has_dense_ffn = (hp.n_ff[il] > 0);
        lw.has_moe_ffn   = (hp.n_ff_exp[il] > 0);
        if (lw.has_moe_ffn) lw.moe_idx = moe_idx++;

        auto upl_f = [&](const std::string & name) -> float * {
            const auto & t = gguf_.require(p + name);
            return upload_raw<float>(t.data, t.nbytes);
        };
        auto upl_h = [&](const std::string & name) -> half * {
            const auto & t = gguf_.require(p + name);
            return upload_raw<half>(t.data, t.nbytes);
        };

        lw.hc_attn_read  = upl_f("hc_attn_read.weight");
        lw.hc_attn_write = upl_f("hc_attn_write.weight");
        lw.hc_attn_mix   = upl_h("hc_attn_mix.weight");
        lw.attn_norm     = upl_f("attn_norm.weight");

        std::vector<uint8_t> packed;
        if (lw.is_mqa) {
            const int q_half = (hp.n_head / 2) * hp.head_dim; // 2048
            const auto & tq = gguf_.require(p + "attn_q.weight");
            const auto & tk = gguf_.require(p + "attn_k.weight");
            const auto & tv = gguf_.require(p + "attn_v.weight");
            lw.off_q = 0;
            append_rows_slice(packed, tq, (uint64_t)r * q_half, q_half);
            lw.off_k = q_half;
            append_rows_slice(packed, tk, 0, tk.dims[1]);
            lw.wv_type = tv.type;
            if (tv.type == GGML_T_Q4_K) {
                lw.wv_packed = true;
                lw.off_v = lw.off_k + (int)tk.dims[1];
                append_rows_slice(packed, tv, 0, tv.dims[1]);
                lw.packed_rows = lw.off_v + (int)tv.dims[1];
            } else {
                lw.wv_packed = false;
                lw.wv_extra = upload_raw<uint8_t>(tv.data, tv.nbytes);
                lw.packed_rows = lw.off_k + (int)tk.dims[1];
            }
            // Pack indexer.attn_k.weight (Q4_K: 3072 x 128) into w_packed_q4k
            const auto & tidxk = gguf_.require(p + "indexer.attn_k.weight");
            lw.off_idx_k = lw.packed_rows;
            append_rows_slice(packed, tidxk, 0, tidxk.dims[1]);
            lw.packed_rows += (int)tidxk.dims[1];
            lw.w_packed_q4k = upload_raw<uint8_t>(packed.data(), packed.size());
            lw.wo = upload_cols_slice(gguf_, gguf_.require(p + "attn_output.weight"), (uint64_t)r * q_half, q_half);
            lw.idx_wq       = upload_raw<uint8_t>(gguf_.require(p + "indexer.attn_q_b.weight").data, gguf_.require(p + "indexer.attn_q_b.weight").nbytes);
            lw.idx_proj     = upl_f("indexer.proj.weight");
            lw.idx_k_norm_w = upl_f("indexer.k_norm.weight");
            lw.idx_k_norm_b = upl_f("indexer.k_norm.bias");
            lw.idx_q_norm_w = upl_f("indexer.q_norm.weight");
            lw.idx_q_norm_b = upl_f("indexer.q_norm.bias");

            const size_t mcl = (size_t)(cfg_.max_ctx + 1) / 2;
            const unsigned int mf = cudaHostAllocMapped | cudaHostAllocPortable;
            CK(cudaHostAlloc(&g.kv_ddr_host[il], mcl * sizeof(KvEntryQ8), mf));
            CK(cudaHostGetDevicePointer(&g.kv_ddr[il], g.kv_ddr_host[il], 0));

            const size_t hot = (size_t)GpuState::kHotKvLocal;
            CK(cudaMalloc(&g.k_qs_hot[il], hot * hp.head_dim * sizeof(int8_t)));
            CK(cudaMalloc(&g.k_sc_hot[il], hot * (hp.head_dim / 32) * sizeof(half)));
            CK(cudaMalloc(&g.v_qs_hot[il], hot * hp.head_dim * sizeof(int8_t)));
            CK(cudaMalloc(&g.v_sc_hot[il], hot * (hp.head_dim / 32) * sizeof(half)));

            CK(cudaMalloc(&g.idx_k_qs[il], mcl * kIdxHeadDim * sizeof(int8_t)));
            CK(cudaMalloc(&g.idx_k_sc[il], mcl * (kIdxHeadDim / 32) * sizeof(half)));
        } else {
            const auto & tq = gguf_.require(p + "attn_q.weight");
            const auto & tk = gguf_.require(p + "attn_k.weight");
            const auto & tv = gguf_.require(p + "attn_v.weight");
            const auto & tg = gguf_.require(p + "attn_gate.weight");
            const auto & tal = gguf_.require(p + "ssm_alpha.weight");
            const auto & tbe = gguf_.require(p + "ssm_beta.weight");
            lw.off_q = 0;
            append_rows_slice(packed, tq, (uint64_t)r * h_local * d_ssm, h_local * d_ssm);
            lw.off_k = h_local * d_ssm;
            append_uh_slice(packed, tk, h_total, r * h_local, h_local, d_ssm, R);
            int cur_r = lw.off_k + R * h_local * d_ssm;
            lw.wv_type = tv.type;
            if (tv.type == GGML_T_Q4_K) {
                lw.wv_packed = true;
                lw.off_v = cur_r;
                append_uh_slice(packed, tv, h_total, r * h_local, h_local, v_ssm, R);
                cur_r += R * h_local * v_ssm;
            } else {
                lw.wv_packed = false;
                std::vector<uint8_t> vtmp;
                append_uh_slice(vtmp, tv, h_total, r * h_local, h_local, v_ssm, R);
                lw.wv_extra = upload_raw<uint8_t>(vtmp.data(), vtmp.size());
            }
            lw.off_g = cur_r;
            append_rows_slice(packed, tg, (uint64_t)r * h_local * v_ssm, h_local * v_ssm);
            cur_r += h_local * v_ssm;
            lw.off_alpha = cur_r;
            append_rows_slice(packed, tal, (uint64_t)r * h_local, h_local);
            cur_r += h_local;
            lw.off_beta = cur_r;
            append_uh_slice(packed, tbe, h_total, r * h_local, h_local, 1, R);
            cur_r += R * h_local;
            lw.packed_rows = cur_r;
            lw.w_packed_q4k = upload_raw<uint8_t>(packed.data(), packed.size());

            lw.wo = upload_cols_slice(gguf_, gguf_.require(p + "attn_output.weight"), (uint64_t)r * h_local * v_ssm, h_local * v_ssm);
            const auto & ta = gguf_.require(p + "ssm_a.weight");
            lw.ssm_a = upload_raw<float>(reinterpret_cast<const float *>(ta.data) + r * h_local, h_local * sizeof(float));
            const auto & tdt = gguf_.require(p + "ssm_dt.bias");
            lw.ssm_dt_b = upload_raw<float>(reinterpret_cast<const float *>(tdt.data) + r * h_local, h_local * sizeof(float));
            const auto & tsn = gguf_.require(p + "ssm_norm.weight");
            lw.ssm_norm = upload_raw<float>(reinterpret_cast<const float *>(tsn.data) + r * h_local * v_ssm, h_local * v_ssm * sizeof(float));

            const auto & tcw = gguf_.require(p + "ssm_conv1d.weight");
            const float * cw_src = reinterpret_cast<const float *>(tcw.data);
            std::vector<float> cw_local((size_t)ch_local * 4);
            size_t dst_ch = 0;
            for (int h = 0; h < h_local; ++h) {
                int hg = r * h_local + h;
                std::memcpy(&cw_local[(dst_ch) * 4], &cw_src[(hg * d_ssm) * 4], d_ssm * 4 * sizeof(float));
                dst_ch += d_ssm;
            }
            size_t k_src_base = (size_t)h_total * d_ssm;
            for (int u = 0; u < R; ++u) {
                for (int h = 0; h < h_local; ++h) {
                    int hg = r * h_local + h;
                    std::memcpy(&cw_local[(dst_ch) * 4], &cw_src[(k_src_base + (u * h_total + hg) * d_ssm) * 4], d_ssm * 4 * sizeof(float));
                    dst_ch += d_ssm;
                }
            }
            size_t v_src_base = k_src_base + (size_t)R * h_total * d_ssm;
            for (int u = 0; u < R; ++u) {
                for (int h = 0; h < h_local; ++h) {
                    int hg = r * h_local + h;
                    std::memcpy(&cw_local[(dst_ch) * 4], &cw_src[(v_src_base + (u * h_total + hg) * v_ssm) * 4], v_ssm * 4 * sizeof(float));
                    dst_ch += v_ssm;
                }
            }
            lw.conv_w = upload_raw<float>(cw_local.data(), cw_local.size() * sizeof(float));

            CK(cudaMalloc(&g.conv_state[il], (size_t)ch_local * 3 * sizeof(float)));
            CK(cudaMalloc(&g.ssm_state[il],  (size_t)h_local * v_ssm * d_ssm * sizeof(float)));
        }

        if (lw.has_dense_ffn || lw.has_moe_ffn) {
            lw.hc_ffn_read  = upl_f("hc_ffn_read.weight");
            lw.hc_ffn_write = upl_f("hc_ffn_write.weight");
            lw.hc_ffn_mix   = upl_h("hc_ffn_mix.weight");
            lw.ffn_norm     = upl_f("ffn_norm.weight");
        }
        if (lw.has_dense_ffn) {
            const int ff_half = hp.n_ff[il] / 2;
            lw.ffn_up   = upload_rows_slice(gguf_, gguf_.require(p + "ffn_up.weight"), (uint64_t)r * ff_half, ff_half);
            lw.ffn_down = upload_cols_slice(gguf_, gguf_.require(p + "ffn_down.weight"), (uint64_t)r * ff_half, ff_half);
        }
        if (lw.has_moe_ffn) {
            lw.hc_moe_read      = upl_f("hc_moe_read.weight");
            lw.ffn_pre_exp_norm = upl_f("ffn_pre_exp_norm.weight");
            const auto & tgi = gguf_.require(p + "ffn_gate_inp.weight");
            if (cfg_.f16_router) {
                size_t ne = (size_t)tgi.dims[0] * tgi.dims[1];
                const float * src = reinterpret_cast<const float *>(tgi.data);
                std::vector<half> htmp(ne);
                for (size_t i = 0; i < ne; ++i) htmp[i] = __float2half(src[i]);
                lw.ffn_gate_inp = upload_raw<half>(htmp.data(), ne * sizeof(half));
            } else {
                lw.ffn_gate_inp = upload_raw<float>(tgi.data, tgi.nbytes);
            }
            lw.ffn_exp_probs_b  = upl_f("exp_probs_b.bias");
            lw.ffn_routed_norm  = upl_f("ffn_routed_norm.weight");
            const auto & tld = gguf_.require(p + "ffn_latent_down.weight");
            lw.ffn_latent_down = upload_raw<uint8_t>(tld.data, tld.nbytes);
            // TP=2 row-split ffn_latent_up: [768 -> 1536] per GPU!
            const auto & tlu = gguf_.require(p + "ffn_latent_up.weight");
            lw.ffn_latent_up_half = upload_rows_slice(gguf_, tlu, (uint64_t)r * (E / 2), E / 2);

            const int sh_half = hp.n_ff_exp[il] / 2;
            lw.ffn_up_shexp = upload_rows_slice(gguf_, gguf_.require(p + "ffn_up_shexp.weight"), (uint64_t)r * sh_half, sh_half);
            const auto & tsd = gguf_.require(p + "ffn_down_shexp.weight");
            lw.shexp_down_type = tsd.type;
            lw.ffn_down_shexp = upload_cols_slice(gguf_, tsd, (uint64_t)r * sh_half, sh_half);
        }
    }

    if (cfg_.n_mtp_draft > 0 && hp.n_layer_all > hp.n_layer) {
        auto & m = g.mtp;
        m.loaded = true;
        m.moe_idx = moe_idx; // 28
        std::string p = "blk." + std::to_string(hp.n_layer) + ".";
        auto upl_f = [&](const std::string & name) -> float * {
            const auto & t = gguf_.require(p + name);
            return upload_raw<float>(t.data, t.nbytes);
        };
        m.enorm            = upl_f("nextn.enorm.weight");
        m.hnorm            = upl_f("nextn.hnorm.weight");
        m.shared_head_norm = upl_f("nextn.shared_head_norm.weight");
        m.eh_proj_half     = upload_cols_slice(gguf_, gguf_.require(p + "nextn.eh_proj.weight"), (uint64_t)r * E, E);
        m.attn_norm        = upl_f("attn_norm.weight");
        std::vector<uint8_t> mp;
        const int q_half = (hp.n_head / 2) * hp.head_dim;
        const auto & tq = gguf_.require(p + "attn_q.weight");
        const auto & tk = gguf_.require(p + "attn_k.weight");
        const auto & tv = gguf_.require(p + "attn_v.weight");
        m.off_q = 0; append_rows_slice(mp, tq, (uint64_t)r * q_half, q_half);
        m.off_k = q_half; append_rows_slice(mp, tk, 0, tk.dims[1]);
        m.packed_rows = m.off_k + (int)tk.dims[1];
        m.w_packed_q4k = upload_raw<uint8_t>(mp.data(), mp.size());
        m.wv = upload_raw<uint8_t>(tv.data, tv.nbytes);
        m.wo = upload_cols_slice(gguf_, gguf_.require(p + "attn_output.weight"), (uint64_t)r * q_half, q_half);
        m.ffn_norm         = upl_f("ffn_norm.weight");
        m.ffn_pre_exp_norm = upl_f("ffn_pre_exp_norm.weight");
        const auto & tgi = gguf_.require(p + "ffn_gate_inp.weight");
        if (cfg_.f16_router) {
            size_t ne = (size_t)tgi.dims[0] * tgi.dims[1];
            const float * src = reinterpret_cast<const float *>(tgi.data);
            std::vector<half> htmp(ne);
            for (size_t i = 0; i < ne; ++i) htmp[i] = __float2half(src[i]);
            m.ffn_gate_inp = upload_raw<half>(htmp.data(), ne * sizeof(half));
        } else {
            m.ffn_gate_inp = upload_raw<float>(tgi.data, tgi.nbytes);
        }
        m.ffn_exp_probs_b  = upl_f("exp_probs_b.bias");
        m.ffn_routed_norm  = upl_f("ffn_routed_norm.weight");
        const auto & tld = gguf_.require(p + "ffn_latent_down.weight");
        m.ffn_latent_down = upload_raw<uint8_t>(tld.data, tld.nbytes);
        const auto & tlu = gguf_.require(p + "ffn_latent_up.weight");
        m.ffn_latent_up_half = upload_rows_slice(gguf_, tlu, (uint64_t)r * (E / 2), E / 2);
        const int sh_half = hp.n_ff_exp[hp.n_layer] / 2;
        m.ffn_up_shexp = upload_rows_slice(gguf_, gguf_.require(p + "ffn_up_shexp.weight"), (uint64_t)r * sh_half, sh_half);
        const auto & tsd = gguf_.require(p + "ffn_down_shexp.weight");
        m.shexp_down_type = tsd.type;
        m.ffn_down_shexp = upload_cols_slice(gguf_, tsd, (uint64_t)r * sh_half, sh_half);

        const size_t mcl_mtp = (size_t)(cfg_.max_ctx + 1) / 2;
        CK(cudaMalloc(&g.k_qs_mtp, mcl_mtp * hp.head_dim * sizeof(int8_t)));
        CK(cudaMalloc(&g.k_sc_mtp, mcl_mtp * (hp.head_dim / 32) * sizeof(half)));
        CK(cudaMalloc(&g.v_qs_mtp, mcl_mtp * hp.head_dim * sizeof(int8_t)));
        CK(cudaMalloc(&g.v_sc_mtp, mcl_mtp * (hp.head_dim / 32) * sizeof(half)));
        g.conv_snap.assign(hp.n_layer, nullptr);
        g.ssm_snap.assign(hp.n_layer, nullptr);
        for (int il = 0; il < hp.n_layer; ++il) {
            if (!g.layers[il].is_mqa) {
                CK(cudaMalloc(&g.conv_snap[il], (size_t)2 * ch_local * 3 * sizeof(float)));
                CK(cudaMalloc(&g.ssm_snap[il],  (size_t)2 * h_local * v_ssm * d_ssm * sizeof(float)));
            }
        }
        CK(cudaMalloc(&g.d_h_b,          3 * E * sizeof(float)));
        CK(cudaMalloc(&g.d_streams_b,    3 * 3 * E * sizeof(float)));
        CK(cudaMalloc(&g.d_x_f32_b,      3 * E * sizeof(float)));
        CK(cudaMalloc(&g.d_x_q8_b,       3 * (E / 32) * sizeof(block_q8_1)));
        CK(cudaMalloc(&g.d_short_f32_b,  3 * E * sizeof(float)));
        CK(cudaMalloc(&g.d_short_q8_b,   3 * (E / 32) * sizeof(block_q8_1)));
        CK(cudaMalloc(&g.d_qkv_b,        3 * 9264 * sizeof(float)));
        CK(cudaMalloc(&g.d_v_extra_b,    3 * 2304 * sizeof(float)));
        CK(cudaMalloc(&g.d_attn_q8_b,    3 * (2048 / 32) * sizeof(block_q8_1)));
        CK(cudaMalloc(&g.d_proj_b,       3 * E * sizeof(float)));
        CK(cudaMalloc(&g.d_ffn_mid_b,    3 * 6144 * sizeof(float)));
        CK(cudaMalloc(&g.d_ffn_q8_b,     3 * (6144 / 32) * sizeof(block_q8_1)));
        CK(cudaMalloc(&g.d_router_b,     3 * hp.n_expert * sizeof(float)));
        CK(cudaMalloc(&g.d_topk_ids_b,   3 * hp.n_expert_used * sizeof(int32_t)));
        CK(cudaMalloc(&g.d_topk_w_b,     3 * hp.n_expert_used * sizeof(float)));
        CK(cudaMalloc(&g.d_latent_b,     3 * hp.moe_latent_size * sizeof(float)));
        CK(cudaMalloc(&g.d_latent_q8_b,  3 * (hp.moe_latent_size / 32) * sizeof(block_q8_1)));
        CK(cudaMalloc(&g.d_exp_act_q8_b, 3 * hp.n_expert_used * (2048 / 32) * sizeof(block_q8_1)));
        CK(cudaMalloc(&g.d_shared_b,     3 * E * sizeof(float)));
        CK(cudaMalloc(&g.d_logits_b,     (size_t)3 * n_vocab_half * sizeof(float)));
        CK(cudaMalloc(&g.d_tok_in_b,     3 * sizeof(int32_t)));
        CK(cudaMalloc(&g.d_pos_in_b,     3 * sizeof(int32_t)));
        CK(cudaMalloc(&g.d_tok_out_b,    3 * sizeof(int32_t)));
        CK(cudaMalloc(&g.d_mtp_h_in,     E * sizeof(float)));
        CK(cudaMalloc(&g.d_mtp_h_out,    E * sizeof(float)));
        CK(cudaMalloc(&g.d_mtp_e,        E * sizeof(float)));
        CK(cudaMalloc(&g.d_mtp_res,      E * sizeof(float)));
    }
    CK(cudaMalloc(&g.d_streams,       E * 3 * sizeof(float)));
    CK(cudaMalloc(&g.d_x_f32,         E * sizeof(float)));
    CK(cudaMalloc(&g.d_x_q8,          (E / 32) * sizeof(block_q8_1)));
    CK(cudaMalloc(&g.d_shortcut_f32,  E * sizeof(float)));
    CK(cudaMalloc(&g.d_shortcut_q8,   (E / 32) * sizeof(block_q8_1)));
    CK(cudaMalloc(&g.d_qkv_packed,    9264 * sizeof(float)));
    CK(cudaMalloc(&g.d_v_extra,       2304 * sizeof(float)));
    CK(cudaMalloc(&g.d_mqa_part_m,    16 * kMqaSplits * sizeof(float)));
    CK(cudaMalloc(&g.d_mqa_part_l,    16 * kMqaSplits * sizeof(float)));
    CK(cudaMalloc(&g.d_mqa_part_o,    16 * kMqaSplits * 256 * sizeof(float)));
    const size_t mcl_idx = (size_t)(cfg_.max_ctx + 1) / 2;
    CK(cudaMalloc(&g.d_idx_qx_q8,      (size_t)(hp.n_embd / 32) * sizeof(block_q8_1)));
    CK(cudaMalloc(&g.d_idx_q,          (size_t)kIdxHeads * kIdxHeadDim * sizeof(float)));
    CK(cudaMalloc(&g.d_idx_w,          (size_t)kIdxHeads * sizeof(float)));
    CK(cudaMalloc(&g.d_idx_scores,     mcl_idx * sizeof(uint16_t)));
    CK(cudaMalloc(&g.d_idx_hist,       (size_t)kIdxHistBins * sizeof(uint32_t)));
        CK(cudaMalloc(&g.d_idx_cut,        8 * sizeof(int32_t)));
    CK(cudaMalloc(&g.d_idx_sel,        (size_t)kIdxTopK * sizeof(int32_t)));
    CK(cudaMalloc(&g.d_pf_idx_hist,    (size_t)GpuState::kIdxPfSub * kIdxHistBins * sizeof(uint32_t)));
        CK(cudaMalloc(&g.d_pf_idx_cut,     (size_t)GpuState::kIdxPfSub * 8 * sizeof(int32_t)));
    CK(cudaMalloc(&g.d_pf_idx_sel,     (size_t)GpuState::kIdxPfSub * kIdxTopK * sizeof(int32_t)));
    CK(cudaMalloc(&g.d_pf_idx_sel_cnt, (size_t)GpuState::kIdxPfSub * sizeof(int32_t)));
    CK(cudaMalloc(&g.d_pf_sp_part_m,   (size_t)GpuState::kIdxPfSub * GpuState::kIdxPfSplits * 16 * sizeof(float)));
    CK(cudaMalloc(&g.d_pf_sp_part_l,   (size_t)GpuState::kIdxPfSub * GpuState::kIdxPfSplits * 16 * sizeof(float)));
    CK(cudaMalloc(&g.d_pf_sp_part_o,   (size_t)GpuState::kIdxPfSub * GpuState::kIdxPfSplits * 16 * 256 * sizeof(float)));
    CK(cudaMalloc(&g.d_mqa_q_all,     16 * 256 * sizeof(float)));
    CK(cudaMalloc(&g.d_mqa_mlo_loc,   8 * 258 * sizeof(float)));
    CK(cudaMalloc(&g.d_mqa_mlo_rem,   8 * 258 * sizeof(float)));
    CK(cudaMalloc(&g.d_attn_q8,       (2048 / 32) * sizeof(block_q8_1)));
    CK(cudaMalloc(&g.d_proj,          E * sizeof(float)));
    CK(cudaMalloc(&g.d_ffn_mid,       6144 * sizeof(float)));
    CK(cudaMalloc(&g.d_ffn_q8,        (6144 / 32) * sizeof(block_q8_1)));
    CK(cudaMalloc(&g.d_router_logits, hp.n_expert * sizeof(float)));
    CK(cudaMalloc(&g.d_topk_ids,      hp.n_expert_used * sizeof(int32_t)));
    CK(cudaMalloc(&g.d_topk_w,        hp.n_expert_used * sizeof(float)));
    CK(cudaMalloc(&g.d_latent,        hp.moe_latent_size * sizeof(float)));
    CK(cudaMalloc(&g.d_latent_q8,     (hp.moe_latent_size / 32) * sizeof(block_q8_1)));
    CK(cudaMalloc(&g.d_exp_act_q8,    hp.n_expert_used * (2048 / 32) * sizeof(block_q8_1)));
    CK(cudaMalloc(&g.d_shared_out,    E * sizeof(float)));
    CK(cudaMalloc(&g.d_logits,        n_vocab_half * sizeof(float)));
    CK(cudaMalloc(&g.d_arg_part_val,  64 * sizeof(float)));
    CK(cudaMalloc(&g.d_arg_part_idx,  64 * sizeof(int32_t)));
    CK(cudaMalloc(&g.d_max_val,       sizeof(float)));
    CK(cudaMalloc(&g.d_max_idx,       sizeof(int32_t)));
    CK(cudaMalloc(&g.d_tok_in,        sizeof(int32_t)));
    CK(cudaMalloc(&g.d_pos_in,        sizeof(int32_t)));
    CK(cudaMalloc(&g.d_tok_out,       sizeof(int32_t)));
    CK(cudaMalloc(&g.d_miss_log,      GpuState::kMissCap * sizeof(int32_t)));
    CK(cudaMalloc(&g.d_miss_cnt,      sizeof(int32_t)));
    if (r == 0) {
        CK(cudaMalloc(&g.d_used_exps, 3 * 29 * 10 * sizeof(int32_t)));
        CK(cudaMemsetAsync(g.d_used_exps, 0xFF, 3 * 29 * 10 * sizeof(int32_t), g.stream));
    }
    CK(cudaMemsetAsync(g.d_miss_cnt, 0, sizeof(int32_t), g.stream));

    g.tp.use_fp16 = cfg_.use_fp16_ar;
    CK(cudaMalloc(&g.tp.my_buf, TpNvlinkState::kRingSlots * TpNvlinkState::kSlotFloats * sizeof(float)));
    CK(cudaMalloc(&g.tp.my_flag, sizeof(uint32_t)));
    CK(cudaMalloc(&g.tp.d_step, sizeof(uint32_t)));
    CK(cudaMalloc(&g.tp.my_argmax, sizeof(uint2)));
    CK(cudaMemsetAsync(const_cast<uint32_t *>(g.tp.my_flag), 0, sizeof(uint32_t), g.stream));
    CK(cudaMemsetAsync(g.tp.d_step, 0, sizeof(uint32_t), g.stream));

    if (cublasCreate(&g.cublas) != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cublasCreate failed on gpu %d\n", r);
        std::exit(1);
    }
    cublasSetStream(g.cublas, g.stream);
    cublasSetMathMode(g.cublas, CUBLAS_TENSOR_OP_MATH);

    CK(cudaStreamCreateWithFlags(&g.copy_stream, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&g.ev_cnt_ready, cudaEventDisableTiming));
    for (int b = 0; b < GpuState::kColdStageBufs; ++b) {
        CK(cudaEventCreateWithFlags(&g.ev_copy_done[b], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&g.ev_comp_done[b], cudaEventDisableTiming));
        CK(cudaMalloc(&g.d_cold_stage[b], (size_t)GpuState::kColdStagePairs * 2ull * 835584ull));
        CK(cudaMalloc(&g.d_staged_exps[b], (size_t)GpuState::kColdStagePairs * sizeof(int32_t)));
    }
    configure_prefill_kernel_attrs();
    CK(cudaHostAlloc(&g.h_pf_exp_cnt, 512ull * sizeof(int32_t), cudaHostAllocDefault));

    const size_t PF = GpuState::kPrefillChunk;
    CK(cudaMalloc(&g.d_w_f16,         9264ull * 3072ull * sizeof(half)));
    CK(cudaMalloc(&g.d_pf_streams,    PF * 3ull * 3072ull * sizeof(float)));
    CK(cudaMalloc(&g.d_pf_x_f16,      PF * 6144ull * sizeof(half)));
    CK(cudaMalloc(&g.d_pf_short_f16,  PF * 3072ull * sizeof(half)));
    CK(cudaMalloc(&g.d_pf_proj,       PF * 3072ull * sizeof(float)));
    CK(cudaMalloc(&g.d_pf_topk_ids,   PF * 10ull * sizeof(int32_t)));
    CK(cudaMalloc(&g.d_pf_topk_w,     PF * 10ull * sizeof(float)));
    CK(cudaMalloc(&g.d_pf_exp_cnt,    512ull * sizeof(int32_t)));
    CK(cudaMalloc(&g.d_pf_exp_off,    513ull * sizeof(int32_t)));
    CK(cudaMalloc(&g.d_pf_exp_cur,    512ull * sizeof(int32_t)));
    CK(cudaMalloc(&g.d_pf_bucket_tok, PF * 10ull * sizeof(int32_t)));
    CK(cudaMalloc(&g.d_pf_bucket_w,   PF * 10ull * sizeof(float)));
    CK(cudaMalloc(&g.d_pf_toks,       PF * sizeof(int32_t)));
    CK(cudaMalloc(&g.d_pf_ar_buf,     PF * 3072ull * sizeof(half)));

    // Single aliased arena for disjoint Attn vs FFN/MoE intermediates (saves ~105 MiB/GPU!)
    auto align256 = [](size_t x) { return (x + 255ull) & ~255ull; };
    const size_t sz_qkv     = align256(PF * 9264ull * sizeof(float));
    const size_t sz_v_extra = align256(PF * 2304ull * sizeof(float));
    const size_t sz_conv    = align256(PF * 8448ull * sizeof(float));
    const size_t sz_gdp     = align256(PF * 768ull  * sizeof(float));
    const size_t sz_attn    = sz_qkv + sz_v_extra + sz_conv + sz_gdp;

    const size_t sz_fmid    = align256(PF * 6144ull * sizeof(float));
    const size_t sz_eact    = align256(PF * 10ull * 2048ull * sizeof(half));
    const size_t sz_router  = align256(PF * 512ull  * sizeof(float));
    const size_t sz_lat     = align256(PF * 768ull  * sizeof(float));
    const size_t sz_lat_f16 = align256(PF * 768ull  * sizeof(half));
    const size_t sz_moe     = sz_fmid + sz_eact + sz_router + sz_lat + sz_lat_f16;

    CK(cudaMalloc(&g.d_pf_arena, std::max(sz_attn, sz_moe)));
    uint8_t * pa = g.d_pf_arena;
    g.d_pf_qkv      = reinterpret_cast<float *>(pa);
    g.d_pf_v_extra  = reinterpret_cast<float *>(pa + sz_qkv);
    g.d_pf_conv_out = reinterpret_cast<float *>(pa + sz_qkv + sz_v_extra);
    g.d_pf_gdp_raw  = reinterpret_cast<float *>(pa + sz_qkv + sz_v_extra + sz_conv);

    uint8_t * pm = g.d_pf_arena;
    g.d_pf_ffn_mid     = reinterpret_cast<float *>(pm);
    g.d_pf_exp_act_f16 = reinterpret_cast<half  *>(pm + sz_fmid);
    g.d_pf_router      = reinterpret_cast<float *>(pm + sz_fmid + sz_eact);
    g.d_pf_latent      = reinterpret_cast<float *>(pm + sz_fmid + sz_eact + sz_router);
    g.d_pf_latent_f16  = reinterpret_cast<half  *>(pm + sz_fmid + sz_eact + sz_router + sz_lat);

    CK(cudaStreamSynchronize(g.stream));
}

void NemoEngine::reset_state() {
    const auto & hp = gguf_.hparams();
    const int h_local = hp.ssm_n_group / 2;
    const int ch_local = h_local * (hp.ssm_d_state + hp.ssm_r * (hp.ssm_d_state + 64));
    for (int r = 0; r < 2; ++r) {
        GpuState & g = gpu_[r];
        CK(cudaSetDevice(g.device));
        for (int il = 0; il < hp.n_layer; ++il) {
            if (g.conv_state[il]) CK(cudaMemsetAsync(g.conv_state[il], 0, (size_t)ch_local * 3 * sizeof(float), g.stream));
            if (g.ssm_state[il])  CK(cudaMemsetAsync(g.ssm_state[il],  0, (size_t)h_local * 64 * 128 * sizeof(float), g.stream));
        }
        CK(cudaMemsetAsync(g.d_miss_cnt, 0, sizeof(int32_t), g.stream));
        if (r == 0 && g.d_used_exps) CK(cudaMemsetAsync(g.d_used_exps, 0xFF, 3 * 29 * 10 * sizeof(int32_t), g.stream));
        CK(cudaStreamSynchronize(g.stream));
    }
}

void NemoEngine::build_decode_ops(GpuState & g) {
    const auto & hp = gguf_.hparams();
    const int E = hp.n_embd;
    const int h_local = hp.ssm_n_group / 2;
    const int v_ssm = 64;
    const int n_vocab_half = hp.n_vocab / 2;
    auto * xq = reinterpret_cast<block_q8_1 *>(g.d_x_q8);
    auto * sq = reinterpret_cast<block_q8_1 *>(g.d_shortcut_q8);
    auto * aq = reinterpret_cast<block_q8_1 *>(g.d_attn_q8);
    auto * fq = reinterpret_cast<block_q8_1 *>(g.d_ffn_q8);
    auto * lq = reinterpret_cast<block_q8_1 *>(g.d_latent_q8);
    auto * eq = reinterpret_cast<block_q8_1 *>(g.d_exp_act_q8);
    const size_t smem_E = (size_t)E * sizeof(float);

    embed_init_streams_kernel<<<(E + 255) / 256, 256, 0, g.stream>>>(
        reinterpret_cast<const block_q6_K *>(g.tok_embd_dev), g.d_tok_in, g.d_streams, E);

    for (int il = 0; il < hp.n_layer; ++il) {
        const auto & lw = g.layers[il];

        if (lw.has_moe_ffn) {
            // Dual HC read in 1 launch (reads streams ONCE for attn_norm & pre_exp_norm!)
            hc_read_dual_rmsnorm_kernel<<<1, 512, smem_E * 2, g.stream>>>(
                g.d_streams,
                lw.hc_attn_read, lw.attn_norm, xq,
                lw.hc_moe_read,  lw.ffn_pre_exp_norm, g.d_shortcut_f32, sq,
                hp.norm_rms_eps, E);
        } else {
            hc_read_rmsnorm_kernel<<<1, 512, smem_E, g.stream>>>(
                g.d_streams, lw.hc_attn_read, lw.attn_norm, g.d_x_f32, xq, hp.norm_rms_eps, E);
        }

        if (lw.is_mqa) {
            const int q_half = 8 * 256;
            launch_gemv_dispatch(GGML_T_Q4_K, lw.w_packed_q4k, xq, g.d_qkv_packed, lw.packed_rows, E, nullptr, g.stream);
            const float * q_p = g.d_qkv_packed + lw.off_q;
            const float * k_p = g.d_qkv_packed + lw.off_k;
            const float * v_p = lw.wv_packed ? (g.d_qkv_packed + lw.off_v) : g.d_v_extra;
            if (!lw.wv_packed) {
                launch_gemv_dispatch(lw.wv_type, lw.wv_extra, xq, g.d_v_extra, 256, E, nullptr, g.stream);
            }
            mqa_kv_store_hybrid_kernel<<<1, dim3(32, 8), 0, g.stream>>>(
                k_p, v_p,
                reinterpret_cast<KvEntryQ8 *>(g.kv_ddr[il]),
                g.k_qs_hot[il], g.k_sc_hot[il], g.v_qs_hot[il], g.v_sc_hot[il],
                g.d_pos_in, g.rank);
            const float * idx_k_p = g.d_qkv_packed + lw.off_idx_k;
            idx_k_norm_store_decode_kernel<<<1, 128, 0, g.stream>>>(
                idx_k_p, lw.idx_k_norm_w, lw.idx_k_norm_b,
                g.idx_k_qs[il], g.idx_k_sc[il], g.d_pos_in, g.rank, hp.norm_eps);
            if (cfg_.use_indexer) {
                idx_q_ln_q8_and_proj_decode_kernel<<<1, 256, 0, g.stream>>>(
                    g.d_x_f32, lw.idx_q_norm_w, lw.idx_q_norm_b, lw.idx_proj,
                    reinterpret_cast<block_q8_1 *>(g.d_idx_qx_q8), g.d_idx_w, E, hp.norm_eps);
                launch_gemv_dispatch(GGML_T_Q4_K, lw.idx_wq, reinterpret_cast<const block_q8_1 *>(g.d_idx_qx_q8), g.d_idx_q, 512, E, nullptr, g.stream);
                CK(cudaMemsetAsync(g.d_idx_hist, 0, (size_t)kIdxHistBins * sizeof(uint32_t), g.stream));
                idx_score_hist1_decode_kernel<<<256, 256, 0, g.stream>>>(
                    g.d_idx_q, g.d_idx_w, g.idx_k_qs[il], g.idx_k_sc[il],
                    g.d_idx_scores, g.d_idx_hist, g.d_pos_in, g.rank);
                // Scatter Q BEFORE the single NVLink barrier -> saves 1 full barrier/layer!
                mqa_q_scatter_nobarrier_kernel<<<1, 256, 0, g.stream>>>(q_p, g.d_mqa_q_all, g.peer_mqa_q_all, g.rank);
                tp_nvlink_barrier_kernel<<<1, 1, 0, g.stream>>>(g.tp.my_flag, g.tp.peer_flag, g.tp.d_step);
                idx_hist1_cut_kernel<<<1, 256, 0, g.stream>>>(
                    g.d_idx_hist, g.peer_idx_hist, g.d_idx_cut, g.d_pos_in, g.rank);
                idx_collect_sel_decode_kernel<<<128, 256, 0, g.stream>>>(
                    g.d_idx_scores, g.d_idx_cut, g.d_idx_sel, g.d_pos_in, g.rank);
            } else {
                mqa_q_exchange_kernel<<<1, 256, 0, g.stream>>>(q_p, g.d_mqa_q_all, g.peer_mqa_q_all, g.tp.my_flag, g.tp.peer_flag, g.tp.d_step, g.rank);
            }
            mqa_attn_sparse_exact_splitk_kernel<kSparseDecSplits><<<kSparseDecSplits, dim3(32, 8), 0, g.stream>>>(
                g.d_mqa_q_all,
                reinterpret_cast<const KvEntryQ8 *>(g.kv_ddr[il]),
                g.k_qs_hot[il], g.k_sc_hot[il], g.v_qs_hot[il], g.v_sc_hot[il],
                g.d_idx_sel, g.d_idx_cut,
                g.d_mqa_part_m, g.d_mqa_part_l, g.d_mqa_part_o, g.d_pos_in, g.rank, cfg_.use_indexer);
            mqa_local_merge_exchange_kernel<kSparseDecSplits><<<16, 256, 0, g.stream>>>(
                g.d_mqa_part_m, g.d_mqa_part_l, g.d_mqa_part_o, g.d_mqa_mlo_loc, g.peer_mqa_mlo_rem, g.rank);
            tp_nvlink_barrier_kernel<<<1, 1, 0, g.stream>>>(g.tp.my_flag, g.tp.peer_flag, g.tp.d_step);
            mqa_final_merge_q8_kernel<<<8, 256, 0, g.stream>>>(g.d_mqa_mlo_loc, g.d_mqa_mlo_rem, aq);
            launch_gemv_dispatch(GGML_T_Q4_K, lw.wo, aq, g.d_proj, E, q_half, nullptr, g.stream);
        } else {
            // SINGLE packed Q4_K GEMV launch for Q+K+(V)+G+Alpha+Beta!
            launch_gemv_dispatch(GGML_T_Q4_K, lw.w_packed_q4k, xq, g.d_qkv_packed, lw.packed_rows, E, nullptr, g.stream);
            const float * q_p  = g.d_qkv_packed + lw.off_q;
            const float * k_p  = g.d_qkv_packed + lw.off_k;
            const float * v_p  = lw.wv_packed ? (g.d_qkv_packed + lw.off_v) : g.d_v_extra;
            const float * g_p  = g.d_qkv_packed + lw.off_g;
            const float * al_p = g.d_qkv_packed + lw.off_alpha;
            const float * be_p = g.d_qkv_packed + lw.off_beta;
            if (!lw.wv_packed) {
                launch_gemv_dispatch(lw.wv_type, lw.wv_extra, xq, g.d_v_extra, hp.ssm_r * h_local * v_ssm, E, nullptr, g.stream);
            }
            gdp_fused_step_q8_kernel<<<h_local, dim3(32, 8), 0, g.stream>>>(
                q_p, k_p, v_p, g_p, al_p, be_p,
                lw.ssm_a, lw.ssm_dt_b, lw.ssm_norm, lw.conv_w,
                g.conv_state[il], g.ssm_state[il], aq,
                h_local, hp.norm_rms_eps, hp.ssm_decay_min);
            const int o_half = h_local * v_ssm;
            launch_gemv_dispatch(GGML_T_Q4_K, lw.wo, aq, g.d_proj, E, o_half, nullptr, g.stream);
        }

        // Fused NVLink AllReduce + HC Write Mix!
        launch_allreduce_hc_write(g, g.d_proj, lw.hc_attn_mix, lw.hc_attn_write, E);

        if (lw.has_dense_ffn) {
            const int ff_half = hp.n_ff[il] / 2;
            hc_read_rmsnorm_kernel<<<1, 512, smem_E, g.stream>>>(
                g.d_streams, lw.hc_ffn_read, lw.ffn_norm, nullptr, xq, hp.norm_rms_eps, E);
            launch_gemv_dispatch(GGML_T_Q4_K, lw.ffn_up, xq, g.d_ffn_mid, ff_half, E, nullptr, g.stream);
            relu_clamp_sqr_q8_kernel<<<(ff_half / 32 + 3) / 4, dim3(32, 4), 0, g.stream>>>(g.d_ffn_mid, fq, ff_half);
            launch_gemv_dispatch(GGML_T_Q6_K, lw.ffn_down, fq, g.d_proj, E, ff_half, nullptr, g.stream);
            launch_allreduce_hc_write(g, g.d_proj, lw.hc_ffn_mix, lw.hc_ffn_write, E);
        } else if (lw.has_moe_ffn) {
            const int sh_half = hp.n_ff_exp[il] / 2;
            const int d_lat = hp.moe_latent_size;

            hc_read_rmsnorm_kernel<<<1, 512, smem_E, g.stream>>>(
                g.d_streams, lw.hc_ffn_read, lw.ffn_norm, nullptr, xq, hp.norm_rms_eps, E);

            if (cfg_.f16_router) {
                gemv_f16_kernel<4><<<(hp.n_expert + 3) / 4, dim3(32, 4), 0, g.stream>>>(
                    reinterpret_cast<const half *>(lw.ffn_gate_inp), g.d_shortcut_f32, g.d_router_logits, hp.n_expert, E);
            } else {
                gemv_f32_kernel<4><<<(hp.n_expert + 3) / 4, dim3(32, 4), 0, g.stream>>>(
                    reinterpret_cast<const float *>(lw.ffn_gate_inp), g.d_shortcut_f32, g.d_router_logits, hp.n_expert, E);
            }
            router_top10_kernel<<<1, 256, 0, g.stream>>>(
                g.d_router_logits, lw.ffn_exp_probs_b, g.d_topk_ids, g.d_topk_w, hp.expert_w_scale);

            launch_gemv_dispatch(GGML_T_Q4_K, lw.ffn_latent_down, sq, g.d_latent, d_lat, E, nullptr, g.stream);
            quantize_q8_1_kernel<<<(d_lat / 32 + 3) / 4, dim3(32, 4), 0, g.stream>>>(g.d_latent, lq, d_lat);

            moe_mxfp4_up_act_q8_kernel<<<dim3(sh_half / 32, hp.n_expert_used), dim3(32, 8), 0, g.stream>>>(
                g.exp_vram_pool, g.exp_cold_dev,
                g.d_slot_map + (size_t)(lw.moe_idx * 2 + 0) * hp.n_expert,
                g.d_topk_ids, lq, eq,
                g.d_miss_log, g.d_miss_cnt, g.d_used_exps, lw.moe_idx, GpuState::kMissCap,
                g.slot_stride, sh_half, d_lat);
            moe_mxfp4_down_reduce_kernel<<<(d_lat + 3) / 4, dim3(32, 4), 0, g.stream>>>(
                g.exp_vram_pool, g.exp_cold_dev,
                g.d_slot_map + (size_t)(lw.moe_idx * 2 + 1) * hp.n_expert,
                g.d_topk_ids, g.d_topk_w, eq, g.d_latent,
                g.d_miss_log, g.d_miss_cnt, lw.moe_idx, GpuState::kMissCap,
                g.slot_stride, d_lat, sh_half, hp.n_expert_used);

            launch_allreduce(g, g.d_latent, d_lat);
            rms_norm_q8_kernel<<<1, 256, d_lat * sizeof(float), g.stream>>>(
                g.d_latent, lw.ffn_routed_norm, nullptr, lq, hp.norm_rms_eps, d_lat);

            launch_gemv_dispatch(GGML_T_Q4_K, lw.ffn_up_shexp, xq, g.d_ffn_mid, sh_half, E, nullptr, g.stream);
            relu_clamp_sqr_q8_kernel<<<(sh_half / 32 + 3) / 4, dim3(32, 4), 0, g.stream>>>(g.d_ffn_mid, fq, sh_half);
            launch_gemv_dispatch(lw.shexp_down_type, lw.ffn_down_shexp, fq, g.d_shared_out, E, sh_half, nullptr, g.stream);

            // TP=2 split ffn_latent_up added BEFORE AllReduce(d_shared_out)!
            float * half_out = g.d_shared_out + g.rank * (E / 2);
            launch_gemv_dispatch(GGML_T_Q4_K, lw.ffn_latent_up_half, lq, half_out, E / 2, d_lat, half_out, g.stream);

            launch_allreduce_hc_write(g, g.d_shared_out, lw.hc_ffn_mix, lw.hc_ffn_write, E);
        }
    }

    hc_read_rmsnorm_kernel<<<1, 512, smem_E, g.stream>>>(
        g.d_streams, g.hc_head_read, g.output_norm, (cfg_.n_mtp_draft > 0 ? g.d_x_f32 : nullptr), xq, hp.norm_rms_eps, E);
    launch_gemv_dispatch(GGML_T_Q6_K, g.output_w, xq, g.d_logits, n_vocab_half, E, nullptr, g.stream);
    argmax_shard_stage1_kernel<<<64, 256, 0, g.stream>>>(
        g.d_logits, n_vocab_half, g.rank * n_vocab_half, g.d_arg_part_val, g.d_arg_part_idx);
    argmax_shard_stage2_kernel<<<1, 64, 0, g.stream>>>(
        g.d_arg_part_val, g.d_arg_part_idx, 64, g.d_max_val, g.d_max_idx);
    tp_nvlink_argmax_merge_kernel<<<1, 1, 0, g.stream>>>(
        g.d_max_val, g.d_max_idx, g.tp.my_argmax, g.tp.peer_argmax,
        g.tp.my_flag, g.tp.peer_flag, g.tp.d_step, g.d_tok_out, g.rank);
}

void NemoEngine::worker_loop(int r) {
    GpuState & g = gpu_[r];
    CK(cudaSetDevice(g.device));
    uint64_t seen = 0;
    const int n_vocab_half = gguf_.hparams().n_vocab / 2;

    for (;;) {
        uint64_t seq;
        if ((seq = work_seq_.load(std::memory_order_acquire)) == seen) {
            auto spin_start = std::chrono::steady_clock::now();
            int spin_iters = 0;
            while ((seq = work_seq_.load(std::memory_order_acquire)) == seen) {
                if (stop_workers_.load(std::memory_order_acquire)) return;
                _mm_pause();
                if ((++spin_iters & 1023) == 0) {
                    if (std::chrono::steady_clock::now() - spin_start >= std::chrono::milliseconds(5)) {
                        sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
                        {
                            std::unique_lock<std::mutex> lk(work_mu_);
                            work_cv_.wait(lk, [&] {
                                return work_seq_.load(std::memory_order_seq_cst) != seen ||
                                       stop_workers_.load(std::memory_order_seq_cst);
                            });
                        }
                        sleeping_workers_.fetch_sub(1, std::memory_order_relaxed);
                        seq = work_seq_.load(std::memory_order_acquire);
                        break;
                    }
                }
            }
        }
        if (stop_workers_.load(std::memory_order_acquire)) return;
        seen = seq;

        if (cur_mode_ == 0) {
            CK(cudaMemcpyAsync(g.d_tok_in, &cur_tok_, sizeof(int32_t), cudaMemcpyHostToDevice, g.stream));
            CK(cudaMemcpyAsync(g.d_pos_in, &cur_pos_, sizeof(int32_t), cudaMemcpyHostToDevice, g.stream));
            if (cfg_.enable_lru && r == 0) CK(cudaMemsetAsync(g.d_miss_cnt, 0, sizeof(int32_t), g.stream));
            if (cur_allow_graph_) {
                if (!g.graph_exec) {
                    CK(cudaStreamBeginCapture(g.stream, cudaStreamCaptureModeRelaxed));
                    build_decode_ops(g);
                    CK(cudaStreamEndCapture(g.stream, &g.graph));
                    CK(cudaGraphInstantiate(&g.graph_exec, g.graph, nullptr, nullptr, 0));
                }
                CK(cudaGraphLaunch(g.graph_exec, g.stream));
            } else {
                build_decode_ops(g);
            }
            if (cur_out_logits_) {
                CK(cudaMemcpyAsync(cur_out_logits_ + r * n_vocab_half, g.d_logits,
                                   (size_t)n_vocab_half * sizeof(float), cudaMemcpyDeviceToHost, g.stream));
            }
        } else if (cur_mode_ == 1) {
            CK(cudaMemcpyAsync(g.d_tok_in, &cur_tok_, sizeof(int32_t), cudaMemcpyHostToDevice, g.stream));
            CK(cudaMemcpyAsync(g.d_pos_in, &cur_pos_, sizeof(int32_t), cudaMemcpyHostToDevice, g.stream));
            if (cfg_.enable_lru && r == 0) {
                CK(cudaMemsetAsync(g.d_miss_cnt, 0, sizeof(int32_t), g.stream));
                CK(cudaMemsetAsync(g.d_used_exps + 28 * 10, 0xFF, 10 * sizeof(int32_t), g.stream));
            }
            if (cur_use_prev_mtp_h_) {
                CK(cudaMemcpyAsync(g.d_mtp_h_in, g.d_mtp_h_out, gguf_.hparams().n_embd * sizeof(float), cudaMemcpyDeviceToDevice, g.stream));
            }
            if (cfg_.use_graph) {
                if (!g.graph_exec_mtp) {
                    CK(cudaStreamBeginCapture(g.stream, cudaStreamCaptureModeRelaxed));
                    build_mtp_draft_ops(g);
                    CK(cudaStreamEndCapture(g.stream, &g.graph_mtp));
                    CK(cudaGraphInstantiate(&g.graph_exec_mtp, g.graph_mtp, nullptr, nullptr, 0));
                }
                CK(cudaGraphLaunch(g.graph_exec_mtp, g.stream));
            } else {
                build_mtp_draft_ops(g);
            }
        } else if (cur_mode_ == 2 || cur_mode_ == 3) {
            int T = cur_mode_;
            int32_t pos_arr[3] = {cur_pos_, cur_pos_ + 1, cur_pos_ + 2};
            CK(cudaMemcpyAsync(g.d_tok_in_b, cur_toks_b_, (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream));
            CK(cudaMemcpyAsync(g.d_pos_in_b, pos_arr, (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream));
            if (cfg_.enable_lru && r == 0) {
                CK(cudaMemsetAsync(g.d_miss_cnt, 0, sizeof(int32_t), g.stream));
                CK(cudaMemsetAsync(g.d_used_exps, 0xFF, 3 * 29 * 10 * sizeof(int32_t), g.stream));
            }
            if (cfg_.use_graph) {
                if (T == 2) {
                    if (!g.graph_exec_t2) {
                        CK(cudaStreamBeginCapture(g.stream, cudaStreamCaptureModeRelaxed));
                        build_verify_ops<2>(g);
                        CK(cudaStreamEndCapture(g.stream, &g.graph_t2));
                        CK(cudaGraphInstantiate(&g.graph_exec_t2, g.graph_t2, nullptr, nullptr, 0));
                    }
                    CK(cudaGraphLaunch(g.graph_exec_t2, g.stream));
                } else {
                    if (!g.graph_exec_t3) {
                        CK(cudaStreamBeginCapture(g.stream, cudaStreamCaptureModeRelaxed));
                        build_verify_ops<3>(g);
                        CK(cudaStreamEndCapture(g.stream, &g.graph_t3));
                        CK(cudaGraphInstantiate(&g.graph_exec_t3, g.graph_t3, nullptr, nullptr, 0));
                    }
                    CK(cudaGraphLaunch(g.graph_exec_t3, g.stream));
                }
            } else {
                if (T == 2) build_verify_ops<2>(g);
                else build_verify_ops<3>(g);
            }
        } else if (cur_mode_ == 4) {
            CK(cudaMemcpyAsync(g.d_pf_toks, cur_pf_toks_, (size_t)cur_pf_B_ * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream));
            run_prefill_chunk(g, cur_pf_B_, cur_pos_, cur_pf_logits_);
            if (cur_pf_logits_ && cur_out_logits_) {
                CK(cudaMemcpyAsync(cur_out_logits_ + r * n_vocab_half, g.d_logits,
                                   (size_t)n_vocab_half * sizeof(float), cudaMemcpyDeviceToHost, g.stream));
            }
        }
        CK(cudaStreamSynchronize(g.stream));
        done_cnt_.fetch_add(1, std::memory_order_release);
    }
}

void NemoEngine::handle_misses(int n_tokens_used, bool include_mtp) {
    GpuState & g0 = gpu_[0];
    CK(cudaSetDevice(0));
    const auto & hp = gguf_.hparams();

    int32_t used[3 * 29 * 10];
    const int n_slices = (n_tokens_used > 0) ? std::min(n_tokens_used, 3) : (include_mtp ? 1 : 0);
    if (n_slices > 0) {
        CK(cudaMemcpy(used, g0.d_used_exps, (size_t)n_slices * 29 * 10 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int t = 0; t < n_tokens_used && t < 3; ++t) {
            for (int m = 0; m < 28; ++m) {
                for (int k = 0; k < 10; ++k) {
                    int e = used[t * 290 + m * 10 + k];
                    if (e < 0 || e >= hp.n_expert) continue;
                    for (int is_dn = 0; is_dn < 2; ++is_dn) {
                        int key = (m * 2 + is_dn) * hp.n_expert + e;
                        int slot = g0.h_slot_map[key];
                        if (slot >= 0) g0.slot_last_hit[slot] = step_tick_;
                    }
                }
            }
        }
        if (include_mtp) {
            const int m = 28;
            for (int k = 0; k < 10; ++k) {
                int e = used[m * 10 + k];
                if (e < 0 || e >= hp.n_expert) continue;
                for (int is_dn = 0; is_dn < 2; ++is_dn) {
                    int key = (m * 2 + is_dn) * hp.n_expert + e;
                    int slot = g0.h_slot_map[key];
                    if (slot >= 0) g0.slot_last_hit[slot] = step_tick_;
                }
            }
        }
    }

    int32_t mc = 0;
    CK(cudaMemcpy(&mc, g0.d_miss_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost));
    if (mc <= 0) return;

    int n = std::min(mc, GpuState::kMissCap);
    total_misses_ += (uint64_t)mc;
    std::vector<int32_t> log(n);
    CK(cudaMemcpy(log.data(), g0.d_miss_log, (size_t)n * sizeof(int32_t), cudaMemcpyDeviceToHost));

    std::vector<int32_t> keys;
    keys.reserve(n * 2);
    for (int i = 0; i < n; ++i) {
        int32_t entry = log[i];
        int moe_idx = (entry >> 16) & 0xFF;
        int e       = entry & 0x7FFF;
        // Promote BOTH up and down halves of this expert together!
        for (int is_dn = 0; is_dn < 2; ++is_dn) {
            int key = (moe_idx * 2 + is_dn) * hp.n_expert + e;
            if (g0.h_slot_map[key] < 0) keys.push_back(key);
        }
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    if (keys.empty()) return;

    const size_t stride = g0.slot_stride;
    const int n_vram = g0.n_vram_slots;
    // Zero-memcpy spare-slot LRU swap: D2H victim -> spare, H2D cold -> vram, 1 sync per GPU!
    struct SwapRec { int key; int v_slot; int cold_slot; int spare_slot; int victim_key; };
    SwapRec batch[16];
    int nb_sw = 0;
    const int max_sw = std::min(16, (int)free_cold_slots_.size());
    for (int key : keys) {
        if (nb_sw >= max_sw) break;
        int cold_slot = ~g0.h_slot_map[key];
        if (cold_slot < 0 || cold_slot >= g0.n_cold_cap) continue;

        int v_slot = victim_cursor_;
        uint32_t oldest_t = g0.slot_last_hit[v_slot];
        for (int tries = 1; tries < 256; ++tries) {
            int cand = (victim_cursor_ + tries) % n_vram;
            uint32_t ct = g0.slot_last_hit[cand];
            if (ct < oldest_t) { oldest_t = ct; v_slot = cand; if (ct == 0) break; }
        }
        victim_cursor_ = (v_slot + 1) % n_vram;
        int victim_key = g0.vram_owner[v_slot];
        int spare_slot = free_cold_slots_.back();
        free_cold_slots_.pop_back();
        g0.slot_last_hit[v_slot] = step_tick_;
        batch[nb_sw++] = {key, v_slot, cold_slot, spare_slot, victim_key};
    }
    if (nb_sw == 0) return;

    SlotPatchBatch pb;
    pb.count = 0;
    for (int i = 0; i < nb_sw; ++i) {
        const auto & sr = batch[i];
        pb.keys[pb.count] = sr.key;        pb.vals[pb.count] = sr.v_slot;      ++pb.count;
        pb.keys[pb.count] = sr.victim_key; pb.vals[pb.count] = ~sr.spare_slot; ++pb.count;
    }

    for (int r = 0; r < 2; ++r) {
        GpuState & g = gpu_[r];
        CK(cudaSetDevice(g.device));
        for (int i = 0; i < nb_sw; ++i) {
            const auto & sr = batch[i];
            CK(cudaMemcpyAsync(g.exp_cold_host + (size_t)sr.spare_slot * stride,
                               g.exp_vram_pool + (size_t)sr.v_slot * stride,
                               stride, cudaMemcpyDeviceToHost, g.stream));
            CK(cudaMemcpyAsync(g.exp_vram_pool + (size_t)sr.v_slot * stride,
                               g.exp_cold_host + (size_t)sr.cold_slot * stride,
                               stride, cudaMemcpyHostToDevice, g.stream));
        }
        patch_slot_map_kernel<<<1, 32, 0, g.stream>>>(g.d_slot_map, pb);
    }
    // Update CPU tables while DMA runs asynchronously
    for (int r = 0; r < 2; ++r) {
        GpuState & g = gpu_[r];
        for (int i = 0; i < nb_sw; ++i) {
            const auto & sr = batch[i];
            g.h_slot_map[sr.key] = sr.v_slot;
            g.h_slot_map[sr.victim_key] = ~sr.spare_slot;
            g.vram_owner[sr.v_slot] = sr.key;
            g.slot_last_hit[sr.v_slot] = step_tick_;
        }
    }
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(gpu_[r].device));
        CK(cudaStreamSynchronize(gpu_[r].stream));
    }
    for (int i = 0; i < nb_sw; ++i) {
        free_cold_slots_.push_back(batch[i].cold_slot);
    }
    total_swaps_ += (uint64_t)nb_sw;
}

int32_t NemoEngine::step(int32_t tok, int32_t pos, float * out_logits) {
    cur_tok_ = tok;
    cur_pos_ = pos;
    cur_out_logits_ = out_logits;
    cur_allow_graph_ = cfg_.use_graph;
    cur_mode_ = 0;
    done_cnt_.store(0, std::memory_order_release);
    wake_workers();

    while (done_cnt_.load(std::memory_order_acquire) < 2) {
        _mm_pause();
    }

    int32_t next_tok = 0;
    CK(cudaSetDevice(0));
    CK(cudaMemcpy(&next_tok, gpu_[0].d_tok_out, sizeof(int32_t), cudaMemcpyDeviceToHost));

    ++step_tick_;
    if (cfg_.enable_lru && gpu_[0].n_cold_slots > 0) {
        handle_misses(1, false);
    }
    return next_tok;
}

#include "mtp_impl.inl"
#include "prefill_impl.inl"
