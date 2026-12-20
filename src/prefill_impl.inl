#include "prefill_kernels.cuh"

static void configure_prefill_kernel_attrs() {
    cudaError_t err = cudaFuncSetAttribute(
        mqa_prefill_q8kv_sharded_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)kMqaPrefillSmemBytes);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "cudaFuncSetAttribute(mqa_prefill_q8kv_sharded_kernel, %zu) failed: %s\n",
                     kMqaPrefillSmemBytes, cudaGetErrorString(err));
        std::exit(1);
    }
}


static void dequant_to_f16(uint32_t w_type, const void * w_dev, half * out_f16, int M, int K, cudaStream_t stream) {
    const int n_blocks = (M * K) / 256;
    if (w_type == GGML_T_Q4_K) {
        dequant_q4k_to_f16_kernel<<<(n_blocks + 3) / 4, dim3(32, 4), 0, stream>>>(
            reinterpret_cast<const block_q4_K *>(w_dev), out_f16, n_blocks);
    } else if (w_type == GGML_T_Q6_K) {
        dequant_q6k_to_f16_kernel<<<(n_blocks + 3) / 4, dim3(32, 4), 0, stream>>>(
            reinterpret_cast<const block_q6_K *>(w_dev), out_f16, n_blocks);
    } else if (w_type == GGML_T_F32) {
        const int n = M * K;
        f32_to_f16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const float *>(w_dev), out_f16, n);
    }
}

static void gemm_quant_f16_to_f32(
        GpuState & g,
        uint32_t w_type,
        const void * w_dev,
        const half * x_f16,
        float * y_f32,
        int M, int B, int K,
        float beta = 0.0f,
        int ldc = -1) {
    const half * w_f16 = nullptr;
    if (w_type == GGML_T_F16) {
        w_f16 = reinterpret_cast<const half *>(w_dev);
    } else {
        dequant_to_f16(w_type, w_dev, g.d_w_f16, M, K, g.stream);
        w_f16 = g.d_w_f16;
    }
    const float alpha = 1.0f;
    cublasStatus_t st = cublasGemmEx(
        g.cublas,
        CUBLAS_OP_T, CUBLAS_OP_N,
        M, B, K,
        &alpha,
        w_f16, CUDA_R_16F, K,
        x_f16, CUDA_R_16F, K,
        &beta,
        y_f32, CUDA_R_32F, (ldc > 0 ? ldc : M),
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cublasGemmEx failed: %d (M=%d B=%d K=%d)\n", (int)st, M, B, K);
        std::exit(1);
    }
}

static void launch_pf_ar_f32(GpuState & g, float * buf, int n_elems) {
    f32_to_f16_kernel<<<(n_elems + 255) / 256, 256, 0, g.stream>>>(buf, g.d_pf_ar_buf, n_elems);
    tp_nvlink_barrier_kernel<<<1, 1, 0, g.stream>>>(g.tp.my_flag, g.tp.peer_flag, g.tp.d_step);
    unpack_ar_f32_batch_kernel<<<(n_elems + 255) / 256, 256, 0, g.stream>>>(
        g.d_pf_ar_buf, g.peer_pf_ar_buf, buf, n_elems);
    tp_nvlink_barrier_kernel<<<1, 1, 0, g.stream>>>(g.tp.my_flag, g.tp.peer_flag, g.tp.d_step);
}

static void launch_pf_ar_hc_write(
        GpuState & g, const float * proj, const half * mix_w, const float * write_w, int B, int E) {
    const int n_elems = B * E;
    f32_to_f16_kernel<<<(n_elems + 255) / 256, 256, 0, g.stream>>>(proj, g.d_pf_ar_buf, n_elems);
    tp_nvlink_barrier_kernel<<<1, 1, 0, g.stream>>>(g.tp.my_flag, g.tp.peer_flag, g.tp.d_step);
    unpack_ar_hc_write_batch_kernel<<<B, 256, 0, g.stream>>>(
        g.d_pf_ar_buf, g.peer_pf_ar_buf, g.d_pf_streams, mix_w, write_w, E);
    tp_nvlink_barrier_kernel<<<1, 1, 0, g.stream>>>(g.tp.my_flag, g.tp.peer_flag, g.tp.d_step);
}

void NemoEngine::run_prefill_chunk(GpuState & g, int B, int start_pos, bool do_logits) {
    const auto & hp = gguf_.hparams();
    const int E = hp.n_embd;
    const int n_vocab_half = hp.n_vocab / 2;
    const int q_half = 8 * 256;
    const int h_local = hp.ssm_n_group / 2;
    const int d_ssm = hp.ssm_d_state;
    const int v_ssm = 64;
    const int r_ssm = hp.ssm_r;
    const int ch_local = h_local * (d_ssm + r_ssm * (d_ssm + v_ssm));
    const size_t smem_E = (size_t)E * sizeof(float);

    if (cur_pf_img_dev_[g.rank]) {
        embed_init_streams_mixed_batch_kernel<<<B, 256, 0, g.stream>>>(
            reinterpret_cast<const block_q6_K *>(g.tok_embd_dev), g.d_pf_toks, cur_pf_img_dev_[g.rank], g.d_pf_streams, E);
    } else {
        embed_init_streams_batch_kernel<<<B, 256, 0, g.stream>>>(
            reinterpret_cast<const block_q6_K *>(g.tok_embd_dev), g.d_pf_toks, g.d_pf_streams, E);
    }

    for (int il = 0; il < hp.n_layer; ++il) {
        const auto & lw = g.layers[il];

        if (lw.has_moe_ffn) {
            hc_read_dual_rmsnorm_f16_batch_kernel<<<B, 512, smem_E * 2, g.stream>>>(
                g.d_pf_streams,
                lw.hc_attn_read, lw.attn_norm, g.d_pf_x_f16,
                lw.hc_moe_read,  lw.ffn_pre_exp_norm, g.d_pf_short_f16,
                hp.norm_rms_eps, E);
        } else {
            hc_read_rmsnorm_f16_batch_kernel<<<B, 512, smem_E, g.stream>>>(
                g.d_pf_streams, lw.hc_attn_read, lw.attn_norm, g.d_pf_x_f16, hp.norm_rms_eps, E);
        }

        // Packed Q4_K projection: [B, E] x [packed_rows, E]^T -> [B, packed_rows]
        gemm_quant_f16_to_f32(g, GGML_T_Q4_K, lw.w_packed_q4k, g.d_pf_x_f16, g.d_pf_qkv, lw.packed_rows, B, E);

        if (lw.is_mqa) {
            if (!lw.wv_packed) {
                gemm_quant_f16_to_f32(g, lw.wv_type, lw.wv_extra, g.d_pf_x_f16, g.d_pf_v_extra, 256, B, E);
            }
            mqa_kv_store_batch_hybrid_kernel<<<B, dim3(32, 8), 0, g.stream>>>(
                g.d_pf_qkv, g.d_pf_v_extra, lw.packed_rows, lw.off_k, lw.off_v, lw.wv_packed,
                reinterpret_cast<KvEntryQ8 *>(g.kv_ddr[il]),
                g.k_qs_hot[il], g.k_sc_hot[il], g.v_qs_hot[il], g.v_sc_hot[il],
                start_pos, g.rank);
            idx_k_norm_store_batch_kernel<<<B, 128, 0, g.stream>>>(
                g.d_pf_qkv, lw.packed_rows, lw.off_idx_k,
                lw.idx_k_norm_w, lw.idx_k_norm_b,
                g.idx_k_qs[il], g.idx_k_sc[il], start_pos, g.rank, hp.norm_eps);
            // Reuse unused d_pf_conv_out for q_all [B,16,256] fp16 + mlo_all [B,16,258] fp32
            half * q_all_f16 = reinterpret_cast<half *>(g.d_pf_conv_out);
            float * mlo_all  = g.d_pf_conv_out + (size_t)B * 2048;
            mqa_pack_q_f16_kernel<<<B, 256, 0, g.stream>>>(g.d_pf_qkv, lw.packed_rows, lw.off_q, g.d_pf_ar_buf);
            tp_nvlink_barrier_kernel<<<1, 1, 0, g.stream>>>(g.tp.my_flag, g.tp.peer_flag, g.tp.d_step);
            mqa_unpack_q_all_kernel<<<B, 256, 0, g.stream>>>(g.d_pf_ar_buf, g.peer_pf_ar_buf, q_all_f16, g.rank);
            tp_nvlink_barrier_kernel<<<1, 1, 0, g.stream>>>(g.tp.my_flag, g.tp.peer_flag, g.tp.d_step);
            if (!cfg_.use_indexer || (start_pos + B <= kIdxTopK)) {
                mqa_prefill_q8kv_sharded_kernel<<<(B + 3) / 4, dim3(32, 8), kMqaPrefillSmemBytes, g.stream>>>(
                    q_all_f16, g.k_qs_hot[il], g.k_sc_hot[il], g.v_qs_hot[il], g.v_sc_hot[il],
                    mlo_all, start_pos, B, g.rank);
            } else {
                // Alias dead d_pf_v_extra (18 MiB) for idx_q [B,512] f32 + f16 + idx_w [B,4] f32
                float * pf_idx_q     = g.d_pf_v_extra;                                   // 4.0 MiB max
                half  * pf_idx_q_f16 = reinterpret_cast<half *>(pf_idx_q + (size_t)B * 512); // 2.0 MiB max
                float * pf_idx_w     = reinterpret_cast<float *>(pf_idx_q_f16 + (size_t)B * 512); // 32 KB max
                half  * pf_idx_xln   = g.d_pf_x_f16 + (size_t)B * E; // spare upper half of d_pf_x_f16 [B*6144]
                idx_q_ln_f16_batch_kernel<<<B, 256, 0, g.stream>>>(
                    g.d_pf_x_f16, lw.idx_q_norm_w, lw.idx_q_norm_b, pf_idx_xln, E, hp.norm_eps);
                gemm_quant_f16_to_f32(g, GGML_T_Q4_K, lw.idx_wq, pf_idx_xln, pf_idx_q, 512, B, E);
                f32_to_f16_kernel<<<((size_t)B * 512 + 255) / 256, 256, 0, g.stream>>>(pf_idx_q, pf_idx_q_f16, B * 512);
                idx_proj_w_batch_kernel<<<dim3(B, 4), 256, 0, g.stream>>>(g.d_pf_x_f16, lw.idx_proj, pf_idx_w, B, E);
                // Alias dead tail of d_pf_qkv (starts after B*2816 floats) for [nb<=16, n_local_max] scores
                uint16_t * pf_idx_scores = reinterpret_cast<uint16_t *>(g.d_pf_qkv + (size_t)B * 2816);
                const int n_local_end = (start_pos + B + (1 - g.rank)) >> 1;
                const int pf_sub = ((size_t)64 * (size_t)n_local_end <= 26214400ull) ? 64 : 32;
                for (int b0 = 0; b0 < B; b0 += pf_sub) {
                    const int nb = std::min(pf_sub, B - b0);
                    const int sp0 = start_pos + b0;
                    const int n_local_max = (sp0 + nb + (1 - g.rank)) >> 1;
                    CK(cudaMemsetAsync(g.d_pf_idx_hist, 0, (size_t)nb * kIdxHistBins * sizeof(uint32_t), g.stream));
                    idx_score_hist1_pf_wmma_kernel<<<dim3(64, (nb + 15) / 16), 256, 0, g.stream>>>(
                        pf_idx_q_f16 + (size_t)b0 * 512, pf_idx_w + (size_t)b0 * 4,
                        g.idx_k_qs[il], g.idx_k_sc[il],
                        pf_idx_scores, g.d_pf_idx_hist, sp0, nb, n_local_max, g.rank);
                    tp_nvlink_barrier_kernel<<<1, 1, 0, g.stream>>>(g.tp.my_flag, g.tp.peer_flag, g.tp.d_step);
                    idx_hist1_cut_pf_kernel<<<nb, 256, 0, g.stream>>>(
                        g.d_pf_idx_hist, g.peer_pf_idx_hist, g.d_pf_idx_cut, sp0, g.rank);
                    idx_collect_sel_pf_kernel<<<dim3(64, nb), 256, 0, g.stream>>>(
                        pf_idx_scores, g.d_pf_idx_cut, g.d_pf_idx_sel, sp0, n_local_max, g.rank);
                    mqa_pf_sparse_splitk_kernel<<<dim3(GpuState::kIdxPfSplits, nb), dim3(32, 8), 0, g.stream>>>(
                        q_all_f16,
                        reinterpret_cast<const KvEntryQ8 *>(g.kv_ddr[il]),
                        g.k_qs_hot[il], g.k_sc_hot[il], g.v_qs_hot[il], g.v_sc_hot[il],
                        g.d_pf_idx_sel, g.d_pf_idx_cut,
                        g.d_pf_sp_part_m, g.d_pf_sp_part_l, g.d_pf_sp_part_o,
                        b0, start_pos, g.rank);
                    mqa_pf_sparse_reduce_kernel<<<dim3(nb, 16), 256, 0, g.stream>>>(
                        g.d_pf_sp_part_m, g.d_pf_sp_part_l, g.d_pf_sp_part_o, mlo_all, b0);
                }
            }
            mqa_pack_peer_mlo_kernel<<<B, 256, 0, g.stream>>>(mlo_all, g.d_pf_ar_buf, g.rank);
            tp_nvlink_barrier_kernel<<<1, 1, 0, g.stream>>>(g.tp.my_flag, g.tp.peer_flag, g.tp.d_step);
            mqa_merge_pf_sharded_kernel<<<B, 256, 0, g.stream>>>(mlo_all, g.peer_pf_ar_buf, g.d_pf_x_f16, g.rank);
            tp_nvlink_barrier_kernel<<<1, 1, 0, g.stream>>>(g.tp.my_flag, g.tp.peer_flag, g.tp.d_step);
            gemm_quant_f16_to_f32(g, GGML_T_Q4_K, lw.wo, g.d_pf_x_f16, g.d_pf_proj, E, B, q_half);
        } else {
            if (!lw.wv_packed) {
                const int v_half = r_ssm * h_local * v_ssm;
                gemm_quant_f16_to_f32(g, lw.wv_type, lw.wv_extra, g.d_pf_x_f16, g.d_pf_v_extra, v_half, B, E);
            }
            const int n_tc = (B >= 512) ? 8 : 1;
            conv1d_silu_batch_kernel<<<dim3((ch_local + 255) / 256, n_tc), 256, 0, g.stream>>>(
                g.d_pf_qkv, g.d_pf_v_extra, lw.packed_rows, lw.off_q, lw.off_k, lw.off_v, lw.wv_packed,
                h_local, lw.conv_w, g.conv_state[il], g.d_pf_conv_out, B);
            conv1d_save_state_kernel<<<(ch_local + 255) / 256, 256, 0, g.stream>>>(
                g.d_pf_qkv, g.d_pf_v_extra, lw.packed_rows, lw.off_q, lw.off_k, lw.off_v, lw.wv_packed,
                h_local, g.conv_state[il], B);
            {
                uint8_t * ws = reinterpret_cast<uint8_t *>(g.d_pf_v_extra);
                for (int sub_off = 0; sub_off < B; sub_off += kGdpSubWave) {
                    const int sub_end = std::min(B, sub_off + kGdpSubWave);
                    const int sub_B   = sub_end - sub_off;
                    const int n_ch    = (sub_B + 15) / 16;
                    const size_t sz_W    = (size_t)h_local * n_ch * 48 * 128 * sizeof(half);
                    const size_t sz_Kdec = (size_t)h_local * n_ch * 48 * 128 * sizeof(half);
                    const size_t sz_U    = (size_t)h_local * n_ch * 48 *  64 * sizeof(half);
                    const size_t sz_Qdec = (size_t)h_local * n_ch * 16 * 128 * sizeof(half);
                    const size_t sz_Mq   = (size_t)h_local * n_ch * 16 *  48 * sizeof(half);
                    half  * ws_W    = reinterpret_cast<half  *>(ws);
                    half  * ws_Kdec = reinterpret_cast<half  *>(ws + sz_W);
                    half  * ws_U    = reinterpret_cast<half  *>(ws + sz_W + sz_Kdec);
                    half  * ws_Qdec = reinterpret_cast<half  *>(ws + sz_W + sz_Kdec + sz_U);
                    half  * ws_Mq   = reinterpret_cast<half  *>(ws + sz_W + sz_Kdec + sz_U + sz_Qdec);
                    float * ws_cg   = reinterpret_cast<float *>(ws + sz_W + sz_Kdec + sz_U + sz_Qdec + sz_Mq);

                    gdp_wy_prep_kernel<<<dim3(h_local, n_ch), dim3(32, 8), 0, g.stream>>>(
                        g.d_pf_conv_out, g.d_pf_qkv, lw.packed_rows, lw.off_alpha, lw.off_beta,
                        lw.ssm_a, lw.ssm_dt_b, h_local, hp.ssm_decay_min, sub_off, sub_end, n_ch,
                        ws_W, ws_Kdec, ws_U, ws_Qdec, ws_Mq, ws_cg);
                    gdp_wy_scan_kernel<<<dim3(h_local, 4), dim3(32, 4), 0, g.stream>>>(
                        g.d_pf_qkv, lw.packed_rows, lw.off_g, g.ssm_state[il], g.d_pf_gdp_raw,
                        h_local, sub_off, sub_end, n_ch,
                        ws_W, ws_Kdec, ws_U, ws_Qdec, ws_Mq, ws_cg);
                }
            }
            gdp_rms_norm_f16_batch_kernel<<<B * h_local, 32, 0, g.stream>>>(
                g.d_pf_gdp_raw, lw.ssm_norm, g.d_pf_x_f16, h_local, hp.norm_rms_eps);
            const int o_half = h_local * v_ssm;
            gemm_quant_f16_to_f32(g, GGML_T_Q4_K, lw.wo, g.d_pf_x_f16, g.d_pf_proj, E, B, o_half);
        }

        launch_pf_ar_hc_write(g, g.d_pf_proj, lw.hc_attn_mix, lw.hc_attn_write, B, E);

        if (lw.has_dense_ffn) {
            const int ff_half = hp.n_ff[il] / 2;
            hc_read_rmsnorm_f16_batch_kernel<<<B, 512, smem_E, g.stream>>>(
                g.d_pf_streams, lw.hc_ffn_read, lw.ffn_norm, g.d_pf_x_f16, hp.norm_rms_eps, E);
            gemm_quant_f16_to_f32(g, GGML_T_Q4_K, lw.ffn_up, g.d_pf_x_f16, g.d_pf_ffn_mid, ff_half, B, E);
            relu_clamp_sqr_f16_batch_kernel<<<(B * ff_half + 255) / 256, 256, 0, g.stream>>>(
                g.d_pf_ffn_mid, g.d_pf_x_f16, B * ff_half);
            gemm_quant_f16_to_f32(g, GGML_T_Q6_K, lw.ffn_down, g.d_pf_x_f16, g.d_pf_proj, E, B, ff_half);
            launch_pf_ar_hc_write(g, g.d_pf_proj, lw.hc_ffn_mix, lw.hc_ffn_write, B, E);
        } else if (lw.has_moe_ffn) {
            const int sh_half = hp.n_ff_exp[il] / 2;
            const int d_lat = hp.moe_latent_size;

            hc_read_rmsnorm_f16_batch_kernel<<<B, 512, smem_E, g.stream>>>(
                g.d_pf_streams, lw.hc_ffn_read, lw.ffn_norm, g.d_pf_x_f16, hp.norm_rms_eps, E);

            // Router logits [B, 512] from d_pf_short_f16
            gemm_quant_f16_to_f32(g, cfg_.f16_router ? GGML_T_F16 : GGML_T_F32,
                                  lw.ffn_gate_inp, g.d_pf_short_f16, g.d_pf_router, hp.n_expert, B, E);
            router_top10_batch_kernel<<<B, 256, 0, g.stream>>>(
                g.d_pf_router, lw.ffn_exp_probs_b, g.d_pf_topk_ids, g.d_pf_topk_w, hp.expert_w_scale);
            moe_bucket_build_kernel<<<1, 512, 0, g.stream>>>(
                g.d_pf_topk_ids, g.d_pf_topk_w,
                g.d_pf_exp_cnt, g.d_pf_exp_off, g.d_pf_exp_cur,
                g.d_pf_bucket_tok, g.d_pf_bucket_w, B);
            CK(cudaMemcpyAsync(g.h_pf_exp_cnt, g.d_pf_exp_cnt, 512 * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream));
            CK(cudaEventRecord(g.ev_cnt_ready, g.stream));

            // Latent down [B, 768] from d_pf_short_f16
            gemm_quant_f16_to_f32(g, GGML_T_Q4_K, lw.ffn_latent_down, g.d_pf_short_f16, g.d_pf_latent, d_lat, B, E);
            f32_to_f16_kernel<<<(B * d_lat + 255) / 256, 256, 0, g.stream>>>(
                g.d_pf_latent, g.d_pf_latent_f16, B * d_lat);

            // Run Shared Expert FIRST so d_pf_ffn_mid (50.3 MiB) is free for atomic-free exp_out_f16!
            gemm_quant_f16_to_f32(g, GGML_T_Q4_K, lw.ffn_up_shexp, g.d_pf_x_f16, g.d_pf_ffn_mid, sh_half, B, E);
            relu_clamp_sqr_f16_batch_kernel<<<(B * sh_half + 255) / 256, 256, 0, g.stream>>>(
                g.d_pf_ffn_mid, g.d_pf_x_f16, B * sh_half);
            gemm_quant_f16_to_f32(g, lw.shexp_down_type, lw.ffn_down_shexp, g.d_pf_x_f16, g.d_pf_proj, E, B, sh_half);

            half * d_pf_exp_out_f16 = reinterpret_cast<half *>(g.d_pf_ffn_mid);

            // VRAM-only Register-MXFP4 64x128 Pipelined WMMA UP & Atomic-Free DOWN!
            moe_mxfp4_wmma_up_kernel<false><<<dim3(sh_half / 64, hp.n_expert), dim3(32, 8), 0, g.stream>>>(
                g.exp_vram_pool, nullptr,
                g.d_slot_map + (size_t)(lw.moe_idx * 2 + 0) * hp.n_expert,
                g.d_slot_map + (size_t)(lw.moe_idx * 2 + 1) * hp.n_expert,
                nullptr, g.d_pf_exp_off, g.d_pf_bucket_tok,
                g.d_pf_latent_f16, g.d_pf_exp_act_f16,
                g.slot_stride, sh_half, d_lat);
            moe_mxfp4_wmma_down_kernel<false><<<dim3(d_lat / 64, hp.n_expert), dim3(32, 8), 0, g.stream>>>(
                g.exp_vram_pool, nullptr,
                g.d_slot_map + (size_t)(lw.moe_idx * 2 + 1) * hp.n_expert,
                g.d_slot_map + (size_t)(lw.moe_idx * 2 + 0) * hp.n_expert,
                nullptr, g.d_pf_exp_off,
                g.d_pf_exp_act_f16, d_pf_exp_out_f16,
                g.slot_stride, d_lat, sh_half);

            // Wait for expert counts & stream Cold expert pairs via 4x16 async DMA ring!
            CK(cudaEventSynchronize(g.ev_cnt_ready));
            int32_t cold_list[512];
            int n_cold_act = 0;
            const size_t up_base_k = (size_t)(lw.moe_idx * 2 + 0) * hp.n_expert;
            const size_t dn_base_k = (size_t)(lw.moe_idx * 2 + 1) * hp.n_expert;
            for (int e = 0; e < hp.n_expert; ++e) {
                if (g.h_pf_exp_cnt[e] > 0) {
                    if (g.h_slot_map[up_base_k + e] < 0 || g.h_slot_map[dn_base_k + e] < 0) {
                        cold_list[n_cold_act++] = e;
                    }
                }
            }
            const int max_p = GpuState::kColdStagePairs;
            for (int ci = 0; ci < n_cold_act; ci += max_p) {
                const int n_st = std::min(max_p, n_cold_act - ci);
                const int buf = (ci / max_p) % GpuState::kColdStageBufs;
                if (ci >= GpuState::kColdStageBufs * max_p) {
                    CK(cudaStreamWaitEvent(g.copy_stream, g.ev_comp_done[buf], 0));
                }
                int32_t st_ids[GpuState::kColdStagePairs];
                for (int si = 0; si < n_st; ++si) {
                    const int e = cold_list[ci + si];
                    st_ids[si] = e;
                    const int s_up = g.h_slot_map[up_base_k + e];
                    const int s_dn = g.h_slot_map[dn_base_k + e];
                    if (s_up >= 0) {
                        CK(cudaMemcpyAsync(g.d_cold_stage[buf] + (size_t)(si * 2 + 0) * g.slot_stride,
                                           g.exp_vram_pool + (size_t)s_up * g.slot_stride,
                                           g.slot_stride, cudaMemcpyDeviceToDevice, g.copy_stream));
                    } else {
                        CK(cudaMemcpyAsync(g.d_cold_stage[buf] + (size_t)(si * 2 + 0) * g.slot_stride,
                                           g.exp_cold_host + (size_t)(~s_up) * g.slot_stride,
                                           g.slot_stride, cudaMemcpyHostToDevice, g.copy_stream));
                    }
                    if (s_dn >= 0) {
                        CK(cudaMemcpyAsync(g.d_cold_stage[buf] + (size_t)(si * 2 + 1) * g.slot_stride,
                                           g.exp_vram_pool + (size_t)s_dn * g.slot_stride,
                                           g.slot_stride, cudaMemcpyDeviceToDevice, g.copy_stream));
                    } else {
                        CK(cudaMemcpyAsync(g.d_cold_stage[buf] + (size_t)(si * 2 + 1) * g.slot_stride,
                                           g.exp_cold_host + (size_t)(~s_dn) * g.slot_stride,
                                           g.slot_stride, cudaMemcpyHostToDevice, g.copy_stream));
                    }
                }
                CK(cudaMemcpyAsync(g.d_staged_exps[buf], st_ids, (size_t)n_st * sizeof(int32_t), cudaMemcpyHostToDevice, g.copy_stream));
                CK(cudaEventRecord(g.ev_copy_done[buf], g.copy_stream));

                CK(cudaStreamWaitEvent(g.stream, g.ev_copy_done[buf], 0));
                moe_mxfp4_wmma_up_kernel<true><<<dim3(sh_half / 64, n_st), dim3(32, 8), 0, g.stream>>>(
                    nullptr, g.d_cold_stage[buf],
                    nullptr, nullptr, g.d_staged_exps[buf],
                    g.d_pf_exp_off, g.d_pf_bucket_tok,
                    g.d_pf_latent_f16, g.d_pf_exp_act_f16,
                    g.slot_stride, sh_half, d_lat);
                moe_mxfp4_wmma_down_kernel<true><<<dim3(d_lat / 64, n_st), dim3(32, 8), 0, g.stream>>>(
                    nullptr, g.d_cold_stage[buf],
                    nullptr, nullptr, g.d_staged_exps[buf],
                    g.d_pf_exp_off,
                    g.d_pf_exp_act_f16, d_pf_exp_out_f16,
                    g.slot_stride, d_lat, sh_half);
                CK(cudaEventRecord(g.ev_comp_done[buf], g.stream));
            }
            moe_reduce_latent_kernel<<<B, 256, 0, g.stream>>>(
                g.d_pf_topk_ids, g.d_pf_topk_w, d_pf_exp_out_f16, g.d_pf_latent);
            // Ensure copy_stream is idle before next layer reuses d_cold_stage
            if (n_cold_act > 0) {
                const int n_batches = (n_cold_act + max_p - 1) / max_p;
                const int n_used_bufs = std::min(n_batches, GpuState::kColdStageBufs);
                for (int b = 0; b < n_used_bufs; ++b) {
                    CK(cudaStreamWaitEvent(g.copy_stream, g.ev_comp_done[b], 0));
                }
            }

            launch_pf_ar_f32(g, g.d_pf_latent, B * d_lat);
            rms_norm_f16_batch_kernel<<<B, 256, (size_t)d_lat * sizeof(float), g.stream>>>(
                g.d_pf_latent, lw.ffn_routed_norm, g.d_pf_short_f16, hp.norm_rms_eps, d_lat);

            // Add TP=2 split ffn_latent_up_half BEFORE AllReduce!
            float * half_out = g.d_pf_proj + g.rank * (E / 2);
            gemm_quant_f16_to_f32(g, GGML_T_Q4_K, lw.ffn_latent_up_half, g.d_pf_short_f16, half_out, E / 2, B, d_lat, 1.0f, E);

            launch_pf_ar_hc_write(g, g.d_pf_proj, lw.hc_ffn_mix, lw.hc_ffn_write, B, E);
        }
    }

    if (do_logits) {
        block_q8_1 * xq = reinterpret_cast<block_q8_1 *>(g.d_x_q8);
        hc_read_rmsnorm_kernel<<<1, 512, smem_E, g.stream>>>(
            g.d_pf_streams + (size_t)(B - 1) * 3 * E,
            g.hc_head_read, g.output_norm,
            (cfg_.n_mtp_draft > 0 ? g.d_x_f32 : nullptr), xq, hp.norm_rms_eps, E);
        launch_gemv_dispatch(GGML_T_Q6_K, g.output_w, xq, g.d_logits, n_vocab_half, E, nullptr, g.stream);
        argmax_shard_stage1_kernel<<<64, 256, 0, g.stream>>>(
            g.d_logits, n_vocab_half, g.rank * n_vocab_half, g.d_arg_part_val, g.d_arg_part_idx);
        argmax_shard_stage2_kernel<<<1, 64, 0, g.stream>>>(
            g.d_arg_part_val, g.d_arg_part_idx, 64, g.d_max_val, g.d_max_idx);
        tp_nvlink_argmax_merge_kernel<<<1, 1, 0, g.stream>>>(
            g.d_max_val, g.d_max_idx, g.tp.my_argmax, g.tp.peer_argmax,
            g.tp.my_flag, g.tp.peer_flag, g.tp.d_step, g.d_tok_out, g.rank);
    }
}

int32_t NemoEngine::prefill_mixed_cb(
        const int32_t * toks, int n_toks,
        const float * img_embds, int n_img_embds,
        int32_t start_pos, float * out_logits,
        const std::function<void(int32_t done_rel, int32_t abs_pos)> & on_chunk,
        const std::atomic<bool> * cancel_flag,
        bool * out_cancelled) {
    if (out_cancelled) *out_cancelled = false;
    if (n_toks <= 0) return 0;

    bool has_neg = false;
    if (img_embds && n_img_embds > 0) {
        for (int i = 0; i < n_toks; ++i) {
            if (toks[i] < 0) { has_neg = true; break; }
        }
    }

    float * d_img[2] = {nullptr, nullptr};
    const int E = gguf_.hparams().n_embd;
    if (has_neg) {
        const size_t bytes = (size_t)n_img_embds * (size_t)E * sizeof(float);
        for (int r = 0; r < 2; ++r) {
            CK(cudaSetDevice(gpu_[r].device));
            CK(cudaMalloc(&d_img[r], bytes));
            CK(cudaMemcpy(d_img[r], img_embds, bytes, cudaMemcpyHostToDevice));
            cur_pf_img_dev_[r] = d_img[r];
        }
    } else {
        cur_pf_img_dev_[0] = cur_pf_img_dev_[1] = nullptr;
    }

    int32_t pos = start_pos;
    bool cancelled = false;
    for (int off = 0; off < n_toks; off += GpuState::kPrefillChunk) {
        if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
            cancelled = true;
            break;
        }
        int B = std::min(GpuState::kPrefillChunk, n_toks - off);
        bool is_last = (off + B >= n_toks);
        cur_pf_toks_ = toks + off;
        cur_pf_B_ = B;
        cur_pos_ = pos;
        cur_pf_logits_ = is_last;
        cur_out_logits_ = is_last ? out_logits : nullptr;
        cur_mode_ = 4;
        done_cnt_.store(0, std::memory_order_release);
        wake_workers();
        while (done_cnt_.load(std::memory_order_acquire) < 2) _mm_pause();
        pos += B;
        if (on_chunk) on_chunk(off + B, pos);
    }

    cur_pf_img_dev_[0] = cur_pf_img_dev_[1] = nullptr;
    for (int r = 0; r < 2; ++r) {
        if (d_img[r]) {
            CK(cudaSetDevice(gpu_[r].device));
            CK(cudaFree(d_img[r]));
        }
    }
    if (cancelled) {
        if (out_cancelled) *out_cancelled = true;
        return 0;
    }
    int32_t next_tok = 0;
    CK(cudaSetDevice(0));
    CK(cudaMemcpy(&next_tok, gpu_[0].d_tok_out, sizeof(int32_t), cudaMemcpyDeviceToHost));
    return next_tok;
}

int32_t NemoEngine::prefill_mixed(const int32_t * toks, int n_toks, const float * img_embds, int n_img_embds, int32_t start_pos, float * out_logits) {
    return prefill_mixed_cb(toks, n_toks, img_embds, n_img_embds, start_pos, out_logits, nullptr, nullptr, nullptr);
}

void NemoEngine::capture_gdp_snapshot(int32_t pos, GdpSnapshot & out) {
    const auto & hp = gguf_.hparams();
    const int h_local = hp.ssm_n_group / 2;
    const int d_ssm = hp.ssm_d_state;
    const int v_ssm = 64;
    const int r_ssm = hp.ssm_r;
    const size_t ch_local = (size_t)h_local * (d_ssm + r_ssm * (d_ssm + v_ssm));
    const size_t conv_cnt = ch_local * 3;
    const size_t ssm_cnt  = (size_t)h_local * v_ssm * d_ssm;

    int n_gdp = 0;
    for (int il = 0; il < hp.n_layer; ++il) {
        if (!gpu_[0].layers[il].is_mqa) ++n_gdp;
    }
    out.pos = pos;
    for (int r = 0; r < 2; ++r) {
        GpuState & g = gpu_[r];
        out.conv[r].resize((size_t)n_gdp * conv_cnt);
        out.ssm[r].resize((size_t)n_gdp * ssm_cnt);
        CK(cudaSetDevice(g.device));
        size_t off_c = 0, off_s = 0;
        for (int il = 0; il < hp.n_layer; ++il) {
            if (g.layers[il].is_mqa) continue;
            CK(cudaMemcpyAsync(out.conv[r].data() + off_c, g.conv_state[il],
                               conv_cnt * sizeof(float), cudaMemcpyDeviceToHost, g.stream));
            CK(cudaMemcpyAsync(out.ssm[r].data() + off_s, g.ssm_state[il],
                               ssm_cnt * sizeof(float), cudaMemcpyDeviceToHost, g.stream));
            off_c += conv_cnt;
            off_s += ssm_cnt;
        }
    }
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(gpu_[r].device));
        CK(cudaStreamSynchronize(gpu_[r].stream));
    }
}

void NemoEngine::restore_gdp_snapshot(const GdpSnapshot & in) {
    const auto & hp = gguf_.hparams();
    const int h_local = hp.ssm_n_group / 2;
    const int d_ssm = hp.ssm_d_state;
    const int v_ssm = 64;
    const int r_ssm = hp.ssm_r;
    const size_t ch_local = (size_t)h_local * (d_ssm + r_ssm * (d_ssm + v_ssm));
    const size_t conv_cnt = ch_local * 3;
    const size_t ssm_cnt  = (size_t)h_local * v_ssm * d_ssm;

    for (int r = 0; r < 2; ++r) {
        GpuState & g = gpu_[r];
        CK(cudaSetDevice(g.device));
        size_t off_c = 0, off_s = 0;
        for (int il = 0; il < hp.n_layer; ++il) {
            if (g.layers[il].is_mqa) continue;
            CK(cudaMemcpyAsync(g.conv_state[il], in.conv[r].data() + off_c,
                               conv_cnt * sizeof(float), cudaMemcpyHostToDevice, g.stream));
            CK(cudaMemcpyAsync(g.ssm_state[il], in.ssm[r].data() + off_s,
                               ssm_cnt * sizeof(float), cudaMemcpyHostToDevice, g.stream));
            off_c += conv_cnt;
            off_s += ssm_cnt;
        }
    }
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(gpu_[r].device));
        CK(cudaStreamSynchronize(gpu_[r].stream));
    }
}

void NemoEngine::capture_kv_snapshot(int32_t n_pos, KvSnapshot & out) {
    const auto & hp = gguf_.hparams();
    const int ihd = kIdxHeadDim;
    const int ins = ihd / 32;
    int n_mqa = 0;
    for (int il = 0; il < hp.n_layer; ++il) {
        if (gpu_[0].layers[il].is_mqa) ++n_mqa;
    }
    out.n_pos = n_pos;
    for (int r = 0; r < 2; ++r) {
        GpuState & g = gpu_[r];
        const size_t n_local = (size_t)((n_pos + (1 - r)) / 2);
        const size_t kv_bytes = n_local * sizeof(KvEntryQ8);
        const size_t iq_cnt = n_local * ihd;
        const size_t is_cnt = n_local * ins;
        out.kv_ddr[r].resize((size_t)n_mqa * kv_bytes);
        out.idx_k_qs[r].resize((size_t)n_mqa * iq_cnt);
        out.idx_k_sc[r].resize((size_t)n_mqa * is_cnt);
        if (n_local == 0) continue;
        CK(cudaSetDevice(g.device));
        size_t okv = 0, oiq = 0, ois = 0;
        for (int il = 0; il < hp.n_layer; ++il) {
            if (!g.layers[il].is_mqa) continue;
            std::memcpy(out.kv_ddr[r].data() + okv, g.kv_ddr_host[il], kv_bytes);
            CK(cudaMemcpyAsync(out.idx_k_qs[r].data() + oiq, g.idx_k_qs[il], iq_cnt * sizeof(int8_t), cudaMemcpyDeviceToHost, g.stream));
            CK(cudaMemcpyAsync(out.idx_k_sc[r].data() + ois, g.idx_k_sc[il], is_cnt * sizeof(uint16_t), cudaMemcpyDeviceToHost, g.stream));
            okv += kv_bytes; oiq += iq_cnt; ois += is_cnt;
        }
    }
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(gpu_[r].device));
        CK(cudaStreamSynchronize(gpu_[r].stream));
    }
}

void NemoEngine::restore_kv_snapshot(const KvSnapshot & in) {
    const auto & hp = gguf_.hparams();
    const int ihd = kIdxHeadDim;
    const int ins = ihd / 32;
    const size_t hot = (size_t)GpuState::kHotKvLocal;
    std::vector<int8_t> h_kq(hot * 256), h_vq(hot * 256);
    std::vector<uint16_t> h_ks(hot * 8), h_vs(hot * 8);
    for (int r = 0; r < 2; ++r) {
        GpuState & g = gpu_[r];
        const size_t n_local = (size_t)((in.n_pos + (1 - r)) / 2);
        const size_t kv_bytes = n_local * sizeof(KvEntryQ8);
        const size_t iq_cnt = n_local * ihd;
        const size_t is_cnt = n_local * ins;
        if (n_local == 0) continue;
        CK(cudaSetDevice(g.device));
        size_t okv = 0, oiq = 0, ois = 0;
        const size_t keep = std::min(n_local, hot);
        const size_t start_j = n_local - keep;
        for (int il = 0; il < hp.n_layer; ++il) {
            if (!g.layers[il].is_mqa) continue;
            std::memcpy(g.kv_ddr_host[il], in.kv_ddr[r].data() + okv, kv_bytes);
            CK(cudaMemcpyAsync(g.idx_k_qs[il], in.idx_k_qs[r].data() + oiq, iq_cnt * sizeof(int8_t), cudaMemcpyHostToDevice, g.stream));
            CK(cudaMemcpyAsync(g.idx_k_sc[il], in.idx_k_sc[r].data() + ois, is_cnt * sizeof(uint16_t), cudaMemcpyHostToDevice, g.stream));
            // Unpack last keep entries into planar Hot VRAM ring
            const auto * src_e = reinterpret_cast<const KvEntryQ8 *>(in.kv_ddr[r].data() + okv);
            for (size_t k = 0; k < keep; ++k) {
                const size_t dst = (start_j + k) & (hot - 1);
                const KvEntryQ8 & e = src_e[start_j + k];
                std::memcpy(h_kq.data() + dst * 256, e.k_qs, 256);
                std::memcpy(h_vq.data() + dst * 256, e.v_qs, 256);
                std::memcpy(h_ks.data() + dst * 8, e.k_sc, 8 * sizeof(uint16_t));
                std::memcpy(h_vs.data() + dst * 8, e.v_sc, 8 * sizeof(uint16_t));
            }
            CK(cudaMemcpyAsync(g.k_qs_hot[il], h_kq.data(), hot * 256, cudaMemcpyHostToDevice, g.stream));
            CK(cudaMemcpyAsync(g.v_qs_hot[il], h_vq.data(), hot * 256, cudaMemcpyHostToDevice, g.stream));
            CK(cudaMemcpyAsync(g.k_sc_hot[il], h_ks.data(), hot * 8 * sizeof(uint16_t), cudaMemcpyHostToDevice, g.stream));
            CK(cudaMemcpyAsync(g.v_sc_hot[il], h_vs.data(), hot * 8 * sizeof(uint16_t), cudaMemcpyHostToDevice, g.stream));
            CK(cudaStreamSynchronize(g.stream));
            okv += kv_bytes; oiq += iq_cnt; ois += is_cnt;
        }
    }
}

int32_t NemoEngine::prefill(const int32_t * toks, int n_toks, int32_t start_pos, float * out_logits) {
    if (n_toks <= 0) return 0;
    const int n_vocab_half = gguf_.hparams().n_vocab / 2;
    int32_t pos = start_pos;
    for (int off = 0; off < n_toks; off += GpuState::kPrefillChunk) {
        int B = std::min(GpuState::kPrefillChunk, n_toks - off);
        bool is_last = (off + B >= n_toks);
        cur_pf_toks_ = toks + off;
        cur_pf_B_ = B;
        cur_pos_ = pos;
        cur_pf_logits_ = is_last;
        cur_out_logits_ = is_last ? out_logits : nullptr;
        cur_mode_ = 4;
        done_cnt_.store(0, std::memory_order_release);
        wake_workers();
        while (done_cnt_.load(std::memory_order_acquire) < 2) _mm_pause();
        pos += B;
    }
    int32_t next_tok = 0;
    CK(cudaSetDevice(0));
    CK(cudaMemcpy(&next_tok, gpu_[0].d_tok_out, sizeof(int32_t), cudaMemcpyDeviceToHost));
    if (out_logits) {
        // already copied by workers
        (void)n_vocab_half;
    }
    return next_tok;
}

void NemoEngine::clear_kv_cache() {
    const auto & hp = gguf_.hparams();
    for (int r = 0; r < 2; ++r) {
        GpuState & g = gpu_[r];
        CK(cudaSetDevice(g.device));
        for (int il = 0; il < hp.n_layer; ++il) {
            if (g.kv_ddr_host[il]) {
                const size_t mcl = (size_t)(cfg_.max_ctx + 1) / 2;
                std::memset(g.kv_ddr_host[il], 0, mcl * sizeof(KvEntryQ8));
                const size_t hot = (size_t)GpuState::kHotKvLocal;
                CK(cudaMemsetAsync(g.k_qs_hot[il], 0, hot * hp.head_dim, g.stream));
                CK(cudaMemsetAsync(g.v_qs_hot[il], 0, hot * hp.head_dim, g.stream));
                CK(cudaMemsetAsync(g.k_sc_hot[il], 0, hot * (hp.head_dim / 32) * sizeof(half), g.stream));
                CK(cudaMemsetAsync(g.v_sc_hot[il], 0, hot * (hp.head_dim / 32) * sizeof(half), g.stream));
                CK(cudaMemsetAsync(g.idx_k_qs[il], 0, mcl * kIdxHeadDim, g.stream));
                CK(cudaMemsetAsync(g.idx_k_sc[il], 0, mcl * (kIdxHeadDim / 32) * sizeof(half), g.stream));
            }
        }
        CK(cudaStreamSynchronize(g.stream));
    }
}

void NemoEngine::fill_realistic_kv_cache(int n_ctx) {
    const auto & hp = gguf_.hparams();
    int32_t seed_toks[64];
    for (int i = 0; i < 64; ++i) seed_toks[i] = 100 + (i * 37) % 1000;
    reset_state();
    prefill(seed_toks, 64, 0, nullptr);
    const int n_local = std::min((n_ctx + 1) / 2, (cfg_.max_ctx + 1) / 2);
    if (n_local <= 32) return;
    for (int r = 0; r < 2; ++r) {
        GpuState & g = gpu_[r];
        CK(cudaSetDevice(g.device));
        for (int il = 0; il < hp.n_layer; ++il) {
            if (g.kv_ddr[il]) {
                tile_kv_ddr_kernel<<<n_local - 32, 256, 0, g.stream>>>(
                    reinterpret_cast<KvEntryQ8 *>(g.kv_ddr[il]), n_local);
                tile_idx_kv_cache_kernel<<<n_local - 32, 128, 0, g.stream>>>(
                    g.idx_k_qs[il], g.idx_k_sc[il], n_local);
            }
        }
        CK(cudaStreamSynchronize(g.stream));
    }
}
