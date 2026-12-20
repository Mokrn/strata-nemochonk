#include "mtp_kernels.cuh"

void NemoEngine::save_last_h_to_mtp() {
    const int E = gguf_.hparams().n_embd;
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(r));
        CK(cudaMemcpyAsync(gpu_[r].d_mtp_h_in, gpu_[r].d_x_f32, E * sizeof(float), cudaMemcpyDeviceToDevice, gpu_[r].stream));
    }
}

void NemoEngine::copy_trunk_h_to_mtp(int t_idx) {
    const int E = gguf_.hparams().n_embd;
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(r));
        CK(cudaMemcpyAsync(gpu_[r].d_mtp_h_in, gpu_[r].d_h_b + (size_t)t_idx * E, E * sizeof(float), cudaMemcpyDeviceToDevice, gpu_[r].stream));
    }
}

void NemoEngine::rollback_gdp(int snap_idx) {
    const auto & hp = gguf_.hparams();
    const int h_local = hp.ssm_n_group / 2;
    const int ch_local = h_local * (hp.ssm_d_state + hp.ssm_r * (hp.ssm_d_state + 64));
    const size_t c_bytes = (size_t)ch_local * 3 * sizeof(float);
    const size_t s_bytes = (size_t)h_local * 64 * 128 * sizeof(float);
    for (int r = 0; r < 2; ++r) {
        GpuState & g = gpu_[r];
        CK(cudaSetDevice(r));
        for (int il = 0; il < hp.n_layer; ++il) {
            if (!g.layers[il].is_mqa) {
                CK(cudaMemcpyAsync(g.conv_state[il], g.conv_snap[il] + (size_t)snap_idx * ch_local * 3, c_bytes, cudaMemcpyDeviceToDevice, g.stream));
                CK(cudaMemcpyAsync(g.ssm_state[il],  g.ssm_snap[il]  + (size_t)snap_idx * h_local * 64 * 128, s_bytes, cudaMemcpyDeviceToDevice, g.stream));
            }
        }
    }
}

void NemoEngine::build_mtp_draft_ops(GpuState & g) {
    const auto & hp = gguf_.hparams();
    const auto & m = g.mtp;
    const int E = hp.n_embd;
    const int n_vocab_half = hp.n_vocab / 2;
    const int q_half = 8 * 256;
    const int sh_half = hp.n_ff_exp[40] / 2;
    const int d_lat = hp.moe_latent_size;
    auto * xq = reinterpret_cast<block_q8_1 *>(g.d_x_q8);
    auto * sq = reinterpret_cast<block_q8_1 *>(g.d_shortcut_q8);
    auto * aq = reinterpret_cast<block_q8_1 *>(g.d_attn_q8);
    auto * fq = reinterpret_cast<block_q8_1 *>(g.d_ffn_q8);
    auto * lq = reinterpret_cast<block_q8_1 *>(g.d_latent_q8);
    auto * eq = reinterpret_cast<block_q8_1 *>(g.d_exp_act_q8);
    const size_t smem_E = (size_t)E * sizeof(float);

    // 1. e = enorm(embed(tok)), h = hnorm(h_in) -> TP=2 col-split eh_proj -> AllReduce!
    if (g.rank == 0) {
        embed_single_tok_f32_kernel<<<(E + 255) / 256, 256, 0, g.stream>>>(
            reinterpret_cast<const block_q6_K *>(g.tok_embd_dev), g.d_tok_in, g.d_mtp_e, E);
        rms_norm_q8_kernel<<<1, 512, smem_E, g.stream>>>(
            g.d_mtp_e, m.enorm, nullptr, xq, hp.norm_rms_eps, E);
    } else {
        rms_norm_q8_kernel<<<1, 512, smem_E, g.stream>>>(
            g.d_mtp_h_in, m.hnorm, nullptr, xq, hp.norm_rms_eps, E);
    }
    launch_gemv_dispatch(GGML_T_Q4_K, m.eh_proj_half, xq, g.d_proj, E, E, nullptr, g.stream);
    launch_allreduce(g, g.d_proj, E); // g.d_proj = x[3072]

    // 2. Plain residual MQA: residual = x + mqa(rms_norm(x, attn_norm))
    rms_norm_q8_kernel<<<1, 512, smem_E, g.stream>>>(
        g.d_proj, m.attn_norm, nullptr, xq, hp.norm_rms_eps, E);
    // Also pre-compute shortcut = rms_norm(x, ffn_pre_exp_norm) BEFORE residual update!
    rms_norm_q8_kernel<<<1, 512, smem_E, g.stream>>>(
        g.d_proj, m.ffn_pre_exp_norm, g.d_shortcut_f32, sq, hp.norm_rms_eps, E);

    launch_gemv_dispatch(GGML_T_Q4_K, m.w_packed_q4k, xq, g.d_qkv_packed, m.packed_rows, E, nullptr, g.stream);
    launch_gemv_dispatch(GGML_T_Q6_K, m.wv, xq, g.d_v_extra, 256, E, nullptr, g.stream);
    mqa_kv_store_kernel<<<1, dim3(32, 8), 0, g.stream>>>(
        g.d_qkv_packed + m.off_k, g.d_v_extra, g.k_qs_mtp, g.k_sc_mtp, g.v_qs_mtp, g.v_sc_mtp, g.d_pos_in, g.rank);
    mqa_q_exchange_kernel<<<1, 256, 0, g.stream>>>(g.d_qkv_packed + m.off_q, g.d_mqa_q_all, g.peer_mqa_q_all, g.tp.my_flag, g.tp.peer_flag, g.tp.d_step, g.rank);
    mqa_attn_splitk_kernel<<<kMqaSplits, dim3(32, 8), 0, g.stream>>>(
        g.d_mqa_q_all, g.k_qs_mtp, g.k_sc_mtp, g.v_qs_mtp, g.v_sc_mtp, g.d_mqa_part_m, g.d_mqa_part_l, g.d_mqa_part_o, g.d_pos_in, g.rank);
    mqa_local_merge_exchange_kernel<<<16, 256, 0, g.stream>>>(
        g.d_mqa_part_m, g.d_mqa_part_l, g.d_mqa_part_o, g.d_mqa_mlo_loc, g.peer_mqa_mlo_rem, g.rank);
    tp_nvlink_barrier_kernel<<<1, 1, 0, g.stream>>>(g.tp.my_flag, g.tp.peer_flag, g.tp.d_step);
    mqa_final_merge_q8_kernel<<<8, 256, 0, g.stream>>>(g.d_mqa_mlo_loc, g.d_mqa_mlo_rem, aq);
    launch_gemv_dispatch(GGML_T_Q4_K, m.wo, aq, g.d_mtp_res, E, q_half, nullptr, g.stream);
    launch_allreduce(g, g.d_mtp_res, E);
    add_vec_f32_kernel<<<(E + 255) / 256, 256, 0, g.stream>>>(g.d_mtp_res, g.d_proj, E); // residual

    // 3. MoE: cur = rms_norm(residual, ffn_norm), routed = shortcut
    rms_norm_q8_kernel<<<1, 512, smem_E, g.stream>>>(
        g.d_mtp_res, m.ffn_norm, nullptr, xq, hp.norm_rms_eps, E);
    if (cfg_.f16_router) {
        gemv_f16_kernel<4><<<(hp.n_expert + 3) / 4, dim3(32, 4), 0, g.stream>>>(
            reinterpret_cast<const half *>(m.ffn_gate_inp), g.d_shortcut_f32, g.d_router_logits, hp.n_expert, E);
    } else {
        gemv_f32_kernel<4><<<(hp.n_expert + 3) / 4, dim3(32, 4), 0, g.stream>>>(
            reinterpret_cast<const float *>(m.ffn_gate_inp), g.d_shortcut_f32, g.d_router_logits, hp.n_expert, E);
    }
    router_top10_kernel<<<1, 256, 0, g.stream>>>(
        g.d_router_logits, m.ffn_exp_probs_b, g.d_topk_ids, g.d_topk_w, hp.expert_w_scale);
    launch_gemv_dispatch(GGML_T_Q4_K, m.ffn_latent_down, sq, g.d_latent, d_lat, E, nullptr, g.stream);
    quantize_q8_1_kernel<<<(d_lat / 32 + 3) / 4, dim3(32, 4), 0, g.stream>>>(g.d_latent, lq, d_lat);

    moe_mxfp4_up_act_q8_kernel<<<dim3(sh_half / 32, hp.n_expert_used), dim3(32, 8), 0, g.stream>>>(
        g.exp_vram_pool, g.exp_cold_dev,
        g.d_slot_map + (size_t)(m.moe_idx * 2 + 0) * hp.n_expert,
        g.d_topk_ids, lq, eq,
        g.d_miss_log, g.d_miss_cnt, (g.rank == 0 ? g.d_used_exps : nullptr), m.moe_idx, GpuState::kMissCap,
        g.slot_stride, sh_half, d_lat);
    moe_mxfp4_down_reduce_kernel<<<(d_lat + 3) / 4, dim3(32, 4), 0, g.stream>>>(
        g.exp_vram_pool, g.exp_cold_dev,
        g.d_slot_map + (size_t)(m.moe_idx * 2 + 1) * hp.n_expert,
        g.d_topk_ids, g.d_topk_w, eq, g.d_latent,
        g.d_miss_log, g.d_miss_cnt, m.moe_idx, GpuState::kMissCap,
        g.slot_stride, d_lat, sh_half, hp.n_expert_used);
    launch_allreduce(g, g.d_latent, d_lat);
    rms_norm_q8_kernel<<<1, 256, d_lat * sizeof(float), g.stream>>>(
        g.d_latent, m.ffn_routed_norm, nullptr, lq, hp.norm_rms_eps, d_lat);

    launch_gemv_dispatch(GGML_T_Q4_K, m.ffn_up_shexp, xq, g.d_ffn_mid, sh_half, E, nullptr, g.stream);
    relu_clamp_sqr_q8_kernel<<<(sh_half / 32 + 3) / 4, dim3(32, 4), 0, g.stream>>>(g.d_ffn_mid, fq, sh_half);
    launch_gemv_dispatch(m.shexp_down_type, m.ffn_down_shexp, fq, g.d_shared_out, E, sh_half, nullptr, g.stream);
    float * half_out = g.d_shared_out + g.rank * (E / 2);
    launch_gemv_dispatch(GGML_T_Q4_K, m.ffn_latent_up_half, lq, half_out, E / 2, d_lat, half_out, g.stream);
    launch_allreduce(g, g.d_shared_out, E);
    add_vec_f32_kernel<<<(E + 255) / 256, 256, 0, g.stream>>>(g.d_mtp_res, g.d_shared_out, E);

    // 4. shared_head_norm -> g.d_mtp_h_out AND output_w -> argmax -> g.d_tok_out!
    rms_norm_q8_kernel<<<1, 512, smem_E, g.stream>>>(
        g.d_mtp_res, m.shared_head_norm, g.d_mtp_h_out, xq, hp.norm_rms_eps, E);
    launch_gemv_dispatch(GGML_T_Q6_K, g.output_w, xq, g.d_logits, n_vocab_half, E, nullptr, g.stream);
    argmax_shard_stage1_kernel<<<64, 256, 0, g.stream>>>(
        g.d_logits, n_vocab_half, g.rank * n_vocab_half, g.d_arg_part_val, g.d_arg_part_idx);
    argmax_shard_stage2_kernel<<<1, 64, 0, g.stream>>>(
        g.d_arg_part_val, g.d_arg_part_idx, 64, g.d_max_val, g.d_max_idx);
    tp_nvlink_argmax_merge_kernel<<<1, 1, 0, g.stream>>>(
        g.d_max_val, g.d_max_idx, g.tp.my_argmax, g.tp.peer_argmax,
        g.tp.my_flag, g.tp.peer_flag, g.tp.d_step, g.d_tok_out, g.rank);
}

template <int T>
void NemoEngine::build_verify_ops(GpuState & g) {
    const auto & hp = gguf_.hparams();
    const int E = hp.n_embd;
    const int h_local = hp.ssm_n_group / 2;
    const int v_ssm = 64;
    const int n_vocab_half = hp.n_vocab / 2;
    auto * xq_b = reinterpret_cast<block_q8_1 *>(g.d_x_q8_b);
    auto * sq_b = reinterpret_cast<block_q8_1 *>(g.d_short_q8_b);
    auto * aq_b = reinterpret_cast<block_q8_1 *>(g.d_attn_q8_b);
    auto * fq_b = reinterpret_cast<block_q8_1 *>(g.d_ffn_q8_b);
    auto * lq_b = reinterpret_cast<block_q8_1 *>(g.d_latent_q8_b);
    auto * eq_b = reinterpret_cast<block_q8_1 *>(g.d_exp_act_q8_b);
    const size_t smem_E = (size_t)E * sizeof(float);

    for (int t = 0; t < T; ++t) {
        embed_init_streams_kernel<<<(E + 255) / 256, 256, 0, g.stream>>>(
            reinterpret_cast<const block_q6_K *>(g.tok_embd_dev), g.d_tok_in_b + t, g.d_streams_b + t * 3 * E, E);
    }

    for (int il = 0; il < hp.n_layer; ++il) {
        const auto & lw = g.layers[il];

        for (int t = 0; t < T; ++t) {
            if (lw.has_moe_ffn) {
                hc_read_dual_rmsnorm_kernel<<<1, 512, smem_E * 2, g.stream>>>(
                    g.d_streams_b + t * 3 * E,
                    lw.hc_attn_read, lw.attn_norm, xq_b + t * 96,
                    lw.hc_moe_read,  lw.ffn_pre_exp_norm, g.d_short_f32_b + t * E, sq_b + t * 96,
                    hp.norm_rms_eps, E);
            } else {
                hc_read_rmsnorm_kernel<<<1, 512, smem_E, g.stream>>>(
                    g.d_streams_b + t * 3 * E, lw.hc_attn_read, lw.attn_norm, nullptr, xq_b + t * 96, hp.norm_rms_eps, E);
            }
        }

        if (lw.is_mqa) {
            const int q_half = 8 * 256;
            gemv_q4k_k3072_batch_kernel<8, T><<<(lw.packed_rows + 7) / 8, dim3(32, 8), 0, g.stream>>>(
                reinterpret_cast<const block_q4_K *>(lw.w_packed_q4k), xq_b, g.d_qkv_b, lw.packed_rows);
            if (!lw.wv_packed) {
                gemv_q6k_k3072_batch_kernel<8, T><<<(256 + 7) / 8, dim3(32, 8), 0, g.stream>>>(
                    reinterpret_cast<const block_q6_K *>(lw.wv_extra), xq_b, g.d_v_extra_b, 256);
            }
            for (int t = 0; t < T; ++t) {
                const float * q_p = g.d_qkv_b + t * lw.packed_rows + lw.off_q;
                const float * k_p = g.d_qkv_b + t * lw.packed_rows + lw.off_k;
                const float * v_p = lw.wv_packed ? (g.d_qkv_b + t * lw.packed_rows + lw.off_v) : (g.d_v_extra_b + t * 256);
                mqa_kv_store_hybrid_kernel<<<1, dim3(32, 8), 0, g.stream>>>(k_p, v_p, reinterpret_cast<KvEntryQ8 *>(g.kv_ddr[il]), g.k_qs_hot[il], g.k_sc_hot[il], g.v_qs_hot[il], g.v_sc_hot[il], g.d_pos_in_b + t, g.rank);
                mqa_q_exchange_kernel<<<1, 256, 0, g.stream>>>(q_p, g.d_mqa_q_all, g.peer_mqa_q_all, g.tp.my_flag, g.tp.peer_flag, g.tp.d_step, g.rank);
                mqa_attn_splitk_kernel<<<kMqaSplits, dim3(32, 8), 0, g.stream>>>(
                    g.d_mqa_q_all, g.k_qs_hot[il], g.k_sc_hot[il], g.v_qs_hot[il], g.v_sc_hot[il], g.d_mqa_part_m, g.d_mqa_part_l, g.d_mqa_part_o, g.d_pos_in_b + t, g.rank);
                mqa_local_merge_exchange_kernel<<<16, 256, 0, g.stream>>>(
                    g.d_mqa_part_m, g.d_mqa_part_l, g.d_mqa_part_o, g.d_mqa_mlo_loc, g.peer_mqa_mlo_rem, g.rank);
                tp_nvlink_barrier_kernel<<<1, 1, 0, g.stream>>>(g.tp.my_flag, g.tp.peer_flag, g.tp.d_step);
                mqa_final_merge_q8_kernel<<<8, 256, 0, g.stream>>>(g.d_mqa_mlo_loc, g.d_mqa_mlo_rem, aq_b + t * 64);
            }
            gemv_q4k_batch_kernel<4, T><<<(E + 3) / 4, dim3(32, 4), 0, g.stream>>>(
                reinterpret_cast<const block_q4_K *>(lw.wo), aq_b, g.d_proj_b, E, q_half, nullptr);
        } else {
            gemv_q4k_k3072_batch_kernel<8, T><<<(lw.packed_rows + 7) / 8, dim3(32, 8), 0, g.stream>>>(
                reinterpret_cast<const block_q4_K *>(lw.w_packed_q4k), xq_b, g.d_qkv_b, lw.packed_rows);
            if (!lw.wv_packed) {
                gemv_q6k_k3072_batch_kernel<8, T><<<(hp.ssm_r * h_local * v_ssm + 7) / 8, dim3(32, 8), 0, g.stream>>>(
                    reinterpret_cast<const block_q6_K *>(lw.wv_extra), xq_b, g.d_v_extra_b, hp.ssm_r * h_local * v_ssm);
            }
            gdp_fused_step_q8_batch_kernel<T><<<h_local, dim3(32, 8), 0, g.stream>>>(
                g.d_qkv_b, lw.packed_rows, lw.off_q, lw.off_k, lw.off_v, lw.off_g, lw.off_alpha, lw.off_beta,
                lw.wv_packed ? nullptr : g.d_v_extra_b,
                lw.ssm_a, lw.ssm_dt_b, lw.ssm_norm, lw.conv_w,
                g.conv_state[il], g.ssm_state[il], g.conv_snap[il], g.ssm_snap[il],
                aq_b, h_local, hp.norm_rms_eps, hp.ssm_decay_min);
            gemv_q4k_batch_kernel<4, T><<<(E + 3) / 4, dim3(32, 4), 0, g.stream>>>(
                reinterpret_cast<const block_q4_K *>(lw.wo), aq_b, g.d_proj_b, E, h_local * v_ssm, nullptr);
        }

        tp_nvlink_allreduce_fp16_hc_write_batch_kernel<T><<<1, 1024, 0, g.stream>>>(
            g.d_proj_b, g.d_streams_b, lw.hc_attn_mix, lw.hc_attn_write,
            g.tp.my_buf, g.tp.peer_buf, g.tp.my_flag, g.tp.peer_flag, g.tp.d_step, E);

        if (lw.has_dense_ffn) {
            const int ff_half = hp.n_ff[il] / 2;
            for (int t = 0; t < T; ++t) {
                hc_read_rmsnorm_kernel<<<1, 512, smem_E, g.stream>>>(
                    g.d_streams_b + t * 3 * E, lw.hc_ffn_read, lw.ffn_norm, nullptr, xq_b + t * 96, hp.norm_rms_eps, E);
            }
            gemv_q4k_k3072_batch_kernel<8, T><<<(ff_half + 7) / 8, dim3(32, 8), 0, g.stream>>>(
                reinterpret_cast<const block_q4_K *>(lw.ffn_up), xq_b, g.d_ffn_mid_b, ff_half);
            for (int t = 0; t < T; ++t) {
                relu_clamp_sqr_q8_kernel<<<(ff_half / 32 + 3) / 4, dim3(32, 4), 0, g.stream>>>(
                    g.d_ffn_mid_b + t * ff_half, fq_b + t * (ff_half / 32), ff_half);
            }
            gemv_q6k_batch_kernel<4, T><<<(E + 3) / 4, dim3(32, 4), 0, g.stream>>>(
                reinterpret_cast<const block_q6_K *>(lw.ffn_down), fq_b, g.d_proj_b, E, ff_half);
            tp_nvlink_allreduce_fp16_hc_write_batch_kernel<T><<<1, 1024, 0, g.stream>>>(
                g.d_proj_b, g.d_streams_b, lw.hc_ffn_mix, lw.hc_ffn_write,
                g.tp.my_buf, g.tp.peer_buf, g.tp.my_flag, g.tp.peer_flag, g.tp.d_step, E);
        } else if (lw.has_moe_ffn) {
            const int sh_half = hp.n_ff_exp[il] / 2;
            const int d_lat = hp.moe_latent_size;
            for (int t = 0; t < T; ++t) {
                hc_read_rmsnorm_kernel<<<1, 512, smem_E, g.stream>>>(
                    g.d_streams_b + t * 3 * E, lw.hc_ffn_read, lw.ffn_norm, nullptr, xq_b + t * 96, hp.norm_rms_eps, E);
            }
            if (cfg_.f16_router) {
                gemv_f16_batch_kernel<4, T><<<(hp.n_expert + 3) / 4, dim3(32, 4), 0, g.stream>>>(
                    reinterpret_cast<const half *>(lw.ffn_gate_inp), g.d_short_f32_b, g.d_router_b, hp.n_expert, E);
            }
            gemv_q4k_k3072_batch_kernel<8, T><<<(d_lat + 7) / 8, dim3(32, 8), 0, g.stream>>>(
                reinterpret_cast<const block_q4_K *>(lw.ffn_latent_down), sq_b, g.d_latent_b, d_lat);

            for (int t = 0; t < T; ++t) {
                router_top10_kernel<<<1, 256, 0, g.stream>>>(
                    g.d_router_b + t * hp.n_expert, lw.ffn_exp_probs_b,
                    g.d_topk_ids_b + t * hp.n_expert_used, g.d_topk_w_b + t * hp.n_expert_used, hp.expert_w_scale);
                quantize_q8_1_kernel<<<(d_lat / 32 + 3) / 4, dim3(32, 4), 0, g.stream>>>(
                    g.d_latent_b + t * d_lat, lq_b + t * 24, d_lat);
                moe_mxfp4_up_act_q8_kernel<<<dim3(sh_half / 32, hp.n_expert_used), dim3(32, 8), 0, g.stream>>>(
                    g.exp_vram_pool, g.exp_cold_dev,
                    g.d_slot_map + (size_t)(lw.moe_idx * 2 + 0) * hp.n_expert,
                    g.d_topk_ids_b + t * hp.n_expert_used, lq_b + t * 24, eq_b + t * (hp.n_expert_used * 64),
                    g.d_miss_log, g.d_miss_cnt, (g.rank == 0 ? g.d_used_exps + t * 290 : nullptr), lw.moe_idx, GpuState::kMissCap,
                    g.slot_stride, sh_half, d_lat);
                moe_mxfp4_down_reduce_kernel<<<(d_lat + 3) / 4, dim3(32, 4), 0, g.stream>>>(
                    g.exp_vram_pool, g.exp_cold_dev,
                    g.d_slot_map + (size_t)(lw.moe_idx * 2 + 1) * hp.n_expert,
                    g.d_topk_ids_b + t * hp.n_expert_used, g.d_topk_w_b + t * hp.n_expert_used,
                    eq_b + t * (hp.n_expert_used * 64), g.d_latent_b + t * d_lat,
                    g.d_miss_log, g.d_miss_cnt, lw.moe_idx, GpuState::kMissCap,
                    g.slot_stride, d_lat, sh_half, hp.n_expert_used);
            }
            launch_allreduce(g, g.d_latent_b, T * d_lat);
            for (int t = 0; t < T; ++t) {
                rms_norm_q8_kernel<<<1, 256, d_lat * sizeof(float), g.stream>>>(
                    g.d_latent_b + t * d_lat, lw.ffn_routed_norm, nullptr, lq_b + t * 24, hp.norm_rms_eps, d_lat);
            }
            gemv_q4k_k3072_batch_kernel<8, T><<<(sh_half + 7) / 8, dim3(32, 8), 0, g.stream>>>(
                reinterpret_cast<const block_q4_K *>(lw.ffn_up_shexp), xq_b, g.d_ffn_mid_b, sh_half);
            for (int t = 0; t < T; ++t) {
                relu_clamp_sqr_q8_kernel<<<(sh_half / 32 + 3) / 4, dim3(32, 4), 0, g.stream>>>(
                    g.d_ffn_mid_b + t * sh_half, fq_b + t * (sh_half / 32), sh_half);
            }
            if (lw.shexp_down_type == GGML_T_Q6_K) {
                gemv_q6k_batch_kernel<4, T><<<(E + 3) / 4, dim3(32, 4), 0, g.stream>>>(
                    reinterpret_cast<const block_q6_K *>(lw.ffn_down_shexp), fq_b, g.d_shared_b, E, sh_half);
            } else {
                gemv_q4k_batch_kernel<4, T><<<(E + 3) / 4, dim3(32, 4), 0, g.stream>>>(
                    reinterpret_cast<const block_q4_K *>(lw.ffn_down_shexp), fq_b, g.d_shared_b, E, sh_half, nullptr);
            }
            // Wait: latent_up_half writes to g.d_shared_b[t * E + rank * (E/2) .. + E/2]
            // Since gemv_q4k_batch_kernel uses M = E/2 stride, simply run per token t!
            for (int t = 0; t < T; ++t) {
                float * half_out = g.d_shared_b + t * E + g.rank * (E / 2);
                launch_gemv_dispatch(GGML_T_Q4_K, lw.ffn_latent_up_half, lq_b + t * 24, half_out, E / 2, d_lat, half_out, g.stream);
            }
            tp_nvlink_allreduce_fp16_hc_write_batch_kernel<T><<<1, 1024, 0, g.stream>>>(
                g.d_shared_b, g.d_streams_b, lw.hc_ffn_mix, lw.hc_ffn_write,
                g.tp.my_buf, g.tp.peer_buf, g.tp.my_flag, g.tp.peer_flag, g.tp.d_step, E);
        }
    }

    // Final HC head read + RMSNorm (save h_b[t] for MTP!) -> batched output_w (315 MiB read ONCE!)
    for (int t = 0; t < T; ++t) {
        hc_read_rmsnorm_kernel<<<1, 512, smem_E, g.stream>>>(
            g.d_streams_b + t * 3 * E, g.hc_head_read, g.output_norm,
            g.d_h_b + t * E, xq_b + t * 96, hp.norm_rms_eps, E);
    }
    gemv_q6k_k3072_batch_kernel<8, T><<<(n_vocab_half + 7) / 8, dim3(32, 8), 0, g.stream>>>(
        reinterpret_cast<const block_q6_K *>(g.output_w), xq_b, g.d_logits_b, n_vocab_half);
    for (int t = 0; t < T; ++t) {
        argmax_shard_stage1_kernel<<<64, 256, 0, g.stream>>>(
            g.d_logits_b + (size_t)t * n_vocab_half, n_vocab_half, g.rank * n_vocab_half, g.d_arg_part_val, g.d_arg_part_idx);
        argmax_shard_stage2_kernel<<<1, 64, 0, g.stream>>>(
            g.d_arg_part_val, g.d_arg_part_idx, 64, g.d_max_val, g.d_max_idx);
        tp_nvlink_argmax_merge_kernel<<<1, 1, 0, g.stream>>>(
            g.d_max_val, g.d_max_idx, g.tp.my_argmax, g.tp.peer_argmax,
            g.tp.my_flag, g.tp.peer_flag, g.tp.d_step, g.d_tok_out_b + t, g.rank);
    }
}

int32_t NemoEngine::step_mtp_draft(int32_t tok, int32_t pos, bool use_prev_mtp_h) {
    cur_tok_ = tok;
    cur_pos_ = pos;
    cur_use_prev_mtp_h_ = use_prev_mtp_h;
    cur_mode_ = 1;
    done_cnt_.store(0, std::memory_order_release);
    wake_workers();
    while (done_cnt_.load(std::memory_order_acquire) < 2) _mm_pause();
    int32_t dtok = 0;
    CK(cudaSetDevice(0));
    CK(cudaMemcpy(&dtok, gpu_[0].d_tok_out, sizeof(int32_t), cudaMemcpyDeviceToHost));
    if (cfg_.enable_lru && gpu_[0].n_cold_slots > 0) handle_misses(0, true);
    return dtok;
}

void NemoEngine::verify_batch(const int32_t * toks, int32_t pos, int T, int32_t * out_preds) {
    for (int t = 0; t < T; ++t) cur_toks_b_[t] = toks[t];
    cur_pos_ = pos;
    cur_mode_ = T; // 2 or 3
    done_cnt_.store(0, std::memory_order_release);
    wake_workers();
    while (done_cnt_.load(std::memory_order_acquire) < 2) _mm_pause();
    CK(cudaSetDevice(0));
    CK(cudaMemcpy(out_preds, gpu_[0].d_tok_out_b, (size_t)T * sizeof(int32_t), cudaMemcpyDeviceToHost));
    ++step_tick_;
    if (cfg_.enable_lru && gpu_[0].n_cold_slots > 0) handle_misses(T, false);
}
