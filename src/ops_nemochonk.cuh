#include <mma.h>
#pragma once
#include "quant_turing.cuh"
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include <cfloat>

// SoA streams layout: [3, K] -> stream s at streams[s * K + idx]
__global__ void embed_init_streams_kernel(
        const block_q6_K * __restrict__ tok_embd,
        const int32_t * __restrict__ d_tok_id,
        float * __restrict__ streams,
        int K) {
    const int tok = *d_tok_id;
    const int nb = K >> 8;
    const block_q6_K * row = tok_embd + (size_t)tok * nb;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= K) return;
    const int b = idx >> 8;
    const int r = idx & 255;
    const int half_i = r >> 7;
    const int lr = r & 127;
    const int q_grp = lr >> 5;
    const int l = lr & 31;

    const block_q6_K & bk = row[b];
    const uint8_t * ql = bk.ql + 64 * half_i;
    const uint8_t * qh = bk.qh + 32 * half_i;
    const int8_t  * sc = bk.scales + 8 * half_i;
    const int is = l >> 4;

    int qval = 0, scv = 0;
    if (q_grp == 0)      { qval = (int)(ql[l]      & 0xF) | (((qh[l] >> 0) & 3) << 4); scv = sc[is + 0]; }
    else if (q_grp == 1) { qval = (int)(ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4); scv = sc[is + 2]; }
    else if (q_grp == 2) { qval = (int)(ql[l]      >>  4) | (((qh[l] >> 4) & 3) << 4); scv = sc[is + 4]; }
    else                 { qval = (int)(ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4); scv = sc[is + 6]; }

    float v = __half2float(bk.d) * (float)scv * (float)(qval - 32);
    streams[0 * K + idx] = v;
    streams[1 * K + idx] = v;
    streams[2 * K + idx] = v;
}

// Fast 512-thread SoA float4 HC Read + RMSNorm + Q8_1
__global__ void hc_read_rmsnorm_kernel(
        const float * __restrict__ streams,
        const float * __restrict__ hc_w,
        const float * __restrict__ norm_w,
        float * __restrict__ out_f32,
        block_q8_1 * __restrict__ out_q8,
        float eps,
        int E) {
    extern __shared__ float smem[];
    const float w0 = hc_w[0], w1 = hc_w[1], w2 = hc_w[2];
    const int tid = threadIdx.x;
    const int n4 = E >> 2;
    const float4 * s0_p = reinterpret_cast<const float4 *>(streams + 0 * E);
    const float4 * s1_p = reinterpret_cast<const float4 *>(streams + 1 * E);
    const float4 * s2_p = reinterpret_cast<const float4 *>(streams + 2 * E);
    float4 * sm4 = reinterpret_cast<float4 *>(smem);

    float ss = 0.0f;
    for (int i4 = tid; i4 < n4; i4 += blockDim.x) {
        const float4 a = s0_p[i4];
        const float4 b = s1_p[i4];
        const float4 c = s2_p[i4];
        float4 v = make_float4(w0*a.x + w1*b.x + w2*c.x,
                               w0*a.y + w1*b.y + w2*c.y,
                               w0*a.z + w1*b.z + w2*c.z,
                               w0*a.w + w1*b.w + w2*c.w);
        sm4[i4] = v;
        ss += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
    ss = warp_sum(ss);
    __shared__ float s_warp[32];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) s_warp[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0f;
        val = warp_sum(val);
        if (lane == 0) s_warp[0] = rsqrtf(val / (float)E + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];

    const float4 * nw4 = reinterpret_cast<const float4 *>(norm_w);
    float4 * out4 = reinterpret_cast<float4 *>(out_f32);
    for (int i4 = tid; i4 < n4; i4 += blockDim.x) {
        float4 v = sm4[i4];
        float4 nw = nw4[i4];
        v.x *= inv_rms * nw.x; v.y *= inv_rms * nw.y;
        v.z *= inv_rms * nw.z; v.w *= inv_rms * nw.w;
        sm4[i4] = v;
        if (out4) out4[i4] = v;
    }
    if (out_q8) {
        __syncthreads();
        const int n_blk = E >> 5;
        for (int blk = warp; blk < n_blk; blk += (blockDim.x >> 5)) {
            warp_quant_q8_1(smem[blk * 32 + lane], out_q8 + blk, lane);
        }
    }
}

// Dual SoA float4 HC Read + RMSNorm in 1 launch
__global__ void hc_read_dual_rmsnorm_kernel(
        const float * __restrict__ streams,
        const float * __restrict__ hc_w0,
        const float * __restrict__ norm_w0,
        block_q8_1 * __restrict__ out_q8_0,
        const float * __restrict__ hc_w1,
        const float * __restrict__ norm_w1,
        float * __restrict__ out_f32_1,
        block_q8_1 * __restrict__ out_q8_1,
        float eps,
        int E) {
    extern __shared__ float smem[];
    float * sm0 = smem;
    float * sm1 = smem + E;
    const float a0 = hc_w0[0], a1 = hc_w0[1], a2 = hc_w0[2];
    const float b0 = hc_w1[0], b1 = hc_w1[1], b2 = hc_w1[2];
    const int tid = threadIdx.x;
    const int n4 = E >> 2;
    const float4 * s0_p = reinterpret_cast<const float4 *>(streams + 0 * E);
    const float4 * s1_p = reinterpret_cast<const float4 *>(streams + 1 * E);
    const float4 * s2_p = reinterpret_cast<const float4 *>(streams + 2 * E);
    float4 * sm0_4 = reinterpret_cast<float4 *>(sm0);
    float4 * sm1_4 = reinterpret_cast<float4 *>(sm1);

    float ss0 = 0.0f, ss1 = 0.0f;
    for (int i4 = tid; i4 < n4; i4 += blockDim.x) {
        const float4 s0 = s0_p[i4];
        const float4 s1 = s1_p[i4];
        const float4 s2 = s2_p[i4];
        float4 v0 = make_float4(a0*s0.x + a1*s1.x + a2*s2.x, a0*s0.y + a1*s1.y + a2*s2.y,
                                a0*s0.z + a1*s1.z + a2*s2.z, a0*s0.w + a1*s1.w + a2*s2.w);
        float4 v1 = make_float4(b0*s0.x + b1*s1.x + b2*s2.x, b0*s0.y + b1*s1.y + b2*s2.y,
                                b0*s0.z + b1*s1.z + b2*s2.z, b0*s0.w + b1*s1.w + b2*s2.w);
        sm0_4[i4] = v0; sm1_4[i4] = v1;
        ss0 += v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w;
        ss1 += v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;
    }
    ss0 = warp_sum(ss0); ss1 = warp_sum(ss1);
    __shared__ float sw0[32], sw1[32];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) { sw0[warp] = ss0; sw1[warp] = ss1; }
    __syncthreads();
    if (warp == 0) {
        float x0 = (lane < (blockDim.x >> 5)) ? sw0[lane] : 0.0f;
        float x1 = (lane < (blockDim.x >> 5)) ? sw1[lane] : 0.0f;
        x0 = warp_sum(x0); x1 = warp_sum(x1);
        if (lane == 0) {
            sw0[0] = rsqrtf(x0 / (float)E + eps);
            sw1[0] = rsqrtf(x1 / (float)E + eps);
        }
    }
    __syncthreads();
    const float inv0 = sw0[0], inv1 = sw1[0];
    const float4 * nw0_4 = reinterpret_cast<const float4 *>(norm_w0);
    const float4 * nw1_4 = reinterpret_cast<const float4 *>(norm_w1);
    float4 * out1_4 = reinterpret_cast<float4 *>(out_f32_1);
    for (int i4 = tid; i4 < n4; i4 += blockDim.x) {
        float4 v0 = sm0_4[i4], nw0 = nw0_4[i4];
        v0.x *= inv0 * nw0.x; v0.y *= inv0 * nw0.y; v0.z *= inv0 * nw0.z; v0.w *= inv0 * nw0.w;
        sm0_4[i4] = v0;
        float4 v1 = sm1_4[i4], nw1 = nw1_4[i4];
        v1.x *= inv1 * nw1.x; v1.y *= inv1 * nw1.y; v1.z *= inv1 * nw1.z; v1.w *= inv1 * nw1.w;
        sm1_4[i4] = v1;
        out1_4[i4] = v1;
    }
    __syncthreads();
    const int n_blk = E >> 5;
    for (int blk = warp; blk < n_blk; blk += (blockDim.x >> 5)) {
        warp_quant_q8_1(sm0[blk * 32 + lane], out_q8_0 + blk, lane);
        warp_quant_q8_1(sm1[blk * 32 + lane], out_q8_1 + blk, lane);
    }
}

__global__ void hc_write_mix_kernel(
        float * __restrict__ streams,
        const half * __restrict__ mix_fp16,
        const float * __restrict__ write_w,
        const float * __restrict__ update,
        int E) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    const float s0 = streams[0 * E + e];
    const float s1 = streams[1 * E + e];
    const float s2 = streams[2 * E + e];
    const float u  = update[e];

    const float m00 = __half2float(mix_fp16[0]), m01 = __half2float(mix_fp16[1]), m02 = __half2float(mix_fp16[2]);
    const float m10 = __half2float(mix_fp16[3]), m11 = __half2float(mix_fp16[4]), m12 = __half2float(mix_fp16[5]);
    const float m20 = __half2float(mix_fp16[6]), m21 = __half2float(mix_fp16[7]), m22 = __half2float(mix_fp16[8]);

    streams[0 * E + e] = m00 * s0 + m01 * s1 + m02 * s2 + write_w[0] * u;
    streams[1 * E + e] = m10 * s0 + m11 * s1 + m12 * s2 + write_w[1] * u;
    streams[2 * E + e] = m20 * s0 + m21 * s1 + m22 * s2 + write_w[2] * u;
}

__global__ void rms_norm_q8_kernel(
        const float * __restrict__ x,
        const float * __restrict__ norm_w,
        float * __restrict__ out_f32,
        block_q8_1 * __restrict__ out_q8,
        float eps,
        int E) {
    extern __shared__ float smem[];
    const int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < E; i += blockDim.x) {
        float v = x[i];
        smem[i] = v;
        ss += v * v;
    }
    ss = warp_sum(ss);
    __shared__ float s_warp[32];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) s_warp[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0f;
        val = warp_sum(val);
        if (lane == 0) s_warp[0] = rsqrtf(val / (float)E + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];
    for (int i = tid; i < E; i += blockDim.x) {
        float v = smem[i] * inv_rms * norm_w[i];
        smem[i] = v;
        if (out_f32) out_f32[i] = v;
    }
    if (out_q8) {
        __syncthreads();
        const int n_blk = E >> 5;
        for (int blk = warp; blk < n_blk; blk += (blockDim.x >> 5)) {
            warp_quant_q8_1(smem[blk * 32 + lane], out_q8 + blk, lane);
        }
    }
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float conv_step_silu(float * state3, const float * w4, float x_new) {
    float s0 = state3[0], s1 = state3[1], s2 = state3[2];
    float acc = s0 * w4[0] + s1 * w4[1] + s2 * w4[2] + x_new * w4[3];
    state3[0] = s1;
    state3[1] = s2;
    state3[2] = x_new;
    return silu_f(acc);
}

// 8-warp GDP Householder-3 step with FUSED Q8_1 quantization directly into out_q8!
__global__ void __launch_bounds__(256)
gdp_fused_step_q8_kernel(
        const float * __restrict__ q_raw,
        const float * __restrict__ k_raw,
        const float * __restrict__ v_raw,
        const float * __restrict__ g_raw,
        const float * __restrict__ alpha_raw,
        const float * __restrict__ beta_raw,
        const float * __restrict__ ssm_a,
        const float * __restrict__ ssm_dt_b,
        const float * __restrict__ ssm_norm,
        const float * __restrict__ conv_w,
        float * __restrict__ conv_state,
        float * __restrict__ ssm_state,
        block_q8_1 * __restrict__ out_q8,
        int h_local,
        float rms_eps,
        float decay_min) {
    constexpr int D = 128;
    constexpr int V = 64;
    constexpr int R = 3;
    const int h = blockIdx.x;
    if (h >= h_local) return;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;

    __shared__ float s_q[D];
    __shared__ float s_k[R][D];
    __shared__ float s_v[R][V];
    __shared__ float s_out[V];
    __shared__ float s_g_val;
    __shared__ float s_beta[R];

    const int q_ch_base = h * D;
    const int k_ch_base = h_local * D;
    const int v_ch_base = h_local * D + R * h_local * D;

    if (tid < D) {
        int ch = q_ch_base + tid;
        s_q[tid] = conv_step_silu(conv_state + ch * 3, conv_w + ch * 4, q_raw[h * D + tid]);
#pragma unroll
        for (int u = 0; u < R; ++u) {
            int off = u * h_local * D + h * D + tid;
            int ch_k = k_ch_base + off;
            s_k[u][tid] = conv_step_silu(conv_state + ch_k * 3, conv_w + ch_k * 4, k_raw[off]);
        }
    }
    if (tid >= D && tid < D + V) {
        int vi = tid - D;
#pragma unroll
        for (int u = 0; u < R; ++u) {
            int off = u * h_local * V + h * V + vi;
            int ch_v = v_ch_base + off;
            s_v[u][vi] = conv_step_silu(conv_state + ch_v * 3, conv_w + ch_v * 4, v_raw[off]);
        }
    }
    if (tid == 0) {
        float al = alpha_raw[h] + ssm_dt_b[h];
        float sp = (al > 20.0f) ? al : log1pf(expf(al));
        float g_log = sp * ssm_a[h];
        if (decay_min < 0.0f) g_log = fminf(fmaxf(g_log, decay_min), 0.0f);
        s_g_val = expf(g_log);
#pragma unroll
        for (int u = 0; u < R; ++u) {
            s_beta[u] = 1.0f / (1.0f + expf(-beta_raw[u * h_local + h]));
        }
    }
    __syncthreads();

    if (warp < 4) {
        float * vec = (warp == 0) ? s_q : s_k[warp - 1];
        float x0 = vec[lane * 4 + 0], x1 = vec[lane * 4 + 1], x2 = vec[lane * 4 + 2], x3 = vec[lane * 4 + 3];
        float ss = warp_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
        float inv = rsqrtf(ss / 128.0f + (1e-6f / 128.0f)) * (1.0f / sqrtf(128.0f));
        vec[lane * 4 + 0] = x0 * inv; vec[lane * 4 + 1] = x1 * inv;
        vec[lane * 4 + 2] = x2 * inv; vec[lane * 4 + 3] = x3 * inv;
    }
    __syncthreads();

    const float q0 = s_q[lane * 4 + 0], q1 = s_q[lane * 4 + 1], q2 = s_q[lane * 4 + 2], q3 = s_q[lane * 4 + 3];
    const float k00 = s_k[0][lane * 4 + 0], k01 = s_k[0][lane * 4 + 1], k02 = s_k[0][lane * 4 + 2], k03 = s_k[0][lane * 4 + 3];
    const float k10 = s_k[1][lane * 4 + 0], k11 = s_k[1][lane * 4 + 1], k12 = s_k[1][lane * 4 + 2], k13 = s_k[1][lane * 4 + 3];
    const float k20 = s_k[2][lane * 4 + 0], k21 = s_k[2][lane * 4 + 1], k22 = s_k[2][lane * 4 + 2], k23 = s_k[2][lane * 4 + 3];
    const float g_val = s_g_val;
    const float b0 = s_beta[0], b1 = s_beta[1], b2 = s_beta[2];
    const float q_scale = 1.0f / sqrtf((float)D);
    float * st_h = ssm_state + (size_t)h * V * D;

#pragma unroll
    for (int col = warp; col < V; col += 8) {
        float4 * st_col = reinterpret_cast<float4 *>(st_h + col * D);
        float4 sv = st_col[lane];

        float kv0 = warp_sum(sv.x * k00 + sv.y * k01 + sv.z * k02 + sv.w * k03);
        float d0 = (s_v[0][col] - g_val * kv0) * b0;
        sv.x = g_val * sv.x + k00 * d0; sv.y = g_val * sv.y + k01 * d0;
        sv.z = g_val * sv.z + k02 * d0; sv.w = g_val * sv.w + k03 * d0;

        float kv1 = warp_sum(sv.x * k10 + sv.y * k11 + sv.z * k12 + sv.w * k13);
        float d1 = (s_v[1][col] - kv1) * b1;
        sv.x += k10 * d1; sv.y += k11 * d1; sv.z += k12 * d1; sv.w += k13 * d1;

        float kv2 = warp_sum(sv.x * k20 + sv.y * k21 + sv.z * k22 + sv.w * k23);
        float d2 = (s_v[2][col] - kv2) * b2;
        sv.x += k20 * d2; sv.y += k21 * d2; sv.z += k22 * d2; sv.w += k23 * d2;

        float o = warp_sum(sv.x * q0 + sv.y * q1 + sv.z * q2 + sv.w * q3);
        st_col[lane] = sv;
        if (lane == 0) {
            s_out[col] = (o * q_scale) * silu_f(g_raw[h * V + col]);
        }
    }
    __syncthreads();

    // Per-head RMSNorm + ssm_norm + FUSED Q8_1 quantization (2 blocks of 32 per head!)
    if (warp == 0) {
        float x0 = s_out[lane];
        float x1 = s_out[lane + 32];
        float ss = warp_sum(x0 * x0 + x1 * x1);
        float inv = rsqrtf(ss / (float)V + rms_eps);
        float y0 = x0 * inv * ssm_norm[h * V + lane];
        float y1 = x1 * inv * ssm_norm[h * V + lane + 32];
        warp_quant_q8_1(y0, out_q8 + h * 2 + 0, lane);
        warp_quant_q8_1(y1, out_q8 + h * 2 + 1, lane);
    }
}

__global__ void mqa_kv_store_kernel(
        const float * __restrict__ k,
        const float * __restrict__ v,
        int8_t * __restrict__ k_qs,
        half   * __restrict__ k_sc,
        int8_t * __restrict__ v_qs,
        half   * __restrict__ v_sc,
        const int32_t * __restrict__ d_pos,
        int rank) {
    const int pos = *d_pos;
    if ((pos & 1) != rank) return;
    const int lpos = pos >> 1;
    const int lane = threadIdx.x; // 0..31
    const int blk  = threadIdx.y; // 0..7
    const int d    = blk * 32 + lane;
    const size_t q_off = (size_t)lpos * 256 + d;
    const size_t s_off = (size_t)lpos * 8 + blk;
    {
        float val = k[d];
        float amax = fabsf(val);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        float sc = amax / 127.0f;
        k_qs[q_off] = (amax == 0.0f) ? 0 : (int8_t)rintf(val / sc);
        if (lane == 0) k_sc[s_off] = __float2half(sc);
    }
    {
        float val = v[d];
        float amax = fabsf(val);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        float sc = amax / 127.0f;
        v_qs[q_off] = (amax == 0.0f) ? 0 : (int8_t)rintf(val / sc);
        if (lane == 0) v_sc[s_off] = __float2half(sc);
    }
}

// 128-split, 16-head-shared, WMMA FP16 Tensor Core Sharded FlashDecoding MQA!
// grid=(128), block=(32, 8) = 256 threads, __launch_bounds__(256, 2) -> 2 blocks/SM!
static constexpr int kMqaSplits = 128;
__global__ void __launch_bounds__(256, 2)
mqa_attn_splitk_kernel(
        const float  * __restrict__ q_all, // [16 * 256]
        const int8_t * __restrict__ k_qs,  // [max_ctx_local * 256]
        const half   * __restrict__ k_sc,  // [max_ctx_local * 8]
        const int8_t * __restrict__ v_qs,  // [max_ctx_local * 256]
        const half   * __restrict__ v_sc,  // [max_ctx_local * 8]
        float * __restrict__ part_m,       // [16 * kMqaSplits]
        float * __restrict__ part_l,       // [16 * kMqaSplits]
        float * __restrict__ part_o,       // [16 * kMqaSplits * 256]
        const int32_t * __restrict__ d_pos,
        int rank) {
    using namespace nvcuda;
    const int n_kv_tot = *d_pos + 1;
    const int n_kv = (rank == 0) ? ((n_kv_tot + 1) >> 1) : (n_kv_tot >> 1);
    const int sp   = blockIdx.x;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y; // 0..7
    const int tid  = warp * 32 + lane;

    const int chunk = (n_kv + kMqaSplits - 1) / kMqaSplits;
    const int t_begin = sp * chunk;
    const int t_end   = min(n_kv, t_begin + chunk);

    if (t_begin >= t_end) {
        if (tid < 16) {
            part_m[tid * kMqaSplits + sp] = -FLT_MAX;
            part_l[tid * kMqaSplits + sp] = 0.0f;
        }
        for (int idx = tid; idx < 16 * 256; idx += 256) {
            const int h = idx >> 8;
            const int c = idx & 255;
            part_o[(size_t)(h * kMqaSplits + sp) * 256 + c] = 0.0f;
        }
        return;
    }

    alignas(16) __shared__ half  s_q[16][264];
    alignas(16) __shared__ half  s_kv[16][264]; // holds K then V, reused as float[16][128]
    alignas(16) __shared__ float s_s_part[8][256];
    alignas(16) __shared__ half  s_p[16][16];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_pold[16];
    __shared__ int   s_need_rescale;

    for (int idx = tid; idx < 16 * 256; idx += 256) {
        s_q[idx >> 8][idx & 255] = __float2half(q_all[idx]);
    }
    if (tid < 16) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
    }

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_o0, acc_o1;
    wmma::fill_fragment(acc_o0, 0.0f);
    wmma::fill_fragment(acc_o1, 0.0f);

    const int tk  = tid >> 4;   // 0..15
    const int seg = tid & 15;   // 0..15 (16 elems/thread)
    const int col = seg * 16;
    const int blk = seg >> 1;   // 0..7
    const int k_base = warp * 32;
    float * s_resc = reinterpret_cast<float *>(s_kv);

    auto load_kv_tile = [&](const int8_t * qs, const half * sc_p, int t0, int tn) {
        if (tk < tn) {
            const int t = t0 + tk;
            const uint4 qv = __ldg(reinterpret_cast<const uint4 *>(qs + (size_t)t * 256) + seg);
            const float sc = __half2float(__ldg(&sc_p[(size_t)t * 8 + blk]));
            half2 * dst2 = reinterpret_cast<half2 *>(&s_kv[tk][col]);
            dst2[0] = __floats2half2_rn((float)(int8_t)((qv.x >>  0) & 0xFF) * sc, (float)(int8_t)((qv.x >>  8) & 0xFF) * sc);
            dst2[1] = __floats2half2_rn((float)(int8_t)((qv.x >> 16) & 0xFF) * sc, (float)(int8_t)((qv.x >> 24) & 0xFF) * sc);
            dst2[2] = __floats2half2_rn((float)(int8_t)((qv.y >>  0) & 0xFF) * sc, (float)(int8_t)((qv.y >>  8) & 0xFF) * sc);
            dst2[3] = __floats2half2_rn((float)(int8_t)((qv.y >> 16) & 0xFF) * sc, (float)(int8_t)((qv.y >> 24) & 0xFF) * sc);
            dst2[4] = __floats2half2_rn((float)(int8_t)((qv.z >>  0) & 0xFF) * sc, (float)(int8_t)((qv.z >>  8) & 0xFF) * sc);
            dst2[5] = __floats2half2_rn((float)(int8_t)((qv.z >> 16) & 0xFF) * sc, (float)(int8_t)((qv.z >> 24) & 0xFF) * sc);
            dst2[6] = __floats2half2_rn((float)(int8_t)((qv.w >>  0) & 0xFF) * sc, (float)(int8_t)((qv.w >>  8) & 0xFF) * sc);
            dst2[7] = __floats2half2_rn((float)(int8_t)((qv.w >> 16) & 0xFF) * sc, (float)(int8_t)((qv.w >> 24) & 0xFF) * sc);
        } else {
            uint4 * dst4 = reinterpret_cast<uint4 *>(&s_kv[tk][col]);
            dst4[0] = make_uint4(0, 0, 0, 0);
            dst4[1] = make_uint4(0, 0, 0, 0);
        }
    };

    for (int t0 = t_begin; t0 < t_end; t0 += 16) {
        const int tn = min(16, t_end - t0);
        load_kv_tile(k_qs, k_sc, t0, tn);
        if (tid == 0) s_need_rescale = 0;
        __syncthreads();

        // 1. S = Q @ K^T ([16, 256] x [256, 16]) split across 8 warps along K (32 each)
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_s;
        wmma::fill_fragment(acc_s, 0.0f);
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fq;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fk;
            wmma::load_matrix_sync(fq, &s_q[0][k_base], 264);
            wmma::load_matrix_sync(fk, &s_kv[0][k_base], 264);
            wmma::mma_sync(acc_s, fq, fk, acc_s);
            wmma::load_matrix_sync(fq, &s_q[0][k_base + 16], 264);
            wmma::load_matrix_sync(fk, &s_kv[0][k_base + 16], 264);
            wmma::mma_sync(acc_s, fq, fk, acc_s);
        }
        wmma::store_matrix_sync(&s_s_part[warp][0], acc_s, 16, wmma::mem_row_major);
        __syncthreads();

        // 2. Reduce 8 partial S tiles & exact online softmax (1 expf per thread per 16 tokens!)
        {
            const int h  = tid >> 4;
            const int ti = tid & 15;
            float sv = s_s_part[0][tid] + s_s_part[1][tid] + s_s_part[2][tid] + s_s_part[3][tid]
                     + s_s_part[4][tid] + s_s_part[5][tid] + s_s_part[6][tid] + s_s_part[7][tid];
            sv *= (1.0f / 16.0f);
            float mv = (ti < tn) ? sv : -FLT_MAX;
            mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, 8));
            mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, 4));
            mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, 2));
            mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, 1));
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, mv);
            const float p_old = (m_old == -FLT_MAX) ? 0.0f : __expf(m_old - m_new);
            const float p_cur = (ti < tn) ? __expf(sv - m_new) : 0.0f;
            float lv = p_cur;
            lv += __shfl_xor_sync(0xffffffffu, lv, 8);
            lv += __shfl_xor_sync(0xffffffffu, lv, 4);
            lv += __shfl_xor_sync(0xffffffffu, lv, 2);
            lv += __shfl_xor_sync(0xffffffffu, lv, 1);
            s_p[h][ti] = __float2half(p_cur);
            if (ti == 0) {
                s_pold[h] = p_old;
                s_m[h]    = m_new;
                s_l[h]    = s_l[h] * p_old + lv;
                if (m_new > m_old && m_old != -FLT_MAX) s_need_rescale = 1;
            }
        }
        __syncthreads();

        // 3. Rare rescale of accumulator fragments via reused s_kv (s_resc)
        if (s_need_rescale) {
            wmma::store_matrix_sync(s_resc + warp * 16, acc_o0, 128, wmma::mem_row_major);
            __syncthreads();
            for (int idx = tid; idx < 16 * 128; idx += 256) s_resc[idx] *= s_pold[idx >> 7];
            __syncthreads();
            wmma::load_matrix_sync(acc_o0, s_resc + warp * 16, 128, wmma::mem_row_major);
            __syncthreads();
            wmma::store_matrix_sync(s_resc + warp * 16, acc_o1, 128, wmma::mem_row_major);
            __syncthreads();
            for (int idx = tid; idx < 16 * 128; idx += 256) s_resc[idx] *= s_pold[idx >> 7];
            __syncthreads();
            wmma::load_matrix_sync(acc_o1, s_resc + warp * 16, 128, wmma::mem_row_major);
            __syncthreads();
        }

        // 4. Load V_tile[16][256] and run O += P @ V on Tensor Cores
        load_kv_tile(v_qs, v_sc, t0, tn);
        __syncthreads();

        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fp;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fv;
            wmma::load_matrix_sync(fp, &s_p[0][0], 16);
            wmma::load_matrix_sync(fv, &s_kv[0][k_base], 264);
            wmma::mma_sync(acc_o0, fp, fv, acc_o0);
            wmma::load_matrix_sync(fv, &s_kv[0][k_base + 16], 264);
            wmma::mma_sync(acc_o1, fp, fv, acc_o1);
        }
        __syncthreads();
    }

    // Write final part_m, part_l, part_o
    if (tid < 16) {
        part_m[tid * kMqaSplits + sp] = s_m[tid];
        part_l[tid * kMqaSplits + sp] = s_l[tid];
    }
    wmma::store_matrix_sync(s_resc + warp * 16, acc_o0, 128, wmma::mem_row_major);
    __syncthreads();
    for (int idx = tid; idx < 16 * 128; idx += 256) {
        const int h = idx >> 7;
        const int c = idx & 127;
        part_o[(size_t)(h * kMqaSplits + sp) * 256 + (c >> 4) * 32 + (c & 15)] = s_resc[idx];
    }
    __syncthreads();
    wmma::store_matrix_sync(s_resc + warp * 16, acc_o1, 128, wmma::mem_row_major);
    __syncthreads();
    for (int idx = tid; idx < 16 * 128; idx += 256) {
        const int h = idx >> 7;
        const int c = idx & 127;
        part_o[(size_t)(h * kMqaSplits + sp) * 256 + (c >> 4) * 32 + 16 + (c & 15)] = s_resc[idx];
    }
}

// Merge 64 local splits per head h in [0..15], write local heads to my_mlo_loc, peer heads over NVLink to peer_mlo_rem
template <int kSplits = kMqaSplits>
__global__ void mqa_local_merge_exchange_kernel(
        const float * __restrict__ part_m,
        const float * __restrict__ part_l,
        const float * __restrict__ part_o,
        float * __restrict__ my_mlo_loc,   // [8 * 258]
        float * __restrict__ peer_mlo_rem, // [8 * 258]
        int rank) {
    const int h = blockIdx.x; // 0..15
    const int tid = threadIdx.x; // 0..255
    float m_all = -FLT_MAX;
    for (int sp = 0; sp < kSplits; ++sp) m_all = fmaxf(m_all, part_m[h * kSplits + sp]);
    float l_all = 0.0f;
    float o = 0.0f;
    for (int sp = 0; sp < kSplits; ++sp) {
        float ms = part_m[h * kSplits + sp];
        if (ms == -FLT_MAX) continue;
        float w = __expf(ms - m_all);
        l_all += part_l[h * kSplits + sp] * w;
        o += part_o[(size_t)(h * kSplits + sp) * 256 + tid] * w;
    }
    const bool is_mine = ((h >> 3) == rank);
    float * dst = (is_mine ? my_mlo_loc : peer_mlo_rem) + (size_t)(h & 7) * 258;
    if (tid == 0) {
        dst[0] = m_all;
        dst[1] = l_all;
    }
    dst[2 + tid] = o;
}

__global__ void mqa_final_merge_q8_kernel(
        const float * __restrict__ mlo_loc, // [8 * 258]
        const float * __restrict__ mlo_rem, // [8 * 258]
        block_q8_1 * __restrict__ out_q8) {
    const int hl = blockIdx.x; // 0..7
    const int tid = threadIdx.x; // 0..255
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float * a = mlo_loc + (size_t)hl * 258;
    const float * b = mlo_rem + (size_t)hl * 258;
    const float ma = a[0], la = a[1];
    const float mb = b[0], lb = b[1];
    const float m_all = fmaxf(ma, mb);
    const float wa = (ma == -FLT_MAX) ? 0.0f : __expf(ma - m_all);
    const float wb = (mb == -FLT_MAX) ? 0.0f : __expf(mb - m_all);
    const float l_all = la * wa + lb * wb;
    const float o = (a[2 + tid] * wa + b[2 + tid] * wb) / l_all;
    warp_quant_q8_1(o, out_q8 + hl * 8 + warp, lane);
}

__global__ void router_top10_kernel(
        const float * __restrict__ logits,
        const float * __restrict__ bias,
        int32_t * __restrict__ topk_ids,
        float * __restrict__ topk_w,
        float w_scale) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int i0 = tid;
    const int i1 = tid + 256;
    float p0 = 1.0f / (1.0f + expf(-logits[i0]));
    float p1 = 1.0f / (1.0f + expf(-logits[i1]));
    float s0 = p0 + bias[i0];
    float s1 = p1 + bias[i1];

    __shared__ float s_rv[8];
    __shared__ int   s_ri[8];
    __shared__ float s_rp[8];

    float w_sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 10; ++k) {
        float bv = s0; int bi = i0; float bp = p0;
        if (s1 > bv || (s1 == bv && i1 < bi)) { bv = s1; bi = i1; bp = p1; }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int   oi = __shfl_xor_sync(0xffffffffu, bi, off);
            float op = __shfl_xor_sync(0xffffffffu, bp, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
        }
        if (lane == 0) { s_rv[warp] = bv; s_ri[warp] = bi; s_rp[warp] = bp; }
        __syncthreads();
        if (tid == 0) {
            float rv = s_rv[0]; int ri = s_ri[0]; float rp = s_rp[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_rv[w] > rv || (s_rv[w] == rv && s_ri[w] < ri)) {
                    rv = s_rv[w]; ri = s_ri[w]; rp = s_rp[w];
                }
            }
            topk_ids[k] = ri;
            topk_w[k] = rp;
            w_sum += rp;
            s_ri[0] = ri;
        }
        __syncthreads();
        int win = s_ri[0];
        if (i0 == win) s0 = -FLT_MAX;
        if (i1 == win) s1 = -FLT_MAX;
    }
    if (tid == 0) {
        float mult = w_scale / fmaxf(w_sum, 6.103515625e-5f);
        for (int k = 0; k < 10; ++k) topk_w[k] *= mult;
    }
}

__global__ void relu_clamp_sqr_q8_kernel(
        const float * __restrict__ x,
        block_q8_1 * __restrict__ y,
        int N) {
    const int blk = blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;
    const int i = blk * 32 + lane;
    if (i >= N) return;
    float v = 16.0f * tanhf(x[i] * (1.0f / 16.0f));
    v = v > 0.0f ? v * v : 0.0f;
    warp_quant_q8_1(v, y + blk, lane);
}

__global__ void argmax_shard_stage1_kernel(
        const float * __restrict__ logits,
        int n_vocab_local,
        int vocab_offset,
        float * __restrict__ part_val,
        int32_t * __restrict__ part_idx) {
    __shared__ float s_v[8];
    __shared__ int   s_i[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float bv = -FLT_MAX;
    int   bi = 0;
    for (int i = blockIdx.x * blockDim.x + tid; i < n_vocab_local; i += gridDim.x * blockDim.x) {
        float v = logits[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        int   oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_v[warp] = bv; s_i[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float rv = s_v[0]; int ri = s_i[0];
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > rv || (s_v[w] == rv && s_i[w] < ri)) { rv = s_v[w]; ri = s_i[w]; }
        }
        part_val[blockIdx.x] = rv;
        part_idx[blockIdx.x] = ri + vocab_offset;
    }
}

__global__ void argmax_shard_stage2_kernel(
        const float * __restrict__ part_val,
        const int32_t * __restrict__ part_idx,
        int n_parts,
        float * __restrict__ out_val,
        int32_t * __restrict__ out_idx) {
    __shared__ float s_v[2];
    __shared__ int   s_i[2];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float bv = (tid < n_parts) ? part_val[tid] : -FLT_MAX;
    int   bi = (tid < n_parts) ? part_idx[tid] : 0;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        int   oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_v[warp] = bv; s_i[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        if (s_v[1] > s_v[0] || (s_v[1] == s_v[0] && s_i[1] < s_i[0])) {
            *out_val = s_v[1]; *out_idx = s_i[1];
        } else {
            *out_val = s_v[0]; *out_idx = s_i[0];
        }
    }
}

struct SlotPatchBatch {
    int32_t keys[32];
    int32_t vals[32];
    int count;
};

__global__ void patch_slot_map_kernel(int32_t * __restrict__ slot_map, SlotPatchBatch b) {
    if (threadIdx.x < b.count) {
        slot_map[b.keys[threadIdx.x]] = b.vals[threadIdx.x];
    }
}
