#pragma once
#include "quant_turing.cuh"
#include "ops_nemochonk.cuh"
#include "tp_nvlink.cuh"

// Batched Q4_K GEMV (K == 3072): reads each weight ONCE for T tokens!
// xq_b layout: [T, 96] block_q8_1; y_b layout: [T, M] float
template <int N_WARPS, int T>
__global__ void gemv_q4k_k3072_batch_kernel(const block_q4_K * __restrict__ W,
                                            const block_q8_1 * __restrict__ xq_b,
                                            float * __restrict__ y_b,
                                            int M) {
    __shared__ block_q8_1 s_xq[T][96];
    const int tid = threadIdx.y * 32 + threadIdx.x;
    constexpr int total_u32 = T * 96 * 9;
    const uint32_t * src32 = reinterpret_cast<const uint32_t *>(xq_b);
    uint32_t * dst32 = reinterpret_cast<uint32_t *>(&s_xq[0][0]);
    for (int i = tid; i < total_u32; i += N_WARPS * 32) {
        dst32[i] = src32[i];
    }
    __syncthreads();

    const int row = blockIdx.x * N_WARPS + threadIdx.y;
    if (row >= M) return;
    const int lane = threadIdx.x;
    constexpr int nb = 12;
    const block_q4_K * wrow = W + (size_t)row * nb;

    const int b_start = lane >> 3;
    const int sub     = lane & 7;
    const int j       = sub >> 1;
    const int h       = sub & 1;
    const int jm      = j & 1;
    const int i32_off = h * 4;
    const uint32_t hi = (uint32_t)-(int32_t)(j >= 2);

    float sumf[T];
#pragma unroll
    for (int t = 0; t < T; ++t) sumf[t] = 0.0f;

#pragma unroll
    for (int b = b_start; b < nb; b += 4) {
        const block_q4_K * bk = wrow + b;
        const float2 dm = __half22float2(__ldg(&bk->dm));
        const uint16_t * scp = reinterpret_cast<const uint16_t *>(bk->scales);
        const uint32_t s0 = __ldg(&scp[jm + 0]);
        const uint32_t s2 = __ldg(&scp[jm + 2]);
        const uint32_t s4 = __ldg(&scp[jm + 4]);
        const uint32_t aux0 = (((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
        const uint32_t aux1 = (((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
        const uint8_t sc0 = (uint8_t)(aux0 & 0xFFu);
        const uint8_t sc1 = (uint8_t)((aux0 >> 8) & 0xFFu);
        const uint8_t m0  = (uint8_t)(aux1 & 0xFFu);
        const uint8_t m1  = (uint8_t)((aux1 >> 8) & 0xFFu);

        const uint4 qw4 = __ldg(reinterpret_cast<const uint4 *>(bk->qs + 32 * j + i32_off * 4));
        const int qw[4] = {(int)qw4.x, (int)qw4.y, (int)qw4.z, (int)qw4.w};
        int ql[4], qh[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ql[i] = qw[i] & 0x0F0F0F0Fu;
            qh[i] = (qw[i] >> 4) & 0x0F0F0F0Fu;
        }

#pragma unroll
        for (int t = 0; t < T; ++t) {
            const block_q8_1 * x0 = &s_xq[t][b * 8 + 2 * j + 0];
            const block_q8_1 * x1 = &s_xq[t][b * 8 + 2 * j + 1];
            const int * u0 = reinterpret_cast<const int *>(x0->qs) + i32_off;
            const int * u1 = reinterpret_cast<const int *>(x1->qs) + i32_off;
            int dot0 = 0, dot1 = 0, sum_u0 = 0, sum_u1 = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int a0 = u0[i], a1 = u1[i];
                dot0   = dp4a(ql[i], a0, dot0);
                dot1   = dp4a(qh[i], a1, dot1);
                sum_u0 = dp4a(0x01010101, a0, sum_u0);
                sum_u1 = dp4a(0x01010101, a1, sum_u1);
            }
            const float d80 = __low2float(x0->ds);
            const float d81 = __low2float(x1->ds);
            sumf[t] += dm.x * (d80 * (dot0 * sc0) + d81 * (dot1 * sc1))
                     - dm.y * (d80 * (sum_u0 * m0) + d81 * (sum_u1 * m1));
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = warp_sum(sumf[t]);
        if (lane == 0) y_b[t * M + row] = v;
    }
}

// General batched Q4_K GEMV (any K multiple of 256)
template <int N_WARPS, int T>
__global__ void gemv_q4k_batch_kernel(const block_q4_K * __restrict__ W,
                                      const block_q8_1 * __restrict__ xq_b,
                                      float * __restrict__ y_b,
                                      int M, int K,
                                      const float * __restrict__ add_b = nullptr) {
    const int row = blockIdx.x * N_WARPS + threadIdx.y;
    if (row >= M) return;
    const int lane = threadIdx.x;
    const int nb = K >> 8;
    const int n8_stride = K >> 5;
    const block_q4_K * wrow = W + (size_t)row * nb;

    const int b_start = lane >> 3;
    const int sub     = lane & 7;
    const int j       = sub >> 1;
    const int h       = sub & 1;
    const int jm      = j & 1;
    const int i32_off = h * 4;
    const uint32_t hi = (uint32_t)-(int32_t)(j >= 2);

    float sumf[T];
#pragma unroll
    for (int t = 0; t < T; ++t) sumf[t] = 0.0f;

    for (int b = b_start; b < nb; b += 4) {
        const block_q4_K * bk = wrow + b;
        const float2 dm = __half22float2(__ldg(&bk->dm));
        const uint16_t * scp = reinterpret_cast<const uint16_t *>(bk->scales);
        const uint32_t s0 = __ldg(&scp[jm + 0]);
        const uint32_t s2 = __ldg(&scp[jm + 2]);
        const uint32_t s4 = __ldg(&scp[jm + 4]);
        const uint32_t aux0 = (((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
        const uint32_t aux1 = (((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
        const uint8_t sc0 = (uint8_t)(aux0 & 0xFFu);
        const uint8_t sc1 = (uint8_t)((aux0 >> 8) & 0xFFu);
        const uint8_t m0  = (uint8_t)(aux1 & 0xFFu);
        const uint8_t m1  = (uint8_t)((aux1 >> 8) & 0xFFu);

        const uint4 qw4 = __ldg(reinterpret_cast<const uint4 *>(bk->qs + 32 * j + i32_off * 4));
        const int qw[4] = {(int)qw4.x, (int)qw4.y, (int)qw4.z, (int)qw4.w};
        int ql[4], qh[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ql[i] = qw[i] & 0x0F0F0F0Fu;
            qh[i] = (qw[i] >> 4) & 0x0F0F0F0Fu;
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const block_q8_1 * x0 = xq_b + t * n8_stride + b * 8 + 2 * j + 0;
            const block_q8_1 * x1 = xq_b + t * n8_stride + b * 8 + 2 * j + 1;
            const int * u0 = reinterpret_cast<const int *>(x0->qs) + i32_off;
            const int * u1 = reinterpret_cast<const int *>(x1->qs) + i32_off;
            int dot0 = 0, dot1 = 0, sum_u0 = 0, sum_u1 = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int a0 = u0[i], a1 = u1[i];
                dot0   = dp4a(ql[i], a0, dot0);
                dot1   = dp4a(qh[i], a1, dot1);
                sum_u0 = dp4a(0x01010101, a0, sum_u0);
                sum_u1 = dp4a(0x01010101, a1, sum_u1);
            }
            const float d80 = __low2float(x0->ds);
            const float d81 = __low2float(x1->ds);
            sumf[t] += dm.x * (d80 * (dot0 * sc0) + d81 * (dot1 * sc1))
                     - dm.y * (d80 * (sum_u0 * m0) + d81 * (sum_u1 * m1));
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = warp_sum(sumf[t]);
        if (lane == 0) {
            int idx = t * M + row;
            y_b[idx] = add_b ? (add_b[idx] + v) : v;
        }
    }
}

// Batched Q6_K GEMV (K == 3072): HUGE win on output.weight (315 MiB read ONCE for T tokens!)
template <int N_WARPS, int T>
__global__ void gemv_q6k_k3072_batch_kernel(const block_q6_K * __restrict__ W,
                                            const block_q8_1 * __restrict__ xq_b,
                                            float * __restrict__ y_b,
                                            int M) {
    __shared__ block_q8_1 s_xq[T][96];
    const int tid = threadIdx.y * 32 + threadIdx.x;
    constexpr int total_u32 = T * 96 * 9;
    const uint32_t * src32 = reinterpret_cast<const uint32_t *>(xq_b);
    uint32_t * dst32 = reinterpret_cast<uint32_t *>(&s_xq[0][0]);
    for (int i = tid; i < total_u32; i += N_WARPS * 32) {
        dst32[i] = src32[i];
    }
    __syncthreads();

    const int row = blockIdx.x * N_WARPS + threadIdx.y;
    if (row >= M) return;
    const int lane = threadIdx.x;
    constexpr int nb = 12;
    const block_q6_K * wrow = W + (size_t)row * nb;

    const int b_start = lane >> 4;
    const int h       = (lane >> 3) & 1;
    const int tt      = lane & 7;
    const int is      = tt >> 2;

    float sumf[T];
#pragma unroll
    for (int t = 0; t < T; ++t) sumf[t] = 0.0f;

#pragma unroll
    for (int b = b_start; b < nb; b += 2) {
        const block_q6_K & bk = wrow[b];
        const float d6 = __half2float(__ldg(&bk.d));
        const int ql0 = get_int_b2(bk.ql, 16 * h + tt);
        const int ql1 = get_int_b2(bk.ql, 16 * h + 8 + tt);
        const int qh  = get_int_b2(bk.qh, 8 * h + tt);
        const int q1 = (((ql0 >> 0) & 0x0F0F0F0F) | (((qh >> 0) & 0x03030303) << 4));
        const int q2 = (((ql1 >> 0) & 0x0F0F0F0F) | (((qh >> 2) & 0x03030303) << 4));
        const int q3 = (((ql0 >> 4) & 0x0F0F0F0F) | (((qh >> 4) & 0x03030303) << 4));
        const int q4 = (((ql1 >> 4) & 0x0F0F0F0F) | (((qh >> 6) & 0x03030303) << 4));
        const int8_t * sc = bk.scales + 8 * h + is;

#pragma unroll
        for (int t = 0; t < T; ++t) {
            const block_q8_1 * xbase = &s_xq[t][b * 8 + h * 4];
            const int u1 = reinterpret_cast<const int *>(xbase[0].qs)[tt];
            const int u2 = reinterpret_cast<const int *>(xbase[1].qs)[tt];
            const int u3 = reinterpret_cast<const int *>(xbase[2].qs)[tt];
            const int u4 = reinterpret_cast<const int *>(xbase[3].qs)[tt];
            const int s1 = dp4a(q1, u1, 0) - 32 * dp4a(0x01010101, u1, 0);
            const int s2 = dp4a(q2, u2, 0) - 32 * dp4a(0x01010101, u2, 0);
            const int s3 = dp4a(q3, u3, 0) - 32 * dp4a(0x01010101, u3, 0);
            const int s4 = dp4a(q4, u4, 0) - 32 * dp4a(0x01010101, u4, 0);
            sumf[t] += d6 * (
                __low2float(xbase[0].ds) * (float)(sc[0] * s1) +
                __low2float(xbase[1].ds) * (float)(sc[2] * s2) +
                __low2float(xbase[2].ds) * (float)(sc[4] * s3) +
                __low2float(xbase[3].ds) * (float)(sc[6] * s4));
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = warp_sum(sumf[t]);
        if (lane == 0) y_b[t * M + row] = v;
    }
}

template <int N_WARPS, int T>
__global__ void gemv_q6k_batch_kernel(const block_q6_K * __restrict__ W,
                                      const block_q8_1 * __restrict__ xq_b,
                                      float * __restrict__ y_b,
                                      int M, int K) {
    const int row = blockIdx.x * N_WARPS + threadIdx.y;
    if (row >= M) return;
    const int lane = threadIdx.x;
    const int nb = K >> 8;
    const int n8_stride = K >> 5;
    const block_q6_K * wrow = W + (size_t)row * nb;

    const int b_start = lane >> 4;
    const int h       = (lane >> 3) & 1;
    const int tt      = lane & 7;
    const int is      = tt >> 2;

    float sumf[T];
#pragma unroll
    for (int t = 0; t < T; ++t) sumf[t] = 0.0f;

    for (int b = b_start; b < nb; b += 2) {
        const block_q6_K & bk = wrow[b];
        const float d6 = __half2float(__ldg(&bk.d));
        const int ql0 = get_int_b2(bk.ql, 16 * h + tt);
        const int ql1 = get_int_b2(bk.ql, 16 * h + 8 + tt);
        const int qh  = get_int_b2(bk.qh, 8 * h + tt);
        const int q1 = (((ql0 >> 0) & 0x0F0F0F0F) | (((qh >> 0) & 0x03030303) << 4));
        const int q2 = (((ql1 >> 0) & 0x0F0F0F0F) | (((qh >> 2) & 0x03030303) << 4));
        const int q3 = (((ql0 >> 4) & 0x0F0F0F0F) | (((qh >> 4) & 0x03030303) << 4));
        const int q4 = (((ql1 >> 4) & 0x0F0F0F0F) | (((qh >> 6) & 0x03030303) << 4));
        const int8_t * sc = bk.scales + 8 * h + is;

#pragma unroll
        for (int t = 0; t < T; ++t) {
            const block_q8_1 * xbase = xq_b + t * n8_stride + b * 8 + h * 4;
            const int u1 = reinterpret_cast<const int *>(xbase[0].qs)[tt];
            const int u2 = reinterpret_cast<const int *>(xbase[1].qs)[tt];
            const int u3 = reinterpret_cast<const int *>(xbase[2].qs)[tt];
            const int u4 = reinterpret_cast<const int *>(xbase[3].qs)[tt];
            const int s1 = dp4a(q1, u1, 0) - 32 * dp4a(0x01010101, u1, 0);
            const int s2 = dp4a(q2, u2, 0) - 32 * dp4a(0x01010101, u2, 0);
            const int s3 = dp4a(q3, u3, 0) - 32 * dp4a(0x01010101, u3, 0);
            const int s4 = dp4a(q4, u4, 0) - 32 * dp4a(0x01010101, u4, 0);
            sumf[t] += d6 * (
                __low2float(xbase[0].ds) * (float)(sc[0] * s1) +
                __low2float(xbase[1].ds) * (float)(sc[2] * s2) +
                __low2float(xbase[2].ds) * (float)(sc[4] * s3) +
                __low2float(xbase[3].ds) * (float)(sc[6] * s4));
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = warp_sum(sumf[t]);
        if (lane == 0) y_b[t * M + row] = v;
    }
}

template <int N_WARPS, int T>
__global__ void gemv_f16_batch_kernel(const half * __restrict__ W,
                                      const float * __restrict__ x_b,
                                      float * __restrict__ y_b,
                                      int M, int K) {
    const int row = blockIdx.x * N_WARPS + threadIdx.y;
    if (row >= M) return;
    const int lane = threadIdx.x;
    const uint4 * wrow8 = reinterpret_cast<const uint4 *>(W + (size_t)row * K);
    const int n8 = K >> 3;
    float sum[T];
#pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.0f;

    for (int k8 = lane; k8 < n8; k8 += 32) {
        uint4 wv = __ldg(wrow8 + k8);
        const half2 * h2 = reinterpret_cast<const half2 *>(&wv);
        float2 f0 = __half22float2(h2[0]), f1 = __half22float2(h2[1]);
        float2 f2 = __half22float2(h2[2]), f3 = __half22float2(h2[3]);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 * x4 = reinterpret_cast<const float4 *>(x_b + t * K + k8 * 8);
            float4 xa = x4[0], xb = x4[1];
            sum[t] += f0.x * xa.x + f0.y * xa.y + f1.x * xa.z + f1.y * xa.w
                    + f2.x * xb.x + f2.y * xb.y + f3.x * xb.z + f3.y * xb.w;
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = warp_sum(sum[t]);
        if (lane == 0) y_b[t * M + row] = v;
    }
}

// Batched GDP Householder-3 step with exact per-token state snapshot for rollback!
// snap_conv[t] holds conv_state AFTER token t (for t = 0..T-2)
// snap_ssm[t]  holds ssm_state  AFTER token t (for t = 0..T-2)
template <int T>
__global__ void __launch_bounds__(256)
gdp_fused_step_q8_batch_kernel(
        const float * __restrict__ qkv_b, // [T, qkv_stride]
        int qkv_stride,
        int off_q, int off_k, int off_v, int off_g, int off_alpha, int off_beta,
        const float * __restrict__ v_extra_b, // [T, 3*h_local*64] (nullable)
        const float * __restrict__ ssm_a,
        const float * __restrict__ ssm_dt_b,
        const float * __restrict__ ssm_norm,
        const float * __restrict__ conv_w,
        float * __restrict__ conv_state,
        float * __restrict__ ssm_state,
        float * __restrict__ conv_snap, // [(T-1) * ch_local * 3]
        float * __restrict__ ssm_snap,  // [(T-1) * h_local * 64 * 128]
        block_q8_1 * __restrict__ out_q8_b, // [T, h_local * 2]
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
    const int ch_local = h_local * (D + R * (D + V));
    const int st_stride = h_local * V * D;

    __shared__ float s_q[D];
    __shared__ float s_k[R][D];
    __shared__ float s_v[R][V];
    __shared__ float s_out[V];
    __shared__ float s_g_val;
    __shared__ float s_beta[R];

    const int q_ch_base = h * D;
    const int k_ch_base = h_local * D;
    const int v_ch_base = h_local * D + R * h_local * D;
    float * st_h = ssm_state + (size_t)h * V * D;
    const float q_scale = 1.0f / sqrtf((float)D);

    for (int t = 0; t < T; ++t) {
        const float * qkv = qkv_b + t * qkv_stride;
        const float * q_raw = qkv + off_q;
        const float * k_raw = qkv + off_k;
        const float * v_raw = v_extra_b ? (v_extra_b + t * (R * h_local * V)) : (qkv + off_v);
        const float * g_raw = qkv + off_g;
        const float * alpha_raw = qkv + off_alpha;
        const float * beta_raw  = qkv + off_beta;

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
            for (int u = 0; u < R; ++u) s_beta[u] = 1.0f / (1.0f + expf(-beta_raw[u * h_local + h]));
        }
        __syncthreads();

        // Save conv_state snapshot AFTER token t (if t < T - 1)
        if (t < T - 1 && conv_snap) {
            float * cs = conv_snap + (size_t)t * ch_local * 3;
            if (tid < D) {
                int ch = q_ch_base + tid;
                cs[ch * 3 + 0] = conv_state[ch * 3 + 0];
                cs[ch * 3 + 1] = conv_state[ch * 3 + 1];
                cs[ch * 3 + 2] = conv_state[ch * 3 + 2];
#pragma unroll
                for (int u = 0; u < R; ++u) {
                    int ch_k = k_ch_base + u * h_local * D + h * D + tid;
                    cs[ch_k * 3 + 0] = conv_state[ch_k * 3 + 0];
                    cs[ch_k * 3 + 1] = conv_state[ch_k * 3 + 1];
                    cs[ch_k * 3 + 2] = conv_state[ch_k * 3 + 2];
                }
            }
            if (tid >= D && tid < D + V) {
                int vi = tid - D;
#pragma unroll
                for (int u = 0; u < R; ++u) {
                    int ch_v = v_ch_base + u * h_local * V + h * V + vi;
                    cs[ch_v * 3 + 0] = conv_state[ch_v * 3 + 0];
                    cs[ch_v * 3 + 1] = conv_state[ch_v * 3 + 1];
                    cs[ch_v * 3 + 2] = conv_state[ch_v * 3 + 2];
                }
            }
        }

        if (warp < 4) {
            float * vec = (warp == 0) ? s_q : s_k[warp - 1];
            float x0 = vec[lane*4+0], x1 = vec[lane*4+1], x2 = vec[lane*4+2], x3 = vec[lane*4+3];
            float ss = warp_sum(x0*x0 + x1*x1 + x2*x2 + x3*x3);
            float inv = rsqrtf(ss / 128.0f + (1e-6f / 128.0f)) * (1.0f / sqrtf(128.0f));
            vec[lane*4+0] = x0*inv; vec[lane*4+1] = x1*inv;
            vec[lane*4+2] = x2*inv; vec[lane*4+3] = x3*inv;
        }
        __syncthreads();

        const float q0 = s_q[lane*4+0], q1 = s_q[lane*4+1], q2 = s_q[lane*4+2], q3 = s_q[lane*4+3];
        const float k00 = s_k[0][lane*4+0], k01 = s_k[0][lane*4+1], k02 = s_k[0][lane*4+2], k03 = s_k[0][lane*4+3];
        const float k10 = s_k[1][lane*4+0], k11 = s_k[1][lane*4+1], k12 = s_k[1][lane*4+2], k13 = s_k[1][lane*4+3];
        const float k20 = s_k[2][lane*4+0], k21 = s_k[2][lane*4+1], k22 = s_k[2][lane*4+2], k23 = s_k[2][lane*4+3];
        const float g_val = s_g_val;
        const float b0 = s_beta[0], b1 = s_beta[1], b2 = s_beta[2];

#pragma unroll
        for (int col = warp; col < V; col += 8) {
            float4 * st_col = reinterpret_cast<float4 *>(st_h + col * D);
            float4 sv = st_col[lane];

            float kv0 = warp_sum(sv.x*k00 + sv.y*k01 + sv.z*k02 + sv.w*k03);
            float d0 = (s_v[0][col] - g_val * kv0) * b0;
            sv.x = g_val * sv.x + k00 * d0; sv.y = g_val * sv.y + k01 * d0;
            sv.z = g_val * sv.z + k02 * d0; sv.w = g_val * sv.w + k03 * d0;

            float kv1 = warp_sum(sv.x*k10 + sv.y*k11 + sv.z*k12 + sv.w*k13);
            float d1 = (s_v[1][col] - kv1) * b1;
            sv.x += k10 * d1; sv.y += k11 * d1; sv.z += k12 * d1; sv.w += k13 * d1;

            float kv2 = warp_sum(sv.x*k20 + sv.y*k21 + sv.z*k22 + sv.w*k23);
            float d2 = (s_v[2][col] - kv2) * b2;
            sv.x += k20 * d2; sv.y += k21 * d2; sv.z += k22 * d2; sv.w += k23 * d2;

            float o = warp_sum(sv.x*q0 + sv.y*q1 + sv.z*q2 + sv.w*q3);
            st_col[lane] = sv;
            if (t < T - 1 && ssm_snap) {
                float4 * sn_col = reinterpret_cast<float4 *>(ssm_snap + (size_t)t * st_stride + (size_t)h * V * D + col * D);
                sn_col[lane] = sv;
            }
            if (lane == 0) {
                s_out[col] = (o * q_scale) * silu_f(g_raw[h * V + col]);
            }
        }
        __syncthreads();

        if (warp == 0) {
            float x0 = s_out[lane], x1 = s_out[lane + 32];
            float ss = warp_sum(x0*x0 + x1*x1);
            float inv = rsqrtf(ss / (float)V + rms_eps);
            warp_quant_q8_1(x0 * inv * ssm_norm[h * V + lane],      out_q8_b + t * (h_local * 2) + h * 2 + 0, lane);
            warp_quant_q8_1(x1 * inv * ssm_norm[h * V + lane + 32], out_q8_b + t * (h_local * 2) + h * 2 + 1, lane);
        }
        __syncthreads();
    }
}

// Batched NVLink FP16 AllReduce + HC Write for T tokens
template <int T>
__global__ void __launch_bounds__(1024, 1)
tp_nvlink_allreduce_fp16_hc_write_batch_kernel(
        const float * __restrict__ local_b,
        float * __restrict__ streams_b,
        const half * __restrict__ mix_fp16,
        const float * __restrict__ write_w,
        float * __restrict__ my_map_base,
        const float * __restrict__ peer_map_base,
        volatile uint32_t * __restrict__ my_flag,
        volatile uint32_t * __restrict__ peer_flag,
        uint32_t * __restrict__ d_step,
        int E) {
    __shared__ uint32_t s_step;
    __shared__ float s_m[9];
    __shared__ float s_w[3];
    const int tid = threadIdx.x;
    if (tid == 0) s_step = *d_step + 1u;
    if (tid < 9) s_m[tid] = __half2float(mix_fp16[tid]);
    if (tid < 3) s_w[tid] = write_w[tid];
    __syncthreads();
    const uint32_t step = s_step;
    const size_t slot_off = (size_t)(step & (TpNvlinkState::kRingSlots - 1u)) * TpNvlinkState::kSlotFloats;
    uint4 * m4 = reinterpret_cast<uint4 *>(my_map_base + slot_off);
    const uint4 * p4 = reinterpret_cast<const uint4 *>(peer_map_base + slot_off);
    const int n8_one = E >> 3;
    const int n8_tot = T * n8_one;

    // For T <= 3, E == 3072: n8_tot <= 1152 -> at most 2 iterations of 1024 threads!
    constexpr int MAX_K = (T * 384 + 1023) / 1024;
    float4 ra[MAX_K], rb[MAX_K];
#pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        int i = tid + k * 1024;
        if (i < n8_tot) {
            const float4 * l4 = reinterpret_cast<const float4 *>(local_b);
            ra[k] = l4[2 * i + 0];
            rb[k] = l4[2 * i + 1];
            __half2 h0 = __floats2half2_rn(ra[k].x, ra[k].y);
            __half2 h1 = __floats2half2_rn(ra[k].z, ra[k].w);
            __half2 h2 = __floats2half2_rn(rb[k].x, rb[k].y);
            __half2 h3 = __floats2half2_rn(rb[k].z, rb[k].w);
            uint4 v;
            std::memcpy(&v.x, &h0, 4); std::memcpy(&v.y, &h1, 4);
            std::memcpy(&v.z, &h2, 4); std::memcpy(&v.w, &h3, 4);
            st_wt_u4(m4 + i, v);
        }
    }
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u32(my_flag, step);
        while (ld_acquire_sys_u32(peer_flag) < step) {}
        *d_step = step;
    }
    __syncthreads();
    const float m00 = s_m[0], m01 = s_m[1], m02 = s_m[2];
    const float m10 = s_m[3], m11 = s_m[4], m12 = s_m[5];
    const float m20 = s_m[6], m21 = s_m[7], m22 = s_m[8];
    const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2];
#pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        int i = tid + k * 1024;
        if (i < n8_tot) {
            uint4 v = ld_cv_u4(p4 + i);
            __half2 h0, h1, h2, h3;
            std::memcpy(&h0, &v.x, 4); std::memcpy(&h1, &v.y, 4);
            std::memcpy(&h2, &v.z, 4); std::memcpy(&h3, &v.w, 4);
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
            const float4 ua = make_float4(ra[k].x+f0.x, ra[k].y+f0.y, ra[k].z+f1.x, ra[k].w+f1.y);
            const float4 ub = make_float4(rb[k].x+f2.x, rb[k].y+f2.y, rb[k].z+f3.x, rb[k].w+f3.y);

            const int t_idx = i / n8_one;
            const int j_idx = i - t_idx * n8_one;
            float * st = streams_b + t_idx * 3 * E;
            float4 * s0_p = reinterpret_cast<float4 *>(st + 0 * E);
            float4 * s1_p = reinterpret_cast<float4 *>(st + 1 * E);
            float4 * s2_p = reinterpret_cast<float4 *>(st + 2 * E);
            const float4 a0 = s0_p[2*j_idx], a1 = s1_p[2*j_idx], a2 = s2_p[2*j_idx];
            s0_p[2*j_idx] = make_float4(m00*a0.x+m01*a1.x+m02*a2.x+w0*ua.x, m00*a0.y+m01*a1.y+m02*a2.y+w0*ua.y,
                                        m00*a0.z+m01*a1.z+m02*a2.z+w0*ua.z, m00*a0.w+m01*a1.w+m02*a2.w+w0*ua.w);
            s1_p[2*j_idx] = make_float4(m10*a0.x+m11*a1.x+m12*a2.x+w1*ua.x, m10*a0.y+m11*a1.y+m12*a2.y+w1*ua.y,
                                        m10*a0.z+m11*a1.z+m12*a2.z+w1*ua.z, m10*a0.w+m11*a1.w+m12*a2.w+w1*ua.w);
            s2_p[2*j_idx] = make_float4(m20*a0.x+m21*a1.x+m22*a2.x+w2*ua.x, m20*a0.y+m21*a1.y+m22*a2.y+w2*ua.y,
                                        m20*a0.z+m21*a1.z+m22*a2.z+w2*ua.z, m20*a0.w+m21*a1.w+m22*a2.w+w2*ua.w);
            const float4 b0 = s0_p[2*j_idx+1], b1 = s1_p[2*j_idx+1], b2 = s2_p[2*j_idx+1];
            s0_p[2*j_idx+1] = make_float4(m00*b0.x+m01*b1.x+m02*b2.x+w0*ub.x, m00*b0.y+m01*b1.y+m02*b2.y+w0*ub.y,
                                          m00*b0.z+m01*b1.z+m02*b2.z+w0*ub.z, m00*b0.w+m01*b1.w+m02*b2.w+w0*ub.w);
            s1_p[2*j_idx+1] = make_float4(m10*b0.x+m11*b1.x+m12*b2.x+w1*ub.x, m10*b0.y+m11*b1.y+m12*b2.y+w1*ub.y,
                                          m10*b0.z+m11*b1.z+m12*b2.z+w1*ub.z, m10*b0.w+m11*b1.w+m12*b2.w+w1*ub.w);
            s2_p[2*j_idx+1] = make_float4(m20*b0.x+m21*b1.x+m22*b2.x+w2*ub.x, m20*b0.y+m21*b1.y+m22*b2.y+w2*ub.y,
                                          m20*b0.z+m21*b1.z+m22*b2.z+w2*ub.z, m20*b0.w+m21*b1.w+m22*b2.w+w2*ub.w);
        }
    }
}

// MTP helpers
__global__ void embed_single_tok_f32_kernel(
        const block_q6_K * __restrict__ tok_embd,
        const int32_t * __restrict__ d_tok_id,
        float * __restrict__ out_f32,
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
    out_f32[idx] = __half2float(bk.d) * (float)scv * (float)(qval - 32);
}

__global__ void add_vec_f32_kernel(float * __restrict__ dst, const float * __restrict__ src, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] += src[i];
}
