#pragma once
#include "quant_turing.cuh"
#include "ops_nemochonk.cuh"
#include "tp_nvlink.cuh"
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;
#include <cfloat>
#include <cstdint>

// ================= 1. Dequantization & Type Conversions =================

__global__ void dequant_q4k_to_f16_kernel(
        const block_q4_K * __restrict__ src,
        half * __restrict__ dst,
        int n_blocks) {
    // 1 warp (32 lanes) per block_q4_K (256 elems)
    const int blk = blockIdx.x * blockDim.y + threadIdx.y;
    if (blk >= n_blocks) return;
    const int lane = threadIdx.x;
    const block_q4_K & b = src[blk];
    const float d    = __half2float(__low2half(b.dm));
    const float dmin = __half2float(__high2half(b.dm));
    half * out = dst + (size_t)blk * 256;
#pragma unroll
    for (int il = 0; il < 4; ++il) {
        uint8_t sc1, mn1, sc2, mn2;
        get_scale_min_k4(2 * il + 0, b.scales, sc1, mn1);
        get_scale_min_k4(2 * il + 1, b.scales, sc2, mn2);
        const float d1 = d * (float)sc1, m1 = dmin * (float)mn1;
        const float d2 = d * (float)sc2, m2 = dmin * (float)mn2;
        const uint8_t q = b.qs[il * 32 + lane];
        out[il * 64 + lane]      = __float2half(d1 * (float)(q & 0x0F) - m1);
        out[il * 64 + 32 + lane] = __float2half(d2 * (float)(q >> 4)   - m2);
    }
}

__global__ void dequant_q6k_to_f16_kernel(
        const block_q6_K * __restrict__ src,
        half * __restrict__ dst,
        int n_blocks) {
    // 1 warp (32 lanes) per block_q6_K (256 elems)
    const int blk = blockIdx.x * blockDim.y + threadIdx.y;
    if (blk >= n_blocks) return;
    const int l = threadIdx.x;
    const block_q6_K & b = src[blk];
    const float d = __half2float(b.d);
    const int is = l >> 4;
    half * out = dst + (size_t)blk * 256;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint8_t ql0 = b.ql[64 * h + l];
        const uint8_t ql1 = b.ql[64 * h + 32 + l];
        const uint8_t qh  = b.qh[32 * h + l];
        const int8_t  q1  = (int8_t)((ql0 & 0x0F) | (((qh >> 0) & 3) << 4)) - 32;
        const int8_t  q2  = (int8_t)((ql1 & 0x0F) | (((qh >> 2) & 3) << 4)) - 32;
        const int8_t  q3  = (int8_t)((ql0 >> 4)   | (((qh >> 4) & 3) << 4)) - 32;
        const int8_t  q4  = (int8_t)((ql1 >> 4)   | (((qh >> 6) & 3) << 4)) - 32;
        const int8_t * sc = b.scales + 8 * h + is;
        out[128 * h +  0 + l] = __float2half(d * (float)sc[0] * (float)q1);
        out[128 * h + 32 + l] = __float2half(d * (float)sc[2] * (float)q2);
        out[128 * h + 64 + l] = __float2half(d * (float)sc[4] * (float)q3);
        out[128 * h + 96 + l] = __float2half(d * (float)sc[6] * (float)q4);
    }
}

__global__ void f32_to_f16_kernel(
        const float * __restrict__ src,
        half * __restrict__ dst,
        int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void quantize_q8_1_batch_kernel(
        const float * __restrict__ x,
        block_q8_1 * __restrict__ y,
        int n_total) {
    // Each warp handles 1 block of 32 floats
    const int blk = blockIdx.x * blockDim.y + threadIdx.y;
    if (blk >= n_total / 32) return;
    const int lane = threadIdx.x;
    warp_quant_q8_1(x[blk * 32 + lane], y + blk, lane);
}

// ================= 2. Batched Embed, HC Read/Write, Norms, Activations =================

__global__ void embed_init_streams_batch_kernel(
        const block_q6_K * __restrict__ tok_embd,
        const int32_t * __restrict__ toks,
        float * __restrict__ streams, // [B, 3, E]
        int E) {
    const int t = blockIdx.x;
    const int tok = toks[t];
    const int nb = E >> 8;
    const block_q6_K * row = tok_embd + (size_t)tok * nb;
    float * s0 = streams + (size_t)t * 3 * E;
    float * s1 = s0 + E;
    float * s2 = s0 + 2 * E;
    for (int idx = threadIdx.x; idx < E; idx += blockDim.x) {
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
        else if (q_grp == 2) { qval = (int)(ql[l]      >> 4)  | (((qh[l] >> 4) & 3) << 4); scv = sc[is + 4]; }
        else                 { qval = (int)(ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4); scv = sc[is + 6]; }
        const float v = __half2float(bk.d) * (float)scv * (float)(qval - 32);
        s0[idx] = v; s1[idx] = v; s2[idx] = v;
    }
}

__global__ void embed_init_streams_mixed_batch_kernel(
        const block_q6_K * __restrict__ tok_embd,
        const int32_t * __restrict__ toks,
        const float * __restrict__ img_embds, // [n_img, E]
        float * __restrict__ streams,         // [B, 3, E]
        int E) {
    const int t = blockIdx.x;
    const int tok = toks[t];
    float * s0 = streams + (size_t)t * 3 * E;
    float * s1 = s0 + E;
    float * s2 = s0 + 2 * E;
    if (tok < 0) {
        const float * img = img_embds + (size_t)(~tok) * E;
        for (int idx = threadIdx.x; idx < E; idx += blockDim.x) {
            const float v = img[idx];
            s0[idx] = v; s1[idx] = v; s2[idx] = v;
        }
        return;
    }
    const int nb = E >> 8;
    const block_q6_K * row = tok_embd + (size_t)tok * nb;
    for (int idx = threadIdx.x; idx < E; idx += blockDim.x) {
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
        else if (q_grp == 2) { qval = (int)(ql[l]      >> 4)  | (((qh[l] >> 4) & 3) << 4); scv = sc[is + 4]; }
        else                 { qval = (int)(ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4); scv = sc[is + 6]; }
        const float v = __half2float(bk.d) * (float)scv * (float)(qval - 32);
        s0[idx] = v; s1[idx] = v; s2[idx] = v;
    }
}

__global__ void hc_read_rmsnorm_f16_batch_kernel(
        const float * __restrict__ streams, // [B, 3, E]
        const float * __restrict__ hc_w,
        const float * __restrict__ norm_w,
        half * __restrict__ out_f16,        // [B, E]
        float eps,
        int E) {
    extern __shared__ float smem[];
    const int t = blockIdx.x;
    const float w0 = hc_w[0], w1 = hc_w[1], w2 = hc_w[2];
    const int tid = threadIdx.x;
    const int n4 = E >> 2;
    const float * st = streams + (size_t)t * 3 * E;
    const float4 * s0_p = reinterpret_cast<const float4 *>(st + 0 * E);
    const float4 * s1_p = reinterpret_cast<const float4 *>(st + 1 * E);
    const float4 * s2_p = reinterpret_cast<const float4 *>(st + 2 * E);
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
    half * out = out_f16 + (size_t)t * E;
    for (int i = tid; i < E; i += blockDim.x) {
        out[i] = __float2half(smem[i] * inv_rms * norm_w[i]);
    }
}

__global__ void hc_read_dual_rmsnorm_f16_batch_kernel(
        const float * __restrict__ streams, // [B, 3, E]
        const float * __restrict__ hc_w0,
        const float * __restrict__ norm_w0,
        half * __restrict__ out0_f16,       // [B, E]
        const float * __restrict__ hc_w1,
        const float * __restrict__ norm_w1,
        half * __restrict__ out1_f16,       // [B, E]
        float eps,
        int E) {
    extern __shared__ float smem[];
    float * sm0 = smem;
    float * sm1 = smem + E;
    const int t = blockIdx.x;
    const float a0 = hc_w0[0], a1 = hc_w0[1], a2 = hc_w0[2];
    const float b0 = hc_w1[0], b1 = hc_w1[1], b2 = hc_w1[2];
    const int tid = threadIdx.x;
    const int n4 = E >> 2;
    const float * st = streams + (size_t)t * 3 * E;
    const float4 * s0_p = reinterpret_cast<const float4 *>(st + 0 * E);
    const float4 * s1_p = reinterpret_cast<const float4 *>(st + 1 * E);
    const float4 * s2_p = reinterpret_cast<const float4 *>(st + 2 * E);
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
    __shared__ float s_w0[32], s_w1[32];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) { s_w0[warp] = ss0; s_w1[warp] = ss1; }
    __syncthreads();
    if (warp == 0) {
        float v0 = (lane < (blockDim.x >> 5)) ? s_w0[lane] : 0.0f;
        float v1 = (lane < (blockDim.x >> 5)) ? s_w1[lane] : 0.0f;
        v0 = warp_sum(v0); v1 = warp_sum(v1);
        if (lane == 0) {
            s_w0[0] = rsqrtf(v0 / (float)E + eps);
            s_w1[0] = rsqrtf(v1 / (float)E + eps);
        }
    }
    __syncthreads();
    const float inv0 = s_w0[0], inv1 = s_w1[0];
    half * o0 = out0_f16 + (size_t)t * E;
    half * o1 = out1_f16 + (size_t)t * E;
    for (int i = tid; i < E; i += blockDim.x) {
        o0[i] = __float2half(sm0[i] * inv0 * norm_w0[i]);
        o1[i] = __float2half(sm1[i] * inv1 * norm_w1[i]);
    }
}

__global__ void rms_norm_f16_batch_kernel(
        const float * __restrict__ x,      // [B, D]
        const float * __restrict__ norm_w, // [D]
        half * __restrict__ out_f16,       // [B, D]
        float eps,
        int D) {
    extern __shared__ float smem[];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float * xr = x + (size_t)t * D;
    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = xr[i];
        smem[i] = v;
        ss += v * v;
    }
    ss = warp_sum(ss);
    __shared__ float s_w[32];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) s_w[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_w[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) s_w[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    const float inv = s_w[0];
    half * out = out_f16 + (size_t)t * D;
    for (int i = tid; i < D; i += blockDim.x) {
        out[i] = __float2half(smem[i] * inv * norm_w[i]);
    }
}

__global__ void relu_clamp_sqr_f16_batch_kernel(
        const float * __restrict__ x,
        half * __restrict__ y,
        int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = 16.0f * tanhf(x[i] * (1.0f / 16.0f));
    v = v > 0.0f ? v * v : 0.0f;
    y[i] = __float2half(v);
}

// ================= 3. Batched NVLink FP16 AllReduce + HC Write =================

__global__ void unpack_ar_f32_batch_kernel(
        const half * __restrict__ my_buf,
        const half * __restrict__ peer_buf,
        float * __restrict__ dst,
        int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(my_buf[i]) + __half2float(peer_buf[i]);
}

__global__ void unpack_ar_hc_write_batch_kernel(
        const half * __restrict__ my_buf,
        const half * __restrict__ peer_buf,
        float * __restrict__ streams, // [B, 3, E]
        const half * __restrict__ mix_w,
        const float * __restrict__ write_w,
        int E) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float w0 = write_w[0], w1 = write_w[1], w2 = write_w[2];
    const float m00 = __half2float(mix_w[0]), m01 = __half2float(mix_w[1]), m02 = __half2float(mix_w[2]);
    const float m10 = __half2float(mix_w[3]), m11 = __half2float(mix_w[4]), m12 = __half2float(mix_w[5]);
    const float m20 = __half2float(mix_w[6]), m21 = __half2float(mix_w[7]), m22 = __half2float(mix_w[8]);
    const uint2 * mb2 = reinterpret_cast<const uint2 *>(my_buf + (size_t)t * E);
    const uint2 * pb2 = reinterpret_cast<const uint2 *>(peer_buf + (size_t)t * E);
    float4 * s0 = reinterpret_cast<float4 *>(streams + (size_t)t * 3 * E);
    float4 * s1 = reinterpret_cast<float4 *>(streams + (size_t)t * 3 * E + E);
    float4 * s2 = reinterpret_cast<float4 *>(streams + (size_t)t * 3 * E + 2 * E);
    const int E4 = E >> 2;
    for (int i = tid; i < E4; i += blockDim.x) {
        const uint2 mu = mb2[i];
        const uint2 pu = pb2[i];
        const float2 m_lo = __half22float2(*reinterpret_cast<const half2 *>(&mu.x));
        const float2 m_hi = __half22float2(*reinterpret_cast<const half2 *>(&mu.y));
        const float2 p_lo = __half22float2(*reinterpret_cast<const half2 *>(&pu.x));
        const float2 p_hi = __half22float2(*reinterpret_cast<const half2 *>(&pu.y));
        const float yx = m_lo.x + p_lo.x, yy = m_lo.y + p_lo.y;
        const float yz = m_hi.x + p_hi.x, yw = m_hi.y + p_hi.y;
        const float4 a = s0[i], b = s1[i], c = s2[i];
        s0[i] = make_float4(m00*a.x + m01*b.x + m02*c.x + w0*yx,
                            m00*a.y + m01*b.y + m02*c.y + w0*yy,
                            m00*a.z + m01*b.z + m02*c.z + w0*yz,
                            m00*a.w + m01*b.w + m02*c.w + w0*yw);
        s1[i] = make_float4(m10*a.x + m11*b.x + m12*c.x + w1*yx,
                            m10*a.y + m11*b.y + m12*c.y + w1*yy,
                            m10*a.z + m11*b.z + m12*c.z + w1*yz,
                            m10*a.w + m11*b.w + m12*c.w + w1*yw);
        s2[i] = make_float4(m20*a.x + m21*b.x + m22*c.x + w2*yx,
                            m20*a.y + m21*b.y + m22*c.y + w2*yy,
                            m20*a.z + m21*b.z + m22*c.z + w2*yz,
                            m20*a.w + m21*b.w + m22*c.w + w2*yw);
    }
}

// ================= 4. Batched Conv1D + Register-Resident GDP (32 layers) =================

__global__ void conv1d_silu_batch_kernel(
        const float * __restrict__ qkv,     // [B, packed_rows]
        const float * __restrict__ v_extra, // [B, 2304] (nullable if wv_packed)
        int packed_rows,
        int off_q,
        int off_k,
        int off_v,
        bool wv_packed,
        int h_local,
        const float * __restrict__ conv_w,  // [ch_local, 4]
        const float * __restrict__ conv_state, // [ch_local, 3] (READ-ONLY here!)
        float * __restrict__ conv_out,      // [B, ch_local]
        int B) {
    constexpr int D = 128;
    constexpr int V = 64;
    constexpr int R = 3;
    const int k_base = h_local * D;
    const int v_base = h_local * D + R * h_local * D;
    const int ch_local = v_base + R * h_local * V;
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= ch_local) return;

    const int chunk = (B + gridDim.y - 1) / gridDim.y;
    const int t_begin = blockIdx.y * chunk;
    const int t_end   = min(B, t_begin + chunk);
    if (t_begin >= t_end) return;

    const float w0 = conv_w[ch * 4 + 0];
    const float w1 = conv_w[ch * 4 + 1];
    const float w2 = conv_w[ch * 4 + 2];
    const float w3 = conv_w[ch * 4 + 3];

    const bool is_q = (ch < k_base);
    const bool is_k = (!is_q && ch < v_base);
    const int loc = is_q ? ch : (is_k ? (ch - k_base) : (ch - v_base));
    const float * src_base = is_q ? (qkv + off_q + loc)
                           : is_k ? (qkv + off_k + loc)
                           : (wv_packed ? (qkv + off_v + loc) : (v_extra + loc));
    const int src_stride = (!is_q && !is_k && !wv_packed) ? (R * h_local * V) : packed_rows;

    float s0, s1, s2;
    if (t_begin == 0) {
        s0 = conv_state[ch * 3 + 0];
        s1 = conv_state[ch * 3 + 1];
        s2 = conv_state[ch * 3 + 2];
    } else if (t_begin == 1) {
        s0 = conv_state[ch * 3 + 1];
        s1 = conv_state[ch * 3 + 2];
        s2 = src_base[0];
    } else if (t_begin == 2) {
        s0 = conv_state[ch * 3 + 2];
        s1 = src_base[0];
        s2 = src_base[(size_t)src_stride];
    } else {
        s0 = src_base[(size_t)(t_begin - 3) * src_stride];
        s1 = src_base[(size_t)(t_begin - 2) * src_stride];
        s2 = src_base[(size_t)(t_begin - 1) * src_stride];
    }

    for (int t = t_begin; t < t_end; ++t) {
        float x = src_base[(size_t)t * src_stride];
        float acc = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        s0 = s1; s1 = s2; s2 = x;
        conv_out[(size_t)t * ch_local + ch] = silu_f(acc);
    }
}

__global__ void conv1d_save_state_kernel(
        const float * __restrict__ qkv,
        const float * __restrict__ v_extra,
        int packed_rows,
        int off_q,
        int off_k,
        int off_v,
        bool wv_packed,
        int h_local,
        float * __restrict__ conv_state,
        int B) {
    constexpr int D = 128;
    constexpr int V = 64;
    constexpr int R = 3;
    const int k_base = h_local * D;
    const int v_base = h_local * D + R * h_local * D;
    const int ch_local = v_base + R * h_local * V;
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= ch_local) return;

    const bool is_q = (ch < k_base);
    const bool is_k = (!is_q && ch < v_base);
    const int loc = is_q ? ch : (is_k ? (ch - k_base) : (ch - v_base));
    const float * src_base = is_q ? (qkv + off_q + loc)
                           : is_k ? (qkv + off_k + loc)
                           : (wv_packed ? (qkv + off_v + loc) : (v_extra + loc));
    const int src_stride = (!is_q && !is_k && !wv_packed) ? (R * h_local * V) : packed_rows;

    float s0, s1, s2;
    if (B >= 3) {
        s0 = src_base[(size_t)(B - 3) * src_stride];
        s1 = src_base[(size_t)(B - 2) * src_stride];
        s2 = src_base[(size_t)(B - 1) * src_stride];
    } else if (B == 2) {
        s0 = conv_state[ch * 3 + 2];
        s1 = src_base[0];
        s2 = src_base[(size_t)src_stride];
    } else if (B == 1) {
        s0 = conv_state[ch * 3 + 1];
        s1 = conv_state[ch * 3 + 2];
        s2 = src_base[0];
    } else {
        return;
    }
    conv_state[ch * 3 + 0] = s0;
    conv_state[ch * 3 + 1] = s1;
    conv_state[ch * 3 + 2] = s2;
}

// 96-block Shared-QK Householder-3 GDP over B tokens: grid=(h_local, 8), block=(32, 8)
// Warps 0..3 load & normalize q,k0,k1,k2 ONCE into smem; all 8 warps update 1 col of V=64 each!
__global__ void __launch_bounds__(256)
gdp_prefill_raw_kernel(
        const float * __restrict__ conv_out,  // [B, ch_local]
        const float * __restrict__ qkv,       // [B, packed_rows]
        int packed_rows,
        int off_g,
        int off_alpha,
        int off_beta,
        const float * __restrict__ ssm_a,
        const float * __restrict__ ssm_dt_b,
        float * __restrict__ ssm_state,       // [h_local, 64, 128]
        float * __restrict__ gdp_raw,         // [B, h_local * 64]
        int h_local,
        float decay_min,
        int B) {
    constexpr int D = 128;
    constexpr int V = 64;
    constexpr int R = 3;
    const int h = blockIdx.x;
    const int col_grp = blockIdx.y; // 0..7 -> 8 cols each
    const int lane = threadIdx.x;   // 0..31 -> 4 floats along D=128
    const int warp = threadIdx.y;   // 0..7  -> 1 col each
    const int c = col_grp * 8 + warp;

    const int k_base = h_local * D;
    const int v_base = h_local * D + R * h_local * D;
    const int ch_local = v_base + R * h_local * V;
    const float q_scale = 1.0f / sqrtf((float)D);
    const float a_h = ssm_a[h];
    const float dt_b_h = ssm_dt_b[h];

    __shared__ float s_qk[4][D];
    __shared__ float s_g_val;
    __shared__ float s_beta[3];

    float4 * st_p = reinterpret_cast<float4 *>(ssm_state + (size_t)(h * V + c) * D);
    float4 sv = st_p[lane];

    for (int t = 0; t < B; ++t) {
        const float * co = conv_out + (size_t)t * ch_local;
        const float * qr = qkv + (size_t)t * packed_rows;

        if (warp < 4) {
            const float * src = (warp == 0) ? (co + h * D)
                                            : (co + k_base + (warp - 1) * h_local * D + h * D);
            float4 v = reinterpret_cast<const float4 *>(src)[lane];
            float ss = warp_sum(v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w);
            float inv = rsqrtf(ss / 128.0f + (1e-6f / 128.0f)) * q_scale;
            reinterpret_cast<float4 *>(s_qk[warp])[lane] = make_float4(v.x*inv, v.y*inv, v.z*inv, v.w*inv);
        }
        if (warp == 4 && lane == 0) {
            float al = qr[off_alpha + h] + dt_b_h;
            float sp = (al > 20.0f) ? al : log1pf(expf(al));
            float g_log = sp * a_h;
            if (decay_min < 0.0f) g_log = fminf(fmaxf(g_log, decay_min), 0.0f);
            s_g_val = expf(g_log);
            s_beta[0] = 1.0f / (1.0f + expf(-qr[off_beta + 0 * h_local + h]));
            s_beta[1] = 1.0f / (1.0f + expf(-qr[off_beta + 1 * h_local + h]));
            s_beta[2] = 1.0f / (1.0f + expf(-qr[off_beta + 2 * h_local + h]));
        }
        __syncthreads();

        const float4 qv = reinterpret_cast<const float4 *>(s_qk[0])[lane];
        const float4 k0 = reinterpret_cast<const float4 *>(s_qk[1])[lane];
        const float4 k1 = reinterpret_cast<const float4 *>(s_qk[2])[lane];
        const float4 k2 = reinterpret_cast<const float4 *>(s_qk[3])[lane];
        const float g_val = s_g_val;
        const float b0 = s_beta[0], b1 = s_beta[1], b2 = s_beta[2];

        float v0 = co[v_base + 0 * h_local * V + h * V + c];
        float v1 = co[v_base + 1 * h_local * V + h * V + c];
        float v2 = co[v_base + 2 * h_local * V + h * V + c];

        float kv0 = warp_sum(sv.x*k0.x + sv.y*k0.y + sv.z*k0.z + sv.w*k0.w);
        float d0 = (v0 - g_val * kv0) * b0;
        sv.x = g_val*sv.x + k0.x*d0; sv.y = g_val*sv.y + k0.y*d0;
        sv.z = g_val*sv.z + k0.z*d0; sv.w = g_val*sv.w + k0.w*d0;

        float kv1 = warp_sum(sv.x*k1.x + sv.y*k1.y + sv.z*k1.z + sv.w*k1.w);
        float d1 = (v1 - kv1) * b1;
        sv.x += k1.x*d1; sv.y += k1.y*d1; sv.z += k1.z*d1; sv.w += k1.w*d1;

        float kv2 = warp_sum(sv.x*k2.x + sv.y*k2.y + sv.z*k2.z + sv.w*k2.w);
        float d2 = (v2 - kv2) * b2;
        sv.x += k2.x*d2; sv.y += k2.y*d2; sv.z += k2.z*d2; sv.w += k2.w*d2;

        float o = warp_sum(sv.x*qv.x + sv.y*qv.y + sv.z*qv.z + sv.w*qv.w);
        if (lane == 0) gdp_raw[(size_t)t * h_local * V + h * V + c] = (o * q_scale) * silu_f(qr[off_g + h * V + c]);
        __syncthreads();
    }
    st_p[lane] = sv;
}

// ================= 4B. Exact Chunkwise WY Tensor Core GDP (C=16, M=48) =================
// Reuses dead d_pf_v_extra (18.0 MiB) in sub-waves of 512 tokens -> 0 extra VRAM!
static constexpr int kGdpSubWave = 512;

__global__ void __launch_bounds__(256, 1)
gdp_wy_prep_kernel(
        const float * __restrict__ conv_out, // [B, ch_local]
        const float * __restrict__ qkv,      // [B, packed_rows]
        int packed_rows,
        int off_alpha,
        int off_beta,
        const float * __restrict__ ssm_a,
        const float * __restrict__ ssm_dt_b,
        int h_local,
        float decay_min,
        int sub_off,
        int sub_end,
        int n_ch,
        half  * __restrict__ ws_W,    // [h_local, n_ch, 48, 128]
        half  * __restrict__ ws_Kdec, // [h_local, n_ch, 48, 128]
        half  * __restrict__ ws_U,    // [h_local, n_ch, 48, 64]
        half  * __restrict__ ws_Qdec, // [h_local, n_ch, 16, 128]
        half  * __restrict__ ws_Mq,   // [h_local, n_ch, 16, 48]
        float * __restrict__ ws_cg) { // [h_local, n_ch]
    constexpr int D = 128;
    constexpr int V = 64;
    constexpr int R = 3;
    constexpr int C = 16;
    constexpr int M = 48;

    const int h  = blockIdx.x;
    const int ch = blockIdx.y;
    const int t0 = sub_off + ch * C;
    const int c_len = min(C, sub_end - t0);
    if (c_len <= 0) return;

    const int k_base   = h_local * D;
    const int v_base   = h_local * D + R * h_local * D;
    const int ch_local = v_base + R * h_local * V;
    const float q_scale = 1.0f / sqrtf((float)D);
    const float a_h     = ssm_a[h];
    const float dt_b_h  = ssm_dt_b[h];

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;

    __shared__ float s_A[M][M];      // 9216 B
    __shared__ float s_cum[M];       //  192 B
    __shared__ float s_beta[M];      //  192 B
    union SmemPrep {
        struct {
            half  k[M][136];         // 13056 B
            half  q[C][136];         //  4352 B
            float mq[C][M];          //  3072 B
        } kq;
        float wu[M][D + V];          // 36864 B (cols 0..127: W, cols 128..191: U)
    };
    __shared__ SmemPrep sm;          // 36864 B (total = 46464 B <= 48 KB)

    if (tid == 0) {
        float acc = 0.0f;
        for (int t_loc = 0; t_loc < C; ++t_loc) {
            if (t_loc < c_len) {
                const float * qr = qkv + (size_t)(t0 + t_loc) * packed_rows;
                float al = qr[off_alpha + h] + dt_b_h;
                float sp = (al > 20.0f) ? al : log1pf(expf(al));
                float g_log = sp * a_h;
                if (decay_min < 0.0f) g_log = fminf(fmaxf(g_log, decay_min), 0.0f);
                acc += g_log;
                s_cum[t_loc * 3 + 0] = acc;
                s_cum[t_loc * 3 + 1] = acc;
                s_cum[t_loc * 3 + 2] = acc;
                s_beta[t_loc * 3 + 0] = 1.0f / (1.0f + expf(-qr[off_beta + 0 * h_local + h]));
                s_beta[t_loc * 3 + 1] = 1.0f / (1.0f + expf(-qr[off_beta + 1 * h_local + h]));
                s_beta[t_loc * 3 + 2] = 1.0f / (1.0f + expf(-qr[off_beta + 2 * h_local + h]));
            } else {
                s_cum[t_loc * 3 + 0] = acc;
                s_cum[t_loc * 3 + 1] = acc;
                s_cum[t_loc * 3 + 2] = acc;
                s_beta[t_loc * 3 + 0] = 0.0f;
                s_beta[t_loc * 3 + 1] = 0.0f;
                s_beta[t_loc * 3 + 2] = 0.0f;
            }
        }
        ws_cg[(size_t)h * n_ch + ch] = expf(acc);
    }
    __syncthreads();

    const size_t idx_ch = (size_t)h * n_ch + ch;
    half * g_W    = ws_W    + idx_ch * (M * D);
    half * g_Kdec = ws_Kdec + idx_ch * (M * D);
    half * g_U    = ws_U    + idx_ch * (M * V);
    half * g_Qdec = ws_Qdec + idx_ch * (C * D);
    half * g_Mq   = ws_Mq   + idx_ch * (C * M);
    const float c_end = s_cum[M - 1];

    for (int vec = warp; vec < (M + C); vec += 8) {
        if (vec < M) {
            const int t_loc = vec / 3;
            const int u     = vec - t_loc * 3;
            float4 v = make_float4(0, 0, 0, 0);
            if (t_loc < c_len) {
                const float * src = conv_out + (size_t)(t0 + t_loc) * ch_local + k_base + u * h_local * D + h * D;
                float4 rv = reinterpret_cast<const float4 *>(src)[lane];
                float ss = warp_sum(rv.x*rv.x + rv.y*rv.y + rv.z*rv.z + rv.w*rv.w);
                float inv = rsqrtf(ss / 128.0f + (1e-6f / 128.0f)) * q_scale;
                v = make_float4(rv.x*inv, rv.y*inv, rv.z*inv, rv.w*inv);
            }
            const int d0 = lane * 4;
            half2 * k_sm = reinterpret_cast<half2 *>(&sm.kq.k[vec][d0]);
            k_sm[0] = __floats2half2_rn(v.x, v.y);
            k_sm[1] = __floats2half2_rn(v.z, v.w);

            const float f_kd = expf(c_end - s_cum[vec]);
            half2 * kd_dst = reinterpret_cast<half2 *>(g_Kdec + vec * D + d0);
            kd_dst[0] = __floats2half2_rn(v.x * f_kd, v.y * f_kd);
            kd_dst[1] = __floats2half2_rn(v.z * f_kd, v.w * f_kd);

            const float f_w0 = s_beta[vec] * expf(s_cum[vec]);
            half2 * w_dst = reinterpret_cast<half2 *>(g_W + vec * D + d0);
            w_dst[0] = __floats2half2_rn(v.x * f_w0, v.y * f_w0);
            w_dst[1] = __floats2half2_rn(v.z * f_w0, v.w * f_w0);
        } else {
            const int t_loc = vec - M;
            float4 v = make_float4(0, 0, 0, 0);
            if (t_loc < c_len) {
                const float * src = conv_out + (size_t)(t0 + t_loc) * ch_local + h * D;
                float4 rv = reinterpret_cast<const float4 *>(src)[lane];
                float ss = warp_sum(rv.x*rv.x + rv.y*rv.y + rv.z*rv.z + rv.w*rv.w);
                float inv = rsqrtf(ss / 128.0f + (1e-6f / 128.0f)) * q_scale;
                v = make_float4(rv.x*inv, rv.y*inv, rv.z*inv, rv.w*inv);
            }
            const int d0 = lane * 4;
            half2 * q_sm = reinterpret_cast<half2 *>(&sm.kq.q[t_loc][d0]);
            q_sm[0] = __floats2half2_rn(v.x, v.y);
            q_sm[1] = __floats2half2_rn(v.z, v.w);

            const float f_qd = expf(s_cum[t_loc * 3 + 2]);
            half2 * qd_dst = reinterpret_cast<half2 *>(g_Qdec + t_loc * D + d0);
            qd_dst[0] = __floats2half2_rn(v.x * f_qd, v.y * f_qd);
            qd_dst[1] = __floats2half2_rn(v.z * f_qd, v.w * f_qd);
        }
    }
    __syncthreads();

    for (int tile = warp; tile < 12; tile += 8) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        if (tile < 9) {
            const int tm = (tile / 3) * 16;
            const int tn = (tile % 3) * 16;
#pragma unroll
            for (int kd = 0; kd < D; kd += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, &sm.kq.k[tm][kd], 136);
                wmma::load_matrix_sync(fb, &sm.kq.k[tn][kd], 136);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            wmma::store_matrix_sync(&s_A[tm][tn], acc, M, wmma::mem_row_major);
        } else {
            const int tn = (tile - 9) * 16;
#pragma unroll
            for (int kd = 0; kd < D; kd += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, &sm.kq.q[0][kd], 136);
                wmma::load_matrix_sync(fb, &sm.kq.k[tn][kd], 136);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            wmma::store_matrix_sync(&sm.kq.mq[0][tn], acc, M, wmma::mem_row_major);
        }
    }
    __syncthreads();

    for (int idx = tid; idx < M * M; idx += 256) {
        const int i = idx / M;
        const int j = idx - i * M;
        s_A[i][j] = (j < i) ? (s_A[i][j] * s_beta[i] * expf(s_cum[i] - s_cum[j])) : 0.0f;
    }
    for (int idx = tid; idx < C * M; idx += 256) {
        const int t_loc = idx / M;
        const int j     = idx - t_loc * M;
        const int last_j = t_loc * 3 + 2;
        const float v = (t_loc < c_len && j <= last_j) ? (sm.kq.mq[t_loc][j] * expf(s_cum[last_j] - s_cum[j])) : 0.0f;
        g_Mq[idx] = __float2half(v);
    }
    __syncthreads();

    // Load BOTH W0 (cols 0..127) and beta*V (cols 128..191) into sm.wu[48][192]
    for (int idx = tid; idx < M * D; idx += 256) {
        sm.wu[idx >> 7][idx & 127] = __half2float(g_W[idx]);
    }
    for (int idx = tid; idx < M * V; idx += 256) {
        const int i = idx >> 6;
        const int c = idx & 63;
        const int t_loc = i / 3;
        const int u     = i - t_loc * 3;
        float val = 0.0f;
        if (t_loc < c_len) {
            val = s_beta[i] * conv_out[(size_t)(t0 + t_loc) * ch_local + v_base + u * h_local * V + h * V + c];
        }
        sm.wu[i][D + c] = val;
    }
    __syncthreads();

    // Simultaneous FP32 forward substitution for W (0..127) AND U (128..191)!
    if (tid < (D + V)) {
        for (int i = 1; i < M; ++i) {
            float acc = sm.wu[i][tid];
            for (int m = 0; m < i; ++m) acc -= s_A[i][m] * sm.wu[m][tid];
            sm.wu[i][tid] = acc;
        }
    }
    __syncthreads();

    for (int idx = tid; idx < M * D; idx += 256) {
        g_W[idx] = __float2half(sm.wu[idx >> 7][idx & 127]);
    }
    for (int idx = tid; idx < M * V; idx += 256) {
        g_U[idx] = __float2half(sm.wu[idx >> 6][D + (idx & 63)]);
    }
}

__global__ void __launch_bounds__(128, 2)
gdp_wy_scan_kernel(
        const float * __restrict__ qkv,      // [B, packed_rows]
        int packed_rows,
        int off_g,
        float * __restrict__ ssm_state,      // [h_local, 64, 128]
        float * __restrict__ gdp_raw,        // [B, h_local * 64]
        int h_local,
        int sub_off,
        int sub_end,
        int n_ch,
        const half  * __restrict__ ws_W,
        const half  * __restrict__ ws_Kdec,
        const half  * __restrict__ ws_U,
        const half  * __restrict__ ws_Qdec,
        const half  * __restrict__ ws_Mq,
        const float * __restrict__ ws_cg) {
    constexpr int D = 128;
    constexpr int V = 64;
    constexpr int C = 16;
    constexpr int M = 48;

    const int h     = blockIdx.x;
    const int v_blk = blockIdx.y; // 0..3 -> 16 cols each
    const int v0    = v_blk * 16;
    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y; // 0..3
    const int tid   = warp * 32 + lane;
    const float q_scale = 1.0f / sqrtf((float)D);

    __shared__ float s_S_f32[D][16]; // 8192 B
    __shared__ half  s_S_f16[D][24]; // 6144 B
    __shared__ half  s_W[M][136];    // 13056 B (reused for K_dec)
    __shared__ half  s_Q[C][136];    // 4352 B  (reused for M_q)
    __shared__ half  s_U[M][24];     // 2304 B
    __shared__ float s_tmp[64][16];  // 4096 B (rows 0..47: W@S, rows 48..63: Q@S + O_intra)

    for (int idx = tid; idx < 16 * D; idx += 128) {
        const int vc = idx >> 7;
        const int d  = idx & 127;
        const float sv = ssm_state[(size_t)(h * V + v0 + vc) * D + d];
        s_S_f32[d][vc] = sv;
        s_S_f16[d][vc] = __float2half(sv);
    }
    __syncthreads();

    for (int ch = 0; ch < n_ch; ++ch) {
        const int t0 = sub_off + ch * C;
        const size_t idx_ch = (size_t)h * n_ch + ch;
        const half * g_W    = ws_W    + idx_ch * (M * D);
        const half * g_Kdec = ws_Kdec + idx_ch * (M * D);
        const half * g_U    = ws_U    + idx_ch * (M * V);
        const half * g_Qdec = ws_Qdec + idx_ch * (C * D);
        const half * g_Mq   = ws_Mq   + idx_ch * (C * M);
        const float cg      = ws_cg[idx_ch];

        for (int idx = tid; idx < M * (D / 8); idx += 128) {
            const int r = idx >> 4;
            const int c = (idx & 15) * 8;
            *reinterpret_cast<uint4 *>(&s_W[r][c]) = __ldg(reinterpret_cast<const uint4 *>(g_W + r * D + c));
        }
        for (int idx = tid; idx < C * (D / 8); idx += 128) {
            const int r = idx >> 4;
            const int c = (idx & 15) * 8;
            *reinterpret_cast<uint4 *>(&s_Q[r][c]) = __ldg(reinterpret_cast<const uint4 *>(g_Qdec + r * D + c));
        }
        __syncthreads();

        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            const half * a_base = (warp < 3) ? &s_W[warp * 16][0] : &s_Q[0][0];
#pragma unroll
            for (int kd = 0; kd < D; kd += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, a_base + kd, 136);
                wmma::load_matrix_sync(fb, &s_S_f16[kd][0], 24);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            wmma::store_matrix_sync(&s_tmp[warp * 16][0], acc, 16, wmma::mem_row_major);
        }
        __syncthreads();

        for (int idx = tid; idx < M * 16; idx += 128) {
            const int r  = idx >> 4;
            const int vc = idx & 15;
            s_U[r][vc] = __float2half(__half2float(g_U[r * V + v0 + vc]) - s_tmp[r][vc]);
        }
        for (int idx = tid; idx < D * 16; idx += 128) {
            s_S_f32[idx >> 4][idx & 15] *= cg;
        }
        for (int idx = tid; idx < M * (D / 8); idx += 128) {
            const int r = idx >> 4;
            const int c = (idx & 15) * 8;
            *reinterpret_cast<uint4 *>(&s_W[r][c]) = __ldg(reinterpret_cast<const uint4 *>(g_Kdec + r * D + c));
        }
        for (int idx = tid; idx < C * (M / 8); idx += 128) {
            const int r = idx / 6;
            const int c = (idx - r * 6) * 8;
            *reinterpret_cast<uint4 *>(&s_Q[r][c]) = __ldg(reinterpret_cast<const uint4 *>(g_Mq + r * M + c));
        }
        __syncthreads();

        if (warp == 0) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_o;
            wmma::load_matrix_sync(acc_o, &s_tmp[48][0], 16, wmma::mem_row_major);
#pragma unroll
            for (int km = 0; km < M; km += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, &s_Q[0][km], 136);
                wmma::load_matrix_sync(fb, &s_U[km][0], 24);
                wmma::mma_sync(acc_o, fa, fb, acc_o);
            }
            wmma::store_matrix_sync(&s_tmp[48][0], acc_o, 16, wmma::mem_row_major);
        }
#pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
            const int d_off = (warp * 2 + dt) * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_s;
            wmma::load_matrix_sync(acc_s, &s_S_f32[d_off][0], 16, wmma::mem_row_major);
#pragma unroll
            for (int km = 0; km < M; km += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, &s_W[km][d_off], 136);
                wmma::load_matrix_sync(fb, &s_U[km][0], 24);
                wmma::mma_sync(acc_s, fa, fb, acc_s);
            }
            wmma::store_matrix_sync(&s_S_f32[d_off][0], acc_s, 16, wmma::mem_row_major);
        }
        __syncthreads();

        for (int idx = tid; idx < D * 16; idx += 128) {
            const int d  = idx >> 4;
            const int vc = idx & 15;
            s_S_f16[d][vc] = __float2half(s_S_f32[d][vc]);
        }
        for (int idx = tid; idx < C * 16; idx += 128) {
            const int t_loc = idx >> 4;
            const int vc    = idx & 15;
            const int t     = t0 + t_loc;
            if (t < sub_end) {
                const float g_in = qkv[(size_t)t * packed_rows + off_g + h * V + v0 + vc];
                gdp_raw[(size_t)t * h_local * V + h * V + v0 + vc] = (s_tmp[48 + t_loc][vc] * q_scale) * silu_f(g_in);
            }
        }
        __syncthreads();
    }

    for (int idx = tid; idx < 16 * D; idx += 128) {
        const int vc = idx >> 7;
        const int d  = idx & 127;
        ssm_state[(size_t)(h * V + v0 + vc) * D + d] = s_S_f32[d][vc];
    }
}

__global__ void gdp_rms_norm_f16_batch_kernel(
        const float * __restrict__ gdp_raw,  // [B * h_local, 64]
        const float * __restrict__ ssm_norm, // [h_local, 64]
        half * __restrict__ out_f16,         // [B * h_local, 64]
        int h_local,
        float rms_eps) {
    const int bh = blockIdx.x;
    const int h = bh % h_local;
    const int lane = threadIdx.x; // 0..31 (2 elems/lane)
    const float x0 = gdp_raw[(size_t)bh * 64 + lane];
    const float x1 = gdp_raw[(size_t)bh * 64 + lane + 32];
    const float ss = warp_sum(x0 * x0 + x1 * x1);
    const float inv = rsqrtf(ss / 64.0f + rms_eps);
    out_f16[(size_t)bh * 64 + lane]      = __float2half(x0 * inv * ssm_norm[h * 64 + lane]);
    out_f16[(size_t)bh * 64 + lane + 32] = __float2half(x1 * inv * ssm_norm[h * 64 + lane + 32]);
}

// ================= 5. Batched MQA Causal FlashAttention over Q8_0 KV =================

__global__ void mqa_kv_store_batch_q8_kernel(
        const float * __restrict__ qkv,
        const float * __restrict__ v_extra,
        int packed_rows,
        int off_k,
        int off_v,
        bool wv_packed,
        int8_t * __restrict__ k_qs,
        half   * __restrict__ k_sc,
        int8_t * __restrict__ v_qs,
        half   * __restrict__ v_sc,
        int start_pos,
        int rank) {
    const int t = blockIdx.x;
    const int pos = start_pos + t;
    if ((pos & 1) != rank) return;
    const int lpos = pos >> 1;
    const int lane = threadIdx.x;
    const int blk  = threadIdx.y; // 0..7
    const int d    = blk * 32 + lane;
    const float * kp = qkv + (size_t)t * packed_rows + off_k;
    const float * vp = wv_packed ? (qkv + (size_t)t * packed_rows + off_v) : (v_extra + (size_t)t * 256);
    const size_t q_off = (size_t)lpos * 256 + d;
    const size_t s_off = (size_t)lpos * 8 + blk;
    {
        float val = kp[d];
        float amax = fabsf(val);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        float sc = amax / 127.0f;
        k_qs[q_off] = (amax == 0.0f) ? 0 : (int8_t)rintf(val / sc);
        if (lane == 0) k_sc[s_off] = __float2half(sc);
    }
    {
        float val = vp[d];
        float amax = fabsf(val);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        float sc = amax / 127.0f;
        v_qs[q_off] = (amax == 0.0f) ? 0 : (int8_t)rintf(val / sc);
        if (lane == 0) v_sc[s_off] = __float2half(sc);
    }
}

__global__ void mqa_pack_q_f16_kernel(
        const float * __restrict__ qkv,
        int packed_rows,
        int off_q,
        half * __restrict__ dst_q) {
    const int t = blockIdx.x;
    const float * qp = qkv + (size_t)t * packed_rows + off_q;
    half * dp = dst_q + (size_t)t * 2048;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) dp[i] = __float2half(qp[i]);
}

__global__ void mqa_unpack_q_all_kernel(
        const half * __restrict__ my_q,
        const half * __restrict__ peer_q,
        half * __restrict__ q_all, // [B, 16, 256]
        int rank) {
    const int t = blockIdx.x;
    const half * q0 = (rank == 0) ? my_q : peer_q;
    const half * q1 = (rank == 0) ? peer_q : my_q;
    half * dst = q_all + (size_t)t * 4096;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        dst[i]        = q0[(size_t)t * 2048 + i];
        dst[2048 + i] = q1[(size_t)t * 2048 + i];
    }
}

// FlashAttention-2 style WMMA FP16 Tensor Core Sharded MQA Prefill!
// Q_rows = 64 (4 consecutive query tokens x 16 heads), KV_TILE = 32
// grid = dim3((B + 3) / 4), block = dim3(32, 8), dynamic smem = kMqaPrefillSmemBytes (56592 B)
// Writes NORMALIZED o = sum(p*v)/l_run into mlo_all [B, 16, 260] so FP16 peer packing never overflows!
static constexpr size_t kMqaPrefillSmemBytes = 56592;

__global__ void __launch_bounds__(256, 1)
mqa_prefill_q8kv_sharded_kernel(
        const half   * __restrict__ q_all,   // [B, 16, 256]
        const int8_t * __restrict__ k_qs,
        const half   * __restrict__ k_sc,
        const int8_t * __restrict__ v_qs,
        const half   * __restrict__ v_sc,
        float * __restrict__ mlo_all,        // [B, 16, 260]
        int start_pos,
        int B,
        int rank) {
    extern __shared__ uint8_t smem_raw[];
    half  * s_q            = reinterpret_cast<half  *>(smem_raw);          // [64][264] = 33792 B
    half  * s_kv           = reinterpret_cast<half  *>(smem_raw + 33792);  // [32][264] = 16896 B
    float * s_s            = reinterpret_cast<float *>(s_kv);              // [64][32]  =  8192 B
    float * s_resc         = reinterpret_cast<float *>(s_kv);              // [16][256] = 16384 B
    half  * s_p            = reinterpret_cast<half  *>(smem_raw + 50688);  // [64][40]  =  5120 B
    float * s_m            = reinterpret_cast<float *>(smem_raw + 55808);  // [64]      =   256 B
    float * s_l            = reinterpret_cast<float *>(smem_raw + 56064);  // [64]      =   256 B
    float * s_pold         = reinterpret_cast<float *>(smem_raw + 56320);  // [64]      =   256 B
    int   * s_need_rescale = reinterpret_cast<int   *>(smem_raw + 56576);  // [4]       =    16 B

    // Reverse causal block order for wave balance
    const int q_blk = (gridDim.x - 1) - blockIdx.x;
    const int qt0   = q_blk * 4;
    const int lane  = threadIdx.x; // 0..31
    const int warp  = threadIdx.y; // 0..7
    const int tid   = warp * 32 + lane;

    // Coalesced uint4 load of Q[64][256] -> s_q[64][264] (each uint4 = 8 halves)
    for (int idx = tid; idx < 64 * 32; idx += 256) {
        const int r   = idx >> 5;   // 0..63
        const int seg = idx & 31;   // 0..31
        const int qm  = r >> 4;     // 0..3
        const int h   = r & 15;     // 0..15
        const int qt  = qt0 + qm;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (qt < B) {
            const uint4 * qp = reinterpret_cast<const uint4 *>(q_all + ((size_t)qt * 16 + h) * 256);
            v = __ldg(qp + seg);
        }
        reinterpret_cast<uint4 *>(s_q + r * 264)[seg] = v;
    }
    if (tid < 64) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
    }

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_o[4][2];
#pragma unroll
    for (int qm = 0; qm < 4; ++qm) {
        wmma::fill_fragment(acc_o[qm][0], 0.0f);
        wmma::fill_fragment(acc_o[qm][1], 0.0f);
    }
    __syncthreads();

    const int blk_q_end = min(B, qt0 + 4);
    const int blk_end_global = start_pos + blk_q_end;
    const int blk_end_loc = (rank == 0) ? ((blk_end_global + 1) >> 1) : (blk_end_global >> 1);
    const int blk_full_loc = (start_pos + qt0) >> 1;

    const int tk_base = tid >> 4;  // 0..15
    const int seg     = tid & 15;  // 0..15 (16 elems/thread)
    const int col     = seg * 16;
    const int blk     = seg >> 1;  // 0..7
    const int wm      = warp >> 1; // 0..3 (for Q@K^T)
    const int wn      = warp & 1;  // 0..1 (for Q@K^T)
    const int d_base  = warp * 32; // 0..224 (for P@V and rescale)
    const float scale = 1.0f / 16.0f;

    struct KvReg { uint4 q0, q1; float sc0, sc1; };

    auto prefetch_kv = [&](const int8_t * qs, const half * sc_p, int t0, int tn) -> KvReg {
        KvReg r;
        r.q0 = make_uint4(0, 0, 0, 0);
        r.q1 = make_uint4(0, 0, 0, 0);
        r.sc0 = 0.0f;
        r.sc1 = 0.0f;
        if (tk_base < tn) {
            const int t = t0 + tk_base;
            r.q0  = __ldg(reinterpret_cast<const uint4 *>(qs + (size_t)t * 256) + seg);
            r.sc0 = __half2float(__ldg(&sc_p[(size_t)t * 8 + blk]));
        }
        if (tk_base + 16 < tn) {
            const int t = t0 + tk_base + 16;
            r.q1  = __ldg(reinterpret_cast<const uint4 *>(qs + (size_t)t * 256) + seg);
            r.sc1 = __half2float(__ldg(&sc_p[(size_t)t * 8 + blk]));
        }
        return r;
    };

    auto store_kv_reg = [&](const KvReg & r, int tn) {
        if (tk_base < tn) {
            const uint4 qv = r.q0;
            const float sc = r.sc0;
            half2 * dst2 = reinterpret_cast<half2 *>(s_kv + tk_base * 264 + col);
            dst2[0] = __floats2half2_rn((float)(int8_t)((qv.x >>  0) & 0xFF) * sc, (float)(int8_t)((qv.x >>  8) & 0xFF) * sc);
            dst2[1] = __floats2half2_rn((float)(int8_t)((qv.x >> 16) & 0xFF) * sc, (float)(int8_t)((qv.x >> 24) & 0xFF) * sc);
            dst2[2] = __floats2half2_rn((float)(int8_t)((qv.y >>  0) & 0xFF) * sc, (float)(int8_t)((qv.y >>  8) & 0xFF) * sc);
            dst2[3] = __floats2half2_rn((float)(int8_t)((qv.y >> 16) & 0xFF) * sc, (float)(int8_t)((qv.y >> 24) & 0xFF) * sc);
            dst2[4] = __floats2half2_rn((float)(int8_t)((qv.z >>  0) & 0xFF) * sc, (float)(int8_t)((qv.z >>  8) & 0xFF) * sc);
            dst2[5] = __floats2half2_rn((float)(int8_t)((qv.z >> 16) & 0xFF) * sc, (float)(int8_t)((qv.z >> 24) & 0xFF) * sc);
            dst2[6] = __floats2half2_rn((float)(int8_t)((qv.w >>  0) & 0xFF) * sc, (float)(int8_t)((qv.w >>  8) & 0xFF) * sc);
            dst2[7] = __floats2half2_rn((float)(int8_t)((qv.w >> 16) & 0xFF) * sc, (float)(int8_t)((qv.w >> 24) & 0xFF) * sc);
        } else {
            uint4 * dst4 = reinterpret_cast<uint4 *>(s_kv + tk_base * 264 + col);
            dst4[0] = make_uint4(0, 0, 0, 0);
            dst4[1] = make_uint4(0, 0, 0, 0);
        }
        const int tk1 = tk_base + 16;
        if (tk1 < tn) {
            const uint4 qv = r.q1;
            const float sc = r.sc1;
            half2 * dst2 = reinterpret_cast<half2 *>(s_kv + tk1 * 264 + col);
            dst2[0] = __floats2half2_rn((float)(int8_t)((qv.x >>  0) & 0xFF) * sc, (float)(int8_t)((qv.x >>  8) & 0xFF) * sc);
            dst2[1] = __floats2half2_rn((float)(int8_t)((qv.x >> 16) & 0xFF) * sc, (float)(int8_t)((qv.x >> 24) & 0xFF) * sc);
            dst2[2] = __floats2half2_rn((float)(int8_t)((qv.y >>  0) & 0xFF) * sc, (float)(int8_t)((qv.y >>  8) & 0xFF) * sc);
            dst2[3] = __floats2half2_rn((float)(int8_t)((qv.y >> 16) & 0xFF) * sc, (float)(int8_t)((qv.y >> 24) & 0xFF) * sc);
            dst2[4] = __floats2half2_rn((float)(int8_t)((qv.z >>  0) & 0xFF) * sc, (float)(int8_t)((qv.z >>  8) & 0xFF) * sc);
            dst2[5] = __floats2half2_rn((float)(int8_t)((qv.z >> 16) & 0xFF) * sc, (float)(int8_t)((qv.z >> 24) & 0xFF) * sc);
            dst2[6] = __floats2half2_rn((float)(int8_t)((qv.w >>  0) & 0xFF) * sc, (float)(int8_t)((qv.w >>  8) & 0xFF) * sc);
            dst2[7] = __floats2half2_rn((float)(int8_t)((qv.w >> 16) & 0xFF) * sc, (float)(int8_t)((qv.w >> 24) & 0xFF) * sc);
        } else {
            uint4 * dst4 = reinterpret_cast<uint4 *>(s_kv + tk1 * 264 + col);
            dst4[0] = make_uint4(0, 0, 0, 0);
            dst4[1] = make_uint4(0, 0, 0, 0);
        }
    };

    KvReg k_reg;
    if (blk_end_loc > 0) {
        k_reg = prefetch_kv(k_qs, k_sc, 0, min(32, blk_end_loc));
    }

    for (int t0 = 0; t0 < blk_end_loc; t0 += 32) {
        const int tn = min(32, blk_end_loc - t0);

        // 1. Unpack prefetched K_tile[32][256]
        store_kv_reg(k_reg, tn);
        __syncthreads();

        // Issue V prefetch IMMEDIATELY to overlap DRAM latency with Q@K^T + Softmax!
        KvReg v_reg = prefetch_kv(v_qs, v_sc, t0, tn);

        // 2. S = Q[64, 256] @ K[32, 256]^T on Tensor Cores
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_s;
        wmma::fill_fragment(acc_s, 0.0f);
#pragma unroll
        for (int kd = 0; kd < 256; kd += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fq;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fk;
            wmma::load_matrix_sync(fq, s_q  + (wm * 16) * 264 + kd, 264);
            wmma::load_matrix_sync(fk, s_kv + (wn * 16) * 264 + kd, 264);
            wmma::mma_sync(acc_s, fq, fk, acc_s);
        }
        __syncthreads();

        wmma::store_matrix_sync(s_s + (wm * 16) * 32 + (wn * 16), acc_s, 32, wmma::mem_row_major);
        if (tid < 4) s_need_rescale[tid] = 0;
        __syncthreads();

        // 3. Online Softmax over s_s[64][32] -> s_p[64][40]
        if (t0 + 32 <= blk_full_loc && qt0 + 3 < B) {
            // Branchless fast-path (all 32 KV tokens strictly valid & causal for all 4 query tokens)
#pragma unroll
            for (int ri = 0; ri < 8; ++ri) {
                const int r = warp * 8 + ri;
                const int qm = r >> 4;
                const float s = s_s[r * 32 + lane] * scale;
                float m_tile = s;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, off));
                }
                const float m_old = s_m[r];
                const float l_old = s_l[r];
                const float m_new = fmaxf(m_old, m_tile);
                const float p_old = (m_old == -FLT_MAX) ? 0.0f : __expf(m_old - m_new);
                const float p     = __expf(s - m_new);
                const float l_tile = warp_sum(p);
                s_p[r * 40 + lane] = __float2half(p);
                if (lane == 0) {
                    s_m[r]    = m_new;
                    s_l[r]    = l_old * p_old + l_tile;
                    s_pold[r] = p_old;
                    if (m_old != -FLT_MAX && m_new > m_old) s_need_rescale[qm] = 1;
                }
            }
        } else {
            const int g_pos = 2 * (t0 + lane) + rank;
#pragma unroll
            for (int ri = 0; ri < 8; ++ri) {
                const int r     = warp * 8 + ri;
                const int qm    = r >> 4;
                const int qt    = qt0 + qm;
                const int q_pos = (qt < B) ? (start_pos + qt) : -1;
                const float s   = (lane < tn && g_pos <= q_pos) ? (s_s[r * 32 + lane] * scale) : -FLT_MAX;

                float m_tile = s;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, off));
                }
                const float m_old = s_m[r];
                const float l_old = s_l[r];
                const float m_new = fmaxf(m_old, m_tile);
                const float p_old = (m_old == -FLT_MAX || m_new == -FLT_MAX) ? 0.0f : __expf(m_old - m_new);
                const float p     = (s     == -FLT_MAX || m_new == -FLT_MAX) ? 0.0f : __expf(s     - m_new);
                const float l_tile = warp_sum(p);

                s_p[r * 40 + lane] = __float2half(p);
                if (lane == 0) {
                    s_m[r]    = m_new;
                    s_l[r]    = l_old * p_old + l_tile;
                    s_pold[r] = p_old;
                    if (m_old != -FLT_MAX && m_new > m_old) s_need_rescale[qm] = 1;
                }
            }
        }
        __syncthreads();

        // 4. Rare per-token rescale of acc_o[qm][0..1]
#pragma unroll
        for (int qm = 0; qm < 4; ++qm) {
            if (s_need_rescale[qm]) {
                wmma::store_matrix_sync(s_resc + d_base + 0,  acc_o[qm][0], 256, wmma::mem_row_major);
                wmma::store_matrix_sync(s_resc + d_base + 16, acc_o[qm][1], 256, wmma::mem_row_major);
                __syncthreads();
                for (int idx = tid; idx < 16 * 256; idx += 256) {
                    s_resc[idx] *= s_pold[qm * 16 + (idx >> 8)];
                }
                __syncthreads();
                wmma::load_matrix_sync(acc_o[qm][0], s_resc + d_base + 0,  256, wmma::mem_row_major);
                wmma::load_matrix_sync(acc_o[qm][1], s_resc + d_base + 16, 256, wmma::mem_row_major);
                __syncthreads();
            }
        }

        // 5. Unpack prefetched V_tile[32][256] into s_kv
        store_kv_reg(v_reg, tn);
        __syncthreads();

        // Issue NEXT K prefetch IMMEDIATELY to overlap DRAM latency with P@V WMMA!
        if (t0 + 32 < blk_end_loc) {
            k_reg = prefetch_kv(k_qs, k_sc, t0 + 32, min(32, blk_end_loc - (t0 + 32)));
        }

#pragma unroll
        for (int kv_k = 0; kv_k < 32; kv_k += 16) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fv0, fv1;
            wmma::load_matrix_sync(fv0, s_kv + kv_k * 264 + d_base + 0,  264);
            wmma::load_matrix_sync(fv1, s_kv + kv_k * 264 + d_base + 16, 264);
#pragma unroll
            for (int qm = 0; qm < 4; ++qm) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fp;
                wmma::load_matrix_sync(fp, s_p + (qm * 16) * 40 + kv_k, 40);
                wmma::mma_sync(acc_o[qm][0], fp, fv0, acc_o[qm][0]);
                wmma::mma_sync(acc_o[qm][1], fp, fv1, acc_o[qm][1]);
            }
        }
        __syncthreads();
    }

    // Final NORMALIZED store to mlo_all [B, 16, 260] (dst[0]=m, dst[1]=l, dst[4..259]=o/l)
#pragma unroll
    for (int qm = 0; qm < 4; ++qm) {
        const int qt = qt0 + qm;
        if (qt >= B) break;
        wmma::store_matrix_sync(s_resc + d_base + 0,  acc_o[qm][0], 256, wmma::mem_row_major);
        wmma::store_matrix_sync(s_resc + d_base + 16, acc_o[qm][1], 256, wmma::mem_row_major);
        __syncthreads();
        if (tid < 16) {
            float * dst = mlo_all + ((size_t)qt * 16 + tid) * 260;
            dst[0] = s_m[qm * 16 + tid];
            dst[1] = s_l[qm * 16 + tid];
        }
        for (int idx = tid; idx < 16 * 64; idx += 256) {
            const int h     = idx >> 6; // 0..15
            const int c4    = idx & 63; // 0..63
            const float l   = s_l[qm * 16 + h];
            const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
            float4 v = reinterpret_cast<const float4 *>(s_resc + h * 256)[c4];
            v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
            float * dst = mlo_all + ((size_t)qt * 16 + h) * 260 + 4;
            reinterpret_cast<float4 *>(dst)[c4] = v;
        }
        __syncthreads();
    }
}

// Pack peer 8 heads (m,l as float + NORMALIZED o as half) into ar_buf [B, 2080] halves
// Normalized o stays bounded (no FP16 overflow even at 1M+ context!)
__global__ void mqa_pack_peer_mlo_kernel(
        const float * __restrict__ mlo_all, // [B, 16, 260]
        half * __restrict__ ar_buf,         // stride 2080 halves per token
        int rank) {
    const int t = blockIdx.x;
    const int peer_h0 = (1 - rank) * 8;
    half * dst = ar_buf + (size_t)t * 2080;
    float * dst_ml = reinterpret_cast<float *>(dst);
    half * dst_o = dst + 32; // 16 floats = 32 halves
    for (int hl = threadIdx.x; hl < 8; hl += blockDim.x) {
        const float * src = mlo_all + ((size_t)t * 16 + peer_h0 + hl) * 260;
        dst_ml[hl * 2 + 0] = src[0];
        dst_ml[hl * 2 + 1] = src[1];
    }
    for (int idx = threadIdx.x; idx < 2048; idx += blockDim.x) {
        int hl = idx >> 8;
        int d  = idx & 255;
        const float * src = mlo_all + ((size_t)t * 16 + peer_h0 + hl) * 260;
        dst_o[idx] = __float2half(src[4 + d]);
    }
}

__global__ void mqa_merge_pf_sharded_kernel(
        const float * __restrict__ mlo_all,     // [B, 16, 260] (o is normalized!)
        const half  * __restrict__ peer_ar_buf, // stride 2080 halves per token (o is normalized!)
        half * __restrict__ out_f16,            // [B, 2048]
        int rank) {
    const int t = blockIdx.x;
    const int my_h0 = rank * 8;
    const half * p_src = peer_ar_buf + (size_t)t * 2080;
    const float * p_ml = reinterpret_cast<const float *>(p_src);
    const half * p_o = p_src + 32;
    for (int idx = threadIdx.x; idx < 2048; idx += blockDim.x) {
        int hl = idx >> 8;
        int d  = idx & 255;
        const float * loc = mlo_all + ((size_t)t * 16 + my_h0 + hl) * 260;
        float ma = loc[0], la = loc[1], oa = loc[4 + d];
        float mb = p_ml[hl * 2 + 0], lb = p_ml[hl * 2 + 1], ob = __half2float(p_o[idx]);
        float m_all = fmaxf(ma, mb);
        float wa = (ma == -FLT_MAX) ? 0.0f : __expf(ma - m_all);
        float wb = (mb == -FLT_MAX) ? 0.0f : __expf(mb - m_all);
        float eff_a = la * wa;
        float eff_b = lb * wb;
        float l_all = eff_a + eff_b;
        float out_v = (l_all > 0.0f) ? ((oa * eff_a + ob * eff_b) / l_all) : 0.0f;
        out_f16[(size_t)t * 2048 + idx] = __float2half(out_v);
    }
}

// ================= 6. Batched Router, Bucket Sort, & Grouped MXFP4 MoE =================

__global__ void router_top10_batch_kernel(
        const float * __restrict__ logits, // [B, 512]
        const float * __restrict__ bias,   // [512]
        int32_t * __restrict__ topk_ids,   // [B, 10]
        float * __restrict__ topk_w,       // [B, 10]
        float w_scale) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float * lr = logits + (size_t)t * 512;
    const int i0 = tid, i1 = tid + 256;
    float p0 = 1.0f / (1.0f + expf(-lr[i0]));
    float p1 = 1.0f / (1.0f + expf(-lr[i1]));
    float s0 = p0 + bias[i0];
    float s1 = p1 + bias[i1];

    __shared__ float s_rv[8];
    __shared__ int   s_ri[8];
    __shared__ float s_rp[8];

    int32_t * o_id = topk_ids + (size_t)t * 10;
    float   * o_w  = topk_w   + (size_t)t * 10;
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
            o_id[k] = ri; o_w[k] = rp; w_sum += rp; s_ri[0] = ri;
        }
        __syncthreads();
        int win = s_ri[0];
        if (i0 == win) s0 = -FLT_MAX;
        if (i1 == win) s1 = -FLT_MAX;
    }
    if (tid == 0) {
        float mult = w_scale / fmaxf(w_sum, 6.103515625e-5f);
        for (int k = 0; k < 10; ++k) o_w[k] *= mult;
    }
}

__global__ void moe_bucket_build_kernel(
        int32_t * __restrict__ topk_ids,       // [B * 10] (reused as tok_slot output!)
        const float   * __restrict__ topk_w,   // [B * 10]
        int32_t * __restrict__ exp_cnt,        // [512]
        int32_t * __restrict__ exp_off,        // [513]
        int32_t * __restrict__ exp_cur,        // [512]
        int32_t * __restrict__ bucket_tok,     // [B * 10]
        float   * __restrict__ bucket_w,       // [B * 10]
        int B) {
    const int tid = threadIdx.x;
    const int total = B * 10;
    exp_cnt[tid] = 0;
    __syncthreads();
    for (int i = tid; i < total; i += 512) {
        atomicAdd(&exp_cnt[topk_ids[i]], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        for (int e = 0; e < 512; ++e) {
            exp_off[e] = acc;
            exp_cur[e] = acc;
            acc += exp_cnt[e];
        }
        exp_off[512] = acc;
    }
    __syncthreads();
    for (int i = tid; i < total; i += 512) {
        int e = topk_ids[i];
        int p = atomicAdd(&exp_cur[e], 1);
        bucket_tok[p] = i / 10;
        bucket_w[p]   = topk_w[i];
        topk_ids[i]   = p;
    }
}

// Grouped MXFP4 UP + parallel-quant Q8_1 (TM=16, 8 warps quant in parallel, 1 barrier per tile!)
__global__ void __launch_bounds__(256)
moe_mxfp4_grouped_up_q8_kernel(
        const uint8_t * __restrict__ vram_pool,
        const uint8_t * __restrict__ cold_pool,
        const int32_t * __restrict__ slot_map,
        const int32_t * __restrict__ exp_off,
        const int32_t * __restrict__ bucket_tok,
        const block_q8_1 * __restrict__ lat_q8, // [B, 24]
        block_q8_1 * __restrict__ act_q8,       // [B*10, 64]
        size_t slot_stride,
        int N_out,
        int K_in,
        bool vram_only) {
    const int e = blockIdx.y;
    const int start = exp_off[e];
    const int end   = exp_off[e + 1];
    if (start >= end) return;
    const int slot = slot_map[e];
    if (vram_only && slot < 0) return;

    __shared__ int8_t s_lut[16];
    __shared__ block_q8_1 s_xq[16][24];
    __shared__ float s_act[16][32];

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;
    load_mxfp4_lut(s_lut, tid);

    const int nb = K_in >> 5; // 24
    const uint8_t * base = (slot >= 0)
        ? (vram_pool + (size_t)slot * slot_stride)
        : (cold_pool + (size_t)(~slot) * slot_stride);
    const uint4   * qs_base = reinterpret_cast<const uint4 *>(base);
    const uint8_t * e_base  = base + kMxfp4SoaEOffset;

    const int r_in_warp = lane >> 3;
    const int sub_lane  = lane & 7;
    const int local_r   = warp * 4 + r_in_warp;
    const int row       = blockIdx.x * 32 + local_r;
    const int blk_out   = blockIdx.x;
    const uint4   * w_qs = qs_base + (size_t)row * nb;
    const uint8_t * w_e  = e_base  + (size_t)row * nb;

    for (int t0 = start; t0 < end; t0 += 16) {
        const int tm = min(16, end - t0);
        const int total_u32 = tm * 24 * 9;
        for (int idx = tid; idx < total_u32; idx += 256) {
            const int ti = idx / (24 * 9);
            const int rem = idx - ti * (24 * 9);
            const int tok = bucket_tok[t0 + ti];
            reinterpret_cast<uint32_t *>(&s_xq[ti][0])[rem] =
                reinterpret_cast<const uint32_t *>(lat_q8 + (size_t)tok * nb)[rem];
        }
        __syncthreads();

        float sum[16];
#pragma unroll
        for (int ti = 0; ti < 16; ++ti) sum[ti] = 0.0f;

        if (row < N_out) {
            for (int b = sub_lane; b < nb; b += 8) {
                const uint4 qw = __ldg(w_qs + b);
                const float we = e8m0_to_fp32(__ldg(w_e + b)) * 0.5f;
                const int2 v0 = mxfp4_u32_to_i8x8_smem(qw.x, s_lut);
                const int2 v1 = mxfp4_u32_to_i8x8_smem(qw.y, s_lut);
                const int2 v2 = mxfp4_u32_to_i8x8_smem(qw.z, s_lut);
                const int2 v3 = mxfp4_u32_to_i8x8_smem(qw.w, s_lut);
                for (int ti = 0; ti < tm; ++ti) {
                    const block_q8_1 & bx = s_xq[ti][b];
                    const int * q8 = reinterpret_cast<const int *>(bx.qs);
                    int sumi = dp4a(v0.x, q8[0], 0);
                    sumi = dp4a(v0.y, q8[4], sumi);
                    sumi = dp4a(v1.x, q8[1], sumi);
                    sumi = dp4a(v1.y, q8[5], sumi);
                    sumi = dp4a(v2.x, q8[2], sumi);
                    sumi = dp4a(v2.y, q8[6], sumi);
                    sumi = dp4a(v3.x, q8[3], sumi);
                    sumi = dp4a(v3.y, q8[7], sumi);
                    sum[ti] += (we * __low2float(bx.ds)) * (float)sumi;
                }
            }
            for (int ti = 0; ti < tm; ++ti) {
                float v = sum[ti];
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                if (sub_lane == 0) {
                    float a = 16.0f * tanhf(v * (1.0f / 16.0f));
                    s_act[ti][local_r] = (a > 0.0f) ? (a * a) : 0.0f;
                }
            }
        }
        __syncthreads();
        for (int ti = warp; ti < tm; ti += 8) {
            warp_quant_q8_1(s_act[ti][lane], act_q8 + (size_t)(t0 + ti) * (N_out >> 5) + blk_out, lane);
        }
        __syncthreads();
    }
}

// Grouped MXFP4 DOWN with atomicAdd into latent [B, 768]
__global__ void __launch_bounds__(256)
moe_mxfp4_grouped_down_kernel(
        const uint8_t * __restrict__ vram_pool,
        const uint8_t * __restrict__ cold_pool,
        const int32_t * __restrict__ slot_map,
        const int32_t * __restrict__ exp_off,
        const int32_t * __restrict__ bucket_tok,
        const float   * __restrict__ bucket_w,
        const block_q8_1 * __restrict__ act_q8, // [B*10, 64]
        float * __restrict__ out_latent,        // [B, 768]
        size_t slot_stride,
        int N_out,
        int K_in,
        bool vram_only) {
    const int e = blockIdx.y;
    const int start = exp_off[e];
    const int end   = exp_off[e + 1];
    if (start >= end) return;
    const int slot = slot_map[e];
    if (vram_only && slot < 0) return;

    __shared__ int8_t s_lut[16];
    __shared__ block_q8_1 s_act[16][16];
    __shared__ int   s_tok[16];
    __shared__ float s_w[16];

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;
    load_mxfp4_lut(s_lut, tid);
    __syncthreads();

    const int nb = K_in >> 5; // 64
    const uint8_t * base = (slot >= 0)
        ? (vram_pool + (size_t)slot * slot_stride)
        : (cold_pool + (size_t)(~slot) * slot_stride);
    const uint4   * qs_base = reinterpret_cast<const uint4 *>(base);
    const uint8_t * e_base  = base + kMxfp4SoaEOffset;

    const int r_in_warp = lane >> 3;
    const int sub_lane  = lane & 7;
    const int local_r   = warp * 4 + r_in_warp;
    const int row       = blockIdx.x * 32 + local_r;
    const uint4   * w_qs = qs_base + (size_t)row * nb;
    const uint8_t * w_e  = e_base  + (size_t)row * nb;

    for (int t0 = start; t0 < end; t0 += 16) {
        const int tm = min(16, end - t0);
        if (tid < tm) {
            s_tok[tid] = bucket_tok[t0 + tid];
            s_w[tid]   = bucket_w[t0 + tid];
        }
        float sum[16];
#pragma unroll
        for (int ti = 0; ti < 16; ++ti) sum[ti] = 0.0f;

        for (int kb = 0; kb < nb; kb += 16) {
            const int kn = min(16, nb - kb);
            const int total_u32 = tm * kn * 9;
            for (int idx = tid; idx < total_u32; idx += 256) {
                const int ti = idx / (kn * 9);
                const int rem = idx - ti * (kn * 9);
                const int b_loc = rem / 9;
                const int u_loc = rem - b_loc * 9;
                reinterpret_cast<uint32_t *>(&s_act[ti][b_loc])[u_loc] =
                    reinterpret_cast<const uint32_t *>(act_q8 + (size_t)(t0 + ti) * nb + kb + b_loc)[u_loc];
            }
            __syncthreads();

            if (row < N_out) {
                for (int bl = sub_lane; bl < kn; bl += 8) {
                    const int b = kb + bl;
                    const uint4 qw = __ldg(w_qs + b);
                    const float we = e8m0_to_fp32(__ldg(w_e + b)) * 0.5f;
                    const int2 v0 = mxfp4_u32_to_i8x8_smem(qw.x, s_lut);
                    const int2 v1 = mxfp4_u32_to_i8x8_smem(qw.y, s_lut);
                    const int2 v2 = mxfp4_u32_to_i8x8_smem(qw.z, s_lut);
                    const int2 v3 = mxfp4_u32_to_i8x8_smem(qw.w, s_lut);
                    for (int ti = 0; ti < tm; ++ti) {
                        const block_q8_1 & bx = s_act[ti][bl];
                        const int * q8 = reinterpret_cast<const int *>(bx.qs);
                        int sumi = dp4a(v0.x, q8[0], 0);
                        sumi = dp4a(v0.y, q8[4], sumi);
                        sumi = dp4a(v1.x, q8[1], sumi);
                        sumi = dp4a(v1.y, q8[5], sumi);
                        sumi = dp4a(v2.x, q8[2], sumi);
                        sumi = dp4a(v2.y, q8[6], sumi);
                        sumi = dp4a(v3.x, q8[3], sumi);
                        sumi = dp4a(v3.y, q8[7], sumi);
                        sum[ti] += (we * __low2float(bx.ds)) * (float)sumi;
                    }
                }
            }
            __syncthreads();
        }
        if (row < N_out) {
            for (int ti = 0; ti < tm; ++ti) {
                float v = sum[ti];
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                if (sub_lane == 0) {
                    atomicAdd(&out_latent[(size_t)s_tok[ti] * N_out + row], v * s_w[ti]);
                }
            }
        }
    }
}

// Staged Cold MXFP4 UP (reads ONLY from VRAM d_cold_stage[buf]!)
__global__ void __launch_bounds__(256)
moe_mxfp4_staged_up_q8_kernel(
        const uint8_t * __restrict__ stage_pool, // [n_st * 2 * slot_stride]
        const int32_t * __restrict__ staged_exps,
        const int32_t * __restrict__ exp_off,
        const int32_t * __restrict__ bucket_tok,
        const block_q8_1 * __restrict__ lat_q8,
        block_q8_1 * __restrict__ act_q8,
        size_t slot_stride,
        int N_out,
        int K_in) {
    const int si = blockIdx.y;
    const int e = staged_exps[si];
    const int start = exp_off[e];
    const int end   = exp_off[e + 1];
    if (start >= end) return;

    __shared__ int8_t s_lut[16];
    __shared__ block_q8_1 s_xq[16][24];
    __shared__ float s_act[16][32];

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;
    load_mxfp4_lut(s_lut, tid);

    const int nb = K_in >> 5;
    const uint8_t * base = stage_pool + (size_t)(si * 2 + 0) * slot_stride;
    const uint4   * qs_base = reinterpret_cast<const uint4 *>(base);
    const uint8_t * e_base  = base + kMxfp4SoaEOffset;

    const int r_in_warp = lane >> 3;
    const int sub_lane  = lane & 7;
    const int local_r   = warp * 4 + r_in_warp;
    const int row       = blockIdx.x * 32 + local_r;
    const int blk_out   = blockIdx.x;
    const uint4   * w_qs = qs_base + (size_t)row * nb;
    const uint8_t * w_e  = e_base  + (size_t)row * nb;

    for (int t0 = start; t0 < end; t0 += 16) {
        const int tm = min(16, end - t0);
        const int total_u32 = tm * 24 * 9;
        for (int idx = tid; idx < total_u32; idx += 256) {
            const int ti = idx / (24 * 9);
            const int rem = idx - ti * (24 * 9);
            const int tok = bucket_tok[t0 + ti];
            reinterpret_cast<uint32_t *>(&s_xq[ti][0])[rem] =
                reinterpret_cast<const uint32_t *>(lat_q8 + (size_t)tok * nb)[rem];
        }
        __syncthreads();

        float sum[16];
#pragma unroll
        for (int ti = 0; ti < 16; ++ti) sum[ti] = 0.0f;
        if (row < N_out) {
            for (int b = sub_lane; b < nb; b += 8) {
                const uint4 qw = __ldg(w_qs + b);
                const float we = e8m0_to_fp32(__ldg(w_e + b)) * 0.5f;
                const int2 v0 = mxfp4_u32_to_i8x8_smem(qw.x, s_lut);
                const int2 v1 = mxfp4_u32_to_i8x8_smem(qw.y, s_lut);
                const int2 v2 = mxfp4_u32_to_i8x8_smem(qw.z, s_lut);
                const int2 v3 = mxfp4_u32_to_i8x8_smem(qw.w, s_lut);
                for (int ti = 0; ti < tm; ++ti) {
                    const block_q8_1 & bx = s_xq[ti][b];
                    const int * q8 = reinterpret_cast<const int *>(bx.qs);
                    int sumi = dp4a(v0.x, q8[0], 0);
                    sumi = dp4a(v0.y, q8[4], sumi);
                    sumi = dp4a(v1.x, q8[1], sumi);
                    sumi = dp4a(v1.y, q8[5], sumi);
                    sumi = dp4a(v2.x, q8[2], sumi);
                    sumi = dp4a(v2.y, q8[6], sumi);
                    sumi = dp4a(v3.x, q8[3], sumi);
                    sumi = dp4a(v3.y, q8[7], sumi);
                    sum[ti] += (we * __low2float(bx.ds)) * (float)sumi;
                }
            }
            for (int ti = 0; ti < tm; ++ti) {
                float v = sum[ti];
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                if (sub_lane == 0) {
                    float a = 16.0f * tanhf(v * (1.0f / 16.0f));
                    s_act[ti][local_r] = (a > 0.0f) ? (a * a) : 0.0f;
                }
            }
        }
        __syncthreads();
        for (int ti = warp; ti < tm; ti += 8) {
            warp_quant_q8_1(s_act[ti][lane], act_q8 + (size_t)(t0 + ti) * (N_out >> 5) + blk_out, lane);
        }
        __syncthreads();
    }
}

// Staged Cold MXFP4 DOWN (reads ONLY from VRAM d_cold_stage[buf]!)
__global__ void __launch_bounds__(256)
moe_mxfp4_staged_down_kernel(
        const uint8_t * __restrict__ stage_pool,
        const int32_t * __restrict__ staged_exps,
        const int32_t * __restrict__ exp_off,
        const int32_t * __restrict__ bucket_tok,
        const float   * __restrict__ bucket_w,
        const block_q8_1 * __restrict__ act_q8,
        float * __restrict__ out_latent,
        size_t slot_stride,
        int N_out,
        int K_in) {
    const int si = blockIdx.y;
    const int e = staged_exps[si];
    const int start = exp_off[e];
    const int end   = exp_off[e + 1];
    if (start >= end) return;

    __shared__ int8_t s_lut[16];
    __shared__ block_q8_1 s_act[16][16];
    __shared__ int   s_tok[16];
    __shared__ float s_w[16];

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;
    load_mxfp4_lut(s_lut, tid);
    __syncthreads();

    const int nb = K_in >> 5;
    const uint8_t * base = stage_pool + (size_t)(si * 2 + 1) * slot_stride;
    const uint4   * qs_base = reinterpret_cast<const uint4 *>(base);
    const uint8_t * e_base  = base + kMxfp4SoaEOffset;

    const int r_in_warp = lane >> 3;
    const int sub_lane  = lane & 7;
    const int local_r   = warp * 4 + r_in_warp;
    const int row       = blockIdx.x * 32 + local_r;
    const uint4   * w_qs = qs_base + (size_t)row * nb;
    const uint8_t * w_e  = e_base  + (size_t)row * nb;

    for (int t0 = start; t0 < end; t0 += 16) {
        const int tm = min(16, end - t0);
        if (tid < tm) {
            s_tok[tid] = bucket_tok[t0 + tid];
            s_w[tid]   = bucket_w[t0 + tid];
        }
        float sum[16];
#pragma unroll
        for (int ti = 0; ti < 16; ++ti) sum[ti] = 0.0f;

        for (int kb = 0; kb < nb; kb += 16) {
            const int kn = min(16, nb - kb);
            const int total_u32 = tm * kn * 9;
            for (int idx = tid; idx < total_u32; idx += 256) {
                const int ti = idx / (kn * 9);
                const int rem = idx - ti * (kn * 9);
                const int b_loc = rem / 9;
                const int u_loc = rem - b_loc * 9;
                reinterpret_cast<uint32_t *>(&s_act[ti][b_loc])[u_loc] =
                    reinterpret_cast<const uint32_t *>(act_q8 + (size_t)(t0 + ti) * nb + kb + b_loc)[u_loc];
            }
            __syncthreads();
            if (row < N_out) {
                for (int bl = sub_lane; bl < kn; bl += 8) {
                    const int b = kb + bl;
                    const uint4 qw = __ldg(w_qs + b);
                    const float we = e8m0_to_fp32(__ldg(w_e + b)) * 0.5f;
                    const int2 v0 = mxfp4_u32_to_i8x8_smem(qw.x, s_lut);
                    const int2 v1 = mxfp4_u32_to_i8x8_smem(qw.y, s_lut);
                    const int2 v2 = mxfp4_u32_to_i8x8_smem(qw.z, s_lut);
                    const int2 v3 = mxfp4_u32_to_i8x8_smem(qw.w, s_lut);
                    for (int ti = 0; ti < tm; ++ti) {
                        const block_q8_1 & bx = s_act[ti][bl];
                        const int * q8 = reinterpret_cast<const int *>(bx.qs);
                        int sumi = dp4a(v0.x, q8[0], 0);
                        sumi = dp4a(v0.y, q8[4], sumi);
                        sumi = dp4a(v1.x, q8[1], sumi);
                        sumi = dp4a(v1.y, q8[5], sumi);
                        sumi = dp4a(v2.x, q8[2], sumi);
                        sumi = dp4a(v2.y, q8[6], sumi);
                        sumi = dp4a(v3.x, q8[3], sumi);
                        sumi = dp4a(v3.y, q8[7], sumi);
                        sum[ti] += (we * __low2float(bx.ds)) * (float)sumi;
                    }
                }
            }
            __syncthreads();
        }
        if (row < N_out) {
            for (int ti = 0; ti < tm; ++ti) {
                float v = sum[ti];
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                if (sub_lane == 0) {
                    atomicAdd(&out_latent[(size_t)s_tok[ti] * N_out + row], v * s_w[ti]);
                }
            }
        }
    }
}

// ================= 7. Register-MXFP4 + Atomic-Free Coalesced DOWN + 64x128 Pipelined WMMA MoE =================

__device__ __forceinline__ half init_mxfp4_half_lut(int lane) {
    static constexpr float kLut[16] = {
        0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
        0.f,-0.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f
    };
    return __float2half(kLut[lane & 15]);
}

__device__ __forceinline__ void unpack_mxfp4_shfl_to_smem(
        uint32_t q_u32, half2 sc_h2, half my_lut, int wr_r, int k_lo, half s_w[64][40]) {
    half h0 = __shfl_sync(0xffffffffu, my_lut, (q_u32 >>  0) & 0xFu);
    half h1 = __shfl_sync(0xffffffffu, my_lut, (q_u32 >>  8) & 0xFu);
    half h2 = __shfl_sync(0xffffffffu, my_lut, (q_u32 >> 16) & 0xFu);
    half h3 = __shfl_sync(0xffffffffu, my_lut, (q_u32 >> 24) & 0xFu);
    half h4 = __shfl_sync(0xffffffffu, my_lut, (q_u32 >>  4) & 0xFu);
    half h5 = __shfl_sync(0xffffffffu, my_lut, (q_u32 >> 12) & 0xFu);
    half h6 = __shfl_sync(0xffffffffu, my_lut, (q_u32 >> 20) & 0xFu);
    half h7 = __shfl_sync(0xffffffffu, my_lut, (q_u32 >> 28) & 0xFu);
    *reinterpret_cast<half2 *>(&s_w[wr_r][k_lo + 0])      = __hmul2(__halves2half2(h0, h1), sc_h2);
    *reinterpret_cast<half2 *>(&s_w[wr_r][k_lo + 2])      = __hmul2(__halves2half2(h2, h3), sc_h2);
    *reinterpret_cast<half2 *>(&s_w[wr_r][16 + k_lo + 0]) = __hmul2(__halves2half2(h4, h5), sc_h2);
    *reinterpret_cast<half2 *>(&s_w[wr_r][16 + k_lo + 2]) = __hmul2(__halves2half2(h6, h7), sc_h2);
}

__global__ void moe_reduce_latent_kernel(
        const int32_t * __restrict__ tok_slot,    // [B * 10] (reused d_pf_topk_ids)
        const float   * __restrict__ topk_w,      // [B * 10]
        const half    * __restrict__ exp_out_f16, // [B * 10, 768] (aliased on dead d_pf_ffn_mid)
        float         * __restrict__ out_latent) { // [B, 768]
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int   s_p[10];
    __shared__ float s_w[10];
    if (tid < 10) {
        s_p[tid] = tok_slot[(size_t)tok * 10 + tid];
        s_w[tid] = topk_w[(size_t)tok * 10 + tid];
    }
    __syncthreads();
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
#pragma unroll
    for (int k = 0; k < 10; ++k) {
        const half * row = exp_out_f16 + (size_t)s_p[k] * 768;
        const float w = s_w[k];
        a0 += w * __half2float(row[tid]);
        a1 += w * __half2float(row[tid + 256]);
        a2 += w * __half2float(row[tid + 512]);
    }
    float * dst = out_latent + (size_t)tok * 768;
    dst[tid]       = a0;
    dst[tid + 256] = a1;
    dst[tid + 512] = a2;
}

template <bool STAGED>
__global__ void __launch_bounds__(256, 3)
moe_mxfp4_wmma_up_kernel(
        const uint8_t * __restrict__ vram_pool,
        const uint8_t * __restrict__ stage_pool,
        const int32_t * __restrict__ slot_map,
        const int32_t * __restrict__ other_slot_map,
        const int32_t * __restrict__ staged_exps,
        const int32_t * __restrict__ exp_off,
        const int32_t * __restrict__ bucket_tok,
        const half    * __restrict__ lat_f16,     // [B, 768]
        half          * __restrict__ exp_act_f16, // [B*10, 2048]
        size_t slot_stride,
        int N_out,
        int K_in) {
    const int e = STAGED ? staged_exps[blockIdx.y] : (int)blockIdx.y;
    const int start = exp_off[e];
    const int end   = exp_off[e + 1];
    if (start >= end) return;

    const uint8_t * base = nullptr;
    if (STAGED) {
        base = stage_pool + (size_t)(blockIdx.y * 2 + 0) * slot_stride;
    } else {
        const int slot = slot_map[e];
        if (slot < 0 || other_slot_map[e] < 0) return;
        base = vram_pool + (size_t)slot * slot_stride;
    }

    __shared__ int s_tok[64];
    union SmemU {
        struct {
            half s_x[64][40]; // 5120 B
            half s_w[64][40]; // 5120 B
        } kw;
        float s_out[64][64];  // 16384 B
    };
    __shared__ SmemU sm;

    const int lane   = threadIdx.x;
    const int warp   = threadIdx.y;
    const int tid    = warp * 32 + lane;
    const half my_lut = init_mxfp4_half_lut(lane);

    const int nb       = K_in >> 5;
    const int row_base = blockIdx.x * 64;
    const uint4   * qs_base = reinterpret_cast<const uint4 *>(base);
    const uint8_t * e_base  = base + kMxfp4SoaEOffset;

    const int wm   = warp >> 1;    // 0..3
    const int wn   = warp & 1;     // 0..1
    const int wr_r = tid >> 2;     // 0..63
    const int wr_q = tid & 3;      // 0..3
    const int tr   = tid >> 2;     // 0..63
    const int tc   = (tid & 3) * 8;
    const int wrow = row_base + wr_r;
    const int k_lo = wr_q * 4;

    for (int t0 = start; t0 < end; t0 += 64) {
        const int tm = min(64, end - t0);
        if (tid < tm) s_tok[tid] = bucket_tok[t0 + tid];
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
        wmma::fill_fragment(acc0, 0.0f);
        wmma::fill_fragment(acc1, 0.0f);

        uint4 x_reg = (tr < tm)
            ? __ldg(reinterpret_cast<const uint4 *>(lat_f16 + (size_t)s_tok[tr] * K_in + tc))
            : make_uint4(0, 0, 0, 0);
        uint32_t q_reg = __ldg(reinterpret_cast<const uint32_t *>(qs_base + (size_t)wrow * nb) + wr_q);
        half2 sc_h2    = __half2half2(__float2half(e8m0_to_fp32(__ldg(e_base + (size_t)wrow * nb))));

        for (int b = 0; b < nb; ++b) {
            *reinterpret_cast<uint4 *>(&sm.kw.s_x[tr][tc]) = x_reg;
            unpack_mxfp4_shfl_to_smem(q_reg, sc_h2, my_lut, wr_r, k_lo, sm.kw.s_w);
            __syncthreads();

            if (b + 1 < nb) {
                x_reg = (tr < tm)
                    ? __ldg(reinterpret_cast<const uint4 *>(lat_f16 + (size_t)s_tok[tr] * K_in + (b + 1) * 32 + tc))
                    : make_uint4(0, 0, 0, 0);
                q_reg = __ldg(reinterpret_cast<const uint32_t *>(qs_base + (size_t)wrow * nb + (b + 1)) + wr_q);
                sc_h2 = __half2half2(__float2half(e8m0_to_fp32(__ldg(e_base + (size_t)wrow * nb + (b + 1)))));
            }

            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb0, fb1;
            wmma::load_matrix_sync(fa,  &sm.kw.s_x[wm * 16][0], 40);
            wmma::load_matrix_sync(fb0, &sm.kw.s_w[wn * 32 + 0][0], 40);
            wmma::mma_sync(acc0, fa, fb0, acc0);
            wmma::load_matrix_sync(fb1, &sm.kw.s_w[wn * 32 + 16][0], 40);
            wmma::mma_sync(acc1, fa, fb1, acc1);

            wmma::load_matrix_sync(fa,  &sm.kw.s_x[wm * 16][16], 40);
            wmma::load_matrix_sync(fb0, &sm.kw.s_w[wn * 32 + 0][16], 40);
            wmma::mma_sync(acc0, fa, fb0, acc0);
            wmma::load_matrix_sync(fb1, &sm.kw.s_w[wn * 32 + 16][16], 40);
            wmma::mma_sync(acc1, fa, fb1, acc1);
            __syncthreads();
        }

        wmma::store_matrix_sync(&sm.s_out[wm * 16][wn * 32 + 0],  acc0, 64, wmma::mem_row_major);
        wmma::store_matrix_sync(&sm.s_out[wm * 16][wn * 32 + 16], acc1, 64, wmma::mem_row_major);
        __syncthreads();
        for (int idx = tid; idx < tm * 32; idx += 256) {
            const int ti = idx >> 5;
            const int n2 = (idx & 31) * 2;
            float a0 = 16.0f * tanhf(sm.s_out[ti][n2 + 0] * (1.0f / 16.0f));
            float a1 = 16.0f * tanhf(sm.s_out[ti][n2 + 1] * (1.0f / 16.0f));
            a0 = (a0 > 0.0f) ? (a0 * a0) : 0.0f;
            a1 = (a1 > 0.0f) ? (a1 * a1) : 0.0f;
            *reinterpret_cast<half2 *>(exp_act_f16 + (size_t)(t0 + ti) * N_out + row_base + n2) = __floats2half2_rn(a0, a1);
        }
        __syncthreads();
    }
}

template <bool STAGED>
__global__ void __launch_bounds__(256, 3)
moe_mxfp4_wmma_down_kernel(
        const uint8_t * __restrict__ vram_pool,
        const uint8_t * __restrict__ stage_pool,
        const int32_t * __restrict__ slot_map,
        const int32_t * __restrict__ other_slot_map,
        const int32_t * __restrict__ staged_exps,
        const int32_t * __restrict__ exp_off,
        const half    * __restrict__ exp_act_f16, // [B*10, 2048]
        half          * __restrict__ exp_out_f16, // [B*10, 768] (NO atomicAdd!)
        size_t slot_stride,
        int N_out,
        int K_in) {
    const int e = STAGED ? staged_exps[blockIdx.y] : (int)blockIdx.y;
    const int start = exp_off[e];
    const int end   = exp_off[e + 1];
    if (start >= end) return;

    const uint8_t * base = nullptr;
    if (STAGED) {
        base = stage_pool + (size_t)(blockIdx.y * 2 + 1) * slot_stride;
    } else {
        const int slot = slot_map[e];
        if (slot < 0 || other_slot_map[e] < 0) return;
        base = vram_pool + (size_t)slot * slot_stride;
    }

    union SmemU {
        struct {
            half s_x[64][40]; // 5120 B
            half s_w[64][40]; // 5120 B
        } kw;
        float s_out[64][64];  // 16384 B
    };
    __shared__ SmemU sm;

    const int lane   = threadIdx.x;
    const int warp   = threadIdx.y;
    const int tid    = warp * 32 + lane;
    const half my_lut = init_mxfp4_half_lut(lane);

    const int nb       = K_in >> 5;
    const int row_base = blockIdx.x * 64;
    const uint4   * qs_base = reinterpret_cast<const uint4 *>(base);
    const uint8_t * e_base  = base + kMxfp4SoaEOffset;

    const int wm   = warp >> 1;
    const int wn   = warp & 1;
    const int wr_r = tid >> 2;
    const int wr_q = tid & 3;
    const int tr   = tid >> 2;
    const int tc   = (tid & 3) * 8;
    const int wrow = row_base + wr_r;
    const int k_lo = wr_q * 4;

    for (int t0 = start; t0 < end; t0 += 64) {
        const int tm = min(64, end - t0);

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
        wmma::fill_fragment(acc0, 0.0f);
        wmma::fill_fragment(acc1, 0.0f);

        uint4 x_reg = (tr < tm)
            ? __ldg(reinterpret_cast<const uint4 *>(exp_act_f16 + (size_t)(t0 + tr) * K_in + tc))
            : make_uint4(0, 0, 0, 0);
        uint32_t q_reg = __ldg(reinterpret_cast<const uint32_t *>(qs_base + (size_t)wrow * nb) + wr_q);
        half2 sc_h2    = __half2half2(__float2half(e8m0_to_fp32(__ldg(e_base + (size_t)wrow * nb))));

        for (int b = 0; b < nb; ++b) {
            *reinterpret_cast<uint4 *>(&sm.kw.s_x[tr][tc]) = x_reg;
            unpack_mxfp4_shfl_to_smem(q_reg, sc_h2, my_lut, wr_r, k_lo, sm.kw.s_w);
            __syncthreads();

            if (b + 1 < nb) {
                x_reg = (tr < tm)
                    ? __ldg(reinterpret_cast<const uint4 *>(exp_act_f16 + (size_t)(t0 + tr) * K_in + (b + 1) * 32 + tc))
                    : make_uint4(0, 0, 0, 0);
                q_reg = __ldg(reinterpret_cast<const uint32_t *>(qs_base + (size_t)wrow * nb + (b + 1)) + wr_q);
                sc_h2 = __half2half2(__float2half(e8m0_to_fp32(__ldg(e_base + (size_t)wrow * nb + (b + 1)))));
            }

            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb0, fb1;
            wmma::load_matrix_sync(fa,  &sm.kw.s_x[wm * 16][0], 40);
            wmma::load_matrix_sync(fb0, &sm.kw.s_w[wn * 32 + 0][0], 40);
            wmma::mma_sync(acc0, fa, fb0, acc0);
            wmma::load_matrix_sync(fb1, &sm.kw.s_w[wn * 32 + 16][0], 40);
            wmma::mma_sync(acc1, fa, fb1, acc1);

            wmma::load_matrix_sync(fa,  &sm.kw.s_x[wm * 16][16], 40);
            wmma::load_matrix_sync(fb0, &sm.kw.s_w[wn * 32 + 0][16], 40);
            wmma::mma_sync(acc0, fa, fb0, acc0);
            wmma::load_matrix_sync(fb1, &sm.kw.s_w[wn * 32 + 16][16], 40);
            wmma::mma_sync(acc1, fa, fb1, acc1);
            __syncthreads();
        }

        wmma::store_matrix_sync(&sm.s_out[wm * 16][wn * 32 + 0],  acc0, 64, wmma::mem_row_major);
        wmma::store_matrix_sync(&sm.s_out[wm * 16][wn * 32 + 16], acc1, 64, wmma::mem_row_major);
        __syncthreads();
        for (int idx = tid; idx < tm * 32; idx += 256) {
            const int ti = idx >> 5;
            const int n2 = (idx & 31) * 2;
            *reinterpret_cast<half2 *>(exp_out_f16 + (size_t)(t0 + ti) * N_out + row_base + n2) =
                __floats2half2_rn(sm.s_out[ti][n2 + 0], sm.s_out[ti][n2 + 1]);
        }
        __syncthreads();
    }
}

// Fast GPU kernel to tile 32 real local KV frames across [32 .. n_local-1] with deterministic sign jitter
__global__ void tile_kv_cache_kernel(
        int8_t * __restrict__ k_qs,
        half   * __restrict__ k_sc,
        int8_t * __restrict__ v_qs,
        half   * __restrict__ v_sc,
        int n_local) {
    const int t = blockIdx.x + 32;
    if (t >= n_local) return;
    const int src = t & 31;
    const int d = threadIdx.x;
    const int flip = ((t ^ (d >> 2)) & 1) ? -1 : 1;
    k_qs[(size_t)t * 256 + d] = (int8_t)(k_qs[(size_t)src * 256 + d] * flip);
    v_qs[(size_t)t * 256 + d] = v_qs[(size_t)src * 256 + d];
    if (d < 8) {
        k_sc[(size_t)t * 8 + d] = k_sc[(size_t)src * 8 + d];
        v_sc[(size_t)t * 8 + d] = v_sc[(size_t)src * 8 + d];
    }
}
