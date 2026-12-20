#pragma once
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>
#include <cstring>

struct block_mxfp4 {
    uint8_t e;
    uint8_t qs[16];
};
static_assert(sizeof(block_mxfp4) == 17, "block_mxfp4 size");

struct block_q8_1 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(block_q8_1) == 36, "block_q8_1 size");

struct block_q4_K {
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K size");

struct block_q6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K size");

__device__ __forceinline__ int dp4a(int a, int b, int c) {
    return __dp4a(a, b, c);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ int warp_sum_i(int v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float e8m0_to_fp32(uint8_t x) {
    if (x == 0) return ldexpf(1.0f, -126) * 0.5f;
    return __uint_as_float((uint32_t)x << 23);
}

__device__ __forceinline__ int get_int_b2(const uint8_t * p, int i32) {
    const uint16_t * p16 = reinterpret_cast<const uint16_t *>(p) + 2 * i32;
    return (int)p16[0] | ((int)p16[1] << 16);
}

__device__ __forceinline__ int2 mxfp4_u32_to_i8x8_smem(uint32_t aux, const int8_t * s_lut) {
    int2 out;
    out.x = ((int)(uint8_t)s_lut[(aux >>  0) & 0x0Fu])
          | ((int)(uint8_t)s_lut[(aux >>  8) & 0x0Fu] << 8)
          | ((int)(uint8_t)s_lut[(aux >> 16) & 0x0Fu] << 16)
          | ((int)(uint8_t)s_lut[(aux >> 24) & 0x0Fu] << 24);
    out.y = ((int)(uint8_t)s_lut[(aux >>  4) & 0x0Fu])
          | ((int)(uint8_t)s_lut[(aux >> 12) & 0x0Fu] << 8)
          | ((int)(uint8_t)s_lut[(aux >> 20) & 0x0Fu] << 16)
          | ((int)(uint8_t)s_lut[(aux >> 28) & 0x0Fu] << 24);
    return out;
}

__device__ __forceinline__ void load_mxfp4_lut(int8_t * s_lut, int tid) {
    if (tid < 16) {
        static constexpr int8_t kLut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        s_lut[tid] = kLut[tid];
    }
}

__device__ __forceinline__ int init_mxfp4_i8_lut(int lane) {
    static constexpr int8_t kLut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    return (int)(uint8_t)kLut[lane & 15];
}

__device__ __forceinline__ int2 mxfp4_u32_to_i8x8_shfl(uint32_t aux, int my_lut) {
    int2 out;
    out.x = (__shfl_sync(0xffffffffu, my_lut, (aux >>  0) & 0x0Fu))
          | (__shfl_sync(0xffffffffu, my_lut, (aux >>  8) & 0x0Fu) << 8)
          | (__shfl_sync(0xffffffffu, my_lut, (aux >> 16) & 0x0Fu) << 16)
          | (__shfl_sync(0xffffffffu, my_lut, (aux >> 24) & 0x0Fu) << 24);
    out.y = (__shfl_sync(0xffffffffu, my_lut, (aux >>  4) & 0x0Fu))
          | (__shfl_sync(0xffffffffu, my_lut, (aux >> 12) & 0x0Fu) << 8)
          | (__shfl_sync(0xffffffffu, my_lut, (aux >> 20) & 0x0Fu) << 16)
          | (__shfl_sync(0xffffffffu, my_lut, (aux >> 28) & 0x0Fu) << 24);
    return out;
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

__device__ __forceinline__ void warp_quant_q8_1(float v, block_q8_1 * out_b, int lane) {
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t)rintf(v / d);
    int sumi = warp_sum_i((int)q);
    out_b->qs[lane] = q;
    if (lane == 0) {
        out_b->ds = __halves2half2(__float2half(d), __float2half(d * (float)sumi));
    }
}

__global__ void quantize_q8_1_kernel(const float * __restrict__ x, block_q8_1 * __restrict__ y, int K) {
    const int blk = blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;
    const int k0 = blk * 32;
    if (k0 >= K) return;
    warp_quant_q8_1(x[k0 + lane], y + blk, lane);
}

template <int N_WARPS>
__global__ void gemv_q4k_kernel(const block_q4_K * __restrict__ W,
                                const block_q8_1 * __restrict__ xq,
                                float * __restrict__ y,
                                int M, int K,
                                const float * __restrict__ add_res = nullptr) {
    const int row = blockIdx.x * N_WARPS + threadIdx.y;
    if (row >= M) return;
    const int lane = threadIdx.x;
    const int nb = K >> 8;
    const block_q4_K * wrow = W + (size_t)row * nb;

    const int b_start = lane >> 3;
    const int sub     = lane & 7;
    const int j       = sub >> 1;
    const int h       = sub & 1;
    const int i32_off = h * 4;

    float sumf = 0.0f;
    for (int b = b_start; b < nb; b += 4) {
        const block_q4_K * bk = wrow + b;
        const float2 dm = __half22float2(__ldg(&bk->dm));
        const uint16_t * scp = reinterpret_cast<const uint16_t *>(bk->scales);
        const int jm = j & 1;
        const uint32_t s0 = __ldg(&scp[jm + 0]);
        const uint32_t s2 = __ldg(&scp[jm + 2]);
        const uint32_t s4 = __ldg(&scp[jm + 4]);
        const uint32_t hi = (uint32_t)-(int32_t)(j >= 2);
        const uint32_t aux0 = (((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
        const uint32_t aux1 = (((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
        const uint8_t sc0 = (uint8_t)(aux0 & 0xFFu);
        const uint8_t sc1 = (uint8_t)((aux0 >> 8) & 0xFFu);
        const uint8_t m0  = (uint8_t)(aux1 & 0xFFu);
        const uint8_t m1  = (uint8_t)((aux1 >> 8) & 0xFFu);

        const uint4 qw4 = __ldg(reinterpret_cast<const uint4 *>(bk->qs + 32 * j + i32_off * 4));
        const int qw[4] = {(int)qw4.x, (int)qw4.y, (int)qw4.z, (int)qw4.w};
        const block_q8_1 * x0 = xq + b * 8 + 2 * j + 0;
        const block_q8_1 * x1 = xq + b * 8 + 2 * j + 1;
        const int * u0 = reinterpret_cast<const int *>(x0->qs) + i32_off;
        const int * u1 = reinterpret_cast<const int *>(x1->qs) + i32_off;

        int dot0 = 0, dot1 = 0, sum_u0 = 0, sum_u1 = 0;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int ql = qw[t] & 0x0F0F0F0Fu;
            const int qh = (qw[t] >> 4) & 0x0F0F0F0Fu;
            const int a0 = u0[t];
            const int a1 = u1[t];
            dot0   = dp4a(ql, a0, dot0);
            dot1   = dp4a(qh, a1, dot1);
            sum_u0 = dp4a(0x01010101, a0, sum_u0);
            sum_u1 = dp4a(0x01010101, a1, sum_u1);
        }
        const float d80 = __low2float(x0->ds);
        const float d81 = __low2float(x1->ds);
        sumf += dm.x * (d80 * (dot0 * sc0) + d81 * (dot1 * sc1))
              - dm.y * (d80 * (sum_u0 * m0) + d81 * (sum_u1 * m1));
    }
    sumf = warp_sum(sumf);
    if (lane == 0) {
        y[row] = add_res ? (add_res[row] + sumf) : sumf;
    }
}

template <int N_WARPS>
__global__ void gemv_q4k_k3072_kernel(const block_q4_K * __restrict__ W,
                                      const block_q8_1 * __restrict__ xq,
                                      float * __restrict__ y,
                                      int M) {
    __shared__ block_q8_1 s_xq[96];
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const uint32_t * src32 = reinterpret_cast<const uint32_t *>(xq);
    uint32_t * dst32 = reinterpret_cast<uint32_t *>(s_xq);
    for (int i = tid; i < 96 * 9; i += N_WARPS * 32) {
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
    const int i32_off = h * 4;

    float sumf = 0.0f;
#pragma unroll
    for (int b = b_start; b < nb; b += 4) {
        const block_q4_K * bk = wrow + b;
        const float2 dm = __half22float2(__ldg(&bk->dm));
        const uint16_t * scp = reinterpret_cast<const uint16_t *>(bk->scales);
        const int jm = j & 1;
        const uint32_t s0 = __ldg(&scp[jm + 0]);
        const uint32_t s2 = __ldg(&scp[jm + 2]);
        const uint32_t s4 = __ldg(&scp[jm + 4]);
        const uint32_t hi = (uint32_t)-(int32_t)(j >= 2);
        const uint32_t aux0 = (((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
        const uint32_t aux1 = (((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
        const uint8_t sc0 = (uint8_t)(aux0 & 0xFFu);
        const uint8_t sc1 = (uint8_t)((aux0 >> 8) & 0xFFu);
        const uint8_t m0  = (uint8_t)(aux1 & 0xFFu);
        const uint8_t m1  = (uint8_t)((aux1 >> 8) & 0xFFu);

        const uint4 qw4 = __ldg(reinterpret_cast<const uint4 *>(bk->qs + 32 * j + i32_off * 4));
        const int qw[4] = {(int)qw4.x, (int)qw4.y, (int)qw4.z, (int)qw4.w};
        const block_q8_1 * x0 = s_xq + b * 8 + 2 * j + 0;
        const block_q8_1 * x1 = s_xq + b * 8 + 2 * j + 1;
        const int * u0 = reinterpret_cast<const int *>(x0->qs) + i32_off;
        const int * u1 = reinterpret_cast<const int *>(x1->qs) + i32_off;

        int dot0 = 0, dot1 = 0, sum_u0 = 0, sum_u1 = 0;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int ql = qw[t] & 0x0F0F0F0Fu;
            const int qh = (qw[t] >> 4) & 0x0F0F0F0Fu;
            const int a0 = u0[t];
            const int a1 = u1[t];
            dot0   = dp4a(ql, a0, dot0);
            dot1   = dp4a(qh, a1, dot1);
            sum_u0 = dp4a(0x01010101, a0, sum_u0);
            sum_u1 = dp4a(0x01010101, a1, sum_u1);
        }
        const float d80 = __low2float(x0->ds);
        const float d81 = __low2float(x1->ds);
        sumf += dm.x * (d80 * (dot0 * sc0) + d81 * (dot1 * sc1))
              - dm.y * (d80 * (sum_u0 * m0) + d81 * (sum_u1 * m1));
    }
    sumf = warp_sum(sumf);
    if (lane == 0) y[row] = sumf;
}

template <int N_WARPS>
__global__ void gemv_q6k_kernel(const block_q6_K * __restrict__ W,
                                const block_q8_1 * __restrict__ xq,
                                float * __restrict__ y,
                                int M, int K,
                                const float * __restrict__ add_res = nullptr) {
    const int row = blockIdx.x * N_WARPS + threadIdx.y;
    if (row >= M) return;
    const int lane = threadIdx.x;
    const int nb = K >> 8;
    const block_q6_K * wrow = W + (size_t)row * nb;

    const int b_start = lane >> 4;
    const int h       = (lane >> 3) & 1;
    const int t       = lane & 7;
    const int is      = t >> 2;

    float sumf = 0.0f;
    for (int b = b_start; b < nb; b += 2) {
        const block_q6_K & bk = wrow[b];
        const float d6 = __half2float(__ldg(&bk.d));
        const int ql0 = get_int_b2(bk.ql, 16 * h + t);
        const int ql1 = get_int_b2(bk.ql, 16 * h + 8 + t);
        const int qh  = get_int_b2(bk.qh, 8 * h + t);

        const int q1 = (((ql0 >> 0) & 0x0F0F0F0F) | (((qh >> 0) & 0x03030303) << 4));
        const int q2 = (((ql1 >> 0) & 0x0F0F0F0F) | (((qh >> 2) & 0x03030303) << 4));
        const int q3 = (((ql0 >> 4) & 0x0F0F0F0F) | (((qh >> 4) & 0x03030303) << 4));
        const int q4 = (((ql1 >> 4) & 0x0F0F0F0F) | (((qh >> 6) & 0x03030303) << 4));

        const block_q8_1 * xbase = xq + b * 8 + h * 4;
        const int u1 = reinterpret_cast<const int *>(xbase[0].qs)[t];
        const int u2 = reinterpret_cast<const int *>(xbase[1].qs)[t];
        const int u3 = reinterpret_cast<const int *>(xbase[2].qs)[t];
        const int u4 = reinterpret_cast<const int *>(xbase[3].qs)[t];

        const int s1 = dp4a(q1, u1, 0) - 32 * dp4a(0x01010101, u1, 0);
        const int s2 = dp4a(q2, u2, 0) - 32 * dp4a(0x01010101, u2, 0);
        const int s3 = dp4a(q3, u3, 0) - 32 * dp4a(0x01010101, u3, 0);
        const int s4 = dp4a(q4, u4, 0) - 32 * dp4a(0x01010101, u4, 0);

        const int8_t * sc = bk.scales + 8 * h + is;
        sumf += d6 * (
            __low2float(xbase[0].ds) * (float)(sc[0] * s1) +
            __low2float(xbase[1].ds) * (float)(sc[2] * s2) +
            __low2float(xbase[2].ds) * (float)(sc[4] * s3) +
            __low2float(xbase[3].ds) * (float)(sc[6] * s4));
    }
    sumf = warp_sum(sumf);
    if (lane == 0) {
        y[row] = add_res ? (add_res[row] + sumf) : sumf;
    }
}

// Fast shared-memory cached Q6_K GEMV for K == 3072 (output.weight 315 MiB + Q6_K wv!)
template <int N_WARPS>
__global__ void gemv_q6k_k3072_kernel(const block_q6_K * __restrict__ W,
                                      const block_q8_1 * __restrict__ xq,
                                      float * __restrict__ y,
                                      int M) {
    __shared__ block_q8_1 s_xq[96];
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const uint32_t * src32 = reinterpret_cast<const uint32_t *>(xq);
    uint32_t * dst32 = reinterpret_cast<uint32_t *>(s_xq);
    for (int i = tid; i < 96 * 9; i += N_WARPS * 32) {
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
    const int t       = lane & 7;
    const int is      = t >> 2;

    float sumf = 0.0f;
#pragma unroll
    for (int b = b_start; b < nb; b += 2) {
        const block_q6_K & bk = wrow[b];
        const float d6 = __half2float(__ldg(&bk.d));
        const int ql0 = get_int_b2(bk.ql, 16 * h + t);
        const int ql1 = get_int_b2(bk.ql, 16 * h + 8 + t);
        const int qh  = get_int_b2(bk.qh, 8 * h + t);

        const int q1 = (((ql0 >> 0) & 0x0F0F0F0F) | (((qh >> 0) & 0x03030303) << 4));
        const int q2 = (((ql1 >> 0) & 0x0F0F0F0F) | (((qh >> 2) & 0x03030303) << 4));
        const int q3 = (((ql0 >> 4) & 0x0F0F0F0F) | (((qh >> 4) & 0x03030303) << 4));
        const int q4 = (((ql1 >> 4) & 0x0F0F0F0F) | (((qh >> 6) & 0x03030303) << 4));

        const block_q8_1 * xbase = s_xq + b * 8 + h * 4;
        const int u1 = reinterpret_cast<const int *>(xbase[0].qs)[t];
        const int u2 = reinterpret_cast<const int *>(xbase[1].qs)[t];
        const int u3 = reinterpret_cast<const int *>(xbase[2].qs)[t];
        const int u4 = reinterpret_cast<const int *>(xbase[3].qs)[t];

        const int s1 = dp4a(q1, u1, 0) - 32 * dp4a(0x01010101, u1, 0);
        const int s2 = dp4a(q2, u2, 0) - 32 * dp4a(0x01010101, u2, 0);
        const int s3 = dp4a(q3, u3, 0) - 32 * dp4a(0x01010101, u3, 0);
        const int s4 = dp4a(q4, u4, 0) - 32 * dp4a(0x01010101, u4, 0);

        const int8_t * sc = bk.scales + 8 * h + is;
        sumf += d6 * (
            __low2float(xbase[0].ds) * (float)(sc[0] * s1) +
            __low2float(xbase[1].ds) * (float)(sc[2] * s2) +
            __low2float(xbase[2].ds) * (float)(sc[4] * s3) +
            __low2float(xbase[3].ds) * (float)(sc[6] * s4));
    }
    sumf = warp_sum(sumf);
    if (lane == 0) y[row] = sumf;
}

template <int N_WARPS>
__global__ void gemv_f16_kernel(const half * __restrict__ W,
                                const float * __restrict__ x,
                                float * __restrict__ y,
                                int M, int K) {
    const int row = blockIdx.x * N_WARPS + threadIdx.y;
    if (row >= M) return;
    const int lane = threadIdx.x;
    const uint4 * wrow8 = reinterpret_cast<const uint4 *>(W + (size_t)row * K);
    const int n8 = K >> 3;
    float sum = 0.0f;
    for (int k8 = lane; k8 < n8; k8 += 32) {
        uint4 wv = __ldg(wrow8 + k8);
        const half2 * h2 = reinterpret_cast<const half2 *>(&wv);
        const float4 * x4 = reinterpret_cast<const float4 *>(x + k8 * 8);
        float4 xa = x4[0];
        float4 xb = x4[1];
        float2 f0 = __half22float2(h2[0]);
        float2 f1 = __half22float2(h2[1]);
        float2 f2 = __half22float2(h2[2]);
        float2 f3 = __half22float2(h2[3]);
        sum += f0.x * xa.x + f0.y * xa.y + f1.x * xa.z + f1.y * xa.w
             + f2.x * xb.x + f2.y * xb.y + f3.x * xb.z + f3.y * xb.w;
    }
    sum = warp_sum(sum);
    if (lane == 0) y[row] = sum;
}

template <int N_WARPS>
__global__ void gemv_f32_kernel(const float * __restrict__ W,
                                const float * __restrict__ x,
                                float * __restrict__ y,
                                int M, int K) {
    const int row = blockIdx.x * N_WARPS + threadIdx.y;
    if (row >= M) return;
    const int lane = threadIdx.x;
    const float * wrow = W + (size_t)row * K;
    float sum = 0.0f;
    for (int k = lane * 4; k < K; k += 128) {
        float4 wv = __ldg(reinterpret_cast<const float4 *>(wrow + k));
        float4 xv = *reinterpret_cast<const float4 *>(x + k);
        sum += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    sum = warp_sum(sum);
    if (lane == 0) y[row] = sum;
}

static constexpr size_t kMxfp4SoaEOffset = 786432ull;

__global__ void moe_mxfp4_up_act_q8_kernel(
        const uint8_t * __restrict__ vram_pool,
        const uint8_t * __restrict__ cold_pool,
        const int32_t * __restrict__ slot_map,
        const int32_t * __restrict__ topk_ids,
        const block_q8_1 * __restrict__ x_q8,
        block_q8_1 * __restrict__ act_q8,
        int32_t * __restrict__ miss_log,
        int32_t * __restrict__ miss_cnt,
        int32_t * __restrict__ used_exps, // [n_moe * 10] on GPU 0 only (nullable)
        int layer_id,
        int miss_cap,
        size_t slot_stride,
        int N_out,
        int K_in) {
    __shared__ float  s_act[32];
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    const int my_lut = init_mxfp4_i8_lut(lane);

    const int k_idx = blockIdx.y;
    const int blk_out = blockIdx.x;
    const int e = topk_ids[k_idx];
    const int slot = slot_map[e];

    if (tid == 0 && blk_out == 0) {
        if (used_exps) used_exps[layer_id * 10 + k_idx] = e;
        if (slot < 0 && miss_log && miss_cnt) {
            int pos = atomicAdd(miss_cnt, 1);
            if (pos < miss_cap) miss_log[pos] = (layer_id << 16) | (0 << 15) | e;
        }
    }

    const int nb = K_in >> 5;
    const uint8_t * base = (slot >= 0)
        ? (vram_pool + (size_t)slot * slot_stride)
        : (cold_pool + (size_t)(~slot) * slot_stride);
    const uint4   * qs_base = reinterpret_cast<const uint4 *>(base);
    const uint8_t * e_base  = base + kMxfp4SoaEOffset;

    const int r_in_warp = lane >> 3;
    const int sub_lane  = lane & 7;
    const int local_r   = warp * 4 + r_in_warp;
    const int row       = blk_out * 32 + local_r;

    float sum = 0.0f;
    if (row < N_out) {
        const uint4   * w_qs = qs_base + (size_t)row * nb;
        const uint8_t * w_e  = e_base  + (size_t)row * nb;
        for (int b = sub_lane; b < nb; b += 8) {
            const uint4 qw = __ldg(w_qs + b);
            const uint8_t eb = __ldg(w_e + b);
            const block_q8_1 & bx = x_q8[b];
            const int * q8 = reinterpret_cast<const int *>(bx.qs);
            const int2 v0 = mxfp4_u32_to_i8x8_shfl(qw.x, my_lut);
            const int2 v1 = mxfp4_u32_to_i8x8_shfl(qw.y, my_lut);
            const int2 v2 = mxfp4_u32_to_i8x8_shfl(qw.z, my_lut);
            const int2 v3 = mxfp4_u32_to_i8x8_shfl(qw.w, my_lut);
            int sumi = dp4a(v0.x, q8[0], 0);
            sumi = dp4a(v0.y, q8[4], sumi);
            sumi = dp4a(v1.x, q8[1], sumi);
            sumi = dp4a(v1.y, q8[5], sumi);
            sumi = dp4a(v2.x, q8[2], sumi);
            sumi = dp4a(v2.y, q8[6], sumi);
            sumi = dp4a(v3.x, q8[3], sumi);
            sumi = dp4a(v3.y, q8[7], sumi);
            const float d = e8m0_to_fp32(eb) * 0.5f * __low2float(bx.ds);
            sum += d * (float)sumi;
        }
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 4);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    if (sub_lane == 0) {
        float y = 16.0f * tanhf(sum * (1.0f / 16.0f));
        y = y > 0.0f ? y * y : 0.0f;
        s_act[local_r] = y;
    }
    __syncthreads();

    if (warp == 0) {
        warp_quant_q8_1(s_act[lane], act_q8 + k_idx * (N_out >> 5) + blk_out, lane);
    }
}

__global__ void moe_mxfp4_down_reduce_kernel(
        const uint8_t * __restrict__ vram_pool,
        const uint8_t * __restrict__ cold_pool,
        const int32_t * __restrict__ slot_map,
        const int32_t * __restrict__ topk_ids,
        const float * __restrict__ topk_w,
        const block_q8_1 * __restrict__ act_q8,
        float * __restrict__ out,
        int32_t * __restrict__ miss_log,
        int32_t * __restrict__ miss_cnt,
        int layer_id,
        int miss_cap,
        size_t slot_stride,
        int N_out,
        int K_in,
        int n_used) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int my_lut = init_mxfp4_i8_lut(lane);

    const int row = blockIdx.x * blockDim.y + warp;
    if (row >= N_out) return;
    const int nb = K_in >> 5;

    float total = 0.0f;
    for (int k_idx = 0; k_idx < n_used; ++k_idx) {
        const int e = topk_ids[k_idx];
        const int slot = slot_map[e];
        if (slot < 0 && miss_log && miss_cnt && row == 0 && lane == 0) {
            int pos = atomicAdd(miss_cnt, 1);
            if (pos < miss_cap) miss_log[pos] = (layer_id << 16) | (1 << 15) | e;
        }
        const uint8_t * base = (slot >= 0)
            ? (vram_pool + (size_t)slot * slot_stride)
            : (cold_pool + (size_t)(~slot) * slot_stride);
        const uint4   * w_qs = reinterpret_cast<const uint4 *>(base) + (size_t)row * nb;
        const uint8_t * w_e  = base + kMxfp4SoaEOffset + (size_t)row * nb;
        const block_q8_1 * xq = act_q8 + k_idx * nb;

        float sum = 0.0f;
        for (int b = lane; b < nb; b += 32) {
            const uint4 qw = __ldg(w_qs + b);
            const uint8_t eb = __ldg(w_e + b);
            const block_q8_1 & bx = xq[b];
            const int * q8 = reinterpret_cast<const int *>(bx.qs);
            const int2 v0 = mxfp4_u32_to_i8x8_shfl(qw.x, my_lut);
            const int2 v1 = mxfp4_u32_to_i8x8_shfl(qw.y, my_lut);
            const int2 v2 = mxfp4_u32_to_i8x8_shfl(qw.z, my_lut);
            const int2 v3 = mxfp4_u32_to_i8x8_shfl(qw.w, my_lut);
            int sumi = dp4a(v0.x, q8[0], 0);
            sumi = dp4a(v0.y, q8[4], sumi);
            sumi = dp4a(v1.x, q8[1], sumi);
            sumi = dp4a(v1.y, q8[5], sumi);
            sumi = dp4a(v2.x, q8[2], sumi);
            sumi = dp4a(v2.y, q8[6], sumi);
            sumi = dp4a(v3.x, q8[3], sumi);
            sumi = dp4a(v3.y, q8[7], sumi);
            const float d = e8m0_to_fp32(eb) * 0.5f * __low2float(bx.ds);
            sum += d * (float)sumi;
        }
        total += topk_w[k_idx] * sum;
    }
    total = warp_sum(total);
    if (lane == 0) out[row] = total;
}
