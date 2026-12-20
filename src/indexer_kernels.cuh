#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

static constexpr int kIdxTopK = 2048;
static constexpr int kIdxHistBins = 4096;   // 1-pass 12-bit ordered BF16 (u16 >> 4)
static constexpr uint32_t kIdxZeroBin = 2048u; // idx_float_to_u16(0.0f) >> 4 == 0x8000 >> 4
static constexpr int kIdxHeadDim = 128;
static constexpr int kIdxHeads = 4;
static constexpr int kIdxHotKvLocal = 16384; // 32,768 total recent tokens in VRAM ring
static constexpr int kIdxHotKvMask  = kIdxHotKvLocal - 1;
static constexpr int kSparseDecSplits = 32;
static constexpr int kIdxPfSplitsConst = 2;
static constexpr float kIdxProjScale = 0.044194173824159216f; // 1.0f / sqrtf(512.0f)

// Contiguous interleaved Q8_0 (K, V) entry in DDR4 Zero-Copy (576 B = 9 x 64B cache lines)
// Single host RAM page & PCIe TLB lookup per token!
struct alignas(64) KvEntryQ8 {
    int8_t  k_qs[256]; // offset   0..255 (16 uint4)
    int8_t  v_qs[256]; // offset 256..511 (16 uint4)
    half    k_sc[8];   // offset 512..527
    half    v_sc[8];   // offset 528..543
    uint8_t pad[32];   // offset 544..575
};
static_assert(sizeof(KvEntryQ8) == 576, "KvEntryQ8 must be 576 bytes");

__device__ __forceinline__ uint16_t idx_float_to_u16(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t ord = u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
    return (uint16_t)(ord >> 16);
}

__device__ __forceinline__ float idx_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint32_t idx_warp_sum_u32(uint32_t v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float idx_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

// Scatter local Q (no barrier — shares the single Indexer NVLink barrier!)
__global__ void mqa_q_scatter_nobarrier_kernel(
        const float * __restrict__ q_loc,       // [8 * 256]
        float       * __restrict__ my_q_all,    // [16 * 256]
        float       * __restrict__ peer_q_all,  // [16 * 256]
        int rank) {
    const int base = rank * 8 * 256;
    for (int i = threadIdx.x; i < 8 * 256; i += blockDim.x) {
        float v = q_loc[i];
        my_q_all[base + i] = v;
        peer_q_all[base + i] = v;
    }
}

// ============================================================
// Hybrid KV Store (Interleaved DDR4 1M + Planar Hot VRAM 32K)
// ============================================================
__global__ void mqa_kv_store_hybrid_kernel(
        const float * __restrict__ k_in,
        const float * __restrict__ v_in,
        KvEntryQ8   * __restrict__ kv_ddr,
        int8_t * __restrict__ k_qs_hot, half * __restrict__ k_sc_hot,
        int8_t * __restrict__ v_qs_hot, half * __restrict__ v_sc_hot,
        const int32_t * __restrict__ d_pos, int rank) {
    const int pos = *d_pos;
    if ((pos & 1) != rank) return;
    const int lp = pos >> 1;
    const int hp = lp & kIdxHotKvMask;
    const int blk = threadIdx.y;
    const int lane = threadIdx.x;
    const int idx = blk * 32 + lane;

    float kv = k_in[idx];
    float vv = v_in[idx];
    float amk = idx_warp_max(fabsf(kv));
    float amv = idx_warp_max(fabsf(vv));
    float sk = amk / 127.0f;
    float sv = amv / 127.0f;
    float ik = (amk > 0.0f) ? (127.0f / amk) : 0.0f;
    float iv = (amv > 0.0f) ? (127.0f / amv) : 0.0f;
    int8_t qk = (int8_t)__float2int_rn(kv * ik);
    int8_t qv = (int8_t)__float2int_rn(vv * iv);

    KvEntryQ8 & e = kv_ddr[lp];
    e.k_qs[idx] = qk;
    e.v_qs[idx] = qv;
    const size_t qo_h = (size_t)hp * 256 + idx;
    k_qs_hot[qo_h] = qk;
    v_qs_hot[qo_h] = qv;
    if (lane == 0) {
        half hsk = __float2half(sk);
        half hsv = __float2half(sv);
        e.k_sc[blk] = hsk;
        e.v_sc[blk] = hsv;
        const size_t so_h = (size_t)hp * 8 + blk;
        k_sc_hot[so_h] = hsk;
        v_sc_hot[so_h] = hsv;
    }
}

__global__ void mqa_kv_store_batch_hybrid_kernel(
        const float * __restrict__ qkv,
        const float * __restrict__ v_extra,
        int packed_rows, int off_k, int off_v, bool wv_packed,
        KvEntryQ8   * __restrict__ kv_ddr,
        int8_t * __restrict__ k_qs_hot, half * __restrict__ k_sc_hot,
        int8_t * __restrict__ v_qs_hot, half * __restrict__ v_sc_hot,
        int start_pos, int rank) {
    const int b = blockIdx.x;
    const int pos = start_pos + b;
    if ((pos & 1) != rank) return;
    const int lp = pos >> 1;
    const int hp = lp & kIdxHotKvMask;
    const int blk = threadIdx.y;
    const int lane = threadIdx.x;
    const int idx = blk * 32 + lane;

    const float * k_row = qkv + (size_t)b * packed_rows + off_k;
    const float * v_row = wv_packed ? (qkv + (size_t)b * packed_rows + off_v) : (v_extra + (size_t)b * 256);
    float kv = k_row[idx];
    float vv = v_row[idx];
    float amk = idx_warp_max(fabsf(kv));
    float amv = idx_warp_max(fabsf(vv));
    float sk = amk / 127.0f;
    float sv = amv / 127.0f;
    float ik = (amk > 0.0f) ? (127.0f / amk) : 0.0f;
    float iv = (amv > 0.0f) ? (127.0f / amv) : 0.0f;
    int8_t qk = (int8_t)__float2int_rn(kv * ik);
    int8_t qv = (int8_t)__float2int_rn(vv * iv);

    KvEntryQ8 & e = kv_ddr[lp];
    e.k_qs[idx] = qk;
    e.v_qs[idx] = qv;
    const size_t qo_h = (size_t)hp * 256 + idx;
    k_qs_hot[qo_h] = qk;
    v_qs_hot[qo_h] = qv;
    if (lane == 0) {
        half hsk = __float2half(sk);
        half hsv = __float2half(sv);
        e.k_sc[blk] = hsk;
        e.v_sc[blk] = hsv;
        const size_t so_h = (size_t)hp * 8 + blk;
        k_sc_hot[so_h] = hsk;
        v_sc_hot[so_h] = hsv;
    }
}

// ============================================================
// Indexer K LayerNorm(128, eps=1e-6) + Q8_0 Store
// ============================================================
__global__ void idx_k_norm_store_decode_kernel(
        const float * __restrict__ k_raw,
        const float * __restrict__ norm_w,
        const float * __restrict__ norm_b,
        int8_t * __restrict__ idx_k_qs,
        half   * __restrict__ idx_k_sc,
        const int32_t * __restrict__ d_pos,
        int rank, float eps) {
    const int pos = *d_pos;
    if ((pos & 1) != rank) return;
    const int lp = pos >> 1;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_w[4];
    float v = k_raw[tid];
    float ws = idx_warp_sum(v);
    if (lane == 0) s_w[warp] = ws;
    __syncthreads();
    float mean = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / 128.0f);

    float d = v - mean;
    float wv = idx_warp_sum(d * d);
    if (lane == 0) s_w[warp] = wv;
    __syncthreads();
    float var = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / 128.0f);
    float norm = d * rsqrtf(var + eps) * norm_w[tid] + norm_b[tid];

    float am = idx_warp_max(fabsf(norm));
    float sc = am / 127.0f;
    float isc = (am > 0.0f) ? (127.0f / am) : 0.0f;
    idx_k_qs[(size_t)lp * 128 + tid] = (int8_t)__float2int_rn(norm * isc);
    if (lane == 0) idx_k_sc[(size_t)lp * 4 + warp] = __float2half(sc);
}

__global__ void idx_k_norm_store_batch_kernel(
        const float * __restrict__ qkv,
        int packed_rows, int off_idx_k,
        const float * __restrict__ norm_w,
        const float * __restrict__ norm_b,
        int8_t * __restrict__ idx_k_qs,
        half   * __restrict__ idx_k_sc,
        int start_pos, int rank, float eps) {
    const int b = blockIdx.x;
    const int pos = start_pos + b;
    if ((pos & 1) != rank) return;
    const int lp = pos >> 1;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_w[4];
    float v = qkv[(size_t)b * packed_rows + off_idx_k + tid];
    float ws = idx_warp_sum(v);
    if (lane == 0) s_w[warp] = ws;
    __syncthreads();
    float mean = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / 128.0f);

    float d = v - mean;
    float wv = idx_warp_sum(d * d);
    if (lane == 0) s_w[warp] = wv;
    __syncthreads();
    float var = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / 128.0f);
    float norm = d * rsqrtf(var + eps) * norm_w[tid] + norm_b[tid];

    float am = idx_warp_max(fabsf(norm));
    float sc = am / 127.0f;
    float isc = (am > 0.0f) ? (127.0f / am) : 0.0f;
    idx_k_qs[(size_t)lp * 128 + tid] = (int8_t)__float2int_rn(norm * isc);
    if (lane == 0) idx_k_sc[(size_t)lp * 4 + warp] = __float2half(sc);
}

// ============================================================
// Fused Indexer Q LayerNorm(3072)->Q8_1 + Proj W[4] (Decode)
// ============================================================
__global__ void idx_q_ln_q8_and_proj_decode_kernel(
        const float * __restrict__ x,
        const float * __restrict__ norm_w,
        const float * __restrict__ norm_b,
        const float * __restrict__ proj_w, // [4, E]
        block_q8_1  * __restrict__ out_q8,
        float       * __restrict__ out_w,  // [4]
        int E, float eps) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_w[8];
    __shared__ float s_p[4][8];

    float sum = 0.0f;
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    for (int i = tid; i < E; i += 256) {
        float xi = x[i];
        sum += xi;
        p0 += xi * proj_w[(size_t)0 * E + i];
        p1 += xi * proj_w[(size_t)1 * E + i];
        p2 += xi * proj_w[(size_t)2 * E + i];
        p3 += xi * proj_w[(size_t)3 * E + i];
    }
    sum = idx_warp_sum(sum);
    p0 = idx_warp_sum(p0); p1 = idx_warp_sum(p1);
    p2 = idx_warp_sum(p2); p3 = idx_warp_sum(p3);
    if (lane == 0) {
        s_w[warp] = sum;
        s_p[0][warp] = p0; s_p[1][warp] = p1;
        s_p[2][warp] = p2; s_p[3][warp] = p3;
    }
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int w = 0; w < 8; ++w) t += s_w[w];
        s_w[0] = t / (float)E;
    }
    if (tid < 4) {
        float pt = 0.0f;
        for (int w = 0; w < 8; ++w) pt += s_p[tid][w];
        out_w[tid] = pt * kIdxProjScale;
    }
    __syncthreads();
    const float mean = s_w[0];

    float sq = 0.0f;
    for (int i = tid; i < E; i += 256) {
        float d = x[i] - mean;
        sq += d * d;
    }
    sq = idx_warp_sum(sq);
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int w = 0; w < 8; ++w) t += s_w[w];
        s_w[0] = rsqrtf(t / (float)E + eps);
    }
    __syncthreads();
    const float inv = s_w[0];

    const int n_blk = E >> 5;
    for (int blk = warp; blk < n_blk; blk += 8) {
        const int i = blk * 32 + lane;
        float val = (x[i] - mean) * inv * norm_w[i] + norm_b[i];
        float am = idx_warp_max(fabsf(val));
        float d = am / 127.0f;
        float id = (am > 0.0f) ? (127.0f / am) : 0.0f;
        int8_t q = (int8_t)__float2int_rn(val * id);
        float s_real = idx_warp_sum((float)q * d);
        out_q8[blk].qs[lane] = q;
        if (lane == 0) out_q8[blk].ds = __halves2half2(__float2half(d), __float2half(s_real));
    }
}

__global__ void idx_q_ln_f16_batch_kernel(
        const half  * __restrict__ x_f16,
        const float * __restrict__ norm_w,
        const float * __restrict__ norm_b,
        half        * __restrict__ out_f16,
        int E, float eps) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_w[8];

    const half * xr = x_f16 + (size_t)b * E;
    half * yr = out_f16 + (size_t)b * E;

    float sum = 0.0f;
    for (int i = tid; i < E; i += 256) sum += __half2float(xr[i]);
    sum = idx_warp_sum(sum);
    if (lane == 0) s_w[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int w = 0; w < 8; ++w) t += s_w[w];
        s_w[0] = t / (float)E;
    }
    __syncthreads();
    const float mean = s_w[0];

    float sq = 0.0f;
    for (int i = tid; i < E; i += 256) {
        float d = __half2float(xr[i]) - mean;
        sq += d * d;
    }
    sq = idx_warp_sum(sq);
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int w = 0; w < 8; ++w) t += s_w[w];
        s_w[0] = rsqrtf(t / (float)E + eps);
    }
    __syncthreads();
    const float inv = s_w[0];

    for (int i = tid; i < E; i += 256) {
        float v = (__half2float(xr[i]) - mean) * inv * norm_w[i] + norm_b[i];
        yr[i] = __float2half(v);
    }
}

__global__ void idx_proj_w_batch_kernel(
        const half  * __restrict__ x_f16,
        const float * __restrict__ proj_w,
        float       * __restrict__ out_w,
        int B, int E) {
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_w[8];
    const half  * xr = x_f16 + (size_t)b * E;
    const float * wr = proj_w + (size_t)h * E;
    float acc = 0.0f;
    for (int i = tid; i < E; i += 256) acc += __half2float(xr[i]) * wr[i];
    acc = idx_warp_sum(acc);
    if (lane == 0) s_w[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int w = 0; w < 8; ++w) t += s_w[w];
        out_w[(size_t)b * 4 + h] = t * kIdxProjScale;
    }
}

// ============================================================
// Decode 1-Pass 12-bit (4096-bin) __dp4a INT8 Indexer
// ============================================================
__global__ void __launch_bounds__(256, 2)
idx_score_hist1_decode_kernel(
        const float    * __restrict__ q_idx,
        const float    * __restrict__ w_idx,
        const int8_t   * __restrict__ k_qs,
        const half     * __restrict__ k_sc,
        uint16_t       * __restrict__ scores16,
        uint32_t       * __restrict__ g_hist,
        const int32_t  * __restrict__ d_pos,
        int rank) {
    const int pos = *d_pos;
    if (pos + 1 <= kIdxTopK) return;
    const int n_local = (pos + (2 - rank)) >> 1;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t  s_q8[4][32];
    __shared__ float    s_qsc[4][4];
    __shared__ float    s_w[4];
    __shared__ uint32_t s_hist[kIdxHistBins];

    if (warp < 4) {
        const int h = warp;
        for (int blk = 0; blk < 4; ++blk) {
            float v = q_idx[h * 128 + blk * 32 + lane];
            float am = idx_warp_max(fabsf(v));
            float sc = am / 127.0f;
            float isc = (am > 0.0f) ? (127.0f / am) : 0.0f;
            int8_t qv = (int8_t)__float2int_rn(v * isc);
            uint32_t b0 = (uint32_t)(uint8_t)qv;
            uint32_t b1 = (uint32_t)(uint8_t)__shfl_down_sync(0xFFFFFFFFu, (int)qv, 1);
            uint32_t b2 = (uint32_t)(uint8_t)__shfl_down_sync(0xFFFFFFFFu, (int)qv, 2);
            uint32_t b3 = (uint32_t)(uint8_t)__shfl_down_sync(0xFFFFFFFFu, (int)qv, 3);
            if ((lane & 3) == 0) {
                s_q8[h][blk * 8 + (lane >> 2)] = (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
            }
            if (lane == 0) s_qsc[h][blk] = sc;
        }
    }
    if (tid < 4) s_w[tid] = w_idx[tid];
    for (int i = tid; i < kIdxHistBins; i += 256) s_hist[i] = 0u;
    __syncthreads();

    const int q_blk = lane >> 3;
    const int32_t q0 = s_q8[0][lane];
    const int32_t q1 = s_q8[1][lane];
    const int32_t q2 = s_q8[2][lane];
    const int32_t q3 = s_q8[3][lane];
    const float sc0 = s_qsc[0][q_blk];
    const float sc1 = s_qsc[1][q_blk];
    const float sc2 = s_qsc[2][q_blk];
    const float sc3 = s_qsc[3][q_blk];
    const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2], w3 = s_w[3];

    uint32_t zero_cnt = 0u;
    const int32_t * k32_base = reinterpret_cast<const int32_t *>(k_qs);
    const int stride = gridDim.x * 8;
    for (int j = blockIdx.x * 8 + warp; j < n_local; j += stride) {
        const int32_t kv = __ldg(k32_base + (size_t)j * 32 + lane);
        const float ksc = __half2float(__ldg(k_sc + (size_t)j * 4 + q_blk));
        float d0 = idx_warp_sum((float)__dp4a(q0, kv, 0) * (sc0 * ksc));
        float d1 = idx_warp_sum((float)__dp4a(q1, kv, 0) * (sc1 * ksc));
        float d2 = idx_warp_sum((float)__dp4a(q2, kv, 0) * (sc2 * ksc));
        float d3 = idx_warp_sum((float)__dp4a(q3, kv, 0) * (sc3 * ksc));
        if (lane == 0) {
            float s = fmaxf(0.0f, d0) * w0
                    + fmaxf(0.0f, d1) * w1
                    + fmaxf(0.0f, d2) * w2
                    + fmaxf(0.0f, d3) * w3;
            uint16_t u16 = idx_float_to_u16(s);
            scores16[j] = u16;
            uint32_t bin = (uint32_t)(u16 >> 4);
            if (bin == kIdxZeroBin) ++zero_cnt;
            else atomicAdd(&s_hist[bin], 1u);
        }
    }
    if (lane == 0 && zero_cnt) atomicAdd(&s_hist[kIdxZeroBin], zero_cnt);
    __syncthreads();
    for (int i = tid; i < kIdxHistBins; i += 256) {
        uint32_t v = s_hist[i];
        if (v) atomicAdd(&g_hist[i], v);
    }
}

__global__ void idx_hist1_cut_kernel(
        const uint32_t * __restrict__ my_hist,
        const uint32_t * __restrict__ peer_hist,
        int32_t        * __restrict__ cut,
        const int32_t  * __restrict__ d_pos,
        int rank) {
    if (threadIdx.x != 0) return;
    if (*d_pos + 1 <= kIdxTopK) return;
    uint32_t cum = 0u;
    int b_cut = 0;
    uint32_t rem = kIdxTopK;
    for (int b = kIdxHistBins - 1; b >= 0; --b) {
        uint32_t c = my_hist[b] + peer_hist[b];
        if (cum + c >= (uint32_t)kIdxTopK) {
            b_cut = b;
            rem = (uint32_t)kIdxTopK - cum;
            break;
        }
        cum += c;
    }
    uint32_t my_q = 0u;
    if (rank == 0) {
        my_q = min(my_hist[b_cut], rem);
    } else {
        uint32_t r0_take = min(peer_hist[b_cut], rem);
        my_q = rem - r0_take;
    }
    cut[0] = b_cut;
    cut[1] = (int32_t)my_q;
    cut[2] = 0; // tie_taken
    cut[3] = 0; // n_sel
}

__global__ void idx_collect_sel_decode_kernel(
        const uint16_t * __restrict__ scores16,
        int32_t        * __restrict__ cut,
        int32_t        * __restrict__ sel,
        const int32_t  * __restrict__ d_pos,
        int rank) {
    const int pos = *d_pos;
    if (pos + 1 <= kIdxTopK) return;
    const int n_local = (pos + (2 - rank)) >> 1;
    const uint32_t b_cut = (uint32_t)cut[0];
    const int32_t  my_q  = cut[1];
    const int stride = gridDim.x * 256;
    for (int idx = blockIdx.x * 256 + threadIdx.x; idx < n_local; idx += stride) {
        const int j = n_local - 1 - idx;
        const uint32_t bin = (uint32_t)(__ldg(scores16 + j) >> 4);
        bool take = false;
        if (bin > b_cut) {
            take = true;
        } else if (bin == b_cut && my_q > 0) {
            if (*((volatile int32_t *)&cut[2]) < my_q && atomicAdd(&cut[2], 1) < my_q) {
                take = true;
            }
        }
        if (take) {
            int dst = atomicAdd(&cut[3], 1);
            if (dst < kIdxTopK) sel[dst] = j;
        }
    }
}

// ============================================================
// High-Occupancy Register-O + Interleaved KvEntryQ8 Sparse FlashDecoding
// ============================================================
template <int kSplits = kSparseDecSplits>
__global__ void __launch_bounds__(256, 2)
mqa_attn_sparse_exact_splitk_kernel(
        const float   * __restrict__ q_all,
        const KvEntryQ8 * __restrict__ kv_ddr,
        const int8_t  * __restrict__ k_qs_hot, const half * __restrict__ k_sc_hot,
        const int8_t  * __restrict__ v_qs_hot, const half * __restrict__ v_sc_hot,
        const int32_t * __restrict__ d_sel,
        const int32_t * __restrict__ d_cut,
        float         * __restrict__ part_m,
        float         * __restrict__ part_l,
        float         * __restrict__ part_o,
        const int32_t * __restrict__ d_pos,
        int rank,
        bool use_indexer) {
    using namespace nvcuda;
    const int sp   = blockIdx.x;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;
    const int pos  = *d_pos;
    const int n_local = (pos + (2 - rank)) >> 1;
    const bool sparse = (use_indexer && (pos + 1 > kIdxTopK));
    const int n_iter  = sparse ? min(d_cut[3], kIdxTopK) : n_local;

    const int chunk = (n_iter + kSplits - 1) / kSplits;
    const int t_begin = sp * chunk;
    const int t_end   = min(n_iter, t_begin + chunk);

    if (t_begin >= t_end) {
        if (tid < 16) {
            part_m[tid * kSplits + sp] = -FLT_MAX;
            part_l[tid * kSplits + sp] = 0.0f;
        }
        for (int idx = tid; idx < 16 * 256; idx += 256) {
            part_o[(size_t)((idx >> 8) * kSplits + sp) * 256 + (idx & 255)] = 0.0f;
        }
        return;
    }

    alignas(16) __shared__ half  s_q[16][264];
    alignas(16) __shared__ half  s_kv[16][264];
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

    const int tk  = tid >> 4;
    const int seg = tid & 15;
    const int col = seg * 16;
    const int blk = seg >> 1;
    const int k_base = warp * 32;
    float * s_resc = reinterpret_cast<float *>(s_kv);

    auto load_kv_tile = [&](bool is_v, const int8_t * qs_hot, const half * sc_hot, int t0, int tn) {
        if (tk < tn) {
            const int j = sparse ? d_sel[t0 + tk] : (t0 + tk);
            const bool is_hot = (j + kIdxHotKvLocal >= n_local);
            uint4 qv;
            float sc;
            if (is_hot) {
                const int ri = j & kIdxHotKvMask;
                qv = __ldg(reinterpret_cast<const uint4 *>(qs_hot + (size_t)ri * 256) + seg);
                sc = __half2float(__ldg(&sc_hot[(size_t)ri * 8 + blk]));
            } else {
                const KvEntryQ8 * ep = kv_ddr + j;
                const int8_t * qp = is_v ? ep->v_qs : ep->k_qs;
                const half   * sp_p = is_v ? ep->v_sc : ep->k_sc;
                qv = __ldg(reinterpret_cast<const uint4 *>(qp) + seg);
                sc = __half2float(__ldg(&sp_p[blk]));
            }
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
        load_kv_tile(false, k_qs_hot, k_sc_hot, t0, tn);
        if (tid == 0) s_need_rescale = 0;
        __syncthreads();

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

        for (int idx = tid; idx < 256; idx += 256) {
            float sum = s_s_part[0][idx] + s_s_part[1][idx] + s_s_part[2][idx] + s_s_part[3][idx]
                      + s_s_part[4][idx] + s_s_part[5][idx] + s_s_part[6][idx] + s_s_part[7][idx];
            s_s_part[0][idx] = sum * 0.0625f;
        }
        __syncthreads();

        if (tid < 16) {
            const int h = tid;
            float m_old = s_m[h];
            float m_new = m_old;
            for (int c = 0; c < tn; ++c) m_new = fmaxf(m_new, s_s_part[0][h * 16 + c]);
            float po = (m_old == -FLT_MAX) ? 0.0f : __expf(m_old - m_new);
            if (m_old != -FLT_MAX && m_new > m_old) s_need_rescale = 1;
            float l = s_l[h] * po;
            for (int c = 0; c < 16; ++c) {
                float p = (c < tn) ? __expf(s_s_part[0][h * 16 + c] - m_new) : 0.0f;
                s_p[h][c] = __float2half(p);
                l += p;
            }
            s_m[h] = m_new;
            s_l[h] = l;
            s_pold[h] = po;
        }
        __syncthreads();

        if (s_need_rescale) {
            wmma::store_matrix_sync(s_resc + warp * 256, acc_o0, 16, wmma::mem_row_major);
            __syncthreads();
            for (int idx = tid; idx < 2048; idx += 256) s_resc[idx] *= s_pold[(idx >> 4) & 15];
            __syncthreads();
            wmma::load_matrix_sync(acc_o0, s_resc + warp * 256, 16, wmma::mem_row_major);
            __syncthreads();
            wmma::store_matrix_sync(s_resc + warp * 256, acc_o1, 16, wmma::mem_row_major);
            __syncthreads();
            for (int idx = tid; idx < 2048; idx += 256) s_resc[idx] *= s_pold[(idx >> 4) & 15];
            __syncthreads();
            wmma::load_matrix_sync(acc_o1, s_resc + warp * 256, 16, wmma::mem_row_major);
            __syncthreads();
        }

        load_kv_tile(true, v_qs_hot, v_sc_hot, t0, tn);
        __syncthreads();

        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fp;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fv0, fv1;
            wmma::load_matrix_sync(fp, &s_p[0][0], 16);
            wmma::load_matrix_sync(fv0, &s_kv[0][warp * 32], 264);
            wmma::load_matrix_sync(fv1, &s_kv[0][warp * 32 + 16], 264);
            wmma::mma_sync(acc_o0, fp, fv0, acc_o0);
            wmma::mma_sync(acc_o1, fp, fv1, acc_o1);
        }
        __syncthreads();
    }

    if (tid < 16) {
        part_m[tid * kSplits + sp] = s_m[tid];
        part_l[tid * kSplits + sp] = s_l[tid];
    }
    wmma::store_matrix_sync(s_resc + warp * 256, acc_o0, 16, wmma::mem_row_major);
    __syncthreads();
    for (int idx = tid; idx < 2048; idx += 256) {
        const int w = idx >> 8;
        const int r = (idx >> 4) & 15;
        const int c = idx & 15;
        part_o[(size_t)(r * kSplits + sp) * 256 + w * 32 + c] = s_resc[idx];
    }
    __syncthreads();
    wmma::store_matrix_sync(s_resc + warp * 256, acc_o1, 16, wmma::mem_row_major);
    __syncthreads();
    for (int idx = tid; idx < 2048; idx += 256) {
        const int w = idx >> 8;
        const int r = (idx >> 4) & 15;
        const int c = idx & 15;
        part_o[(size_t)(r * kSplits + sp) * 256 + w * 32 + 16 + c] = s_resc[idx];
    }
}

// ============================================================
// Prefill 1-Pass 12-bit WMMA Indexer with Zero-Contention
// Register zero_cnt + Hardware __match_any_sync Warp-Coalesced Atomics!
// ============================================================
__global__ void __launch_bounds__(256, 2)
idx_score_hist1_pf_wmma_kernel(
        const half     * __restrict__ q_idx,
        const float    * __restrict__ w_idx,
        const int8_t   * __restrict__ k_qs,
        const half     * __restrict__ k_sc,
        uint16_t       * __restrict__ scores16,
        uint32_t       * __restrict__ g_hist,
        int start_pos, int nb, int n_local_max, int rank) {
    using namespace nvcuda;
    const int q_blk = blockIdx.y;
    const int r0 = q_blk * 16;
    const int nr = min(16, nb - r0);
    if (nr <= 0) return;
    if (start_pos + r0 + nr <= kIdxTopK) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    alignas(16) __shared__ half  s_q[64][136];
    alignas(16) __shared__ half  s_k[32][136];
    alignas(16) __shared__ float s_dot[64][32];
    __shared__ float s_w[16][4];

    for (int i = tid; i < 64 * 128; i += 256) {
        int qr = i >> 7;
        int qc = i & 127;
        int row = r0 + (qr >> 2);
        s_q[qr][qc] = (row < nb) ? __ldg(q_idx + (size_t)row * 512 + (qr & 3) * 128 + qc) : __float2half(0.0f);
    }
    if (tid < 64) {
        int row = r0 + (tid >> 2);
        s_w[tid >> 2][tid & 3] = (row < nb) ? __ldg(w_idx + (size_t)row * 4 + (tid & 3)) : 0.0f;
    }
    __syncthreads();

    const int w_m = (warp >> 1) * 16;
    const int w_n = (warp & 1) * 16;
    const int max_j = (start_pos + r0 + nr - 1 + (2 - rank)) >> 1;
    const int stride = gridDim.x * 32;

    // Each warp exclusively owns 2 fixed rows across ALL j0 tiles!
    const int rr0 = warp;      // 0..7
    const int rr1 = warp + 8;  // 8..15
    uint32_t zero_cnt0 = 0u;
    uint32_t zero_cnt1 = 0u;

    for (int j0 = blockIdx.x * 32; j0 < max_j; j0 += stride) {
        {
            const int kr = tid >> 3;
            const int ks = tid & 7;
            const int j = j0 + kr;
            if (j < max_j) {
                const uint4 qv = __ldg(reinterpret_cast<const uint4 *>(k_qs + (size_t)j * 128) + ks);
                const float sc = __half2float(__ldg(k_sc + (size_t)j * 4 + (ks >> 1)));
                half2 * dst = reinterpret_cast<half2 *>(&s_k[kr][ks * 16]);
                dst[0] = __floats2half2_rn((float)(int8_t)((qv.x >>  0) & 0xFF) * sc, (float)(int8_t)((qv.x >>  8) & 0xFF) * sc);
                dst[1] = __floats2half2_rn((float)(int8_t)((qv.x >> 16) & 0xFF) * sc, (float)(int8_t)((qv.x >> 24) & 0xFF) * sc);
                dst[2] = __floats2half2_rn((float)(int8_t)((qv.y >>  0) & 0xFF) * sc, (float)(int8_t)((qv.y >>  8) & 0xFF) * sc);
                dst[3] = __floats2half2_rn((float)(int8_t)((qv.y >> 16) & 0xFF) * sc, (float)(int8_t)((qv.y >> 24) & 0xFF) * sc);
                dst[4] = __floats2half2_rn((float)(int8_t)((qv.z >>  0) & 0xFF) * sc, (float)(int8_t)((qv.z >>  8) & 0xFF) * sc);
                dst[5] = __floats2half2_rn((float)(int8_t)((qv.z >> 16) & 0xFF) * sc, (float)(int8_t)((qv.z >> 24) & 0xFF) * sc);
                dst[6] = __floats2half2_rn((float)(int8_t)((qv.w >>  0) & 0xFF) * sc, (float)(int8_t)((qv.w >>  8) & 0xFF) * sc);
                dst[7] = __floats2half2_rn((float)(int8_t)((qv.w >> 16) & 0xFF) * sc, (float)(int8_t)((qv.w >> 24) & 0xFF) * sc);
            } else {
                uint4 * dst4 = reinterpret_cast<uint4 *>(&s_k[kr][ks * 16]);
                dst4[0] = make_uint4(0, 0, 0, 0);
                dst4[1] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> aq;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bk;
#pragma unroll
        for (int k = 0; k < 128; k += 16) {
            wmma::load_matrix_sync(aq, &s_q[w_m][k], 136);
            wmma::load_matrix_sync(bk, &s_k[w_n][k], 136);
            wmma::mma_sync(acc, aq, bk, acc);
        }
        wmma::store_matrix_sync(&s_dot[w_m][w_n], acc, 32, wmma::mem_row_major);
        __syncthreads();

        const int j = j0 + lane;
        // Row rr0
        {
            const int row = r0 + rr0;
            const int q_pos = start_pos + row;
            uint32_t bin = 0xFFFFFFFFu;
            if (row < nb && q_pos + 1 > kIdxTopK && (2 * j + rank <= q_pos)) {
                float s = fmaxf(0.0f, s_dot[rr0 * 4 + 0][lane]) * s_w[rr0][0]
                        + fmaxf(0.0f, s_dot[rr0 * 4 + 1][lane]) * s_w[rr0][1]
                        + fmaxf(0.0f, s_dot[rr0 * 4 + 2][lane]) * s_w[rr0][2]
                        + fmaxf(0.0f, s_dot[rr0 * 4 + 3][lane]) * s_w[rr0][3];
                uint16_t u16 = idx_float_to_u16(s);
                scores16[(size_t)row * n_local_max + j] = u16;
                uint32_t b = (uint32_t)(u16 >> 4);
                if (b == kIdxZeroBin) ++zero_cnt0;
                else bin = b;
            }
            uint32_t same = __match_any_sync(0xFFFFFFFFu, bin);
            if (bin < kIdxHistBins && lane == (__ffs(same) - 1)) {
                atomicAdd(&g_hist[(size_t)row * kIdxHistBins + bin], (uint32_t)__popc(same));
            }
        }
        // Row rr1
        {
            const int row = r0 + rr1;
            const int q_pos = start_pos + row;
            uint32_t bin = 0xFFFFFFFFu;
            if (row < nb && q_pos + 1 > kIdxTopK && (2 * j + rank <= q_pos)) {
                float s = fmaxf(0.0f, s_dot[rr1 * 4 + 0][lane]) * s_w[rr1][0]
                        + fmaxf(0.0f, s_dot[rr1 * 4 + 1][lane]) * s_w[rr1][1]
                        + fmaxf(0.0f, s_dot[rr1 * 4 + 2][lane]) * s_w[rr1][2]
                        + fmaxf(0.0f, s_dot[rr1 * 4 + 3][lane]) * s_w[rr1][3];
                uint16_t u16 = idx_float_to_u16(s);
                scores16[(size_t)row * n_local_max + j] = u16;
                uint32_t b = (uint32_t)(u16 >> 4);
                if (b == kIdxZeroBin) ++zero_cnt1;
                else bin = b;
            }
            uint32_t same = __match_any_sync(0xFFFFFFFFu, bin);
            if (bin < kIdxHistBins && lane == (__ffs(same) - 1)) {
                atomicAdd(&g_hist[(size_t)row * kIdxHistBins + bin], (uint32_t)__popc(same));
            }
        }
        __syncthreads();
    }

    // Flush ReLU zero counts ONCE per warp for the entire kernel!
    uint32_t z0 = idx_warp_sum_u32(zero_cnt0);
    if (lane == 0 && z0 && (r0 + rr0) < nb) {
        atomicAdd(&g_hist[(size_t)(r0 + rr0) * kIdxHistBins + kIdxZeroBin], z0);
    }
    uint32_t z1 = idx_warp_sum_u32(zero_cnt1);
    if (lane == 0 && z1 && (r0 + rr1) < nb) {
        atomicAdd(&g_hist[(size_t)(r0 + rr1) * kIdxHistBins + kIdxZeroBin], z1);
    }
}

__global__ void idx_hist1_cut_pf_kernel(
        const uint32_t * __restrict__ my_hist,
        const uint32_t * __restrict__ peer_hist,
        int32_t        * __restrict__ cuts,
        int start_pos, int rank) {
    if (threadIdx.x != 0) return;
    const int row = blockIdx.x;
    if (start_pos + row + 1 <= kIdxTopK) return;
    const uint32_t * mh = my_hist + (size_t)row * kIdxHistBins;
    const uint32_t * ph = peer_hist + (size_t)row * kIdxHistBins;
    int32_t * cut = cuts + (size_t)row * 8;
    uint32_t cum = 0u;
    int b_cut = 0;
    uint32_t rem = kIdxTopK;
    for (int b = kIdxHistBins - 1; b >= 0; --b) {
        uint32_t c = mh[b] + ph[b];
        if (cum + c >= (uint32_t)kIdxTopK) {
            b_cut = b;
            rem = (uint32_t)kIdxTopK - cum;
            break;
        }
        cum += c;
    }
    uint32_t my_q = 0u;
    if (rank == 0) {
        my_q = min(mh[b_cut], rem);
    } else {
        uint32_t r0_take = min(ph[b_cut], rem);
        my_q = rem - r0_take;
    }
    cut[0] = b_cut;
    cut[1] = (int32_t)my_q;
    cut[2] = 0;
    cut[3] = 0;
}

__global__ void idx_collect_sel_pf_kernel(
        const uint16_t * __restrict__ scores16,
        int32_t        * __restrict__ cuts,
        int32_t        * __restrict__ sels,
        int start_pos, int n_local_max, int rank) {
    const int row = blockIdx.y;
    const int q_pos = start_pos + row;
    if (q_pos + 1 <= kIdxTopK) return;
    const int n_local = (q_pos + (2 - rank)) >> 1;
    int32_t * cut = cuts + (size_t)row * 8;
    const uint32_t b_cut = (uint32_t)cut[0];
    const int32_t  my_q  = cut[1];
    const uint16_t * s_row = scores16 + (size_t)row * n_local_max;
    int32_t * sel_row = sels + (size_t)row * kIdxTopK;
    const int stride = gridDim.x * 256;
    for (int idx = blockIdx.x * 256 + threadIdx.x; idx < n_local; idx += stride) {
        const int j = n_local - 1 - idx;
        const uint32_t bin = (uint32_t)(__ldg(s_row + j) >> 4);
        bool take = false;
        if (bin > b_cut) {
            take = true;
        } else if (bin == b_cut && my_q > 0) {
            if (*((volatile int32_t *)&cut[2]) < my_q && atomicAdd(&cut[2], 1) < my_q) {
                take = true;
            }
        }
        if (take) {
            int dst = atomicAdd(&cut[3], 1);
            if (dst < kIdxTopK) sel_row[dst] = j;
        }
    }
}

// ============================================================
// High-Occupancy Register-O + Interleaved KvEntryQ8 Sparse Prefill MQA
// ============================================================
__global__ void __launch_bounds__(256, 2)
mqa_pf_sparse_splitk_kernel(
        const half      * __restrict__ q_all,
        const KvEntryQ8 * __restrict__ kv_ddr,
        const int8_t    * __restrict__ k_qs_hot, const half * __restrict__ k_sc_hot,
        const int8_t    * __restrict__ v_qs_hot, const half * __restrict__ v_sc_hot,
        const int32_t   * __restrict__ sels,
        const int32_t   * __restrict__ cuts,
        float           * __restrict__ part_m,
        float           * __restrict__ part_l,
        float           * __restrict__ part_o,
        int b0, int start_pos, int rank) {
    using namespace nvcuda;
    const int sp   = blockIdx.x;
    const int row  = blockIdx.y;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;

    const int q_pos   = start_pos + b0 + row;
    const int n_local = (q_pos + (2 - rank)) >> 1;
    const bool sparse = (q_pos + 1 > kIdxTopK);
    const int n_iter  = sparse ? min(cuts[(size_t)row * 8 + 3], kIdxTopK) : n_local;

    const int chunk = (n_iter + kIdxPfSplitsConst - 1) / kIdxPfSplitsConst;
    const int t_begin = sp * chunk;
    const int t_end   = min(n_iter, t_begin + chunk);

    const size_t ml_off = ((size_t)row * kIdxPfSplitsConst + sp) * 16;
    const size_t o_off  = ml_off * 256;

    if (t_begin >= t_end) {
        if (tid < 16) {
            part_m[ml_off + tid] = -FLT_MAX;
            part_l[ml_off + tid] = 0.0f;
        }
        for (int i = tid; i < 16 * 256; i += 256) part_o[o_off + i] = 0.0f;
        return;
    }

    alignas(16) __shared__ half  s_q[16][264];
    alignas(16) __shared__ half  s_kv[16][264];
    alignas(16) __shared__ float s_s_part[8][256];
    alignas(16) __shared__ half  s_p[16][16];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_pold[16];
    __shared__ int   s_need_rescale;

    const half * q_row = q_all + (size_t)(b0 + row) * 16 * 256;
    for (int idx = tid; idx < 16 * 256; idx += 256) {
        s_q[idx >> 8][idx & 255] = q_row[idx];
    }
    if (tid < 16) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
    }

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_o0, acc_o1;
    wmma::fill_fragment(acc_o0, 0.0f);
    wmma::fill_fragment(acc_o1, 0.0f);

    const int tk  = tid >> 4;
    const int seg = tid & 15;
    const int col = seg * 16;
    const int blk = seg >> 1;
    const int k_base = warp * 32;
    float * s_resc = reinterpret_cast<float *>(s_kv);
    const int32_t * sel_row = sels + (size_t)row * kIdxTopK;

    auto load_kv_tile = [&](bool is_v, const int8_t * qs_hot, const half * sc_hot, int t0, int tn) {
        if (tk < tn) {
            const int j = sparse ? sel_row[t0 + tk] : (t0 + tk);
            const bool is_hot = (j + kIdxHotKvLocal >= n_local);
            uint4 qv;
            float sc;
            if (is_hot) {
                const int ri = j & kIdxHotKvMask;
                qv = __ldg(reinterpret_cast<const uint4 *>(qs_hot + (size_t)ri * 256) + seg);
                sc = __half2float(__ldg(&sc_hot[(size_t)ri * 8 + blk]));
            } else {
                const KvEntryQ8 * ep = kv_ddr + j;
                const int8_t * qp = is_v ? ep->v_qs : ep->k_qs;
                const half   * sp_p = is_v ? ep->v_sc : ep->k_sc;
                qv = __ldg(reinterpret_cast<const uint4 *>(qp) + seg);
                sc = __half2float(__ldg(&sp_p[blk]));
            }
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
        load_kv_tile(false, k_qs_hot, k_sc_hot, t0, tn);
        if (tid == 0) s_need_rescale = 0;
        __syncthreads();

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

        for (int idx = tid; idx < 256; idx += 256) {
            float sum = s_s_part[0][idx] + s_s_part[1][idx] + s_s_part[2][idx] + s_s_part[3][idx]
                      + s_s_part[4][idx] + s_s_part[5][idx] + s_s_part[6][idx] + s_s_part[7][idx];
            s_s_part[0][idx] = sum * 0.0625f;
        }
        __syncthreads();

        if (tid < 16) {
            const int h = tid;
            float m_old = s_m[h];
            float m_new = m_old;
            for (int c = 0; c < tn; ++c) m_new = fmaxf(m_new, s_s_part[0][h * 16 + c]);
            float po = (m_old == -FLT_MAX) ? 0.0f : __expf(m_old - m_new);
            if (m_old != -FLT_MAX && m_new > m_old) s_need_rescale = 1;
            float l = s_l[h] * po;
            for (int c = 0; c < 16; ++c) {
                float p = (c < tn) ? __expf(s_s_part[0][h * 16 + c] - m_new) : 0.0f;
                s_p[h][c] = __float2half(p);
                l += p;
            }
            s_m[h] = m_new;
            s_l[h] = l;
            s_pold[h] = po;
        }
        __syncthreads();

        if (s_need_rescale) {
            wmma::store_matrix_sync(s_resc + warp * 256, acc_o0, 16, wmma::mem_row_major);
            __syncthreads();
            for (int idx = tid; idx < 2048; idx += 256) s_resc[idx] *= s_pold[(idx >> 4) & 15];
            __syncthreads();
            wmma::load_matrix_sync(acc_o0, s_resc + warp * 256, 16, wmma::mem_row_major);
            __syncthreads();
            wmma::store_matrix_sync(s_resc + warp * 256, acc_o1, 16, wmma::mem_row_major);
            __syncthreads();
            for (int idx = tid; idx < 2048; idx += 256) s_resc[idx] *= s_pold[(idx >> 4) & 15];
            __syncthreads();
            wmma::load_matrix_sync(acc_o1, s_resc + warp * 256, 16, wmma::mem_row_major);
            __syncthreads();
        }

        load_kv_tile(true, v_qs_hot, v_sc_hot, t0, tn);
        __syncthreads();

        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fp;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fv0, fv1;
            wmma::load_matrix_sync(fp, &s_p[0][0], 16);
            wmma::load_matrix_sync(fv0, &s_kv[0][warp * 32], 264);
            wmma::load_matrix_sync(fv1, &s_kv[0][warp * 32 + 16], 264);
            wmma::mma_sync(acc_o0, fp, fv0, acc_o0);
            wmma::mma_sync(acc_o1, fp, fv1, acc_o1);
        }
        __syncthreads();
    }

    if (tid < 16) {
        part_m[ml_off + tid] = s_m[tid];
        part_l[ml_off + tid] = s_l[tid];
    }
    wmma::store_matrix_sync(s_resc + warp * 256, acc_o0, 16, wmma::mem_row_major);
    __syncthreads();
    for (int idx = tid; idx < 2048; idx += 256) {
        const int w = idx >> 8;
        const int r = (idx >> 4) & 15;
        const int c = idx & 15;
        part_o[o_off + (size_t)r * 256 + w * 32 + c] = s_resc[idx];
    }
    __syncthreads();
    wmma::store_matrix_sync(s_resc + warp * 256, acc_o1, 16, wmma::mem_row_major);
    __syncthreads();
    for (int idx = tid; idx < 2048; idx += 256) {
        const int w = idx >> 8;
        const int r = (idx >> 4) & 15;
        const int c = idx & 15;
        part_o[o_off + (size_t)r * 256 + w * 32 + 16 + c] = s_resc[idx];
    }
}

// Parallel reduction: grid = (nb, 16), block = 256
__global__ void mqa_pf_sparse_reduce_kernel(
        const float * __restrict__ part_m,
        const float * __restrict__ part_l,
        const float * __restrict__ part_o,
        float       * __restrict__ mlo_all,
        int b0) {
    const int row = blockIdx.x;
    const int hh  = blockIdx.y;
    const int c   = threadIdx.x; // 0..255
    const size_t b_s0 = (size_t)row * kIdxPfSplitsConst;
    float m0 = part_m[(b_s0 + 0) * 16 + hh];
    float m1 = part_m[(b_s0 + 1) * 16 + hh];
    float m_all = fmaxf(m0, m1);
    float w0 = (m0 > -FLT_MAX * 0.5f) ? __expf(m0 - m_all) : 0.0f;
    float w1 = (m1 > -FLT_MAX * 0.5f) ? __expf(m1 - m_all) : 0.0f;
    float l_all = part_l[(b_s0 + 0) * 16 + hh] * w0 + part_l[(b_s0 + 1) * 16 + hh] * w1;
    float o_acc = part_o[((b_s0 + 0) * 16 + hh) * 256 + c] * w0
                + part_o[((b_s0 + 1) * 16 + hh) * 256 + c] * w1;
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    float * out_base = mlo_all + ((size_t)(b0 + row) * 16 + hh) * 260;
    out_base[4 + c] = o_acc * inv_l;
    if (c == 0) {
        out_base[0] = m_all;
        out_base[1] = l_all;
        out_base[2] = 0.0f;
        out_base[3] = 0.0f;
    }
}

__global__ void tile_kv_ddr_kernel(
        KvEntryQ8 * __restrict__ kv_ddr,
        int n_local) {
    const int j = blockIdx.x + 32;
    if (j >= n_local) return;
    const int src = j & 31;
    const int tid = threadIdx.x;
    kv_ddr[j].k_qs[tid] = kv_ddr[src].k_qs[tid];
    kv_ddr[j].v_qs[tid] = kv_ddr[src].v_qs[tid];
    if (tid < 8) {
        kv_ddr[j].k_sc[tid] = kv_ddr[src].k_sc[tid];
        kv_ddr[j].v_sc[tid] = kv_ddr[src].v_sc[tid];
    }
}

__global__ void tile_idx_kv_cache_kernel(
        int8_t * __restrict__ idx_k_qs,
        half   * __restrict__ idx_k_sc,
        int n_local) {
    const int j = blockIdx.x + 32;
    if (j >= n_local) return;
    const int src = j & 31;
    const int tid = threadIdx.x;
    int8_t v = idx_k_qs[(size_t)src * 128 + ((tid + j) & 127)];
    if (((j >> 5) ^ tid) & 1) v = (int8_t)(-v);
    idx_k_qs[(size_t)j * 128 + tid] = v;
    if (tid < 4) idx_k_sc[(size_t)j * 4 + tid] = idx_k_sc[(size_t)src * 4 + ((tid + j) & 3)];
}
