#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

struct TpNvlinkState {
    static constexpr int kRingSlots = 64;
    static constexpr int kSlotFloats = 12288;

    float * my_buf = nullptr;
    float * peer_buf = nullptr;
    volatile uint32_t * my_flag = nullptr;
    volatile uint32_t * peer_flag = nullptr;
    uint32_t * d_step = nullptr;
    uint2 * my_argmax = nullptr;
    uint2 * peer_argmax = nullptr;
    bool use_fp16 = true;
};

#ifdef __CUDACC__
__device__ __forceinline__ void st_wt_u4(uint4 * p, uint4 v) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ uint4 ld_cv_u4(const uint4 * p) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_release_sys_u32(volatile uint32_t * addr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(volatile uint32_t * addr) {
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
    return val;
}

__global__ void __launch_bounds__(1024, 1)
tp_nvlink_allreduce_fp16_kernel(float * __restrict__ local_buf,
                                float * __restrict__ my_map_base,
                                const float * __restrict__ peer_map_base,
                                volatile uint32_t * __restrict__ my_flag,
                                volatile uint32_t * __restrict__ peer_flag,
                                uint32_t * __restrict__ d_step,
                                int n_elems) {
    __shared__ uint32_t s_step;
    const int tid = threadIdx.x;
    if (tid == 0) s_step = *d_step + 1u;
    __syncthreads();
    const uint32_t step = s_step;
    const size_t slot_off = (size_t)(step & (TpNvlinkState::kRingSlots - 1u)) * TpNvlinkState::kSlotFloats;
    uint4 * m4 = reinterpret_cast<uint4 *>(my_map_base + slot_off);
    const uint4 * p4 = reinterpret_cast<const uint4 *>(peer_map_base + slot_off);
    float4 * l4 = reinterpret_cast<float4 *>(local_buf);
    const int n8 = n_elems >> 3;

    float4 ra, rb;
    if (tid < n8) {
        ra = l4[2 * tid + 0];
        rb = l4[2 * tid + 1];
        __half2 h0 = __floats2half2_rn(ra.x, ra.y);
        __half2 h1 = __floats2half2_rn(ra.z, ra.w);
        __half2 h2 = __floats2half2_rn(rb.x, rb.y);
        __half2 h3 = __floats2half2_rn(rb.z, rb.w);
        uint4 v;
        std::memcpy(&v.x, &h0, 4);
        std::memcpy(&v.y, &h1, 4);
        std::memcpy(&v.z, &h2, 4);
        std::memcpy(&v.w, &h3, 4);
        st_wt_u4(m4 + tid, v);
    }
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u32(my_flag, step);
        while (ld_acquire_sys_u32(peer_flag) < step) {}
        *d_step = step;
    }
    __syncthreads();
    if (tid < n8) {
        uint4 v = ld_cv_u4(p4 + tid);
        __half2 h0, h1, h2, h3;
        std::memcpy(&h0, &v.x, 4);
        std::memcpy(&h1, &v.y, 4);
        std::memcpy(&h2, &v.z, 4);
        std::memcpy(&h3, &v.w, 4);
        float2 f0 = __half22float2(h0);
        float2 f1 = __half22float2(h1);
        float2 f2 = __half22float2(h2);
        float2 f3 = __half22float2(h3);
        l4[2 * tid + 0] = make_float4(ra.x + f0.x, ra.y + f0.y, ra.z + f1.x, ra.w + f1.y);
        l4[2 * tid + 1] = make_float4(rb.x + f2.x, rb.y + f2.y, rb.z + f3.x, rb.w + f3.y);
    }
}

// Fused NVLink FP16 AllReduce + SoA Hyper-Connection 3x3 Write Mix (100% coalesced float4!)
// streams layout: SoA [3, E] -> stream s at streams + s * E
__global__ void __launch_bounds__(1024, 1)
tp_nvlink_allreduce_fp16_hc_write_kernel(
        const float * __restrict__ local_buf,
        float * __restrict__ streams,
        const half * __restrict__ mix_fp16,
        const float * __restrict__ write_w,
        float * __restrict__ my_map_base,
        const float * __restrict__ peer_map_base,
        volatile uint32_t * __restrict__ my_flag,
        volatile uint32_t * __restrict__ peer_flag,
        uint32_t * __restrict__ d_step,
        int n_elems) {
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
    const float4 * l4 = reinterpret_cast<const float4 *>(local_buf);
    const int n8 = n_elems >> 3;

    float4 ra, rb;
    if (tid < n8) {
        ra = l4[2 * tid + 0];
        rb = l4[2 * tid + 1];
        __half2 h0 = __floats2half2_rn(ra.x, ra.y);
        __half2 h1 = __floats2half2_rn(ra.z, ra.w);
        __half2 h2 = __floats2half2_rn(rb.x, rb.y);
        __half2 h3 = __floats2half2_rn(rb.z, rb.w);
        uint4 v;
        std::memcpy(&v.x, &h0, 4);
        std::memcpy(&v.y, &h1, 4);
        std::memcpy(&v.z, &h2, 4);
        std::memcpy(&v.w, &h3, 4);
        st_wt_u4(m4 + tid, v);
    }
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u32(my_flag, step);
        while (ld_acquire_sys_u32(peer_flag) < step) {}
        *d_step = step;
    }
    __syncthreads();
    if (tid < n8) {
        uint4 v = ld_cv_u4(p4 + tid);
        __half2 h0, h1, h2, h3;
        std::memcpy(&h0, &v.x, 4);
        std::memcpy(&h1, &v.y, 4);
        std::memcpy(&h2, &v.z, 4);
        std::memcpy(&h3, &v.w, 4);
        float2 f0 = __half22float2(h0);
        float2 f1 = __half22float2(h1);
        float2 f2 = __half22float2(h2);
        float2 f3 = __half22float2(h3);
        const float4 ua = make_float4(ra.x + f0.x, ra.y + f0.y, ra.z + f1.x, ra.w + f1.y);
        const float4 ub = make_float4(rb.x + f2.x, rb.y + f2.y, rb.z + f3.x, rb.w + f3.y);

        const int n4 = n_elems >> 2;
        float4 * s0_p = reinterpret_cast<float4 *>(streams + 0 * n_elems);
        float4 * s1_p = reinterpret_cast<float4 *>(streams + 1 * n_elems);
        float4 * s2_p = reinterpret_cast<float4 *>(streams + 2 * n_elems);
        (void)n4;
        const float m00 = s_m[0], m01 = s_m[1], m02 = s_m[2];
        const float m10 = s_m[3], m11 = s_m[4], m12 = s_m[5];
        const float m20 = s_m[6], m21 = s_m[7], m22 = s_m[8];
        const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2];

        const float4 a0 = s0_p[2*tid], a1 = s1_p[2*tid], a2 = s2_p[2*tid];
        s0_p[2*tid] = make_float4(m00*a0.x + m01*a1.x + m02*a2.x + w0*ua.x,
                                  m00*a0.y + m01*a1.y + m02*a2.y + w0*ua.y,
                                  m00*a0.z + m01*a1.z + m02*a2.z + w0*ua.z,
                                  m00*a0.w + m01*a1.w + m02*a2.w + w0*ua.w);
        s1_p[2*tid] = make_float4(m10*a0.x + m11*a1.x + m12*a2.x + w1*ua.x,
                                  m10*a0.y + m11*a1.y + m12*a2.y + w1*ua.y,
                                  m10*a0.z + m11*a1.z + m12*a2.z + w1*ua.z,
                                  m10*a0.w + m11*a1.w + m12*a2.w + w1*ua.w);
        s2_p[2*tid] = make_float4(m20*a0.x + m21*a1.x + m22*a2.x + w2*ua.x,
                                  m20*a0.y + m21*a1.y + m22*a2.y + w2*ua.y,
                                  m20*a0.z + m21*a1.z + m22*a2.z + w2*ua.z,
                                  m20*a0.w + m21*a1.w + m22*a2.w + w2*ua.w);

        const float4 b0 = s0_p[2*tid+1], b1 = s1_p[2*tid+1], b2 = s2_p[2*tid+1];
        s0_p[2*tid+1] = make_float4(m00*b0.x + m01*b1.x + m02*b2.x + w0*ub.x,
                                    m00*b0.y + m01*b1.y + m02*b2.y + w0*ub.y,
                                    m00*b0.z + m01*b1.z + m02*b2.z + w0*ub.z,
                                    m00*b0.w + m01*b1.w + m02*b2.w + w0*ub.w);
        s1_p[2*tid+1] = make_float4(m10*b0.x + m11*b1.x + m12*b2.x + w1*ub.x,
                                    m10*b0.y + m11*b1.y + m12*b2.y + w1*ub.y,
                                    m10*b0.z + m11*b1.z + m12*b2.z + w1*ub.z,
                                    m10*b0.w + m11*b1.w + m12*b2.w + w1*ub.w);
        s2_p[2*tid+1] = make_float4(m20*b0.x + m21*b1.x + m22*b2.x + w2*ub.x,
                                    m20*b0.y + m21*b1.y + m22*b2.y + w2*ub.y,
                                    m20*b0.z + m21*b1.z + m22*b2.z + w2*ub.z,
                                    m20*b0.w + m21*b1.w + m22*b2.w + w2*ub.w);
    }
}

__global__ void __launch_bounds__(1024, 1)
tp_nvlink_allreduce_fp32_kernel(float * __restrict__ local_buf,
                                float * __restrict__ my_map_base,
                                const float * __restrict__ peer_map_base,
                                volatile uint32_t * __restrict__ my_flag,
                                volatile uint32_t * __restrict__ peer_flag,
                                uint32_t * __restrict__ d_step,
                                int n_elems) {
    __shared__ uint32_t s_step;
    const int tid = threadIdx.x;
    if (tid == 0) s_step = *d_step + 1u;
    __syncthreads();
    const uint32_t step = s_step;
    const size_t slot_off = (size_t)(step & (TpNvlinkState::kRingSlots - 1u)) * TpNvlinkState::kSlotFloats;
    float4 * m4 = reinterpret_cast<float4 *>(my_map_base + slot_off);
    const float4 * p4 = reinterpret_cast<const float4 *>(peer_map_base + slot_off);
    float4 * l4 = reinterpret_cast<float4 *>(local_buf);
    const int n4 = n_elems >> 2;

    float4 ra;
    if (tid < n4) {
        ra = l4[tid];
        uint4 u;
        std::memcpy(&u, &ra, 16);
        st_wt_u4(reinterpret_cast<uint4 *>(m4) + tid, u);
    }
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u32(my_flag, step);
        while (ld_acquire_sys_u32(peer_flag) < step) {}
        *d_step = step;
    }
    __syncthreads();
    if (tid < n4) {
        uint4 u = ld_cv_u4(reinterpret_cast<const uint4 *>(p4) + tid);
        float4 rb;
        std::memcpy(&rb, &u, 16);
        l4[tid] = make_float4(ra.x + rb.x, ra.y + rb.y, ra.z + rb.z, ra.w + rb.w);
    }
}

__global__ void tp_nvlink_argmax_merge_kernel(
        const float * __restrict__ local_val,
        const int32_t * __restrict__ local_idx,
        uint2 * __restrict__ my_slot,
        const uint2 * __restrict__ peer_slot,
        volatile uint32_t * __restrict__ my_flag,
        volatile uint32_t * __restrict__ peer_flag,
        uint32_t * __restrict__ d_step,
        int32_t * __restrict__ out_tok,
        int rank) {
    if (threadIdx.x != 0) return;
    const uint32_t step = *d_step + 1u;
    const float lv = *local_val;
    const int32_t li = *local_idx;
    my_slot->x = __float_as_uint(lv);
    my_slot->y = (uint32_t)li;
    st_release_sys_u32(my_flag, step);
    while (ld_acquire_sys_u32(peer_flag) < step) {}
    *d_step = step;
    float pv = __uint_as_float(peer_slot->x);
    int32_t pi = (int32_t)peer_slot->y;
    *out_tok = (pv > lv || (pv == lv && pi < li)) ? pi : li;
}

__global__ void tp_nvlink_barrier_kernel(
        volatile uint32_t * __restrict__ my_flag,
        volatile uint32_t * __restrict__ peer_flag,
        uint32_t * __restrict__ d_step) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const uint32_t step = *d_step + 1u;
        st_release_sys_u32(my_flag, step);
        while (ld_acquire_sys_u32(peer_flag) < step) {}
        *d_step = step;
    }
}

__global__ void mqa_q_exchange_kernel(
        const float * __restrict__ my_q,     // [8 * 256]
        float * __restrict__ my_q_all,       // [16 * 256]
        float * __restrict__ peer_q_all,     // [16 * 256]
        volatile uint32_t * __restrict__ my_flag,
        volatile uint32_t * __restrict__ peer_flag,
        uint32_t * __restrict__ d_step,
        int rank) {
    const int tid = threadIdx.x; // 256 threads
    const int off = rank * 2048;
    const float4 * src4 = reinterpret_cast<const float4 *>(my_q);
    float4 * dst_m4 = reinterpret_cast<float4 *>(my_q_all + off);
    float4 * dst_p4 = reinterpret_cast<float4 *>(peer_q_all + off);
    for (int i = tid; i < 512; i += 256) {
        float4 v = src4[i];
        dst_m4[i] = v;
        dst_p4[i] = v;
    }
    __syncthreads();
    if (tid == 0) {
        const uint32_t step = *d_step + 1u;
        st_release_sys_u32(my_flag, step);
        while (ld_acquire_sys_u32(peer_flag) < step) {}
        *d_step = step;
    }
}
#endif // __CUDACC__
