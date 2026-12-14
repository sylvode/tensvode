//! Header-free SM70–SM120 CUDA C++ kernels for full GPU-resident Qwen4 MoE inference
//! (`Swift-Qwen4-35B-A3B` / `qwen4exp`: Hyper-Connections, Layer-1 PLE dilated conv,
//! Gated DeltaNet recurrent attention, Partial-RoPE Full GQA with FP16 KV cache,
//! 128-expert Top-8 MoE + Shared Expert, and 2-Stage GPU Argmax).

/// Complete header-free CUDA C++ source for `CudaResidentQwen4Session` (SM70 V100..SM120 Blackwell).
pub const CUDA_QWEN4_RESIDENT_SOURCE: &str = r#"
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;

__constant__ int8_t Q4C_KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

__device__ __forceinline__ float q4c_f16_to_f32(uint16_t h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ uint16_t q4c_f32_to_f16(float f) {
    uint16_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float q4c_read_f16_le(const uint8_t* p) {
    uint16_t h = (uint16_t)p[0] | ((uint16_t)p[1] << 8u);
    return q4c_f16_to_f32(h);
}

__device__ __forceinline__ uint32_t q4c_read_u32_le(const uint8_t* p) {
    return (uint32_t)p[0]
        | ((uint32_t)p[1] << 8u)
        | ((uint32_t)p[2] << 16u)
        | ((uint32_t)p[3] << 24u);
}

__device__ __forceinline__ float q4c_bf16_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16u);
}

__device__ __forceinline__ float q4c_warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float q4c_warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ uint32_t q4c_warp_min_u32(uint32_t v) {
    uint32_t o;
    o = __shfl_xor_sync(0xFFFFFFFFu, v, 16); if (o < v) v = o;
    o = __shfl_xor_sync(0xFFFFFFFFu, v, 8);  if (o < v) v = o;
    o = __shfl_xor_sync(0xFFFFFFFFu, v, 4);  if (o < v) v = o;
    o = __shfl_xor_sync(0xFFFFFFFFu, v, 2);  if (o < v) v = o;
    o = __shfl_xor_sync(0xFFFFFFFFu, v, 1);  if (o < v) v = o;
    return v;
}

__device__ __forceinline__ float q4c_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float q4c_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ void q4c_get_scale_min_k4(
    uint32_t j, const uint8_t* q, uint8_t* d, uint8_t* m)
{
    if (j < 4u) {
        *d = q[j] & 63u;
        *m = q[j + 4u] & 63u;
    } else {
        *d = (q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6u) << 4u);
        *m = (q[j + 4u] >> 4u)   | ((q[j]      >> 6u) << 4u);
    }
}

// --- Unified GGML Row Dot-Product Primitives (32-lane warp cooperative, SM70..SM120) ---

__device__ __forceinline__ float q4c_dot_f32(
    const float* __restrict__ X, const uint8_t* __restrict__ row_ptr, uint32_t in_dim, uint32_t lane)
{
    const float* wf = reinterpret_cast<const float*>(row_ptr);
    float acc = 0.0f;
    for (uint32_t i = lane; i < in_dim; i += 32u) acc = fmaf(wf[i], X[i], acc);
    return q4c_warp_sum(acc);
}

__device__ __forceinline__ float q4c_dot_f16(
    const float* __restrict__ X, const uint8_t* __restrict__ row_ptr, uint32_t in_dim, uint32_t lane)
{
    const uint16_t* wh = reinterpret_cast<const uint16_t*>(row_ptr);
    float acc = 0.0f;
    for (uint32_t i = lane; i < in_dim; i += 32u) acc = fmaf(q4c_f16_to_f32(wh[i]), X[i], acc);
    return q4c_warp_sum(acc);
}

__device__ __forceinline__ float q4c_dot_bf16(
    const float* __restrict__ X, const uint8_t* __restrict__ row_ptr, uint32_t in_dim, uint32_t lane)
{
    const uint16_t* wb = reinterpret_cast<const uint16_t*>(row_ptr);
    float acc = 0.0f;
    for (uint32_t i = lane; i < in_dim; i += 32u) acc = fmaf(q4c_bf16_to_f32(wb[i]), X[i], acc);
    return q4c_warp_sum(acc);
}

__device__ __forceinline__ float q4c_dot_q8_0(
    const float* __restrict__ X, const uint8_t* __restrict__ row_ptr,
    uint32_t blocks, uint32_t in_dim, uint32_t lane)
{
    uint32_t blk_in_warp = lane >> 2u;
    uint32_t sub = lane & 3u;
    uint32_t q_off = 2u + (sub << 3u);
    uint32_t x_off = sub << 3u;
    float acc = 0.0f;
    if (in_dim == blocks * 32u) {
        for (uint32_t b = blk_in_warp; b < blocks; b += 8u) {
            const uint8_t* blk = row_ptr + (uint64_t)b * 34ULL;
            float d = q4c_read_f16_le(blk);
            const float4* xp = reinterpret_cast<const float4*>(X + (b * 32u + x_off));
            float4 x0 = xp[0], x1 = xp[1];
            const int8_t* qp = reinterpret_cast<const int8_t*>(blk + q_off);
            float s = (float)qp[0]*x0.x + (float)qp[1]*x0.y + (float)qp[2]*x0.z + (float)qp[3]*x0.w
                    + (float)qp[4]*x1.x + (float)qp[5]*x1.y + (float)qp[6]*x1.z + (float)qp[7]*x1.w;
            acc = fmaf(d, s, acc);
        }
    } else {
        for (uint32_t b = blk_in_warp; b < blocks; b += 8u) {
            const uint8_t* blk = row_ptr + (uint64_t)b * 34ULL;
            float d = q4c_read_f16_le(blk);
            const int8_t* qp = reinterpret_cast<const int8_t*>(blk + q_off);
            uint32_t kb = b * 32u + x_off;
            float s = 0.0f;
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (kb + j < in_dim) s = fmaf((float)qp[j], X[kb + j], s);
            }
            acc = fmaf(d, s, acc);
        }
    }
    return q4c_warp_sum(acc);
}

__device__ __forceinline__ float q4c_dot_q4_k(
    const float* __restrict__ X, const uint8_t* __restrict__ row_ptr,
    uint32_t blocks, uint32_t in_dim, uint32_t lane)
{
    float acc = 0.0f;
    if ((in_dim & 255u) == 0u) {
        uint32_t chunk = lane >> 3u;
        uint32_t sub = lane & 7u;
        uint32_t sub_off = sub * 4u;
        for (uint32_t b = 0u; b < blocks; ++b) {
            const uint8_t* blk = row_ptr + (uint64_t)b * 144ULL;
            float d = q4c_read_f16_le(blk);
            float dmin = q4c_read_f16_le(blk + 2u);
            uint8_t sc0, m0, sc1, m1;
            q4c_get_scale_min_k4(chunk * 2u, blk + 4u, &sc0, &m0);
            q4c_get_scale_min_k4(chunk * 2u + 1u, blk + 4u, &sc1, &m1);
            float d1 = d * (float)sc0, min1 = dmin * (float)m0;
            float d2 = d * (float)sc1, min2 = dmin * (float)m1;
            const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(blk + 16u);
            uint32_t q4 = qs32[lane];
            uint32_t idx_lo = b * 256u + chunk * 64u + sub_off;
            float4 xl = *reinterpret_cast<const float4*>(X + idx_lo);
            float4 xh = *reinterpret_cast<const float4*>(X + idx_lo + 32u);
            float slo = fmaf((float)((q4 >> 0u) & 0x0Fu), xl.x,
                        fmaf((float)((q4 >> 8u) & 0x0Fu), xl.y,
                        fmaf((float)((q4 >> 16u) & 0x0Fu), xl.z,
                             (float)((q4 >> 24u) & 0x0Fu) * xl.w)));
            float shi = fmaf((float)((q4 >> 4u) & 0x0Fu), xh.x,
                        fmaf((float)((q4 >> 12u) & 0x0Fu), xh.y,
                        fmaf((float)((q4 >> 20u) & 0x0Fu), xh.z,
                             (float)((q4 >> 28u) & 0x0Fu) * xh.w)));
            float sum_xl = (xl.x + xl.y) + (xl.z + xl.w);
            float sum_xh = (xh.x + xh.y) + (xh.z + xh.w);
            acc = fmaf(d1, slo, fmaf(-min1, sum_xl, acc));
            acc = fmaf(d2, shi, fmaf(-min2, sum_xh, acc));
        }
    } else {
        for (uint32_t b = 0u; b < blocks; ++b) {
            const uint8_t* blk = row_ptr + (uint64_t)b * 144ULL;
            float d = q4c_read_f16_le(blk);
            float dmin = q4c_read_f16_le(blk + 2u);
            const uint8_t* qs = blk + 16u;
            uint32_t kb = b * 256u;
            for (uint32_t c = 0u; c < 4u; ++c) {
                uint8_t sc0, m0, sc1, m1;
                q4c_get_scale_min_k4(c * 2u, blk + 4u, &sc0, &m0);
                q4c_get_scale_min_k4(c * 2u + 1u, blk + 4u, &sc1, &m1);
                uint8_t q = qs[c * 32u + lane];
                uint32_t il = kb + c * 64u + lane;
                uint32_t ih = il + 32u;
                if (il < in_dim) acc = fmaf(fmaf(d * (float)sc0, (float)(q & 0x0Fu), -(dmin * (float)m0)), X[il], acc);
                if (ih < in_dim) acc = fmaf(fmaf(d * (float)sc1, (float)(q >> 4u), -(dmin * (float)m1)), X[ih], acc);
            }
        }
    }
    return q4c_warp_sum(acc);
}

__device__ __forceinline__ float q4c_dot_q5_k(
    const float* __restrict__ X, const uint8_t* __restrict__ row_ptr,
    uint32_t blocks, uint32_t in_dim, uint32_t lane)
{
    float acc = 0.0f;
    if ((in_dim & 255u) == 0u) {
        uint32_t chunk = lane >> 3u;
        uint32_t sub = lane & 7u;
        uint32_t sub_off = sub * 4u;
        uint32_t sh_lo = chunk * 2u;
        uint32_t sh_hi = sh_lo + 1u;
        for (uint32_t b = 0u; b < blocks; ++b) {
            const uint8_t* blk = row_ptr + (uint64_t)b * 176ULL;
            float d = q4c_read_f16_le(blk);
            float dmin = q4c_read_f16_le(blk + 2u);
            uint8_t sc0, m0, sc1, m1;
            q4c_get_scale_min_k4(sh_lo, blk + 4u, &sc0, &m0);
            q4c_get_scale_min_k4(sh_hi, blk + 4u, &sc1, &m1);
            float d1 = d * (float)sc0, min1 = dmin * (float)m0;
            float d2 = d * (float)sc1, min2 = dmin * (float)m1;
            const uint32_t* qh32 = reinterpret_cast<const uint32_t*>(blk + 16u);
            const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(blk + 48u);
            uint32_t qh4 = qh32[sub];
            uint32_t q4 = qs32[lane];
            uint32_t idx_lo = b * 256u + chunk * 64u + sub_off;
            float4 xl = *reinterpret_cast<const float4*>(X + idx_lo);
            float4 xh = *reinterpret_cast<const float4*>(X + idx_lo + 32u);
            float slo = fmaf((float)(((q4 >> 0u) & 0x0Fu) | (((qh4 >> (sh_lo + 0u)) & 1u) << 4u)), xl.x,
                        fmaf((float)(((q4 >> 8u) & 0x0Fu) | (((qh4 >> (sh_lo + 8u)) & 1u) << 4u)), xl.y,
                        fmaf((float)(((q4 >> 16u) & 0x0Fu) | (((qh4 >> (sh_lo + 16u)) & 1u) << 4u)), xl.z,
                             (float)(((q4 >> 24u) & 0x0Fu) | (((qh4 >> (sh_lo + 24u)) & 1u) << 4u)) * xl.w)));
            float shi = fmaf((float)(((q4 >> 4u) & 0x0Fu) | (((qh4 >> (sh_hi + 0u)) & 1u) << 4u)), xh.x,
                        fmaf((float)(((q4 >> 12u) & 0x0Fu) | (((qh4 >> (sh_hi + 8u)) & 1u) << 4u)), xh.y,
                        fmaf((float)(((q4 >> 20u) & 0x0Fu) | (((qh4 >> (sh_hi + 16u)) & 1u) << 4u)), xh.z,
                             (float)(((q4 >> 28u) & 0x0Fu) | (((qh4 >> (sh_hi + 24u)) & 1u) << 4u)) * xh.w)));
            float sum_xl = (xl.x + xl.y) + (xl.z + xl.w);
            float sum_xh = (xh.x + xh.y) + (xh.z + xh.w);
            acc = fmaf(d1, slo, fmaf(-min1, sum_xl, acc));
            acc = fmaf(d2, shi, fmaf(-min2, sum_xh, acc));
        }
    } else {
        for (uint32_t b = 0u; b < blocks; ++b) {
            const uint8_t* blk = row_ptr + (uint64_t)b * 176ULL;
            float d = q4c_read_f16_le(blk);
            float dmin = q4c_read_f16_le(blk + 2u);
            uint8_t qh_b = blk[16u + lane];
            const uint8_t* qs = blk + 48u;
            uint32_t kb = b * 256u;
            for (uint32_t c = 0u; c < 4u; ++c) {
                uint8_t sc0, m0, sc1, m1;
                q4c_get_scale_min_k4(c * 2u, blk + 4u, &sc0, &m0);
                q4c_get_scale_min_k4(c * 2u + 1u, blk + 4u, &sc1, &m1);
                uint8_t q = qs[c * 32u + lane];
                uint32_t u1 = 1u << (c * 2u), u2 = u1 << 1u;
                float ql = (float)((q & 0x0Fu) + (((qh_b & u1) != 0u) ? 16u : 0u));
                float qh = (float)((q >> 4u)   + (((qh_b & u2) != 0u) ? 16u : 0u));
                uint32_t il = kb + c * 64u + lane;
                uint32_t ih = il + 32u;
                if (il < in_dim) acc = fmaf(fmaf(d * (float)sc0, ql, -(dmin * (float)m0)), X[il], acc);
                if (ih < in_dim) acc = fmaf(fmaf(d * (float)sc1, qh, -(dmin * (float)m1)), X[ih], acc);
            }
        }
    }
    return q4c_warp_sum(acc);
}

__device__ __forceinline__ float q4c_dot_q6_k(
    const float* __restrict__ X, const uint8_t* __restrict__ row_ptr,
    uint32_t blocks, uint32_t in_dim, uint32_t lane)
{
    uint32_t is = lane >> 4u;
    float acc = 0.0f;
    for (uint32_t b = 0u; b < blocks; ++b) {
        const uint8_t* blk = row_ptr + (uint64_t)b * 210ULL;
        const uint8_t* ql_all = blk;
        const uint8_t* qh_all = blk + 128u;
        const uint8_t* sc_all = blk + 192u;
        float d = q4c_read_f16_le(blk + 208u);
        uint32_t kb = b * 256u;
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint8_t* ql = ql_all + h * 64u;
            const uint8_t* qh = qh_all + h * 32u;
            const uint8_t* sc = sc_all + h * 8u;
            uint32_t hb = kb + h * 128u;
            uint8_t qll = ql[lane], qlh = ql[lane + 32u], qhb = qh[lane];
            int q1 = (int)((qll & 0x0Fu) | (((qhb >> 0u) & 3u) << 4u)) - 32;
            int q2 = (int)((qlh & 0x0Fu) | (((qhb >> 2u) & 3u) << 4u)) - 32;
            int q3 = (int)((qll >> 4u)   | (((qhb >> 4u) & 3u) << 4u)) - 32;
            int q4 = (int)((qlh >> 4u)   | (((qhb >> 6u) & 3u) << 4u)) - 32;
            float s0 = (float)((int8_t)sc[is + 0u]);
            float s2 = (float)((int8_t)sc[is + 2u]);
            float s4 = (float)((int8_t)sc[is + 4u]);
            float s6 = (float)((int8_t)sc[is + 6u]);
            uint32_t i0 = hb + lane;
            float sub = 0.0f;
            if (i0 < in_dim)       sub = fmaf(s0 * (float)q1, X[i0], sub);
            if (i0 + 32u < in_dim) sub = fmaf(s2 * (float)q2, X[i0 + 32u], sub);
            if (i0 + 64u < in_dim) sub = fmaf(s4 * (float)q3, X[i0 + 64u], sub);
            if (i0 + 96u < in_dim) sub = fmaf(s6 * (float)q4, X[i0 + 96u], sub);
            acc = fmaf(d, sub, acc);
        }
    }
    return q4c_warp_sum(acc);
}

__device__ __forceinline__ float q4c_dot_iq4_xs(
    const float* __restrict__ X, const uint8_t* __restrict__ row_ptr,
    uint32_t blocks, uint32_t in_dim, uint32_t lane)
{
    uint32_t half_lane = lane & 15u;
    uint32_t sub_off = lane >> 4u;
    float acc = 0.0f;
    for (uint32_t b = 0u; b < blocks; ++b) {
        const uint8_t* blk = row_ptr + (uint64_t)b * 136ULL;
        float d = q4c_read_f16_le(blk);
        uint32_t scales_h = (uint32_t)blk[2u] | ((uint32_t)blk[3u] << 8u);
        const uint8_t* scales_l = blk + 4u;
        const uint8_t* qs = blk + 8u;
        uint32_t kb = b * 256u;
        for (uint32_t pair = 0u; pair < 4u; ++pair) {
            uint32_t ib = pair * 2u + sub_off;
            uint32_t ls_lo = ((uint32_t)scales_l[pair] >> (4u * sub_off)) & 0x0Fu;
            uint32_t ls_hi = ((scales_h >> (2u * ib)) & 0x03u) << 4u;
            float dl = d * (float)((int)(ls_lo | ls_hi) - 32);
            uint8_t q = qs[ib * 16u + half_lane];
            uint32_t il = kb + ib * 32u + half_lane;
            uint32_t ih = il + 16u;
            if (il < in_dim) acc = fmaf(dl * (float)Q4C_KVALUES_IQ4NL[q & 0x0Fu], X[il], acc);
            if (ih < in_dim) acc = fmaf(dl * (float)Q4C_KVALUES_IQ4NL[q >> 4u], X[ih], acc);
        }
    }
    return q4c_warp_sum(acc);
}

__device__ __forceinline__ float q4c_dot_q3_k(
    const float* __restrict__ X, const uint8_t* __restrict__ row_ptr,
    uint32_t blocks, uint32_t in_dim, uint32_t lane)
{
    const uint32_t kmask1 = 0x03030303u;
    const uint32_t kmask2 = 0x0F0F0F0Fu;
    uint32_t sub = lane >> 4u;
    float acc = 0.0f;
    for (uint32_t b = 0u; b < blocks; ++b) {
        const uint8_t* blk = row_ptr + (uint64_t)b * 110ULL;
        uint8_t hm_byte = blk[lane];
        const uint8_t* qs = blk + 32u;
        const uint8_t* sc_raw = blk + 96u;
        float d_all = q4c_read_f16_le(blk + 108u);
        uint32_t a0 = q4c_read_u32_le(sc_raw);
        uint32_t a1 = q4c_read_u32_le(sc_raw + 4u);
        uint32_t tmp = q4c_read_u32_le(sc_raw + 8u);
        uint32_t aux[4];
        aux[0] = (a0 & kmask2) | ((tmp & kmask1) << 4u);
        aux[1] = (a1 & kmask2) | (((tmp >> 2u) & kmask1) << 4u);
        aux[2] = ((a0 >> 4u) & kmask2) | (((tmp >> 4u) & kmask1) << 4u);
        aux[3] = ((a1 >> 4u) & kmask2) | (((tmp >> 6u) & kmask1) << 4u);
        uint32_t kb = b * 256u;
        for (uint32_t h = 0u; h < 2u; ++h) {
            uint8_t qb = qs[h * 32u + lane];
            uint32_t hb = kb + h * 128u;
            for (uint32_t j = 0u; j < 4u; ++j) {
                uint32_t is = h * 8u + j * 2u + sub;
                uint32_t sc_u = (aux[is >> 2u] >> ((is & 3u) * 8u)) & 0xFFu;
                float dl = d_all * (float)((int)sc_u - 32);
                uint32_t m = 1u << (h * 4u + j);
                int qv = (int)(((uint32_t)qb >> (j * 2u)) & 0x03u) - (((hm_byte & m) != 0u) ? 0 : 4);
                uint32_t idx = hb + j * 32u + lane;
                if (idx < in_dim) acc = fmaf(dl * (float)qv, X[idx], acc);
            }
        }
    }
    return q4c_warp_sum(acc);
}

__device__ __forceinline__ float q4c_dot_q2_k(
    const float* __restrict__ X, const uint8_t* __restrict__ row_ptr,
    uint32_t blocks, uint32_t in_dim, uint32_t lane)
{
    uint32_t sub = lane >> 4u;
    float acc = 0.0f;
    for (uint32_t b = 0u; b < blocks; ++b) {
        const uint8_t* blk = row_ptr + (uint64_t)b * 84ULL;
        const uint8_t* scales = blk;
        const uint8_t* qs = blk + 16u;
        float d = q4c_read_f16_le(blk + 80u);
        float dmin = q4c_read_f16_le(blk + 82u);
        uint32_t kb = b * 256u;
        for (uint32_t h = 0u; h < 2u; ++h) {
            uint8_t qb = qs[h * 32u + lane];
            uint32_t hb = kb + h * 128u;
            for (uint32_t j = 0u; j < 4u; ++j) {
                uint8_t sc = scales[h * 8u + j * 2u + sub];
                float dl = d * (float)(sc & 0x0Fu);
                float ml = dmin * (float)(sc >> 4u);
                uint32_t qv = ((uint32_t)qb >> (j * 2u)) & 0x03u;
                uint32_t idx = hb + j * 32u + lane;
                if (idx < in_dim) acc = fmaf(fmaf(dl, (float)qv, -ml), X[idx], acc);
            }
        }
    }
    return q4c_warp_sum(acc);
}

__device__ __forceinline__ float q4c_dispatch_dot(
    uint32_t ggml_type, const float* __restrict__ X, const uint8_t* __restrict__ row_ptr,
    uint32_t blocks, uint32_t in_dim, uint32_t lane)
{
    switch (ggml_type) {
        case 0u:  return q4c_dot_f32(X, row_ptr, in_dim, lane);
        case 1u:  return q4c_dot_f16(X, row_ptr, in_dim, lane);
        case 30u: return q4c_dot_bf16(X, row_ptr, in_dim, lane);
        case 8u:  return q4c_dot_q8_0(X, row_ptr, blocks, in_dim, lane);
        case 12u: return q4c_dot_q4_k(X, row_ptr, blocks, in_dim, lane);
        case 13u: return q4c_dot_q5_k(X, row_ptr, blocks, in_dim, lane);
        case 14u: return q4c_dot_q6_k(X, row_ptr, blocks, in_dim, lane);
        case 23u: return q4c_dot_iq4_xs(X, row_ptr, blocks, in_dim, lane);
        case 11u: return q4c_dot_q3_k(X, row_ptr, blocks, in_dim, lane);
        case 10u: return q4c_dot_q2_k(X, row_ptr, blocks, in_dim, lane);
        default:  return 0.0f;
    }
}

// --- 1. Quantized GEMV & Fused Sparse MoE Kernels ---

// Generic 4-warp-per-block quantized GEMV. Grid: (ceil(out_dim/4), 1, 1), Block: (32, 4, 1).
extern "C" __global__ void tv_q4c_gemv(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    float* __restrict__ Out,
    uint32_t ggml_type,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t blocks_per_row,
    uint32_t row_bytes)
{
    uint32_t row = blockIdx.x * 4u + threadIdx.y;
    if (row >= out_dim) return;
    float sum = q4c_dispatch_dot(
        ggml_type, X, W + (uint64_t)row * (uint64_t)row_bytes, blocks_per_row, in_dim, threadIdx.x);
    if (threadIdx.x == 0u) Out[row] = sum;
}

// Fused Top-K MoE Gate + Up + SwiGLU supporting arbitrary mixed gate/up quant types!
// Grid: (ceil(ffn_dim/2), top_k, 1), Block: (32, 2, 1).
extern "C" __global__ void tv_q4c_moe_gate_up_swiglu(
    const float* __restrict__ X,
    const uint8_t* __restrict__ GateSlab,
    const uint8_t* __restrict__ UpSlab,
    const uint32_t* __restrict__ TopIds,
    float* __restrict__ MoeHidden,
    uint32_t gate_type,
    uint32_t gate_blocks,
    uint32_t gate_row_bytes,
    uint32_t up_type,
    uint32_t up_blocks,
    uint32_t up_row_bytes,
    uint32_t in_dim,
    uint32_t ffn_dim,
    uint32_t top_k)
{
    uint32_t row = blockIdx.x * 2u + threadIdx.y;
    uint32_t slot = blockIdx.y;
    if (row >= ffn_dim || slot >= top_k) return;
    uint32_t eid = TopIds[slot];
    uint64_t g_off = ((uint64_t)eid * (uint64_t)ffn_dim + (uint64_t)row) * (uint64_t)gate_row_bytes;
    uint64_t u_off = ((uint64_t)eid * (uint64_t)ffn_dim + (uint64_t)row) * (uint64_t)up_row_bytes;
    float g = q4c_dispatch_dot(gate_type, X, GateSlab + g_off, gate_blocks, in_dim, threadIdx.x);
    float u = q4c_dispatch_dot(up_type, X, UpSlab + u_off, up_blocks, in_dim, threadIdx.x);
    if (threadIdx.x == 0u) MoeHidden[(uint64_t)slot * (uint64_t)ffn_dim + row] = q4c_silu(g) * u;
}

// Fused Top-K MoE Down weighted sum + shared expert gated add + HC combine into ResHc.
// Grid: (ceil(out_dim/4), 1, 1), Block: (32, 4, 1).
extern "C" __global__ void tv_q4c_moe_down_sum_hc(
    const float* __restrict__ MoeHidden,
    const uint8_t* __restrict__ DownSlab,
    const uint32_t* __restrict__ TopIds,
    const float* __restrict__ TopWeights,
    const float* __restrict__ ShexpOut,
    const float* __restrict__ HcInject,
    float* __restrict__ ResHc,
    uint32_t down_type,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t blocks_per_row,
    uint32_t row_bytes,
    uint32_t top_k,
    uint32_t hc_count)
{
    uint32_t row = blockIdx.x * 4u + threadIdx.y;
    if (row >= out_dim) return;
    uint64_t exp_bytes = (uint64_t)out_dim * (uint64_t)row_bytes;
    float total = 0.0f;
    for (uint32_t slot = 0u; slot < top_k; ++slot) {
        uint32_t eid = TopIds[slot];
        float w = TopWeights[slot];
        uint64_t row_off = (uint64_t)eid * exp_bytes + (uint64_t)row * (uint64_t)row_bytes;
        float d = q4c_dispatch_dot(
            down_type, MoeHidden + (uint64_t)slot * (uint64_t)in_dim,
            DownSlab + row_off, blocks_per_row, in_dim, threadIdx.x);
        if (threadIdx.x == 0u) total = fmaf(w, d, total);
    }
    if (threadIdx.x == 0u) {
        float t0 = fmaf(TopWeights[top_k], ShexpOut[row], total);
        for (uint32_t s = 0u; s < hc_count; ++s) {
            uint32_t idx = s * out_dim + row;
            ResHc[idx] = fmaf(2.0f * q4c_sigmoid(HcInject[s]), t0, ResHc[idx]);
        }
    }
}

// --- 2. Hyper-Connections & PLE Kernels ---

extern "C" __global__ void tv_q4c_broadcast_hc(
    const float* __restrict__ TokenEmbd,
    float* __restrict__ ResHc,
    uint32_t hidden_size,
    uint32_t hc_count)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= hc_count * hidden_size) return;
    ResHc[gid] = TokenEmbd[gid % hidden_size];
}

extern "C" __global__ void tv_q4c_hc_grouped_rmsnorm(
    const float* __restrict__ ResHc,
    const float* __restrict__ NormW,
    float* __restrict__ HcXn,
    uint32_t hidden_size,
    uint32_t hc_count,
    float eps)
{
    uint32_t s_idx = blockIdx.x;
    if (s_idx >= hc_count) return;
    __shared__ float sg_sq[8];
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t base = s_idx * hidden_size;
    float sq = 0.0f;
    for (uint32_t i = tid; i < hidden_size; i += 256u) {
        float v = ResHc[base + i];
        sq = fmaf(v, v, sq);
    }
    float ws = q4c_warp_sum(sq);
    if (lane == 0u) sg_sq[warp] = ws;
    __syncthreads();
    float tot = 0.0f;
    for (uint32_t g = 0u; g < 8u; ++g) tot += sg_sq[g];
    float inv_rms = rsqrtf(tot / (float)hidden_size + eps);
    for (uint32_t i = tid; i < hidden_size; i += 256u) {
        HcXn[base + i] = ResHc[base + i] * inv_rms * NormW[base + i];
    }
}

extern "C" __global__ void tv_q4c_hc_scale_silu(
    const float* __restrict__ LoInject,
    float* __restrict__ LoSilu,
    float* __restrict__ Inject,
    uint32_t n_lo,
    uint32_t n_inj,
    float inv_hc)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n_lo) {
        LoSilu[gid] = q4c_silu(LoInject[gid] * inv_hc);
    } else if (gid < n_lo + n_inj) {
        Inject[gid - n_lo] = LoInject[gid] * inv_hc;
    }
}

extern "C" __global__ void tv_q4c_hc_mix_reduce(
    const float* __restrict__ HcXn,
    const float* __restrict__ HcGate,
    float* __restrict__ Cur,
    uint32_t hidden_size,
    uint32_t hc_count,
    float inv_hc)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= hidden_size) return;
    float acc = 0.0f;
    for (uint32_t s = 0u; s < hc_count; ++s) {
        uint32_t idx = s * hidden_size + gid;
        acc = fmaf(HcXn[idx], q4c_sigmoid(HcGate[idx]), acc);
    }
    Cur[gid] = acc * inv_hc;
}

extern "C" __global__ void tv_q4c_hc_combine_add(
    float* __restrict__ ResHc,
    const float* __restrict__ BlockOut,
    const float* __restrict__ Inject,
    uint32_t hidden_size,
    uint32_t hc_count)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= hc_count * hidden_size) return;
    uint32_t s = gid / hidden_size;
    uint32_t d = gid - s * hidden_size;
    ResHc[gid] = fmaf(2.0f * q4c_sigmoid(Inject[s]), BlockOut[d], ResHc[gid]);
}

extern "C" __global__ void tv_q4c_ple_gate_and_norm(
    const float* __restrict__ ResHc,
    const float* __restrict__ PleKeyOut,
    const float* __restrict__ PleValOut,
    const float* __restrict__ NormKey,
    const float* __restrict__ NormQuery,
    const float* __restrict__ NormConv,
    float* __restrict__ PleGated,
    float* __restrict__ PleNormed,
    uint32_t hidden_size,
    uint32_t hc_count,
    float eps)
{
    uint32_t s_idx = blockIdx.x;
    if (s_idx >= hc_count) return;
    __shared__ float tg_k[256];
    __shared__ float tg_q[256];
    uint32_t tid = threadIdx.x;
    uint32_t n = hidden_size, base = s_idx * n;

    float sq_k = 0.0f, sq_q = 0.0f;
    for (uint32_t i = tid; i < n; i += 256u) {
        float kv = PleKeyOut[base + i], qv = ResHc[base + i];
        sq_k = fmaf(kv, kv, sq_k);
        sq_q = fmaf(qv, qv, sq_q);
    }
    tg_k[tid] = sq_k; tg_q[tid] = sq_q;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_k[tid] += tg_k[tid + s]; tg_q[tid] += tg_q[tid + s]; }
        __syncthreads();
    }
    float inv_k = rsqrtf(tg_k[0] / (float)n + eps);
    float inv_q = rsqrtf(tg_q[0] / (float)n + eps);
    __syncthreads();

    float dot_acc = 0.0f;
    for (uint32_t i = tid; i < n; i += 256u) {
        dot_acc = fmaf(
            PleKeyOut[base + i] * inv_k * NormKey[base + i],
            ResHc[base + i] * inv_q * NormQuery[base + i],
            dot_acc);
    }
    tg_k[tid] = dot_acc;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) tg_k[tid] += tg_k[tid + s];
        __syncthreads();
    }
    float s_val = tg_k[0] * rsqrtf((float)n);
    __syncthreads();
    float sgn = (s_val > 0.0f) ? 1.0f : ((s_val < 0.0f) ? -1.0f : 0.0f);
    float gate = q4c_sigmoid(sgn * sqrtf(fmaxf(fabsf(s_val), 1e-6f)));

    float sq_g = 0.0f;
    for (uint32_t i = tid; i < n; i += 256u) {
        float g = PleValOut[i] * gate;
        PleGated[base + i] = g;
        sq_g = fmaf(g, g, sq_g);
    }
    tg_k[tid] = sq_g;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) tg_k[tid] += tg_k[tid + s];
        __syncthreads();
    }
    float inv_g = rsqrtf(tg_k[0] / (float)n + eps);
    for (uint32_t i = tid; i < n; i += 256u) {
        PleNormed[base + i] = PleGated[base + i] * inv_g * NormConv[base + i];
    }
}

extern "C" __global__ void tv_q4c_ple_dilated_conv_add(
    float* __restrict__ ResHc,
    const float* __restrict__ PleGated,
    const float* __restrict__ PleNormed,
    const float* __restrict__ ConvW,
    float* __restrict__ ConvHist,
    uint32_t channels,
    uint32_t kernel_size,
    uint32_t dilation,
    uint32_t hist_steps,
    uint32_t step_idx)
{
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    uint32_t k_max = kernel_size - 1u, w_base = c * kernel_size;
    float acc = 0.0f;
    if (hist_steps > 0u) {
        for (uint32_t k = 0u; k < k_max; ++k) {
            uint32_t lag = (k_max - k) * dilation;
            uint32_t slot = (lag == hist_steps)
                ? (step_idx % hist_steps)
                : ((step_idx + hist_steps - (lag % hist_steps)) % hist_steps);
            acc = fmaf(ConvW[w_base + k], ConvHist[slot * channels + c], acc);
        }
    }
    float x_cur = PleNormed[c];
    acc = fmaf(ConvW[w_base + k_max], x_cur, acc);
    if (hist_steps > 0u) ConvHist[(step_idx % hist_steps) * channels + c] = x_cur;
    ResHc[c] += PleGated[c] + q4c_silu(acc);
}

// --- 3. Gated DeltaNet Kernels ---

extern "C" __global__ void tv_q4c_deltanet_conv1d_silu(
    const float* __restrict__ QkvIn,
    const float* __restrict__ ConvW,
    float* __restrict__ ConvHist,
    float* __restrict__ QkvConvOut,
    uint32_t channels,
    uint32_t kernel_size,
    uint32_t hist_steps,
    uint32_t step_idx)
{
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    uint32_t k_max = kernel_size - 1u, w_base = c * kernel_size;
    float acc = 0.0f;
    if (hist_steps > 0u) {
        for (uint32_t k = 0u; k < k_max; ++k) {
            uint32_t lag = k_max - k;
            uint32_t slot = (lag == hist_steps)
                ? (step_idx % hist_steps)
                : ((step_idx + hist_steps - (lag % hist_steps)) % hist_steps);
            acc = fmaf(ConvW[w_base + k], ConvHist[slot * channels + c], acc);
        }
    }
    float x_cur = QkvIn[c];
    acc = fmaf(ConvW[w_base + k_max], x_cur, acc);
    if (hist_steps > 0u) ConvHist[(step_idx % hist_steps) * channels + c] = x_cur;
    QkvConvOut[c] = q4c_silu(acc);
}

extern "C" __global__ void tv_q4c_deltanet_fused_step(
    const float* __restrict__ QkvConv,
    const float* __restrict__ QkvZ,
    const float* __restrict__ Ba,
    const float* __restrict__ SsmA,
    const float* __restrict__ DtBias,
    const float* __restrict__ SsmNorm,
    float* __restrict__ State,
    float* __restrict__ DnOut,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t k_dim,
    uint32_t v_dim,
    uint32_t conv_channels,
    float eps)
{
    uint32_t vh = blockIdx.x;
    if (vh >= num_v_heads) return;
    uint32_t tid = threadIdx.x;
    uint32_t tg_size = blockDim.x;
    uint32_t kh = vh % num_k_heads;
    uint32_t k_total = num_k_heads * k_dim;
    uint32_t q_base = kh * k_dim;
    uint32_t k_base = k_total + kh * k_dim;
    uint32_t v_base = 2u * k_total + vh * v_dim;
    uint32_t z_base = conv_channels + vh * v_dim;

    __shared__ float tg_q[256];
    __shared__ float tg_k[256];
    __shared__ float tg_out[256];
    __shared__ float tg_red0[256];
    __shared__ float tg_red1[256];

    float sq_q = 0.0f, sq_k = 0.0f;
    for (uint32_t i = tid; i < k_dim; i += tg_size) {
        float qv = QkvConv[q_base + i];
        float kv = QkvConv[k_base + i];
        tg_q[i] = qv; tg_k[i] = kv;
        sq_q = fmaf(qv, qv, sq_q);
        sq_k = fmaf(kv, kv, sq_k);
    }
    tg_red0[tid] = sq_q; tg_red1[tid] = sq_k;
    __syncthreads();
    for (uint32_t s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_red0[tid] += tg_red0[tid + s]; tg_red1[tid] += tg_red1[tid + s]; }
        __syncthreads();
    }
    float inv_q = rsqrtf(tg_red0[0] + eps) * rsqrtf((float)k_dim);
    float inv_k = rsqrtf(tg_red1[0] + eps);
    for (uint32_t i = tid; i < k_dim; i += tg_size) { tg_q[i] *= inv_q; tg_k[i] *= inv_k; }
    __syncthreads();

    float beta = q4c_sigmoid(Ba[vh]);
    float a_in = Ba[num_v_heads + vh] + DtBias[vh];
    float sp = (a_in > 20.0f) ? a_in : logf(1.0f + expf(a_in));
    float decay = expf(sp * SsmA[vh]);

    uint64_t s_base = (uint64_t)vh * (uint64_t)k_dim * (uint64_t)v_dim;
    float sq_out = 0.0f;
    if (k_dim == 128u && v_dim == 128u && tg_size == 256u) {
        uint32_t half_k = tid >> 7u;
        uint32_t j = tid & 127u;
        uint32_t i_start = half_k * 64u;
        uint64_t col_base = s_base + (uint64_t)i_start * 128ULL + (uint64_t)j;
        float s_local[64];
        float pred_part = 0.0f;
        for (uint32_t ii = 0u; ii < 64u; ++ii) {
            float s_dec = State[col_base + (uint64_t)ii * 128ULL] * decay;
            s_local[ii] = s_dec;
            pred_part = fmaf(s_dec, tg_k[i_start + ii], pred_part);
        }
        tg_red1[tid] = pred_part;
        __syncthreads();
        float pred = tg_red1[j] + tg_red1[j + 128u];
        float delta = beta * (QkvConv[v_base + j] - pred);
        float out_part = 0.0f;
        for (uint32_t ii = 0u; ii < 64u; ++ii) {
            float s_new = fmaf(tg_k[i_start + ii], delta, s_local[ii]);
            State[col_base + (uint64_t)ii * 128ULL] = s_new;
            out_part = fmaf(s_new, tg_q[i_start + ii], out_part);
        }
        tg_out[tid] = out_part;
        __syncthreads();
        if (half_k == 0u) {
            float out_val = tg_out[j] + tg_out[j + 128u];
            tg_out[j] = out_val;
            sq_out = out_val * out_val;
        }
    } else {
        for (uint32_t j = tid; j < v_dim; j += tg_size) {
            float pred = 0.0f;
            for (uint32_t i = 0u; i < k_dim; ++i) {
                pred = fmaf(State[s_base + (uint64_t)i * (uint64_t)v_dim + j] * decay, tg_k[i], pred);
            }
            float delta = beta * (QkvConv[v_base + j] - pred);
            float out_acc = 0.0f;
            for (uint32_t i = 0u; i < k_dim; ++i) {
                uint64_t idx = s_base + (uint64_t)i * (uint64_t)v_dim + j;
                float s_new = fmaf(tg_k[i], delta, State[idx] * decay);
                State[idx] = s_new;
                out_acc = fmaf(s_new, tg_q[i], out_acc);
            }
            tg_out[j] = out_acc;
            sq_out = fmaf(out_acc, out_acc, sq_out);
        }
    }

    tg_red0[tid] = sq_out;
    __syncthreads();
    for (uint32_t s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) tg_red0[tid] += tg_red0[tid + s];
        __syncthreads();
    }
    float inv_rms = rsqrtf(tg_red0[0] / (float)v_dim + eps);
    for (uint32_t j = tid; j < v_dim; j += tg_size) {
        float g = q4c_sigmoid(QkvZ[z_base + j]);
        DnOut[vh * v_dim + j] = tg_out[j] * inv_rms * SsmNorm[j] * g;
    }
}

// --- 4. Partial-RoPE Full GQA Kernels (FP16 KV Cache) ---

extern "C" __global__ void tv_q4c_gqa_qknorm_rope_kv_store(
    const float* __restrict__ QFull,
    const float* __restrict__ KCur,
    const float* __restrict__ VCur,
    const float* __restrict__ QNorm,
    const float* __restrict__ KNorm,
    float* __restrict__ QRot,
    float* __restrict__ QGate,
    uint16_t* __restrict__ KCache,
    uint16_t* __restrict__ VCache,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t rotary_dim,
    uint32_t pos,
    uint32_t max_seq_len,
    uint32_t fused_q_gate,
    float eps,
    float rope_theta)
{
    __shared__ float tg_vec[256];
    __shared__ float tg_red[256];
    uint32_t bid = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t tg_size = blockDim.x;
    uint32_t hd = head_dim;

    if (bid < num_q_heads) {
        uint32_t h = bid, src_stride = (fused_q_gate != 0u) ? (2u * hd) : hd;
        float sq = 0.0f;
        if (tid < hd) {
            float v = QFull[h * src_stride + tid];
            tg_vec[tid] = v; sq = v * v;
            if (fused_q_gate != 0u) QGate[h * hd + tid] = QFull[h * src_stride + hd + tid];
        }
        tg_red[tid] = sq;
        __syncthreads();
        for (uint32_t s = tg_size >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) tg_red[tid] += tg_red[tid + s];
            __syncthreads();
        }
        float inv_rms = rsqrtf(tg_red[0] / (float)hd + eps);
        if (tid < hd) tg_vec[tid] = tg_vec[tid] * inv_rms * QNorm[tid];
        __syncthreads();
        if (tid < hd) {
            float out_val = tg_vec[tid];
            if (tid < rotary_dim) {
                uint32_t pair = tid & ~1u;
                float angle = (float)pos * powf(rope_theta, -(float)pair / (float)rotary_dim);
                float cs = cosf(angle), sn = sinf(angle);
                float x0 = tg_vec[pair], x1 = tg_vec[pair + 1u];
                out_val = ((tid & 1u) == 0u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
            }
            QRot[h * hd + tid] = out_val;
        }
    } else if (bid < num_q_heads + num_kv_heads) {
        uint32_t kvh = bid - num_q_heads;
        float sq = 0.0f;
        if (tid < hd) { float v = KCur[kvh * hd + tid]; tg_vec[tid] = v; sq = v * v; }
        tg_red[tid] = sq;
        __syncthreads();
        for (uint32_t s = tg_size >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) tg_red[tid] += tg_red[tid + s];
            __syncthreads();
        }
        float inv_rms = rsqrtf(tg_red[0] / (float)hd + eps);
        if (tid < hd) tg_vec[tid] = tg_vec[tid] * inv_rms * KNorm[tid];
        __syncthreads();
        if (tid < hd) {
            float k_val = tg_vec[tid];
            if (tid < rotary_dim) {
                uint32_t pair = tid & ~1u;
                float angle = (float)pos * powf(rope_theta, -(float)pair / (float)rotary_dim);
                float cs = cosf(angle), sn = sinf(angle);
                float x0 = tg_vec[pair], x1 = tg_vec[pair + 1u];
                k_val = ((tid & 1u) == 0u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
            }
            uint64_t kv_off = ((uint64_t)kvh * (uint64_t)max_seq_len + (uint64_t)pos) * (uint64_t)hd + tid;
            KCache[kv_off] = q4c_f32_to_f16(k_val);
            VCache[kv_off] = q4c_f32_to_f16(VCur[kvh * hd + tid]);
        }
    }
}

extern "C" __global__ void tv_q4c_gqa_decode_attn_gated(
    const float* __restrict__ QRot,
    const float* __restrict__ QGate,
    const uint16_t* __restrict__ KCache,
    const uint16_t* __restrict__ VCache,
    float* __restrict__ AttnCtx,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t pos,
    uint32_t max_seq_len,
    uint32_t fused_q_gate)
{
    uint32_t qh = blockIdx.x;
    if (qh >= num_q_heads) return;
    uint32_t tid = threadIdx.x;
    uint32_t hd = head_dim;
    uint32_t ratio = (num_q_heads / num_kv_heads > 0u) ? (num_q_heads / num_kv_heads) : 1u;
    uint32_t kvh = (qh / ratio < num_kv_heads) ? (qh / ratio) : (num_kv_heads - 1u);
    uint32_t seq_len = pos + 1u;
    float scale = rsqrtf((float)hd);

    __shared__ float tg_q[256];
    __shared__ float tg_m[4];
    __shared__ float tg_l[4];
    __shared__ float tg_o[4 * 256];
    for (uint32_t d = tid; d < hd; d += 128u) tg_q[d] = QRot[qh * hd + d];
    __syncthreads();

    uint32_t warp = tid >> 5u, lane = tid & 31u, ob = warp * 256u;
    float m_sg = -1e30f, l_sg = 0.0f;
    uint64_t kv_head_base = (uint64_t)kvh * (uint64_t)max_seq_len * (uint64_t)hd;
    uint32_t chunks = (hd + 31u) >> 5u;
    float o_sg[8];
    for (uint32_t c = 0u; c < 8u; ++c) o_sg[c] = 0.0f;

    for (uint32_t t = warp; t < seq_len; t += 4u) {
        uint64_t row_off = kv_head_base + (uint64_t)t * (uint64_t)hd;
        float dot = 0.0f;
        for (uint32_t c = 0u; c < chunks; ++c) {
            uint32_t d = lane + c * 32u;
            if (d < hd) dot = fmaf(tg_q[d], q4c_f16_to_f32(KCache[row_off + d]), dot);
        }
        float score = q4c_warp_sum(dot) * scale;
        float m_new = fmaxf(m_sg, score);
        float alpha = (l_sg > 0.0f) ? expf(m_sg - m_new) : 0.0f;
        float beta = expf(score - m_new);
        l_sg = l_sg * alpha + beta;
        for (uint32_t c = 0u; c < chunks; ++c) {
            uint32_t d = lane + c * 32u;
            if (d < hd) o_sg[c] = fmaf(beta, q4c_f16_to_f32(VCache[row_off + d]), o_sg[c] * alpha);
        }
        m_sg = m_new;
    }
    if (lane == 0u) { tg_m[warp] = m_sg; tg_l[warp] = l_sg; }
    for (uint32_t c = 0u; c < chunks; ++c) {
        uint32_t d = lane + c * 32u;
        if (d < hd) tg_o[ob + d] = o_sg[c];
    }
    __syncthreads();

    float m_global = -1e30f;
    for (uint32_t s = 0u; s < 4u; ++s) { if (tg_l[s] > 0.0f) m_global = fmaxf(m_global, tg_m[s]); }
    float denom = 0.0f, w_s[4];
    for (uint32_t s = 0u; s < 4u; ++s) {
        if (tg_l[s] > 0.0f) { w_s[s] = expf(tg_m[s] - m_global); denom += w_s[s] * tg_l[s]; }
        else { w_s[s] = 0.0f; }
    }
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (uint32_t d = tid; d < hd; d += 128u) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < 4u; ++s) acc = fmaf(w_s[s], tg_o[s * 256u + d], acc);
        float val = acc * inv_denom;
        if (fused_q_gate != 0u) val *= q4c_sigmoid(QGate[qh * hd + d]);
        AttnCtx[qh * hd + d] = val;
    }
}

// --- 5. MoE Router Softmax+TopK, SwiGLU, and 2-Stage GPU Argmax ---

extern "C" __global__ void tv_q4c_moe_router_softmax_topk(
    const float* __restrict__ RouterLogits,
    const float* __restrict__ Cur,
    const float* __restrict__ ShexpGateInp,
    uint32_t* __restrict__ TopIds,
    float* __restrict__ TopWeights,
    uint32_t hidden_size,
    uint32_t num_experts,
    uint32_t top_k)
{
    __shared__ float tg_logits[512];
    __shared__ float tg_red[256];
    __shared__ float tg_red_val[8];
    __shared__ uint32_t tg_red_idx[8];
    uint32_t tid = threadIdx.x;

    float local_max = -1e30f;
    for (uint32_t e = tid; e < num_experts; e += 256u) {
        float v = RouterLogits[e];
        tg_logits[e] = v;
        local_max = fmaxf(local_max, v);
    }
    tg_red[tid] = local_max;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) tg_red[tid] = fmaxf(tg_red[tid], tg_red[tid + s]);
        __syncthreads();
    }
    float max_val = tg_red[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (uint32_t e = tid; e < num_experts; e += 256u) {
        float ex = expf(tg_logits[e] - max_val);
        tg_logits[e] = ex;
        local_sum += ex;
    }
    tg_red[tid] = local_sum;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) tg_red[tid] += tg_red[tid + s];
        __syncthreads();
    }
    float inv_sum = (tg_red[0] > 0.0f) ? (1.0f / tg_red[0]) : 0.0f;
    __syncthreads();
    for (uint32_t e = tid; e < num_experts; e += 256u) tg_logits[e] *= inv_sum;

    float sh_dot = 0.0f;
    for (uint32_t i = tid; i < hidden_size; i += 256u) sh_dot = fmaf(ShexpGateInp[i], Cur[i], sh_dot);
    tg_red[tid] = sh_dot;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) tg_red[tid] += tg_red[tid + s];
        __syncthreads();
    }

    uint32_t k = (top_k < num_experts) ? top_k : num_experts;
    uint32_t warp = tid >> 5u, lane = tid & 31u;
    uint32_t sel_ids[32];
    float sel_w[32];
    float top_sum = 0.0f;
    for (uint32_t slot = 0u; slot < k; ++slot) {
        uint32_t best_e = 0u;
        float best_p = -1.0f;
        for (uint32_t e = tid; e < num_experts; e += 256u) {
            float pr = tg_logits[e];
            if (pr > best_p) { best_p = pr; best_e = e; }
        }
        float wmax = q4c_warp_max(best_p);
        uint32_t we = q4c_warp_min_u32((best_p == wmax) ? best_e : 0xFFFFFFFFu);
        if (lane == 0u) { tg_red_val[warp] = wmax; tg_red_idx[warp] = we; }
        __syncthreads();
        if (tid == 0u) {
            float gv = -2.0f; uint32_t ge = 0xFFFFFFFFu;
            for (uint32_t g = 0u; g < 8u; ++g) {
                if (tg_red_val[g] > gv || (tg_red_val[g] == gv && tg_red_idx[g] < ge)) {
                    gv = tg_red_val[g]; ge = tg_red_idx[g];
                }
            }
            sel_ids[slot] = ge;
            sel_w[slot] = fmaxf(gv, 0.0f);
            top_sum += sel_w[slot];
            tg_logits[ge] = -2.0f;
        }
        __syncthreads();
    }
    if (tid == 0u) {
        float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : (1.0f / (float)((k > 0u) ? k : 1u));
        for (uint32_t slot = 0u; slot < k; ++slot) {
            TopIds[slot] = sel_ids[slot];
            TopWeights[slot] = sel_w[slot] * inv_top;
        }
        TopWeights[top_k] = q4c_sigmoid(tg_red[0]);
    }
}

extern "C" __global__ void tv_q4c_swiglu_mul(
    const float* __restrict__ Gate,
    const float* __restrict__ Up,
    float* __restrict__ Out,
    uint32_t count)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < count) Out[gid] = q4c_silu(Gate[gid]) * Up[gid];
}

extern "C" __global__ void tv_q4c_argmax_stage1(
    const float* __restrict__ Logits,
    float* __restrict__ Stage1Vals,
    uint32_t* __restrict__ Stage1Idxs,
    uint32_t count)
{
    __shared__ float tg_v[256];
    __shared__ uint32_t tg_i[256];
    uint32_t tid = threadIdx.x;
    uint32_t gid = blockIdx.x * 256u + tid;
    uint32_t stride = 256u * 256u;
    float bv = -1e30f;
    uint32_t bi = 0u;
    for (uint32_t i = gid; i < count; i += stride) {
        float v = Logits[i];
        if (isfinite(v) && (v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
    }
    tg_v[tid] = bv; tg_i[tid] = bi;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float ov = tg_v[tid + s], cv = tg_v[tid];
            uint32_t oi = tg_i[tid + s], ci = tg_i[tid];
            if (ov > cv || (ov == cv && oi < ci)) { tg_v[tid] = ov; tg_i[tid] = oi; }
        }
        __syncthreads();
    }
    if (tid == 0u) { Stage1Vals[blockIdx.x] = tg_v[0]; Stage1Idxs[blockIdx.x] = tg_i[0]; }
}

extern "C" __global__ void tv_q4c_argmax_stage2(
    const float* __restrict__ Stage1Vals,
    const uint32_t* __restrict__ Stage1Idxs,
    uint32_t* __restrict__ ArgmaxOut)
{
    __shared__ float tg_v[256];
    __shared__ uint32_t tg_i[256];
    uint32_t tid = threadIdx.x;
    tg_v[tid] = Stage1Vals[tid];
    tg_i[tid] = Stage1Idxs[tid];
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float ov = tg_v[tid + s], cv = tg_v[tid];
            uint32_t oi = tg_i[tid + s], ci = tg_i[tid];
            if (ov > cv || (ov == cv && oi < ci)) { tg_v[tid] = ov; tg_i[tid] = oi; }
        }
        __syncthreads();
    }
    if (tid == 0u) ArgmaxOut[0] = tg_i[0];
}
"#;
