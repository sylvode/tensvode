//! Header-free SM70-SM121 CUDA C++ kernels for full GPU-resident dense Qwen3.5
//! (`general.architecture == "qwen35"`: single-stream RMSNorm, Gated DeltaNet with
//! causal depthwise Conv1d + SiLU + register-resident multi-token recurrence,
//! Partial-RoPE NeoX Full GQA with FP16 KV cache + output gating + Split-KV long-context
//! decode, Dense SwiGLU FFN, batched quantized GEMM prefill, and 2-Stage GPU Argmax).

/// Complete header-free CUDA C++ source for `CudaResidentQwen35Session` (SM70..SM121 via NVRTC).
pub const CUDA_QWEN35_DENSE_SOURCE: &str = r#"
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;

__constant__ int8_t Q35C_KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

__device__ __forceinline__ float q35c_f16_to_f32(uint16_t h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ uint16_t q35c_f32_to_f16(float f) {
    uint16_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float q35c_read_f16_le(const uint8_t* p) {
    uint16_t h = (uint16_t)p[0] | ((uint16_t)p[1] << 8u);
    return q35c_f16_to_f32(h);
}

__device__ __forceinline__ uint32_t q35c_read_u32_le(const uint8_t* p) {
    return (uint32_t)p[0]
        | ((uint32_t)p[1] << 8u)
        | ((uint32_t)p[2] << 16u)
        | ((uint32_t)p[3] << 24u);
}

__device__ __forceinline__ float q35c_bf16_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16u);
}

__device__ __forceinline__ float q35c_warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float q35c_block_sum(
    float val, uint32_t tid, uint32_t tg_size, float* smem)
{
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t n_warps = (tg_size + 31u) >> 5u;
    val = q35c_warp_sum(val);
    if (lane == 0u) smem[warp] = val;
    __syncthreads();
    if (warp == 0u) {
        float wv = (lane < n_warps) ? smem[lane] : 0.0f;
        float total = q35c_warp_sum(wv);
        if (lane == 0u) smem[0] = total;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float q35c_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float q35c_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ void q35c_get_scale_min_k4(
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

// --- 1. Unified GGML Row Dot-Product Primitives (32-lane warp cooperative, SM70..SM121) ---

__device__ __forceinline__ float q35c_dot_f32(
    const float* __restrict__ X, const uint8_t* __restrict__ row_ptr, uint32_t in_dim, uint32_t lane)
{
    const float* wf = reinterpret_cast<const float*>(row_ptr);
    float acc = 0.0f;
    for (uint32_t i = lane; i < in_dim; i += 32u) acc = fmaf(wf[i], X[i], acc);
    return q35c_warp_sum(acc);
}

__device__ __forceinline__ float q35c_dot_f16(
    const float* __restrict__ X, const uint8_t* __restrict__ row_ptr, uint32_t in_dim, uint32_t lane)
{
    const uint16_t* wh = reinterpret_cast<const uint16_t*>(row_ptr);
    float acc = 0.0f;
    for (uint32_t i = lane; i < in_dim; i += 32u) acc = fmaf(q35c_f16_to_f32(wh[i]), X[i], acc);
    return q35c_warp_sum(acc);
}

__device__ __forceinline__ float q35c_dot_bf16(
    const float* __restrict__ X, const uint8_t* __restrict__ row_ptr, uint32_t in_dim, uint32_t lane)
{
    const uint16_t* wb = reinterpret_cast<const uint16_t*>(row_ptr);
    float acc = 0.0f;
    for (uint32_t i = lane; i < in_dim; i += 32u) acc = fmaf(q35c_bf16_to_f32(wb[i]), X[i], acc);
    return q35c_warp_sum(acc);
}

__device__ __forceinline__ float q35c_dot_q4_0(
    const float* __restrict__ X, const uint8_t* __restrict__ row_ptr,
    uint32_t blocks, uint32_t in_dim, uint32_t lane)
{
    float acc = 0.0f;
    uint32_t j = lane & 15u;
    uint32_t is_hi = lane >> 4u;
    for (uint32_t b = 0u; b < blocks; ++b) {
        const uint8_t* blk = row_ptr + (uint64_t)b * 18ULL;
        float d = q35c_read_f16_le(blk);
        uint8_t packed = blk[2u + j];
        int q = (is_hi == 0u) ? ((int)(packed & 0x0Fu) - 8) : ((int)(packed >> 4u) - 8);
        uint32_t k = b * 32u + lane;
        if (k < in_dim) acc = fmaf(d * (float)q, X[k], acc);
    }
    return q35c_warp_sum(acc);
}

__device__ __forceinline__ float q35c_dot_q8_0(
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
            float d = q35c_read_f16_le(blk);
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
            float d = q35c_read_f16_le(blk);
            const int8_t* qp = reinterpret_cast<const int8_t*>(blk + q_off);
            uint32_t kb = b * 32u + x_off;
            float s = 0.0f;
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (kb + j < in_dim) s = fmaf((float)qp[j], X[kb + j], s);
            }
            acc = fmaf(d, s, acc);
        }
    }
    return q35c_warp_sum(acc);
}

__device__ __forceinline__ float q35c_dot_q4_k(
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
            float d = q35c_read_f16_le(blk);
            float dmin = q35c_read_f16_le(blk + 2u);
            uint8_t sc0, m0, sc1, m1;
            q35c_get_scale_min_k4(chunk * 2u, blk + 4u, &sc0, &m0);
            q35c_get_scale_min_k4(chunk * 2u + 1u, blk + 4u, &sc1, &m1);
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
            float d = q35c_read_f16_le(blk);
            float dmin = q35c_read_f16_le(blk + 2u);
            const uint8_t* qs = blk + 16u;
            uint32_t kb = b * 256u;
            for (uint32_t c = 0u; c < 4u; ++c) {
                uint8_t sc0, m0, sc1, m1;
                q35c_get_scale_min_k4(c * 2u, blk + 4u, &sc0, &m0);
                q35c_get_scale_min_k4(c * 2u + 1u, blk + 4u, &sc1, &m1);
                uint8_t q = qs[c * 32u + lane];
                uint32_t il = kb + c * 64u + lane;
                uint32_t ih = il + 32u;
                if (il < in_dim) acc = fmaf(fmaf(d * (float)sc0, (float)(q & 0x0Fu), -(dmin * (float)m0)), X[il], acc);
                if (ih < in_dim) acc = fmaf(fmaf(d * (float)sc1, (float)(q >> 4u), -(dmin * (float)m1)), X[ih], acc);
            }
        }
    }
    return q35c_warp_sum(acc);
}

__device__ __forceinline__ float q35c_dot_q5_k(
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
            float d = q35c_read_f16_le(blk);
            float dmin = q35c_read_f16_le(blk + 2u);
            uint8_t sc0, m0, sc1, m1;
            q35c_get_scale_min_k4(sh_lo, blk + 4u, &sc0, &m0);
            q35c_get_scale_min_k4(sh_hi, blk + 4u, &sc1, &m1);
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
            float d = q35c_read_f16_le(blk);
            float dmin = q35c_read_f16_le(blk + 2u);
            uint8_t qh_b = blk[16u + lane];
            const uint8_t* qs = blk + 48u;
            uint32_t kb = b * 256u;
            for (uint32_t c = 0u; c < 4u; ++c) {
                uint8_t sc0, m0, sc1, m1;
                q35c_get_scale_min_k4(c * 2u, blk + 4u, &sc0, &m0);
                q35c_get_scale_min_k4(c * 2u + 1u, blk + 4u, &sc1, &m1);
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
    return q35c_warp_sum(acc);
}

__device__ __forceinline__ float q35c_dot_q6_k(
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
        float d = q35c_read_f16_le(blk + 208u);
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
    return q35c_warp_sum(acc);
}

__device__ __forceinline__ float q35c_dot_iq4_xs(
    const float* __restrict__ X, const uint8_t* __restrict__ row_ptr,
    uint32_t blocks, uint32_t in_dim, uint32_t lane)
{
    uint32_t half_lane = lane & 15u;
    uint32_t sub_off = lane >> 4u;
    float acc = 0.0f;
    for (uint32_t b = 0u; b < blocks; ++b) {
        const uint8_t* blk = row_ptr + (uint64_t)b * 136ULL;
        float d = q35c_read_f16_le(blk);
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
            if (il < in_dim) acc = fmaf(dl * (float)Q35C_KVALUES_IQ4NL[q & 0x0Fu], X[il], acc);
            if (ih < in_dim) acc = fmaf(dl * (float)Q35C_KVALUES_IQ4NL[q >> 4u], X[ih], acc);
        }
    }
    return q35c_warp_sum(acc);
}

__device__ __forceinline__ float q35c_dot_q3_k(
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
        float d_all = q35c_read_f16_le(blk + 108u);
        uint32_t a0 = q35c_read_u32_le(sc_raw);
        uint32_t a1 = q35c_read_u32_le(sc_raw + 4u);
        uint32_t tmp = q35c_read_u32_le(sc_raw + 8u);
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
    return q35c_warp_sum(acc);
}

__device__ __forceinline__ float q35c_dot_q2_k(
    const float* __restrict__ X, const uint8_t* __restrict__ row_ptr,
    uint32_t blocks, uint32_t in_dim, uint32_t lane)
{
    uint32_t sub = lane >> 4u;
    float acc = 0.0f;
    for (uint32_t b = 0u; b < blocks; ++b) {
        const uint8_t* blk = row_ptr + (uint64_t)b * 84ULL;
        const uint8_t* scales = blk;
        const uint8_t* qs = blk + 16u;
        float d = q35c_read_f16_le(blk + 80u);
        float dmin = q35c_read_f16_le(blk + 82u);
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
    return q35c_warp_sum(acc);
}

__device__ __forceinline__ float q35c_dispatch_dot(
    uint32_t ggml_type, const float* __restrict__ X, const uint8_t* __restrict__ row_ptr,
    uint32_t blocks, uint32_t in_dim, uint32_t lane)
{
    switch (ggml_type) {
        case 0u:  return q35c_dot_f32(X, row_ptr, in_dim, lane);
        case 1u:  return q35c_dot_f16(X, row_ptr, in_dim, lane);
        case 2u:  return q35c_dot_q4_0(X, row_ptr, blocks, in_dim, lane);
        case 8u:  return q35c_dot_q8_0(X, row_ptr, blocks, in_dim, lane);
        case 10u: return q35c_dot_q2_k(X, row_ptr, blocks, in_dim, lane);
        case 11u: return q35c_dot_q3_k(X, row_ptr, blocks, in_dim, lane);
        case 12u: return q35c_dot_q4_k(X, row_ptr, blocks, in_dim, lane);
        case 13u: return q35c_dot_q5_k(X, row_ptr, blocks, in_dim, lane);
        case 14u: return q35c_dot_q6_k(X, row_ptr, blocks, in_dim, lane);
        case 23u: return q35c_dot_iq4_xs(X, row_ptr, blocks, in_dim, lane);
        case 30u: return q35c_dot_bf16(X, row_ptr, in_dim, lane);
        default:  return 0.0f;
    }
}

// 4-token-at-a-time weight-reuse dot helpers for batched prefill (4x DRAM weight reduction).
__device__ __forceinline__ void q35c_dot4_q4_k(
    const float* __restrict__ X0, const float* __restrict__ X1,
    const float* __restrict__ X2, const float* __restrict__ X3,
    const uint8_t* __restrict__ row_ptr, uint32_t blocks, uint32_t lane, float* out4)
{
    uint32_t chunk = lane >> 3u;
    uint32_t sub_off = (lane & 7u) * 4u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t b = 0u; b < blocks; ++b) {
        const uint8_t* blk = row_ptr + (uint64_t)b * 144ULL;
        float d = q35c_read_f16_le(blk);
        float dmin = q35c_read_f16_le(blk + 2u);
        uint8_t sc0, m0, sc1, m1;
        q35c_get_scale_min_k4(chunk * 2u, blk + 4u, &sc0, &m0);
        q35c_get_scale_min_k4(chunk * 2u + 1u, blk + 4u, &sc1, &m1);
        float d1 = d * (float)sc0, min1 = dmin * (float)m0;
        float d2 = d * (float)sc1, min2 = dmin * (float)m1;
        const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(blk + 16u);
        uint32_t q4 = qs32[lane];
        float ql0 = (float)((q4 >> 0u) & 0x0Fu);
        float ql1 = (float)((q4 >> 8u) & 0x0Fu);
        float ql2 = (float)((q4 >> 16u) & 0x0Fu);
        float ql3 = (float)((q4 >> 24u) & 0x0Fu);
        float qh0 = (float)((q4 >> 4u) & 0x0Fu);
        float qh1 = (float)((q4 >> 12u) & 0x0Fu);
        float qh2 = (float)((q4 >> 20u) & 0x0Fu);
        float qh3 = (float)((q4 >> 28u) & 0x0Fu);
        uint32_t idx_lo = b * 256u + chunk * 64u + sub_off;
        #define Q35C_Q4K_STEP(XP, ACC) do { \
            float4 xl = *reinterpret_cast<const float4*>((XP) + idx_lo); \
            float4 xh = *reinterpret_cast<const float4*>((XP) + idx_lo + 32u); \
            float slo = fmaf(ql0, xl.x, fmaf(ql1, xl.y, fmaf(ql2, xl.z, ql3 * xl.w))); \
            float shi = fmaf(qh0, xh.x, fmaf(qh1, xh.y, fmaf(qh2, xh.z, qh3 * xh.w))); \
            float sum_xl = (xl.x + xl.y) + (xl.z + xl.w); \
            float sum_xh = (xh.x + xh.y) + (xh.z + xh.w); \
            (ACC) = fmaf(d1, slo, fmaf(-min1, sum_xl, (ACC))); \
            (ACC) = fmaf(d2, shi, fmaf(-min2, sum_xh, (ACC))); \
        } while (0)
        Q35C_Q4K_STEP(X0, a0);
        Q35C_Q4K_STEP(X1, a1);
        Q35C_Q4K_STEP(X2, a2);
        Q35C_Q4K_STEP(X3, a3);
        #undef Q35C_Q4K_STEP
    }
    out4[0] = q35c_warp_sum(a0);
    out4[1] = q35c_warp_sum(a1);
    out4[2] = q35c_warp_sum(a2);
    out4[3] = q35c_warp_sum(a3);
}

__device__ __forceinline__ void q35c_dot4_q5_k(
    const float* __restrict__ X0, const float* __restrict__ X1,
    const float* __restrict__ X2, const float* __restrict__ X3,
    const uint8_t* __restrict__ row_ptr, uint32_t blocks, uint32_t lane, float* out4)
{
    uint32_t chunk = lane >> 3u;
    uint32_t sub = lane & 7u;
    uint32_t sub_off = sub * 4u;
    uint32_t sh_lo = chunk * 2u;
    uint32_t sh_hi = sh_lo + 1u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t b = 0u; b < blocks; ++b) {
        const uint8_t* blk = row_ptr + (uint64_t)b * 176ULL;
        float d = q35c_read_f16_le(blk);
        float dmin = q35c_read_f16_le(blk + 2u);
        uint8_t sc0, m0, sc1, m1;
        q35c_get_scale_min_k4(sh_lo, blk + 4u, &sc0, &m0);
        q35c_get_scale_min_k4(sh_hi, blk + 4u, &sc1, &m1);
        float d1 = d * (float)sc0, min1 = dmin * (float)m0;
        float d2 = d * (float)sc1, min2 = dmin * (float)m1;
        const uint32_t* qh32 = reinterpret_cast<const uint32_t*>(blk + 16u);
        const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(blk + 48u);
        uint32_t qh4 = qh32[sub];
        uint32_t q4 = qs32[lane];
        float ql0 = (float)(((q4 >> 0u) & 0x0Fu) | (((qh4 >> (sh_lo + 0u)) & 1u) << 4u));
        float ql1 = (float)(((q4 >> 8u) & 0x0Fu) | (((qh4 >> (sh_lo + 8u)) & 1u) << 4u));
        float ql2 = (float)(((q4 >> 16u) & 0x0Fu) | (((qh4 >> (sh_lo + 16u)) & 1u) << 4u));
        float ql3 = (float)(((q4 >> 24u) & 0x0Fu) | (((qh4 >> (sh_lo + 24u)) & 1u) << 4u));
        float qh0 = (float)(((q4 >> 4u) & 0x0Fu) | (((qh4 >> (sh_hi + 0u)) & 1u) << 4u));
        float qh1 = (float)(((q4 >> 12u) & 0x0Fu) | (((qh4 >> (sh_hi + 8u)) & 1u) << 4u));
        float qh2 = (float)(((q4 >> 20u) & 0x0Fu) | (((qh4 >> (sh_hi + 16u)) & 1u) << 4u));
        float qh3 = (float)(((q4 >> 28u) & 0x0Fu) | (((qh4 >> (sh_hi + 24u)) & 1u) << 4u));
        uint32_t idx_lo = b * 256u + chunk * 64u + sub_off;
        #define Q35C_Q5K_STEP(XP, ACC) do { \
            float4 xl = *reinterpret_cast<const float4*>((XP) + idx_lo); \
            float4 xh = *reinterpret_cast<const float4*>((XP) + idx_lo + 32u); \
            float slo = fmaf(ql0, xl.x, fmaf(ql1, xl.y, fmaf(ql2, xl.z, ql3 * xl.w))); \
            float shi = fmaf(qh0, xh.x, fmaf(qh1, xh.y, fmaf(qh2, xh.z, qh3 * xh.w))); \
            float sum_xl = (xl.x + xl.y) + (xl.z + xl.w); \
            float sum_xh = (xh.x + xh.y) + (xh.z + xh.w); \
            (ACC) = fmaf(d1, slo, fmaf(-min1, sum_xl, (ACC))); \
            (ACC) = fmaf(d2, shi, fmaf(-min2, sum_xh, (ACC))); \
        } while (0)
        Q35C_Q5K_STEP(X0, a0);
        Q35C_Q5K_STEP(X1, a1);
        Q35C_Q5K_STEP(X2, a2);
        Q35C_Q5K_STEP(X3, a3);
        #undef Q35C_Q5K_STEP
    }
    out4[0] = q35c_warp_sum(a0);
    out4[1] = q35c_warp_sum(a1);
    out4[2] = q35c_warp_sum(a2);
    out4[3] = q35c_warp_sum(a3);
}

__device__ __forceinline__ void q35c_dot4_q6_k(
    const float* __restrict__ X0, const float* __restrict__ X1,
    const float* __restrict__ X2, const float* __restrict__ X3,
    const uint8_t* __restrict__ row_ptr, uint32_t blocks, uint32_t lane, float* out4)
{
    uint32_t is = lane >> 4u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t b = 0u; b < blocks; ++b) {
        const uint8_t* blk = row_ptr + (uint64_t)b * 210ULL;
        const uint8_t* ql_all = blk;
        const uint8_t* qh_all = blk + 128u;
        const uint8_t* sc_all = blk + 192u;
        float d = q35c_read_f16_le(blk + 208u);
        uint32_t kb = b * 256u;
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint8_t* ql = ql_all + h * 64u;
            const uint8_t* qh = qh_all + h * 32u;
            const uint8_t* sc = sc_all + h * 8u;
            uint32_t i0 = kb + h * 128u + lane;
            uint8_t qll = ql[lane], qlh = ql[lane + 32u], qhb = qh[lane];
            float w1 = (float)((int8_t)sc[is + 0u]) * (float)((int)((qll & 0x0Fu) | (((qhb >> 0u) & 3u) << 4u)) - 32);
            float w2 = (float)((int8_t)sc[is + 2u]) * (float)((int)((qlh & 0x0Fu) | (((qhb >> 2u) & 3u) << 4u)) - 32);
            float w3 = (float)((int8_t)sc[is + 4u]) * (float)((int)((qll >> 4u)   | (((qhb >> 4u) & 3u) << 4u)) - 32);
            float w4 = (float)((int8_t)sc[is + 6u]) * (float)((int)((qlh >> 4u)   | (((qhb >> 6u) & 3u) << 4u)) - 32);
            #define Q35C_Q6K_STEP(XP, ACC) do { \
                float sub = fmaf(w1, (XP)[i0], fmaf(w2, (XP)[i0 + 32u], fmaf(w3, (XP)[i0 + 64u], w4 * (XP)[i0 + 96u]))); \
                (ACC) = fmaf(d, sub, (ACC)); \
            } while (0)
            Q35C_Q6K_STEP(X0, a0);
            Q35C_Q6K_STEP(X1, a1);
            Q35C_Q6K_STEP(X2, a2);
            Q35C_Q6K_STEP(X3, a3);
            #undef Q35C_Q6K_STEP
        }
    }
    out4[0] = q35c_warp_sum(a0);
    out4[1] = q35c_warp_sum(a1);
    out4[2] = q35c_warp_sum(a2);
    out4[3] = q35c_warp_sum(a3);
}

__device__ __forceinline__ void q35c_dot4_q8_0(
    const float* __restrict__ X0, const float* __restrict__ X1,
    const float* __restrict__ X2, const float* __restrict__ X3,
    const uint8_t* __restrict__ row_ptr, uint32_t blocks, uint32_t lane, float* out4)
{
    uint32_t blk_in_warp = lane >> 2u;
    uint32_t sub = lane & 3u;
    uint32_t q_off = 2u + (sub << 3u);
    uint32_t x_off = sub << 3u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t b = blk_in_warp; b < blocks; b += 8u) {
        const uint8_t* blk = row_ptr + (uint64_t)b * 34ULL;
        float d = q35c_read_f16_le(blk);
        const int8_t* qp = reinterpret_cast<const int8_t*>(blk + q_off);
        float q0 = (float)qp[0], q1 = (float)qp[1], q2 = (float)qp[2], q3 = (float)qp[3];
        float q4 = (float)qp[4], q5 = (float)qp[5], q6 = (float)qp[6], q7 = (float)qp[7];
        uint32_t x_idx = b * 32u + x_off;
        #define Q35C_Q8_STEP(XP, ACC) do { \
            const float4* xp = reinterpret_cast<const float4*>((XP) + x_idx); \
            float4 v0 = xp[0], v1 = xp[1]; \
            float s = q0*v0.x + q1*v0.y + q2*v0.z + q3*v0.w + q4*v1.x + q5*v1.y + q6*v1.z + q7*v1.w; \
            (ACC) = fmaf(d, s, (ACC)); \
        } while (0)
        Q35C_Q8_STEP(X0, a0);
        Q35C_Q8_STEP(X1, a1);
        Q35C_Q8_STEP(X2, a2);
        Q35C_Q8_STEP(X3, a3);
        #undef Q35C_Q8_STEP
    }
    out4[0] = q35c_warp_sum(a0);
    out4[1] = q35c_warp_sum(a1);
    out4[2] = q35c_warp_sum(a2);
    out4[3] = q35c_warp_sum(a3);
}

// --- 2. Quantized GEMV (M=1), Batched GEMM (M>=1), and Fused SwiGLU FFN Kernels ---

// Single-token 4-warp-per-block quantized GEMV. Grid: (ceil(out_dim/4), 1, 1), Block: (32, 4, 1).
extern "C" __global__ void tv_q35c_gemv(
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
    float sum = q35c_dispatch_dot(
        ggml_type, X, W + (uint64_t)row * (uint64_t)row_bytes, blocks_per_row, in_dim, threadIdx.x);
    if (threadIdx.x == 0u) Out[row] = sum;
}

// Batched multi-token quantized GEMM (4 tokens per warp tile).
// Grid: (ceil(out_dim/4), ceil(m_tokens/4), 1), Block: (32, 4, 1).
extern "C" __global__ void tv_q35c_gemm_m(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    float* __restrict__ Out,
    uint32_t ggml_type,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t blocks_per_row,
    uint32_t row_bytes,
    uint32_t m_tokens)
{
    uint32_t row = blockIdx.x * 4u + threadIdx.y;
    uint32_t t0 = blockIdx.y * 4u;
    if (row >= out_dim || t0 >= m_tokens) return;
    uint32_t nt = (m_tokens - t0 < 4u) ? (m_tokens - t0) : 4u;
    const uint8_t* row_ptr = W + (uint64_t)row * (uint64_t)row_bytes;
    uint32_t lane = threadIdx.x;

    if (nt == 4u) {
        const float* x0 = X + (uint64_t)(t0 + 0u) * (uint64_t)in_dim;
        const float* x1 = X + (uint64_t)(t0 + 1u) * (uint64_t)in_dim;
        const float* x2 = X + (uint64_t)(t0 + 2u) * (uint64_t)in_dim;
        const float* x3 = X + (uint64_t)(t0 + 3u) * (uint64_t)in_dim;
        float out4[4];
        bool handled = false;
        if (ggml_type == 12u && (in_dim & 255u) == 0u) {
            q35c_dot4_q4_k(x0, x1, x2, x3, row_ptr, blocks_per_row, lane, out4);
            handled = true;
        } else if (ggml_type == 13u && (in_dim & 255u) == 0u) {
            q35c_dot4_q5_k(x0, x1, x2, x3, row_ptr, blocks_per_row, lane, out4);
            handled = true;
        } else if (ggml_type == 14u && (in_dim & 255u) == 0u) {
            q35c_dot4_q6_k(x0, x1, x2, x3, row_ptr, blocks_per_row, lane, out4);
            handled = true;
        } else if (ggml_type == 8u && in_dim == blocks_per_row * 32u) {
            q35c_dot4_q8_0(x0, x1, x2, x3, row_ptr, blocks_per_row, lane, out4);
            handled = true;
        }
        if (handled) {
            if (lane == 0u) {
                Out[(uint64_t)(t0 + 0u) * (uint64_t)out_dim + row] = out4[0];
                Out[(uint64_t)(t0 + 1u) * (uint64_t)out_dim + row] = out4[1];
                Out[(uint64_t)(t0 + 2u) * (uint64_t)out_dim + row] = out4[2];
                Out[(uint64_t)(t0 + 3u) * (uint64_t)out_dim + row] = out4[3];
            }
            return;
        }
    }

    for (uint32_t ti = 0u; ti < nt; ++ti) {
        const float* xt = X + (uint64_t)(t0 + ti) * (uint64_t)in_dim;
        float sum = q35c_dispatch_dot(ggml_type, xt, row_ptr, blocks_per_row, in_dim, lane);
        if (lane == 0u) Out[(uint64_t)(t0 + ti) * (uint64_t)out_dim + row] = sum;
    }
}

// Fused M=1 Dense SwiGLU Gate + Up + Activation supporting mixed quant types.
// Grid: (ceil(ffn_dim/2), 1, 1), Block: (32, 2, 1).
extern "C" __global__ void tv_q35c_ffn_gate_up_swiglu(
    const float* __restrict__ X,
    const uint8_t* __restrict__ GateW,
    const uint8_t* __restrict__ UpW,
    float* __restrict__ FfnHidden,
    uint32_t gate_type,
    uint32_t gate_blocks,
    uint32_t gate_row_bytes,
    uint32_t up_type,
    uint32_t up_blocks,
    uint32_t up_row_bytes,
    uint32_t in_dim,
    uint32_t ffn_dim)
{
    uint32_t row = blockIdx.x * 2u + threadIdx.y;
    if (row >= ffn_dim) return;
    float g = q35c_dispatch_dot(
        gate_type, X, GateW + (uint64_t)row * (uint64_t)gate_row_bytes, gate_blocks, in_dim, threadIdx.x);
    float u = q35c_dispatch_dot(
        up_type, X, UpW + (uint64_t)row * (uint64_t)up_row_bytes, up_blocks, in_dim, threadIdx.x);
    if (threadIdx.x == 0u) FfnHidden[row] = q35c_silu(g) * u;
}

// --- 3. Multi-Token RMSNorm, Residual Add, and Elementwise SwiGLU ---

// Grid: (m_tokens, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void tv_q35c_rmsnorm_m_f32(
    const float* __restrict__ In,
    const float* __restrict__ NormW,
    float* __restrict__ Out,
    uint32_t hidden_size,
    uint32_t m_tokens,
    float eps)
{
    uint32_t mt = blockIdx.x;
    if (mt >= m_tokens) return;
    uint32_t tid = threadIdx.x;
    uint32_t tg_size = blockDim.x;
    uint64_t base = (uint64_t)mt * (uint64_t)hidden_size;
    __shared__ float smem[32];

    if ((hidden_size & 3u) == 0u) {
        uint32_t n4 = hidden_size >> 2u;
        const float4* r4 = reinterpret_cast<const float4*>(In + base);
        float4 s4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t i = tid; i < n4; i += tg_size) {
            float4 v = r4[i];
            s4.x = fmaf(v.x, v.x, s4.x);
            s4.y = fmaf(v.y, v.y, s4.y);
            s4.z = fmaf(v.z, v.z, s4.z);
            s4.w = fmaf(v.w, v.w, s4.w);
        }
        float sq = (s4.x + s4.y) + (s4.z + s4.w);
        float total = q35c_block_sum(sq, tid, tg_size, smem);
        float inv_rms = rsqrtf(total / (float)hidden_size + eps);
        const float4* w4 = reinterpret_cast<const float4*>(NormW);
        float4* o4 = reinterpret_cast<float4*>(Out + base);
        for (uint32_t i = tid; i < n4; i += tg_size) {
            float4 v = r4[i], w = w4[i];
            o4[i] = make_float4(
                v.x * inv_rms * w.x,
                v.y * inv_rms * w.y,
                v.z * inv_rms * w.z,
                v.w * inv_rms * w.w);
        }
    } else {
        float sq = 0.0f;
        for (uint32_t i = tid; i < hidden_size; i += tg_size) {
            float v = In[base + i];
            sq = fmaf(v, v, sq);
        }
        float total = q35c_block_sum(sq, tid, tg_size, smem);
        float inv_rms = rsqrtf(total / (float)hidden_size + eps);
        for (uint32_t i = tid; i < hidden_size; i += tg_size) {
            Out[base + i] = In[base + i] * inv_rms * NormW[i];
        }
    }
}

// Fused Hidden += Delta and Out = RMSNorm(Hidden, NextW, eps).
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void tv_q35c_res_add_next_norm_m_f32(
    float* __restrict__ Hidden,
    const float* __restrict__ Delta,
    const float* __restrict__ NextW,
    float* __restrict__ Out,
    uint32_t hidden_size,
    uint32_t m_tokens,
    float eps)
{
    uint32_t mt = blockIdx.x;
    if (mt >= m_tokens) return;
    uint32_t tid = threadIdx.x;
    uint32_t tg_size = blockDim.x;
    uint64_t base = (uint64_t)mt * (uint64_t)hidden_size;
    __shared__ float smem[32];

    if ((hidden_size & 3u) == 0u) {
        uint32_t n4 = hidden_size >> 2u;
        float4* h4 = reinterpret_cast<float4*>(Hidden + base);
        const float4* d4 = reinterpret_cast<const float4*>(Delta + base);
        float4 s4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t i = tid; i < n4; i += tg_size) {
            float4 hv = h4[i];
            float4 dv = d4[i];
            hv.x += dv.x; hv.y += dv.y; hv.z += dv.z; hv.w += dv.w;
            h4[i] = hv;
            s4.x = fmaf(hv.x, hv.x, s4.x);
            s4.y = fmaf(hv.y, hv.y, s4.y);
            s4.z = fmaf(hv.z, hv.z, s4.z);
            s4.w = fmaf(hv.w, hv.w, s4.w);
        }
        float sq = (s4.x + s4.y) + (s4.z + s4.w);
        float total = q35c_block_sum(sq, tid, tg_size, smem);
        float inv_rms = rsqrtf(total / (float)hidden_size + eps);
        const float4* w4 = reinterpret_cast<const float4*>(NextW);
        float4* o4 = reinterpret_cast<float4*>(Out + base);
        for (uint32_t i = tid; i < n4; i += tg_size) {
            float4 hv = h4[i], w = w4[i];
            o4[i] = make_float4(
                hv.x * inv_rms * w.x,
                hv.y * inv_rms * w.y,
                hv.z * inv_rms * w.z,
                hv.w * inv_rms * w.w);
        }
    } else {
        float sq = 0.0f;
        for (uint32_t i = tid; i < hidden_size; i += tg_size) {
            float hv = Hidden[base + i] + Delta[base + i];
            Hidden[base + i] = hv;
            sq = fmaf(hv, hv, sq);
        }
        float total = q35c_block_sum(sq, tid, tg_size, smem);
        float inv_rms = rsqrtf(total / (float)hidden_size + eps);
        for (uint32_t i = tid; i < hidden_size; i += tg_size) {
            Out[base + i] = Hidden[base + i] * inv_rms * NextW[i];
        }
    }
}

extern "C" __global__ void tv_q35c_residual_add_m_f32(
    float* __restrict__ Hidden,
    const float* __restrict__ Delta,
    uint32_t count)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < count) Hidden[gid] += Delta[gid];
}

extern "C" __global__ void tv_q35c_swiglu_mul_m_f32(
    const float* __restrict__ Gate,
    const float* __restrict__ Up,
    float* __restrict__ Out,
    uint32_t count)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < count) Out[gid] = q35c_silu(Gate[gid]) * Up[gid];
}

// --- 4. Gated DeltaNet Kernels (Multi-Token Causal Conv1d + Register-Resident Recurrence) ---

// Grid: (ceil(channels/256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void tv_q35c_conv1d_silu_m_tok(
    const float* __restrict__ QkvIn,
    const float* __restrict__ ConvW,
    float* __restrict__ ConvHist,
    float* __restrict__ QkvConvOut,
    uint32_t channels,
    uint32_t in_stride,
    uint32_t kernel_size,
    uint32_t hist_steps,
    uint32_t step_idx,
    uint32_t m_tokens)
{
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    uint32_t ks = kernel_size;
    uint32_t k_max = ks - 1u;
    uint32_t hs = hist_steps;
    uint64_t w_base = (uint64_t)c * (uint64_t)ks;

    if (ks <= 8u) {
        float w[8];
        for (uint32_t k = 0u; k < ks; ++k) w[k] = ConvW[w_base + k];
        float h[8];
        for (uint32_t s = 0u; s < hs; ++s) h[s] = ConvHist[(uint64_t)s * (uint64_t)channels + c];
        for (uint32_t t = 0u; t < m_tokens; ++t) {
            uint32_t step = step_idx + t;
            float acc = 0.0f;
            if (hs > 0u) {
                for (uint32_t k = 0u; k < k_max; ++k) {
                    uint32_t lag = k_max - k;
                    uint32_t slot = (lag == hs) ? (step % hs) : ((step + hs - (lag % hs)) % hs);
                    acc = fmaf(w[k], h[slot], acc);
                }
            }
            float x_cur = QkvIn[(uint64_t)t * (uint64_t)in_stride + c];
            acc = fmaf(w[k_max], x_cur, acc);
            if (hs > 0u) h[step % hs] = x_cur;
            QkvConvOut[(uint64_t)t * (uint64_t)channels + c] = q35c_silu(acc);
        }
        for (uint32_t s = 0u; s < hs; ++s) ConvHist[(uint64_t)s * (uint64_t)channels + c] = h[s];
    } else {
        for (uint32_t t = 0u; t < m_tokens; ++t) {
            uint32_t step = step_idx + t;
            float acc = 0.0f;
            if (hs > 0u) {
                for (uint32_t k = 0u; k < k_max; ++k) {
                    uint32_t lag = k_max - k;
                    uint32_t slot = (lag == hs) ? (step % hs) : ((step + hs - (lag % hs)) % hs);
                    acc = fmaf(ConvW[w_base + k], ConvHist[(uint64_t)slot * (uint64_t)channels + c], acc);
                }
            }
            float x_cur = QkvIn[(uint64_t)t * (uint64_t)in_stride + c];
            acc = fmaf(ConvW[w_base + k_max], x_cur, acc);
            if (hs > 0u) ConvHist[(uint64_t)(step % hs) * (uint64_t)channels + c] = x_cur;
            QkvConvOut[(uint64_t)t * (uint64_t)channels + c] = q35c_silu(acc);
        }
    }
}

// Register-resident multi-token Gated DeltaNet recurrence + RMSNorm + SiLU/Sigmoid gate.
// Grid: (num_v_heads, 1, 1), Block: (256 or 128, 1, 1).
extern "C" __global__ void tv_q35c_deltanet_fused_m_tok(
    const float* __restrict__ QkvConv,
    const float* __restrict__ ZBuf,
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
    uint32_t z_stride,
    uint32_t z_offset,
    uint32_t flags,
    uint32_t m_tokens,
    float eps)
{
    uint32_t vh = blockIdx.x;
    if (vh >= num_v_heads) return;
    uint32_t tid = threadIdx.x;
    uint32_t tg_size = blockDim.x;
    uint32_t ratio = (num_v_heads / num_k_heads > 0u) ? (num_v_heads / num_k_heads) : 1u;
    uint32_t kh = ((flags & 2u) != 0u) ? (vh / ratio) : (vh % num_k_heads);
    uint32_t k_total = num_k_heads * k_dim;
    uint32_t v_total = num_v_heads * v_dim;
    uint32_t conv_ch = 2u * k_total + v_total;
    uint32_t ba_stride = 2u * num_v_heads;
    bool use_silu = (flags & 1u) != 0u;
    float ssm_a = SsmA[vh];
    float dt_b = DtBias[vh];
    float inv_sqrt_k = rsqrtf((float)k_dim);
    uint64_t s_base = (uint64_t)vh * (uint64_t)k_dim * (uint64_t)v_dim;

    __shared__ float tg_q[256];
    __shared__ float tg_k[256];
    __shared__ float tg_out[256];
    __shared__ float tg_red[256];
    __shared__ float tg_s0[32];
    __shared__ float tg_s1[32];

    if (k_dim == 128u && v_dim == 128u && tg_size == 256u) {
        uint32_t half_k = tid >> 7u;
        uint32_t j = tid & 127u;
        uint32_t i_start = half_k * 64u;
        uint64_t col_base = s_base + (uint64_t)i_start * 128ULL + (uint64_t)j;
        float norm_j = SsmNorm[j];

        float s_local[64];
        for (uint32_t ii = 0u; ii < 64u; ++ii) {
            s_local[ii] = State[col_base + (uint64_t)ii * 128ULL];
        }

        for (uint32_t t = 0u; t < m_tokens; ++t) {
            uint64_t qkv_t = (uint64_t)t * (uint64_t)conv_ch;
            uint64_t q_base = qkv_t + (uint64_t)(kh * 128u);
            uint64_t k_base = qkv_t + (uint64_t)(k_total + kh * 128u);
            uint64_t v_base = qkv_t + (uint64_t)(2u * k_total + vh * 128u);
            uint64_t ba_t = (uint64_t)t * (uint64_t)ba_stride;
            uint64_t z_base = (uint64_t)t * (uint64_t)z_stride + (uint64_t)(z_offset + vh * 128u);
            uint64_t out_base = (uint64_t)t * (uint64_t)v_total + (uint64_t)(vh * 128u);

            float sq_q = 0.0f, sq_k = 0.0f;
            if (tid < 128u) {
                float qv = QkvConv[q_base + tid];
                float kv = QkvConv[k_base + tid];
                tg_q[tid] = qv;
                tg_k[tid] = kv;
                sq_q = qv * qv;
                sq_k = kv * kv;
            }
            float tot_q = q35c_block_sum(sq_q, tid, 256u, tg_s0);
            float tot_k = q35c_block_sum(sq_k, tid, 256u, tg_s1);
            if (tid < 128u) {
                tg_q[tid] *= rsqrtf(tot_q + eps) * inv_sqrt_k;
                tg_k[tid] *= rsqrtf(tot_k + eps);
            }
            __syncthreads();

            float beta = q35c_sigmoid(Ba[ba_t + vh]);
            float a_in = Ba[ba_t + num_v_heads + vh] + dt_b;
            float sp = (a_in > 20.0f) ? a_in : logf(1.0f + expf(a_in));
            float decay = expf(sp * ssm_a);

            float pred_part = 0.0f;
            for (uint32_t ii = 0u; ii < 64u; ++ii) {
                float sd = s_local[ii] * decay;
                s_local[ii] = sd;
                pred_part = fmaf(sd, tg_k[i_start + ii], pred_part);
            }
            tg_red[tid] = pred_part;
            __syncthreads();
            float pred = tg_red[j] + tg_red[j + 128u];
            float delta = beta * (QkvConv[v_base + j] - pred);

            float out_part = 0.0f;
            for (uint32_t ii = 0u; ii < 64u; ++ii) {
                float sn = fmaf(tg_k[i_start + ii], delta, s_local[ii]);
                s_local[ii] = sn;
                out_part = fmaf(sn, tg_q[i_start + ii], out_part);
            }
            tg_out[tid] = out_part;
            __syncthreads();

            float sq_out = 0.0f;
            float out_val = 0.0f;
            if (half_k == 0u) {
                out_val = tg_out[j] + tg_out[j + 128u];
                sq_out = out_val * out_val;
            }
            float tot_o = q35c_block_sum(sq_out, tid, 256u, tg_s0);
            float inv_rms = rsqrtf(tot_o / 128.0f + eps);
            if (half_k == 0u) {
                float zv = ZBuf[z_base + j];
                float g = use_silu ? q35c_silu(zv) : q35c_sigmoid(zv);
                DnOut[out_base + j] = out_val * inv_rms * norm_j * g;
            }
            if (t + 1u < m_tokens) __syncthreads();
        }

        for (uint32_t ii = 0u; ii < 64u; ++ii) {
            State[col_base + (uint64_t)ii * 128ULL] = s_local[ii];
        }
    } else {
        for (uint32_t t = 0u; t < m_tokens; ++t) {
            uint64_t qkv_t = (uint64_t)t * (uint64_t)conv_ch;
            uint64_t q_base = qkv_t + (uint64_t)(kh * k_dim);
            uint64_t k_base = qkv_t + (uint64_t)(k_total + kh * k_dim);
            uint64_t v_base = qkv_t + (uint64_t)(2u * k_total + vh * v_dim);
            uint64_t ba_t = (uint64_t)t * (uint64_t)ba_stride;
            uint64_t z_base = (uint64_t)t * (uint64_t)z_stride + (uint64_t)(z_offset + vh * v_dim);
            uint64_t out_base = (uint64_t)t * (uint64_t)v_total + (uint64_t)(vh * v_dim);

            float sq_q = 0.0f, sq_k = 0.0f;
            for (uint32_t i = tid; i < k_dim; i += tg_size) {
                float qv = QkvConv[q_base + i], kv = QkvConv[k_base + i];
                tg_q[i] = qv; tg_k[i] = kv;
                sq_q = fmaf(qv, qv, sq_q); sq_k = fmaf(kv, kv, sq_k);
            }
            float tot_q = q35c_block_sum(sq_q, tid, tg_size, tg_s0);
            float tot_k = q35c_block_sum(sq_k, tid, tg_size, tg_s1);
            float inv_q = rsqrtf(tot_q + eps) * inv_sqrt_k;
            float inv_k = rsqrtf(tot_k + eps);
            for (uint32_t i = tid; i < k_dim; i += tg_size) {
                tg_q[i] *= inv_q; tg_k[i] *= inv_k;
            }
            __syncthreads();

            float beta = q35c_sigmoid(Ba[ba_t + vh]);
            float a_in = Ba[ba_t + num_v_heads + vh] + dt_b;
            float sp = (a_in > 20.0f) ? a_in : logf(1.0f + expf(a_in));
            float decay = expf(sp * ssm_a);

            float sq_out = 0.0f;
            for (uint32_t j = tid; j < v_dim; j += tg_size) {
                float pred = 0.0f;
                for (uint32_t i = 0u; i < k_dim; ++i) {
                    uint64_t idx = s_base + (uint64_t)i * (uint64_t)v_dim + j;
                    pred = fmaf(State[idx] * decay, tg_k[i], pred);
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
            float tot_o = q35c_block_sum(sq_out, tid, tg_size, tg_s0);
            float inv_rms = rsqrtf(tot_o / (float)v_dim + eps);
            for (uint32_t j = tid; j < v_dim; j += tg_size) {
                float zv = ZBuf[z_base + j];
                float g = use_silu ? q35c_silu(zv) : q35c_sigmoid(zv);
                DnOut[out_base + j] = tg_out[j] * inv_rms * SsmNorm[j] * g;
            }
            if (t + 1u < m_tokens) __syncthreads();
        }
    }
}

// --- 5. Full Attention Kernels (QK-Norm + NeoX/Interleaved Partial RoPE + FP16 KV + GQA) ---

// Grid: (num_q_heads + num_kv_heads, m_tokens, 1), Block: (next_pow2(head_dim) in 32..256, 1, 1).
extern "C" __global__ void tv_q35c_gqa_qknorm_rope_kv_m_tok(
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
    uint32_t pos0,
    uint32_t kv_cap,
    uint32_t fused_q_gate,
    uint32_t rope_neox,
    uint32_t m_tokens,
    float eps,
    float rope_theta)
{
    uint32_t mt = blockIdx.y;
    if (mt >= m_tokens) return;
    uint32_t bid = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t tg_size = blockDim.x;
    uint32_t pos = pos0 + mt;
    uint32_t hd = head_dim;
    uint32_t half_rot = rotary_dim >> 1u;
    uint32_t q_total = num_q_heads * hd;
    uint32_t kv_total = num_kv_heads * hd;
    uint32_t q_full_stride = (fused_q_gate != 0u) ? (2u * q_total) : q_total;

    __shared__ float tg_vec[256];
    __shared__ float tg_red[32];

    if (bid < num_q_heads) {
        uint32_t h = bid;
        uint32_t head_stride = (fused_q_gate != 0u) ? (2u * hd) : hd;
        uint64_t src_base = (uint64_t)mt * (uint64_t)q_full_stride + (uint64_t)(h * head_stride);
        uint64_t dst_base = (uint64_t)mt * (uint64_t)q_total + (uint64_t)(h * hd);
        float sq = 0.0f;
        if (tid < hd) {
            float v = QFull[src_base + tid];
            tg_vec[tid] = v;
            sq = v * v;
            if (fused_q_gate != 0u) QGate[dst_base + tid] = QFull[src_base + hd + tid];
        }
        float total = q35c_block_sum(sq, tid, tg_size, tg_red);
        float inv_rms = rsqrtf(total / (float)hd + eps);
        if (tid < hd) tg_vec[tid] = tg_vec[tid] * inv_rms * QNorm[tid];
        __syncthreads();
        if (tid < hd) {
            float out_val = tg_vec[tid];
            if (tid < rotary_dim) {
                if (rope_neox != 0u) {
                    uint32_t d = (tid < half_rot) ? tid : (tid - half_rot);
                    float angle = (float)pos * powf(rope_theta, -(float)(2u * d) / (float)rotary_dim);
                    float cs = cosf(angle), sn = sinf(angle);
                    float x0 = tg_vec[d], x1 = tg_vec[d + half_rot];
                    out_val = (tid < half_rot) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
                } else {
                    uint32_t pair = tid & ~1u;
                    float angle = (float)pos * powf(rope_theta, -(float)pair / (float)rotary_dim);
                    float cs = cosf(angle), sn = sinf(angle);
                    float x0 = tg_vec[pair], x1 = tg_vec[pair + 1u];
                    out_val = ((tid & 1u) == 0u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
                }
            }
            QRot[dst_base + tid] = out_val;
        }
    } else if (bid < num_q_heads + num_kv_heads) {
        uint32_t kvh = bid - num_q_heads;
        uint64_t src_base = (uint64_t)mt * (uint64_t)kv_total + (uint64_t)(kvh * hd);
        float sq = 0.0f;
        if (tid < hd) {
            float v = KCur[src_base + tid];
            tg_vec[tid] = v;
            sq = v * v;
        }
        float total = q35c_block_sum(sq, tid, tg_size, tg_red);
        float inv_rms = rsqrtf(total / (float)hd + eps);
        if (tid < hd) tg_vec[tid] = tg_vec[tid] * inv_rms * KNorm[tid];
        __syncthreads();
        if (tid < hd) {
            float k_val = tg_vec[tid];
            if (tid < rotary_dim) {
                if (rope_neox != 0u) {
                    uint32_t d = (tid < half_rot) ? tid : (tid - half_rot);
                    float angle = (float)pos * powf(rope_theta, -(float)(2u * d) / (float)rotary_dim);
                    float cs = cosf(angle), sn = sinf(angle);
                    float x0 = tg_vec[d], x1 = tg_vec[d + half_rot];
                    k_val = (tid < half_rot) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
                } else {
                    uint32_t pair = tid & ~1u;
                    float angle = (float)pos * powf(rope_theta, -(float)pair / (float)rotary_dim);
                    float cs = cosf(angle), sn = sinf(angle);
                    float x0 = tg_vec[pair], x1 = tg_vec[pair + 1u];
                    k_val = ((tid & 1u) == 0u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
                }
            }
            uint64_t kv_off = ((uint64_t)kvh * (uint64_t)kv_cap + (uint64_t)pos) * (uint64_t)hd + tid;
            KCache[kv_off] = q35c_f32_to_f16(k_val);
            VCache[kv_off] = q35c_f32_to_f16(VCur[src_base + tid]);
        }
    }
}

// Causal FP16 GQA attention across M tokens with fused sigmoid(QGate) output gate.
// Grid: (num_q_heads, m_tokens, 1), Block: (128, 1, 1).
extern "C" __global__ void tv_q35c_gqa_attn_m_tok(
    const float* __restrict__ QRot,
    const float* __restrict__ QGate,
    const uint16_t* __restrict__ KCache,
    const uint16_t* __restrict__ VCache,
    float* __restrict__ AttnCtx,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t pos0,
    uint32_t kv_cap,
    uint32_t fused_q_gate,
    uint32_t m_tokens)
{
    uint32_t qh = blockIdx.x;
    uint32_t mt = blockIdx.y;
    if (qh >= num_q_heads || mt >= m_tokens) return;
    uint32_t tid = threadIdx.x;
    uint32_t hd = head_dim;
    uint32_t q_total = num_q_heads * hd;
    uint32_t ratio = (num_q_heads / num_kv_heads > 0u) ? (num_q_heads / num_kv_heads) : 1u;
    uint32_t kvh = (qh / ratio < num_kv_heads) ? (qh / ratio) : (num_kv_heads - 1u);
    uint32_t seq_len = pos0 + mt + 1u;
    float scale = rsqrtf((float)hd);
    uint64_t q_off = (uint64_t)mt * (uint64_t)q_total + (uint64_t)(qh * hd);

    __shared__ float tg_q[256];
    __shared__ float tg_m[4];
    __shared__ float tg_l[4];
    __shared__ float tg_o[4 * 256];
    for (uint32_t d = tid; d < hd; d += 128u) tg_q[d] = QRot[q_off + d];
    __syncthreads();

    uint32_t warp = tid >> 5u, lane = tid & 31u, ob = warp * 256u;
    float m_sg = -1e30f, l_sg = 0.0f;
    uint64_t kv_head_base = (uint64_t)kvh * (uint64_t)kv_cap * (uint64_t)hd;
    uint32_t chunks = (hd + 31u) >> 5u;
    float o_sg[8];
    for (uint32_t c = 0u; c < 8u; ++c) o_sg[c] = 0.0f;

    for (uint32_t t = warp; t < seq_len; t += 4u) {
        uint64_t row_off = kv_head_base + (uint64_t)t * (uint64_t)hd;
        float dot = 0.0f;
        for (uint32_t c = 0u; c < chunks; ++c) {
            uint32_t d = lane + c * 32u;
            if (d < hd) dot = fmaf(tg_q[d], q35c_f16_to_f32(KCache[row_off + d]), dot);
        }
        float score = q35c_warp_sum(dot) * scale;
        float m_new = (l_sg > 0.0f) ? fmaxf(m_sg, score) : score;
        float alpha = (l_sg > 0.0f) ? expf(m_sg - m_new) : 0.0f;
        float beta = expf(score - m_new);
        l_sg = l_sg * alpha + beta;
        for (uint32_t c = 0u; c < chunks; ++c) {
            uint32_t d = lane + c * 32u;
            if (d < hd) o_sg[c] = fmaf(beta, q35c_f16_to_f32(VCache[row_off + d]), o_sg[c] * alpha);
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
    bool has_any = false;
    for (uint32_t s = 0u; s < 4u; ++s) {
        if (tg_l[s] > 0.0f) {
            m_global = has_any ? fmaxf(m_global, tg_m[s]) : tg_m[s];
            has_any = true;
        }
    }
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
        if (fused_q_gate != 0u) val *= q35c_sigmoid(QGate[q_off + d]);
        AttnCtx[q_off + d] = val;
    }
}

// Split-KV Stage 1 for long-context M=1 decode (SPLITS = 16).
// Grid: (num_q_heads, 16, 1), Block: (128, 1, 1).
extern "C" __global__ void tv_q35c_gqa_splitkv_s1(
    const float* __restrict__ QRot,
    const uint16_t* __restrict__ KCache,
    const uint16_t* __restrict__ VCache,
    float* __restrict__ SplitM,
    float* __restrict__ SplitL,
    float* __restrict__ SplitO,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t pos,
    uint32_t kv_cap)
{
    uint32_t qh = blockIdx.x;
    uint32_t sp = blockIdx.y;
    if (qh >= num_q_heads || sp >= 16u) return;
    uint32_t tid = threadIdx.x;
    uint32_t hd = head_dim;
    uint32_t seq_len = pos + 1u;
    uint32_t chunk = (seq_len + 15u) >> 4u;
    uint32_t t_start = sp * chunk;
    uint32_t t_end = (t_start + chunk < seq_len) ? (t_start + chunk) : seq_len;
    uint32_t slot = qh * 16u + sp;

    if (t_start >= seq_len) {
        if (tid == 0u) { SplitM[slot] = -1e30f; SplitL[slot] = 0.0f; }
        for (uint32_t d = tid; d < hd; d += 128u) SplitO[(uint64_t)slot * (uint64_t)hd + d] = 0.0f;
        return;
    }

    uint32_t ratio = (num_q_heads / num_kv_heads > 0u) ? (num_q_heads / num_kv_heads) : 1u;
    uint32_t kvh = (qh / ratio < num_kv_heads) ? (qh / ratio) : (num_kv_heads - 1u);
    float scale = rsqrtf((float)hd);

    __shared__ float tg_q[256];
    __shared__ float tg_m[4];
    __shared__ float tg_l[4];
    __shared__ float tg_o[4 * 256];
    for (uint32_t d = tid; d < hd; d += 128u) tg_q[d] = QRot[(uint64_t)qh * (uint64_t)hd + d];
    __syncthreads();

    uint32_t warp = tid >> 5u, lane = tid & 31u, ob = warp * 256u;
    float m_sg = -1e30f, l_sg = 0.0f;
    uint64_t kv_head_base = (uint64_t)kvh * (uint64_t)kv_cap * (uint64_t)hd;
    uint32_t chunks = (hd + 31u) >> 5u;
    float o_sg[8];
    for (uint32_t c = 0u; c < 8u; ++c) o_sg[c] = 0.0f;

    for (uint32_t t = t_start + warp; t < t_end; t += 4u) {
        uint64_t row_off = kv_head_base + (uint64_t)t * (uint64_t)hd;
        float dot = 0.0f;
        for (uint32_t c = 0u; c < chunks; ++c) {
            uint32_t d = lane + c * 32u;
            if (d < hd) dot = fmaf(tg_q[d], q35c_f16_to_f32(KCache[row_off + d]), dot);
        }
        float score = q35c_warp_sum(dot) * scale;
        float m_new = (l_sg > 0.0f) ? fmaxf(m_sg, score) : score;
        float alpha = (l_sg > 0.0f) ? expf(m_sg - m_new) : 0.0f;
        float beta = expf(score - m_new);
        l_sg = l_sg * alpha + beta;
        for (uint32_t c = 0u; c < chunks; ++c) {
            uint32_t d = lane + c * 32u;
            if (d < hd) o_sg[c] = fmaf(beta, q35c_f16_to_f32(VCache[row_off + d]), o_sg[c] * alpha);
        }
        m_sg = m_new;
    }
    if (lane == 0u) { tg_m[warp] = m_sg; tg_l[warp] = l_sg; }
    for (uint32_t c = 0u; c < chunks; ++c) {
        uint32_t d = lane + c * 32u;
        if (d < hd) tg_o[ob + d] = o_sg[c];
    }
    __syncthreads();

    float m_sp = -1e30f;
    bool has_any = false;
    for (uint32_t s = 0u; s < 4u; ++s) {
        if (tg_l[s] > 0.0f) {
            m_sp = has_any ? fmaxf(m_sp, tg_m[s]) : tg_m[s];
            has_any = true;
        }
    }
    float l_sp = 0.0f, w_s[4];
    for (uint32_t s = 0u; s < 4u; ++s) {
        if (tg_l[s] > 0.0f) { w_s[s] = expf(tg_m[s] - m_sp); l_sp += w_s[s] * tg_l[s]; }
        else { w_s[s] = 0.0f; }
    }
    if (tid == 0u) { SplitM[slot] = m_sp; SplitL[slot] = l_sp; }
    for (uint32_t d = tid; d < hd; d += 128u) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < 4u; ++s) acc = fmaf(w_s[s], tg_o[s * 256u + d], acc);
        SplitO[(uint64_t)slot * (uint64_t)hd + d] = acc;
    }
}

// Split-KV Stage 2 reduce + fused sigmoid(QGate) output gate.
// Grid: (num_q_heads, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void tv_q35c_gqa_splitkv_reduce(
    const float* __restrict__ SplitM,
    const float* __restrict__ SplitL,
    const float* __restrict__ SplitO,
    const float* __restrict__ QGate,
    float* __restrict__ AttnCtx,
    uint32_t num_q_heads,
    uint32_t head_dim,
    uint32_t fused_q_gate)
{
    uint32_t qh = blockIdx.x;
    if (qh >= num_q_heads) return;
    uint32_t tid = threadIdx.x;
    uint32_t hd = head_dim;
    uint32_t base_slot = qh * 16u;

    float m_global = -1e30f;
    bool has_any = false;
    for (uint32_t sp = 0u; sp < 16u; ++sp) {
        float l = SplitL[base_slot + sp];
        if (l > 0.0f) {
            float m = SplitM[base_slot + sp];
            m_global = has_any ? fmaxf(m_global, m) : m;
            has_any = true;
        }
    }
    float denom = 0.0f;
    float w_sp[16];
    for (uint32_t sp = 0u; sp < 16u; ++sp) {
        float l = SplitL[base_slot + sp];
        if (l > 0.0f) {
            w_sp[sp] = expf(SplitM[base_slot + sp] - m_global);
            denom += w_sp[sp] * l;
        } else {
            w_sp[sp] = 0.0f;
        }
    }
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    uint64_t q_off = (uint64_t)qh * (uint64_t)hd;
    for (uint32_t d = tid; d < hd; d += 128u) {
        float acc = 0.0f;
        for (uint32_t sp = 0u; sp < 16u; ++sp) {
            if (w_sp[sp] > 0.0f) {
                acc = fmaf(w_sp[sp], SplitO[(uint64_t)(base_slot + sp) * (uint64_t)hd + d], acc);
            }
        }
        float val = acc * inv_denom;
        if (fused_q_gate != 0u) val *= q35c_sigmoid(QGate[q_off + d]);
        AttnCtx[q_off + d] = val;
    }
}

// --- 6. 2-Stage Deterministic GPU Argmax ---

extern "C" __global__ void tv_q35c_argmax_stage1(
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
    float bv = -3.402823466e+38f;
    uint32_t bi = 0u;
    bool found = false;
    for (uint32_t i = gid; i < count; i += stride) {
        float v = Logits[i];
        if (isfinite(v) && (!found || v > bv || (v == bv && i < bi))) {
            bv = v; bi = i; found = true;
        }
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

extern "C" __global__ void tv_q35c_argmax_stage2(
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
