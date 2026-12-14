//! Header-free SM70–SM120 CUDA C++ kernels for direct native GGML quantized matrices and
//! sparse Top-K MoE expert slabs (`Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `NVFP4`,
//! `F16`, `BF16`, `F32`) without host FP32 inflation.

/// Complete SM70-safe CUDA C++ kernel source for native GGML K-Quant & MoE inference.
pub const CUDA_GGUF_KQUANT_SOURCE: &str = r#"
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

__device__ __forceinline__ float tv_kq_f16_to_f32(uint16_t h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ float tv_kq_read_f16_le(const uint8_t* p) {
    uint16_t bits = (uint16_t)p[0] | ((uint16_t)p[1] << 8u);
    return tv_kq_f16_to_f32(bits);
}

__device__ __forceinline__ float tv_kq_bf16_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16u);
}

__device__ __forceinline__ float tv_kq_warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ void tv_get_scale_min_k4(
    uint32_t j,
    const uint8_t* scales,
    uint8_t* sc,
    uint8_t* m)
{
    if (j < 4u) {
        *sc = scales[j] & 63u;
        *m  = scales[j + 4u] & 63u;
    } else {
        *sc = (scales[j + 4u] & 0x0Fu) | ((scales[j - 4u] >> 6u) << 4u);
        *m  = (scales[j + 4u] >> 4u)   | ((scales[j]      >> 6u) << 4u);
    }
}

__device__ __forceinline__ float tv_kq_iq4nl_val(uint32_t idx) {
    const int8_t tbl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    return (float)tbl[idx & 0x0Fu];
}

__device__ __forceinline__ float tv_kq_nvfp4_val(uint32_t idx) {
    const int8_t tbl[16] = {
        0,  1,  2,  3,  4,  6,  8,  12,
        0, -1, -2, -3, -4, -6, -8, -12
    };
    return (float)tbl[idx & 0x0Fu];
}

__device__ __forceinline__ float tv_kq_decode_ue4m3_scale(uint8_t x) {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    int exp = (int)((x >> 3u) & 0x0Fu);
    float man = (float)(x & 0x07u);
    float raw = (exp == 0)
        ? ldexpf(man, -9)
        : ldexpf(1.0f + man * 0.125f, exp - 7);
    return raw * 0.5f;
}

// --- Row dot product helpers (32-lane warp cooperative, exact GGML bit layout) ---

__device__ __forceinline__ float tv_dot_q8_0(
    const float* __restrict__ X,
    const uint8_t* __restrict__ row_ptr,
    uint32_t blocks,
    uint32_t in_dim,
    uint32_t lane)
{
    float acc = 0.0f;
    for (uint32_t b = 0u; b < blocks; ++b) {
        const uint8_t* blk = row_ptr + (uint64_t)b * 34ULL;
        float d = tv_kq_read_f16_le(blk);
        int8_t q = (int8_t)blk[2u + lane];
        uint32_t k = b * 32u + lane;
        if (k < in_dim) {
            acc = fmaf(d * (float)q, X[k], acc);
        }
    }
    return tv_kq_warp_sum(acc);
}

__device__ __forceinline__ float tv_dot_q4_0(
    const float* __restrict__ X,
    const uint8_t* __restrict__ row_ptr,
    uint32_t blocks,
    uint32_t in_dim,
    uint32_t lane)
{
    float acc = 0.0f;
    uint32_t j = lane & 15u;
    uint32_t is_hi = lane >> 4u;
    for (uint32_t b = 0u; b < blocks; ++b) {
        const uint8_t* blk = row_ptr + (uint64_t)b * 18ULL;
        float d = tv_kq_read_f16_le(blk);
        uint8_t packed = blk[2u + j];
        int q = (is_hi == 0u) ? ((int)(packed & 0x0Fu) - 8) : ((int)(packed >> 4u) - 8);
        uint32_t k = b * 32u + lane;
        if (k < in_dim) {
            acc = fmaf(d * (float)q, X[k], acc);
        }
    }
    return tv_kq_warp_sum(acc);
}

__device__ __forceinline__ float tv_dot_q4_k(
    const float* __restrict__ X,
    const uint8_t* __restrict__ row_ptr,
    uint32_t blocks,
    uint32_t in_dim,
    uint32_t lane)
{
    uint32_t chunk = lane >> 3u;     // 0..3
    uint32_t sub = lane & 7u;        // 0..7 (4 bytes = 8 nibbles per lane)
    float acc = 0.0f;

    if ((in_dim & 255u) == 0u) {
        const float4* x4 = reinterpret_cast<const float4*>(X);
        for (uint32_t b = 0u; b < blocks; ++b) {
            const uint8_t* blk = row_ptr + (uint64_t)b * 144ULL;
            float d = tv_kq_read_f16_le(blk);
            float dmin = tv_kq_read_f16_le(blk + 2u);
            uint8_t sc0, m0, sc1, m1;
            tv_get_scale_min_k4(chunk * 2u, blk + 4u, &sc0, &m0);
            tv_get_scale_min_k4(chunk * 2u + 1u, blk + 4u, &sc1, &m1);

            // 128-byte coalesced load across the 32 lanes (blk + 16 is always 4-byte aligned).
            const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(blk + 16u);
            uint32_t q4 = qs32[lane];

            uint32_t base4 = b * 64u + chunk * 16u + sub;
            float4 x_lo = x4[base4];
            float4 x_hi = x4[base4 + 8u];

            float q_lo0 = (float)(q4 & 0x0Fu);
            float q_lo1 = (float)((q4 >> 8u) & 0x0Fu);
            float q_lo2 = (float)((q4 >> 16u) & 0x0Fu);
            float q_lo3 = (float)((q4 >> 24u) & 0x0Fu);

            float q_hi0 = (float)((q4 >> 4u) & 0x0Fu);
            float q_hi1 = (float)((q4 >> 12u) & 0x0Fu);
            float q_hi2 = (float)((q4 >> 20u) & 0x0Fu);
            float q_hi3 = (float)((q4 >> 28u) & 0x0Fu);

            float dot_lo = fmaf(q_lo0, x_lo.x, fmaf(q_lo1, x_lo.y, fmaf(q_lo2, x_lo.z, q_lo3 * x_lo.w)));
            float sum_lo = (x_lo.x + x_lo.y) + (x_lo.z + x_lo.w);
            float dot_hi = fmaf(q_hi0, x_hi.x, fmaf(q_hi1, x_hi.y, fmaf(q_hi2, x_hi.z, q_hi3 * x_hi.w)));
            float sum_hi = (x_hi.x + x_hi.y) + (x_hi.z + x_hi.w);

            acc = fmaf(d * (float)sc0, dot_lo, acc);
            acc = fmaf(-(dmin * (float)m0), sum_lo, acc);
            acc = fmaf(d * (float)sc1, dot_hi, acc);
            acc = fmaf(-(dmin * (float)m1), sum_hi, acc);
        }
        return tv_kq_warp_sum(acc);
    }

    for (uint32_t b = 0u; b < blocks; ++b) {
        const uint8_t* blk = row_ptr + (uint64_t)b * 144ULL;
        float d = tv_kq_read_f16_le(blk);
        float dmin = tv_kq_read_f16_le(blk + 2u);
        const uint8_t* scales = blk + 4u;
        const uint8_t* qs = blk + 16u;
        uint32_t k_base = b * 256u;

        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint8_t sc0, m0, sc1, m1;
            tv_get_scale_min_k4(c * 2u, scales, &sc0, &m0);
            tv_get_scale_min_k4(c * 2u + 1u, scales, &sc1, &m1);
            float d1 = d * (float)sc0;
            float min1 = dmin * (float)m0;
            float d2 = d * (float)sc1;
            float min2 = dmin * (float)m1;

            uint8_t q = qs[c * 32u + lane];
            uint32_t idx_lo = k_base + c * 64u + lane;
            uint32_t idx_hi = idx_lo + 32u;
            if (idx_lo < in_dim) {
                acc = fmaf(fmaf(d1, (float)(q & 0x0Fu), -min1), X[idx_lo], acc);
            }
            if (idx_hi < in_dim) {
                acc = fmaf(fmaf(d2, (float)(q >> 4u), -min2), X[idx_hi], acc);
            }
        }
    }
    return tv_kq_warp_sum(acc);
}

__device__ __forceinline__ float tv_dot_q5_k(
    const float* __restrict__ X,
    const uint8_t* __restrict__ row_ptr,
    uint32_t blocks,
    uint32_t in_dim,
    uint32_t lane)
{
    uint32_t chunk = lane >> 3u;     // 0..3
    uint32_t sub = lane & 7u;        // 0..7
    float acc = 0.0f;

    if ((in_dim & 255u) == 0u) {
        const float4* x4 = reinterpret_cast<const float4*>(X);
        uint32_t u1 = 1u << (chunk * 2u);
        uint32_t u2 = u1 << 1u;
        for (uint32_t b = 0u; b < blocks; ++b) {
            const uint8_t* blk = row_ptr + (uint64_t)b * 176ULL;
            float d = tv_kq_read_f16_le(blk);
            float dmin = tv_kq_read_f16_le(blk + 2u);
            uint8_t sc0, m0, sc1, m1;
            tv_get_scale_min_k4(chunk * 2u, blk + 4u, &sc0, &m0);
            tv_get_scale_min_k4(chunk * 2u + 1u, blk + 4u, &sc1, &m1);

            const uint32_t* qh32 = reinterpret_cast<const uint32_t*>(blk + 16u);
            const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(blk + 48u);
            uint32_t qh4 = qh32[sub];
            uint32_t q4 = qs32[lane];

            uint32_t base4 = b * 64u + chunk * 16u + sub;
            float4 x_lo = x4[base4];
            float4 x_hi = x4[base4 + 8u];

            float q_lo0 = (float)((q4 & 0x0Fu) + ((((qh4 >> 0u) & u1) != 0u) ? 16u : 0u));
            float q_lo1 = (float)(((q4 >> 8u) & 0x0Fu) + ((((qh4 >> 8u) & u1) != 0u) ? 16u : 0u));
            float q_lo2 = (float)(((q4 >> 16u) & 0x0Fu) + ((((qh4 >> 16u) & u1) != 0u) ? 16u : 0u));
            float q_lo3 = (float)(((q4 >> 24u) & 0x0Fu) + ((((qh4 >> 24u) & u1) != 0u) ? 16u : 0u));

            float q_hi0 = (float)(((q4 >> 4u) & 0x0Fu) + ((((qh4 >> 0u) & u2) != 0u) ? 16u : 0u));
            float q_hi1 = (float)(((q4 >> 12u) & 0x0Fu) + ((((qh4 >> 8u) & u2) != 0u) ? 16u : 0u));
            float q_hi2 = (float)(((q4 >> 20u) & 0x0Fu) + ((((qh4 >> 16u) & u2) != 0u) ? 16u : 0u));
            float q_hi3 = (float)(((q4 >> 28u) & 0x0Fu) + ((((qh4 >> 24u) & u2) != 0u) ? 16u : 0u));

            float dot_lo = fmaf(q_lo0, x_lo.x, fmaf(q_lo1, x_lo.y, fmaf(q_lo2, x_lo.z, q_lo3 * x_lo.w)));
            float sum_lo = (x_lo.x + x_lo.y) + (x_lo.z + x_lo.w);
            float dot_hi = fmaf(q_hi0, x_hi.x, fmaf(q_hi1, x_hi.y, fmaf(q_hi2, x_hi.z, q_hi3 * x_hi.w)));
            float sum_hi = (x_hi.x + x_hi.y) + (x_hi.z + x_hi.w);

            acc = fmaf(d * (float)sc0, dot_lo, acc);
            acc = fmaf(-(dmin * (float)m0), sum_lo, acc);
            acc = fmaf(d * (float)sc1, dot_hi, acc);
            acc = fmaf(-(dmin * (float)m1), sum_hi, acc);
        }
        return tv_kq_warp_sum(acc);
    }

    for (uint32_t b = 0u; b < blocks; ++b) {
        const uint8_t* blk = row_ptr + (uint64_t)b * 176ULL;
        float d = tv_kq_read_f16_le(blk);
        float dmin = tv_kq_read_f16_le(blk + 2u);
        const uint8_t* scales = blk + 4u;
        uint8_t qh_byte = blk[16u + lane];
        const uint8_t* qs = blk + 48u;
        uint32_t k_base = b * 256u;

        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint8_t sc0, m0, sc1, m1;
            tv_get_scale_min_k4(c * 2u, scales, &sc0, &m0);
            tv_get_scale_min_k4(c * 2u + 1u, scales, &sc1, &m1);
            float d1 = d * (float)sc0;
            float min1 = dmin * (float)m0;
            float d2 = d * (float)sc1;
            float min2 = dmin * (float)m1;

            uint8_t q = qs[c * 32u + lane];
            uint32_t u1 = 1u << (c * 2u);
            uint32_t u2 = u1 << 1u;
            float q_lo = (float)((q & 0x0Fu) + (((qh_byte & u1) != 0u) ? 16u : 0u));
            float q_hi = (float)((q >> 4u)   + (((qh_byte & u2) != 0u) ? 16u : 0u));

            uint32_t idx_lo = k_base + c * 64u + lane;
            uint32_t idx_hi = idx_lo + 32u;
            if (idx_lo < in_dim) {
                acc = fmaf(fmaf(d1, q_lo, -min1), X[idx_lo], acc);
            }
            if (idx_hi < in_dim) {
                acc = fmaf(fmaf(d2, q_hi, -min2), X[idx_hi], acc);
            }
        }
    }
    return tv_kq_warp_sum(acc);
}

__device__ __forceinline__ float tv_dot_q6_k(
    const float* __restrict__ X,
    const uint8_t* __restrict__ row_ptr,
    uint32_t blocks,
    uint32_t in_dim,
    uint32_t lane)
{
    uint32_t is = lane >> 4u;
    float acc = 0.0f;
    for (uint32_t b = 0u; b < blocks; ++b) {
        const uint8_t* blk = row_ptr + (uint64_t)b * 210ULL;
        const uint8_t* ql_all = blk;
        const uint8_t* qh_all = blk + 128u;
        const uint8_t* sc_all = blk + 192u;
        float d = tv_kq_read_f16_le(blk + 208u);
        uint32_t k_base = b * 256u;

        #pragma unroll
        for (uint32_t half_idx = 0u; half_idx < 2u; ++half_idx) {
            const uint8_t* ql = ql_all + half_idx * 64u;
            const uint8_t* qh = qh_all + half_idx * 32u;
            const uint8_t* sc = sc_all + half_idx * 8u;
            uint32_t h_base = k_base + half_idx * 128u;

            uint8_t ql_lo = ql[lane];
            uint8_t ql_hi = ql[lane + 32u];
            uint8_t qh_b = qh[lane];

            int q1 = (int)((ql_lo & 0x0Fu) | (((qh_b >> 0u) & 3u) << 4u)) - 32;
            int q2 = (int)((ql_hi & 0x0Fu) | (((qh_b >> 2u) & 3u) << 4u)) - 32;
            int q3 = (int)((ql_lo >> 4u)   | (((qh_b >> 4u) & 3u) << 4u)) - 32;
            int q4 = (int)((ql_hi >> 4u)   | (((qh_b >> 6u) & 3u) << 4u)) - 32;

            float s0 = (float)((int8_t)sc[is + 0u]);
            float s2 = (float)((int8_t)sc[is + 2u]);
            float s4 = (float)((int8_t)sc[is + 4u]);
            float s6 = (float)((int8_t)sc[is + 6u]);

            uint32_t i0 = h_base + lane;
            uint32_t i1 = i0 + 32u;
            uint32_t i2 = i0 + 64u;
            uint32_t i3 = i0 + 96u;
            float sub = 0.0f;
            if (i0 < in_dim) sub = fmaf(s0 * (float)q1, X[i0], sub);
            if (i1 < in_dim) sub = fmaf(s2 * (float)q2, X[i1], sub);
            if (i2 < in_dim) sub = fmaf(s4 * (float)q3, X[i2], sub);
            if (i3 < in_dim) sub = fmaf(s6 * (float)q4, X[i3], sub);
            acc = fmaf(d, sub, acc);
        }
    }
    return tv_kq_warp_sum(acc);
}

__device__ __forceinline__ float tv_dot_iq4_xs(
    const float* __restrict__ X,
    const uint8_t* __restrict__ row_ptr,
    uint32_t blocks,
    uint32_t in_dim,
    uint32_t lane)
{
    uint32_t half_lane = lane & 15u;
    uint32_t sub_off = lane >> 4u;
    float acc = 0.0f;
    for (uint32_t b = 0u; b < blocks; ++b) {
        const uint8_t* blk = row_ptr + (uint64_t)b * 136ULL;
        float d = tv_kq_read_f16_le(blk);
        uint32_t scales_h = (uint32_t)blk[2u] | ((uint32_t)blk[3u] << 8u);
        const uint8_t* scales_l = blk + 4u;
        const uint8_t* qs = blk + 8u;
        uint32_t k_base = b * 256u;

        #pragma unroll
        for (uint32_t pair = 0u; pair < 4u; ++pair) {
            uint32_t ib = pair * 2u + sub_off;
            uint32_t ls_lo = ((uint32_t)scales_l[pair] >> (4u * sub_off)) & 0x0Fu;
            uint32_t ls_hi = ((scales_h >> (2u * ib)) & 0x03u) << 4u;
            int ls = (int)(ls_lo | ls_hi) - 32;
            float dl = d * (float)ls;

            uint8_t q = qs[ib * 16u + half_lane];
            float w_lo = tv_kq_iq4nl_val(q & 0x0Fu);
            float w_hi = tv_kq_iq4nl_val(q >> 4u);

            uint32_t idx_lo = k_base + ib * 32u + half_lane;
            uint32_t idx_hi = idx_lo + 16u;
            float sub = 0.0f;
            if (idx_lo < in_dim) sub = fmaf(w_lo, X[idx_lo], sub);
            if (idx_hi < in_dim) sub = fmaf(w_hi, X[idx_hi], sub);
            acc = fmaf(dl, sub, acc);
        }
    }
    return tv_kq_warp_sum(acc);
}

__device__ __forceinline__ float tv_dot_nvfp4_ggml(
    const float* __restrict__ X,
    const uint8_t* __restrict__ row_ptr,
    uint32_t blocks,
    uint32_t in_dim,
    uint32_t lane)
{
    uint32_t sub = lane >> 3u;
    uint32_t j = lane & 7u;
    float acc = 0.0f;
    for (uint32_t b = 0u; b < blocks; ++b) {
        const uint8_t* blk = row_ptr + (uint64_t)b * 36ULL;
        float sc = tv_kq_decode_ue4m3_scale(blk[sub]);
        uint8_t q = blk[4u + lane];
        float w_lo = tv_kq_nvfp4_val(q & 0x0Fu);
        float w_hi = tv_kq_nvfp4_val(q >> 4u);

        uint32_t k_lo = b * 64u + sub * 16u + j;
        uint32_t k_hi = k_lo + 8u;
        float sub_dot = 0.0f;
        if (k_lo < in_dim) sub_dot = fmaf(w_lo, X[k_lo], sub_dot);
        if (k_hi < in_dim) sub_dot = fmaf(w_hi, X[k_hi], sub_dot);
        acc = fmaf(sc, sub_dot, acc);
    }
    return tv_kq_warp_sum(acc);
}

__device__ __forceinline__ float tv_dot_f16_raw(
    const float* __restrict__ X,
    const uint8_t* __restrict__ row_ptr,
    uint32_t in_dim,
    uint32_t lane)
{
    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(row_ptr);
    float acc = 0.0f;
    for (uint32_t k = lane; k < in_dim; k += 32u) {
        acc = fmaf(tv_kq_f16_to_f32(w16[k]), X[k], acc);
    }
    return tv_kq_warp_sum(acc);
}

__device__ __forceinline__ float tv_dot_bf16_raw(
    const float* __restrict__ X,
    const uint8_t* __restrict__ row_ptr,
    uint32_t in_dim,
    uint32_t lane)
{
    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(row_ptr);
    float acc = 0.0f;
    for (uint32_t k = lane; k < in_dim; k += 32u) {
        acc = fmaf(tv_kq_bf16_to_f32(w16[k]), X[k], acc);
    }
    return tv_kq_warp_sum(acc);
}

__device__ __forceinline__ float tv_dot_f32_raw(
    const float* __restrict__ X,
    const uint8_t* __restrict__ row_ptr,
    uint32_t in_dim,
    uint32_t lane)
{
    const float* wf = reinterpret_cast<const float*>(row_ptr);
    float acc = 0.0f;
    for (uint32_t k = lane; k < in_dim; k += 32u) {
        acc = fmaf(wf[k], X[k], acc);
    }
    return tv_kq_warp_sum(acc);
}

__device__ __forceinline__ float tv_dispatch_row_dot(
    uint32_t ggml_type,
    const float* __restrict__ X,
    const uint8_t* __restrict__ row_ptr,
    uint32_t blocks,
    uint32_t in_dim,
    uint32_t lane)
{
    // GGML type codes: F32=0, F16=1, Q4_0=2, Q8_0=8, Q4_K=12, Q5_K=13, Q6_K=14, IQ4_XS=23, BF16=30, NVFP4=40
    if (ggml_type == 12u) return tv_dot_q4_k(X, row_ptr, blocks, in_dim, lane);
    if (ggml_type == 13u) return tv_dot_q5_k(X, row_ptr, blocks, in_dim, lane);
    if (ggml_type == 14u) return tv_dot_q6_k(X, row_ptr, blocks, in_dim, lane);
    if (ggml_type == 8u)  return tv_dot_q8_0(X, row_ptr, blocks, in_dim, lane);
    if (ggml_type == 23u) return tv_dot_iq4_xs(X, row_ptr, blocks, in_dim, lane);
    if (ggml_type == 40u) return tv_dot_nvfp4_ggml(X, row_ptr, blocks, in_dim, lane);
    if (ggml_type == 2u)  return tv_dot_q4_0(X, row_ptr, blocks, in_dim, lane);
    if (ggml_type == 1u)  return tv_dot_f16_raw(X, row_ptr, in_dim, lane);
    if (ggml_type == 30u) return tv_dot_bf16_raw(X, row_ptr, in_dim, lane);
    return tv_dot_f32_raw(X, row_ptr, in_dim, lane);
}

// 1. Unified 8-warp native GGML quantized GEMV with optional bias & optional residual add.
// grid = (ceil(out_dim / 8), 1, 1), block = (32, 8, 1).
extern "C" __global__ void tv_cuda_ggml_gemv(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ Bias,
    float* __restrict__ Out,
    uint32_t ggml_type,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t blocks_per_row,
    uint32_t row_bytes,
    uint32_t has_bias,
    uint32_t add_res)
{
    uint32_t lane = threadIdx.x;
    uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= out_dim) return;

    const uint8_t* row_ptr = W + (uint64_t)row * (uint64_t)row_bytes;
    float sum = tv_dispatch_row_dot(ggml_type, X, row_ptr, blocks_per_row, in_dim, lane);
    if (lane == 0u) {
        if (has_bias != 0u) sum += Bias[row];
        if (add_res != 0u) sum += Out[row];
        Out[row] = sum;
    }
}

// 2. Sparse Top-K MoE weighted-sum GEMV over 3D GGML expert slab [num_experts, out_dim, row_bytes].
// Computes Out[row] = sum_{slot=0..top_k-1} ExpertWeights[slot] * dot(W[ExpertIds[slot], row], X).
// grid = (ceil(out_dim / 8), 1, 1), block = (32, 8, 1).
extern "C" __global__ void tv_cuda_ggml_moe_topk_weighted(
    const float* __restrict__ X,
    const uint8_t* __restrict__ Slab,
    const uint32_t* __restrict__ ExpertIds,
    const float* __restrict__ ExpertWeights,
    float* __restrict__ Out,
    uint32_t ggml_type,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t blocks_per_row,
    uint32_t row_bytes,
    uint32_t top_k)
{
    uint32_t lane = threadIdx.x;
    uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= out_dim) return;

    uint64_t expert_bytes = (uint64_t)out_dim * (uint64_t)row_bytes;
    float total = 0.0f;
    for (uint32_t slot = 0u; slot < top_k; ++slot) {
        float w = ExpertWeights[slot];
        if (w == 0.0f) continue;
        uint32_t eid = ExpertIds[slot];
        const uint8_t* row_ptr = Slab + (uint64_t)eid * expert_bytes + (uint64_t)row * (uint64_t)row_bytes;
        float dot = tv_dispatch_row_dot(ggml_type, X, row_ptr, blocks_per_row, in_dim, lane);
        total = fmaf(w, dot, total);
    }
    if (lane == 0u) {
        Out[row] = total;
    }
}

// 3. Sparse Top-K MoE per-slot GEMV (for Inkling-2-Mini NVFP4 / Q5_K / Q8_0 / Q4_K slabs).
// Computes Out[slot, row] = ExpertScales[slot] * dot(W[ExpertIds[slot], row], X_slot).
// grid = (ceil(out_dim / 8), top_k, 1), block = (32, 8, 1).
extern "C" __global__ void tv_cuda_ggml_moe_topk_slots(
    const float* __restrict__ X,
    const uint8_t* __restrict__ Slab,
    const uint32_t* __restrict__ ExpertIds,
    const float* __restrict__ ExpertScales,
    float* __restrict__ Out,
    uint32_t ggml_type,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t blocks_per_row,
    uint32_t row_bytes,
    uint32_t top_k,
    uint32_t single_x)
{
    uint32_t lane = threadIdx.x;
    uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    uint32_t slot = blockIdx.y;
    if (row >= out_dim || slot >= top_k) return;

    uint32_t eid = ExpertIds[slot];
    uint64_t expert_bytes = (uint64_t)out_dim * (uint64_t)row_bytes;
    const uint8_t* row_ptr = Slab + (uint64_t)eid * expert_bytes + (uint64_t)row * (uint64_t)row_bytes;
    const float* x_ptr = (single_x != 0u) ? X : (X + (uint64_t)slot * (uint64_t)in_dim);
    float dot = tv_dispatch_row_dot(ggml_type, x_ptr, row_ptr, blocks_per_row, in_dim, lane);
    if (lane == 0u) {
        Out[(uint64_t)slot * (uint64_t)out_dim + row] = dot * ExpertScales[slot];
    }
}

// 4. Native GGML embedding row lookup (reads token_id from StepState[0] for CUDA Graph safety).
extern "C" __global__ void tv_cuda_ggml_embed_lookup(
    const uint8_t* __restrict__ Embed,
    float* __restrict__ Hidden,
    const uint32_t* __restrict__ StepState,
    uint32_t ggml_type,
    uint32_t vocab_size,
    uint32_t hidden_dim,
    uint32_t row_bytes)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= hidden_dim) return;

    uint32_t token_id = StepState[0];
    uint32_t row = (token_id < vocab_size) ? token_id : (vocab_size - 1u);
    const uint8_t* rptr = Embed + (uint64_t)row * (uint64_t)row_bytes;

    if (ggml_type == 1u) {
        const uint16_t* w16 = reinterpret_cast<const uint16_t*>(rptr);
        Hidden[gid] = tv_kq_f16_to_f32(w16[gid]);
    } else if (ggml_type == 30u) {
        const uint16_t* w16 = reinterpret_cast<const uint16_t*>(rptr);
        Hidden[gid] = tv_kq_bf16_to_f32(w16[gid]);
    } else if (ggml_type == 0u) {
        const float* wf = reinterpret_cast<const float*>(rptr);
        Hidden[gid] = wf[gid];
    } else if (ggml_type == 8u) {
        uint32_t b = gid >> 5u;
        uint32_t j = gid & 31u;
        const uint8_t* blk = rptr + (uint64_t)b * 34ULL;
        Hidden[gid] = tv_kq_read_f16_le(blk) * (float)((int8_t)blk[2u + j]);
    } else if (ggml_type == 12u) {
        uint32_t b = gid >> 8u;
        uint32_t off = gid & 255u;
        uint32_t chunk = off >> 6u;
        uint32_t rem = off & 63u;
        const uint8_t* blk = rptr + (uint64_t)b * 144ULL;
        float d = tv_kq_read_f16_le(blk);
        float dmin = tv_kq_read_f16_le(blk + 2u);
        uint8_t sc, m;
        uint32_t sub = chunk * 2u + (rem >= 32u ? 1u : 0u);
        tv_get_scale_min_k4(sub, blk + 4u, &sc, &m);
        uint8_t q = blk[16u + chunk * 32u + (rem & 31u)];
        float qv = (rem < 32u) ? (float)(q & 0x0Fu) : (float)(q >> 4u);
        Hidden[gid] = fmaf(d * (float)sc, qv, -(dmin * (float)m));
    } else if (ggml_type == 13u) {
        uint32_t b = gid >> 8u;
        uint32_t off = gid & 255u;
        uint32_t chunk = off >> 6u;
        uint32_t rem = off & 63u;
        uint32_t lane = rem & 31u;
        const uint8_t* blk = rptr + (uint64_t)b * 176ULL;
        float d = tv_kq_read_f16_le(blk);
        float dmin = tv_kq_read_f16_le(blk + 2u);
        uint8_t sc, m;
        uint32_t sub = chunk * 2u + (rem >= 32u ? 1u : 0u);
        tv_get_scale_min_k4(sub, blk + 4u, &sc, &m);
        uint8_t qh_b = blk[16u + lane];
        uint8_t q = blk[48u + chunk * 32u + lane];
        uint32_t bit = 1u << sub;
        float qv = (float)(((rem < 32u) ? (q & 0x0Fu) : (q >> 4u)) + (((qh_b & bit) != 0u) ? 16u : 0u));
        Hidden[gid] = fmaf(d * (float)sc, qv, -(dmin * (float)m));
    } else if (ggml_type == 14u) {
        uint32_t b = gid >> 8u;
        uint32_t off = gid & 255u;
        uint32_t half_idx = off >> 7u;
        uint32_t h_off = off & 127u;
        uint32_t quad = h_off >> 5u;
        uint32_t lane = h_off & 31u;
        const uint8_t* blk = rptr + (uint64_t)b * 210ULL;
        const uint8_t* ql = blk + half_idx * 64u;
        const uint8_t* qh = blk + 128u + half_idx * 32u;
        const uint8_t* sc = blk + 192u + half_idx * 8u;
        float d = tv_kq_read_f16_le(blk + 208u);
        uint8_t ql_b = ((quad & 1u) == 0u) ? ql[lane] : ql[lane + 32u];
        uint32_t low4 = (quad < 2u) ? (uint32_t)(ql_b & 0x0Fu) : (uint32_t)(ql_b >> 4u);
        uint32_t hi2 = ((uint32_t)qh[lane] >> (quad * 2u)) & 3u;
        int qv = (int)(low4 | (hi2 << 4u)) - 32;
        uint32_t is = (lane >> 4u) + quad * 2u;
        Hidden[gid] = d * (float)((int8_t)sc[is]) * (float)qv;
    } else if (ggml_type == 2u) {
        uint32_t b = gid >> 5u;
        uint32_t j = gid & 31u;
        const uint8_t* blk = rptr + (uint64_t)b * 18ULL;
        float d = tv_kq_read_f16_le(blk);
        uint8_t p = blk[2u + (j & 15u)];
        int q = (j < 16u) ? ((int)(p & 0x0Fu) - 8) : ((int)(p >> 4u) - 8);
        Hidden[gid] = d * (float)q;
    } else {
        Hidden[gid] = 0.0f;
    }
}

// 5. Elementwise SwiGLU for single-token decode: Gate[i] = silu(Gate[i]) * Up[i].
extern "C" __global__ void tv_cuda_swiglu_1row(
    float* __restrict__ Gate,
    const float* __restrict__ Up,
    uint32_t n)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) {
        float g = Gate[gid];
        Gate[gid] = (g / (1.0f + expf(-g))) * Up[gid];
    }
}
"#;
