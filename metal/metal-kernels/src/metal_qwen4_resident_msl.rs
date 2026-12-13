//! Embedded Metal Shading Language (MSL 2.4/3.0) kernels for the single-command-buffer
//! GPU-resident Qwen4 engine (`MetalResidentQwen4Session`).
//!
//! Pure Metal 2.4/3.0 MSL only (no `bfloat`, no Apple9-only features; compatible with both
//! Apple M2 Max / Apple8 and Apple M5 Max GPUs).

#![allow(dead_code)]

/// Quantized SIMD-group GEMV and fused sparse Top-K MoE MSL kernels covering
/// `F32`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `Q3_K`, and `Q2_K`.
pub(crate) const MSL_QWEN4_QUANT_KERNELS: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Q4rGemvParams { uint in_dim; uint out_dim; uint blocks_per_row; uint _pad; };
struct Q4rMoeGateUpParams { uint in_dim; uint ffn_dim; uint blocks_per_row; uint top_k; };
struct Q4rMoeDownParams { uint in_dim; uint out_dim; uint blocks_per_row; uint top_k; };
struct Q4rHcDownSiluParams {
    uint in_dim; uint n_lo; uint n_inj; uint blocks_per_row;
    float inv_hc; uint _pad0; uint _pad1; uint _pad2;
};
struct Q4rHcUpMixParams {
    uint in_dim; uint hidden_size; uint hc_count; uint blocks_per_row;
    float inv_hc; uint _pad0; uint _pad1; uint _pad2;
};
struct Q4rGemvHcParams { uint in_dim; uint out_dim; uint blocks_per_row; uint hc_count; };
struct Q4rShexpDownHcParams {
    uint in_dim; uint out_dim; uint blocks_per_row; uint hc_count;
    uint top_k; uint _pad0; uint _pad1; uint _pad2;
};

constant char Q4R_KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

// All quantized block sizes (34, 84, 110, 136, 144, 176, 210) and f16 offsets are even.
inline float q4r_read_f16_le(device const uchar* p) { return float(*(device const half*)(p)); }
inline uint q4r_read_u32_le(device const uchar* p) {
    return uint(p[0u]) | (uint(p[1u]) << 8u) | (uint(p[2u]) << 16u) | (uint(p[3u]) << 24u);
}

inline void q4r_unpack_k4_scales(
    device const uchar* blk, thread uint& sc_lo, thread uint& sc_hi, thread uint& m_lo, thread uint& m_hi)
{
    device const uint* sp = (device const uint*)(blk + 4u);
    uint u0 = sp[0], u1 = sp[1], u2 = sp[2];
    sc_lo = u0 & 0x3F3F3F3Fu;
    m_lo  = u1 & 0x3F3F3F3Fu;
    sc_hi = (u2 & 0x0F0F0F0Fu) | ((u0 & 0xC0C0C0C0u) >> 2u);
    m_hi  = ((u2 >> 4u) & 0x0F0F0F0Fu) | ((u1 & 0xC0C0C0C0u) >> 2u);
}

inline float q4r_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float q4r_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

// Row dot-product primitives (32-lane SIMD-group cooperative)
inline float q4r_f32_row_dot(device const float* X, device const float* row_ptr, uint in_dim, uint lane) {
    float acc = 0.0f;
    if ((in_dim & 3u) == 0u) {
        uint k4 = in_dim >> 2u;
        device const float4* x4 = reinterpret_cast<device const float4*>(X);
        device const float4* w4 = reinterpret_cast<device const float4*>(row_ptr);
        float4 s4 = float4(0.0f);
        for (uint i = lane; i < k4; i += 32u) {
            s4 = fma(w4[i], x4[i], s4);
        }
        acc = (s4.x + s4.y) + (s4.z + s4.w);
    } else {
        for (uint i = lane; i < in_dim; i += 32u) {
            acc = fma(row_ptr[i], X[i], acc);
        }
    }
    return simd_sum(acc);
}

// Q8_0: 34 bytes per 32 weights (half d + 32 int8_t qs).
// Coalesced 4-lane-per-block (8 blocks per warp step): each lane processes
// 8 contiguous weights (2 x packed_char4) using only 8 FP32 registers for X.
inline float q4r_q8_0_row_dot(
    device const float* X,
    device const uchar* row_ptr,
    uint blocks,
    uint in_dim,
    uint lane)
{
    uint blk_in_warp = lane >> 2u;
    uint sub_q = lane & 3u;
    uint q_off = 2u + (sub_q << 3u);
    uint x_off = sub_q << 3u;
    float acc = 0.0f;
    for (uint b = blk_in_warp; b < blocks; b += 8u) {
        device const uchar* blk = row_ptr + ulong(b) * 34ul;
        uint k_base = b * 32u + x_off;
        float d = float(*(device const half*)(blk));
        if (k_base + 8u <= in_dim) {
            device const float4* xp = reinterpret_cast<device const float4*>(X + k_base);
            device const packed_char4* qv = reinterpret_cast<device const packed_char4*>(blk + q_off);
            float4 s4 = fma(float4(char4(qv[1])), xp[1], float4(char4(qv[0])) * xp[0]);
            acc = fma(d, (s4.x + s4.y) + (s4.z + s4.w), acc);
        } else {
            float sub = 0.0f;
            for (uint j = 0u; j < 8u; ++j) {
                uint idx = k_base + j;
                if (idx < in_dim) { sub = fma(float(as_type<char>(blk[q_off + j])), X[idx], sub); }
            }
            acc = fma(d, sub, acc);
        }
    }
    return simd_sum(acc);
}

inline float2 q4r_q8_0_row_dot2(
    device const float* X,
    device const uchar* r0,
    device const uchar* r1,
    uint blocks,
    uint in_dim,
    uint lane)
{
    uint blk_in_warp = lane >> 2u;
    uint sub_q = lane & 3u;
    uint q_off = 2u + (sub_q << 3u);
    uint x_off = sub_q << 3u;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint b = blk_in_warp; b < blocks; b += 8u) {
        ulong boff = ulong(b) * 34ul;
        device const uchar* b0 = r0 + boff;
        device const uchar* b1 = r1 + boff;
        uint k_base = b * 32u + x_off;
        float d0 = float(*(device const half*)(b0));
        float d1 = float(*(device const half*)(b1));
        if (k_base + 8u <= in_dim) {
            device const float4* xp = reinterpret_cast<device const float4*>(X + k_base);
            float4 xv0 = xp[0], xv1 = xp[1];
            device const packed_char4* q0 = reinterpret_cast<device const packed_char4*>(b0 + q_off);
            device const packed_char4* q1 = reinterpret_cast<device const packed_char4*>(b1 + q_off);
            float4 s0 = fma(float4(char4(q0[1])), xv1, float4(char4(q0[0])) * xv0);
            float4 s1 = fma(float4(char4(q1[1])), xv1, float4(char4(q1[0])) * xv0);
            acc0 = fma(d0, (s0.x + s0.y) + (s0.z + s0.w), acc0);
            acc1 = fma(d1, (s1.x + s1.y) + (s1.z + s1.w), acc1);
        } else {
            float s0 = 0.0f, s1 = 0.0f;
            for (uint j = 0u; j < 8u; ++j) {
                uint idx = k_base + j;
                if (idx < in_dim) {
                    float xv = X[idx];
                    s0 = fma(float(as_type<char>(b0[q_off + j])), xv, s0);
                    s1 = fma(float(as_type<char>(b1[q_off + j])), xv, s1);
                }
            }
            acc0 = fma(d0, s0, acc0);
            acc1 = fma(d1, s1, acc1);
        }
    }
    return float2(simd_sum(acc0), simd_sum(acc1));
}

// Q4_K: 144 bytes per 256 weights.
inline float q4r_q4_k_row_dot_nosum(
    device const float* X,
    device const uchar* row_ptr,
    uint blocks,
    uint in_dim,
    uint lane)
{
    float acc = 0.0f;
    for (uint b = 0u; b < blocks; ++b) {
        device const uchar* blk = row_ptr + ulong(b) * 144ul;
        float d = float(*(device const half*)(blk));
        float dmin = float(*(device const half*)(blk + 2u));
        uint sc_lo, sc_hi, m_lo, m_hi;
        q4r_unpack_k4_scales(blk, sc_lo, sc_hi, m_lo, m_hi);
        device const uchar* qs = blk + 16u;
        uint k_base = b * 256u;

        #pragma unroll
        for (uint chunk = 0u; chunk < 4u; ++chunk) {
            uint sc_w = (chunk < 2u) ? sc_lo : sc_hi;
            uint m_w  = (chunk < 2u) ? m_lo  : m_hi;
            uint sh = (chunk & 1u) * 16u;
            float d1 = d * float((sc_w >> sh) & 0xFFu);
            float min1 = dmin * float((m_w >> sh) & 0xFFu);
            float d2 = d * float((sc_w >> (sh + 8u)) & 0xFFu);
            float min2 = dmin * float((m_w >> (sh + 8u)) & 0xFFu);

            uchar q = qs[chunk * 32u + lane];
            uint idx_lo = k_base + chunk * 64u + lane;
            uint idx_hi = idx_lo + 32u;
            if (idx_lo < in_dim) { acc = fma(fma(d1, float(q & 0x0Fu), -min1), X[idx_lo], acc); }
            if (idx_hi < in_dim) { acc = fma(fma(d2, float(q >> 4u), -min2), X[idx_hi], acc); }
        }
    }
    return acc;
}

inline float q4r_q4_k_row_dot(device const float* X, device const uchar* row_ptr, uint blocks, uint in_dim, uint lane) {
    return simd_sum(q4r_q4_k_row_dot_nosum(X, row_ptr, blocks, in_dim, lane));
}

// Q5_K: 176 bytes per 256 weights.
inline float q4r_q5_k_row_dot_nosum(
    device const float* X,
    device const uchar* row_ptr,
    uint blocks,
    uint in_dim,
    uint lane)
{
    float acc = 0.0f;
    for (uint b = 0u; b < blocks; ++b) {
        device const uchar* blk = row_ptr + ulong(b) * 176ul;
        float d = float(*(device const half*)(blk));
        float dmin = float(*(device const half*)(blk + 2u));
        uint sc_lo, sc_hi, m_lo, m_hi;
        q4r_unpack_k4_scales(blk, sc_lo, sc_hi, m_lo, m_hi);
        uchar qh_byte = blk[16u + lane];
        device const uchar* qs = blk + 48u;
        uint k_base = b * 256u;

        #pragma unroll
        for (uint chunk = 0u; chunk < 4u; ++chunk) {
            uint sc_w = (chunk < 2u) ? sc_lo : sc_hi;
            uint m_w  = (chunk < 2u) ? m_lo  : m_hi;
            uint sh = (chunk & 1u) * 16u;
            float d1 = d * float((sc_w >> sh) & 0xFFu);
            float min1 = dmin * float((m_w >> sh) & 0xFFu);
            float d2 = d * float((sc_w >> (sh + 8u)) & 0xFFu);
            float min2 = dmin * float((m_w >> (sh + 8u)) & 0xFFu);

            uchar q = qs[chunk * 32u + lane];
            uint u1 = 1u << (chunk * 2u);
            uint u2 = u1 << 1u;
            float q_lo = float((q & 0x0Fu) + (((qh_byte & u1) != 0u) ? 16u : 0u));
            float q_hi = float((q >> 4u)   + (((qh_byte & u2) != 0u) ? 16u : 0u));

            uint idx_lo = k_base + chunk * 64u + lane;
            uint idx_hi = idx_lo + 32u;
            if (idx_lo < in_dim) { acc = fma(fma(d1, q_lo, -min1), X[idx_lo], acc); }
            if (idx_hi < in_dim) { acc = fma(fma(d2, q_hi, -min2), X[idx_hi], acc); }
        }
    }
    return acc;
}

inline float q4r_q5_k_row_dot(device const float* X, device const uchar* row_ptr, uint blocks, uint in_dim, uint lane) {
    return simd_sum(q4r_q5_k_row_dot_nosum(X, row_ptr, blocks, in_dim, lane));
}

// Q6_K: 210 bytes per 256 weights.
inline float q4r_q6_k_row_dot_nosum(
    device const float* X,
    device const uchar* row_ptr,
    uint blocks,
    uint in_dim,
    uint lane)
{
    uint is = lane >> 4u;
    float acc = 0.0f;
    for (uint b = 0u; b < blocks; ++b) {
        device const uchar* blk = row_ptr + ulong(b) * 210ul;
        device const uchar* ql_all = blk;
        device const uchar* qh_all = blk + 128u;
        device const uchar* sc_all = blk + 192u;
        float d = q4r_read_f16_le(blk + 208u);
        uint k_base = b * 256u;

        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            device const uchar* ql = ql_all + half_idx * 64u;
            device const uchar* qh = qh_all + half_idx * 32u;
            device const uchar* sc = sc_all + half_idx * 8u;
            uint h_base = k_base + half_idx * 128u;

            uchar ql_lo = ql[lane];
            uchar ql_hi = ql[lane + 32u];
            uchar qh_b = qh[lane];

            int q1 = int((ql_lo & 0x0Fu) | (((qh_b >> 0u) & 3u) << 4u)) - 32;
            int q2 = int((ql_hi & 0x0Fu) | (((qh_b >> 2u) & 3u) << 4u)) - 32;
            int q3 = int((ql_lo >> 4u)   | (((qh_b >> 4u) & 3u) << 4u)) - 32;
            int q4 = int((ql_hi >> 4u)   | (((qh_b >> 6u) & 3u) << 4u)) - 32;

            float s0 = float(as_type<char>(sc[is + 0u]));
            float s2 = float(as_type<char>(sc[is + 2u]));
            float s4 = float(as_type<char>(sc[is + 4u]));
            float s6 = float(as_type<char>(sc[is + 6u]));

            uint i0 = h_base + lane;
            uint i1 = i0 + 32u;
            uint i2 = i0 + 64u;
            uint i3 = i0 + 96u;

            float sub = 0.0f;
            if (i0 < in_dim) { sub = fma(s0 * float(q1), X[i0], sub); }
            if (i1 < in_dim) { sub = fma(s2 * float(q2), X[i1], sub); }
            if (i2 < in_dim) { sub = fma(s4 * float(q3), X[i2], sub); }
            if (i3 < in_dim) { sub = fma(s6 * float(q4), X[i3], sub); }
            acc = fma(d, sub, acc);
        }
    }
    return acc;
}

inline float q4r_q6_k_row_dot(device const float* X, device const uchar* row_ptr, uint blocks, uint in_dim, uint lane) {
    return simd_sum(q4r_q6_k_row_dot_nosum(X, row_ptr, blocks, in_dim, lane));
}

// IQ4_XS: 136 bytes per 256 weights.
inline float q4r_iq4_xs_row_dot_nosum(
    device const float* X,
    device const uchar* row_ptr,
    uint blocks,
    uint in_dim,
    uint lane)
{
    uint half_lane = lane & 15u;
    uint sub_off = lane >> 4u;
    float acc = 0.0f;

    for (uint b = 0u; b < blocks; ++b) {
        device const uchar* blk = row_ptr + ulong(b) * 136ul;
        float d = q4r_read_f16_le(blk);
        uint scales_h = uint(blk[2u]) | (uint(blk[3u]) << 8u);
        device const uchar* scales_l = blk + 4u;
        device const uchar* qs = blk + 8u;
        uint k_base = b * 256u;

        for (uint pair = 0u; pair < 4u; ++pair) {
            uint ib = pair * 2u + sub_off;
            uint ls_lo = (uint(scales_l[pair]) >> (4u * sub_off)) & 0x0Fu;
            uint ls_hi = ((scales_h >> (2u * ib)) & 0x03u) << 4u;
            int ls = int(ls_lo | ls_hi) - 32;
            float dl = d * float(ls);

            uchar q = qs[ib * 16u + half_lane];
            float w_lo = float(Q4R_KVALUES_IQ4NL[q & 0x0Fu]);
            float w_hi = float(Q4R_KVALUES_IQ4NL[q >> 4u]);

            uint idx_lo = k_base + ib * 32u + half_lane;
            uint idx_hi = idx_lo + 16u;
            if (idx_lo < in_dim) { acc = fma(dl * w_lo, X[idx_lo], acc); }
            if (idx_hi < in_dim) { acc = fma(dl * w_hi, X[idx_hi], acc); }
        }
    }
    return acc;
}

inline float q4r_iq4_xs_row_dot(device const float* X, device const uchar* row_ptr, uint blocks, uint in_dim, uint lane) {
    return simd_sum(q4r_iq4_xs_row_dot_nosum(X, row_ptr, blocks, in_dim, lane));
}

// Q3_K: 110 bytes per 256 weights.
inline float q4r_q3_k_row_dot(
    device const float* X,
    device const uchar* row_ptr,
    uint blocks,
    uint in_dim,
    uint lane)
{
    const uint kmask1 = 0x03030303u;
    const uint kmask2 = 0x0F0F0F0Fu;
    uint sub = lane >> 4u;
    float acc = 0.0f;

    for (uint b = 0u; b < blocks; ++b) {
        device const uchar* blk = row_ptr + ulong(b) * 110ul;
        uchar hm_byte = blk[lane];
        device const uchar* qs = blk + 32u;
        device const uchar* sc_raw = blk + 96u;
        float d_all = q4r_read_f16_le(blk + 108u);

        uint aux0_raw = q4r_read_u32_le(sc_raw);
        uint aux1_raw = q4r_read_u32_le(sc_raw + 4u);
        uint tmp = q4r_read_u32_le(sc_raw + 8u);

        uint aux[4];
        aux[0] = (aux0_raw & kmask2) | ((tmp & kmask1) << 4u);
        aux[1] = (aux1_raw & kmask2) | (((tmp >> 2u) & kmask1) << 4u);
        aux[2] = ((aux0_raw >> 4u) & kmask2) | (((tmp >> 4u) & kmask1) << 4u);
        aux[3] = ((aux1_raw >> 4u) & kmask2) | (((tmp >> 6u) & kmask1) << 4u);

        uint k_base = b * 256u;
        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            uchar q_byte = qs[half_idx * 32u + lane];
            uint h_base = k_base + half_idx * 128u;
            for (uint j = 0u; j < 4u; ++j) {
                uint is = half_idx * 8u + j * 2u + sub;
                uint sc_u = (aux[is >> 2u] >> ((is & 3u) * 8u)) & 0xFFu;
                float dl = d_all * float(int(sc_u) - 32);
                uint m = 1u << (half_idx * 4u + j);
                int q_val = int((uint(q_byte) >> (j * 2u)) & 0x03u)
                    - (((hm_byte & m) != 0u) ? 0 : 4);
                uint idx = h_base + j * 32u + lane;
                if (idx < in_dim) {
                    acc = fma(dl * float(q_val), X[idx], acc);
                }
            }
        }
    }
    return simd_sum(acc);
}

// Q2_K: 84 bytes per 256 weights.
inline float q4r_q2_k_row_dot(
    device const float* X,
    device const uchar* row_ptr,
    uint blocks,
    uint in_dim,
    uint lane)
{
    uint sub = lane >> 4u;
    float acc = 0.0f;

    for (uint b = 0u; b < blocks; ++b) {
        device const uchar* blk = row_ptr + ulong(b) * 84ul;
        device const uchar* scales = blk;
        device const uchar* qs = blk + 16u;
        float d = q4r_read_f16_le(blk + 80u);
        float dmin = q4r_read_f16_le(blk + 82u);
        uint k_base = b * 256u;

        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            uchar q_byte = qs[half_idx * 32u + lane];
            uint h_base = k_base + half_idx * 128u;
            for (uint j = 0u; j < 4u; ++j) {
                uchar sc = scales[half_idx * 8u + j * 2u + sub];
                float dl = d * float(sc & 0x0Fu);
                float ml = dmin * float(sc >> 4u);
                uint q_val = (uint(q_byte) >> (j * 2u)) & 0x03u;
                uint idx = h_base + j * 32u + lane;
                if (idx < in_dim) {
                    acc = fma(fma(dl, float(q_val), -ml), X[idx], acc);
                }
            }
        }
    }
    return simd_sum(acc);
}

// 2-row X-reuse vectorized dot helpers (nosum + simd_sum wrappers) for Q4_K/Q5_K/Q6_K/IQ4_XS.
inline float2 q4r_q4_k_row_dot2_nosum(
    device const float* X, device const uchar* row0_ptr, device const uchar* row1_ptr,
    uint blocks, uint in_dim, uint lane)
{
    if ((blocks & 1u) != 0u || (in_dim & 255u) != 0u) {
        return float2(q4r_q4_k_row_dot_nosum(X, row0_ptr, blocks, in_dim, lane),
                      q4r_q4_k_row_dot_nosum(X, row1_ptr, blocks, in_dim, lane));
    }
    uint hl2 = (lane & 15u) << 1u;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint b = lane >> 4u; b < blocks; b += 2u) {
        ulong boff = ulong(b) * 144ul;
        device const uchar* blk0 = row0_ptr + boff;
        device const uchar* blk1 = row1_ptr + boff;
        float d0 = float(*(device const half*)(blk0)), dmin0 = float(*(device const half*)(blk0 + 2u));
        float d1 = float(*(device const half*)(blk1)), dmin1 = float(*(device const half*)(blk1 + 2u));
        uint sc_lo0, sc_hi0, m_lo0, m_hi0, sc_lo1, sc_hi1, m_lo1, m_hi1;
        q4r_unpack_k4_scales(blk0, sc_lo0, sc_hi0, m_lo0, m_hi0);
        q4r_unpack_k4_scales(blk1, sc_lo1, sc_hi1, m_lo1, m_hi1);
        device const uchar* qs0 = blk0 + 16u + hl2;
        device const uchar* qs1 = blk1 + 16u + hl2;
        uint k_base = b * 256u + hl2;
        float bd0 = 0.0f, bm0 = 0.0f, bd1 = 0.0f, bm1 = 0.0f;
        #pragma unroll
        for (uint chunk = 0u; chunk < 4u; ++chunk) {
            uint idx_lo = k_base + chunk * 64u;
            float2 x_lo = *(device const float2*)(X + idx_lo);
            float2 x_hi = *(device const float2*)(X + idx_lo + 32u);
            float sx_lo = x_lo.x + x_lo.y, sx_hi = x_hi.x + x_hi.y;
            uint sh = (chunk & 1u) * 16u;
            uint sc_w0 = (chunk < 2u) ? sc_lo0 : sc_hi0, m_w0 = (chunk < 2u) ? m_lo0 : m_hi0;
            ushort q0 = *(device const ushort*)(qs0 + chunk * 32u);
            bd0 = fma(float((sc_w0 >> sh) & 0xFFu), fma(float((q0 >> 8u) & 0x0Fu), x_lo.y, float(q0 & 0x0Fu) * x_lo.x), bd0);
            bd0 = fma(float((sc_w0 >> (sh + 8u)) & 0xFFu), fma(float(q0 >> 12u), x_hi.y, float((q0 >> 4u) & 0x0Fu) * x_hi.x), bd0);
            bm0 = fma(float((m_w0 >> sh) & 0xFFu), sx_lo, fma(float((m_w0 >> (sh + 8u)) & 0xFFu), sx_hi, bm0));
            uint sc_w1 = (chunk < 2u) ? sc_lo1 : sc_hi1, m_w1 = (chunk < 2u) ? m_lo1 : m_hi1;
            ushort q1 = *(device const ushort*)(qs1 + chunk * 32u);
            bd1 = fma(float((sc_w1 >> sh) & 0xFFu), fma(float((q1 >> 8u) & 0x0Fu), x_lo.y, float(q1 & 0x0Fu) * x_lo.x), bd1);
            bd1 = fma(float((sc_w1 >> (sh + 8u)) & 0xFFu), fma(float(q1 >> 12u), x_hi.y, float((q1 >> 4u) & 0x0Fu) * x_hi.x), bd1);
            bm1 = fma(float((m_w1 >> sh) & 0xFFu), sx_lo, fma(float((m_w1 >> (sh + 8u)) & 0xFFu), sx_hi, bm1));
        }
        acc0 = fma(d0, bd0, fma(-dmin0, bm0, acc0));
        acc1 = fma(d1, bd1, fma(-dmin1, bm1, acc1));
    }
    return float2(acc0, acc1);
}

inline float2 q4r_q4_k_row_dot2(device const float* X, device const uchar* r0, device const uchar* r1, uint blocks, uint in_dim, uint lane) {
    float2 p = q4r_q4_k_row_dot2_nosum(X, r0, r1, blocks, in_dim, lane);
    return float2(simd_sum(p.x), simd_sum(p.y));
}

inline float2 q4r_q5_k_row_dot2_nosum(
    device const float* X, device const uchar* row0_ptr, device const uchar* row1_ptr,
    uint blocks, uint in_dim, uint lane)
{
    if ((blocks & 1u) != 0u || (in_dim & 255u) != 0u) {
        return float2(q4r_q5_k_row_dot_nosum(X, row0_ptr, blocks, in_dim, lane),
                      q4r_q5_k_row_dot_nosum(X, row1_ptr, blocks, in_dim, lane));
    }
    uint hl2 = (lane & 15u) << 1u;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint b = lane >> 4u; b < blocks; b += 2u) {
        ulong boff = ulong(b) * 176ul;
        device const uchar* blk0 = row0_ptr + boff;
        device const uchar* blk1 = row1_ptr + boff;
        float d0 = float(*(device const half*)(blk0)), dmin0 = float(*(device const half*)(blk0 + 2u));
        float d1 = float(*(device const half*)(blk1)), dmin1 = float(*(device const half*)(blk1 + 2u));
        uint sc_lo0, sc_hi0, m_lo0, m_hi0, sc_lo1, sc_hi1, m_lo1, m_hi1;
        q4r_unpack_k4_scales(blk0, sc_lo0, sc_hi0, m_lo0, m_hi0);
        q4r_unpack_k4_scales(blk1, sc_lo1, sc_hi1, m_lo1, m_hi1);
        uint qh0 = uint(*(device const ushort*)(blk0 + 16u + hl2));
        uint qh1 = uint(*(device const ushort*)(blk1 + 16u + hl2));
        device const uchar* qs0 = blk0 + 48u + hl2;
        device const uchar* qs1 = blk1 + 48u + hl2;
        uint k_base = b * 256u + hl2;
        float bd0 = 0.0f, bm0 = 0.0f, bd1 = 0.0f, bm1 = 0.0f;
        #pragma unroll
        for (uint chunk = 0u; chunk < 4u; ++chunk) {
            uint idx_lo = k_base + chunk * 64u;
            float2 x_lo = *(device const float2*)(X + idx_lo);
            float2 x_hi = *(device const float2*)(X + idx_lo + 32u);
            float sx_lo = x_lo.x + x_lo.y, sx_hi = x_hi.x + x_hi.y;
            uint sh = (chunk & 1u) * 16u, qhs = chunk * 2u;
            uint sc_w0 = (chunk < 2u) ? sc_lo0 : sc_hi0, m_w0 = (chunk < 2u) ? m_lo0 : m_hi0;
            ushort q0 = *(device const ushort*)(qs0 + chunk * 32u);
            float q0_l0 = float((q0 & 0x0Fu) | (((qh0 >> qhs) & 1u) << 4u));
            float q0_l1 = float(((q0 >> 8u) & 0x0Fu) | (((qh0 >> (qhs + 8u)) & 1u) << 4u));
            float q0_h0 = float(((q0 >> 4u) & 0x0Fu) | (((qh0 >> (qhs + 1u)) & 1u) << 4u));
            float q0_h1 = float((q0 >> 12u) | (((qh0 >> (qhs + 9u)) & 1u) << 4u));
            bd0 = fma(float((sc_w0 >> sh) & 0xFFu), fma(q0_l1, x_lo.y, q0_l0 * x_lo.x), bd0);
            bd0 = fma(float((sc_w0 >> (sh + 8u)) & 0xFFu), fma(q0_h1, x_hi.y, q0_h0 * x_hi.x), bd0);
            bm0 = fma(float((m_w0 >> sh) & 0xFFu), sx_lo, fma(float((m_w0 >> (sh + 8u)) & 0xFFu), sx_hi, bm0));
            uint sc_w1 = (chunk < 2u) ? sc_lo1 : sc_hi1, m_w1 = (chunk < 2u) ? m_lo1 : m_hi1;
            ushort q1 = *(device const ushort*)(qs1 + chunk * 32u);
            float q1_l0 = float((q1 & 0x0Fu) | (((qh1 >> qhs) & 1u) << 4u));
            float q1_l1 = float(((q1 >> 8u) & 0x0Fu) | (((qh1 >> (qhs + 8u)) & 1u) << 4u));
            float q1_h0 = float(((q1 >> 4u) & 0x0Fu) | (((qh1 >> (qhs + 1u)) & 1u) << 4u));
            float q1_h1 = float((q1 >> 12u) | (((qh1 >> (qhs + 9u)) & 1u) << 4u));
            bd1 = fma(float((sc_w1 >> sh) & 0xFFu), fma(q1_l1, x_lo.y, q1_l0 * x_lo.x), bd1);
            bd1 = fma(float((sc_w1 >> (sh + 8u)) & 0xFFu), fma(q1_h1, x_hi.y, q1_h0 * x_hi.x), bd1);
            bm1 = fma(float((m_w1 >> sh) & 0xFFu), sx_lo, fma(float((m_w1 >> (sh + 8u)) & 0xFFu), sx_hi, bm1));
        }
        acc0 = fma(d0, bd0, fma(-dmin0, bm0, acc0));
        acc1 = fma(d1, bd1, fma(-dmin1, bm1, acc1));
    }
    return float2(acc0, acc1);
}

inline float2 q4r_q5_k_row_dot2(device const float* X, device const uchar* r0, device const uchar* r1, uint blocks, uint in_dim, uint lane) {
    float2 p = q4r_q5_k_row_dot2_nosum(X, r0, r1, blocks, in_dim, lane);
    return float2(simd_sum(p.x), simd_sum(p.y));
}

inline float q4r_q6_k_half_dot2(
    device const uchar* blk, uint half_idx, uint hl2, uint is,
    float2 x0, float2 x1, float2 x2, float2 x3)
{
    device const uchar* ql = blk + half_idx * 64u + hl2;
    ushort qll = *(device const ushort*)(ql);
    ushort qlh = *(device const ushort*)(ql + 32u);
    ushort qhb = *(device const ushort*)(blk + 128u + half_idx * 32u + hl2);
    device const uchar* sc = blk + 192u + half_idx * 8u + is;
    float q1_0 = float(int((qll & 0x0Fu) | (((qhb >> 0u) & 3u) << 4u)) - 32);
    float q1_1 = float(int(((qll >> 8u) & 0x0Fu) | (((qhb >> 8u) & 3u) << 4u)) - 32);
    float q2_0 = float(int((qlh & 0x0Fu) | (((qhb >> 2u) & 3u) << 4u)) - 32);
    float q2_1 = float(int(((qlh >> 8u) & 0x0Fu) | (((qhb >> 10u) & 3u) << 4u)) - 32);
    float q3_0 = float(int(((qll >> 4u) & 0x0Fu) | (((qhb >> 4u) & 3u) << 4u)) - 32);
    float q3_1 = float(int((qll >> 12u) | (((qhb >> 12u) & 3u) << 4u)) - 32);
    float q4_0 = float(int(((qlh >> 4u) & 0x0Fu) | (((qhb >> 6u) & 3u) << 4u)) - 32);
    float q4_1 = float(int((qlh >> 12u) | (((qhb >> 14u) & 3u) << 4u)) - 32);
    float sub = float(as_type<char>(sc[0u])) * fma(q1_1, x0.y, q1_0 * x0.x);
    sub = fma(float(as_type<char>(sc[2u])), fma(q2_1, x1.y, q2_0 * x1.x), sub);
    sub = fma(float(as_type<char>(sc[4u])), fma(q3_1, x2.y, q3_0 * x2.x), sub);
    return fma(float(as_type<char>(sc[6u])), fma(q4_1, x3.y, q4_0 * x3.x), sub);
}

inline float2 q4r_q6_k_row_dot2_nosum(
    device const float* X, device const uchar* row0_ptr, device const uchar* row1_ptr,
    uint blocks, uint in_dim, uint lane)
{
    if ((blocks & 1u) != 0u || (in_dim & 255u) != 0u) {
        return float2(q4r_q6_k_row_dot_nosum(X, row0_ptr, blocks, in_dim, lane),
                      q4r_q6_k_row_dot_nosum(X, row1_ptr, blocks, in_dim, lane));
    }
    uint hl = lane & 15u, hl2 = hl << 1u, is = hl >> 3u;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint b = lane >> 4u; b < blocks; b += 2u) {
        ulong boff = ulong(b) * 210ul;
        device const uchar* blk0 = row0_ptr + boff;
        device const uchar* blk1 = row1_ptr + boff;
        float d0 = float(*(device const half*)(blk0 + 208u));
        float d1 = float(*(device const half*)(blk1 + 208u));
        uint k_base = b * 256u + hl2;
        #pragma unroll
        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            uint i0 = k_base + half_idx * 128u;
            float2 x0 = *(device const float2*)(X + i0);
            float2 x1 = *(device const float2*)(X + i0 + 32u);
            float2 x2 = *(device const float2*)(X + i0 + 64u);
            float2 x3 = *(device const float2*)(X + i0 + 96u);
            acc0 = fma(d0, q4r_q6_k_half_dot2(blk0, half_idx, hl2, is, x0, x1, x2, x3), acc0);
            acc1 = fma(d1, q4r_q6_k_half_dot2(blk1, half_idx, hl2, is, x0, x1, x2, x3), acc1);
        }
    }
    return float2(acc0, acc1);
}

inline float2 q4r_q6_k_row_dot2(device const float* X, device const uchar* r0, device const uchar* r1, uint blocks, uint in_dim, uint lane) {
    float2 p = q4r_q6_k_row_dot2_nosum(X, r0, r1, blocks, in_dim, lane);
    return float2(simd_sum(p.x), simd_sum(p.y));
}

inline float q4r_iq4_xs_u32_dot(uint q4, float4 x_lo, float4 x_hi, threadgroup const char* lut) {
    float4 wl = float4(
        float(lut[q4 & 0xFu]), float(lut[(q4 >> 8u) & 0xFu]),
        float(lut[(q4 >> 16u) & 0xFu]), float(lut[(q4 >> 24u) & 0xFu]));
    float4 wh = float4(
        float(lut[(q4 >> 4u) & 0xFu]), float(lut[(q4 >> 12u) & 0xFu]),
        float(lut[(q4 >> 20u) & 0xFu]), float(lut[q4 >> 28u]));
    float4 s = fma(wh, x_hi, wl * x_lo);
    return (s.x + s.y) + (s.z + s.w);
}

inline float2 q4r_iq4_xs_row_dot2_nosum(
    device const float* X, device const uchar* row0_ptr, device const uchar* row1_ptr,
    uint blocks, uint in_dim, uint lane, threadgroup const char* lut)
{
    if ((blocks & 7u) != 0u || (in_dim & 255u) != 0u) {
        return float2(q4r_iq4_xs_row_dot_nosum(X, row0_ptr, blocks, in_dim, lane),
                      q4r_iq4_xs_row_dot_nosum(X, row1_ptr, blocks, in_dim, lane));
    }
    uint q_byte = (lane & 3u) << 2u;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint b = lane >> 2u; b < blocks; b += 8u) {
        ulong boff = ulong(b) * 136ul;
        device const uchar* blk0 = row0_ptr + boff;
        device const uchar* blk1 = row1_ptr + boff;
        float d0 = float(*(device const half*)(blk0)), d1 = float(*(device const half*)(blk1));
        uint sh0 = uint(*(device const ushort*)(blk0 + 2u)), sh1 = uint(*(device const ushort*)(blk1 + 2u));
        uint sl0 = *(device const uint*)(blk0 + 4u), sl1 = *(device const uint*)(blk1 + 4u);
        device const uchar* qs0 = blk0 + 8u + q_byte;
        device const uchar* qs1 = blk1 + 8u + q_byte;
        uint k_base = b * 256u + q_byte;
        float ba0 = 0.0f, ba1 = 0.0f;
        #pragma unroll
        for (uint ib = 0u; ib < 8u; ++ib) {
            uint x_idx = k_base + ib * 32u;
            float4 x_lo = *(device const float4*)(X + x_idx);
            float4 x_hi = *(device const float4*)(X + x_idx + 16u);
            uint sl_sh = 4u * ib, sh_sh = 2u * ib;
            float ls0 = float(int(((sl0 >> sl_sh) & 0x0Fu) | (((sh0 >> sh_sh) & 0x03u) << 4u)) - 32);
            float ls1 = float(int(((sl1 >> sl_sh) & 0x0Fu) | (((sh1 >> sh_sh) & 0x03u) << 4u)) - 32);
            ba0 = fma(ls0, q4r_iq4_xs_u32_dot(*(device const uint*)(qs0 + ib * 16u), x_lo, x_hi, lut), ba0);
            ba1 = fma(ls1, q4r_iq4_xs_u32_dot(*(device const uint*)(qs1 + ib * 16u), x_lo, x_hi, lut), ba1);
        }
        acc0 = fma(d0, ba0, acc0);
        acc1 = fma(d1, ba1, acc1);
    }
    return float2(acc0, acc1);
}

inline float2 q4r_iq4_xs_row_dot2(
    device const float* X, device const uchar* r0, device const uchar* r1,
    uint blocks, uint in_dim, uint lane, threadgroup const char* lut)
{
    float2 p = q4r_iq4_xs_row_dot2_nosum(X, r0, r1, blocks, in_dim, lane, lut);
    return float2(simd_sum(p.x), simd_sum(p.y));
}

// Standard 4-SIMD-group GEMV kernels + 2-row-per-SG vectorized Q8_0 GEMV

kernel void tv_q4r_gemv_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Q4rGemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.out_dim) { return; }
    float sum = q4r_f32_row_dot(X, W + ulong(row) * ulong(p.in_dim), p.in_dim, tptg.x);
    if (tptg.x == 0u) { Out[row] = sum; }
}

// 2 rows per SIMD-group, 2 SIMD-groups per threadgroup (4 rows/TG):
// grid = (ceil(out_dim/4), 1, 1), tg = (32, 2, 1).
kernel void tv_q4r_gemv_q8_0(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Q4rGemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row0 = (tgid.x * 2u + tptg.y) * 2u;
    if (row0 >= p.out_dim) { return; }
    uint lane = tptg.x;
    ulong row_bytes = ulong(p.blocks_per_row) * 34ul;
    if (row0 + 1u < p.out_dim) {
        device const uchar* r0 = W + ulong(row0) * row_bytes;
        float2 res = q4r_q8_0_row_dot2(X, r0, r0 + row_bytes, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) { Out[row0] = res.x; Out[row0 + 1u] = res.y; }
    } else {
        float sum = q4r_q8_0_row_dot(X, W + ulong(row0) * row_bytes, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) { Out[row0] = sum; }
    }
}

// Fused shared-expert gate + up + SwiGLU for Q8_0 (1 row per SIMD-group, 2 SGs/TG):
// grid = (ceil(out_dim/2), 1, 1), tg = (32, 2, 1).
kernel void tv_q4r_shexp_gate_up_swiglu_q8_0(
    device const float* X [[buffer(0)]],
    device const uchar* GateW [[buffer(1)]],
    device const uchar* UpW [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant Q4rGemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    ulong row_off = ulong(row) * ulong(p.blocks_per_row) * 34ul;
    float2 gu = q4r_q8_0_row_dot2(X, GateW + row_off, UpW + row_off, p.blocks_per_row, p.in_dim, tptg.x);
    if (tptg.x == 0u) { Out[row] = q4r_silu(gu.x) * gu.y; }
}

// Fused HC down_inject Q8_0 GEMV + scale(inv_hc) + SiLU for row < n_lo:
// grid = (ceil((n_lo + n_inj)/4), 1, 1), tg = (32, 2, 1).
kernel void tv_q4r_hc_down_inject_silu_q8_0(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* LoSilu [[buffer(2)]],
    device float* Inject [[buffer(3)]],
    constant Q4rHcDownSiluParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint total = p.n_lo + p.n_inj;
    uint row0 = (tgid.x * 2u + tptg.y) * 2u;
    if (row0 >= total) { return; }
    uint lane = tptg.x;
    ulong row_bytes = ulong(p.blocks_per_row) * 34ul;
    if (row0 + 1u < total) {
        device const uchar* r0 = W + ulong(row0) * row_bytes;
        float2 res = q4r_q8_0_row_dot2(X, r0, r0 + row_bytes, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) {
            float v0 = res.x * p.inv_hc, v1 = res.y * p.inv_hc;
            if (row0 < p.n_lo) { LoSilu[row0] = q4r_silu(v0); } else { Inject[row0 - p.n_lo] = v0; }
            uint r1 = row0 + 1u;
            if (r1 < p.n_lo) { LoSilu[r1] = q4r_silu(v1); } else { Inject[r1 - p.n_lo] = v1; }
        }
    } else {
        float sum = q4r_q8_0_row_dot(X, W + ulong(row0) * row_bytes, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) {
            float v = sum * p.inv_hc;
            if (row0 < p.n_lo) { LoSilu[row0] = q4r_silu(v); } else { Inject[row0 - p.n_lo] = v; }
        }
    }
}

// Fused HC up Q8_0 GEMV + sigmoid mix reduce directly into Cur[hidden_size]:
// grid = (ceil(hidden_size/4), 1, 1), tg = (32, 2, 1).
kernel void tv_q4r_hc_up_mix_reduce_q8_0(
    device const float* HcLoSilu [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device const float* HcXn [[buffer(2)]],
    device float* Cur [[buffer(3)]],
    constant Q4rHcUpMixParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint d0 = (tgid.x * 2u + tptg.y) * 2u;
    if (d0 >= p.hidden_size) { return; }
    uint lane = tptg.x;
    ulong row_bytes = ulong(p.blocks_per_row) * 34ul;
    ulong stream_bytes = ulong(p.hidden_size) * row_bytes;
    if (p.blocks_per_row == 8u && p.in_dim == 256u && d0 + 1u < p.hidden_size) {
        uint blk_in_warp = lane >> 2u, sub_q = lane & 3u;
        uint q_off = 2u + (sub_q << 3u), k_base = blk_in_warp * 32u + (sub_q << 3u);
        device const float4* xp = reinterpret_cast<device const float4*>(HcLoSilu + k_base);
        float4 xv0 = xp[0], xv1 = xp[1];
        ulong d_off = ulong(d0) * row_bytes + ulong(blk_in_warp) * 34ul;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint s = 0u; s < p.hc_count; ++s) {
            device const uchar* b0 = W + ulong(s) * stream_bytes + d_off;
            device const uchar* b1 = b0 + row_bytes;
            float ds0 = float(*(device const half*)(b0)), ds1 = float(*(device const half*)(b1));
            device const packed_char4* q0 = reinterpret_cast<device const packed_char4*>(b0 + q_off);
            device const packed_char4* q1 = reinterpret_cast<device const packed_char4*>(b1 + q_off);
            float4 s0 = fma(float4(char4(q0[1])), xv1, float4(char4(q0[0])) * xv0);
            float4 s1 = fma(float4(char4(q1[1])), xv1, float4(char4(q1[0])) * xv0);
            float g0 = simd_sum(ds0 * ((s0.x + s0.y) + (s0.z + s0.w)));
            float g1 = simd_sum(ds1 * ((s1.x + s1.y) + (s1.z + s1.w)));
            if (lane == 0u) {
                uint idx = s * p.hidden_size + d0;
                acc0 = fma(HcXn[idx], q4r_sigmoid(g0), acc0);
                acc1 = fma(HcXn[idx + 1u], q4r_sigmoid(g1), acc1);
            }
        }
        if (lane == 0u) { Cur[d0] = acc0 * p.inv_hc; Cur[d0 + 1u] = acc1 * p.inv_hc; }
    } else if (d0 + 1u < p.hidden_size) {
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint s = 0u; s < p.hc_count; ++s) {
            device const uchar* r0 = W + ulong(s) * stream_bytes + ulong(d0) * row_bytes;
            float2 g = q4r_q8_0_row_dot2(HcLoSilu, r0, r0 + row_bytes, p.blocks_per_row, p.in_dim, lane);
            if (lane == 0u) {
                uint idx = s * p.hidden_size + d0;
                acc0 = fma(HcXn[idx], q4r_sigmoid(g.x), acc0);
                acc1 = fma(HcXn[idx + 1u], q4r_sigmoid(g.y), acc1);
            }
        }
        if (lane == 0u) { Cur[d0] = acc0 * p.inv_hc; Cur[d0 + 1u] = acc1 * p.inv_hc; }
    } else {
        float acc = 0.0f;
        for (uint s = 0u; s < p.hc_count; ++s) {
            device const uchar* r0 = W + ulong(s) * stream_bytes + ulong(d0) * row_bytes;
            float g = q4r_q8_0_row_dot(HcLoSilu, r0, p.blocks_per_row, p.in_dim, lane);
            if (lane == 0u) { acc = fma(HcXn[s * p.hidden_size + d0], q4r_sigmoid(g), acc); }
        }
        if (lane == 0u) { Cur[d0] = acc * p.inv_hc; }
    }
}

// Fused Q8_0 output projection + HC residual combine:
// grid = (ceil(out_dim/4), 1, 1), tg = (32, 2, 1).
kernel void tv_q4r_gemv_q8_0_hc_combine(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device const float* Inject [[buffer(2)]],
    device float* ResHc [[buffer(3)]],
    constant Q4rGemvHcParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row0 = (tgid.x * 2u + tptg.y) * 2u;
    if (row0 >= p.out_dim) { return; }
    uint lane = tptg.x;
    ulong row_bytes = ulong(p.blocks_per_row) * 34ul;
    if (row0 + 1u < p.out_dim) {
        device const uchar* r0 = W + ulong(row0) * row_bytes;
        float2 res = q4r_q8_0_row_dot2(X, r0, r0 + row_bytes, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) {
            for (uint s = 0u; s < p.hc_count; ++s) {
                float w = 2.0f * q4r_sigmoid(Inject[s]);
                uint base = s * p.out_dim + row0;
                ResHc[base] = fma(w, res.x, ResHc[base]);
                ResHc[base + 1u] = fma(w, res.y, ResHc[base + 1u]);
            }
        }
    } else {
        float sum = q4r_q8_0_row_dot(X, W + ulong(row0) * row_bytes, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) {
            for (uint s = 0u; s < p.hc_count; ++s) {
                float w = 2.0f * q4r_sigmoid(Inject[s]);
                uint idx = s * p.out_dim + row0;
                ResHc[idx] = fma(w, sum, ResHc[idx]);
            }
        }
    }
}

// Fused shared-expert Q8_0 down + gated add with MoE FfnOut + HC residual combine:
// grid = (ceil(out_dim/4), 1, 1), tg = (32, 2, 1).
kernel void tv_q4r_shexp_down_ffn_combine_q8_0(
    device const float* ShexpHidden [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device const float* FfnOut [[buffer(2)]],
    device const float* TopWeights [[buffer(3)]],
    device const float* Inject [[buffer(4)]],
    device float* ResHc [[buffer(5)]],
    constant Q4rShexpDownHcParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row0 = (tgid.x * 2u + tptg.y) * 2u;
    if (row0 >= p.out_dim) { return; }
    uint lane = tptg.x;
    ulong row_bytes = ulong(p.blocks_per_row) * 34ul;
    if (row0 + 1u < p.out_dim) {
        device const uchar* r0 = W + ulong(row0) * row_bytes;
        float2 sh = q4r_q8_0_row_dot2(ShexpHidden, r0, r0 + row_bytes, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) {
            float scale = TopWeights[p.top_k];
            float t0 = fma(scale, sh.x, FfnOut[row0]);
            float t1 = fma(scale, sh.y, FfnOut[row0 + 1u]);
            for (uint s = 0u; s < p.hc_count; ++s) {
                float w = 2.0f * q4r_sigmoid(Inject[s]);
                uint base = s * p.out_dim + row0;
                ResHc[base] = fma(w, t0, ResHc[base]);
                ResHc[base + 1u] = fma(w, t1, ResHc[base + 1u]);
            }
        }
    } else {
        float sh = q4r_q8_0_row_dot(ShexpHidden, W + ulong(row0) * row_bytes, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) {
            float scale = TopWeights[p.top_k];
            float t0 = fma(scale, sh, FfnOut[row0]);
            for (uint s = 0u; s < p.hc_count; ++s) {
                float w = 2.0f * q4r_sigmoid(Inject[s]);
                uint idx = s * p.out_dim + row0;
                ResHc[idx] = fma(w, t0, ResHc[idx]);
            }
        }
    }
}

#define DEFINE_Q4R_GEMV_KERNEL(NAME, DOT_FN, BLK_BYTES) \
kernel void NAME( \
    device const float* X [[buffer(0)]], \
    device const uchar* W [[buffer(1)]], \
    device float* Out [[buffer(2)]], \
    constant Q4rGemvParams& p [[buffer(3)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 tptg [[thread_position_in_threadgroup]]) \
{ \
    uint row = tgid.x * 4u + tptg.y; \
    if (row >= p.out_dim) { return; } \
    ulong row_off = ulong(row) * ulong(p.blocks_per_row) * ulong(BLK_BYTES); \
    float sum = DOT_FN(X, W + row_off, p.blocks_per_row, p.in_dim, tptg.x); \
    if (tptg.x == 0u) { Out[row] = sum; } \
}

DEFINE_Q4R_GEMV_KERNEL(tv_q4r_gemv_q4_k,   q4r_q4_k_row_dot,   144u)
DEFINE_Q4R_GEMV_KERNEL(tv_q4r_gemv_q6_k,   q4r_q6_k_row_dot,   210u)
DEFINE_Q4R_GEMV_KERNEL(tv_q4r_gemv_iq4_xs, q4r_iq4_xs_row_dot, 136u)
DEFINE_Q4R_GEMV_KERNEL(tv_q4r_gemv_q3_k,   q4r_q3_k_row_dot,   110u)
DEFINE_Q4R_GEMV_KERNEL(tv_q4r_gemv_q2_k,   q4r_q2_k_row_dot,   84u)

// 2-row-per-SIMD-group Q5_K GEMV (4 rows/TG): grid = (ceil(out_dim/4), 1, 1), tg = (32, 2, 1).
kernel void tv_q4r_gemv_q5_k(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Q4rGemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row0 = (tgid.x * 2u + tptg.y) * 2u;
    if (row0 >= p.out_dim) { return; }
    uint lane = tptg.x;
    ulong row_bytes = ulong(p.blocks_per_row) * 176ul;
    if (row0 + 1u < p.out_dim) {
        device const uchar* r0 = W + ulong(row0) * row_bytes;
        float2 res = q4r_q5_k_row_dot2(X, r0, r0 + row_bytes, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) { Out[row0] = res.x; Out[row0 + 1u] = res.y; }
    } else {
        float sum = q4r_q5_k_row_dot(X, W + ulong(row0) * row_bytes, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) { Out[row0] = sum; }
    }
}

// Fused Top-K MoE Gate + Up + SwiGLU: grid=(ceil(ffn_dim/2), top_k, 1), tg=(32, 2, 1)

kernel void tv_q4r_moe_gate_up_swiglu_f32(
    device const float* X [[buffer(0)]],
    device const float* GateSlab [[buffer(1)]],
    device const float* UpSlab [[buffer(2)]],
    device const uint* TopIds [[buffer(3)]],
    device float* MoeHidden [[buffer(4)]],
    constant Q4rMoeGateUpParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    uint slot = tgid.y;
    if (row >= p.ffn_dim || slot >= p.top_k) { return; }
    uint eid = TopIds[slot];
    ulong row_off = (ulong(eid) * ulong(p.ffn_dim) + ulong(row)) * ulong(p.in_dim);
    float g = q4r_f32_row_dot(X, GateSlab + row_off, p.in_dim, tptg.x);
    float u = q4r_f32_row_dot(X, UpSlab + row_off, p.in_dim, tptg.x);
    if (tptg.x == 0u) {
        MoeHidden[slot * p.ffn_dim + row] = q4r_silu(g) * u;
    }
}

#define DEFINE_Q4R_MOE_GATE_UP_KERNEL(NAME, DOT_FN, BLK_BYTES) \
kernel void NAME( \
    device const float* X [[buffer(0)]], \
    device const uchar* GateSlab [[buffer(1)]], \
    device const uchar* UpSlab [[buffer(2)]], \
    device const uint* TopIds [[buffer(3)]], \
    device float* MoeHidden [[buffer(4)]], \
    constant Q4rMoeGateUpParams& p [[buffer(5)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 tptg [[thread_position_in_threadgroup]]) \
{ \
    uint row = tgid.x * 2u + tptg.y; \
    uint slot = tgid.y; \
    if (row >= p.ffn_dim || slot >= p.top_k) { return; } \
    uint eid = TopIds[slot]; \
    ulong row_bytes = ulong(p.blocks_per_row) * ulong(BLK_BYTES); \
    ulong row_off = (ulong(eid) * ulong(p.ffn_dim) + ulong(row)) * row_bytes; \
    float g = DOT_FN(X, GateSlab + row_off, p.blocks_per_row, p.in_dim, tptg.x); \
    float u = DOT_FN(X, UpSlab + row_off, p.blocks_per_row, p.in_dim, tptg.x); \
    if (tptg.x == 0u) { \
        MoeHidden[slot * p.ffn_dim + row] = q4r_silu(g) * u; \
    } \
}

#define DEFINE_Q4R_MOE_GATE_UP_DOT2_KERNEL(NAME, DOT2_FN, BLK_BYTES) \
kernel void NAME( \
    device const float* X [[buffer(0)]], \
    device const uchar* GateSlab [[buffer(1)]], \
    device const uchar* UpSlab [[buffer(2)]], \
    device const uint* TopIds [[buffer(3)]], \
    device float* MoeHidden [[buffer(4)]], \
    constant Q4rMoeGateUpParams& p [[buffer(5)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 tptg [[thread_position_in_threadgroup]]) \
{ \
    uint row = tgid.x * 2u + tptg.y; \
    uint slot = tgid.y; \
    if (row >= p.ffn_dim || slot >= p.top_k) { return; } \
    uint eid = TopIds[slot]; \
    ulong row_bytes = ulong(p.blocks_per_row) * ulong(BLK_BYTES); \
    ulong row_off = (ulong(eid) * ulong(p.ffn_dim) + ulong(row)) * row_bytes; \
    float2 gu = DOT2_FN(X, GateSlab + row_off, UpSlab + row_off, p.blocks_per_row, p.in_dim, tptg.x); \
    if (tptg.x == 0u) { \
        MoeHidden[slot * p.ffn_dim + row] = q4r_silu(gu.x) * gu.y; \
    } \
}

DEFINE_Q4R_MOE_GATE_UP_DOT2_KERNEL(tv_q4r_moe_gate_up_swiglu_q8_0,   q4r_q8_0_row_dot2,   34u)
DEFINE_Q4R_MOE_GATE_UP_DOT2_KERNEL(tv_q4r_moe_gate_up_swiglu_q4_k,   q4r_q4_k_row_dot2,   144u)
DEFINE_Q4R_MOE_GATE_UP_DOT2_KERNEL(tv_q4r_moe_gate_up_swiglu_q5_k,   q4r_q5_k_row_dot2,   176u)
DEFINE_Q4R_MOE_GATE_UP_DOT2_KERNEL(tv_q4r_moe_gate_up_swiglu_q6_k,   q4r_q6_k_row_dot2,   210u)
kernel void tv_q4r_moe_gate_up_swiglu_iq4_xs(
    device const float* X [[buffer(0)]], device const uchar* GateSlab [[buffer(1)]],
    device const uchar* UpSlab [[buffer(2)]], device const uint* TopIds [[buffer(3)]],
    device float* MoeHidden [[buffer(4)]], constant Q4rMoeGateUpParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 tptg [[thread_position_in_threadgroup]])
{
    threadgroup char tg_lut[16];
    if (tptg.y == 0u && tptg.x < 16u) { tg_lut[tptg.x] = Q4R_KVALUES_IQ4NL[tptg.x]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row = tgid.x * 2u + tptg.y, slot = tgid.y;
    if (row >= p.ffn_dim || slot >= p.top_k) { return; }
    uint eid = TopIds[slot];
    ulong row_off = (ulong(eid) * ulong(p.ffn_dim) + ulong(row)) * ulong(p.blocks_per_row) * 136ul;
    float2 gu = q4r_iq4_xs_row_dot2(X, GateSlab + row_off, UpSlab + row_off, p.blocks_per_row, p.in_dim, tptg.x, tg_lut);
    if (tptg.x == 0u) { MoeHidden[slot * p.ffn_dim + row] = q4r_silu(gu.x) * gu.y; }
}
DEFINE_Q4R_MOE_GATE_UP_KERNEL(tv_q4r_moe_gate_up_swiglu_q3_k,        q4r_q3_k_row_dot,    110u)
DEFINE_Q4R_MOE_GATE_UP_KERNEL(tv_q4r_moe_gate_up_swiglu_q2_k,        q4r_q2_k_row_dot,    84u)

// Separate Top-K MoE single projection (fallback when gate_exps.kind != up_exps.kind).
kernel void tv_q4r_moe_proj_f32(
    device const float* X [[buffer(0)]],
    device const float* Slab [[buffer(1)]],
    device const uint* TopIds [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant Q4rMoeGateUpParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 4u + tptg.y;
    uint slot = tgid.y;
    if (row >= p.ffn_dim || slot >= p.top_k) { return; }
    uint eid = TopIds[slot];
    ulong row_off = (ulong(eid) * ulong(p.ffn_dim) + ulong(row)) * ulong(p.in_dim);
    float val = q4r_f32_row_dot(X, Slab + row_off, p.in_dim, tptg.x);
    if (tptg.x == 0u) { Out[slot * p.ffn_dim + row] = val; }
}

#define DEFINE_Q4R_MOE_PROJ_KERNEL(NAME, DOT_FN, BLK_BYTES) \
kernel void NAME( \
    device const float* X [[buffer(0)]], \
    device const uchar* Slab [[buffer(1)]], \
    device const uint* TopIds [[buffer(2)]], \
    device float* Out [[buffer(3)]], \
    constant Q4rMoeGateUpParams& p [[buffer(4)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 tptg [[thread_position_in_threadgroup]]) \
{ \
    uint row = tgid.x * 4u + tptg.y; \
    uint slot = tgid.y; \
    if (row >= p.ffn_dim || slot >= p.top_k) { return; } \
    uint eid = TopIds[slot]; \
    ulong row_bytes = ulong(p.blocks_per_row) * ulong(BLK_BYTES); \
    ulong row_off = (ulong(eid) * ulong(p.ffn_dim) + ulong(row)) * row_bytes; \
    float val = DOT_FN(X, Slab + row_off, p.blocks_per_row, p.in_dim, tptg.x); \
    if (tptg.x == 0u) { Out[slot * p.ffn_dim + row] = val; } \
}

DEFINE_Q4R_MOE_PROJ_KERNEL(tv_q4r_moe_proj_q8_0,   q4r_q8_0_row_dot,   34u)
DEFINE_Q4R_MOE_PROJ_KERNEL(tv_q4r_moe_proj_q4_k,   q4r_q4_k_row_dot,   144u)
DEFINE_Q4R_MOE_PROJ_KERNEL(tv_q4r_moe_proj_q5_k,   q4r_q5_k_row_dot,   176u)
DEFINE_Q4R_MOE_PROJ_KERNEL(tv_q4r_moe_proj_q6_k,   q4r_q6_k_row_dot,   210u)
DEFINE_Q4R_MOE_PROJ_KERNEL(tv_q4r_moe_proj_iq4_xs, q4r_iq4_xs_row_dot, 136u)
DEFINE_Q4R_MOE_PROJ_KERNEL(tv_q4r_moe_proj_q3_k,   q4r_q3_k_row_dot,   110u)
DEFINE_Q4R_MOE_PROJ_KERNEL(tv_q4r_moe_proj_q2_k,   q4r_q2_k_row_dot,   84u)

// Fused Top-K MoE Down weighted sum (with optional fused shared-expert add + HC combine when
// `hc_count = p.top_k >> 16 > 0`): grid=(ceil(out_dim/4), 1, 1), tg=(32, 4 or 2, 1).
inline void q4r_moe_down_store1(
    uint row, uint out_dim, uint top_k, uint hc_count, float total,
    device const float* TopWeights, device float* Out,
    device const float* ShexpOut, device const float* HcInject, device float* ResHc)
{
    if (hc_count > 0u) {
        float t0 = fma(TopWeights[top_k], ShexpOut[row], total);
        for (uint s = 0u; s < hc_count; ++s) {
            uint idx = s * out_dim + row;
            ResHc[idx] = fma(2.0f * q4r_sigmoid(HcInject[s]), t0, ResHc[idx]);
        }
    } else { Out[row] = total; }
}
inline void q4r_moe_down_store2(
    uint row0, uint out_dim, uint top_k, uint hc_count, float total0, float total1,
    device const float* TopWeights, device float* Out,
    device const float* ShexpOut, device const float* HcInject, device float* ResHc)
{
    if (hc_count > 0u) {
        float scale = TopWeights[top_k];
        float t0 = fma(scale, ShexpOut[row0], total0), t1 = fma(scale, ShexpOut[row0 + 1u], total1);
        for (uint s = 0u; s < hc_count; ++s) {
            float w = 2.0f * q4r_sigmoid(HcInject[s]);
            uint base = s * out_dim + row0;
            ResHc[base] = fma(w, t0, ResHc[base]);
            ResHc[base + 1u] = fma(w, t1, ResHc[base + 1u]);
        }
    } else { Out[row0] = total0; Out[row0 + 1u] = total1; }
}

kernel void tv_q4r_moe_down_sum_f32(
    device const float* MoeHidden [[buffer(0)]], device const float* DownSlab [[buffer(1)]],
    device const uint* TopIds [[buffer(2)]], device const float* TopWeights [[buffer(3)]],
    device float* Out [[buffer(4)]], device const float* ShexpOut [[buffer(5)]],
    device const float* HcInject [[buffer(6)]], device float* ResHc [[buffer(7)]],
    constant Q4rMoeDownParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.out_dim) { return; }
    uint top_k = p.top_k & 0xFFFFu, hc_count = p.top_k >> 16u;
    float total = 0.0f;
    for (uint slot = 0u; slot < top_k; ++slot) {
        uint eid = TopIds[slot]; float w = TopWeights[slot];
        ulong row_off = (ulong(eid) * ulong(p.out_dim) + ulong(row)) * ulong(p.in_dim);
        float d = q4r_f32_row_dot(MoeHidden + slot * p.in_dim, DownSlab + row_off, p.in_dim, tptg.x);
        if (tptg.x == 0u) { total = fma(w, d, total); }
    }
    if (tptg.x == 0u) { q4r_moe_down_store1(row, p.out_dim, top_k, hc_count, total, TopWeights, Out, ShexpOut, HcInject, ResHc); }
}

#define DEFINE_Q4R_MOE_DOWN_KERNEL(NAME, DOT_FN, BLK_BYTES) \
kernel void NAME( \
    device const float* MoeHidden [[buffer(0)]], device const uchar* DownSlab [[buffer(1)]], \
    device const uint* TopIds [[buffer(2)]], device const float* TopWeights [[buffer(3)]], \
    device float* Out [[buffer(4)]], device const float* ShexpOut [[buffer(5)]], \
    device const float* HcInject [[buffer(6)]], device float* ResHc [[buffer(7)]], \
    constant Q4rMoeDownParams& p [[buffer(8)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint2 tptg [[thread_position_in_threadgroup]]) \
{ \
    uint row = tgid.x * 4u + tptg.y; \
    if (row >= p.out_dim) { return; } \
    uint top_k = p.top_k & 0xFFFFu, hc_count = p.top_k >> 16u; \
    ulong row_bytes = ulong(p.blocks_per_row) * ulong(BLK_BYTES), expert_bytes = ulong(p.out_dim) * row_bytes; \
    float total = 0.0f; \
    for (uint slot = 0u; slot < top_k; ++slot) { \
        uint eid = TopIds[slot]; float w = TopWeights[slot]; \
        ulong row_off = ulong(eid) * expert_bytes + ulong(row) * row_bytes; \
        float d = DOT_FN(MoeHidden + slot * p.in_dim, DownSlab + row_off, p.blocks_per_row, p.in_dim, tptg.x); \
        if (tptg.x == 0u) { total = fma(w, d, total); } \
    } \
    if (tptg.x == 0u) { q4r_moe_down_store1(row, p.out_dim, top_k, hc_count, total, TopWeights, Out, ShexpOut, HcInject, ResHc); } \
}

// 2-row-per-SIMD-group MoE Down weighted sum (deferred simd_sum) for Q4_K/Q5_K/Q6_K/IQ4_XS:
// grid = (ceil(out_dim/4), 1, 1), tg = (32, 2, 1).
#define DEFINE_Q4R_MOE_DOWN_2R_KERNEL(NAME, DOT1_FN, DOT2_NOSUM_FN, BLK_BYTES) \
kernel void NAME( \
    device const float* MoeHidden [[buffer(0)]], device const uchar* DownSlab [[buffer(1)]], \
    device const uint* TopIds [[buffer(2)]], device const float* TopWeights [[buffer(3)]], \
    device float* Out [[buffer(4)]], device const float* ShexpOut [[buffer(5)]], \
    device const float* HcInject [[buffer(6)]], device float* ResHc [[buffer(7)]], \
    constant Q4rMoeDownParams& p [[buffer(8)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint2 tptg [[thread_position_in_threadgroup]]) \
{ \
    uint row0 = (tgid.x * 2u + tptg.y) * 2u; \
    if (row0 >= p.out_dim) { return; } \
    uint top_k = p.top_k & 0xFFFFu, hc_count = p.top_k >> 16u; \
    ulong row_bytes = ulong(p.blocks_per_row) * ulong(BLK_BYTES), expert_bytes = ulong(p.out_dim) * row_bytes; \
    if (row0 + 1u < p.out_dim) { \
        float total0 = 0.0f, total1 = 0.0f; \
        for (uint slot = 0u; slot < top_k; ++slot) { \
            uint eid = TopIds[slot]; float w = TopWeights[slot]; \
            ulong row_off = ulong(eid) * expert_bytes + ulong(row0) * row_bytes; \
            float2 part = DOT2_NOSUM_FN(MoeHidden + slot * p.in_dim, DownSlab + row_off, DownSlab + row_off + row_bytes, p.blocks_per_row, p.in_dim, tptg.x); \
            total0 = fma(w, part.x, total0); total1 = fma(w, part.y, total1); \
        } \
        total0 = simd_sum(total0); total1 = simd_sum(total1); \
        if (tptg.x == 0u) { q4r_moe_down_store2(row0, p.out_dim, top_k, hc_count, total0, total1, TopWeights, Out, ShexpOut, HcInject, ResHc); } \
    } else { \
        float total = 0.0f; \
        for (uint slot = 0u; slot < top_k; ++slot) { \
            uint eid = TopIds[slot]; float w = TopWeights[slot]; \
            ulong row_off = ulong(eid) * expert_bytes + ulong(row0) * row_bytes; \
            float d = DOT1_FN(MoeHidden + slot * p.in_dim, DownSlab + row_off, p.blocks_per_row, p.in_dim, tptg.x); \
            if (tptg.x == 0u) { total = fma(w, d, total); } \
        } \
        if (tptg.x == 0u) { q4r_moe_down_store1(row0, p.out_dim, top_k, hc_count, total, TopWeights, Out, ShexpOut, HcInject, ResHc); } \
    } \
}

DEFINE_Q4R_MOE_DOWN_KERNEL(tv_q4r_moe_down_sum_q8_0,      q4r_q8_0_row_dot,   34u)
DEFINE_Q4R_MOE_DOWN_2R_KERNEL(tv_q4r_moe_down_sum_q4_k,   q4r_q4_k_row_dot,   q4r_q4_k_row_dot2_nosum,   144u)
DEFINE_Q4R_MOE_DOWN_2R_KERNEL(tv_q4r_moe_down_sum_q5_k,   q4r_q5_k_row_dot,   q4r_q5_k_row_dot2_nosum,   176u)
DEFINE_Q4R_MOE_DOWN_2R_KERNEL(tv_q4r_moe_down_sum_q6_k,   q4r_q6_k_row_dot,   q4r_q6_k_row_dot2_nosum,   210u)
kernel void tv_q4r_moe_down_sum_iq4_xs(
    device const float* MoeHidden [[buffer(0)]], device const uchar* DownSlab [[buffer(1)]],
    device const uint* TopIds [[buffer(2)]], device const float* TopWeights [[buffer(3)]],
    device float* Out [[buffer(4)]], device const float* ShexpOut [[buffer(5)]],
    device const float* HcInject [[buffer(6)]], device float* ResHc [[buffer(7)]],
    constant Q4rMoeDownParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 tptg [[thread_position_in_threadgroup]])
{
    threadgroup char tg_lut[16];
    if (tptg.y == 0u && tptg.x < 16u) { tg_lut[tptg.x] = Q4R_KVALUES_IQ4NL[tptg.x]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row0 = (tgid.x * 2u + tptg.y) * 2u;
    if (row0 >= p.out_dim) { return; }
    uint top_k = p.top_k & 0xFFFFu, hc_count = p.top_k >> 16u;
    ulong row_bytes = ulong(p.blocks_per_row) * 136ul, expert_bytes = ulong(p.out_dim) * row_bytes;
    if (row0 + 1u < p.out_dim) {
        float total0 = 0.0f, total1 = 0.0f;
        for (uint slot = 0u; slot < top_k; ++slot) {
            uint eid = TopIds[slot]; float w = TopWeights[slot];
            ulong row_off = ulong(eid) * expert_bytes + ulong(row0) * row_bytes;
            float2 part = q4r_iq4_xs_row_dot2_nosum(
                MoeHidden + slot * p.in_dim, DownSlab + row_off, DownSlab + row_off + row_bytes,
                p.blocks_per_row, p.in_dim, tptg.x, tg_lut);
            total0 = fma(w, part.x, total0); total1 = fma(w, part.y, total1);
        }
        total0 = simd_sum(total0); total1 = simd_sum(total1);
        if (tptg.x == 0u) { q4r_moe_down_store2(row0, p.out_dim, top_k, hc_count, total0, total1, TopWeights, Out, ShexpOut, HcInject, ResHc); }
    } else {
        float total = 0.0f;
        for (uint slot = 0u; slot < top_k; ++slot) {
            uint eid = TopIds[slot]; float w = TopWeights[slot];
            ulong row_off = ulong(eid) * expert_bytes + ulong(row0) * row_bytes;
            float d = q4r_iq4_xs_row_dot(MoeHidden + slot * p.in_dim, DownSlab + row_off, p.blocks_per_row, p.in_dim, tptg.x);
            if (tptg.x == 0u) { total = fma(w, d, total); }
        }
        if (tptg.x == 0u) { q4r_moe_down_store1(row0, p.out_dim, top_k, hc_count, total, TopWeights, Out, ShexpOut, HcInject, ResHc); }
    }
}
DEFINE_Q4R_MOE_DOWN_KERNEL(tv_q4r_moe_down_sum_q3_k,      q4r_q3_k_row_dot,   110u)
DEFINE_Q4R_MOE_DOWN_KERNEL(tv_q4r_moe_down_sum_q2_k,      q4r_q2_k_row_dot,   84u)
"#;

/// Qwen4 architectural MSL kernels: Hyper-Connections, Layer-1 PLE, Gated DeltaNet,
/// Partial-RoPE GQA with FP16 KV cache, GPU-routed Top-K MoE, Shared Expert, and 2-stage Argmax.
pub(crate) const MSL_QWEN4_ARCH_KERNELS: &str = r#"
#include <metal_stdlib>
using namespace metal;

inline float q4a_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float q4a_silu(float x) { return x / (1.0f + exp(-x)); }

struct Q4aHcParams { uint hidden_size; uint hc_count; float eps; float inv_hc; };
struct Q4aHcScaleParams { uint n_lo; uint n_inj; float inv_hc; uint _pad; };

kernel void tv_q4r_broadcast_hc(
    device const float* TokenEmbd [[buffer(0)]],
    device float* ResHc [[buffer(1)]],
    constant Q4aHcParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.hc_count * p.hidden_size;
    if (gid >= total) { return; }
    uint d = gid % p.hidden_size;
    ResHc[gid] = TokenEmbd[d];
}

// Dispatched with hc_count threadgroups, 256 threads per threadgroup.
kernel void tv_q4r_hc_grouped_rmsnorm(
    device const float* ResHc [[buffer(0)]],
    device const float* NormW [[buffer(1)]],
    device float* HcXn [[buffer(2)]],
    constant Q4aHcParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (tgid >= p.hc_count) { return; }
    uint base = tgid * p.hidden_size;
    float sq = 0.0f;
    if ((p.hidden_size & 3u) == 0u) {
        uint n4 = p.hidden_size >> 2u;
        device const float4* r4 = reinterpret_cast<device const float4*>(ResHc + base);
        float4 s4 = float4(0.0f);
        for (uint i = tid; i < n4; i += tg_size) { float4 v = r4[i]; s4 = fma(v, v, s4); }
        sq = (s4.x + s4.y) + (s4.z + s4.w);
    } else {
        for (uint i = tid; i < p.hidden_size; i += tg_size) { float v = ResHc[base + i]; sq = fma(v, v, sq); }
    }
    uint n_sg = (tg_size + 31u) >> 5u;
    sq = simd_sum(sq);
    threadgroup float tg_red[32];
    if (lane == 0u) { tg_red[sg] = sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = simd_sum((tid < n_sg) ? tg_red[tid] : 0.0f);
    if (tid == 0u) { tg_red[0] = total_sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = rsqrt(tg_red[0] / float(p.hidden_size) + p.eps);
    if ((p.hidden_size & 3u) == 0u) {
        uint n4 = p.hidden_size >> 2u;
        device const float4* r4 = reinterpret_cast<device const float4*>(ResHc + base);
        device const float4* w4 = reinterpret_cast<device const float4*>(NormW + base);
        device float4* o4 = reinterpret_cast<device float4*>(HcXn + base);
        for (uint i = tid; i < n4; i += tg_size) { o4[i] = r4[i] * inv_rms * w4[i]; }
    } else {
        for (uint i = tid; i < p.hidden_size; i += tg_size) { HcXn[base + i] = ResHc[base + i] * inv_rms * NormW[base + i]; }
    }
}

kernel void tv_q4r_hc_scale_silu(
    device const float* LoInject [[buffer(0)]],
    device float* LoSilu [[buffer(1)]],
    device float* Inject [[buffer(2)]],
    constant Q4aHcScaleParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n_lo) {
        float v = LoInject[gid] * p.inv_hc;
        LoSilu[gid] = q4a_silu(v);
    } else if (gid < p.n_lo + p.n_inj) {
        Inject[gid - p.n_lo] = LoInject[gid] * p.inv_hc;
    }
}

kernel void tv_q4r_hc_mix_reduce(
    device const float* HcXn [[buffer(0)]],
    device const float* HcGate [[buffer(1)]],
    device float* Cur [[buffer(2)]],
    constant Q4aHcParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.hidden_size) { return; }
    float acc = 0.0f;
    for (uint s = 0u; s < p.hc_count; ++s) {
        uint idx = s * p.hidden_size + gid;
        acc = fma(HcXn[idx], q4a_sigmoid(HcGate[idx]), acc);
    }
    Cur[gid] = acc * p.inv_hc;
}

kernel void tv_q4r_hc_combine_add(
    device float* ResHc [[buffer(0)]],
    device const float* BlockOut [[buffer(1)]],
    device const float* Inject [[buffer(2)]],
    constant Q4aHcParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.hc_count * p.hidden_size;
    if (gid >= total) { return; }
    uint s = gid / p.hidden_size;
    uint d = gid - s * p.hidden_size;
    float w = 2.0f * q4a_sigmoid(Inject[s]);
    ResHc[gid] = fma(w, BlockOut[d], ResHc[gid]);
}

// 2) Per-Layer Embedding (PLE) kernels
struct Q4aPleConvParams {
    uint channels; uint kernel_size; uint dilation; uint hist_steps;
    uint step_idx; uint _pad0; uint _pad1; uint _pad2;
};

// Dispatched with hc_count threadgroups, 256 threads per threadgroup.
kernel void tv_q4r_ple_gate_and_norm(
    device const float* ResHc [[buffer(0)]], device const float* PleKeyOut [[buffer(1)]],
    device const float* PleValOut [[buffer(2)]], device const float* NormKey [[buffer(3)]],
    device const float* NormQuery [[buffer(4)]], device const float* NormConv [[buffer(5)]],
    device float* PleGated [[buffer(6)]], device float* PleNormed [[buffer(7)]],
    constant Q4aHcParams& p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]])
{
    if (tgid >= p.hc_count) { return; }
    uint n = p.hidden_size, base = tgid * n;
    threadgroup float tg_k[256];
    threadgroup float tg_q[256];
    float sq_k = 0.0f, sq_q = 0.0f;
    for (uint i = tid; i < n; i += tg_size) {
        float kv = PleKeyOut[base + i], qv = ResHc[base + i];
        sq_k = fma(kv, kv, sq_k);
        sq_q = fma(qv, qv, sq_q);
    }
    tg_k[tid] = sq_k; tg_q[tid] = sq_q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_k[tid] += tg_k[tid + s]; tg_q[tid] += tg_q[tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_k = rsqrt(tg_k[0] / float(n) + p.eps), inv_q = rsqrt(tg_q[0] / float(n) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float dot_acc = 0.0f;
    for (uint i = tid; i < n; i += tg_size) {
        dot_acc = fma(PleKeyOut[base + i] * inv_k * NormKey[base + i], ResHc[base + i] * inv_q * NormQuery[base + i], dot_acc);
    }
    tg_k[tid] = dot_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_k[tid] += tg_k[tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float s_val = tg_k[0] * rsqrt(float(n));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sgn = (s_val > 0.0f) ? 1.0f : ((s_val < 0.0f) ? -1.0f : 0.0f);
    float gate = q4a_sigmoid(sgn * sqrt(max(fabs(s_val), 1e-6f)));
    float sq_g = 0.0f;
    for (uint i = tid; i < n; i += tg_size) {
        float g = PleValOut[i] * gate;
        PleGated[base + i] = g;
        sq_g = fma(g, g, sq_g);
    }
    tg_k[tid] = sq_g;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_k[tid] += tg_k[tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_g = rsqrt(tg_k[0] / float(n) + p.eps);
    for (uint i = tid; i < n; i += tg_size) { PleNormed[base + i] = PleGated[base + i] * inv_g * NormConv[base + i]; }
}

kernel void tv_q4r_ple_dilated_conv_add(
    device float* ResHc [[buffer(0)]], device const float* PleGated [[buffer(1)]],
    device const float* PleNormed [[buffer(2)]], device const float* ConvW [[buffer(3)]],
    device float* ConvHist [[buffer(4)]], constant Q4aPleConvParams& p [[buffer(5)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= p.channels) { return; }
    uint k_max = p.kernel_size - 1u, w_base = c * p.kernel_size;
    float acc = 0.0f;
    if (p.hist_steps > 0u) {
        for (uint k = 0u; k < k_max; ++k) {
            uint lag = (k_max - k) * p.dilation;
            uint slot = (lag == p.hist_steps)
                ? (p.step_idx % p.hist_steps)
                : ((p.step_idx + p.hist_steps - (lag % p.hist_steps)) % p.hist_steps);
            acc = fma(ConvW[w_base + k], ConvHist[slot * p.channels + c], acc);
        }
    }
    float x_cur = PleNormed[c];
    acc = fma(ConvW[w_base + k_max], x_cur, acc);
    if (p.hist_steps > 0u) { ConvHist[(p.step_idx % p.hist_steps) * p.channels + c] = x_cur; }
    ResHc[c] += PleGated[c] + q4a_silu(acc);
}

// 3) Gated DeltaNet kernels (100% GPU-resident rolling conv1d + recurrent state)
kernel void tv_q4r_deltanet_conv1d_silu(
    device const float* QkvIn [[buffer(0)]], device const float* ConvW [[buffer(1)]],
    device float* ConvHist [[buffer(2)]], device float* QkvConvOut [[buffer(3)]],
    constant Q4aPleConvParams& p [[buffer(4)]], uint c [[thread_position_in_grid]])
{
    if (c >= p.channels) { return; }
    uint k_max = p.kernel_size - 1u, w_base = c * p.kernel_size;
    float acc = 0.0f;
    if (p.hist_steps > 0u) {
        for (uint k = 0u; k < k_max; ++k) {
            uint lag = (k_max - k) * p.dilation;
            uint slot = (lag == p.hist_steps)
                ? (p.step_idx % p.hist_steps)
                : ((p.step_idx + p.hist_steps - (lag % p.hist_steps)) % p.hist_steps);
            acc = fma(ConvW[w_base + k], ConvHist[slot * p.channels + c], acc);
        }
    }
    float x_cur = QkvIn[c];
    acc = fma(ConvW[w_base + k_max], x_cur, acc);
    if (p.hist_steps > 0u) { ConvHist[(p.step_idx % p.hist_steps) * p.channels + c] = x_cur; }
    QkvConvOut[c] = q4a_silu(acc);
}

struct Q4aDeltaNetParams {
    uint num_k_heads; uint num_v_heads; uint k_dim; uint v_dim;
    uint conv_channels; float eps; uint _pad0; uint _pad1;
};

// Dispatched with num_v_heads threadgroups, tg_size = 128 (or 256 if v_dim > 128).
// Fuses L2-norm(q, k) + state decay/delta/update + RMSNorm + sigmoid(z) gate.
kernel void tv_q4r_deltanet_fused_step_norm_gate(
    device const float* QkvConv [[buffer(0)]],
    device const float* QkvZ [[buffer(1)]],
    device const float* Ba [[buffer(2)]],
    device const float* SsmA [[buffer(3)]],
    device const float* DtBias [[buffer(4)]],
    device const float* SsmNorm [[buffer(5)]],
    device float* State [[buffer(6)]],
    device float* DnOut [[buffer(7)]],
    constant Q4aDeltaNetParams& p [[buffer(8)]],
    uint vh [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (vh >= p.num_v_heads) { return; }
    uint kh = vh % p.num_k_heads;
    uint k_total = p.num_k_heads * p.k_dim;
    uint q_base = kh * p.k_dim;
    uint k_base = k_total + kh * p.k_dim;
    uint v_base = 2u * k_total + vh * p.v_dim;
    uint z_base = p.conv_channels + vh * p.v_dim;

    threadgroup float tg_q[256];
    threadgroup float tg_k[256];
    threadgroup float tg_out[256];
    threadgroup float tg_red0[256];
    threadgroup float tg_red1[256];

    float sq_q = 0.0f;
    float sq_k = 0.0f;
    for (uint i = tid; i < p.k_dim; i += tg_size) {
        float qv = QkvConv[q_base + i];
        float kv = QkvConv[k_base + i];
        tg_q[i] = qv;
        tg_k[i] = kv;
        sq_q = fma(qv, qv, sq_q);
        sq_k = fma(kv, kv, sq_k);
    }
    tg_red0[tid] = sq_q;
    tg_red1[tid] = sq_k;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            tg_red0[tid] += tg_red0[tid + s];
            tg_red1[tid] += tg_red1[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_q = rsqrt(tg_red0[0] + p.eps) * rsqrt(float(p.k_dim));
    float inv_k = rsqrt(tg_red1[0] + p.eps);
    for (uint i = tid; i < p.k_dim; i += tg_size) {
        tg_q[i] *= inv_q;
        tg_k[i] *= inv_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float beta = q4a_sigmoid(Ba[vh]);
    float a_in = Ba[p.num_v_heads + vh] + DtBias[vh];
    float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
    float decay = exp(sp * SsmA[vh]);

    ulong s_base = ulong(vh) * ulong(p.k_dim) * ulong(p.v_dim);
    float sq_out = 0.0f;
    if (p.k_dim == 128u && p.v_dim == 128u && tg_size == 256u) {
        uint half_k = tid >> 7u;
        uint j = tid & 127u;
        uint i_start = half_k * 64u;
        ulong col_base = s_base + ulong(i_start) * 128ul + ulong(j);
        float s_local[64];
        float pred_part = 0.0f;
        for (uint ii = 0u; ii < 64u; ++ii) {
            float s_dec = State[col_base + ulong(ii) * 128ul] * decay;
            s_local[ii] = s_dec;
            pred_part = fma(s_dec, tg_k[i_start + ii], pred_part);
        }
        tg_red1[tid] = pred_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float pred = tg_red1[j] + tg_red1[j + 128u];
        float delta = beta * (QkvConv[v_base + j] - pred);
        float out_part = 0.0f;
        for (uint ii = 0u; ii < 64u; ++ii) {
            float s_new = fma(tg_k[i_start + ii], delta, s_local[ii]);
            State[col_base + ulong(ii) * 128ul] = s_new;
            out_part = fma(s_new, tg_q[i_start + ii], out_part);
        }
        tg_out[tid] = out_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (half_k == 0u) {
            float out_val = tg_out[j] + tg_out[j + 128u];
            tg_out[j] = out_val;
            sq_out = out_val * out_val;
        }
    } else {
        for (uint j = tid; j < p.v_dim; j += tg_size) {
            float pred = 0.0f;
            for (uint i = 0u; i < p.k_dim; ++i) {
                ulong idx = s_base + ulong(i) * ulong(p.v_dim) + ulong(j);
                pred = fma(State[idx] * decay, tg_k[i], pred);
            }
            float delta = beta * (QkvConv[v_base + j] - pred);
            float out_acc = 0.0f;
            for (uint i = 0u; i < p.k_dim; ++i) {
                ulong idx = s_base + ulong(i) * ulong(p.v_dim) + ulong(j);
                float s_new = fma(tg_k[i], delta, State[idx] * decay);
                State[idx] = s_new;
                out_acc = fma(s_new, tg_q[i], out_acc);
            }
            tg_out[j] = out_acc;
            sq_out = fma(out_acc, out_acc, sq_out);
        }
    }

    tg_red0[tid] = sq_out;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_red0[tid] += tg_red0[tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = rsqrt(tg_red0[0] / float(p.v_dim) + p.eps);
    for (uint j = tid; j < p.v_dim; j += tg_size) {
        float g = q4a_sigmoid(QkvZ[z_base + j]);
        DnOut[vh * p.v_dim + j] = tg_out[j] * inv_rms * SsmNorm[j] * g;
    }
}

// 4) Full Partial-RoPE GQA kernels (FP16 GPU KV cache)
struct Q4aGqaParams {
    uint num_q_heads; uint num_kv_heads; uint head_dim; uint rotary_dim;
    uint pos; uint max_seq_len; uint fused_q_gate; float eps;
    float rope_theta; uint _pad0; uint _pad1; uint _pad2;
};

// Dispatched with (num_q_heads + num_kv_heads) threadgroups, tg_size = next_pow2(head_dim) <= 256.
kernel void tv_q4r_gqa_qknorm_rope_kv_store(
    device const float* QFull [[buffer(0)]], device const float* KCur [[buffer(1)]],
    device const float* VCur [[buffer(2)]], device const float* QNorm [[buffer(3)]],
    device const float* KNorm [[buffer(4)]], device float* QRot [[buffer(5)]],
    device float* QGate [[buffer(6)]], device half* KCache [[buffer(7)]],
    device half* VCache [[buffer(8)]], constant Q4aGqaParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float tg_vec[256];
    threadgroup float tg_red[256];
    uint hd = p.head_dim;
    if (tgid < p.num_q_heads) {
        uint h = tgid, src_stride = (p.fused_q_gate != 0u) ? (2u * hd) : hd;
        float sq = 0.0f;
        if (tid < hd) {
            float v = QFull[h * src_stride + tid];
            tg_vec[tid] = v; sq = v * v;
            if (p.fused_q_gate != 0u) { QGate[h * hd + tid] = QFull[h * src_stride + hd + tid]; }
        }
        tg_red[tid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv_rms = rsqrt(tg_red[0] / float(hd) + p.eps);
        if (tid < hd) { tg_vec[tid] = tg_vec[tid] * inv_rms * QNorm[tid]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < hd) {
            float out_val = tg_vec[tid];
            if (tid < p.rotary_dim) {
                uint pair = tid & ~1u;
                float angle = float(p.pos) * pow(p.rope_theta, -float(pair) / float(p.rotary_dim));
                float cs = cos(angle), sn = sin(angle), x0 = tg_vec[pair], x1 = tg_vec[pair + 1u];
                out_val = ((tid & 1u) == 0u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
            }
            QRot[h * hd + tid] = out_val;
        }
    } else if (tgid < p.num_q_heads + p.num_kv_heads) {
        uint kvh = tgid - p.num_q_heads;
        float sq = 0.0f;
        if (tid < hd) { float v = KCur[kvh * hd + tid]; tg_vec[tid] = v; sq = v * v; }
        tg_red[tid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv_rms = rsqrt(tg_red[0] / float(hd) + p.eps);
        if (tid < hd) { tg_vec[tid] = tg_vec[tid] * inv_rms * KNorm[tid]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < hd) {
            float k_val = tg_vec[tid];
            if (tid < p.rotary_dim) {
                uint pair = tid & ~1u;
                float angle = float(p.pos) * pow(p.rope_theta, -float(pair) / float(p.rotary_dim));
                float cs = cos(angle), sn = sin(angle), x0 = tg_vec[pair], x1 = tg_vec[pair + 1u];
                k_val = ((tid & 1u) == 0u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
            }
            ulong kv_off = (ulong(kvh) * ulong(p.max_seq_len) + ulong(p.pos)) * ulong(hd) + ulong(tid);
            KCache[kv_off] = half(k_val);
            VCache[kv_off] = half(VCur[kvh * hd + tid]);
        }
    }
}

// Dispatched with num_q_heads threadgroups, 128 threads (4 SIMD-groups) per threadgroup.
kernel void tv_q4r_gqa_decode_attn_gated(
    device const float* QRot [[buffer(0)]], device const float* QGate [[buffer(1)]],
    device const half* KCache [[buffer(2)]], device const half* VCache [[buffer(3)]],
    device float* AttnCtx [[buffer(4)]], constant Q4aGqaParams& p [[buffer(5)]],
    uint qh [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]])
{
    if (qh >= p.num_q_heads) { return; }
    uint hd = p.head_dim;
    uint kvh = min(qh / max(p.num_q_heads / p.num_kv_heads, 1u), p.num_kv_heads - 1u);
    uint seq_len = p.pos + 1u;
    float scale = rsqrt(float(hd));
    threadgroup float tg_q[256], tg_m[4], tg_l[4], tg_o[4 * 256];
    for (uint d = tid; d < hd; d += 128u) { tg_q[d] = QRot[qh * hd + d]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg = tid >> 5u, lane = tid & 31u, ob = sg * 256u;
    float m_sg = -INFINITY, l_sg = 0.0f;
    ulong kv_head_base = ulong(kvh) * ulong(p.max_seq_len) * ulong(hd);
    if ((hd & 3u) == 0u && hd <= 256u) {
        uint hd4 = hd >> 2u, d0 = lane << 2u, d1 = (lane + 32u) << 2u;
        bool h0 = lane < hd4, h1 = (lane + 32u) < hd4;
        float4 q0 = h0 ? float4(tg_q[d0], tg_q[d0 + 1u], tg_q[d0 + 2u], tg_q[d0 + 3u]) : float4(0.0f);
        float4 q1 = h1 ? float4(tg_q[d1], tg_q[d1 + 1u], tg_q[d1 + 2u], tg_q[d1 + 3u]) : float4(0.0f);
        float4 o0 = float4(0.0f), o1 = float4(0.0f);
        for (uint t = sg; t < seq_len; t += 4u) {
            ulong row_off = kv_head_base + ulong(t) * ulong(hd);
            device const half4* kp = (device const half4*)(KCache + row_off);
            device const half4* vp = (device const half4*)(VCache + row_off);
            float4 d4 = h0 ? (q0 * float4(kp[lane])) : float4(0.0f);
            if (h1) { d4 = fma(q1, float4(kp[lane + 32u]), d4); }
            float score = simd_sum((d4.x + d4.y) + (d4.z + d4.w)) * scale;
            float m_new = max(m_sg, score);
            float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
            float beta = exp(score - m_new);
            l_sg = l_sg * alpha + beta;
            if (h0) { o0 = fma(float4(beta), float4(vp[lane]), o0 * alpha); }
            if (h1) { o1 = fma(float4(beta), float4(vp[lane + 32u]), o1 * alpha); }
            m_sg = m_new;
        }
        if (lane == 0u) { tg_m[sg] = m_sg; tg_l[sg] = l_sg; }
        if (h0) { tg_o[ob + d0] = o0.x; tg_o[ob + d0 + 1u] = o0.y; tg_o[ob + d0 + 2u] = o0.z; tg_o[ob + d0 + 3u] = o0.w; }
        if (h1) { tg_o[ob + d1] = o1.x; tg_o[ob + d1 + 1u] = o1.y; tg_o[ob + d1 + 2u] = o1.z; tg_o[ob + d1 + 3u] = o1.w; }
    } else {
        uint chunks = (hd + 31u) >> 5u;
        float o_sg[8];
        for (uint c = 0u; c < 8u; ++c) { o_sg[c] = 0.0f; }
        for (uint t = sg; t < seq_len; t += 4u) {
            ulong row_off = kv_head_base + ulong(t) * ulong(hd);
            float dot = 0.0f;
            for (uint c = 0u; c < chunks; ++c) {
                uint d = lane + c * 32u;
                if (d < hd) { dot = fma(tg_q[d], float(KCache[row_off + d]), dot); }
            }
            float score = simd_sum(dot) * scale;
            float m_new = max(m_sg, score);
            float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
            float beta = exp(score - m_new);
            l_sg = l_sg * alpha + beta;
            for (uint c = 0u; c < chunks; ++c) {
                uint d = lane + c * 32u;
                if (d < hd) { o_sg[c] = fma(beta, float(VCache[row_off + d]), o_sg[c] * alpha); }
            }
            m_sg = m_new;
        }
        if (lane == 0u) { tg_m[sg] = m_sg; tg_l[sg] = l_sg; }
        for (uint c = 0u; c < chunks; ++c) {
            uint d = lane + c * 32u;
            if (d < hd) { tg_o[ob + d] = o_sg[c]; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m_global = -INFINITY;
    for (uint s = 0u; s < 4u; ++s) { if (tg_l[s] > 0.0f) { m_global = max(m_global, tg_m[s]); } }
    float denom = 0.0f, w_s[4];
    for (uint s = 0u; s < 4u; ++s) {
        if (tg_l[s] > 0.0f) { w_s[s] = exp(tg_m[s] - m_global); denom += w_s[s] * tg_l[s]; }
        else { w_s[s] = 0.0f; }
    }
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (uint d = tid; d < hd; d += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < 4u; ++s) { acc = fma(w_s[s], tg_o[s * 256u + d], acc); }
        float val = acc * inv_denom;
        if (p.fused_q_gate != 0u) { val *= q4a_sigmoid(QGate[qh * hd + d]); }
        AttnCtx[qh * hd + d] = val;
    }
}

// 5) GPU-routed Top-K MoE Router + Shared Expert + SwiGLU helpers
struct Q4aRouterParams { uint hidden_size; uint num_experts; uint top_k; uint _pad; };

// Dispatched with 1 threadgroup of 256 threads over precomputed RouterLogits[num_experts].
// Also computes shared-expert gate scalar sigmoid(dot(ShexpGateInp, Cur)) -> TopWeights[top_k].
// Supports num_experts <= 512, top_k <= 32.
kernel void tv_q4r_moe_router_softmax_topk(
    device const float* RouterLogits [[buffer(0)]], device const float* Cur [[buffer(1)]],
    device const float* ShexpGateInp [[buffer(2)]], device uint* TopIds [[buffer(3)]],
    device float* TopWeights [[buffer(4)]], constant Q4aRouterParams& p [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float tg_logits[512];
    threadgroup float tg_red[256];
    threadgroup float tg_red_val[8];
    threadgroup uint tg_red_idx[8];

    float local_max = -INFINITY;
    for (uint e = tid; e < p.num_experts; e += tg_size) {
        float acc = RouterLogits[e];
        tg_logits[e] = acc;
        local_max = max(local_max, acc);
    }
    tg_red[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_red[tid] = max(tg_red[tid], tg_red[tid + s]); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float max_val = tg_red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (uint e = tid; e < p.num_experts; e += tg_size) {
        float ex = exp(tg_logits[e] - max_val);
        tg_logits[e] = ex;
        local_sum += ex;
    }
    tg_red[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_sum = (tg_red[0] > 0.0f) ? (1.0f / tg_red[0]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < p.num_experts; e += tg_size) { tg_logits[e] *= inv_sum; }

    float sh_dot = 0.0f;
    for (uint i = tid; i < p.hidden_size; i += tg_size) { sh_dot = fma(ShexpGateInp[i], Cur[i], sh_dot); }
    tg_red[tid] = sh_dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint k = min(p.top_k, p.num_experts);
    uint sg = tid >> 5u, lane = tid & 31u, num_sgs = (tg_size + 31u) >> 5u;
    uint sel_ids[32];
    float sel_w[32];
    float top_sum = 0.0f;
    for (uint slot = 0u; slot < k; ++slot) {
        uint best_e = 0u;
        float best_p = -1.0f;
        for (uint e = tid; e < p.num_experts; e += tg_size) {
            float prob = tg_logits[e];
            if (prob > best_p) { best_p = prob; best_e = e; }
        }
        float sg_max = simd_max(best_p);
        uint win_e = simd_min((best_p == sg_max) ? best_e : 0xFFFFFFFFu);
        if (lane == 0u) { tg_red_val[sg] = sg_max; tg_red_idx[sg] = win_e; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float v = (lane < num_sgs) ? tg_red_val[lane] : -2.0f;
            uint idx = (lane < num_sgs) ? tg_red_idx[lane] : 0xFFFFFFFFu;
            float g_max = simd_max(v);
            uint g_e = simd_min((v == g_max) ? idx : 0xFFFFFFFFu);
            if (lane == 0u) {
                sel_ids[slot] = g_e;
                sel_w[slot] = max(g_max, 0.0f);
                top_sum += sel_w[slot];
                tg_logits[g_e] = -2.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : (1.0f / float(max(k, 1u)));
        for (uint slot = 0u; slot < k; ++slot) {
            TopIds[slot] = sel_ids[slot];
            TopWeights[slot] = sel_w[slot] * inv_top;
        }
        TopWeights[p.top_k] = q4a_sigmoid(tg_red[0]);
    }
}

struct Q4aVecParams { uint count; uint _pad0; uint _pad1; uint _pad2; };

kernel void tv_q4r_swiglu_mul(
    device const float* Gate [[buffer(0)]],
    device const float* Up [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Q4aVecParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count) { return; }
    Out[gid] = q4a_silu(Gate[gid]) * Up[gid];
}

// Dispatched with 1 threadgroup of 256 threads.
kernel void tv_q4r_shexp_gated_add(
    device const float* Cur [[buffer(0)]],
    device const float* ShexpGateInp [[buffer(1)]],
    device const float* ShexpOut [[buffer(2)]],
    device float* FfnOut [[buffer(3)]],
    constant Q4aVecParams& p [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float tg_red[256];
    float dot = 0.0f;
    for (uint i = tid; i < p.count; i += tg_size) {
        dot = fma(ShexpGateInp[i], Cur[i], dot);
    }
    tg_red[tid] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float scale = q4a_sigmoid(tg_red[0]);
    for (uint i = tid; i < p.count; i += tg_size) {
        FfnOut[i] = fma(scale, ShexpOut[i], FfnOut[i]);
    }
}

// 6) 2-Stage GPU Argmax over vocab_size logits
kernel void tv_q4r_argmax_stage1(
    device const float* Logits [[buffer(0)]],
    device float* Stage1Vals [[buffer(1)]],
    device uint* Stage1Idxs [[buffer(2)]],
    constant Q4aVecParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    uint total_threads = 256u * tg_size;
    uint gid = tgid * tg_size + tid;
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = gid; i < p.count; i += total_threads) {
        float v = Logits[i];
        if (isfinite(v) && (v > best_v || (v == best_v && i < best_i))) { best_v = v; best_i = i; }
    }
    threadgroup float tg_v[256];
    threadgroup uint tg_i[256];
    tg_v[tid] = best_v;
    tg_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float ov = tg_v[tid + s], cv = tg_v[tid];
            uint oi = tg_i[tid + s], ci = tg_i[tid];
            if (ov > cv || (ov == cv && oi < ci)) { tg_v[tid] = ov; tg_i[tid] = oi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) { Stage1Vals[tgid] = tg_v[0]; Stage1Idxs[tgid] = tg_i[0]; }
}

kernel void tv_q4r_argmax_stage2(
    device const float* Stage1Vals [[buffer(0)]],
    device const uint* Stage1Idxs [[buffer(1)]],
    device uint* ArgmaxOut [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float tg_v[256];
    threadgroup uint tg_i[256];
    tg_v[tid] = Stage1Vals[tid];
    tg_i[tid] = Stage1Idxs[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float ov = tg_v[tid + s], cv = tg_v[tid];
            uint oi = tg_i[tid + s], ci = tg_i[tid];
            if (ov > cv || (ov == cv && oi < ci)) { tg_v[tid] = ov; tg_i[tid] = oi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) { ArgmaxOut[0] = tg_i[0]; }
}

// 7) Batched prompt prefill token loader (copies token slice -> ResHc + PleEmb)
struct Q4aBatchLoadParams {
    uint hidden_size; uint hc_count; uint ple_dim; uint token_idx;
    uint has_ple; uint _pad0; uint _pad1; uint _pad2;
};

kernel void tv_q4r_load_batch_token(
    device const float* BatchTokens [[buffer(0)]],
    device const float* BatchPle [[buffer(1)]],
    device float* ResHc [[buffer(2)]],
    device float* PleEmb [[buffer(3)]],
    constant Q4aBatchLoadParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint hc_total = p.hc_count * p.hidden_size;
    if (gid < hc_total) {
        uint d = gid % p.hidden_size;
        ResHc[gid] = BatchTokens[ulong(p.token_idx) * ulong(p.hidden_size) + ulong(d)];
    }
    if (p.has_ple != 0u && gid < p.ple_dim) {
        PleEmb[gid] = BatchPle[ulong(p.token_idx) * ulong(p.ple_dim) + ulong(gid)];
    }
}
"#;
