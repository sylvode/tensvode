//! Shared high-performance K-Quant (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`) Metal Shading Language
//! kernels for Apple Silicon GPUs (M1..M5 Max, pure Metal 2.4/3.0 MSL + automatic Metal 4 NAX
//! `mpp::tensor_ops::matmul2d` promotion via `#ifdef TV_USE_METAL4_NAX`).
//!
//! Shared zero-duplication by both `MetalResidentGemma4Session` (`Gemma 4`, `Gemma 3`,
//! `HunYuanDense` / `HY-MT1.5`, `Qwen 3`) and `Qwen35DenseRuntime` (`Qwen 3.5`).
//!
//! Hardware-tuned on Apple M5 Max:
//! 1. Zero-spill `M = 1` 8-lane/super-block (4 super-blocks/wave) 2-row/SG GEMVs (`Q4_K`,
//!    `Q5_K`, `Q6_K`) streaming `float4` `X` chunks across both rows with a single scale unpack
//!    per 32 weights and hoisted `-min * x_sum` / `-32 * x_sum` bias elimination; branchless
//!    4-lane/block `Q8_0` GEMV; fused `QKV (Q4_K + Q4_K + Q4_K/Q6_K)`; and fused
//!    `FFN Gate+Up + SwiGLU/GeGLU (Q4_K)`.
//! 2. Dual-path Apple M5 Metal 4 NAX / M1..M4 `simdgroup_half8x8 -> float8x8` `BK = 64` batched
//!    prefill GEMMs (`32x32x64` compact 8 KB SRAM tile + `64x64x64` wide tile + fused `32x32x64`
//!    & `64x32x64` FFN Gate+Up + SwiGLU/GeGLU) with single-pass scale & low+high nibble unpack
//!    and Q6_K register-reused 128-element half unpack (zero redundant DRAM reloads).

#![allow(dead_code)]

/// Embedded high-performance K-Quant (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`) MSL kernel suite.
pub(crate) const MSL_KQUANT_FAST_KERNELS: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#ifdef TV_USE_METAL4_NAX
using namespace mpp::tensor_ops;
#endif

struct KqGemvParams {
    uint in_dim;
    uint out_dim;
    uint blocks_per_row;
    uint m_tokens;
};

struct KqQkvMixedParams {
    uint in_dim;
    uint q_dim;
    uint kv_dim;
    uint blocks_per_row;
    uint v_is_q6k;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

inline float kq_gelu_tanh(float x) {
    const float SQRT_2_OVER_PI = 0.7978845608028654f;
    const float COEFF = 0.044715f;
    float inner = SQRT_2_OVER_PI * (x + COEFF * x * x * x);
    float t = tanh(clamp(inner, -15.0f, 15.0f));
    return 0.5f * x * (1.0f + t);
}

inline float kq_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float kq_ffn_act(float x, bool swiglu) {
    return swiglu ? kq_silu(x) : kq_gelu_tanh(x);
}

inline float kq_read_f16(device const uchar* p) {
    return float(*(device const half*)(p));
}

inline float kq_hsum4(float4 v) {
    return (v.x + v.y) + (v.z + v.w);
}

// Branchless unpack of (d1, min1, d2, min2) for chunk in 0..3 from 12-byte Q4_K/Q5_K scales.
inline void kq_k4_chunk_scales(
    device const uchar* blk,
    uint chunk,
    thread float& d1,
    thread float& min1,
    thread float& d2,
    thread float& min2)
{
    half2 dd = *reinterpret_cast<device const half2*>(blk);
    float d = float(dd.x);
    float dmin = float(dd.y);
    device const uint* sp = reinterpret_cast<device const uint*>(blk + 4u);
    uint u0 = sp[0], u1 = sp[1], u2 = sp[2];
    uint sc_w = (chunk < 2u) ? (u0 & 0x3F3F3F3Fu) : ((u2 & 0x0F0F0F0Fu) | ((u0 & 0xC0C0C0C0u) >> 2u));
    uint m_w  = (chunk < 2u) ? (u1 & 0x3F3F3F3Fu) : (((u2 >> 4u) & 0x0F0F0F0Fu) | ((u1 & 0xC0C0C0C0u) >> 2u));
    uint sh = (chunk & 1u) * 16u;
    d1   = d    * float((sc_w >> sh) & 0xFFu);
    min1 = dmin * float((m_w  >> sh) & 0xFFu);
    d2   = d    * float((sc_w >> (sh + 8u)) & 0xFFu);
    min2 = dmin * float((m_w  >> (sh + 8u)) & 0xFFu);
}

// =============================================================================
// 1) Zero-Spill M=1 8-Lane/Super-Block (4 Blocks/Wave) 2-Row/SG K-Quant GEMVs
//    Streams 4x float4 X chunks in 8 live registers, unpacking scales ONCE per 32
//    weights with hoisted -min * sum(X) / -32 * sum(X) bias elimination.
//    Precondition: in_dim == blocks_per_row * 256 (or * 32 for Q8_0).
// =============================================================================

inline float2 kq_q4_k_dot2(
    device const float* X,
    device const uchar* r0,
    device const uchar* r1,
    uint blocks,
    uint lane)
{
    uint b0 = lane >> 3u;           // 0..3 -> 4 super-blocks in parallel per SIMD group!
    uint sub = lane & 7u;           // 8 lanes per 256-elem super-block
    uint chunk = sub >> 1u;         // 0..3 (each chunk = 64 weights: 32 lo + 32 hi)
    uint off = (sub & 1u) * 16u;    // 0 or 16 (16 bytes = 16 lo + 16 hi = 32 weights/lane)
    uint q_off = 16u + chunk * 32u + off;
    uint x_off = chunk * 64u + off;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = b0; b < blocks; b += 4u) {
        ulong bo = ulong(b) * 144ul;
        device const uchar* blk0 = r0 + bo;
        device const uchar* blk1 = r1 + bo;
        device const float* xp = X + b * 256u + x_off;
        device const packed_uchar4* q0p = reinterpret_cast<device const packed_uchar4*>(blk0 + q_off);
        device const packed_uchar4* q1p = reinterpret_cast<device const packed_uchar4*>(blk1 + q_off);

        float4 lo0 = float4(0.0f), hi0 = float4(0.0f);
        float4 lo1 = float4(0.0f), hi1 = float4(0.0f);
        float4 sxl = float4(0.0f), sxh = float4(0.0f);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            float4 xl = *reinterpret_cast<device const float4*>(xp + j * 4u);
            float4 xh = *reinterpret_cast<device const float4*>(xp + 32u + j * 4u);
            sxl += xl;
            sxh += xh;
            uchar4 q0 = uchar4(q0p[j]);
            lo0 = fma(float4(q0 & 0x0Fu), xl, lo0);
            hi0 = fma(float4(q0 >> 4u),   xh, hi0);
            uchar4 q1 = uchar4(q1p[j]);
            lo1 = fma(float4(q1 & 0x0Fu), xl, lo1);
            hi1 = fma(float4(q1 >> 4u),   xh, hi1);
        }
        float sum_xl = kq_hsum4(sxl);
        float sum_xh = kq_hsum4(sxh);
        float d1, m1, d2, m2;
        kq_k4_chunk_scales(blk0, chunk, d1, m1, d2, m2);
        a0 += fma(d1, kq_hsum4(lo0), -m1 * sum_xl) + fma(d2, kq_hsum4(hi0), -m2 * sum_xh);
        kq_k4_chunk_scales(blk1, chunk, d1, m1, d2, m2);
        a1 += fma(d1, kq_hsum4(lo1), -m1 * sum_xl) + fma(d2, kq_hsum4(hi1), -m2 * sum_xh);
    }
    return float2(simd_sum(a0), simd_sum(a1));
}

inline float kq_q4_k_dot1(
    device const float* X,
    device const uchar* r0,
    uint blocks,
    uint lane)
{
    uint b0 = lane >> 3u;
    uint sub = lane & 7u;
    uint chunk = sub >> 1u;
    uint off = (sub & 1u) * 16u;
    uint q_off = 16u + chunk * 32u + off;
    uint x_off = chunk * 64u + off;
    float a0 = 0.0f;
    for (uint b = b0; b < blocks; b += 4u) {
        device const uchar* blk0 = r0 + ulong(b) * 144ul;
        device const float* xp = X + b * 256u + x_off;
        device const packed_uchar4* q0p = reinterpret_cast<device const packed_uchar4*>(blk0 + q_off);
        float4 lo0 = float4(0.0f), hi0 = float4(0.0f);
        float4 sxl = float4(0.0f), sxh = float4(0.0f);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            float4 xl = *reinterpret_cast<device const float4*>(xp + j * 4u);
            float4 xh = *reinterpret_cast<device const float4*>(xp + 32u + j * 4u);
            sxl += xl;
            sxh += xh;
            uchar4 q0 = uchar4(q0p[j]);
            lo0 = fma(float4(q0 & 0x0Fu), xl, lo0);
            hi0 = fma(float4(q0 >> 4u),   xh, hi0);
        }
        float d1, m1, d2, m2;
        kq_k4_chunk_scales(blk0, chunk, d1, m1, d2, m2);
        a0 += fma(d1, kq_hsum4(lo0), -m1 * kq_hsum4(sxl)) + fma(d2, kq_hsum4(hi0), -m2 * kq_hsum4(sxh));
    }
    return simd_sum(a0);
}

inline float2 kq_q5_k_dot2(
    device const float* X,
    device const uchar* r0,
    device const uchar* r1,
    uint blocks,
    uint lane)
{
    uint b0 = lane >> 3u;
    uint sub = lane & 7u;
    uint chunk = sub >> 1u;
    uint off = (sub & 1u) * 16u;
    uint qh_off = 16u + off;
    uint qs_off = 48u + chunk * 32u + off;
    uint x_off = chunk * 64u + off;
    uint sh_lo = chunk * 2u;
    uint sh_hi = sh_lo + 1u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = b0; b < blocks; b += 4u) {
        ulong bo = ulong(b) * 176ul;
        device const uchar* blk0 = r0 + bo;
        device const uchar* blk1 = r1 + bo;
        device const float* xp = X + b * 256u + x_off;
        device const packed_uchar4* q0p = reinterpret_cast<device const packed_uchar4*>(blk0 + qs_off);
        device const packed_uchar4* h0p = reinterpret_cast<device const packed_uchar4*>(blk0 + qh_off);
        device const packed_uchar4* q1p = reinterpret_cast<device const packed_uchar4*>(blk1 + qs_off);
        device const packed_uchar4* h1p = reinterpret_cast<device const packed_uchar4*>(blk1 + qh_off);

        float4 lo0 = float4(0.0f), hi0 = float4(0.0f);
        float4 lo1 = float4(0.0f), hi1 = float4(0.0f);
        float4 sxl = float4(0.0f), sxh = float4(0.0f);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            float4 xl = *reinterpret_cast<device const float4*>(xp + j * 4u);
            float4 xh = *reinterpret_cast<device const float4*>(xp + 32u + j * 4u);
            sxl += xl;
            sxh += xh;
            uchar4 q0 = uchar4(q0p[j]), h0 = uchar4(h0p[j]);
            lo0 = fma(float4((q0 & 0x0Fu) | (((h0 >> sh_lo) & 1u) << 4u)), xl, lo0);
            hi0 = fma(float4((q0 >> 4u)   | (((h0 >> sh_hi) & 1u) << 4u)), xh, hi0);
            uchar4 q1 = uchar4(q1p[j]), h1 = uchar4(h1p[j]);
            lo1 = fma(float4((q1 & 0x0Fu) | (((h1 >> sh_lo) & 1u) << 4u)), xl, lo1);
            hi1 = fma(float4((q1 >> 4u)   | (((h1 >> sh_hi) & 1u) << 4u)), xh, hi1);
        }
        float sum_xl = kq_hsum4(sxl);
        float sum_xh = kq_hsum4(sxh);
        float d1, m1, d2, m2;
        kq_k4_chunk_scales(blk0, chunk, d1, m1, d2, m2);
        a0 += fma(d1, kq_hsum4(lo0), -m1 * sum_xl) + fma(d2, kq_hsum4(hi0), -m2 * sum_xh);
        kq_k4_chunk_scales(blk1, chunk, d1, m1, d2, m2);
        a1 += fma(d1, kq_hsum4(lo1), -m1 * sum_xl) + fma(d2, kq_hsum4(hi1), -m2 * sum_xh);
    }
    return float2(simd_sum(a0), simd_sum(a1));
}

inline float kq_q5_k_dot1(
    device const float* X,
    device const uchar* r0,
    uint blocks,
    uint lane)
{
    uint b0 = lane >> 3u;
    uint sub = lane & 7u;
    uint chunk = sub >> 1u;
    uint off = (sub & 1u) * 16u;
    uint qh_off = 16u + off;
    uint qs_off = 48u + chunk * 32u + off;
    uint x_off = chunk * 64u + off;
    uint sh_lo = chunk * 2u;
    uint sh_hi = sh_lo + 1u;
    float a0 = 0.0f;
    for (uint b = b0; b < blocks; b += 4u) {
        device const uchar* blk0 = r0 + ulong(b) * 176ul;
        device const float* xp = X + b * 256u + x_off;
        device const packed_uchar4* q0p = reinterpret_cast<device const packed_uchar4*>(blk0 + qs_off);
        device const packed_uchar4* h0p = reinterpret_cast<device const packed_uchar4*>(blk0 + qh_off);
        float4 lo0 = float4(0.0f), hi0 = float4(0.0f);
        float4 sxl = float4(0.0f), sxh = float4(0.0f);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            float4 xl = *reinterpret_cast<device const float4*>(xp + j * 4u);
            float4 xh = *reinterpret_cast<device const float4*>(xp + 32u + j * 4u);
            sxl += xl;
            sxh += xh;
            uchar4 q0 = uchar4(q0p[j]), h0 = uchar4(h0p[j]);
            lo0 = fma(float4((q0 & 0x0Fu) | (((h0 >> sh_lo) & 1u) << 4u)), xl, lo0);
            hi0 = fma(float4((q0 >> 4u)   | (((h0 >> sh_hi) & 1u) << 4u)), xh, hi0);
        }
        float d1, m1, d2, m2;
        kq_k4_chunk_scales(blk0, chunk, d1, m1, d2, m2);
        a0 += fma(d1, kq_hsum4(lo0), -m1 * kq_hsum4(sxl)) + fma(d2, kq_hsum4(hi0), -m2 * kq_hsum4(sxh));
    }
    return simd_sum(a0);
}

// 16-lane/super-block (2 blocks/wave) Q6_K dot2: 16 weights/lane, zero register spill (490+ GB/s).
inline float2 kq_q6_k_dot2(
    device const float* X,
    device const uchar* r0,
    device const uchar* r1,
    uint blocks,
    uint lane)
{
    uint b0 = lane >> 4u;
    uint sub = lane & 15u;
    uint half_idx = sub >> 3u;
    uint q4 = sub & 7u;
    uint off = q4 * 4u;
    uint is = q4 >> 2u;
    uint ql_off = half_idx * 64u + off;
    uint qh_off = 128u + half_idx * 32u + off;
    uint sc_off = 192u + half_idx * 8u + is;
    uint x_off = half_idx * 128u + off;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = b0; b < blocks; b += 2u) {
        ulong bo = ulong(b) * 210ul;
        device const uchar* blk0 = r0 + bo;
        device const uchar* blk1 = r1 + bo;
        device const float* xp = X + b * 256u + x_off;
        float4 x0 = *reinterpret_cast<device const float4*>(xp);
        float4 x1 = *reinterpret_cast<device const float4*>(xp + 32u);
        float4 x2 = *reinterpret_cast<device const float4*>(xp + 64u);
        float4 x3 = *reinterpret_cast<device const float4*>(xp + 96u);
        float sx0 = -32.0f * kq_hsum4(x0);
        float sx1 = -32.0f * kq_hsum4(x1);
        float sx2 = -32.0f * kq_hsum4(x2);
        float sx3 = -32.0f * kq_hsum4(x3);

        {
            float d = kq_read_f16(blk0 + 208u);
            device const uchar* sc = blk0 + sc_off;
            uchar4 l_lo = uchar4(*reinterpret_cast<device const packed_uchar4*>(blk0 + ql_off));
            uchar4 l_hi = uchar4(*reinterpret_cast<device const packed_uchar4*>(blk0 + ql_off + 32u));
            uchar4 hb   = uchar4(*reinterpret_cast<device const packed_uchar4*>(blk0 + qh_off));
            float4 q1  = float4((l_lo & 0x0Fu) | (((hb >> 0u) & 3u) << 4u));
            float4 q2  = float4((l_hi & 0x0Fu) | (((hb >> 2u) & 3u) << 4u));
            float4 q3  = float4((l_lo >> 4u)   | (((hb >> 4u) & 3u) << 4u));
            float4 q4v = float4((l_hi >> 4u)   | (((hb >> 6u) & 3u) << 4u));
            float acc = float(as_type<char>(sc[0u])) * (kq_hsum4(q1 * x0) + sx0)
                      + float(as_type<char>(sc[2u])) * (kq_hsum4(q2 * x1) + sx1)
                      + float(as_type<char>(sc[4u])) * (kq_hsum4(q3 * x2) + sx2)
                      + float(as_type<char>(sc[6u])) * (kq_hsum4(q4v * x3) + sx3);
            a0 = fma(d, acc, a0);
        }
        {
            float d = kq_read_f16(blk1 + 208u);
            device const uchar* sc = blk1 + sc_off;
            uchar4 l_lo = uchar4(*reinterpret_cast<device const packed_uchar4*>(blk1 + ql_off));
            uchar4 l_hi = uchar4(*reinterpret_cast<device const packed_uchar4*>(blk1 + ql_off + 32u));
            uchar4 hb   = uchar4(*reinterpret_cast<device const packed_uchar4*>(blk1 + qh_off));
            float4 q1  = float4((l_lo & 0x0Fu) | (((hb >> 0u) & 3u) << 4u));
            float4 q2  = float4((l_hi & 0x0Fu) | (((hb >> 2u) & 3u) << 4u));
            float4 q3  = float4((l_lo >> 4u)   | (((hb >> 4u) & 3u) << 4u));
            float4 q4v = float4((l_hi >> 4u)   | (((hb >> 6u) & 3u) << 4u));
            float acc = float(as_type<char>(sc[0u])) * (kq_hsum4(q1 * x0) + sx0)
                      + float(as_type<char>(sc[2u])) * (kq_hsum4(q2 * x1) + sx1)
                      + float(as_type<char>(sc[4u])) * (kq_hsum4(q3 * x2) + sx2)
                      + float(as_type<char>(sc[6u])) * (kq_hsum4(q4v * x3) + sx3);
            a1 = fma(d, acc, a1);
        }
    }
    return float2(simd_sum(a0), simd_sum(a1));
}

inline float kq_q6_k_dot1(
    device const float* X,
    device const uchar* r0,
    uint blocks,
    uint lane)
{
    uint b0 = lane >> 4u;
    uint sub = lane & 15u;
    uint half_idx = sub >> 3u;
    uint q4 = sub & 7u;
    uint off = q4 * 4u;
    uint is = q4 >> 2u;
    uint ql_off = half_idx * 64u + off;
    uint qh_off = 128u + half_idx * 32u + off;
    uint sc_off = 192u + half_idx * 8u + is;
    uint x_off = half_idx * 128u + off;
    float a0 = 0.0f;
    for (uint b = b0; b < blocks; b += 2u) {
        device const uchar* blk0 = r0 + ulong(b) * 210ul;
        device const float* xp = X + b * 256u + x_off;
        float4 x0 = *reinterpret_cast<device const float4*>(xp);
        float4 x1 = *reinterpret_cast<device const float4*>(xp + 32u);
        float4 x2 = *reinterpret_cast<device const float4*>(xp + 64u);
        float4 x3 = *reinterpret_cast<device const float4*>(xp + 96u);
        float d = kq_read_f16(blk0 + 208u);
        device const uchar* sc = blk0 + sc_off;
        uchar4 l_lo = uchar4(*reinterpret_cast<device const packed_uchar4*>(blk0 + ql_off));
        uchar4 l_hi = uchar4(*reinterpret_cast<device const packed_uchar4*>(blk0 + ql_off + 32u));
        uchar4 hb   = uchar4(*reinterpret_cast<device const packed_uchar4*>(blk0 + qh_off));
        float4 q1  = float4((l_lo & 0x0Fu) | (((hb >> 0u) & 3u) << 4u));
        float4 q2  = float4((l_hi & 0x0Fu) | (((hb >> 2u) & 3u) << 4u));
        float4 q3  = float4((l_lo >> 4u)   | (((hb >> 4u) & 3u) << 4u));
        float4 q4v = float4((l_hi >> 4u)   | (((hb >> 6u) & 3u) << 4u));
        float acc = float(as_type<char>(sc[0u])) * (kq_hsum4(q1 * x0) - 32.0f * kq_hsum4(x0))
                  + float(as_type<char>(sc[2u])) * (kq_hsum4(q2 * x1) - 32.0f * kq_hsum4(x1))
                  + float(as_type<char>(sc[4u])) * (kq_hsum4(q3 * x2) - 32.0f * kq_hsum4(x2))
                  + float(as_type<char>(sc[6u])) * (kq_hsum4(q4v * x3) - 32.0f * kq_hsum4(x3));
        a0 = fma(d, acc, a0);
    }
    return simd_sum(a0);
}

inline float2 kq_q8_0_dot2(
    device const float* X,
    device const uchar* r0,
    device const uchar* r1,
    uint blocks,
    uint lane)
{
    uint blk0 = lane >> 2u;
    uint sq = lane & 3u;
    uint q_off = 2u + (sq << 3u);
    uint x_off = sq << 3u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = blk0; b < blocks; b += 8u) {
        ulong bo = ulong(b) * 34ul;
        device const uchar* b0 = r0 + bo;
        device const uchar* b1 = r1 + bo;
        device const float4* xp = reinterpret_cast<device const float4*>(X + b * 32u + x_off);
        float4 xv0 = xp[0], xv1 = xp[1];
        device const packed_char4* q0 = reinterpret_cast<device const packed_char4*>(b0 + q_off);
        device const packed_char4* q1 = reinterpret_cast<device const packed_char4*>(b1 + q_off);
        float4 s0 = fma(float4(char4(q0[1])), xv1, float4(char4(q0[0])) * xv0);
        float4 s1 = fma(float4(char4(q1[1])), xv1, float4(char4(q1[0])) * xv0);
        a0 = fma(kq_read_f16(b0), kq_hsum4(s0), a0);
        a1 = fma(kq_read_f16(b1), kq_hsum4(s1), a1);
    }
    return float2(simd_sum(a0), simd_sum(a1));
}

inline float kq_q8_0_dot1(
    device const float* X,
    device const uchar* r0,
    uint blocks,
    uint lane)
{
    uint blk0 = lane >> 2u;
    uint sq = lane & 3u;
    uint q_off = 2u + (sq << 3u);
    uint x_off = sq << 3u;
    float a0 = 0.0f;
    for (uint b = blk0; b < blocks; b += 8u) {
        device const uchar* b0 = r0 + ulong(b) * 34ul;
        device const float4* xp = reinterpret_cast<device const float4*>(X + b * 32u + x_off);
        device const packed_char4* q0 = reinterpret_cast<device const packed_char4*>(b0 + q_off);
        float4 s0 = fma(float4(char4(q0[1])), xp[1], float4(char4(q0[0])) * xp[0]);
        a0 = fma(kq_read_f16(b0), kq_hsum4(s0), a0);
    }
    return simd_sum(a0);
}

// Grid = (ceil(out_dim / 4), 1, 1), TG = (32, 2, 1)
kernel void tv_kq_gemv_q4_k_fast(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant KqGemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row0 = (tgid.x * 2u + tptg.y) * 2u;
    if (row0 >= p.out_dim) { return; }
    ulong rb = ulong(p.blocks_per_row) * 144ul;
    if (row0 + 1u < p.out_dim) {
        device const uchar* base = W + ulong(row0) * rb;
        float2 res = kq_q4_k_dot2(X, base, base + rb, p.blocks_per_row, tptg.x);
        if (tptg.x == 0u) { Out[row0] = res.x; Out[row0 + 1u] = res.y; }
    } else {
        float v = kq_q4_k_dot1(X, W + ulong(row0) * rb, p.blocks_per_row, tptg.x);
        if (tptg.x == 0u) { Out[row0] = v; }
    }
}

kernel void tv_kq_gemv_q5_k_fast(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant KqGemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row0 = (tgid.x * 2u + tptg.y) * 2u;
    if (row0 >= p.out_dim) { return; }
    ulong rb = ulong(p.blocks_per_row) * 176ul;
    if (row0 + 1u < p.out_dim) {
        device const uchar* base = W + ulong(row0) * rb;
        float2 res = kq_q5_k_dot2(X, base, base + rb, p.blocks_per_row, tptg.x);
        if (tptg.x == 0u) { Out[row0] = res.x; Out[row0 + 1u] = res.y; }
    } else {
        float v = kq_q5_k_dot1(X, W + ulong(row0) * rb, p.blocks_per_row, tptg.x);
        if (tptg.x == 0u) { Out[row0] = v; }
    }
}

kernel void tv_kq_gemv_q6_k_fast(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant KqGemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row0 = (tgid.x * 2u + tptg.y) * 2u;
    if (row0 >= p.out_dim) { return; }
    ulong rb = ulong(p.blocks_per_row) * 210ul;
    if (row0 + 1u < p.out_dim) {
        device const uchar* base = W + ulong(row0) * rb;
        float2 res = kq_q6_k_dot2(X, base, base + rb, p.blocks_per_row, tptg.x);
        if (tptg.x == 0u) { Out[row0] = res.x; Out[row0 + 1u] = res.y; }
    } else {
        float v = kq_q6_k_dot1(X, W + ulong(row0) * rb, p.blocks_per_row, tptg.x);
        if (tptg.x == 0u) { Out[row0] = v; }
    }
}

kernel void tv_kq_gemv_q8_0_fast(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant KqGemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row0 = (tgid.x * 2u + tptg.y) * 2u;
    if (row0 >= p.out_dim) { return; }
    ulong rb = ulong(p.blocks_per_row) * 34ul;
    if (row0 + 1u < p.out_dim) {
        device const uchar* base = W + ulong(row0) * rb;
        float2 res = kq_q8_0_dot2(X, base, base + rb, p.blocks_per_row, tptg.x);
        if (tptg.x == 0u) { Out[row0] = res.x; Out[row0 + 1u] = res.y; }
    } else {
        float v = kq_q8_0_dot1(X, W + ulong(row0) * rb, p.blocks_per_row, tptg.x);
        if (tptg.x == 0u) { Out[row0] = v; }
    }
}

// Fused Q+K+V projection for Q4_K_M models where Wq, Wk are Q4_K and Wv is Q4_K or Q6_K (M=1).
kernel void tv_kq_qkv_gemv_q4k_mixed(
    device const float* X [[buffer(0)]],
    device const uchar* Wq [[buffer(1)]],
    device const uchar* Wk [[buffer(2)]],
    device const uchar* Wv [[buffer(3)]],
    device float* QOut [[buffer(4)]],
    device float* KOut [[buffer(5)]],
    device float* VOut [[buffer(6)]],
    constant KqQkvMixedParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row0 = (tgid.x * 2u + tptg.y) * 2u;
    uint total = p.q_dim + 2u * p.kv_dim;
    if (row0 >= total) { return; }
    uint lane = tptg.x;
    if (row0 < p.q_dim) {
        ulong rb = ulong(p.blocks_per_row) * 144ul;
        device const uchar* base = Wq + ulong(row0) * rb;
        float2 res = kq_q4_k_dot2(X, base, base + rb, p.blocks_per_row, lane);
        if (lane == 0u) { QOut[row0] = res.x; QOut[row0 + 1u] = res.y; }
    } else if (row0 < p.q_dim + p.kv_dim) {
        uint lr = row0 - p.q_dim;
        ulong rb = ulong(p.blocks_per_row) * 144ul;
        device const uchar* base = Wk + ulong(lr) * rb;
        float2 res = kq_q4_k_dot2(X, base, base + rb, p.blocks_per_row, lane);
        if (lane == 0u) { KOut[lr] = res.x; KOut[lr + 1u] = res.y; }
    } else {
        uint lr = row0 - p.q_dim - p.kv_dim;
        if (p.v_is_q6k != 0u) {
            ulong rb = ulong(p.blocks_per_row) * 210ul;
            device const uchar* base = Wv + ulong(lr) * rb;
            float2 res = kq_q6_k_dot2(X, base, base + rb, p.blocks_per_row, lane);
            if (lane == 0u) { VOut[lr] = res.x; VOut[lr + 1u] = res.y; }
        } else {
            ulong rb = ulong(p.blocks_per_row) * 144ul;
            device const uchar* base = Wv + ulong(lr) * rb;
            float2 res = kq_q4_k_dot2(X, base, base + rb, p.blocks_per_row, lane);
            if (lane == 0u) { VOut[lr] = res.x; VOut[lr + 1u] = res.y; }
        }
    }
}

// Fused M=1 FFN Gate+Up + SwiGLU/GeGLU for Q4_K (1 output row = Gate + Up sharing X in regs).
kernel void tv_kq_ffn_geglu_q4_k_fast(
    device const float* X [[buffer(0)]],
    device const uchar* GateW [[buffer(1)]],
    device const uchar* UpW [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant KqGemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    ulong off = ulong(row) * ulong(p.blocks_per_row) * 144ul;
    float2 gu = kq_q4_k_dot2(X, GateW + off, UpW + off, p.blocks_per_row, tptg.x);
    if (tptg.x == 0u) {
        Out[row] = kq_ffn_act(gu.x, (p.m_tokens & 0x80000000u) != 0u) * gu.y;
    }
}

// =============================================================================
// 2) Dual-Path Apple M5 Metal 4 NAX / M1..M4 simdgroup_half8x8 BK=64 GEMMs
//    Single-pass low+high nibble unpack per 64-weight chunk + Q6_K register-
//    reused 128-element half unpack (zero redundant DRAM reloads).
// =============================================================================

inline void kq_load_x32x64_h(
    device const float* X, uint m_base, uint m_tokens, uint k_base, uint in_dim,
    uint tid, threadgroup half* tg_x)
{
    uint xm = tid >> 4u;
    uint xk = (tid & 15u) * 4u;
    uint gk = k_base + xk;
    for (uint rm = 0u; rm < 32u; rm += 8u) {
        uint m = m_base + rm + xm, dst = (rm + xm) * 64u + xk;
        if (m < m_tokens && gk + 4u <= in_dim) {
            *reinterpret_cast<threadgroup half4*>(tg_x + dst) =
                half4(*reinterpret_cast<device const float4*>(X + ulong(m) * ulong(in_dim) + ulong(gk)));
        } else {
            *reinterpret_cast<threadgroup half4*>(tg_x + dst) = half4(0.0h);
        }
    }
}

inline void kq_load_x64x64_h(
    device const float* X, uint m_base, uint m_tokens, uint k_base, uint in_dim,
    uint tid, threadgroup half* tg_x)
{
    uint xm = tid >> 4u;
    uint xk = (tid & 15u) * 4u;
    uint gk = k_base + xk;
    for (uint rm = 0u; rm < 64u; rm += 8u) {
        uint m = m_base + rm + xm, dst = (rm + xm) * 64u + xk;
        if (m < m_tokens && gk + 4u <= in_dim) {
            *reinterpret_cast<threadgroup half4*>(tg_x + dst) =
                half4(*reinterpret_cast<device const float4*>(X + ulong(m) * ulong(in_dim) + ulong(gk)));
        } else {
            *reinterpret_cast<threadgroup half4*>(tg_x + dst) = half4(0.0h);
        }
    }
}

inline void kq_load_x32x32_h(
    device const float* X, uint m_base, uint m_tokens, uint k_base, uint in_dim,
    uint tid, threadgroup half* tg_x)
{
    uint xm = tid >> 3u, xk = (tid & 7u) * 4u, gk = k_base + xk;
    for (uint rm = 0u; rm < 32u; rm += 16u) {
        uint m = m_base + rm + xm, dst = (rm + xm) * 32u + xk;
        if (m < m_tokens && gk + 4u <= in_dim) {
            *reinterpret_cast<threadgroup half4*>(tg_x + dst) =
                half4(*reinterpret_cast<device const float4*>(X + ulong(m) * ulong(in_dim) + ulong(gk)));
        } else {
            *reinterpret_cast<threadgroup half4*>(tg_x + dst) = half4(0.0h);
        }
    }
}

inline void kq_dequant_q4_k_chunk_pair(
    device const uchar* blk, uint chunk, uint k0, thread half4& out_lo, thread half4& out_hi)
{
    float d1, m1, d2, m2;
    kq_k4_chunk_scales(blk, chunk, d1, m1, d2, m2);
    uchar4 q = uchar4(*reinterpret_cast<device const packed_uchar4*>(blk + 16u + chunk * 32u + k0));
    out_lo = half4(fma(float4(d1), float4(q & 0x0Fu), -float4(m1)));
    out_hi = half4(fma(float4(d2), float4(q >> 4u),   -float4(m2)));
}

inline void kq_dequant_q5_k_chunk_pair(
    device const uchar* blk, uint chunk, uint k0, thread half4& out_lo, thread half4& out_hi)
{
    float d1, m1, d2, m2;
    kq_k4_chunk_scales(blk, chunk, d1, m1, d2, m2);
    uchar4 q = uchar4(*reinterpret_cast<device const packed_uchar4*>(blk + 48u + chunk * 32u + k0));
    uchar4 h = uchar4(*reinterpret_cast<device const packed_uchar4*>(blk + 16u + k0));
    uint sh_lo = chunk * 2u;
    uint sh_hi = sh_lo + 1u;
    float4 ql = float4((q & 0x0Fu) | (((h >> sh_lo) & 1u) << 4u));
    float4 qh = float4((q >> 4u)   | (((h >> sh_hi) & 1u) << 4u));
    out_lo = half4(fma(float4(d1), ql, -float4(m1)));
    out_hi = half4(fma(float4(d2), qh, -float4(m2)));
}

// Unpacks ALL 4 quads (16 weights) of a Q6_K 128-element half in ONE single DRAM read of ql0/ql1/qh/sc/d!
inline void kq_dequant_q6_k_half4(
    device const uchar* blk, uint half_idx, uint k0,
    thread half4& v0, thread half4& v1, thread half4& v2, thread half4& v3)
{
    uint is = k0 >> 4u;
    float d = kq_read_f16(blk + 208u);
    device const uchar* sc = blk + 192u + half_idx * 8u + is;
    device const uchar* ql_p = blk + half_idx * 64u + k0;
    uchar4 ql0 = uchar4(*reinterpret_cast<device const packed_uchar4*>(ql_p));
    uchar4 ql1 = uchar4(*reinterpret_cast<device const packed_uchar4*>(ql_p + 32u));
    uchar4 qh  = uchar4(*reinterpret_cast<device const packed_uchar4*>(blk + 128u + half_idx * 32u + k0));
    v0 = half4(float4(int4((ql0 & 0x0Fu) | (((qh >> 0u) & 3u) << 4u)) - 32) * (d * float(as_type<char>(sc[0u]))));
    v1 = half4(float4(int4((ql1 & 0x0Fu) | (((qh >> 2u) & 3u) << 4u)) - 32) * (d * float(as_type<char>(sc[2u]))));
    v2 = half4(float4(int4((ql0 >> 4u)   | (((qh >> 4u) & 3u) << 4u)) - 32) * (d * float(as_type<char>(sc[4u]))));
    v3 = half4(float4(int4((ql1 >> 4u)   | (((qh >> 6u) & 3u) << 4u)) - 32) * (d * float(as_type<char>(sc[6u]))));
}

#ifdef TV_USE_METAL4_NAX
#define KQ_G32_64_PROLOGUE() \
    constexpr auto desc = matmul2d_descriptor( \
        32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate); \
    matmul2d<desc, execution_simdgroups<4>> op; \
    auto tX = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_x, dextents<int, 2>(64, 32)); \
    auto tW = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_w, dextents<int, 2>(64, 32)); \
    auto cT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>(); \
    _Pragma("clang loop unroll(full)") \
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) { cT[i] = 0.0f; } }

#define KQ_G32_64_MMA() \
    op.run(tX, tW, cT); \
    threadgroup_barrier(mem_flags::mem_threadgroup)

#define KQ_G32_64_STORE() \
    _Pragma("clang loop unroll(full)") \
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) { \
        if (cT.is_valid_element(i)) { \
            auto idx = cT.get_multidimensional_index(i); \
            uint n = n_base + uint(idx[0]), m = m_base + uint(idx[1]); \
            if (m < p.m_tokens && n < p.out_dim) { Out[ulong(m) * ulong(p.out_dim) + ulong(n)] = cT[i]; } \
        } \
    }

#define KQ_G64_64_PROLOGUE() \
    constexpr auto desc = matmul2d_descriptor( \
        64, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate); \
    matmul2d<desc, execution_simdgroups<4>> op; \
    auto tX = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_x, dextents<int, 2>(64, 64)); \
    auto tW = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_w, dextents<int, 2>(64, 32)); \
    auto cT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>(); \
    _Pragma("clang loop unroll(full)") \
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) { cT[i] = 0.0f; } }

#define KQ_G64_64_MMA() \
    op.run(tX, tW, cT); \
    threadgroup_barrier(mem_flags::mem_threadgroup)

#define KQ_G64_64_STORE() KQ_G32_64_STORE()

#define KQ_G32_32_PROLOGUE() \
    constexpr auto desc = matmul2d_descriptor( \
        32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate); \
    matmul2d<desc, execution_simdgroups<4>> op; \
    auto tX = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_x, dextents<int, 2>(32, 32)); \
    auto tW = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_w, dextents<int, 2>(32, 32)); \
    auto cT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>(); \
    _Pragma("clang loop unroll(full)") \
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) { cT[i] = 0.0f; } }

#define KQ_G32_32_MMA() KQ_G32_64_MMA()
#define KQ_G32_32_STORE() KQ_G32_64_STORE()
#else
#define KQ_G32_64_PROLOGUE() \
    uint sg_m0 = (sg >> 1u) * 16u, sg_n0 = (sg & 1u) * 16u; \
    threadgroup float tg_ep[4 * 64]; \
    simdgroup_float8x8 acc[2][2]; \
    for (uint mi = 0u; mi < 2u; ++mi) for (uint nj = 0u; nj < 2u; ++nj) acc[mi][nj] = simdgroup_float8x8(0.0f);

#define KQ_G32_64_MMA() \
    for (uint k_sub = 0u; k_sub < 64u; k_sub += 8u) { \
        simdgroup_half8x8 a0, a1, b0, b1; \
        simdgroup_load(a0, &tg_x[(sg_m0 + 0u) * 64u + k_sub], 64ul); \
        simdgroup_load(a1, &tg_x[(sg_m0 + 8u) * 64u + k_sub], 64ul); \
        simdgroup_load(b0, &tg_w[(sg_n0 + 0u) * 64u + k_sub], 64ul, ulong2(0ul), true); \
        simdgroup_load(b1, &tg_w[(sg_n0 + 8u) * 64u + k_sub], 64ul, ulong2(0ul), true); \
        simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]); \
        simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]); \
        simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]); \
        simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup)

#define KQ_G32_64_STORE() \
    threadgroup float* ep = &tg_ep[sg * 64u]; \
    for (uint mi = 0u; mi < 2u; ++mi) for (uint nj = 0u; nj < 2u; ++nj) { \
        simdgroup_store(acc[mi][nj], ep, 8ul); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint idx = lane; idx < 64u; idx += 32u) { \
            uint m = m_base + sg_m0 + mi * 8u + (idx >> 3u), n = n_base + sg_n0 + nj * 8u + (idx & 7u); \
            if (m < p.m_tokens && n < p.out_dim) { Out[ulong(m) * ulong(p.out_dim) + ulong(n)] = ep[idx]; } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
    }

#define KQ_G64_64_PROLOGUE() \
    uint sg_m0 = (sg >> 1u) * 32u, sg_n0 = (sg & 1u) * 16u; \
    threadgroup float tg_ep[4 * 64]; \
    simdgroup_float8x8 acc[4][2]; \
    for (uint mi = 0u; mi < 4u; ++mi) for (uint nj = 0u; nj < 2u; ++nj) acc[mi][nj] = simdgroup_float8x8(0.0f);

#define KQ_G64_64_MMA() \
    for (uint k_sub = 0u; k_sub < 64u; k_sub += 8u) { \
        simdgroup_half8x8 a[4], b0, b1; \
        simdgroup_load(a[0], &tg_x[(sg_m0 + 0u)  * 64u + k_sub], 64ul); \
        simdgroup_load(a[1], &tg_x[(sg_m0 + 8u)  * 64u + k_sub], 64ul); \
        simdgroup_load(a[2], &tg_x[(sg_m0 + 16u) * 64u + k_sub], 64ul); \
        simdgroup_load(a[3], &tg_x[(sg_m0 + 24u) * 64u + k_sub], 64ul); \
        simdgroup_load(b0, &tg_w[(sg_n0 + 0u) * 64u + k_sub], 64ul, ulong2(0ul), true); \
        simdgroup_load(b1, &tg_w[(sg_n0 + 8u) * 64u + k_sub], 64ul, ulong2(0ul), true); \
        for (uint mi = 0u; mi < 4u; ++mi) { \
            simdgroup_multiply_accumulate(acc[mi][0], a[mi], b0, acc[mi][0]); \
            simdgroup_multiply_accumulate(acc[mi][1], a[mi], b1, acc[mi][1]); \
        } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup)

#define KQ_G64_64_STORE() \
    threadgroup float* ep = &tg_ep[sg * 64u]; \
    for (uint mi = 0u; mi < 4u; ++mi) for (uint nj = 0u; nj < 2u; ++nj) { \
        simdgroup_store(acc[mi][nj], ep, 8ul); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint idx = lane; idx < 64u; idx += 32u) { \
            uint m = m_base + sg_m0 + mi * 8u + (idx >> 3u), n = n_base + sg_n0 + nj * 8u + (idx & 7u); \
            if (m < p.m_tokens && n < p.out_dim) { Out[ulong(m) * ulong(p.out_dim) + ulong(n)] = ep[idx]; } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
    }

#define KQ_G32_32_PROLOGUE() KQ_G32_64_PROLOGUE()
#define KQ_G32_32_MMA() \
    for (uint k_sub = 0u; k_sub < 32u; k_sub += 8u) { \
        simdgroup_half8x8 a0, a1, b0, b1; \
        simdgroup_load(a0, &tg_x[(sg_m0 + 0u) * 32u + k_sub], 32ul); \
        simdgroup_load(a1, &tg_x[(sg_m0 + 8u) * 32u + k_sub], 32ul); \
        simdgroup_load(b0, &tg_w[(sg_n0 + 0u) * 32u + k_sub], 32ul, ulong2(0ul), true); \
        simdgroup_load(b1, &tg_w[(sg_n0 + 8u) * 32u + k_sub], 32ul, ulong2(0ul), true); \
        simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]); \
        simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]); \
        simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]); \
        simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup)
#define KQ_G32_32_STORE() KQ_G32_64_STORE()
#endif

#define KQ_GEMM_SIG() \
    device const float* X [[buffer(0)]], device const uchar* W [[buffer(1)]], \
    device float* Out [[buffer(2)]], constant KqGemvParams& p [[buffer(3)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint2 tptg [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]

// Compact 32x32x64 Q4_K / Q5_K GEMM (8 KB SRAM, single-pass lo+hi unpack)
#define KQ_DEFINE_GEMM32_K45(NAME, BLK_BYTES, PAIR_FN) \
kernel void NAME(KQ_GEMM_SIG()) { \
    uint tid = tptg.x, n_base = tgid.x * 32u, m_base = tgid.y * 32u; \
    threadgroup half tg_x[32 * 64], tg_w[32 * 64]; \
    KQ_G32_64_PROLOGUE(); \
    uint rn = tid >> 3u, k0 = (tid & 7u) * 4u; \
    for (uint sb = 0u; sb < p.blocks_per_row; ++sb) { \
        for (uint chunk = 0u; chunk < 4u; ++chunk) { \
            kq_load_x32x64_h(X, m_base, p.m_tokens, sb * 256u + chunk * 64u, p.in_dim, tid, tg_x); \
            for (uint ro = 0u; ro < 32u; ro += 16u) { \
                uint rl = ro + rn, n_row = n_base + rl; \
                half4 lo = half4(0.0h), hi = half4(0.0h); \
                if (n_row < p.out_dim) { \
                    device const uchar* blk = W + (ulong(n_row) * ulong(p.blocks_per_row) + ulong(sb)) * ulong(BLK_BYTES); \
                    PAIR_FN(blk, chunk, k0, lo, hi); \
                } \
                *reinterpret_cast<threadgroup half4*>(tg_w + rl * 64u + k0) = lo; \
                *reinterpret_cast<threadgroup half4*>(tg_w + rl * 64u + 32u + k0) = hi; \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            KQ_G32_64_MMA(); \
        } \
    } \
    KQ_G32_64_STORE(); \
}

// High-occupancy 64x32x64 Q4_K / Q5_K GEMM (12 KB SRAM, 2x TGs on narrow N, 1x weight read/64 tok)
#define KQ_DEFINE_GEMM64_K45(NAME, BLK_BYTES, PAIR_FN) \
kernel void NAME(KQ_GEMM_SIG()) { \
    uint tid = tptg.x, n_base = tgid.x * 32u, m_base = tgid.y * 64u; \
    threadgroup half tg_x[64 * 64], tg_w[32 * 64]; \
    KQ_G64_64_PROLOGUE(); \
    uint rn = tid >> 3u, k0 = (tid & 7u) * 4u; \
    for (uint sb = 0u; sb < p.blocks_per_row; ++sb) { \
        for (uint chunk = 0u; chunk < 4u; ++chunk) { \
            kq_load_x64x64_h(X, m_base, p.m_tokens, sb * 256u + chunk * 64u, p.in_dim, tid, tg_x); \
            for (uint ro = 0u; ro < 32u; ro += 16u) { \
                uint rl = ro + rn, n_row = n_base + rl; \
                half4 lo = half4(0.0h), hi = half4(0.0h); \
                if (n_row < p.out_dim) { \
                    device const uchar* blk = W + (ulong(n_row) * ulong(p.blocks_per_row) + ulong(sb)) * ulong(BLK_BYTES); \
                    PAIR_FN(blk, chunk, k0, lo, hi); \
                } \
                *reinterpret_cast<threadgroup half4*>(tg_w + rl * 64u + k0) = lo; \
                *reinterpret_cast<threadgroup half4*>(tg_w + rl * 64u + 32u + k0) = hi; \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            KQ_G64_64_MMA(); \
        } \
    } \
    KQ_G64_64_STORE(); \
}

KQ_DEFINE_GEMM32_K45(tv_kq_gemm32_q4_k, 144u, kq_dequant_q4_k_chunk_pair)
KQ_DEFINE_GEMM64_K45(tv_kq_gemm64_q4_k, 144u, kq_dequant_q4_k_chunk_pair)
KQ_DEFINE_GEMM32_K45(tv_kq_gemm32_q5_k, 176u, kq_dequant_q5_k_chunk_pair)
KQ_DEFINE_GEMM64_K45(tv_kq_gemm64_q5_k, 176u, kq_dequant_q5_k_chunk_pair)

// Compact 32x32x64 Q6_K GEMM (8 KB SRAM) with 128-elem half register reuse (ZERO redundant DRAM reads!)
kernel void tv_kq_gemm32_q6_k(KQ_GEMM_SIG()) {
    uint tid = tptg.x, n_base = tgid.x * 32u, m_base = tgid.y * 32u;
    threadgroup half tg_x[32 * 64], tg_w[32 * 64];
    KQ_G32_64_PROLOGUE();
    uint rn = tid >> 3u, k0 = (tid & 7u) * 4u;
    for (uint sb = 0u; sb < p.blocks_per_row; ++sb) {
        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            uint h_base = sb * 256u + half_idx * 128u;
            half4 r0_v0 = half4(0.0h), r0_v1 = half4(0.0h), r0_v2 = half4(0.0h), r0_v3 = half4(0.0h);
            half4 r1_v0 = half4(0.0h), r1_v1 = half4(0.0h), r1_v2 = half4(0.0h), r1_v3 = half4(0.0h);
            uint row0 = n_base + rn;
            if (row0 < p.out_dim) {
                device const uchar* blk = W + (ulong(row0) * ulong(p.blocks_per_row) + ulong(sb)) * 210ul;
                kq_dequant_q6_k_half4(blk, half_idx, k0, r0_v0, r0_v1, r0_v2, r0_v3);
            }
            uint row1 = n_base + 16u + rn;
            if (row1 < p.out_dim) {
                device const uchar* blk = W + (ulong(row1) * ulong(p.blocks_per_row) + ulong(sb)) * 210ul;
                kq_dequant_q6_k_half4(blk, half_idx, k0, r1_v0, r1_v1, r1_v2, r1_v3);
            }

            kq_load_x32x64_h(X, m_base, p.m_tokens, h_base, p.in_dim, tid, tg_x);
            *reinterpret_cast<threadgroup half4*>(tg_w + rn * 64u + k0) = r0_v0;
            *reinterpret_cast<threadgroup half4*>(tg_w + rn * 64u + 32u + k0) = r0_v1;
            *reinterpret_cast<threadgroup half4*>(tg_w + (16u + rn) * 64u + k0) = r1_v0;
            *reinterpret_cast<threadgroup half4*>(tg_w + (16u + rn) * 64u + 32u + k0) = r1_v1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            KQ_G32_64_MMA();

            kq_load_x32x64_h(X, m_base, p.m_tokens, h_base + 64u, p.in_dim, tid, tg_x);
            *reinterpret_cast<threadgroup half4*>(tg_w + rn * 64u + k0) = r0_v2;
            *reinterpret_cast<threadgroup half4*>(tg_w + rn * 64u + 32u + k0) = r0_v3;
            *reinterpret_cast<threadgroup half4*>(tg_w + (16u + rn) * 64u + k0) = r1_v2;
            *reinterpret_cast<threadgroup half4*>(tg_w + (16u + rn) * 64u + 32u + k0) = r1_v3;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            KQ_G32_64_MMA();
        }
    }
    KQ_G32_64_STORE();
}

// High-occupancy 64x32x64 Q6_K GEMM (12 KB SRAM) with 128-elem half register reuse (zero spill)
kernel void tv_kq_gemm64_q6_k(KQ_GEMM_SIG()) {
    uint tid = tptg.x, n_base = tgid.x * 32u, m_base = tgid.y * 64u;
    threadgroup half tg_x[64 * 64], tg_w[32 * 64];
    KQ_G64_64_PROLOGUE();
    uint rn = tid >> 3u, k0 = (tid & 7u) * 4u;
    for (uint sb = 0u; sb < p.blocks_per_row; ++sb) {
        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            uint h_base = sb * 256u + half_idx * 128u;
            half4 r0_v0 = half4(0.0h), r0_v1 = half4(0.0h), r0_v2 = half4(0.0h), r0_v3 = half4(0.0h);
            half4 r1_v0 = half4(0.0h), r1_v1 = half4(0.0h), r1_v2 = half4(0.0h), r1_v3 = half4(0.0h);
            uint row0 = n_base + rn;
            if (row0 < p.out_dim) {
                device const uchar* blk = W + (ulong(row0) * ulong(p.blocks_per_row) + ulong(sb)) * 210ul;
                kq_dequant_q6_k_half4(blk, half_idx, k0, r0_v0, r0_v1, r0_v2, r0_v3);
            }
            uint row1 = n_base + 16u + rn;
            if (row1 < p.out_dim) {
                device const uchar* blk = W + (ulong(row1) * ulong(p.blocks_per_row) + ulong(sb)) * 210ul;
                kq_dequant_q6_k_half4(blk, half_idx, k0, r1_v0, r1_v1, r1_v2, r1_v3);
            }

            kq_load_x64x64_h(X, m_base, p.m_tokens, h_base, p.in_dim, tid, tg_x);
            *reinterpret_cast<threadgroup half4*>(tg_w + rn * 64u + k0) = r0_v0;
            *reinterpret_cast<threadgroup half4*>(tg_w + rn * 64u + 32u + k0) = r0_v1;
            *reinterpret_cast<threadgroup half4*>(tg_w + (16u + rn) * 64u + k0) = r1_v0;
            *reinterpret_cast<threadgroup half4*>(tg_w + (16u + rn) * 64u + 32u + k0) = r1_v1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            KQ_G64_64_MMA();

            kq_load_x64x64_h(X, m_base, p.m_tokens, h_base + 64u, p.in_dim, tid, tg_x);
            *reinterpret_cast<threadgroup half4*>(tg_w + rn * 64u + k0) = r0_v2;
            *reinterpret_cast<threadgroup half4*>(tg_w + rn * 64u + 32u + k0) = r0_v3;
            *reinterpret_cast<threadgroup half4*>(tg_w + (16u + rn) * 64u + k0) = r1_v2;
            *reinterpret_cast<threadgroup half4*>(tg_w + (16u + rn) * 64u + 32u + k0) = r1_v3;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            KQ_G64_64_MMA();
        }
    }
    KQ_G64_64_STORE();
}

// Compact 32x32x32 Q8_0 GEMM (for Qwen3.5 ssm_alpha/beta and narrow Q8_0 projections).
kernel void tv_kq_gemm32_q8_0(KQ_GEMM_SIG()) {
    uint tid = tptg.x, n_base = tgid.x * 32u, m_base = tgid.y * 32u;
    threadgroup half tg_x[32 * 32], tg_w[32 * 32];
    KQ_G32_32_PROLOGUE();
    uint rn = tid >> 3u, k0 = (tid & 7u) * 4u;
    for (uint b = 0u; b < p.blocks_per_row; ++b) {
        kq_load_x32x32_h(X, m_base, p.m_tokens, b * 32u, p.in_dim, tid, tg_x);
        for (uint ro = 0u; ro < 32u; ro += 16u) {
            uint rl = ro + rn, n_row = n_base + rl;
            if (n_row < p.out_dim) {
                device const uchar* blk = W + (ulong(n_row) * ulong(p.blocks_per_row) + ulong(b)) * 34ul;
                float d = kq_read_f16(blk);
                char4 q4 = char4(*reinterpret_cast<device const packed_char4*>(blk + 2u + k0));
                *reinterpret_cast<threadgroup half4*>(tg_w + rl * 32u + k0) = half4(float4(q4) * d);
            } else {
                *reinterpret_cast<threadgroup half4*>(tg_w + rl * 32u + k0) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        KQ_G32_32_MMA();
    }
    KQ_G32_32_STORE();
}

// Fused Batched FFN Gate+Up + SwiGLU/GeGLU Q4_K (BM = 32, BN = 32, BK = 64, 12 KB SRAM).
kernel void tv_kq_ffn_geglu_gemm32_q4_k(
    device const float* X [[buffer(0)]],
    device const uchar* GateW [[buffer(1)]],
    device const uchar* UpW [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant KqGemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tid = tptg.x, n_base = tgid.x * 32u, m_base = tgid.y * 32u;
    bool swiglu = (p.m_tokens & 0x80000000u) != 0u;
    uint m_tok = p.m_tokens & 0x7FFFFFFFu;

    threadgroup half tg_x[32 * 64];
    threadgroup half tg_wg[32 * 64];
    threadgroup half tg_wu[32 * 64];

#ifdef TV_USE_METAL4_NAX
    constexpr auto desc = matmul2d_descriptor(
        32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tX  = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_x,  dextents<int, 2>(64, 32));
    auto tWg = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_wg, dextents<int, 2>(64, 32));
    auto tWu = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_wu, dextents<int, 2>(64, 32));
    auto gT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tWg), float>();
    auto uT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tWu), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < gT.get_capacity(); ++i) {
        if (gT.is_valid_element(i)) { gT[i] = 0.0f; uT[i] = 0.0f; }
    }
#else
    uint m0 = (sg >> 1u) * 16u, n0 = (sg & 1u) * 16u;
    threadgroup float tg_ep[4 * 128];
    simdgroup_float8x8 g_acc[2][2], u_acc[2][2];
    for (uint mi = 0u; mi < 2u; ++mi) for (uint nj = 0u; nj < 2u; ++nj) {
        g_acc[mi][nj] = simdgroup_float8x8(0.0f);
        u_acc[mi][nj] = simdgroup_float8x8(0.0f);
    }
#endif

    uint rn = tid >> 3u, k0 = (tid & 7u) * 4u;
    for (uint sb = 0u; sb < p.blocks_per_row; ++sb) {
        for (uint chunk = 0u; chunk < 4u; ++chunk) {
            kq_load_x32x64_h(X, m_base, m_tok, sb * 256u + chunk * 64u, p.in_dim, tid, tg_x);
            for (uint ro = 0u; ro < 32u; ro += 16u) {
                uint rl = ro + rn, n_row = n_base + rl;
                half4 glo = half4(0.0h), ghi = half4(0.0h), ulo = half4(0.0h), uhi = half4(0.0h);
                if (n_row < p.out_dim) {
                    ulong bo = (ulong(n_row) * ulong(p.blocks_per_row) + ulong(sb)) * 144ul;
                    kq_dequant_q4_k_chunk_pair(GateW + bo, chunk, k0, glo, ghi);
                    kq_dequant_q4_k_chunk_pair(UpW   + bo, chunk, k0, ulo, uhi);
                }
                *reinterpret_cast<threadgroup half4*>(tg_wg + rl * 64u + k0) = glo;
                *reinterpret_cast<threadgroup half4*>(tg_wg + rl * 64u + 32u + k0) = ghi;
                *reinterpret_cast<threadgroup half4*>(tg_wu + rl * 64u + k0) = ulo;
                *reinterpret_cast<threadgroup half4*>(tg_wu + rl * 64u + 32u + k0) = uhi;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef TV_USE_METAL4_NAX
            op.run(tX, tWg, gT);
            op.run(tX, tWu, uT);
#else
            for (uint k_sub = 0u; k_sub < 64u; k_sub += 8u) {
                simdgroup_half8x8 a0, a1, bg0, bg1, bu0, bu1;
                simdgroup_load(a0,  &tg_x[(m0 + 0u)  * 64u + k_sub], 64ul);
                simdgroup_load(a1,  &tg_x[(m0 + 8u)  * 64u + k_sub], 64ul);
                simdgroup_load(bg0, &tg_wg[(n0 + 0u) * 64u + k_sub], 64ul, ulong2(0ul), true);
                simdgroup_load(bg1, &tg_wg[(n0 + 8u) * 64u + k_sub], 64ul, ulong2(0ul), true);
                simdgroup_load(bu0, &tg_wu[(n0 + 0u) * 64u + k_sub], 64ul, ulong2(0ul), true);
                simdgroup_load(bu1, &tg_wu[(n0 + 8u) * 64u + k_sub], 64ul, ulong2(0ul), true);
                simdgroup_multiply_accumulate(g_acc[0][0], a0, bg0, g_acc[0][0]);
                simdgroup_multiply_accumulate(g_acc[0][1], a0, bg1, g_acc[0][1]);
                simdgroup_multiply_accumulate(g_acc[1][0], a1, bg0, g_acc[1][0]);
                simdgroup_multiply_accumulate(g_acc[1][1], a1, bg1, g_acc[1][1]);
                simdgroup_multiply_accumulate(u_acc[0][0], a0, bu0, u_acc[0][0]);
                simdgroup_multiply_accumulate(u_acc[0][1], a0, bu1, u_acc[0][1]);
                simdgroup_multiply_accumulate(u_acc[1][0], a1, bu0, u_acc[1][0]);
                simdgroup_multiply_accumulate(u_acc[1][1], a1, bu1, u_acc[1][1]);
            }
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

#ifdef TV_USE_METAL4_NAX
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < gT.get_capacity(); ++i) {
        if (gT.is_valid_element(i)) {
            auto idx = gT.get_multidimensional_index(i);
            uint n = n_base + uint(idx[0]), m = m_base + uint(idx[1]);
            if (m < m_tok && n < p.out_dim) {
                Out[ulong(m) * ulong(p.out_dim) + ulong(n)] = kq_ffn_act(gT[i], swiglu) * uT[i];
            }
        }
    }
#else
    threadgroup float* ep_g = &tg_ep[sg * 128u];
    threadgroup float* ep_u = ep_g + 64u;
    for (uint mi = 0u; mi < 2u; ++mi) for (uint nj = 0u; nj < 2u; ++nj) {
        simdgroup_store(g_acc[mi][nj], ep_g, 8ul);
        simdgroup_store(u_acc[mi][nj], ep_u, 8ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 64u; idx += 32u) {
            uint m = m_base + m0 + mi * 8u + (idx >> 3u), n = n_base + n0 + nj * 8u + (idx & 7u);
            if (m < m_tok && n < p.out_dim) {
                Out[ulong(m) * ulong(p.out_dim) + ulong(n)] = kq_ffn_act(ep_g[idx], swiglu) * ep_u[idx];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
}

// Fused Batched FFN Gate+Up + SwiGLU/GeGLU Q4_K (BM = 64, BN = 32, BK = 64, 16 KB SRAM).
kernel void tv_kq_ffn_geglu_gemm64_q4_k(
    device const float* X [[buffer(0)]],
    device const uchar* GateW [[buffer(1)]],
    device const uchar* UpW [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant KqGemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tid = tptg.x, n_base = tgid.x * 32u, m_base = tgid.y * 64u;
    bool swiglu = (p.m_tokens & 0x80000000u) != 0u;
    uint m_tok = p.m_tokens & 0x7FFFFFFFu;

    threadgroup half tg_x[64 * 64];
    threadgroup half tg_wg[32 * 64];
    threadgroup half tg_wu[32 * 64];

#ifdef TV_USE_METAL4_NAX
    constexpr auto desc = matmul2d_descriptor(
        64, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tX  = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_x,  dextents<int, 2>(64, 64));
    auto tWg = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_wg, dextents<int, 2>(64, 32));
    auto tWu = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_wu, dextents<int, 2>(64, 32));
    auto gT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tWg), float>();
    auto uT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tWu), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < gT.get_capacity(); ++i) {
        if (gT.is_valid_element(i)) { gT[i] = 0.0f; uT[i] = 0.0f; }
    }
#else
    uint m0 = (sg >> 1u) * 32u, n0 = (sg & 1u) * 16u;
    threadgroup float tg_ep[4 * 128];
    simdgroup_float8x8 g_acc[4][2], u_acc[4][2];
    for (uint mi = 0u; mi < 4u; ++mi) {
        g_acc[mi][0] = simdgroup_float8x8(0.0f); g_acc[mi][1] = simdgroup_float8x8(0.0f);
        u_acc[mi][0] = simdgroup_float8x8(0.0f); u_acc[mi][1] = simdgroup_float8x8(0.0f);
    }
#endif

    uint rn = tid >> 3u, k0 = (tid & 7u) * 4u;
    for (uint sb = 0u; sb < p.blocks_per_row; ++sb) {
        for (uint chunk = 0u; chunk < 4u; ++chunk) {
            kq_load_x64x64_h(X, m_base, m_tok, sb * 256u + chunk * 64u, p.in_dim, tid, tg_x);
            for (uint ro = 0u; ro < 32u; ro += 16u) {
                uint rl = ro + rn, n_row = n_base + rl;
                half4 glo = half4(0.0h), ghi = half4(0.0h), ulo = half4(0.0h), uhi = half4(0.0h);
                if (n_row < p.out_dim) {
                    ulong bo = (ulong(n_row) * ulong(p.blocks_per_row) + ulong(sb)) * 144ul;
                    kq_dequant_q4_k_chunk_pair(GateW + bo, chunk, k0, glo, ghi);
                    kq_dequant_q4_k_chunk_pair(UpW   + bo, chunk, k0, ulo, uhi);
                }
                *reinterpret_cast<threadgroup half4*>(tg_wg + rl * 64u + k0) = glo;
                *reinterpret_cast<threadgroup half4*>(tg_wg + rl * 64u + 32u + k0) = ghi;
                *reinterpret_cast<threadgroup half4*>(tg_wu + rl * 64u + k0) = ulo;
                *reinterpret_cast<threadgroup half4*>(tg_wu + rl * 64u + 32u + k0) = uhi;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef TV_USE_METAL4_NAX
            op.run(tX, tWg, gT);
            op.run(tX, tWu, uT);
#else
            for (uint k_sub = 0u; k_sub < 64u; k_sub += 8u) {
                simdgroup_half8x8 a[4], bg0, bg1, bu0, bu1;
                simdgroup_load(a[0], &tg_x[(m0 + 0u)  * 64u + k_sub], 64ul);
                simdgroup_load(a[1], &tg_x[(m0 + 8u)  * 64u + k_sub], 64ul);
                simdgroup_load(a[2], &tg_x[(m0 + 16u) * 64u + k_sub], 64ul);
                simdgroup_load(a[3], &tg_x[(m0 + 24u) * 64u + k_sub], 64ul);
                simdgroup_load(bg0, &tg_wg[(n0 + 0u) * 64u + k_sub], 64ul, ulong2(0ul), true);
                simdgroup_load(bg1, &tg_wg[(n0 + 8u) * 64u + k_sub], 64ul, ulong2(0ul), true);
                simdgroup_load(bu0, &tg_wu[(n0 + 0u) * 64u + k_sub], 64ul, ulong2(0ul), true);
                simdgroup_load(bu1, &tg_wu[(n0 + 8u) * 64u + k_sub], 64ul, ulong2(0ul), true);
                for (uint mi = 0u; mi < 4u; ++mi) {
                    simdgroup_multiply_accumulate(g_acc[mi][0], a[mi], bg0, g_acc[mi][0]);
                    simdgroup_multiply_accumulate(g_acc[mi][1], a[mi], bg1, g_acc[mi][1]);
                    simdgroup_multiply_accumulate(u_acc[mi][0], a[mi], bu0, u_acc[mi][0]);
                    simdgroup_multiply_accumulate(u_acc[mi][1], a[mi], bu1, u_acc[mi][1]);
                }
            }
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

#ifdef TV_USE_METAL4_NAX
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < gT.get_capacity(); ++i) {
        if (gT.is_valid_element(i)) {
            auto idx = gT.get_multidimensional_index(i);
            uint n = n_base + uint(idx[0]), m = m_base + uint(idx[1]);
            if (m < m_tok && n < p.out_dim) {
                Out[ulong(m) * ulong(p.out_dim) + ulong(n)] = kq_ffn_act(gT[i], swiglu) * uT[i];
            }
        }
    }
#else
    threadgroup float* ep_g = &tg_ep[sg * 128u];
    threadgroup float* ep_u = ep_g + 64u;
    for (uint mi = 0u; mi < 4u; ++mi) for (uint nj = 0u; nj < 2u; ++nj) {
        simdgroup_store(g_acc[mi][nj], ep_g, 8ul);
        simdgroup_store(u_acc[mi][nj], ep_u, 8ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 64u; idx += 32u) {
            uint m = m_base + m0 + mi * 8u + (idx >> 3u), n = n_base + n0 + nj * 8u + (idx & 7u);
            if (m < m_tok && n < p.out_dim) {
                Out[ulong(m) * ulong(p.out_dim) + ulong(n)] = kq_ffn_act(ep_g[idx], swiglu) * ep_u[idx];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
}
"#;
