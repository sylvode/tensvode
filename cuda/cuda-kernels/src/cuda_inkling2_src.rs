//! Header-free SM70–SM120 CUDA C++ kernels for full GPU-resident `inkling2_loop`
//! (`Inkling 2 Mini` / `TML-d24-varloop`) execution with zero intermediate PCIe syncs.
//!
//! Bit-faithful CUDA port of the 20 verified Metal resident kernels:
//! - Q8_0 token embedding + RMSNorm
//! - Depth attention residual mix + fused mix-depth-RMSNorm
//! - 4-controller varloop FP16 forget/gain gating
//! - 4-lane/block 2-row/warp Q8_0 GEMV + fused W_o post-conv/residual epilogue
//! - Static + dynamic causal short convolutions with L2 clip / V no-gamma RMSNorm
//! - 8-warp parallel SWA/Global GQA with relative-position bias, zero sink & sigmoid gate
//! - 128-expert Top-8 Sigmoid+Bias router
//! - Pure-ALU NVFP4 & Q5_K fused Gate+Up SITU MoE + flattened NVFP4/Q8_0 Down post-conv/residual
//! - 4-row/warp soft-capped Q8_0 LM head + 2-stage GPU Argmax

/// Complete header-free CUDA C++ source for `CudaResidentInkling2Session` (SM70 V100..SM120 Blackwell).
pub const CUDA_INKLING2_RESIDENT_SOURCE: &str = r#"
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;

__device__ __forceinline__ float ink2_f16_to_f32(uint16_t h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ uint16_t ink2_f32_to_f16(float f) {
    uint16_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float ink2_read_f16_le(const uint8_t* p) {
    uint16_t h = (uint16_t)p[0] | ((uint16_t)p[1] << 8u);
    return ink2_f16_to_f32(h);
}

__device__ __forceinline__ float ink2_warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float ink2_warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ uint32_t ink2_warp_min_u32(uint32_t v) {
    uint32_t o;
    o = __shfl_xor_sync(0xFFFFFFFFu, v, 16); if (o < v) v = o;
    o = __shfl_xor_sync(0xFFFFFFFFu, v, 8);  if (o < v) v = o;
    o = __shfl_xor_sync(0xFFFFFFFFu, v, 4);  if (o < v) v = o;
    o = __shfl_xor_sync(0xFFFFFFFFu, v, 2);  if (o < v) v = o;
    o = __shfl_xor_sync(0xFFFFFFFFu, v, 1);  if (o < v) v = o;
    return v;
}

__device__ __forceinline__ float ink2_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Branchless pure-ALU GGML NVFP4 E2M1 decode (2x-scaled).
__device__ __forceinline__ float ink2_e2m1_2x(uint32_t n) {
    uint32_t e = (n >> 1u) & 3u;
    uint32_t m = n & 1u;
    uint32_t mag = (e == 0u) ? m : ((2u | m) << (e - 1u));
    return (float)(((n & 8u) != 0u) ? -(int)mag : (int)mag);
}

// Branchless pure-ALU GGML NVFP4 UE4M3 scale decode (0.5x-scaled).
__device__ __forceinline__ float ink2_decode_ue4m3(uint8_t u) {
    if (u == 0x7Fu) return 0.0f;
    uint32_t b = (uint32_t)u & 0x7Fu;
    uint32_t e = b >> 3u;
    uint32_t m = b & 7u;
    return (e == 0u)
        ? ((float)m * 0.0009765625f)
        : __uint_as_float(((e + 119u) << 23u) | (m << 20u));
}

__device__ __forceinline__ void ink2_decode_fp4x8(uint32_t q, float4& wlo, float4& whi) {
    wlo = make_float4(
        ink2_e2m1_2x(q & 0xFu),
        ink2_e2m1_2x((q >> 8u) & 0xFu),
        ink2_e2m1_2x((q >> 16u) & 0xFu),
        ink2_e2m1_2x((q >> 24u) & 0xFu));
    whi = make_float4(
        ink2_e2m1_2x((q >> 4u) & 0xFu),
        ink2_e2m1_2x((q >> 12u) & 0xFu),
        ink2_e2m1_2x((q >> 20u) & 0xFu),
        ink2_e2m1_2x((q >> 28u) & 0xFu));
}

__device__ __forceinline__ void ink2_unpack_k4_scales(
    const uint8_t* blk,
    uint32_t& sc_lo,
    uint32_t& sc_hi,
    uint32_t& m_lo,
    uint32_t& m_hi)
{
    const uint8_t* s = blk + 4u;
    uint32_t u0 = (uint32_t)s[0] | ((uint32_t)s[1] << 8u) | ((uint32_t)s[2] << 16u) | ((uint32_t)s[3] << 24u);
    uint32_t u1 = (uint32_t)s[4] | ((uint32_t)s[5] << 8u) | ((uint32_t)s[6] << 16u) | ((uint32_t)s[7] << 24u);
    uint32_t u2 = (uint32_t)s[8] | ((uint32_t)s[9] << 8u) | ((uint32_t)s[10] << 16u) | ((uint32_t)s[11] << 24u);
    sc_lo = u0 & 0x3F3F3F3Fu;
    m_lo  = u1 & 0x3F3F3F3Fu;
    sc_hi = (u2 & 0x0F0F0F0Fu) | ((u0 & 0xC0C0C0C0u) >> 2u);
    m_hi  = ((u2 >> 4u) & 0x0F0F0F0Fu) | ((u1 & 0xC0C0C0C0u) >> 2u);
}

__device__ __forceinline__ float ink2_postconv_step(
    float x_cur,
    uint32_t c,
    uint32_t n_conv,
    const float* __restrict__ ConvW,
    float* __restrict__ ConvHist)
{
    uint32_t hlen = n_conv - 1u;
    uint64_t h_off = (uint64_t)c * (uint64_t)(hlen + 8u);
    uint64_t w_off = (uint64_t)c * (uint64_t)n_conv;
    float acc = 0.0f;
    for (uint32_t k = 0u; k < hlen; ++k) {
        acc = fmaf(ConvHist[h_off + k], ConvW[w_off + k], acc);
    }
    acc = fmaf(x_cur, ConvW[w_off + hlen], acc);
    for (uint32_t k = 0u; k + 1u < hlen; ++k) {
        ConvHist[h_off + k] = ConvHist[h_off + k + 1u];
    }
    if (hlen > 0u) ConvHist[h_off + hlen - 1u] = x_cur;
    return (x_cur + acc) * rsqrtf((float)(n_conv + 1u));
}

// --- Quantized row dot-product primitives (32-lane warp cooperative) ---

__device__ __forceinline__ float ink2_f16_row_dot(
    const float* __restrict__ X,
    const uint16_t* __restrict__ row_ptr,
    uint32_t in_dim,
    uint32_t lane)
{
    float acc = 0.0f;
    for (uint32_t i = lane; i < in_dim; i += 32u) {
        acc = fmaf(ink2_f16_to_f32(row_ptr[i]), X[i], acc);
    }
    return ink2_warp_sum(acc);
}

__device__ __forceinline__ float ink2_q8_0_row_dot_nosum(
    const float* __restrict__ X,
    const uint8_t* __restrict__ row_ptr,
    uint32_t blocks,
    uint32_t in_dim,
    uint32_t lane)
{
    uint32_t blk_in_warp = lane >> 2u;
    uint32_t sub_q = lane & 3u;
    uint32_t q_off = 2u + (sub_q << 3u);
    uint32_t x_off = sub_q << 3u;
    float acc = 0.0f;
    if (in_dim == blocks * 32u) {
        for (uint32_t b = blk_in_warp; b < blocks; b += 8u) {
            const uint8_t* blk = row_ptr + (uint64_t)b * 34ULL;
            uint32_t k_base = b * 32u + x_off;
            float d = ink2_read_f16_le(blk);
            const float4* xp = reinterpret_cast<const float4*>(X + k_base);
            float4 xv0 = xp[0], xv1 = xp[1];
            const int8_t* qp = reinterpret_cast<const int8_t*>(blk + q_off);
            float s = (float)qp[0] * xv0.x + (float)qp[1] * xv0.y
                    + (float)qp[2] * xv0.z + (float)qp[3] * xv0.w
                    + (float)qp[4] * xv1.x + (float)qp[5] * xv1.y
                    + (float)qp[6] * xv1.z + (float)qp[7] * xv1.w;
            acc = fmaf(d, s, acc);
        }
    } else {
        for (uint32_t b = blk_in_warp; b < blocks; b += 8u) {
            const uint8_t* blk = row_ptr + (uint64_t)b * 34ULL;
            uint32_t k_base = b * 32u + x_off;
            float d = ink2_read_f16_le(blk);
            float s = 0.0f;
            const int8_t* qp = reinterpret_cast<const int8_t*>(blk + q_off);
            for (uint32_t j = 0u; j < 8u; ++j) {
                uint32_t idx = k_base + j;
                if (idx < in_dim) s = fmaf((float)qp[j], X[idx], s);
            }
            acc = fmaf(d, s, acc);
        }
    }
    return acc;
}

__device__ __forceinline__ float2 ink2_q8_0_row_dot2(
    const float* __restrict__ X,
    const uint8_t* __restrict__ r0,
    const uint8_t* __restrict__ r1,
    uint32_t blocks,
    uint32_t in_dim,
    uint32_t lane)
{
    uint32_t blk_in_warp = lane >> 2u;
    uint32_t sub_q = lane & 3u;
    uint32_t q_off = 2u + (sub_q << 3u);
    uint32_t x_off = sub_q << 3u;
    float acc0 = 0.0f, acc1 = 0.0f;
    if (in_dim == blocks * 32u) {
        for (uint32_t b = blk_in_warp; b < blocks; b += 8u) {
            uint64_t boff = (uint64_t)b * 34ULL;
            const uint8_t* b0 = r0 + boff;
            const uint8_t* b1 = r1 + boff;
            uint32_t k_base = b * 32u + x_off;
            float d0 = ink2_read_f16_le(b0);
            float d1 = ink2_read_f16_le(b1);
            const float4* xp = reinterpret_cast<const float4*>(X + k_base);
            float4 xv0 = xp[0], xv1 = xp[1];
            const int8_t* q0 = reinterpret_cast<const int8_t*>(b0 + q_off);
            const int8_t* q1 = reinterpret_cast<const int8_t*>(b1 + q_off);
            float s0 = (float)q0[0] * xv0.x + (float)q0[1] * xv0.y
                     + (float)q0[2] * xv0.z + (float)q0[3] * xv0.w
                     + (float)q0[4] * xv1.x + (float)q0[5] * xv1.y
                     + (float)q0[6] * xv1.z + (float)q0[7] * xv1.w;
            float s1 = (float)q1[0] * xv0.x + (float)q1[1] * xv0.y
                     + (float)q1[2] * xv0.z + (float)q1[3] * xv0.w
                     + (float)q1[4] * xv1.x + (float)q1[5] * xv1.y
                     + (float)q1[6] * xv1.z + (float)q1[7] * xv1.w;
            acc0 = fmaf(d0, s0, acc0);
            acc1 = fmaf(d1, s1, acc1);
        }
    } else {
        acc0 = ink2_q8_0_row_dot_nosum(X, r0, blocks, in_dim, lane);
        acc1 = ink2_q8_0_row_dot_nosum(X, r1, blocks, in_dim, lane);
    }
    return make_float2(ink2_warp_sum(acc0), ink2_warp_sum(acc1));
}

__device__ __forceinline__ float4 ink2_q8_0_row_dot4(
    const float* __restrict__ X,
    const uint8_t* __restrict__ r0,
    uint64_t row_bytes,
    uint32_t blocks,
    uint32_t in_dim,
    uint32_t lane)
{
    uint32_t blk_in_warp = lane >> 2u;
    uint32_t sub_q = lane & 3u;
    uint32_t q_off = 2u + (sub_q << 3u);
    uint32_t x_off = sub_q << 3u;
    const uint8_t* r1 = r0 + row_bytes;
    const uint8_t* r2 = r1 + row_bytes;
    const uint8_t* r3 = r2 + row_bytes;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (in_dim == blocks * 32u) {
        for (uint32_t b = blk_in_warp; b < blocks; b += 8u) {
            uint64_t boff = (uint64_t)b * 34ULL;
            const uint8_t* b0 = r0 + boff;
            const uint8_t* b1 = r1 + boff;
            const uint8_t* b2 = r2 + boff;
            const uint8_t* b3 = r3 + boff;
            uint32_t k_base = b * 32u + x_off;
            const float4* xp = reinterpret_cast<const float4*>(X + k_base);
            float4 xv0 = xp[0], xv1 = xp[1];
            const int8_t* q0 = reinterpret_cast<const int8_t*>(b0 + q_off);
            const int8_t* q1 = reinterpret_cast<const int8_t*>(b1 + q_off);
            const int8_t* q2 = reinterpret_cast<const int8_t*>(b2 + q_off);
            const int8_t* q3 = reinterpret_cast<const int8_t*>(b3 + q_off);
            float s0 = (float)q0[0]*xv0.x + (float)q0[1]*xv0.y + (float)q0[2]*xv0.z + (float)q0[3]*xv0.w
                     + (float)q0[4]*xv1.x + (float)q0[5]*xv1.y + (float)q0[6]*xv1.z + (float)q0[7]*xv1.w;
            float s1 = (float)q1[0]*xv0.x + (float)q1[1]*xv0.y + (float)q1[2]*xv0.z + (float)q1[3]*xv0.w
                     + (float)q1[4]*xv1.x + (float)q1[5]*xv1.y + (float)q1[6]*xv1.z + (float)q1[7]*xv1.w;
            float s2 = (float)q2[0]*xv0.x + (float)q2[1]*xv0.y + (float)q2[2]*xv0.z + (float)q2[3]*xv0.w
                     + (float)q2[4]*xv1.x + (float)q2[5]*xv1.y + (float)q2[6]*xv1.z + (float)q2[7]*xv1.w;
            float s3 = (float)q3[0]*xv0.x + (float)q3[1]*xv0.y + (float)q3[2]*xv0.z + (float)q3[3]*xv0.w
                     + (float)q3[4]*xv1.x + (float)q3[5]*xv1.y + (float)q3[6]*xv1.z + (float)q3[7]*xv1.w;
            acc0 = fmaf(ink2_read_f16_le(b0), s0, acc0);
            acc1 = fmaf(ink2_read_f16_le(b1), s1, acc1);
            acc2 = fmaf(ink2_read_f16_le(b2), s2, acc2);
            acc3 = fmaf(ink2_read_f16_le(b3), s3, acc3);
        }
    } else {
        float2 p01 = ink2_q8_0_row_dot2(X, r0, r1, blocks, in_dim, lane);
        float2 p23 = ink2_q8_0_row_dot2(X, r2, r3, blocks, in_dim, lane);
        return make_float4(p01.x, p01.y, p23.x, p23.y);
    }
    return make_float4(ink2_warp_sum(acc0), ink2_warp_sum(acc1), ink2_warp_sum(acc2), ink2_warp_sum(acc3));
}

__device__ __forceinline__ float ink2_nvfp4_row_dot_nosum(
    const float* __restrict__ X,
    const uint8_t* __restrict__ row_ptr,
    uint32_t blocks,
    uint32_t in_dim,
    uint32_t lane)
{
    uint32_t blk_in_warp = lane >> 2u;
    uint32_t sub = lane & 3u;
    uint32_t q_off = 4u + (sub << 3u);
    uint32_t x_off = sub << 4u;
    float acc = 0.0f;
    if (in_dim == blocks * 64u) {
        for (uint32_t b = blk_in_warp; b < blocks; b += 8u) {
            const uint8_t* blk = row_ptr + (uint64_t)b * 36ULL;
            float sc = ink2_decode_ue4m3(blk[sub]);
            const uint32_t* qp = reinterpret_cast<const uint32_t*>(blk + q_off);
            uint32_t k_base = b * 64u + x_off;
            const float4* xp = reinterpret_cast<const float4*>(X + k_base);
            float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float4 w0, w1, w2, w3;
            ink2_decode_fp4x8(qp[0], w0, w2);
            ink2_decode_fp4x8(qp[1], w1, w3);
            float s = (w0.x*x0.x + w0.y*x0.y + w0.z*x0.z + w0.w*x0.w)
                    + (w1.x*x1.x + w1.y*x1.y + w1.z*x1.z + w1.w*x1.w)
                    + (w2.x*x2.x + w2.y*x2.y + w2.z*x2.z + w2.w*x2.w)
                    + (w3.x*x3.x + w3.y*x3.y + w3.z*x3.z + w3.w*x3.w);
            acc = fmaf(sc, s, acc);
        }
    } else {
        for (uint32_t b = blk_in_warp; b < blocks; b += 8u) {
            const uint8_t* blk = row_ptr + (uint64_t)b * 36ULL;
            float sc = ink2_decode_ue4m3(blk[sub]);
            const uint8_t* qs = blk + q_off;
            uint32_t k_base = b * 64u + x_off;
            float sub_dot = 0.0f;
            for (uint32_t j = 0u; j < 8u; ++j) {
                uint8_t q = qs[j];
                uint32_t k_lo = k_base + j;
                uint32_t k_hi = k_lo + 8u;
                if (k_lo < in_dim) sub_dot = fmaf(ink2_e2m1_2x(q & 0x0Fu), X[k_lo], sub_dot);
                if (k_hi < in_dim) sub_dot = fmaf(ink2_e2m1_2x(q >> 4u), X[k_hi], sub_dot);
            }
            acc = fmaf(sc, sub_dot, acc);
        }
    }
    return acc;
}

__device__ __forceinline__ float2 ink2_nvfp4_row_dot2(
    const float* __restrict__ X,
    const uint8_t* __restrict__ r0,
    const uint8_t* __restrict__ r1,
    uint32_t blocks,
    uint32_t in_dim,
    uint32_t lane)
{
    uint32_t blk_in_warp = lane >> 2u;
    uint32_t sub = lane & 3u;
    uint32_t q_off = 4u + (sub << 3u);
    uint32_t x_off = sub << 4u;
    float acc0 = 0.0f, acc1 = 0.0f;
    if (in_dim == blocks * 64u) {
        for (uint32_t b = blk_in_warp; b < blocks; b += 8u) {
            uint64_t boff = (uint64_t)b * 36ULL;
            const uint8_t* b0 = r0 + boff;
            const uint8_t* b1 = r1 + boff;
            float sc0 = ink2_decode_ue4m3(b0[sub]);
            float sc1 = ink2_decode_ue4m3(b1[sub]);
            uint32_t k_base = b * 64u + x_off;
            const float4* xp = reinterpret_cast<const float4*>(X + k_base);
            float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];

            const uint32_t* qp0 = reinterpret_cast<const uint32_t*>(b0 + q_off);
            float4 g0, g1, g2, g3;
            ink2_decode_fp4x8(qp0[0], g0, g2);
            ink2_decode_fp4x8(qp0[1], g1, g3);
            float sg = (g0.x*x0.x + g0.y*x0.y + g0.z*x0.z + g0.w*x0.w)
                     + (g1.x*x1.x + g1.y*x1.y + g1.z*x1.z + g1.w*x1.w)
                     + (g2.x*x2.x + g2.y*x2.y + g2.z*x2.z + g2.w*x2.w)
                     + (g3.x*x3.x + g3.y*x3.y + g3.z*x3.z + g3.w*x3.w);
            acc0 = fmaf(sc0, sg, acc0);

            const uint32_t* qp1 = reinterpret_cast<const uint32_t*>(b1 + q_off);
            float4 u0, u1, u2, u3;
            ink2_decode_fp4x8(qp1[0], u0, u2);
            ink2_decode_fp4x8(qp1[1], u1, u3);
            float su = (u0.x*x0.x + u0.y*x0.y + u0.z*x0.z + u0.w*x0.w)
                     + (u1.x*x1.x + u1.y*x1.y + u1.z*x1.z + u1.w*x1.w)
                     + (u2.x*x2.x + u2.y*x2.y + u2.z*x2.z + u2.w*x2.w)
                     + (u3.x*x3.x + u3.y*x3.y + u3.z*x3.z + u3.w*x3.w);
            acc1 = fmaf(sc1, su, acc1);
        }
    } else {
        acc0 = ink2_nvfp4_row_dot_nosum(X, r0, blocks, in_dim, lane);
        acc1 = ink2_nvfp4_row_dot_nosum(X, r1, blocks, in_dim, lane);
    }
    return make_float2(ink2_warp_sum(acc0), ink2_warp_sum(acc1));
}

__device__ __forceinline__ float2 ink2_q5_k_row_dot2(
    const float* __restrict__ X,
    const uint8_t* __restrict__ r0,
    const uint8_t* __restrict__ r1,
    uint32_t blocks,
    uint32_t in_dim,
    uint32_t lane)
{
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t b = 0u; b < blocks; ++b) {
        uint64_t boff = (uint64_t)b * 176ULL;
        const uint8_t* b0 = r0 + boff;
        const uint8_t* b1 = r1 + boff;
        float d0 = ink2_read_f16_le(b0);
        float dm0 = ink2_read_f16_le(b0 + 2u);
        float d1_g = ink2_read_f16_le(b1);
        float dm1_g = ink2_read_f16_le(b1 + 2u);
        uint32_t s0_lo, s0_hi, m0_lo, m0_hi;
        uint32_t s1_lo, s1_hi, m1_lo, m1_hi;
        ink2_unpack_k4_scales(b0, s0_lo, s0_hi, m0_lo, m0_hi);
        ink2_unpack_k4_scales(b1, s1_lo, s1_hi, m1_lo, m1_hi);
        uint8_t qh0 = b0[16u + lane];
        uint8_t qh1 = b1[16u + lane];
        const uint8_t* qs0 = b0 + 48u;
        const uint8_t* qs1 = b1 + 48u;
        uint32_t k_base = b * 256u;

        #pragma unroll
        for (uint32_t chunk = 0u; chunk < 4u; ++chunk) {
            uint32_t sh = (chunk & 1u) * 16u;
            uint32_t sw0 = (chunk < 2u) ? s0_lo : s0_hi;
            uint32_t mw0 = (chunk < 2u) ? m0_lo : m0_hi;
            uint32_t sw1 = (chunk < 2u) ? s1_lo : s1_hi;
            uint32_t mw1 = (chunk < 2u) ? m1_lo : m1_hi;
            float a0 = d0 * (float)((sw0 >> sh) & 0xFFu), n0 = dm0 * (float)((mw0 >> sh) & 0xFFu);
            float b0s = d0 * (float)((sw0 >> (sh + 8u)) & 0xFFu), n0h = dm0 * (float)((mw0 >> (sh + 8u)) & 0xFFu);
            float a1 = d1_g * (float)((sw1 >> sh) & 0xFFu), n1 = dm1_g * (float)((mw1 >> sh) & 0xFFu);
            float b1s = d1_g * (float)((sw1 >> (sh + 8u)) & 0xFFu), n1h = dm1_g * (float)((mw1 >> (sh + 8u)) & 0xFFu);

            uint32_t idx_lo = k_base + chunk * 64u + lane;
            uint32_t idx_hi = idx_lo + 32u;
            float xl = (idx_lo < in_dim) ? X[idx_lo] : 0.0f;
            float xh = (idx_hi < in_dim) ? X[idx_hi] : 0.0f;
            uint32_t u1 = 1u << (chunk * 2u);
            uint32_t u2 = u1 << 1u;

            uint8_t q0 = qs0[chunk * 32u + lane];
            acc0 = fmaf(fmaf(a0, (float)((q0 & 0x0Fu) + (((qh0 & u1) != 0u) ? 16u : 0u)), -n0), xl, acc0);
            acc0 = fmaf(fmaf(b0s, (float)((q0 >> 4u) + (((qh0 & u2) != 0u) ? 16u : 0u)), -n0h), xh, acc0);

            uint8_t q1 = qs1[chunk * 32u + lane];
            acc1 = fmaf(fmaf(a1, (float)((q1 & 0x0Fu) + (((qh1 & u1) != 0u) ? 16u : 0u)), -n1), xl, acc1);
            acc1 = fmaf(fmaf(b1s, (float)((q1 >> 4u) + (((qh1 & u2) != 0u) ? 16u : 0u)), -n1h), xh, acc1);
        }
    }
    return make_float2(ink2_warp_sum(acc0), ink2_warp_sum(acc1));
}

// --- 20 Resident Kernels ---

// 1) Token embedding lookup (Q8_0) + RMSNorm with gamma (1 block of 256 threads).
extern "C" __global__ void tv_ink2_embd_q8_0_norm(
    const uint8_t* __restrict__ TokenEmbd,
    const float* __restrict__ NormW,
    float* __restrict__ Out,
    uint32_t token_id,
    uint32_t n_embd,
    uint32_t blocks,
    float eps)
{
    __shared__ float sg_sq[8];
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint64_t row_bytes = (uint64_t)blocks * 34ULL;
    const uint8_t* row_ptr = TokenEmbd + (uint64_t)token_id * row_bytes;

    float sq = 0.0f;
    for (uint32_t i = tid; i < n_embd; i += 256u) {
        uint32_t b = i >> 5u;
        uint32_t j = i & 31u;
        const uint8_t* blk = row_ptr + (uint64_t)b * 34ULL;
        float d = ink2_read_f16_le(blk);
        float v = d * (float)((int8_t)blk[2u + j]);
        Out[i] = v;
        sq = fmaf(v, v, sq);
    }
    float s = ink2_warp_sum(sq);
    if (lane == 0u) sg_sq[warp] = s;
    __syncthreads();
    float total = 0.0f;
    for (uint32_t g = 0u; g < 8u; ++g) total += sg_sq[g];
    float inv = rsqrtf(total / (float)n_embd + eps);
    for (uint32_t i = tid; i < n_embd; i += 256u) {
        Out[i] = Out[i] * inv * NormW[i];
    }
}

// 2) Fast GPU buffer copy.
extern "C" __global__ void tv_ink2_copy_f32(
    const float* __restrict__ Src,
    float* __restrict__ Dst,
    uint32_t src_off,
    uint32_t dst_off,
    uint32_t count)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < count) Dst[dst_off + gid] = Src[src_off + gid];
}

// 2b) Stage 2b in-loop gated residual writeback (`pass=1 -> pass=2`, applied strictly once).
extern "C" __global__ void tv_ink2_add_scaled_f32(
    float* __restrict__ Dst,
    const float* __restrict__ Delta,
    float scale,
    uint32_t count)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < count) Dst[gid] = fmaf(scale, Delta[gid], Dst[gid]);
}

// 3) RMSNorm (optional gamma, optional dst_off).
extern "C" __global__ void tv_ink2_rmsnorm(
    const float* __restrict__ Src,
    const float* __restrict__ Gamma,
    float* __restrict__ Dst,
    uint32_t n_embd,
    uint32_t dst_off,
    float eps,
    uint32_t has_gamma)
{
    __shared__ float sg_sq[8];
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    float sq = 0.0f;
    for (uint32_t i = tid; i < n_embd; i += 256u) {
        float v = Src[i];
        sq = fmaf(v, v, sq);
    }
    float s = ink2_warp_sum(sq);
    if (lane == 0u) sg_sq[warp] = s;
    __syncthreads();
    float total = 0.0f;
    for (uint32_t g = 0u; g < 8u; ++g) total += sg_sq[g];
    float inv = rsqrtf(total / (float)n_embd + eps);
    if (has_gamma != 0u) {
        for (uint32_t i = tid; i < n_embd; i += 256u) Dst[dst_off + i] = Src[i] * inv * Gamma[i];
    } else {
        for (uint32_t i = tid; i < n_embd; i += 256u) Dst[dst_off + i] = Src[i] * inv;
    }
}

// 4) Depth attention residual mix (1 block of 256 threads per query).
extern "C" __global__ void tv_ink2_mix_depth(
    const float* __restrict__ BlocksNorm,
    const float* __restrict__ Cur,
    const float* __restrict__ Query,
    float* __restrict__ Out,
    uint32_t n_embd,
    uint32_t n_blocks,
    uint32_t n_queries)
{
    uint32_t q_idx = blockIdx.x;
    if (q_idx >= n_queries) return;
    __shared__ float sg_red[17][8];
    __shared__ float weights[17];

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;

    const float* qv = Query + (uint64_t)q_idx * (uint64_t)n_embd;
    float cur_sq = 0.0f, cur_dot = 0.0f;
    for (uint32_t i = tid; i < n_embd; i += 256u) {
        float cv = Cur[i];
        cur_sq = fmaf(cv, cv, cur_sq);
        cur_dot = fmaf(cv, qv[i], cur_dot);
    }
    float s_sq = ink2_warp_sum(cur_sq);
    float s_cd = ink2_warp_sum(cur_dot);
    if (lane == 0u) {
        sg_red[16][warp] = s_sq;
        sg_red[n_blocks][warp] = s_cd;
    }
    for (uint32_t st = 0u; st < n_blocks; ++st) {
        const float* bv = BlocksNorm + (uint64_t)st * (uint64_t)n_embd;
        float dot = 0.0f;
        for (uint32_t i = tid; i < n_embd; i += 256u) dot = fmaf(bv[i], qv[i], dot);
        float ds = ink2_warp_sum(dot);
        if (lane == 0u) sg_red[st][warp] = ds;
    }
    __syncthreads();

    if (tid == 0u) {
        float cur_tot = 0.0f;
        for (uint32_t g = 0u; g < 8u; ++g) cur_tot += sg_red[16][g];
        float cur_inv = rsqrtf(cur_tot / (float)n_embd + 1e-6f);
        float inv_sqrt = rsqrtf((float)n_embd);
        uint32_t n_states = n_blocks + 1u;
        float max_s = -1e30f;
        for (uint32_t st = 0u; st < n_states; ++st) {
            float tot = 0.0f;
            for (uint32_t g = 0u; g < 8u; ++g) tot += sg_red[st][g];
            float sc = (st == n_blocks) ? (tot * cur_inv * inv_sqrt) : (tot * inv_sqrt);
            weights[st] = sc;
            if (sc > max_s) max_s = sc;
        }
        float sum_e = 0.0f;
        for (uint32_t st = 0u; st < n_states; ++st) {
            weights[st] = expf(weights[st] - max_s);
            sum_e += weights[st];
        }
        float inv_sum = 1.0f / sum_e;
        for (uint32_t st = 0u; st < n_blocks; ++st) weights[st] *= inv_sum;
        weights[n_blocks] = (weights[n_blocks] * inv_sum) * cur_inv;
    }
    __syncthreads();

    float* dst = Out + (uint64_t)q_idx * (uint64_t)n_embd;
    float w_cur = weights[n_blocks];
    for (uint32_t i = tid; i < n_embd; i += 256u) {
        float acc = Cur[i] * w_cur;
        for (uint32_t st = 0u; st < n_blocks; ++st) {
            acc = fmaf(weights[st], BlocksNorm[(uint64_t)st * (uint64_t)n_embd + i], acc);
        }
        dst[i] = acc;
    }
}

// 4b) Fused depth attention residual mix + RMSNorm.
extern "C" __global__ void tv_ink2_mix_depth_rmsnorm(
    const float* __restrict__ BlocksNorm,
    const float* __restrict__ Cur,
    const float* __restrict__ Query,
    const float* __restrict__ Gamma,
    float* __restrict__ Out,
    uint32_t n_embd,
    uint32_t n_blocks,
    uint32_t n_queries,
    uint32_t gamma_stride,
    float eps)
{
    uint32_t q_idx = blockIdx.x;
    if (q_idx >= n_queries) return;
    __shared__ float sg_red[17][8];
    __shared__ float weights[17];

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;

    const float* qv = Query + (uint64_t)q_idx * (uint64_t)n_embd;
    float cur_sq = 0.0f, cur_dot = 0.0f;
    for (uint32_t i = tid; i < n_embd; i += 256u) {
        float cv = Cur[i];
        cur_sq = fmaf(cv, cv, cur_sq);
        cur_dot = fmaf(cv, qv[i], cur_dot);
    }
    float s_sq = ink2_warp_sum(cur_sq);
    float s_cd = ink2_warp_sum(cur_dot);
    if (lane == 0u) {
        sg_red[16][warp] = s_sq;
        sg_red[n_blocks][warp] = s_cd;
    }
    for (uint32_t st = 0u; st < n_blocks; ++st) {
        const float* bv = BlocksNorm + (uint64_t)st * (uint64_t)n_embd;
        float dot = 0.0f;
        for (uint32_t i = tid; i < n_embd; i += 256u) dot = fmaf(bv[i], qv[i], dot);
        float ds = ink2_warp_sum(dot);
        if (lane == 0u) sg_red[st][warp] = ds;
    }
    __syncthreads();

    if (tid == 0u) {
        float cur_tot = 0.0f;
        for (uint32_t g = 0u; g < 8u; ++g) cur_tot += sg_red[16][g];
        float cur_inv = rsqrtf(cur_tot / (float)n_embd + 1e-6f);
        float inv_sqrt = rsqrtf((float)n_embd);
        uint32_t n_states = n_blocks + 1u;
        float max_s = -1e30f;
        for (uint32_t st = 0u; st < n_states; ++st) {
            float tot = 0.0f;
            for (uint32_t g = 0u; g < 8u; ++g) tot += sg_red[st][g];
            float sc = (st == n_blocks) ? (tot * cur_inv * inv_sqrt) : (tot * inv_sqrt);
            weights[st] = sc;
            if (sc > max_s) max_s = sc;
        }
        float sum_e = 0.0f;
        for (uint32_t st = 0u; st < n_states; ++st) {
            weights[st] = expf(weights[st] - max_s);
            sum_e += weights[st];
        }
        float inv_sum = 1.0f / sum_e;
        for (uint32_t st = 0u; st < n_blocks; ++st) weights[st] *= inv_sum;
        weights[n_blocks] = (weights[n_blocks] * inv_sum) * cur_inv;
    }
    __syncthreads();

    float* dst = Out + (uint64_t)q_idx * (uint64_t)n_embd;
    float w_cur = weights[n_blocks];
    float out_sq = 0.0f;
    for (uint32_t i = tid; i < n_embd; i += 256u) {
        float acc = Cur[i] * w_cur;
        for (uint32_t st = 0u; st < n_blocks; ++st) {
            acc = fmaf(weights[st], BlocksNorm[(uint64_t)st * (uint64_t)n_embd + i], acc);
        }
        dst[i] = acc;
        out_sq = fmaf(acc, acc, out_sq);
    }
    float os = ink2_warp_sum(out_sq);
    if (lane == 0u) sg_red[0][warp] = os;
    __syncthreads();
    float o_tot = 0.0f;
    for (uint32_t g = 0u; g < 8u; ++g) o_tot += sg_red[0][g];
    float o_inv = rsqrtf(o_tot / (float)n_embd + eps);
    const float* gm = Gamma + (uint64_t)q_idx * (uint64_t)gamma_stride;
    for (uint32_t i = tid; i < n_embd; i += 256u) {
        dst[i] = dst[i] * o_inv * gm[i];
    }
}

// 5) Batched pair RMSNorm (no gamma, 1e-6). Grid: (2, n_branches, 1), Block: (256, 1, 1).
extern "C" __global__ void tv_ink2_rmsnorm_pair_batch(
    const float* __restrict__ Cur,
    const float* __restrict__ Msg,
    float* __restrict__ Out,
    uint32_t n_embd,
    uint32_t n_branches,
    uint32_t cur_base,
    uint32_t msg_base)
{
    uint32_t which = blockIdx.x;
    uint32_t b = blockIdx.y;
    if (b >= n_branches) return;
    __shared__ float sg_sq[8];
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;

    const float* src = (which == 0u)
        ? (Cur + (uint64_t)(cur_base + b * n_embd))
        : (Msg + (uint64_t)(msg_base + b * n_embd));
    float* dst = Out + (uint64_t)(b * 2u + which) * (uint64_t)n_embd;
    float sq = 0.0f;
    for (uint32_t i = tid; i < n_embd; i += 256u) {
        float v = src[i];
        sq = fmaf(v, v, sq);
    }
    float s = ink2_warp_sum(sq);
    if (lane == 0u) sg_sq[warp] = s;
    __syncthreads();
    float total = 0.0f;
    for (uint32_t g = 0u; g < 8u; ++g) total += sg_sq[g];
    float inv = rsqrtf(total / (float)n_embd + 1e-6f);
    for (uint32_t i = tid; i < n_embd; i += 256u) dst[i] = src[i] * inv;
}

// 6) Fused FP16 loop controller apply. Grid: (ceil(n_embd/4), 1, 1), Block: (32, 4, 1).
extern "C" __global__ void tv_ink2_loop_ctrl_apply_f16(
    float* __restrict__ Cur,
    const float* __restrict__ Msg,
    const float* __restrict__ H,
    const uint16_t* __restrict__ WGain,
    const uint16_t* __restrict__ WForget,
    uint32_t n_embd,
    uint32_t rank,
    uint32_t cur_off,
    uint32_t msg_off)
{
    uint32_t lane = threadIdx.x;
    uint32_t row = blockIdx.x * 4u + threadIdx.y;
    if (row >= n_embd) return;
    const uint16_t* gw = WGain + (uint64_t)row * (uint64_t)rank;
    const uint16_t* fw = WForget + (uint64_t)row * (uint64_t)rank;
    float g_acc = 0.0f, f_acc = 0.0f;
    for (uint32_t k = lane; k < rank; k += 32u) {
        float hv = H[k];
        g_acc = fmaf(ink2_f16_to_f32(gw[k]), hv, g_acc);
        f_acc = fmaf(ink2_f16_to_f32(fw[k]), hv, f_acc);
    }
    float g_dot = ink2_warp_sum(g_acc);
    float f_dot = ink2_warp_sum(f_acc);
    if (lane == 0u) {
        float cv = Cur[cur_off + row];
        float mv = Msg[msg_off + row];
        Cur[cur_off + row] = cv - tanhf(f_dot) * cv + tanhf(g_dot) * mv;
    }
}

// 7) 4-lane/block 2-row/warp Q8_0 GEMV. Grid: (ceil(out_dim/8), 1, 1), Block: (32, 4, 1).
extern "C" __global__ void tv_ink2_gemv_q8_0(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    float* __restrict__ Out,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t blocks)
{
    uint32_t lane = threadIdx.x;
    uint32_t row0 = (blockIdx.x * 4u + threadIdx.y) * 2u;
    if (row0 >= out_dim) return;
    uint64_t row_bytes = (uint64_t)blocks * 34ULL;
    const uint8_t* r0 = W + (uint64_t)row0 * row_bytes;
    if (row0 + 1u < out_dim) {
        float2 res = ink2_q8_0_row_dot2(X, r0, r0 + row_bytes, blocks, in_dim, lane);
        if (lane == 0u) { Out[row0] = res.x; Out[row0 + 1u] = res.y; }
    } else {
        float res = ink2_warp_sum(ink2_q8_0_row_dot_nosum(X, r0, blocks, in_dim, lane));
        if (lane == 0u) Out[row0] = res;
    }
}

// 7b) Fused W_o Q8_0 GEMV + post-attention causal short-conv + optional residual add.
extern "C" __global__ void tv_ink2_wo_q8_postconv_res(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ ConvW,
    float* __restrict__ ConvHist,
    const float* __restrict__ ResInp,
    float* __restrict__ Out,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t blocks,
    uint32_t n_conv,
    uint32_t add_res)
{
    uint32_t lane = threadIdx.x;
    uint32_t row0 = (blockIdx.x * 4u + threadIdx.y) * 2u;
    if (row0 >= out_dim) return;
    uint64_t row_bytes = (uint64_t)blocks * 34ULL;
    const uint8_t* r0 = W + (uint64_t)row0 * row_bytes;
    if (row0 + 1u < out_dim) {
        float2 res = ink2_q8_0_row_dot2(X, r0, r0 + row_bytes, blocks, in_dim, lane);
        if (lane == 0u) {
            float y0 = ink2_postconv_step(res.x, row0, n_conv, ConvW, ConvHist);
            float y1 = ink2_postconv_step(res.y, row0 + 1u, n_conv, ConvW, ConvHist);
            if (add_res != 0u) { y0 += ResInp[row0]; y1 += ResInp[row0 + 1u]; }
            Out[row0] = y0;
            Out[row0 + 1u] = y1;
        }
    } else {
        float res = ink2_warp_sum(ink2_q8_0_row_dot_nosum(X, r0, blocks, in_dim, lane));
        if (lane == 0u) {
            float y0 = ink2_postconv_step(res, row0, n_conv, ConvW, ConvHist);
            if (add_res != 0u) y0 += ResInp[row0];
            Out[row0] = y0;
        }
    }
}

// 8) FP16 GEMV (4 rows per block of 128 threads).
extern "C" __global__ void tv_ink2_gemv_f16(
    const float* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ Out,
    uint32_t in_dim,
    uint32_t out_dim)
{
    uint32_t lane = threadIdx.x;
    uint32_t row = blockIdx.x * 4u + threadIdx.y;
    if (row >= out_dim) return;
    float res = ink2_f16_row_dot(X, W + (uint64_t)row * (uint64_t)in_dim, in_dim, lane);
    if (lane == 0u) Out[row] = res;
}

// 9) Fused K short-conv + L2 clip + FP16 KV cache store (1 block of 128 threads per KV head).
extern "C" __global__ void tv_ink2_shortconv_k_clip_store(
    const float* __restrict__ KRaw,
    const float* __restrict__ ConvW,
    const float* __restrict__ DynTaps,
    float* __restrict__ ConvHist,
    uint16_t* __restrict__ KCache,
    uint32_t* __restrict__ PosCache,
    uint32_t kv_dim,
    uint32_t head_dim,
    uint32_t n_head_kv,
    uint32_t n_conv,
    uint32_t has_dyn,
    uint32_t kv_slot,
    uint32_t pos,
    float qk_clip)
{
    uint32_t kh = blockIdx.x;
    if (kh >= n_head_kv) return;
    __shared__ float sg_sq[4];
    uint32_t d = threadIdx.x;
    uint32_t warp = d >> 5u;
    uint32_t lane = d & 31u;
    uint32_t c = kh * head_dim + d;
    uint32_t hlen = n_conv - 1u;
    float scale = rsqrtf((float)(((has_dyn != 0u) ? 2u : 1u) * n_conv + 1u));

    float val = 0.0f;
    if (d < head_dim) {
        float x_cur = KRaw[c];
        uint64_t h_off = (uint64_t)c * (uint64_t)(hlen + 8u);
        uint64_t w_off = (uint64_t)c * (uint64_t)n_conv;
        float acc = 0.0f;
        for (uint32_t k = 0u; k < hlen; ++k) acc = fmaf(ConvHist[h_off + k], ConvW[w_off + k], acc);
        acc = fmaf(x_cur, ConvW[w_off + hlen], acc);
        if (has_dyn != 0u) {
            uint64_t t_off = (uint64_t)kh * (uint64_t)n_conv;
            acc = fmaf(x_cur, DynTaps[t_off], acc);
            for (uint32_t lag = 1u; lag < n_conv; ++lag) {
                acc = fmaf(ConvHist[h_off + (hlen - lag)], DynTaps[t_off + lag], acc);
            }
        }
        for (uint32_t k = 0u; k + 1u < hlen; ++k) ConvHist[h_off + k] = ConvHist[h_off + k + 1u];
        if (hlen > 0u) ConvHist[h_off + hlen - 1u] = x_cur;
        val = (x_cur + acc) * scale;
    }

    float s = ink2_warp_sum(val * val);
    if (lane == 0u) sg_sq[warp] = s;
    __syncthreads();
    float norm = sqrtf(sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]);
    if (norm > qk_clip) val *= (qk_clip / norm);
    if (d < head_dim) KCache[(uint64_t)kv_slot * (uint64_t)kv_dim + c] = ink2_f32_to_f16(val);
    if (kh == 0u && d == 0u) PosCache[kv_slot] = pos;
}

// 10) Fused V short-conv + no-gamma RMSNorm + FP16 KV store (1 block of 128 threads per KV head).
extern "C" __global__ void tv_ink2_shortconv_v_norm_store(
    const float* __restrict__ VRaw,
    const float* __restrict__ ConvW,
    const float* __restrict__ DynTaps,
    float* __restrict__ ConvHist,
    uint16_t* __restrict__ VCache,
    uint32_t kv_dim,
    uint32_t head_dim,
    uint32_t n_head_kv,
    uint32_t n_conv,
    uint32_t has_dyn,
    uint32_t kv_slot,
    float eps)
{
    uint32_t kh = blockIdx.x;
    if (kh >= n_head_kv) return;
    __shared__ float sg_sq[4];
    uint32_t d = threadIdx.x;
    uint32_t warp = d >> 5u;
    uint32_t lane = d & 31u;
    uint32_t c = kh * head_dim + d;
    uint32_t hlen = n_conv - 1u;
    float scale = rsqrtf((float)(((has_dyn != 0u) ? 2u : 1u) * n_conv + 1u));

    float val = 0.0f;
    if (d < head_dim) {
        float x_cur = VRaw[c];
        uint64_t h_off = (uint64_t)c * (uint64_t)(hlen + 8u);
        uint64_t w_off = (uint64_t)c * (uint64_t)n_conv;
        float acc = 0.0f;
        for (uint32_t k = 0u; k < hlen; ++k) acc = fmaf(ConvHist[h_off + k], ConvW[w_off + k], acc);
        acc = fmaf(x_cur, ConvW[w_off + hlen], acc);
        if (has_dyn != 0u) {
            uint64_t t_off = (uint64_t)kh * (uint64_t)n_conv;
            acc = fmaf(x_cur, DynTaps[t_off], acc);
            for (uint32_t lag = 1u; lag < n_conv; ++lag) {
                acc = fmaf(ConvHist[h_off + (hlen - lag)], DynTaps[t_off + lag], acc);
            }
        }
        for (uint32_t k = 0u; k + 1u < hlen; ++k) ConvHist[h_off + k] = ConvHist[h_off + k + 1u];
        if (hlen > 0u) ConvHist[h_off + hlen - 1u] = x_cur;
        val = (x_cur + acc) * scale;
    }

    float s = ink2_warp_sum(val * val);
    if (lane == 0u) sg_sq[warp] = s;
    __syncthreads();
    float inv = rsqrtf((sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]) / (float)head_dim + eps);
    if (d < head_dim) VCache[(uint64_t)kv_slot * (uint64_t)kv_dim + c] = ink2_f32_to_f16(val * inv);
}

// 11) Fused Q & R scale + L2 clip + optional global tau (1 block of 128 threads per query head).
extern "C" __global__ void tv_ink2_q_r_clip_tau(
    float* __restrict__ Q,
    const float* __restrict__ QClipW,
    float* __restrict__ R,
    const float* __restrict__ RClipW,
    uint32_t n_head,
    uint32_t head_dim,
    uint32_t d_rel,
    float qk_clip,
    float rel_clip,
    float tau)
{
    uint32_t h = blockIdx.x;
    if (h >= n_head) return;
    __shared__ float sg_sq[4];
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;

    float qv = 0.0f;
    uint32_t q_idx = h * head_dim + tid;
    if (tid < head_dim) qv = Q[q_idx] * QClipW[q_idx];
    float qs = ink2_warp_sum(qv * qv);
    if (lane == 0u) sg_sq[warp] = qs;
    __syncthreads();
    float q_norm = sqrtf(sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]);
    float q_mult = ((q_norm > qk_clip) ? (qk_clip / q_norm) : 1.0f) * tau;
    if (tid < head_dim) Q[q_idx] = qv * q_mult;

    if (warp == 0u) {
        float rv = 0.0f;
        uint32_t r_idx = h * d_rel + lane;
        if (lane < d_rel) rv = R[r_idx] * RClipW[r_idx];
        float r_norm = sqrtf(ink2_warp_sum(rv * rv));
        float r_mult = ((r_norm > rel_clip) ? (rel_clip / r_norm) : 1.0f) * tau;
        if (lane < d_rel) R[r_idx] = rv * r_mult;
    }
}

// 12) 8-warp parallel SWA/Global GQA with relative-position bias, zero sink & sigmoid output gate.
extern "C" __global__ void tv_ink2_gqa_rel_sink_gate(
    const float* __restrict__ Q,
    const float* __restrict__ R,
    const float* __restrict__ Sinks,
    const float* __restrict__ RelBias,
    const uint16_t* __restrict__ KCache,
    const uint16_t* __restrict__ VCache,
    const uint32_t* __restrict__ PosCache,
    const float* __restrict__ GateLogits,
    float* __restrict__ Out,
    uint32_t n_head,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t d_rel,
    uint32_t rel_extent,
    uint32_t cache_len,
    uint32_t pos,
    uint32_t window_limit,
    float qk_scale)
{
    uint32_t h = blockIdx.x;
    if (h >= n_head) return;
    __shared__ float sg_m[8];
    __shared__ float sg_l[8];
    __shared__ float4 sg_acc[8][32];

    uint32_t warp = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t group_size = n_head / n_head_kv;
    uint32_t kh = h / group_size;
    uint32_t kv_dim = n_head_kv * head_dim;
    uint32_t q_base = h * head_dim;
    uint32_t d4 = lane * 4u;
    bool full4 = (d4 + 4u <= head_dim);

    float4 q4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (full4) {
        q4 = *reinterpret_cast<const float4*>(Q + q_base + d4);
    } else {
        if (d4 < head_dim)      q4.x = Q[q_base + d4];
        if (d4 + 1u < head_dim) q4.y = Q[q_base + d4 + 1u];
        if (d4 + 2u < head_dim) q4.z = Q[q_base + d4 + 2u];
        if (d4 + 3u < head_dim) q4.w = Q[q_base + d4 + 3u];
    }
    float r_val = (lane < d_rel) ? R[h * d_rel + lane] : 0.0f;
    float sink_h = Sinks[h];

    float m_max = (warp == 0u) ? 0.0f : -1e30f;
    float l_sum = (warp == 0u) ? 1.0f : 0.0f;
    float4 acc4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (uint32_t idx = warp; idx < cache_len; idx += 8u) {
        uint32_t k_pos = PosCache[idx];
        if (k_pos > pos) continue;
        uint32_t dist = pos - k_pos;
        if (dist >= window_limit) continue;
        uint64_t kv_base = (uint64_t)idx * (uint64_t)kv_dim + (uint64_t)(kh * head_dim);
        float4 k4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (full4) {
            const uint16_t* kp = KCache + kv_base + d4;
            k4.x = ink2_f16_to_f32(kp[0]);
            k4.y = ink2_f16_to_f32(kp[1]);
            k4.z = ink2_f16_to_f32(kp[2]);
            k4.w = ink2_f16_to_f32(kp[3]);
        } else {
            if (d4 < head_dim)      k4.x = ink2_f16_to_f32(KCache[kv_base + d4]);
            if (d4 + 1u < head_dim) k4.y = ink2_f16_to_f32(KCache[kv_base + d4 + 1u]);
            if (d4 + 2u < head_dim) k4.z = ink2_f16_to_f32(KCache[kv_base + d4 + 2u]);
            if (d4 + 3u < head_dim) k4.w = ink2_f16_to_f32(KCache[kv_base + d4 + 3u]);
        }
        float dot = ink2_warp_sum(q4.x*k4.x + q4.y*k4.y + q4.z*k4.z + q4.w*k4.w);

        float rel_b = 0.0f;
        if (dist < rel_extent) {
            float rb = (lane < d_rel) ? RelBias[(uint64_t)dist * (uint64_t)d_rel + lane] : 0.0f;
            rel_b = ink2_warp_sum(r_val * rb);
        }

        float s = dot * qk_scale + rel_b - sink_h;
        float m_new = fmaxf(m_max, s);
        float alpha = (m_max <= -1e29f) ? 0.0f : expf(m_max - m_new);
        float w = expf(s - m_new);
        l_sum = l_sum * alpha + w;
        m_max = m_new;

        float4 v4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (full4) {
            const uint16_t* vp = VCache + kv_base + d4;
            v4.x = ink2_f16_to_f32(vp[0]);
            v4.y = ink2_f16_to_f32(vp[1]);
            v4.z = ink2_f16_to_f32(vp[2]);
            v4.w = ink2_f16_to_f32(vp[3]);
        } else {
            if (d4 < head_dim)      v4.x = ink2_f16_to_f32(VCache[kv_base + d4]);
            if (d4 + 1u < head_dim) v4.y = ink2_f16_to_f32(VCache[kv_base + d4 + 1u]);
            if (d4 + 2u < head_dim) v4.z = ink2_f16_to_f32(VCache[kv_base + d4 + 2u]);
            if (d4 + 3u < head_dim) v4.w = ink2_f16_to_f32(VCache[kv_base + d4 + 3u]);
        }
        acc4.x = fmaf(w, v4.x, acc4.x * alpha);
        acc4.y = fmaf(w, v4.y, acc4.y * alpha);
        acc4.z = fmaf(w, v4.z, acc4.z * alpha);
        acc4.w = fmaf(w, v4.w, acc4.w * alpha);
    }

    if (lane == 0u) { sg_m[warp] = m_max; sg_l[warp] = l_sum; }
    sg_acc[warp][lane] = acc4;
    __syncthreads();

    if (warp == 0u) {
        float g_max = sg_m[0];
        for (uint32_t g = 1u; g < 8u; ++g) g_max = fmaxf(g_max, sg_m[g]);
        float total_l = 0.0f;
        float4 total_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t g = 0u; g < 8u; ++g) {
            if (sg_l[g] > 0.0f) {
                float sc = expf(sg_m[g] - g_max);
                total_l += sg_l[g] * sc;
                float4 ga = sg_acc[g][lane];
                total_acc.x = fmaf(sc, ga.x, total_acc.x);
                total_acc.y = fmaf(sc, ga.y, total_acc.y);
                total_acc.z = fmaf(sc, ga.z, total_acc.z);
                total_acc.w = fmaf(sc, ga.w, total_acc.w);
            }
        }
        float inv_l = 1.0f / total_l;
        if (d4 < head_dim)      Out[q_base + d4]      = (total_acc.x * inv_l) * ink2_sigmoid(GateLogits[q_base + d4]);
        if (d4 + 1u < head_dim) Out[q_base + d4 + 1u] = (total_acc.y * inv_l) * ink2_sigmoid(GateLogits[q_base + d4 + 1u]);
        if (d4 + 2u < head_dim) Out[q_base + d4 + 2u] = (total_acc.z * inv_l) * ink2_sigmoid(GateLogits[q_base + d4 + 2u]);
        if (d4 + 3u < head_dim) Out[q_base + d4 + 3u] = (total_acc.w * inv_l) * ink2_sigmoid(GateLogits[q_base + d4 + 3u]);
    }
}

// 13) Top-K Sigmoid+Bias Router selection (1 block of 128 threads).
extern "C" __global__ void tv_ink2_router_select_topk(
    const float* __restrict__ Logits,
    const float* __restrict__ Bias,
    uint32_t* __restrict__ OutIds,
    float* __restrict__ OutWeights,
    uint32_t n_expert,
    uint32_t top_k,
    uint32_t has_bias,
    float weight_scale)
{
    __shared__ float probs[256];
    __shared__ float sel_scores[256];
    __shared__ float sg_max_v[4];
    __shared__ uint32_t sg_max_i[4];
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;

    for (uint32_t e = tid; e < n_expert; e += 128u) {
        float pr = ink2_sigmoid(Logits[e]);
        float b = (has_bias != 0u) ? Bias[e] : 0.0f;
        probs[e] = pr;
        sel_scores[e] = pr + b;
    }
    __syncthreads();

    float w_sum = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        float my_v = -1e30f;
        uint32_t my_i = 0xFFFFFFFFu;
        for (uint32_t e = tid; e < n_expert; e += 128u) {
            float v = sel_scores[e];
            if (v > my_v || (v == my_v && e < my_i)) { my_v = v; my_i = e; }
        }
        float wmax = ink2_warp_max(my_v);
        uint32_t cand = (my_v == wmax) ? my_i : 0xFFFFFFFFu;
        uint32_t widx = ink2_warp_min_u32(cand);
        if (lane == 0u) { sg_max_v[warp] = wmax; sg_max_i[warp] = widx; }
        __syncthreads();
        if (tid == 0u) {
            float bv = sg_max_v[0]; uint32_t bi = sg_max_i[0];
            for (uint32_t g = 1u; g < 4u; ++g) {
                if (sg_max_v[g] > bv || (sg_max_v[g] == bv && sg_max_i[g] < bi)) {
                    bv = sg_max_v[g]; bi = sg_max_i[g];
                }
            }
            OutIds[k] = bi;
            float pr = probs[bi];
            OutWeights[k] = pr;
            w_sum += pr;
            sel_scores[bi] = -1e30f;
        }
        __syncthreads();
    }
    if (tid == 0u) {
        float denom = fmaxf(w_sum + 1e-20f, 1e-20f);
        float mult = weight_scale / denom;
        for (uint32_t k = 0u; k < top_k; ++k) OutWeights[k] *= mult;
    }
}

// 14) Fused NVFP4 Gate+Up + SITU activation. Grid: (ceil(n_ff/2), top_k, 1), Block: (32, 2, 1).
extern "C" __global__ void tv_ink2_moe_gate_up_situ_nvfp4(
    const float* __restrict__ X,
    const uint8_t* __restrict__ Slab,
    const float* __restrict__ ExpScales,
    const uint32_t* __restrict__ ExpIds,
    float* __restrict__ HiddenOut,
    uint32_t in_dim,
    uint32_t n_ff,
    uint32_t blocks,
    uint32_t top_k,
    float situ_beta,
    float situ_linear_beta)
{
    uint32_t lane = threadIdx.x;
    uint32_t row = blockIdx.x * 2u + threadIdx.y;
    uint32_t slot = blockIdx.y;
    if (row >= n_ff || slot >= top_k) return;

    uint32_t eid = ExpIds[slot];
    uint64_t row_bytes = (uint64_t)blocks * 36ULL;
    uint64_t exp_bytes = (uint64_t)(2u * n_ff) * row_bytes;
    const uint8_t* base = Slab + (uint64_t)eid * exp_bytes;
    float2 gu = ink2_nvfp4_row_dot2(
        X, base + (uint64_t)row * row_bytes, base + (uint64_t)(row + n_ff) * row_bytes,
        blocks, in_dim, lane);
    if (lane == 0u) {
        float sc = ExpScales[eid];
        float g = gu.x * sc;
        float u = gu.y * sc;
        float g_act = situ_beta * tanhf(g / situ_beta) * ink2_sigmoid(g);
        float u_act = (situ_linear_beta > 0.0f) ? (situ_linear_beta * tanhf(u / situ_linear_beta)) : u;
        HiddenOut[(uint64_t)slot * (uint64_t)n_ff + (uint64_t)row] = g_act * u_act;
    }
}

// 15) Fused Q5_K Gate+Up + SITU activation. Grid: (ceil(n_ff/2), top_k, 1), Block: (32, 2, 1).
extern "C" __global__ void tv_ink2_moe_gate_up_situ_q5_k(
    const float* __restrict__ X,
    const uint8_t* __restrict__ Slab,
    const float* __restrict__ ExpScales,
    const uint32_t* __restrict__ ExpIds,
    float* __restrict__ HiddenOut,
    uint32_t in_dim,
    uint32_t n_ff,
    uint32_t blocks,
    uint32_t top_k,
    float situ_beta,
    float situ_linear_beta)
{
    uint32_t lane = threadIdx.x;
    uint32_t row = blockIdx.x * 2u + threadIdx.y;
    uint32_t slot = blockIdx.y;
    if (row >= n_ff || slot >= top_k) return;

    uint32_t eid = ExpIds[slot];
    uint64_t row_bytes = (uint64_t)blocks * 176ULL;
    uint64_t exp_bytes = (uint64_t)(2u * n_ff) * row_bytes;
    const uint8_t* base = Slab + (uint64_t)eid * exp_bytes;
    float2 gu = ink2_q5_k_row_dot2(
        X, base + (uint64_t)row * row_bytes, base + (uint64_t)(row + n_ff) * row_bytes,
        blocks, in_dim, lane);
    if (lane == 0u) {
        float sc = ExpScales[eid];
        float g = gu.x * sc;
        float u = gu.y * sc;
        float g_act = situ_beta * tanhf(g / situ_beta) * ink2_sigmoid(g);
        float u_act = (situ_linear_beta > 0.0f) ? (situ_linear_beta * tanhf(u / situ_linear_beta)) : u;
        HiddenOut[(uint64_t)slot * (uint64_t)n_ff + (uint64_t)row] = g_act * u_act;
    }
}

// 15b) Fused Q8_0 Gate+Up + SITU activation (Inkling-2 NVFP4 GGUF blk.20..23). Grid: (ceil(n_ff/2), top_k, 1), Block: (32, 2, 1).
extern "C" __global__ void tv_ink2_moe_gate_up_situ_q8_0(
    const float* __restrict__ X,
    const uint8_t* __restrict__ Slab,
    const float* __restrict__ ExpScales,
    const uint32_t* __restrict__ ExpIds,
    float* __restrict__ HiddenOut,
    uint32_t in_dim,
    uint32_t n_ff,
    uint32_t blocks,
    uint32_t top_k,
    float situ_beta,
    float situ_linear_beta)
{
    uint32_t lane = threadIdx.x;
    uint32_t row = blockIdx.x * 2u + threadIdx.y;
    uint32_t slot = blockIdx.y;
    if (row >= n_ff || slot >= top_k) return;

    uint32_t eid = ExpIds[slot];
    uint64_t row_bytes = (uint64_t)blocks * 34ULL;
    uint64_t exp_bytes = (uint64_t)(2u * n_ff) * row_bytes;
    const uint8_t* base = Slab + (uint64_t)eid * exp_bytes;
    float2 gu = ink2_q8_0_row_dot2(
        X, base + (uint64_t)row * row_bytes, base + (uint64_t)(row + n_ff) * row_bytes,
        blocks, in_dim, lane);
    if (lane == 0u) {
        float sc = ExpScales[eid];
        float g = gu.x * sc;
        float u = gu.y * sc;
        float g_act = situ_beta * tanhf(g / situ_beta) * ink2_sigmoid(g);
        float u_act = (situ_linear_beta > 0.0f) ? (situ_linear_beta * tanhf(u / situ_linear_beta)) : u;
        HiddenOut[(uint64_t)slot * (uint64_t)n_ff + (uint64_t)row] = g_act * u_act;
    }
}

// 16) Fused NVFP4 MoE Down weighted sum + post-FFN short-conv + residual add.
extern "C" __global__ void tv_ink2_moe_down_postconv_res_nvfp4(
    const float* __restrict__ Hidden,
    const uint8_t* __restrict__ Slab,
    const float* __restrict__ ExpScales,
    const uint32_t* __restrict__ ExpIds,
    const float* __restrict__ ExpWeights,
    const float* __restrict__ ConvW,
    float* __restrict__ ConvHist,
    const float* __restrict__ ResInp,
    float* __restrict__ Out,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t blocks,
    uint32_t top_k,
    uint32_t n_conv)
{
    uint32_t lane = threadIdx.x;
    uint32_t row = blockIdx.x * 2u + threadIdx.y;
    if (row >= out_dim) return;
    uint64_t row_bytes = (uint64_t)blocks * 36ULL;
    uint64_t exp_bytes = (uint64_t)out_dim * row_bytes;

    __shared__ uint32_t tg_eid[16];
    __shared__ float tg_wt[16];
    if (threadIdx.y == 0u && lane < top_k) {
        uint32_t eid = ExpIds[lane];
        tg_eid[lane] = eid;
        tg_wt[lane] = ExpWeights[lane] * ExpScales[eid];
    }
    __syncthreads();

    float total = 0.0f;
    if (in_dim == blocks * 64u) {
        uint32_t blk_in_warp = lane >> 2u;
        uint32_t sub = lane & 3u;
        uint32_t q_off = 4u + (sub << 3u);
        uint32_t x_off = sub << 4u;
        uint32_t slot = 0u;
        uint32_t b = blk_in_warp;
        while (b >= blocks) { b -= blocks; slot += 1u; }
        while (slot < top_k) {
            uint32_t eid = tg_eid[slot];
            float w = tg_wt[slot];
            const uint8_t* blk = Slab + (uint64_t)eid * exp_bytes + (uint64_t)row * row_bytes + (uint64_t)b * 36ULL;
            float sc = ink2_decode_ue4m3(blk[sub]) * w;
            const uint32_t* qp = reinterpret_cast<const uint32_t*>(blk + q_off);
            const float4* xp = reinterpret_cast<const float4*>(
                Hidden + (uint64_t)slot * (uint64_t)in_dim + (uint64_t)(b * 64u + x_off));
            float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float4 w0, w1, w2, w3;
            ink2_decode_fp4x8(qp[0], w0, w2);
            ink2_decode_fp4x8(qp[1], w1, w3);
            float s = (w0.x*x0.x + w0.y*x0.y + w0.z*x0.z + w0.w*x0.w)
                    + (w1.x*x1.x + w1.y*x1.y + w1.z*x1.z + w1.w*x1.w)
                    + (w2.x*x2.x + w2.y*x2.y + w2.z*x2.z + w2.w*x2.w)
                    + (w3.x*x3.x + w3.y*x3.y + w3.z*x3.z + w3.w*x3.w);
            total = fmaf(sc, s, total);
            b += 8u;
            while (b >= blocks) { b -= blocks; slot += 1u; }
        }
    } else {
        for (uint32_t slot = 0u; slot < top_k; ++slot) {
            uint32_t eid = tg_eid[slot];
            float w = tg_wt[slot];
            const float* x_slot = Hidden + (uint64_t)slot * (uint64_t)in_dim;
            const uint8_t* row_ptr = Slab + (uint64_t)eid * exp_bytes + (uint64_t)row * row_bytes;
            total = fmaf(w, ink2_nvfp4_row_dot_nosum(x_slot, row_ptr, blocks, in_dim, lane), total);
        }
    }
    float res = ink2_warp_sum(total);
    if (lane == 0u) {
        float y = ink2_postconv_step(res, row, n_conv, ConvW, ConvHist);
        Out[row] = y + ResInp[row];
    }
}

// 17) Fused Q8_0 MoE Down weighted sum + post-FFN short-conv + residual add.
extern "C" __global__ void tv_ink2_moe_down_postconv_res_q8_0(
    const float* __restrict__ Hidden,
    const uint8_t* __restrict__ Slab,
    const float* __restrict__ ExpScales,
    const uint32_t* __restrict__ ExpIds,
    const float* __restrict__ ExpWeights,
    const float* __restrict__ ConvW,
    float* __restrict__ ConvHist,
    const float* __restrict__ ResInp,
    float* __restrict__ Out,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t blocks,
    uint32_t top_k,
    uint32_t n_conv)
{
    uint32_t lane = threadIdx.x;
    uint32_t row = blockIdx.x * 2u + threadIdx.y;
    if (row >= out_dim) return;
    uint64_t row_bytes = (uint64_t)blocks * 34ULL;
    uint64_t exp_bytes = (uint64_t)out_dim * row_bytes;

    __shared__ uint32_t tg_eid[16];
    __shared__ float tg_wt[16];
    if (threadIdx.y == 0u && lane < top_k) {
        uint32_t eid = ExpIds[lane];
        tg_eid[lane] = eid;
        tg_wt[lane] = ExpWeights[lane] * ExpScales[eid];
    }
    __syncthreads();

    float total = 0.0f;
    if (in_dim == blocks * 32u) {
        uint32_t blk_in_warp = lane >> 2u;
        uint32_t sub_q = lane & 3u;
        uint32_t q_off = 2u + (sub_q << 3u);
        uint32_t x_off = sub_q << 3u;
        uint32_t slot = 0u;
        uint32_t b = blk_in_warp;
        while (b >= blocks) { b -= blocks; slot += 1u; }
        while (slot < top_k) {
            uint32_t eid = tg_eid[slot];
            float w = tg_wt[slot];
            const uint8_t* blk = Slab + (uint64_t)eid * exp_bytes + (uint64_t)row * row_bytes + (uint64_t)b * 34ULL;
            float d = ink2_read_f16_le(blk) * w;
            const float4* xp = reinterpret_cast<const float4*>(
                Hidden + (uint64_t)slot * (uint64_t)in_dim + (uint64_t)(b * 32u + x_off));
            float4 xv0 = xp[0], xv1 = xp[1];
            const int8_t* qp = reinterpret_cast<const int8_t*>(blk + q_off);
            float s = (float)qp[0]*xv0.x + (float)qp[1]*xv0.y + (float)qp[2]*xv0.z + (float)qp[3]*xv0.w
                    + (float)qp[4]*xv1.x + (float)qp[5]*xv1.y + (float)qp[6]*xv1.z + (float)qp[7]*xv1.w;
            total = fmaf(d, s, total);
            b += 8u;
            while (b >= blocks) { b -= blocks; slot += 1u; }
        }
    } else {
        for (uint32_t slot = 0u; slot < top_k; ++slot) {
            uint32_t eid = tg_eid[slot];
            float w = tg_wt[slot];
            const float* x_slot = Hidden + (uint64_t)slot * (uint64_t)in_dim;
            const uint8_t* row_ptr = Slab + (uint64_t)eid * exp_bytes + (uint64_t)row * row_bytes;
            total = fmaf(w, ink2_q8_0_row_dot_nosum(x_slot, row_ptr, blocks, in_dim, lane), total);
        }
    }
    float res = ink2_warp_sum(total);
    if (lane == 0u) {
        float y = ink2_postconv_step(res, row, n_conv, ConvW, ConvHist);
        Out[row] = y + ResInp[row];
    }
}

// 18) Fused Q8_0 LM head + softcapping + Stage-1 GPU Argmax (16 rows/block, 4 rows/warp).
extern "C" __global__ void tv_ink2_lmhead_q8_0_softcap_argmax1(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    float* __restrict__ PartialVals,
    uint32_t* __restrict__ PartialIdx,
    uint32_t in_dim,
    uint32_t vocab_size,
    uint32_t blocks,
    float softcap)
{
    __shared__ float sg_v[4];
    __shared__ uint32_t sg_i[4];
    uint32_t lane = threadIdx.x;
    uint32_t sg = threadIdx.y;
    uint32_t row0 = (blockIdx.x * 4u + sg) * 4u;
    uint64_t row_bytes = (uint64_t)blocks * 34ULL;

    float best_v = -1e30f;
    uint32_t best_i = 0u;
    if (row0 + 3u < vocab_size) {
        float4 res = ink2_q8_0_row_dot4(X, W + (uint64_t)row0 * row_bytes, row_bytes, blocks, in_dim, lane);
        if (lane == 0u) {
            float v[4];
            if (softcap > 0.0f) {
                float inv_sc = 1.0f / softcap;
                v[0] = softcap * tanhf(res.x * inv_sc);
                v[1] = softcap * tanhf(res.y * inv_sc);
                v[2] = softcap * tanhf(res.z * inv_sc);
                v[3] = softcap * tanhf(res.w * inv_sc);
            } else {
                v[0] = res.x; v[1] = res.y; v[2] = res.z; v[3] = res.w;
            }
            best_v = v[0]; best_i = row0;
            if (v[1] > best_v) { best_v = v[1]; best_i = row0 + 1u; }
            if (v[2] > best_v) { best_v = v[2]; best_i = row0 + 2u; }
            if (v[3] > best_v) { best_v = v[3]; best_i = row0 + 3u; }
        }
    } else if (row0 < vocab_size) {
        for (uint32_t k = 0u; k < 4u && row0 + k < vocab_size; ++k) {
            float raw = ink2_warp_sum(ink2_q8_0_row_dot_nosum(
                X, W + (uint64_t)(row0 + k) * row_bytes, blocks, in_dim, lane));
            if (lane == 0u) {
                float vk = (softcap > 0.0f) ? (softcap * tanhf(raw / softcap)) : raw;
                if (vk > best_v) { best_v = vk; best_i = row0 + k; }
            }
        }
    }
    if (lane == 0u) { sg_v[sg] = best_v; sg_i[sg] = best_i; }
    __syncthreads();
    if (sg == 0u && lane == 0u) {
        float bv = sg_v[0]; uint32_t bi = sg_i[0];
        for (uint32_t g = 1u; g < 4u; ++g) {
            if (sg_v[g] > bv || (sg_v[g] == bv && sg_i[g] < bi)) { bv = sg_v[g]; bi = sg_i[g]; }
        }
        PartialVals[blockIdx.x] = bv;
        PartialIdx[blockIdx.x] = bi;
    }
}

// 19) Stage-2 GPU Argmax reduction (1 block of 256 threads).
extern "C" __global__ void tv_ink2_argmax_stage2(
    const float* __restrict__ PartialVals,
    const uint32_t* __restrict__ PartialIdx,
    uint32_t* __restrict__ OutToken,
    uint32_t count)
{
    __shared__ float sg_v[8];
    __shared__ uint32_t sg_i[8];
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;

    float my_v = -1e30f;
    uint32_t my_i = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < count; i += 256u) {
        float v = PartialVals[i];
        uint32_t idx = PartialIdx[i];
        if (v > my_v || (v == my_v && idx < my_i)) { my_v = v; my_i = idx; }
    }
    float wmax = ink2_warp_max(my_v);
    uint32_t cand = (my_v == wmax) ? my_i : 0xFFFFFFFFu;
    uint32_t widx = ink2_warp_min_u32(cand);
    if (lane == 0u) { sg_v[warp] = wmax; sg_i[warp] = widx; }
    __syncthreads();
    if (tid == 0u) {
        float bv = sg_v[0]; uint32_t bi = sg_i[0];
        for (uint32_t g = 1u; g < 8u; ++g) {
            if (sg_v[g] > bv || (sg_v[g] == bv && sg_i[g] < bi)) { bv = sg_v[g]; bi = sg_i[g]; }
        }
        OutToken[0] = bi;
    }
}

// 20) Soft-capped Q8_0 LM head writing full FP32 logits.
extern "C" __global__ void tv_ink2_lmhead_q8_0_softcap_logits(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    float* __restrict__ OutLogits,
    uint32_t in_dim,
    uint32_t vocab_size,
    uint32_t blocks,
    float softcap)
{
    uint32_t lane = threadIdx.x;
    uint32_t sg = threadIdx.y;
    uint32_t row0 = (blockIdx.x * 4u + sg) * 4u;
    uint64_t row_bytes = (uint64_t)blocks * 34ULL;
    if (row0 + 3u < vocab_size) {
        float4 res = ink2_q8_0_row_dot4(X, W + (uint64_t)row0 * row_bytes, row_bytes, blocks, in_dim, lane);
        if (lane == 0u) {
            if (softcap > 0.0f) {
                float inv_sc = 1.0f / softcap;
                res.x = softcap * tanhf(res.x * inv_sc);
                res.y = softcap * tanhf(res.y * inv_sc);
                res.z = softcap * tanhf(res.z * inv_sc);
                res.w = softcap * tanhf(res.w * inv_sc);
            }
            OutLogits[row0] = res.x;
            OutLogits[row0 + 1u] = res.y;
            OutLogits[row0 + 2u] = res.z;
            OutLogits[row0 + 3u] = res.w;
        }
    } else if (row0 < vocab_size) {
        for (uint32_t k = 0u; k < 4u && row0 + k < vocab_size; ++k) {
            float raw = ink2_warp_sum(ink2_q8_0_row_dot_nosum(
                X, W + (uint64_t)(row0 + k) * row_bytes, blocks, in_dim, lane));
            if (lane == 0u) {
                OutLogits[row0 + k] = (softcap > 0.0f) ? (softcap * tanhf(raw / softcap)) : raw;
            }
        }
    }
}
"#;
