//! Embedded Metal Shading Language (MSL 2.4/3.0) kernels for GPU expert-deduplicated
//! batched MoE (`M = 2..=8`) in `MetalResidentQwen4Session`.
//!
//! Pure Metal 2.4/3.0 MSL only (no `bfloat`, no Apple9-only features; compatible with both
//! Apple M2 Max / Apple8 and Apple M5 Max GPUs).

#![allow(dead_code)]

/// Embedded MSL source for single-warp GPU expert deduplication and deduplicated batched
/// MoE `gate_up_swiglu` / `down_sum` kernels across `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`, and `F32`.
pub(crate) const MSL_QWEN4_DEDUP_KERNELS: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Q4mDedupParams {
    uint m_tokens;
    uint top_k;
    uint max_unique;
    uint _pad;
};

struct Q4mMoeGateUpDedupParams {
    uint in_dim;
    uint ffn_dim;
    uint blocks_per_row;
    uint top_k;
    uint m_tokens;
    uint max_unique;
    uint _pad0;
    uint _pad1;
};

struct Q4mMoeDownDedupParams {
    uint in_dim;
    uint out_dim;
    uint blocks_per_row;
    uint top_k;
    uint m_tokens;
    uint max_unique;
    uint _pad0;
    uint _pad1;
};

constant char Q4D_KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

inline float q4d_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline void q4d_unpack_k4_scales(
    device const uchar* blk,
    thread uint& sc_lo,
    thread uint& sc_hi,
    thread uint& m_lo,
    thread uint& m_hi)
{
    device const uint* sp = (device const uint*)(blk + 4u);
    uint u0 = sp[0], u1 = sp[1], u2 = sp[2];
    sc_lo = u0 & 0x3F3F3F3Fu;
    m_lo  = u1 & 0x3F3F3F3Fu;
    sc_hi = (u2 & 0x0F0F0F0Fu) | ((u0 & 0xC0C0C0C0u) >> 2u);
    m_hi  = ((u2 >> 4u) & 0x0F0F0F0Fu) | ((u1 & 0xC0C0C0C0u) >> 2u);
}

// -----------------------------------------------------------------------------
// 1) Single-warp GPU expert deduplication (1 threadgroup of 32 threads)
// -----------------------------------------------------------------------------

kernel void tv_q4m_dedup_experts(
    device const uint* TopIdsBatch [[buffer(0)]],
    device const float* TopWeightsBatch [[buffer(1)]],
    device uint* UniqEids [[buffer(2)]],
    device uint* UniqTokenMask [[buffer(3)]],
    device uchar* UniqSlotIdx [[buffer(4)]],
    device float* UniqWeight [[buffer(5)]],
    device uint* UniqCount [[buffer(6)]],
    constant Q4mDedupParams& p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup uint tg_eids[128];
    threadgroup uint tg_masks[128];
    if (lane == 0u) {
        uint u_cnt = 0u;
        uint tw_stride = p.top_k + 1u;
        for (uint m = 0u; m < p.m_tokens; ++m) {
            uint id_base = m * p.top_k;
            uint tw_base = m * tw_stride;
            uint m_bit = 1u << m;
            for (uint s = 0u; s < p.top_k; ++s) {
                uint eid = TopIdsBatch[id_base + s];
                float w = TopWeightsBatch[tw_base + s];
                uint found = u_cnt;
                for (uint u = 0u; u < u_cnt; ++u) {
                    if (tg_eids[u] == eid) {
                        found = u;
                        break;
                    }
                }
                if (found == u_cnt) {
                    tg_eids[u_cnt] = eid;
                    tg_masks[u_cnt] = m_bit;
                    uint base8 = u_cnt * 8u;
                    for (uint k = 0u; k < 8u; ++k) {
                        UniqSlotIdx[base8 + k] = 0u;
                        UniqWeight[base8 + k] = 0.0f;
                    }
                    UniqSlotIdx[base8 + m] = uchar(s);
                    UniqWeight[base8 + m] = w;
                    u_cnt += 1u;
                } else {
                    tg_masks[found] |= m_bit;
                    uint base8 = found * 8u;
                    UniqSlotIdx[base8 + m] = uchar(s);
                    UniqWeight[base8 + m] = w;
                }
            }
        }
        UniqCount[0] = u_cnt;
        for (uint u = 0u; u < p.max_unique; ++u) {
            UniqEids[u] = (u < u_cnt) ? tg_eids[u] : 0xFFFFFFFFu;
            UniqTokenMask[u] = (u < u_cnt) ? tg_masks[u] : 0u;
        }
    }
}

// -----------------------------------------------------------------------------
// 2) Multi-token shared-weight row-pair dot primitives (no simd_sum)
// -----------------------------------------------------------------------------

// --- F32 ---
inline float2 q4d_f32_dot2_nosum(
    device const float* X, device const float* r0, device const float* r1,
    uint in_dim, uint lane)
{
    float acc0 = 0.0f, acc1 = 0.0f;
    if ((in_dim & 3u) == 0u) {
        uint k4 = in_dim >> 2u;
        device const float4* x4 = reinterpret_cast<device const float4*>(X);
        device const float4* w0 = reinterpret_cast<device const float4*>(r0);
        device const float4* w1 = reinterpret_cast<device const float4*>(r1);
        float4 s0 = float4(0.0f), s1 = float4(0.0f);
        for (uint i = lane; i < k4; i += 32u) {
            float4 xv = x4[i];
            s0 = fma(w0[i], xv, s0);
            s1 = fma(w1[i], xv, s1);
        }
        acc0 = (s0.x + s0.y) + (s0.z + s0.w);
        acc1 = (s1.x + s1.y) + (s1.z + s1.w);
    } else {
        for (uint i = lane; i < in_dim; i += 32u) {
            float xv = X[i];
            acc0 = fma(r0[i], xv, acc0);
            acc1 = fma(r1[i], xv, acc1);
        }
    }
    return float2(acc0, acc1);
}

inline void q4d_f32_dot2_pair_nosum(
    device const float* X0, device const float* X1,
    device const float* r0, device const float* r1,
    uint in_dim, uint lane,
    thread float& o00, thread float& o01, thread float& o10, thread float& o11)
{
    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    if ((in_dim & 3u) == 0u) {
        uint k4 = in_dim >> 2u;
        device const float4* x0 = reinterpret_cast<device const float4*>(X0);
        device const float4* x1 = reinterpret_cast<device const float4*>(X1);
        device const float4* w0 = reinterpret_cast<device const float4*>(r0);
        device const float4* w1 = reinterpret_cast<device const float4*>(r1);
        float4 s00 = float4(0.0f), s01 = float4(0.0f), s10 = float4(0.0f), s11 = float4(0.0f);
        for (uint i = lane; i < k4; i += 32u) {
            float4 wv0 = w0[i], wv1 = w1[i];
            float4 xv0 = x0[i], xv1 = x1[i];
            s00 = fma(wv0, xv0, s00); s01 = fma(wv0, xv1, s01);
            s10 = fma(wv1, xv0, s10); s11 = fma(wv1, xv1, s11);
        }
        a00 = (s00.x + s00.y) + (s00.z + s00.w);
        a01 = (s01.x + s01.y) + (s01.z + s01.w);
        a10 = (s10.x + s10.y) + (s10.z + s10.w);
        a11 = (s11.x + s11.y) + (s11.z + s11.w);
    } else {
        for (uint i = lane; i < in_dim; i += 32u) {
            float wv0 = r0[i], wv1 = r1[i];
            float xv0 = X0[i], xv1 = X1[i];
            a00 = fma(wv0, xv0, a00); a01 = fma(wv0, xv1, a01);
            a10 = fma(wv1, xv0, a10); a11 = fma(wv1, xv1, a11);
        }
    }
    o00 = a00; o01 = a01; o10 = a10; o11 = a11;
}

inline void q4d_f32_dot2_multi_nosum(
    device const float* XBase, thread const uint* x_offs, uint nt,
    device const float* r0, device const float* r1,
    uint in_dim, uint lane,
    thread float* out0, thread float* out1)
{
    for (uint t = 0u; t < nt; ++t) { out0[t] = 0.0f; out1[t] = 0.0f; }
    if ((in_dim & 3u) == 0u) {
        uint k4 = in_dim >> 2u;
        device const float4* w0 = reinterpret_cast<device const float4*>(r0);
        device const float4* w1 = reinterpret_cast<device const float4*>(r1);
        for (uint i = lane; i < k4; i += 32u) {
            float4 wv0 = w0[i], wv1 = w1[i];
            for (uint t = 0u; t < nt; ++t) {
                float4 xv = reinterpret_cast<device const float4*>(XBase + x_offs[t])[i];
                float4 p0 = wv0 * xv, p1 = wv1 * xv;
                out0[t] += (p0.x + p0.y) + (p0.z + p0.w);
                out1[t] += (p1.x + p1.y) + (p1.z + p1.w);
            }
        }
    } else {
        for (uint i = lane; i < in_dim; i += 32u) {
            float wv0 = r0[i], wv1 = r1[i];
            for (uint t = 0u; t < nt; ++t) {
                float xv = XBase[x_offs[t] + i];
                out0[t] = fma(wv0, xv, out0[t]);
                out1[t] = fma(wv1, xv, out1[t]);
            }
        }
    }
}

// --- IQ4_XS (136 bytes / 256 weights) ---
inline void q4d_iq4_xs_decode_u32(
    uint q4, threadgroup const char* lut, thread float4& wl, thread float4& wh)
{
    wl = float4(
        float(lut[q4 & 0xFu]), float(lut[(q4 >> 8u) & 0xFu]),
        float(lut[(q4 >> 16u) & 0xFu]), float(lut[(q4 >> 24u) & 0xFu]));
    wh = float4(
        float(lut[(q4 >> 4u) & 0xFu]), float(lut[(q4 >> 12u) & 0xFu]),
        float(lut[(q4 >> 20u) & 0xFu]), float(lut[q4 >> 28u]));
}

inline float q4d_iq4_xs_f4_dot(float4 wl, float4 wh, float4 xl, float4 xh) {
    float4 s = fma(wh, xh, wl * xl);
    return (s.x + s.y) + (s.z + s.w);
}

inline float2 q4d_iq4_xs_dot2_nosum(
    device const float* X, device const uchar* r0, device const uchar* r1,
    uint blocks, uint in_dim, uint lane, threadgroup const char* lut)
{
    if ((blocks & 7u) != 0u || (in_dim & 255u) != 0u) {
        uint hl = lane & 15u, sub_off = lane >> 4u;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint b = 0u; b < blocks; ++b) {
            ulong boff = ulong(b) * 136ul;
            device const uchar* blk0 = r0 + boff;
            device const uchar* blk1 = r1 + boff;
            float d0 = float(*(device const half*)(blk0));
            float d1 = float(*(device const half*)(blk1));
            uint sh0 = uint(*(device const ushort*)(blk0 + 2u));
            uint sh1 = uint(*(device const ushort*)(blk1 + 2u));
            uint k_base = b * 256u;
            for (uint pair = 0u; pair < 4u; ++pair) {
                uint ib = pair * 2u + sub_off;
                float dl0 = d0 * float(int(((uint(blk0[4u + pair]) >> (4u * sub_off)) & 0x0Fu) | (((sh0 >> (2u * ib)) & 0x03u) << 4u)) - 32);
                float dl1 = d1 * float(int(((uint(blk1[4u + pair]) >> (4u * sub_off)) & 0x0Fu) | (((sh1 >> (2u * ib)) & 0x03u) << 4u)) - 32);
                uchar q0 = blk0[8u + ib * 16u + hl], q1 = blk1[8u + ib * 16u + hl];
                uint il = k_base + ib * 32u + hl, ih = il + 16u;
                if (il < in_dim) {
                    float xl = X[il];
                    acc0 = fma(dl0 * float(lut[q0 & 0x0Fu]), xl, acc0);
                    acc1 = fma(dl1 * float(lut[q1 & 0x0Fu]), xl, acc1);
                }
                if (ih < in_dim) {
                    float xh = X[ih];
                    acc0 = fma(dl0 * float(lut[q0 >> 4u]), xh, acc0);
                    acc1 = fma(dl1 * float(lut[q1 >> 4u]), xh, acc1);
                }
            }
        }
        return float2(acc0, acc1);
    }
    uint q_byte = (lane & 3u) << 2u;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint b = lane >> 2u; b < blocks; b += 8u) {
        ulong boff = ulong(b) * 136ul;
        device const uchar* blk0 = r0 + boff;
        device const uchar* blk1 = r1 + boff;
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
            float4 xl = *(device const float4*)(X + x_idx);
            float4 xh = *(device const float4*)(X + x_idx + 16u);
            uint sl_sh = 4u * ib, sh_sh = 2u * ib;
            float ls0 = float(int(((sl0 >> sl_sh) & 0x0Fu) | (((sh0 >> sh_sh) & 0x03u) << 4u)) - 32);
            float ls1 = float(int(((sl1 >> sl_sh) & 0x0Fu) | (((sh1 >> sh_sh) & 0x03u) << 4u)) - 32);
            float4 wl0, wh0, wl1, wh1;
            q4d_iq4_xs_decode_u32(*(device const uint*)(qs0 + ib * 16u), lut, wl0, wh0);
            q4d_iq4_xs_decode_u32(*(device const uint*)(qs1 + ib * 16u), lut, wl1, wh1);
            ba0 = fma(ls0, q4d_iq4_xs_f4_dot(wl0, wh0, xl, xh), ba0);
            ba1 = fma(ls1, q4d_iq4_xs_f4_dot(wl1, wh1, xl, xh), ba1);
        }
        acc0 = fma(d0, ba0, acc0);
        acc1 = fma(d1, ba1, acc1);
    }
    return float2(acc0, acc1);
}

inline void q4d_iq4_xs_dot2_pair_nosum(
    device const float* X0, device const float* X1,
    device const uchar* r0, device const uchar* r1,
    uint blocks, uint in_dim, uint lane, threadgroup const char* lut,
    thread float& o00, thread float& o01, thread float& o10, thread float& o11)
{
    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    if ((blocks & 7u) != 0u || (in_dim & 255u) != 0u) {
        uint hl = lane & 15u, sub_off = lane >> 4u;
        for (uint b = 0u; b < blocks; ++b) {
            ulong boff = ulong(b) * 136ul;
            device const uchar* blk0 = r0 + boff;
            device const uchar* blk1 = r1 + boff;
            float d0 = float(*(device const half*)(blk0));
            float d1 = float(*(device const half*)(blk1));
            uint sh0 = uint(*(device const ushort*)(blk0 + 2u));
            uint sh1 = uint(*(device const ushort*)(blk1 + 2u));
            uint k_base = b * 256u;
            for (uint pair = 0u; pair < 4u; ++pair) {
                uint ib = pair * 2u + sub_off;
                float dl0 = d0 * float(int(((uint(blk0[4u + pair]) >> (4u * sub_off)) & 0x0Fu) | (((sh0 >> (2u * ib)) & 0x03u) << 4u)) - 32);
                float dl1 = d1 * float(int(((uint(blk1[4u + pair]) >> (4u * sub_off)) & 0x0Fu) | (((sh1 >> (2u * ib)) & 0x03u) << 4u)) - 32);
                uchar q0 = blk0[8u + ib * 16u + hl], q1 = blk1[8u + ib * 16u + hl];
                uint il = k_base + ib * 32u + hl, ih = il + 16u;
                if (il < in_dim) {
                    float w0 = dl0 * float(lut[q0 & 0x0Fu]);
                    float w1 = dl1 * float(lut[q1 & 0x0Fu]);
                    float x0 = X0[il], x1 = X1[il];
                    a00 = fma(w0, x0, a00); a01 = fma(w0, x1, a01);
                    a10 = fma(w1, x0, a10); a11 = fma(w1, x1, a11);
                }
                if (ih < in_dim) {
                    float w0 = dl0 * float(lut[q0 >> 4u]);
                    float w1 = dl1 * float(lut[q1 >> 4u]);
                    float x0 = X0[ih], x1 = X1[ih];
                    a00 = fma(w0, x0, a00); a01 = fma(w0, x1, a01);
                    a10 = fma(w1, x0, a10); a11 = fma(w1, x1, a11);
                }
            }
        }
        o00 = a00; o01 = a01; o10 = a10; o11 = a11;
        return;
    }
    uint q_byte = (lane & 3u) << 2u;
    for (uint b = lane >> 2u; b < blocks; b += 8u) {
        ulong boff = ulong(b) * 136ul;
        device const uchar* blk0 = r0 + boff;
        device const uchar* blk1 = r1 + boff;
        float d0 = float(*(device const half*)(blk0)), d1 = float(*(device const half*)(blk1));
        uint sh0 = uint(*(device const ushort*)(blk0 + 2u)), sh1 = uint(*(device const ushort*)(blk1 + 2u));
        uint sl0 = *(device const uint*)(blk0 + 4u), sl1 = *(device const uint*)(blk1 + 4u);
        device const uchar* qs0 = blk0 + 8u + q_byte;
        device const uchar* qs1 = blk1 + 8u + q_byte;
        uint k_base = b * 256u + q_byte;
        float ba00 = 0.0f, ba01 = 0.0f, ba10 = 0.0f, ba11 = 0.0f;
        #pragma unroll
        for (uint ib = 0u; ib < 8u; ++ib) {
            uint x_idx = k_base + ib * 32u;
            uint sl_sh = 4u * ib, sh_sh = 2u * ib;
            float ls0 = float(int(((sl0 >> sl_sh) & 0x0Fu) | (((sh0 >> sh_sh) & 0x03u) << 4u)) - 32);
            float ls1 = float(int(((sl1 >> sl_sh) & 0x0Fu) | (((sh1 >> sh_sh) & 0x03u) << 4u)) - 32);
            float4 wl0, wh0, wl1, wh1;
            q4d_iq4_xs_decode_u32(*(device const uint*)(qs0 + ib * 16u), lut, wl0, wh0);
            q4d_iq4_xs_decode_u32(*(device const uint*)(qs1 + ib * 16u), lut, wl1, wh1);
            float4 xl0 = *(device const float4*)(X0 + x_idx);
            float4 xh0 = *(device const float4*)(X0 + x_idx + 16u);
            float4 xl1 = *(device const float4*)(X1 + x_idx);
            float4 xh1 = *(device const float4*)(X1 + x_idx + 16u);
            ba00 = fma(ls0, q4d_iq4_xs_f4_dot(wl0, wh0, xl0, xh0), ba00);
            ba01 = fma(ls0, q4d_iq4_xs_f4_dot(wl0, wh0, xl1, xh1), ba01);
            ba10 = fma(ls1, q4d_iq4_xs_f4_dot(wl1, wh1, xl0, xh0), ba10);
            ba11 = fma(ls1, q4d_iq4_xs_f4_dot(wl1, wh1, xl1, xh1), ba11);
        }
        a00 = fma(d0, ba00, a00); a01 = fma(d0, ba01, a01);
        a10 = fma(d1, ba10, a10); a11 = fma(d1, ba11, a11);
    }
    o00 = a00; o01 = a01; o10 = a10; o11 = a11;
}

inline void q4d_iq4_xs_dot2_multi_nosum(
    device const float* XBase, thread const uint* x_offs, uint nt,
    device const uchar* r0, device const uchar* r1,
    uint blocks, uint in_dim, uint lane, threadgroup const char* lut,
    thread float* out0, thread float* out1)
{
    for (uint t = 0u; t < nt; ++t) { out0[t] = 0.0f; out1[t] = 0.0f; }
    if ((blocks & 7u) != 0u || (in_dim & 255u) != 0u) {
        uint hl = lane & 15u, sub_off = lane >> 4u;
        for (uint b = 0u; b < blocks; ++b) {
            ulong boff = ulong(b) * 136ul;
            device const uchar* blk0 = r0 + boff;
            device const uchar* blk1 = r1 + boff;
            float d0 = float(*(device const half*)(blk0));
            float d1 = float(*(device const half*)(blk1));
            uint sh0 = uint(*(device const ushort*)(blk0 + 2u));
            uint sh1 = uint(*(device const ushort*)(blk1 + 2u));
            uint k_base = b * 256u;
            for (uint pair = 0u; pair < 4u; ++pair) {
                uint ib = pair * 2u + sub_off;
                float dl0 = d0 * float(int(((uint(blk0[4u + pair]) >> (4u * sub_off)) & 0x0Fu) | (((sh0 >> (2u * ib)) & 0x03u) << 4u)) - 32);
                float dl1 = d1 * float(int(((uint(blk1[4u + pair]) >> (4u * sub_off)) & 0x0Fu) | (((sh1 >> (2u * ib)) & 0x03u) << 4u)) - 32);
                uchar q0 = blk0[8u + ib * 16u + hl], q1 = blk1[8u + ib * 16u + hl];
                uint il = k_base + ib * 32u + hl, ih = il + 16u;
                float w0l = dl0 * float(lut[q0 & 0x0Fu]), w1l = dl1 * float(lut[q1 & 0x0Fu]);
                float w0h = dl0 * float(lut[q0 >> 4u]),   w1h = dl1 * float(lut[q1 >> 4u]);
                for (uint t = 0u; t < nt; ++t) {
                    device const float* xt = XBase + x_offs[t];
                    if (il < in_dim) {
                        float xl = xt[il];
                        out0[t] = fma(w0l, xl, out0[t]);
                        out1[t] = fma(w1l, xl, out1[t]);
                    }
                    if (ih < in_dim) {
                        float xh = xt[ih];
                        out0[t] = fma(w0h, xh, out0[t]);
                        out1[t] = fma(w1h, xh, out1[t]);
                    }
                }
            }
        }
        return;
    }
    uint q_byte = (lane & 3u) << 2u;
    for (uint b = lane >> 2u; b < blocks; b += 8u) {
        ulong boff = ulong(b) * 136ul;
        device const uchar* blk0 = r0 + boff;
        device const uchar* blk1 = r1 + boff;
        float d0 = float(*(device const half*)(blk0)), d1 = float(*(device const half*)(blk1));
        uint sh0 = uint(*(device const ushort*)(blk0 + 2u)), sh1 = uint(*(device const ushort*)(blk1 + 2u));
        uint sl0 = *(device const uint*)(blk0 + 4u), sl1 = *(device const uint*)(blk1 + 4u);
        device const uchar* qs0 = blk0 + 8u + q_byte;
        device const uchar* qs1 = blk1 + 8u + q_byte;
        uint k_base = b * 256u + q_byte;
        float ba0[8], ba1[8];
        for (uint t = 0u; t < nt; ++t) { ba0[t] = 0.0f; ba1[t] = 0.0f; }
        #pragma unroll
        for (uint ib = 0u; ib < 8u; ++ib) {
            uint x_idx = k_base + ib * 32u;
            uint sl_sh = 4u * ib, sh_sh = 2u * ib;
            float ls0 = float(int(((sl0 >> sl_sh) & 0x0Fu) | (((sh0 >> sh_sh) & 0x03u) << 4u)) - 32);
            float ls1 = float(int(((sl1 >> sl_sh) & 0x0Fu) | (((sh1 >> sh_sh) & 0x03u) << 4u)) - 32);
            float4 wl0, wh0, wl1, wh1;
            q4d_iq4_xs_decode_u32(*(device const uint*)(qs0 + ib * 16u), lut, wl0, wh0);
            q4d_iq4_xs_decode_u32(*(device const uint*)(qs1 + ib * 16u), lut, wl1, wh1);
            for (uint t = 0u; t < nt; ++t) {
                device const float* xt = XBase + x_offs[t] + x_idx;
                float4 xl = *(device const float4*)(xt);
                float4 xh = *(device const float4*)(xt + 16u);
                ba0[t] = fma(ls0, q4d_iq4_xs_f4_dot(wl0, wh0, xl, xh), ba0[t]);
                ba1[t] = fma(ls1, q4d_iq4_xs_f4_dot(wl1, wh1, xl, xh), ba1[t]);
            }
        }
        for (uint t = 0u; t < nt; ++t) {
            out0[t] = fma(d0, ba0[t], out0[t]);
            out1[t] = fma(d1, ba1[t], out1[t]);
        }
    }
}

// --- Q4_K (144 bytes / 256 weights) ---
inline void q4d_q4_k_acc_tok(
    float sc_l, float sc_h, float mn_l, float mn_h,
    float ql0, float ql1, float qh0, float qh1,
    float2 xl, float2 xh,
    thread float& bd, thread float& bm)
{
    bd = fma(sc_l, fma(ql1, xl.y, ql0 * xl.x), bd);
    bd = fma(sc_h, fma(qh1, xh.y, qh0 * xh.x), bd);
    bm = fma(mn_l, xl.x + xl.y, fma(mn_h, xh.x + xh.y, bm));
}

inline void q4d_q4_k_dot2_multi_nosum(
    device const float* XBase, thread const uint* x_offs, uint nt,
    device const uchar* r0, device const uchar* r1,
    uint blocks, uint in_dim, uint lane,
    thread float* out0, thread float* out1)
{
    for (uint t = 0u; t < nt; ++t) { out0[t] = 0.0f; out1[t] = 0.0f; }
    if ((blocks & 1u) != 0u || (in_dim & 255u) != 0u) {
        for (uint b = 0u; b < blocks; ++b) {
            ulong boff = ulong(b) * 144ul;
            device const uchar* blk0 = r0 + boff;
            device const uchar* blk1 = r1 + boff;
            float d0 = float(*(device const half*)(blk0)), dm0 = float(*(device const half*)(blk0 + 2u));
            float d1 = float(*(device const half*)(blk1)), dm1 = float(*(device const half*)(blk1 + 2u));
            uint sl0, sh0, ml0, mh0, sl1, sh1, ml1, mh1;
            q4d_unpack_k4_scales(blk0, sl0, sh0, ml0, mh0);
            q4d_unpack_k4_scales(blk1, sl1, sh1, ml1, mh1);
            uint k_base = b * 256u;
            #pragma unroll
            for (uint ch = 0u; ch < 4u; ++ch) {
                uint s = (ch & 1u) * 16u;
                uint sc0 = (ch < 2u) ? sl0 : sh0, mn0 = (ch < 2u) ? ml0 : mh0;
                uint sc1 = (ch < 2u) ? sl1 : sh1, mn1 = (ch < 2u) ? ml1 : mh1;
                uchar q0 = blk0[16u + ch * 32u + lane], q1 = blk1[16u + ch * 32u + lane];
                float w0l = fma(d0 * float((sc0 >> s) & 0xFFu), float(q0 & 0x0Fu), -(dm0 * float((mn0 >> s) & 0xFFu)));
                float w0h = fma(d0 * float((sc0 >> (s + 8u)) & 0xFFu), float(q0 >> 4u), -(dm0 * float((mn0 >> (s + 8u)) & 0xFFu)));
                float w1l = fma(d1 * float((sc1 >> s) & 0xFFu), float(q1 & 0x0Fu), -(dm1 * float((mn1 >> s) & 0xFFu)));
                float w1h = fma(d1 * float((sc1 >> (s + 8u)) & 0xFFu), float(q1 >> 4u), -(dm1 * float((mn1 >> (s + 8u)) & 0xFFu)));
                uint il = k_base + ch * 64u + lane, ih = il + 32u;
                for (uint t = 0u; t < nt; ++t) {
                    device const float* xt = XBase + x_offs[t];
                    if (il < in_dim) { float xl = xt[il]; out0[t] = fma(w0l, xl, out0[t]); out1[t] = fma(w1l, xl, out1[t]); }
                    if (ih < in_dim) { float xh = xt[ih]; out0[t] = fma(w0h, xh, out0[t]); out1[t] = fma(w1h, xh, out1[t]); }
                }
            }
        }
        return;
    }
    uint hl2 = (lane & 15u) << 1u;
    for (uint b = lane >> 4u; b < blocks; b += 2u) {
        ulong boff = ulong(b) * 144ul;
        device const uchar* blk0 = r0 + boff;
        device const uchar* blk1 = r1 + boff;
        float d0 = float(*(device const half*)(blk0)), dm0 = float(*(device const half*)(blk0 + 2u));
        float d1 = float(*(device const half*)(blk1)), dm1 = float(*(device const half*)(blk1 + 2u));
        uint sl0, sh0, ml0, mh0, sl1, sh1, ml1, mh1;
        q4d_unpack_k4_scales(blk0, sl0, sh0, ml0, mh0);
        q4d_unpack_k4_scales(blk1, sl1, sh1, ml1, mh1);
        device const uchar* qs0 = blk0 + 16u + hl2;
        device const uchar* qs1 = blk1 + 16u + hl2;
        uint k_base = b * 256u + hl2;
        float bd0[8], bm0[8], bd1[8], bm1[8];
        for (uint t = 0u; t < nt; ++t) { bd0[t] = 0.0f; bm0[t] = 0.0f; bd1[t] = 0.0f; bm1[t] = 0.0f; }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            uint il = k_base + ch * 64u, s = (ch & 1u) * 16u;
            uint sc0 = (ch < 2u) ? sl0 : sh0, mn0 = (ch < 2u) ? ml0 : mh0;
            uint sc1 = (ch < 2u) ? sl1 : sh1, mn1 = (ch < 2u) ? ml1 : mh1;
            ushort q0 = *(device const ushort*)(qs0 + ch * 32u);
            ushort q1 = *(device const ushort*)(qs1 + ch * 32u);
            float sc0l = float((sc0 >> s) & 0xFFu), sc0h = float((sc0 >> (s + 8u)) & 0xFFu);
            float mn0l = float((mn0 >> s) & 0xFFu), mn0h = float((mn0 >> (s + 8u)) & 0xFFu);
            float sc1l = float((sc1 >> s) & 0xFFu), sc1h = float((sc1 >> (s + 8u)) & 0xFFu);
            float mn1l = float((mn1 >> s) & 0xFFu), mn1h = float((mn1 >> (s + 8u)) & 0xFFu);
            float q0_l0 = float(q0 & 0x0Fu), q0_l1 = float((q0 >> 8u) & 0x0Fu);
            float q0_h0 = float((q0 >> 4u) & 0x0Fu), q0_h1 = float(q0 >> 12u);
            float q1_l0 = float(q1 & 0x0Fu), q1_l1 = float((q1 >> 8u) & 0x0Fu);
            float q1_h0 = float((q1 >> 4u) & 0x0Fu), q1_h1 = float(q1 >> 12u);
            for (uint t = 0u; t < nt; ++t) {
                device const float* xt = XBase + x_offs[t] + il;
                float2 xl = *(device const float2*)(xt);
                float2 xh = *(device const float2*)(xt + 32u);
                q4d_q4_k_acc_tok(sc0l, sc0h, mn0l, mn0h, q0_l0, q0_l1, q0_h0, q0_h1, xl, xh, bd0[t], bm0[t]);
                q4d_q4_k_acc_tok(sc1l, sc1h, mn1l, mn1h, q1_l0, q1_l1, q1_h0, q1_h1, xl, xh, bd1[t], bm1[t]);
            }
        }
        for (uint t = 0u; t < nt; ++t) {
            out0[t] = fma(d0, bd0[t], fma(-dm0, bm0[t], out0[t]));
            out1[t] = fma(d1, bd1[t], fma(-dm1, bm1[t], out1[t]));
        }
    }
}

// --- Q5_K (176 bytes / 256 weights) ---
inline void q4d_q5_k_dot2_multi_nosum(
    device const float* XBase, thread const uint* x_offs, uint nt,
    device const uchar* r0, device const uchar* r1,
    uint blocks, uint in_dim, uint lane,
    thread float* out0, thread float* out1)
{
    for (uint t = 0u; t < nt; ++t) { out0[t] = 0.0f; out1[t] = 0.0f; }
    if ((blocks & 1u) != 0u || (in_dim & 255u) != 0u) {
        for (uint b = 0u; b < blocks; ++b) {
            ulong boff = ulong(b) * 176ul;
            device const uchar* blk0 = r0 + boff;
            device const uchar* blk1 = r1 + boff;
            float d0 = float(*(device const half*)(blk0)), dm0 = float(*(device const half*)(blk0 + 2u));
            float d1 = float(*(device const half*)(blk1)), dm1 = float(*(device const half*)(blk1 + 2u));
            uint sl0, sh0, ml0, mh0, sl1, sh1, ml1, mh1;
            q4d_unpack_k4_scales(blk0, sl0, sh0, ml0, mh0);
            q4d_unpack_k4_scales(blk1, sl1, sh1, ml1, mh1);
            uchar qh0 = blk0[16u + lane], qh1 = blk1[16u + lane];
            uint k_base = b * 256u;
            #pragma unroll
            for (uint ch = 0u; ch < 4u; ++ch) {
                uint s = (ch & 1u) * 16u, u1 = 1u << (ch * 2u), u2 = u1 << 1u;
                uint sc0 = (ch < 2u) ? sl0 : sh0, mn0 = (ch < 2u) ? ml0 : mh0;
                uint sc1 = (ch < 2u) ? sl1 : sh1, mn1 = (ch < 2u) ? ml1 : mh1;
                uchar q0 = blk0[48u + ch * 32u + lane], q1 = blk1[48u + ch * 32u + lane];
                float q0l = float((q0 & 0x0Fu) + (((qh0 & u1) != 0u) ? 16u : 0u));
                float q0h = float((q0 >> 4u)   + (((qh0 & u2) != 0u) ? 16u : 0u));
                float q1l = float((q1 & 0x0Fu) + (((qh1 & u1) != 0u) ? 16u : 0u));
                float q1h = float((q1 >> 4u)   + (((qh1 & u2) != 0u) ? 16u : 0u));
                float w0l = fma(d0 * float((sc0 >> s) & 0xFFu), q0l, -(dm0 * float((mn0 >> s) & 0xFFu)));
                float w0h = fma(d0 * float((sc0 >> (s + 8u)) & 0xFFu), q0h, -(dm0 * float((mn0 >> (s + 8u)) & 0xFFu)));
                float w1l = fma(d1 * float((sc1 >> s) & 0xFFu), q1l, -(dm1 * float((mn1 >> s) & 0xFFu)));
                float w1h = fma(d1 * float((sc1 >> (s + 8u)) & 0xFFu), q1h, -(dm1 * float((mn1 >> (s + 8u)) & 0xFFu)));
                uint il = k_base + ch * 64u + lane, ih = il + 32u;
                for (uint t = 0u; t < nt; ++t) {
                    device const float* xt = XBase + x_offs[t];
                    if (il < in_dim) { float xl = xt[il]; out0[t] = fma(w0l, xl, out0[t]); out1[t] = fma(w1l, xl, out1[t]); }
                    if (ih < in_dim) { float xh = xt[ih]; out0[t] = fma(w0h, xh, out0[t]); out1[t] = fma(w1h, xh, out1[t]); }
                }
            }
        }
        return;
    }
    uint hl2 = (lane & 15u) << 1u;
    for (uint b = lane >> 4u; b < blocks; b += 2u) {
        ulong boff = ulong(b) * 176ul;
        device const uchar* blk0 = r0 + boff;
        device const uchar* blk1 = r1 + boff;
        float d0 = float(*(device const half*)(blk0)), dm0 = float(*(device const half*)(blk0 + 2u));
        float d1 = float(*(device const half*)(blk1)), dm1 = float(*(device const half*)(blk1 + 2u));
        uint sl0, sh0, ml0, mh0, sl1, sh1, ml1, mh1;
        q4d_unpack_k4_scales(blk0, sl0, sh0, ml0, mh0);
        q4d_unpack_k4_scales(blk1, sl1, sh1, ml1, mh1);
        uint qh0 = uint(*(device const ushort*)(blk0 + 16u + hl2));
        uint qh1 = uint(*(device const ushort*)(blk1 + 16u + hl2));
        device const uchar* qs0 = blk0 + 48u + hl2;
        device const uchar* qs1 = blk1 + 48u + hl2;
        uint k_base = b * 256u + hl2;
        float bd0[8], bm0[8], bd1[8], bm1[8];
        for (uint t = 0u; t < nt; ++t) { bd0[t] = 0.0f; bm0[t] = 0.0f; bd1[t] = 0.0f; bm1[t] = 0.0f; }
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            uint il = k_base + ch * 64u, s = (ch & 1u) * 16u, qhs = ch * 2u;
            uint sc0 = (ch < 2u) ? sl0 : sh0, mn0 = (ch < 2u) ? ml0 : mh0;
            uint sc1 = (ch < 2u) ? sl1 : sh1, mn1 = (ch < 2u) ? ml1 : mh1;
            ushort q0 = *(device const ushort*)(qs0 + ch * 32u);
            ushort q1 = *(device const ushort*)(qs1 + ch * 32u);
            float sc0l = float((sc0 >> s) & 0xFFu), sc0h = float((sc0 >> (s + 8u)) & 0xFFu);
            float mn0l = float((mn0 >> s) & 0xFFu), mn0h = float((mn0 >> (s + 8u)) & 0xFFu);
            float sc1l = float((sc1 >> s) & 0xFFu), sc1h = float((sc1 >> (s + 8u)) & 0xFFu);
            float mn1l = float((mn1 >> s) & 0xFFu), mn1h = float((mn1 >> (s + 8u)) & 0xFFu);
            float q0_l0 = float((q0 & 0x0Fu) | (((qh0 >> qhs) & 1u) << 4u));
            float q0_l1 = float(((q0 >> 8u) & 0x0Fu) | (((qh0 >> (qhs + 8u)) & 1u) << 4u));
            float q0_h0 = float(((q0 >> 4u) & 0x0Fu) | (((qh0 >> (qhs + 1u)) & 1u) << 4u));
            float q0_h1 = float((q0 >> 12u) | (((qh0 >> (qhs + 9u)) & 1u) << 4u));
            float q1_l0 = float((q1 & 0x0Fu) | (((qh1 >> qhs) & 1u) << 4u));
            float q1_l1 = float(((q1 >> 8u) & 0x0Fu) | (((qh1 >> (qhs + 8u)) & 1u) << 4u));
            float q1_h0 = float(((q1 >> 4u) & 0x0Fu) | (((qh1 >> (qhs + 1u)) & 1u) << 4u));
            float q1_h1 = float((q1 >> 12u) | (((qh1 >> (qhs + 9u)) & 1u) << 4u));
            for (uint t = 0u; t < nt; ++t) {
                device const float* xt = XBase + x_offs[t] + il;
                float2 xl = *(device const float2*)(xt);
                float2 xh = *(device const float2*)(xt + 32u);
                q4d_q4_k_acc_tok(sc0l, sc0h, mn0l, mn0h, q0_l0, q0_l1, q0_h0, q0_h1, xl, xh, bd0[t], bm0[t]);
                q4d_q4_k_acc_tok(sc1l, sc1h, mn1l, mn1h, q1_l0, q1_l1, q1_h0, q1_h1, xl, xh, bd1[t], bm1[t]);
            }
        }
        for (uint t = 0u; t < nt; ++t) {
            out0[t] = fma(d0, bd0[t], fma(-dm0, bm0[t], out0[t]));
            out1[t] = fma(d1, bd1[t], fma(-dm1, bm1[t], out1[t]));
        }
    }
}

// --- Q6_K (210 bytes / 256 weights) ---
inline void q4d_q6_k_decode_half(
    device const uchar* blk, uint half_idx, uint hl2, uint is,
    thread float4& w_even, thread float4& w_odd)
{
    device const uchar* ql = blk + half_idx * 64u + hl2;
    ushort qll = *(device const ushort*)(ql);
    ushort qlh = *(device const ushort*)(ql + 32u);
    ushort qhb = *(device const ushort*)(blk + 128u + half_idx * 32u + hl2);
    device const uchar* sc = blk + 192u + half_idx * 8u + is;
    float s0 = float(as_type<char>(sc[0u]));
    float s2 = float(as_type<char>(sc[2u]));
    float s4 = float(as_type<char>(sc[4u]));
    float s6 = float(as_type<char>(sc[6u]));
    w_even = float4(
        s0 * float(int((qll & 0x0Fu) | (((qhb >> 0u) & 3u) << 4u)) - 32),
        s2 * float(int((qlh & 0x0Fu) | (((qhb >> 2u) & 3u) << 4u)) - 32),
        s4 * float(int(((qll >> 4u) & 0x0Fu) | (((qhb >> 4u) & 3u) << 4u)) - 32),
        s6 * float(int(((qlh >> 4u) & 0x0Fu) | (((qhb >> 6u) & 3u) << 4u)) - 32));
    w_odd = float4(
        s0 * float(int(((qll >> 8u) & 0x0Fu) | (((qhb >> 8u) & 3u) << 4u)) - 32),
        s2 * float(int(((qlh >> 8u) & 0x0Fu) | (((qhb >> 10u) & 3u) << 4u)) - 32),
        s4 * float(int((qll >> 12u) | (((qhb >> 12u) & 3u) << 4u)) - 32),
        s6 * float(int((qlh >> 12u) | (((qhb >> 14u) & 3u) << 4u)) - 32));
}

inline void q4d_q6_k_dot2_multi_nosum(
    device const float* XBase, thread const uint* x_offs, uint nt,
    device const uchar* r0, device const uchar* r1,
    uint blocks, uint in_dim, uint lane,
    thread float* out0, thread float* out1)
{
    for (uint t = 0u; t < nt; ++t) { out0[t] = 0.0f; out1[t] = 0.0f; }
    if ((blocks & 1u) != 0u || (in_dim & 255u) != 0u) {
        uint is = lane >> 4u;
        for (uint b = 0u; b < blocks; ++b) {
            ulong boff = ulong(b) * 210ul;
            device const uchar* blk0 = r0 + boff;
            device const uchar* blk1 = r1 + boff;
            float d0 = float(*(device const half*)(blk0 + 208u));
            float d1 = float(*(device const half*)(blk1 + 208u));
            uint k_base = b * 256u;
            for (uint h = 0u; h < 2u; ++h) {
                uint h_base = k_base + h * 128u;
                uchar ql0a = blk0[h * 64u + lane], ql0b = blk0[h * 64u + lane + 32u], qh0 = blk0[128u + h * 32u + lane];
                uchar ql1a = blk1[h * 64u + lane], ql1b = blk1[h * 64u + lane + 32u], qh1 = blk1[128u + h * 32u + lane];
                device const uchar* sc0 = blk0 + 192u + h * 8u + is;
                device const uchar* sc1 = blk1 + 192u + h * 8u + is;
                float4 w0 = float4(
                    float(as_type<char>(sc0[0u])) * float(int((ql0a & 0x0Fu) | (((qh0 >> 0u) & 3u) << 4u)) - 32),
                    float(as_type<char>(sc0[2u])) * float(int((ql0b & 0x0Fu) | (((qh0 >> 2u) & 3u) << 4u)) - 32),
                    float(as_type<char>(sc0[4u])) * float(int((ql0a >> 4u)   | (((qh0 >> 4u) & 3u) << 4u)) - 32),
                    float(as_type<char>(sc0[6u])) * float(int((ql0b >> 4u)   | (((qh0 >> 6u) & 3u) << 4u)) - 32));
                float4 w1 = float4(
                    float(as_type<char>(sc1[0u])) * float(int((ql1a & 0x0Fu) | (((qh1 >> 0u) & 3u) << 4u)) - 32),
                    float(as_type<char>(sc1[2u])) * float(int((ql1b & 0x0Fu) | (((qh1 >> 2u) & 3u) << 4u)) - 32),
                    float(as_type<char>(sc1[4u])) * float(int((ql1a >> 4u)   | (((qh1 >> 4u) & 3u) << 4u)) - 32),
                    float(as_type<char>(sc1[6u])) * float(int((ql1b >> 4u)   | (((qh1 >> 6u) & 3u) << 4u)) - 32));
                uint i0 = h_base + lane;
                for (uint t = 0u; t < nt; ++t) {
                    device const float* xt = XBase + x_offs[t];
                    float s0 = 0.0f, s1 = 0.0f;
                    if (i0 < in_dim)       { float x = xt[i0];       s0 = fma(w0.x, x, s0); s1 = fma(w1.x, x, s1); }
                    if (i0 + 32u < in_dim) { float x = xt[i0 + 32u]; s0 = fma(w0.y, x, s0); s1 = fma(w1.y, x, s1); }
                    if (i0 + 64u < in_dim) { float x = xt[i0 + 64u]; s0 = fma(w0.z, x, s0); s1 = fma(w1.z, x, s1); }
                    if (i0 + 96u < in_dim) { float x = xt[i0 + 96u]; s0 = fma(w0.w, x, s0); s1 = fma(w1.w, x, s1); }
                    out0[t] = fma(d0, s0, out0[t]);
                    out1[t] = fma(d1, s1, out1[t]);
                }
            }
        }
        return;
    }
    uint hl = lane & 15u, hl2 = hl << 1u, is = hl >> 3u;
    for (uint b = lane >> 4u; b < blocks; b += 2u) {
        ulong boff = ulong(b) * 210ul;
        device const uchar* blk0 = r0 + boff;
        device const uchar* blk1 = r1 + boff;
        float d0 = float(*(device const half*)(blk0 + 208u));
        float d1 = float(*(device const half*)(blk1 + 208u));
        uint k_base = b * 256u + hl2;
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            uint i0 = k_base + h * 128u;
            float4 w0e, w0o, w1e, w1o;
            q4d_q6_k_decode_half(blk0, h, hl2, is, w0e, w0o);
            q4d_q6_k_decode_half(blk1, h, hl2, is, w1e, w1o);
            for (uint t = 0u; t < nt; ++t) {
                device const float* xt = XBase + x_offs[t] + i0;
                float2 x0 = *(device const float2*)(xt);
                float2 x1 = *(device const float2*)(xt + 32u);
                float2 x2 = *(device const float2*)(xt + 64u);
                float2 x3 = *(device const float2*)(xt + 96u);
                float4 xe = float4(x0.x, x1.x, x2.x, x3.x);
                float4 xo = float4(x0.y, x1.y, x2.y, x3.y);
                float4 p0 = fma(w0o, xo, w0e * xe);
                float4 p1 = fma(w1o, xo, w1e * xe);
                out0[t] = fma(d0, (p0.x + p0.y) + (p0.z + p0.w), out0[t]);
                out1[t] = fma(d1, (p1.x + p1.y) + (p1.z + p1.w), out1[t]);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 3) Deduplicated Batched MoE gate_up_swiglu kernels (grid=(ceil(ffn/2), max_u), tg=(32,2))
// -----------------------------------------------------------------------------

kernel void tv_q4m_moe_gate_up_dedup_f32(
    device const float* XBatch [[buffer(0)]],
    device const float* GateSlab [[buffer(1)]],
    device const float* UpSlab [[buffer(2)]],
    device const uint* UniqEids [[buffer(3)]],
    device const uint* UniqTokenMask [[buffer(4)]],
    device const uchar* UniqSlotIdx [[buffer(5)]],
    device const uint* UniqCount [[buffer(6)]],
    device float* MoeHiddenBatch [[buffer(7)]],
    constant Q4mMoeGateUpDedupParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint u = tgid.y;
    uint row = tgid.x * 2u + tptg.y;
    if (u >= UniqCount[0] || row >= p.ffn_dim) { return; }
    uint eid = UniqEids[u], mask = UniqTokenMask[u];
    ulong row_off = (ulong(eid) * ulong(p.ffn_dim) + ulong(row)) * ulong(p.in_dim);
    device const float* gp = GateSlab + row_off;
    device const float* up = UpSlab + row_off;
    uint pc = popcount(mask), base8 = u * 8u;
    if (pc == 1u) {
        uint m0 = ctz(mask);
        float2 gu = q4d_f32_dot2_nosum(XBatch + ulong(m0) * ulong(p.in_dim), gp, up, p.in_dim, tptg.x);
        float g0 = simd_sum(gu.x), u0 = simd_sum(gu.y);
        if (tptg.x == 0u) {
            MoeHiddenBatch[(m0 * p.top_k + uint(UniqSlotIdx[base8 + m0])) * p.ffn_dim + row] = q4d_silu(g0) * u0;
        }
    } else if (pc == 2u) {
        uint m0 = ctz(mask), m1 = ctz(mask & (mask - 1u));
        float g0, g1, u0, u1;
        q4d_f32_dot2_pair_nosum(
            XBatch + ulong(m0) * ulong(p.in_dim), XBatch + ulong(m1) * ulong(p.in_dim),
            gp, up, p.in_dim, tptg.x, g0, g1, u0, u1);
        g0 = simd_sum(g0); g1 = simd_sum(g1); u0 = simd_sum(u0); u1 = simd_sum(u1);
        if (tptg.x == 0u) {
            MoeHiddenBatch[(m0 * p.top_k + uint(UniqSlotIdx[base8 + m0])) * p.ffn_dim + row] = q4d_silu(g0) * u0;
            MoeHiddenBatch[(m1 * p.top_k + uint(UniqSlotIdx[base8 + m1])) * p.ffn_dim + row] = q4d_silu(g1) * u1;
        }
    } else {
        uint toks[8], x_offs[8], nt = 0u, tm = mask;
        while (tm != 0u) { uint m = ctz(tm); toks[nt] = m; x_offs[nt] = m * p.in_dim; nt += 1u; tm &= tm - 1u; }
        float gs[8], us[8];
        q4d_f32_dot2_multi_nosum(XBatch, x_offs, nt, gp, up, p.in_dim, tptg.x, gs, us);
        for (uint t = 0u; t < nt; ++t) {
            float gv = simd_sum(gs[t]), uv = simd_sum(us[t]);
            if (tptg.x == 0u) {
                uint m = toks[t];
                MoeHiddenBatch[(m * p.top_k + uint(UniqSlotIdx[base8 + m])) * p.ffn_dim + row] = q4d_silu(gv) * uv;
            }
        }
    }
}

kernel void tv_q4m_moe_gate_up_dedup_iq4_xs(
    device const float* XBatch [[buffer(0)]],
    device const uchar* GateSlab [[buffer(1)]],
    device const uchar* UpSlab [[buffer(2)]],
    device const uint* UniqEids [[buffer(3)]],
    device const uint* UniqTokenMask [[buffer(4)]],
    device const uchar* UniqSlotIdx [[buffer(5)]],
    device const uint* UniqCount [[buffer(6)]],
    device float* MoeHiddenBatch [[buffer(7)]],
    constant Q4mMoeGateUpDedupParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    threadgroup char tg_lut[16];
    if (tptg.y == 0u && tptg.x < 16u) { tg_lut[tptg.x] = Q4D_KVALUES_IQ4NL[tptg.x]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint u = tgid.y;
    uint row = tgid.x * 2u + tptg.y;
    if (u >= UniqCount[0] || row >= p.ffn_dim) { return; }
    uint eid = UniqEids[u], mask = UniqTokenMask[u];
    ulong row_off = (ulong(eid) * ulong(p.ffn_dim) + ulong(row)) * ulong(p.blocks_per_row) * 136ul;
    device const uchar* gp = GateSlab + row_off;
    device const uchar* up = UpSlab + row_off;
    uint pc = popcount(mask), base8 = u * 8u;
    if (pc == 1u) {
        uint m0 = ctz(mask);
        float2 gu = q4d_iq4_xs_dot2_nosum(XBatch + ulong(m0) * ulong(p.in_dim), gp, up, p.blocks_per_row, p.in_dim, tptg.x, tg_lut);
        float g0 = simd_sum(gu.x), u0 = simd_sum(gu.y);
        if (tptg.x == 0u) {
            MoeHiddenBatch[(m0 * p.top_k + uint(UniqSlotIdx[base8 + m0])) * p.ffn_dim + row] = q4d_silu(g0) * u0;
        }
    } else if (pc == 2u) {
        uint m0 = ctz(mask), m1 = ctz(mask & (mask - 1u));
        float g0, g1, u0, u1;
        q4d_iq4_xs_dot2_pair_nosum(
            XBatch + ulong(m0) * ulong(p.in_dim), XBatch + ulong(m1) * ulong(p.in_dim),
            gp, up, p.blocks_per_row, p.in_dim, tptg.x, tg_lut, g0, g1, u0, u1);
        g0 = simd_sum(g0); g1 = simd_sum(g1); u0 = simd_sum(u0); u1 = simd_sum(u1);
        if (tptg.x == 0u) {
            MoeHiddenBatch[(m0 * p.top_k + uint(UniqSlotIdx[base8 + m0])) * p.ffn_dim + row] = q4d_silu(g0) * u0;
            MoeHiddenBatch[(m1 * p.top_k + uint(UniqSlotIdx[base8 + m1])) * p.ffn_dim + row] = q4d_silu(g1) * u1;
        }
    } else {
        uint toks[8], x_offs[8], nt = 0u, tm = mask;
        while (tm != 0u) { uint m = ctz(tm); toks[nt] = m; x_offs[nt] = m * p.in_dim; nt += 1u; tm &= tm - 1u; }
        float gs[8], us[8];
        q4d_iq4_xs_dot2_multi_nosum(XBatch, x_offs, nt, gp, up, p.blocks_per_row, p.in_dim, tptg.x, tg_lut, gs, us);
        for (uint t = 0u; t < nt; ++t) {
            float gv = simd_sum(gs[t]), uv = simd_sum(us[t]);
            if (tptg.x == 0u) {
                uint m = toks[t];
                MoeHiddenBatch[(m * p.top_k + uint(UniqSlotIdx[base8 + m])) * p.ffn_dim + row] = q4d_silu(gv) * uv;
            }
        }
    }
}

#define DEFINE_Q4D_GATE_UP_KQUANT(NAME, MULTI_FN, BLK_BYTES) \
kernel void NAME( \
    device const float* XBatch [[buffer(0)]], \
    device const uchar* GateSlab [[buffer(1)]], \
    device const uchar* UpSlab [[buffer(2)]], \
    device const uint* UniqEids [[buffer(3)]], \
    device const uint* UniqTokenMask [[buffer(4)]], \
    device const uchar* UniqSlotIdx [[buffer(5)]], \
    device const uint* UniqCount [[buffer(6)]], \
    device float* MoeHiddenBatch [[buffer(7)]], \
    constant Q4mMoeGateUpDedupParams& p [[buffer(8)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 tptg [[thread_position_in_threadgroup]]) \
{ \
    uint u = tgid.y; \
    uint row = tgid.x * 2u + tptg.y; \
    if (u >= UniqCount[0] || row >= p.ffn_dim) { return; } \
    uint eid = UniqEids[u], mask = UniqTokenMask[u]; \
    ulong row_off = (ulong(eid) * ulong(p.ffn_dim) + ulong(row)) * ulong(p.blocks_per_row) * ulong(BLK_BYTES); \
    uint toks[8], x_offs[8], nt = 0u, tm = mask; \
    while (tm != 0u) { uint m = ctz(tm); toks[nt] = m; x_offs[nt] = m * p.in_dim; nt += 1u; tm &= tm - 1u; } \
    float gs[8], us[8]; \
    MULTI_FN(XBatch, x_offs, nt, GateSlab + row_off, UpSlab + row_off, p.blocks_per_row, p.in_dim, tptg.x, gs, us); \
    uint base8 = u * 8u; \
    for (uint t = 0u; t < nt; ++t) { \
        float gv = simd_sum(gs[t]), uv = simd_sum(us[t]); \
        if (tptg.x == 0u) { \
            uint m = toks[t]; \
            MoeHiddenBatch[(m * p.top_k + uint(UniqSlotIdx[base8 + m])) * p.ffn_dim + row] = q4d_silu(gv) * uv; \
        } \
    } \
}

DEFINE_Q4D_GATE_UP_KQUANT(tv_q4m_moe_gate_up_dedup_q4_k, q4d_q4_k_dot2_multi_nosum, 144u)
DEFINE_Q4D_GATE_UP_KQUANT(tv_q4m_moe_gate_up_dedup_q5_k, q4d_q5_k_dot2_multi_nosum, 176u)
DEFINE_Q4D_GATE_UP_KQUANT(tv_q4m_moe_gate_up_dedup_q6_k, q4d_q6_k_dot2_multi_nosum, 210u)

// -----------------------------------------------------------------------------
// 4) Deduplicated Batched MoE down_sum kernels (grid=(ceil(out_dim/4), 1), tg=(32,2))
// -----------------------------------------------------------------------------

kernel void tv_q4m_moe_down_dedup_f32(
    device const float* MoeHiddenBatch [[buffer(0)]],
    device const float* DownSlab [[buffer(1)]],
    device const uint* UniqEids [[buffer(2)]],
    device const uint* UniqTokenMask [[buffer(3)]],
    device const uchar* UniqSlotIdx [[buffer(4)]],
    device const float* UniqWeight [[buffer(5)]],
    device const uint* UniqCount [[buffer(6)]],
    device float* OutBatch [[buffer(7)]],
    constant Q4mMoeDownDedupParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row0 = (tgid.x * 2u + tptg.y) * 2u;
    if (row0 >= p.out_dim) { return; }
    bool has_r1 = (row0 + 1u) < p.out_dim;
    uint u_cnt = UniqCount[0];
    ulong expert_elems = ulong(p.out_dim) * ulong(p.in_dim);
    if (p.m_tokens == 2u) {
        float t00 = 0.0f, t01 = 0.0f, t10 = 0.0f, t11 = 0.0f;
        for (uint u = 0u; u < u_cnt; ++u) {
            uint eid = UniqEids[u], mask = UniqTokenMask[u], base8 = u * 8u;
            device const float* r0 = DownSlab + ulong(eid) * expert_elems + ulong(row0) * ulong(p.in_dim);
            device const float* r1 = has_r1 ? (r0 + p.in_dim) : r0;
            if (mask == 3u) {
                float p00, p01, p10, p11;
                q4d_f32_dot2_pair_nosum(
                    MoeHiddenBatch + ulong(uint(UniqSlotIdx[base8])) * ulong(p.in_dim),
                    MoeHiddenBatch + ulong(p.top_k + uint(UniqSlotIdx[base8 + 1u])) * ulong(p.in_dim),
                    r0, r1, p.in_dim, tptg.x, p00, p01, p10, p11);
                float w0 = UniqWeight[base8], w1 = UniqWeight[base8 + 1u];
                t00 = fma(w0, p00, t00); t01 = fma(w1, p01, t01);
                t10 = fma(w0, p10, t10); t11 = fma(w1, p11, t11);
            } else {
                uint m0 = ctz(mask);
                float w0 = UniqWeight[base8 + m0];
                float2 part = q4d_f32_dot2_nosum(
                    MoeHiddenBatch + ulong(m0 * p.top_k + uint(UniqSlotIdx[base8 + m0])) * ulong(p.in_dim),
                    r0, r1, p.in_dim, tptg.x);
                if (m0 == 0u) { t00 = fma(w0, part.x, t00); t10 = fma(w0, part.y, t10); }
                else          { t01 = fma(w0, part.x, t01); t11 = fma(w0, part.y, t11); }
            }
        }
        t00 = simd_sum(t00); t01 = simd_sum(t01);
        if (has_r1) { t10 = simd_sum(t10); t11 = simd_sum(t11); }
        if (tptg.x == 0u) {
            OutBatch[row0] = t00; OutBatch[p.out_dim + row0] = t01;
            if (has_r1) { OutBatch[row0 + 1u] = t10; OutBatch[p.out_dim + row0 + 1u] = t11; }
        }
        return;
    }
    float tot0[8], tot1[8];
    for (uint m = 0u; m < p.m_tokens; ++m) { tot0[m] = 0.0f; tot1[m] = 0.0f; }
    for (uint u = 0u; u < u_cnt; ++u) {
        uint eid = UniqEids[u], mask = UniqTokenMask[u], base8 = u * 8u;
        device const float* r0 = DownSlab + ulong(eid) * expert_elems + ulong(row0) * ulong(p.in_dim);
        device const float* r1 = has_r1 ? (r0 + p.in_dim) : r0;
        uint toks[8], x_offs[8], nt = 0u, tm = mask;
        while (tm != 0u) { uint m = ctz(tm); toks[nt] = m; x_offs[nt] = (m * p.top_k + uint(UniqSlotIdx[base8 + m])) * p.in_dim; nt += 1u; tm &= tm - 1u; }
        float p0[8], p1[8];
        q4d_f32_dot2_multi_nosum(MoeHiddenBatch, x_offs, nt, r0, r1, p.in_dim, tptg.x, p0, p1);
        for (uint t = 0u; t < nt; ++t) {
            uint m = toks[t]; float wm = UniqWeight[base8 + m];
            tot0[m] = fma(wm, p0[t], tot0[m]); tot1[m] = fma(wm, p1[t], tot1[m]);
        }
    }
    for (uint m = 0u; m < p.m_tokens; ++m) {
        float v0 = simd_sum(tot0[m]), v1 = has_r1 ? simd_sum(tot1[m]) : 0.0f;
        if (tptg.x == 0u) {
            OutBatch[m * p.out_dim + row0] = v0;
            if (has_r1) { OutBatch[m * p.out_dim + row0 + 1u] = v1; }
        }
    }
}

kernel void tv_q4m_moe_down_dedup_iq4_xs(
    device const float* MoeHiddenBatch [[buffer(0)]],
    device const uchar* DownSlab [[buffer(1)]],
    device const uint* UniqEids [[buffer(2)]],
    device const uint* UniqTokenMask [[buffer(3)]],
    device const uchar* UniqSlotIdx [[buffer(4)]],
    device const float* UniqWeight [[buffer(5)]],
    device const uint* UniqCount [[buffer(6)]],
    device float* OutBatch [[buffer(7)]],
    constant Q4mMoeDownDedupParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    threadgroup char tg_lut[16];
    if (tptg.y == 0u && tptg.x < 16u) { tg_lut[tptg.x] = Q4D_KVALUES_IQ4NL[tptg.x]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row0 = (tgid.x * 2u + tptg.y) * 2u;
    if (row0 >= p.out_dim) { return; }
    bool has_r1 = (row0 + 1u) < p.out_dim;
    uint u_cnt = UniqCount[0];
    ulong row_bytes = ulong(p.blocks_per_row) * 136ul;
    ulong expert_bytes = ulong(p.out_dim) * row_bytes;
    if (p.m_tokens == 2u) {
        float t00 = 0.0f, t01 = 0.0f, t10 = 0.0f, t11 = 0.0f;
        for (uint u = 0u; u < u_cnt; ++u) {
            uint eid = UniqEids[u], mask = UniqTokenMask[u], base8 = u * 8u;
            device const uchar* r0 = DownSlab + ulong(eid) * expert_bytes + ulong(row0) * row_bytes;
            device const uchar* r1 = has_r1 ? (r0 + row_bytes) : r0;
            if (mask == 3u) {
                float p00, p01, p10, p11;
                q4d_iq4_xs_dot2_pair_nosum(
                    MoeHiddenBatch + ulong(uint(UniqSlotIdx[base8])) * ulong(p.in_dim),
                    MoeHiddenBatch + ulong(p.top_k + uint(UniqSlotIdx[base8 + 1u])) * ulong(p.in_dim),
                    r0, r1, p.blocks_per_row, p.in_dim, tptg.x, tg_lut, p00, p01, p10, p11);
                float w0 = UniqWeight[base8], w1 = UniqWeight[base8 + 1u];
                t00 = fma(w0, p00, t00); t01 = fma(w1, p01, t01);
                t10 = fma(w0, p10, t10); t11 = fma(w1, p11, t11);
            } else {
                uint m0 = ctz(mask);
                float w0 = UniqWeight[base8 + m0];
                float2 part = q4d_iq4_xs_dot2_nosum(
                    MoeHiddenBatch + ulong(m0 * p.top_k + uint(UniqSlotIdx[base8 + m0])) * ulong(p.in_dim),
                    r0, r1, p.blocks_per_row, p.in_dim, tptg.x, tg_lut);
                if (m0 == 0u) { t00 = fma(w0, part.x, t00); t10 = fma(w0, part.y, t10); }
                else          { t01 = fma(w0, part.x, t01); t11 = fma(w0, part.y, t11); }
            }
        }
        t00 = simd_sum(t00); t01 = simd_sum(t01);
        if (has_r1) { t10 = simd_sum(t10); t11 = simd_sum(t11); }
        if (tptg.x == 0u) {
            OutBatch[row0] = t00; OutBatch[p.out_dim + row0] = t01;
            if (has_r1) { OutBatch[row0 + 1u] = t10; OutBatch[p.out_dim + row0 + 1u] = t11; }
        }
        return;
    }
    float tot0[8], tot1[8];
    for (uint m = 0u; m < p.m_tokens; ++m) { tot0[m] = 0.0f; tot1[m] = 0.0f; }
    for (uint u = 0u; u < u_cnt; ++u) {
        uint eid = UniqEids[u], mask = UniqTokenMask[u], base8 = u * 8u;
        device const uchar* r0 = DownSlab + ulong(eid) * expert_bytes + ulong(row0) * row_bytes;
        device const uchar* r1 = has_r1 ? (r0 + row_bytes) : r0;
        uint toks[8], x_offs[8], nt = 0u, tm = mask;
        while (tm != 0u) { uint m = ctz(tm); toks[nt] = m; x_offs[nt] = (m * p.top_k + uint(UniqSlotIdx[base8 + m])) * p.in_dim; nt += 1u; tm &= tm - 1u; }
        float p0[8], p1[8];
        q4d_iq4_xs_dot2_multi_nosum(MoeHiddenBatch, x_offs, nt, r0, r1, p.blocks_per_row, p.in_dim, tptg.x, tg_lut, p0, p1);
        for (uint t = 0u; t < nt; ++t) {
            uint m = toks[t]; float wm = UniqWeight[base8 + m];
            tot0[m] = fma(wm, p0[t], tot0[m]); tot1[m] = fma(wm, p1[t], tot1[m]);
        }
    }
    for (uint m = 0u; m < p.m_tokens; ++m) {
        float v0 = simd_sum(tot0[m]), v1 = has_r1 ? simd_sum(tot1[m]) : 0.0f;
        if (tptg.x == 0u) {
            OutBatch[m * p.out_dim + row0] = v0;
            if (has_r1) { OutBatch[m * p.out_dim + row0 + 1u] = v1; }
        }
    }
}

#define DEFINE_Q4D_DOWN_KQUANT(NAME, MULTI_FN, BLK_BYTES) \
kernel void NAME( \
    device const float* MoeHiddenBatch [[buffer(0)]], \
    device const uchar* DownSlab [[buffer(1)]], \
    device const uint* UniqEids [[buffer(2)]], \
    device const uint* UniqTokenMask [[buffer(3)]], \
    device const uchar* UniqSlotIdx [[buffer(4)]], \
    device const float* UniqWeight [[buffer(5)]], \
    device const uint* UniqCount [[buffer(6)]], \
    device float* OutBatch [[buffer(7)]], \
    constant Q4mMoeDownDedupParams& p [[buffer(8)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 tptg [[thread_position_in_threadgroup]]) \
{ \
    uint row0 = (tgid.x * 2u + tptg.y) * 2u; \
    if (row0 >= p.out_dim) { return; } \
    bool has_r1 = (row0 + 1u) < p.out_dim; \
    uint u_cnt = UniqCount[0]; \
    ulong row_bytes = ulong(p.blocks_per_row) * ulong(BLK_BYTES); \
    ulong expert_bytes = ulong(p.out_dim) * row_bytes; \
    if (p.m_tokens == 2u) { \
        float t00 = 0.0f, t01 = 0.0f, t10 = 0.0f, t11 = 0.0f; \
        for (uint u = 0u; u < u_cnt; ++u) { \
            uint eid = UniqEids[u], mask = UniqTokenMask[u], base8 = u * 8u; \
            device const uchar* r0 = DownSlab + ulong(eid) * expert_bytes + ulong(row0) * row_bytes; \
            device const uchar* r1 = has_r1 ? (r0 + row_bytes) : r0; \
            if (mask == 3u) { \
                uint x_offs[2] = { uint(UniqSlotIdx[base8]) * p.in_dim, (p.top_k + uint(UniqSlotIdx[base8 + 1u])) * p.in_dim }; \
                float p0[2], p1[2]; \
                MULTI_FN(MoeHiddenBatch, x_offs, 2u, r0, r1, p.blocks_per_row, p.in_dim, tptg.x, p0, p1); \
                float w0 = UniqWeight[base8], w1 = UniqWeight[base8 + 1u]; \
                t00 = fma(w0, p0[0], t00); t01 = fma(w1, p0[1], t01); \
                t10 = fma(w0, p1[0], t10); t11 = fma(w1, p1[1], t11); \
            } else { \
                uint m0 = ctz(mask); \
                uint x_offs[1] = { (m0 * p.top_k + uint(UniqSlotIdx[base8 + m0])) * p.in_dim }; \
                float p0[1], p1[1]; \
                MULTI_FN(MoeHiddenBatch, x_offs, 1u, r0, r1, p.blocks_per_row, p.in_dim, tptg.x, p0, p1); \
                float w0 = UniqWeight[base8 + m0]; \
                if (m0 == 0u) { t00 = fma(w0, p0[0], t00); t10 = fma(w0, p1[0], t10); } \
                else          { t01 = fma(w0, p0[0], t01); t11 = fma(w0, p1[0], t11); } \
            } \
        } \
        t00 = simd_sum(t00); t01 = simd_sum(t01); \
        if (has_r1) { t10 = simd_sum(t10); t11 = simd_sum(t11); } \
        if (tptg.x == 0u) { \
            OutBatch[row0] = t00; OutBatch[p.out_dim + row0] = t01; \
            if (has_r1) { OutBatch[row0 + 1u] = t10; OutBatch[p.out_dim + row0 + 1u] = t11; } \
        } \
        return; \
    } \
    float tot0[8], tot1[8]; \
    for (uint m = 0u; m < p.m_tokens; ++m) { tot0[m] = 0.0f; tot1[m] = 0.0f; } \
    for (uint u = 0u; u < u_cnt; ++u) { \
        uint eid = UniqEids[u], mask = UniqTokenMask[u], base8 = u * 8u; \
        device const uchar* r0 = DownSlab + ulong(eid) * expert_bytes + ulong(row0) * row_bytes; \
        device const uchar* r1 = has_r1 ? (r0 + row_bytes) : r0; \
        uint toks[8], x_offs[8], nt = 0u, tm = mask; \
        while (tm != 0u) { uint m = ctz(tm); toks[nt] = m; x_offs[nt] = (m * p.top_k + uint(UniqSlotIdx[base8 + m])) * p.in_dim; nt += 1u; tm &= tm - 1u; } \
        float p0[8], p1[8]; \
        MULTI_FN(MoeHiddenBatch, x_offs, nt, r0, r1, p.blocks_per_row, p.in_dim, tptg.x, p0, p1); \
        for (uint t = 0u; t < nt; ++t) { \
            uint m = toks[t]; float wm = UniqWeight[base8 + m]; \
            tot0[m] = fma(wm, p0[t], tot0[m]); tot1[m] = fma(wm, p1[t], tot1[m]); \
        } \
    } \
    for (uint m = 0u; m < p.m_tokens; ++m) { \
        float v0 = simd_sum(tot0[m]), v1 = has_r1 ? simd_sum(tot1[m]) : 0.0f; \
        if (tptg.x == 0u) { \
            OutBatch[m * p.out_dim + row0] = v0; \
            if (has_r1) { OutBatch[m * p.out_dim + row0 + 1u] = v1; } \
        } \
    } \
}

DEFINE_Q4D_DOWN_KQUANT(tv_q4m_moe_down_dedup_q4_k, q4d_q4_k_dot2_multi_nosum, 144u)
DEFINE_Q4D_DOWN_KQUANT(tv_q4m_moe_down_dedup_q5_k, q4d_q5_k_dot2_multi_nosum, 176u)
DEFINE_Q4D_DOWN_KQUANT(tv_q4m_moe_down_dedup_q6_k, q4d_q6_k_dot2_multi_nosum, 210u)
"#;
