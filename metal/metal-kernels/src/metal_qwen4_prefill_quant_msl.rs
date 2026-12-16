//! Quantized 8-token micro-batch MoE dot helpers, expert-grouped Gate+Up/Down kernels,
//! and deterministic weighted reduction MSL source for `MetalResidentQwen4Session` prefill.

#![allow(dead_code)]

/// Suffix MSL segment concatenated after `MSL_QWEN4_PREFILL16_BASE`.
pub(crate) const MSL_QWEN4_PREFILL16_QUANT: &str = r#"
// --- Pure-scalar-register 8-token micro-batch dot1/dot2 helpers (no spills) ---

struct Q4pX8 {
    device const float* p0; device const float* p1;
    device const float* p2; device const float* p3;
    device const float* p4; device const float* p5;
    device const float* p6; device const float* p7;
};

struct Q4pAcc8 {
    float v0, v1, v2, v3, v4, v5, v6, v7;
};

#define Q4P_ZERO8 { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f }

#define Q4P_FOR8(F) \
    F(0) \
    if (nt > 1u) { F(1) } \
    if (nt > 2u) { F(2) } \
    if (nt > 3u) { F(3) } \
    if (nt > 4u) { F(4) } \
    if (nt > 5u) { F(5) } \
    if (nt > 6u) { F(6) } \
    if (nt > 7u) { F(7) }

inline void q4p_f32_dot1_8tok_nosum(
    thread const Q4pX8& xs, uint nt, device const float* r0,
    uint in_dim, uint lane, thread Q4pAcc8& a0)
{
    a0 = Q4P_ZERO8;
    if ((in_dim & 3u) == 0u) {
        uint n4 = in_dim >> 2u;
        device const float4* w0 = reinterpret_cast<device const float4*>(r0);
        for (uint i = lane; i < n4; i += 32u) {
            float4 wv0 = w0[i];
            #define Q4P_S(K) { \
                float4 v = reinterpret_cast<device const float4*>(xs.p##K)[i]; \
                float4 q = wv0 * v; a0.v##K += (q.x + q.y) + (q.z + q.w); \
            }
            Q4P_FOR8(Q4P_S)
            #undef Q4P_S
        }
    } else {
        for (uint i = lane; i < in_dim; i += 32u) {
            float wv0 = r0[i];
            #define Q4P_S(K) { a0.v##K = fma(wv0, xs.p##K[i], a0.v##K); }
            Q4P_FOR8(Q4P_S)
            #undef Q4P_S
        }
    }
}

inline void q4p_f32_dot2_8tok_nosum(
    thread const Q4pX8& xs, uint nt, device const float* r0, device const float* r1,
    uint in_dim, uint lane, thread Q4pAcc8& a0, thread Q4pAcc8& a1)
{
    a0 = Q4P_ZERO8; a1 = Q4P_ZERO8;
    if ((in_dim & 3u) == 0u) {
        uint n4 = in_dim >> 2u;
        device const float4* w0 = reinterpret_cast<device const float4*>(r0);
        device const float4* w1 = reinterpret_cast<device const float4*>(r1);
        for (uint i = lane; i < n4; i += 32u) {
            float4 wv0 = w0[i], wv1 = w1[i];
            #define Q4P_S(K) { \
                float4 v = reinterpret_cast<device const float4*>(xs.p##K)[i]; \
                float4 q0 = wv0 * v, q1 = wv1 * v; \
                a0.v##K += (q0.x + q0.y) + (q0.z + q0.w); \
                a1.v##K += (q1.x + q1.y) + (q1.z + q1.w); \
            }
            Q4P_FOR8(Q4P_S)
            #undef Q4P_S
        }
    } else {
        for (uint i = lane; i < in_dim; i += 32u) {
            float wv0 = r0[i], wv1 = r1[i];
            #define Q4P_S(K) { float v = xs.p##K[i]; a0.v##K = fma(wv0, v, a0.v##K); a1.v##K = fma(wv1, v, a1.v##K); }
            Q4P_FOR8(Q4P_S)
            #undef Q4P_S
        }
    }
}

inline void q4p_iq4_xs_decode_u32(
    uint q4, threadgroup const char* lut, float dl, thread float4& wl, thread float4& wh)
{
    wl = dl * float4(
        float(lut[q4 & 0xFu]), float(lut[(q4 >> 8u) & 0xFu]),
        float(lut[(q4 >> 16u) & 0xFu]), float(lut[(q4 >> 24u) & 0xFu]));
    wh = dl * float4(
        float(lut[(q4 >> 4u) & 0xFu]), float(lut[(q4 >> 12u) & 0xFu]),
        float(lut[(q4 >> 20u) & 0xFu]), float(lut[q4 >> 28u]));
}

inline float q4p_iq4_xs_f4_dot(float4 wl, float4 wh, float4 xl, float4 xh) {
    float4 s = fma(wh, xh, wl * xl);
    return (s.x + s.y) + (s.z + s.w);
}

inline void q4p_iq4_xs_dot1_8tok_nosum(
    thread const Q4pX8& xs, uint nt, device const uchar* r0,
    uint blocks, uint in_dim, uint lane, threadgroup const char* lut, thread Q4pAcc8& a0)
{
    a0 = Q4P_ZERO8;
    if ((blocks & 7u) != 0u || (in_dim & 255u) != 0u) {
        uint hl = lane & 15u, sub_off = lane >> 4u;
        for (uint b = 0u; b < blocks; ++b) {
            device const uchar* blk0 = r0 + ulong(b) * 136ul;
            float d0 = float(*(device const half*)(blk0));
            uint sh0 = uint(*(device const ushort*)(blk0 + 2u)), k_base = b * 256u;
            for (uint pair = 0u; pair < 4u; ++pair) {
                uint ib = pair * 2u + sub_off;
                float dl0 = d0 * float(int(((uint(blk0[4u + pair]) >> (4u * sub_off)) & 0x0Fu) | (((sh0 >> (2u * ib)) & 0x03u) << 4u)) - 32);
                uchar q0 = blk0[8u + ib * 16u + hl];
                uint il = k_base + ib * 32u + hl, ih = il + 16u;
                float w0l = dl0 * float(lut[q0 & 0x0Fu]), w0h = dl0 * float(lut[q0 >> 4u]);
                if (il < in_dim) {
                    #define Q4P_S(K) { a0.v##K = fma(w0l, xs.p##K[il], a0.v##K); }
                    Q4P_FOR8(Q4P_S)
                    #undef Q4P_S
                }
                if (ih < in_dim) {
                    #define Q4P_S(K) { a0.v##K = fma(w0h, xs.p##K[ih], a0.v##K); }
                    Q4P_FOR8(Q4P_S)
                    #undef Q4P_S
                }
            }
        }
        return;
    }
    uint q_byte = (lane & 3u) << 2u;
    for (uint b = lane >> 2u; b < blocks; b += 8u) {
        device const uchar* blk0 = r0 + ulong(b) * 136ul;
        float d0 = float(*(device const half*)(blk0));
        uint sh0 = uint(*(device const ushort*)(blk0 + 2u)), sl0 = *(device const uint*)(blk0 + 4u);
        device const uchar* qs0 = blk0 + 8u + q_byte;
        uint k_base = b * 256u + q_byte;
        #pragma unroll
        for (uint ib = 0u; ib < 8u; ++ib) {
            uint x_idx = k_base + ib * 32u;
            float dl0 = d0 * float(int(((sl0 >> (4u * ib)) & 0x0Fu) | (((sh0 >> (2u * ib)) & 0x03u) << 4u)) - 32);
            float4 wl0, wh0;
            q4p_iq4_xs_decode_u32(*(device const uint*)(qs0 + ib * 16u), lut, dl0, wl0, wh0);
            #define Q4P_S(K) { \
                float4 xl = *(device const float4*)(xs.p##K + x_idx), xh = *(device const float4*)(xs.p##K + x_idx + 16u); \
                a0.v##K += q4p_iq4_xs_f4_dot(wl0, wh0, xl, xh); \
            }
            Q4P_FOR8(Q4P_S)
            #undef Q4P_S
        }
    }
}

inline void q4p_iq4_xs_dot2_8tok_nosum(
    thread const Q4pX8& xs, uint nt, device const uchar* r0, device const uchar* r1,
    uint blocks, uint in_dim, uint lane, threadgroup const char* lut,
    thread Q4pAcc8& a0, thread Q4pAcc8& a1)
{
    a0 = Q4P_ZERO8; a1 = Q4P_ZERO8;
    if ((blocks & 7u) != 0u || (in_dim & 255u) != 0u) {
        uint hl = lane & 15u, sub_off = lane >> 4u;
        for (uint b = 0u; b < blocks; ++b) {
            ulong boff = ulong(b) * 136ul;
            device const uchar* blk0 = r0 + boff;
            device const uchar* blk1 = r1 + boff;
            float d0 = float(*(device const half*)(blk0)), d1 = float(*(device const half*)(blk1));
            uint sh0 = uint(*(device const ushort*)(blk0 + 2u)), sh1 = uint(*(device const ushort*)(blk1 + 2u));
            uint k_base = b * 256u;
            for (uint pair = 0u; pair < 4u; ++pair) {
                uint ib = pair * 2u + sub_off;
                float dl0 = d0 * float(int(((uint(blk0[4u + pair]) >> (4u * sub_off)) & 0x0Fu) | (((sh0 >> (2u * ib)) & 0x03u) << 4u)) - 32);
                float dl1 = d1 * float(int(((uint(blk1[4u + pair]) >> (4u * sub_off)) & 0x0Fu) | (((sh1 >> (2u * ib)) & 0x03u) << 4u)) - 32);
                uchar q0 = blk0[8u + ib * 16u + hl], q1 = blk1[8u + ib * 16u + hl];
                uint il = k_base + ib * 32u + hl, ih = il + 16u;
                float w0l = dl0 * float(lut[q0 & 0x0Fu]), w1l = dl1 * float(lut[q1 & 0x0Fu]);
                float w0h = dl0 * float(lut[q0 >> 4u]),   w1h = dl1 * float(lut[q1 >> 4u]);
                if (il < in_dim) {
                    #define Q4P_S(K) { float v = xs.p##K[il]; a0.v##K = fma(w0l, v, a0.v##K); a1.v##K = fma(w1l, v, a1.v##K); }
                    Q4P_FOR8(Q4P_S)
                    #undef Q4P_S
                }
                if (ih < in_dim) {
                    #define Q4P_S(K) { float v = xs.p##K[ih]; a0.v##K = fma(w0h, v, a0.v##K); a1.v##K = fma(w1h, v, a1.v##K); }
                    Q4P_FOR8(Q4P_S)
                    #undef Q4P_S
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
        #pragma unroll
        for (uint ib = 0u; ib < 8u; ++ib) {
            uint x_idx = k_base + ib * 32u, sl_sh = 4u * ib, sh_sh = 2u * ib;
            float dl0 = d0 * float(int(((sl0 >> sl_sh) & 0x0Fu) | (((sh0 >> sh_sh) & 0x03u) << 4u)) - 32);
            float dl1 = d1 * float(int(((sl1 >> sl_sh) & 0x0Fu) | (((sh1 >> sh_sh) & 0x03u) << 4u)) - 32);
            float4 wl0, wh0, wl1, wh1;
            q4p_iq4_xs_decode_u32(*(device const uint*)(qs0 + ib * 16u), lut, dl0, wl0, wh0);
            q4p_iq4_xs_decode_u32(*(device const uint*)(qs1 + ib * 16u), lut, dl1, wl1, wh1);
            #define Q4P_S(K) { \
                float4 xl = *(device const float4*)(xs.p##K + x_idx), xh = *(device const float4*)(xs.p##K + x_idx + 16u); \
                a0.v##K += q4p_iq4_xs_f4_dot(wl0, wh0, xl, xh); \
                a1.v##K += q4p_iq4_xs_f4_dot(wl1, wh1, xl, xh); \
            }
            Q4P_FOR8(Q4P_S)
            #undef Q4P_S
        }
    }
}

inline void q4p_q4_k_dot1_8tok_nosum(
    thread const Q4pX8& xs, uint nt, device const uchar* r0,
    uint blocks, uint in_dim, uint lane, thread Q4pAcc8& a0)
{
    a0 = Q4P_ZERO8;
    if ((blocks & 1u) != 0u || (in_dim & 255u) != 0u) {
        for (uint b = 0u; b < blocks; ++b) {
            device const uchar* blk0 = r0 + ulong(b) * 144ul;
            float d0 = float(*(device const half*)(blk0)), dm0 = float(*(device const half*)(blk0 + 2u));
            uint sl0, sh0, ml0, mh0;
            q4p_unpack_k4_scales(blk0, sl0, sh0, ml0, mh0);
            uint k_base = b * 256u;
            #pragma unroll
            for (uint ch = 0u; ch < 4u; ++ch) {
                uint s = (ch & 1u) * 16u, sc0 = (ch < 2u) ? sl0 : sh0, mn0 = (ch < 2u) ? ml0 : mh0;
                uchar q0 = blk0[16u + ch * 32u + lane];
                float w0l = fma(d0 * float((sc0 >> s) & 0xFFu), float(q0 & 0x0Fu), -(dm0 * float((mn0 >> s) & 0xFFu)));
                float w0h = fma(d0 * float((sc0 >> (s + 8u)) & 0xFFu), float(q0 >> 4u), -(dm0 * float((mn0 >> (s + 8u)) & 0xFFu)));
                uint il = k_base + ch * 64u + lane, ih = il + 32u;
                if (il < in_dim) {
                    #define Q4P_S(K) { a0.v##K = fma(w0l, xs.p##K[il], a0.v##K); }
                    Q4P_FOR8(Q4P_S)
                    #undef Q4P_S
                }
                if (ih < in_dim) {
                    #define Q4P_S(K) { a0.v##K = fma(w0h, xs.p##K[ih], a0.v##K); }
                    Q4P_FOR8(Q4P_S)
                    #undef Q4P_S
                }
            }
        }
        return;
    }
    uint hl2 = (lane & 15u) << 1u;
    for (uint b = lane >> 4u; b < blocks; b += 2u) {
        device const uchar* blk0 = r0 + ulong(b) * 144ul;
        float d0 = float(*(device const half*)(blk0)), dm0 = float(*(device const half*)(blk0 + 2u));
        uint sl0, sh0, ml0, mh0;
        q4p_unpack_k4_scales(blk0, sl0, sh0, ml0, mh0);
        device const uchar* qs0 = blk0 + 16u + hl2;
        uint k_base = b * 256u + hl2;
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            uint il = k_base + ch * 64u, s = (ch & 1u) * 16u;
            uint sc0 = (ch < 2u) ? sl0 : sh0, mn0 = (ch < 2u) ? ml0 : mh0;
            ushort q0 = *(device const ushort*)(qs0 + ch * 32u);
            float ds0l = d0 * float((sc0 >> s) & 0xFFu), ds0h = d0 * float((sc0 >> (s + 8u)) & 0xFFu);
            float dm0l = -(dm0 * float((mn0 >> s) & 0xFFu)), dm0h = -(dm0 * float((mn0 >> (s + 8u)) & 0xFFu));
            float2 w0l = fma(ds0l, float2(float(q0 & 0x0Fu), float((q0 >> 8u) & 0x0Fu)), dm0l);
            float2 w0h = fma(ds0h, float2(float((q0 >> 4u) & 0x0Fu), float(q0 >> 12u)), dm0h);
            #define Q4P_S(K) { \
                float2 xl = *(device const float2*)(xs.p##K + il), xh = *(device const float2*)(xs.p##K + il + 32u); \
                a0.v##K = fma(w0l.x, xl.x, fma(w0l.y, xl.y, fma(w0h.x, xh.x, fma(w0h.y, xh.y, a0.v##K)))); \
            }
            Q4P_FOR8(Q4P_S)
            #undef Q4P_S
        }
    }
}

inline void q4p_q4_k_dot2_8tok_nosum(
    thread const Q4pX8& xs, uint nt, device const uchar* r0, device const uchar* r1,
    uint blocks, uint in_dim, uint lane, thread Q4pAcc8& a0, thread Q4pAcc8& a1)
{
    a0 = Q4P_ZERO8; a1 = Q4P_ZERO8;
    if ((blocks & 1u) != 0u || (in_dim & 255u) != 0u) {
        for (uint b = 0u; b < blocks; ++b) {
            ulong boff = ulong(b) * 144ul;
            device const uchar* blk0 = r0 + boff;
            device const uchar* blk1 = r1 + boff;
            float d0 = float(*(device const half*)(blk0)), dm0 = float(*(device const half*)(blk0 + 2u));
            float d1 = float(*(device const half*)(blk1)), dm1 = float(*(device const half*)(blk1 + 2u));
            uint sl0, sh0, ml0, mh0, sl1, sh1, ml1, mh1;
            q4p_unpack_k4_scales(blk0, sl0, sh0, ml0, mh0);
            q4p_unpack_k4_scales(blk1, sl1, sh1, ml1, mh1);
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
                if (il < in_dim) {
                    #define Q4P_S(K) { float v = xs.p##K[il]; a0.v##K = fma(w0l, v, a0.v##K); a1.v##K = fma(w1l, v, a1.v##K); }
                    Q4P_FOR8(Q4P_S)
                    #undef Q4P_S
                }
                if (ih < in_dim) {
                    #define Q4P_S(K) { float v = xs.p##K[ih]; a0.v##K = fma(w0h, v, a0.v##K); a1.v##K = fma(w1h, v, a1.v##K); }
                    Q4P_FOR8(Q4P_S)
                    #undef Q4P_S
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
        q4p_unpack_k4_scales(blk0, sl0, sh0, ml0, mh0);
        q4p_unpack_k4_scales(blk1, sl1, sh1, ml1, mh1);
        device const uchar* qs0 = blk0 + 16u + hl2;
        device const uchar* qs1 = blk1 + 16u + hl2;
        uint k_base = b * 256u + hl2;
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            uint il = k_base + ch * 64u, s = (ch & 1u) * 16u;
            uint sc0 = (ch < 2u) ? sl0 : sh0, mn0 = (ch < 2u) ? ml0 : mh0;
            uint sc1 = (ch < 2u) ? sl1 : sh1, mn1 = (ch < 2u) ? ml1 : mh1;
            ushort q0 = *(device const ushort*)(qs0 + ch * 32u);
            ushort q1 = *(device const ushort*)(qs1 + ch * 32u);
            float ds0l = d0 * float((sc0 >> s) & 0xFFu), ds0h = d0 * float((sc0 >> (s + 8u)) & 0xFFu);
            float dm0l = -(dm0 * float((mn0 >> s) & 0xFFu)), dm0h = -(dm0 * float((mn0 >> (s + 8u)) & 0xFFu));
            float ds1l = d1 * float((sc1 >> s) & 0xFFu), ds1h = d1 * float((sc1 >> (s + 8u)) & 0xFFu);
            float dm1l = -(dm1 * float((mn1 >> s) & 0xFFu)), dm1h = -(dm1 * float((mn1 >> (s + 8u)) & 0xFFu));
            float2 w0l = fma(ds0l, float2(float(q0 & 0x0Fu), float((q0 >> 8u) & 0x0Fu)), dm0l);
            float2 w0h = fma(ds0h, float2(float((q0 >> 4u) & 0x0Fu), float(q0 >> 12u)), dm0h);
            float2 w1l = fma(ds1l, float2(float(q1 & 0x0Fu), float((q1 >> 8u) & 0x0Fu)), dm1l);
            float2 w1h = fma(ds1h, float2(float((q1 >> 4u) & 0x0Fu), float(q1 >> 12u)), dm1h);
            #define Q4P_S(K) { \
                float2 xl = *(device const float2*)(xs.p##K + il), xh = *(device const float2*)(xs.p##K + il + 32u); \
                a0.v##K = fma(w0l.x, xl.x, fma(w0l.y, xl.y, fma(w0h.x, xh.x, fma(w0h.y, xh.y, a0.v##K)))); \
                a1.v##K = fma(w1l.x, xl.x, fma(w1l.y, xl.y, fma(w1h.x, xh.x, fma(w1h.y, xh.y, a1.v##K)))); \
            }
            Q4P_FOR8(Q4P_S)
            #undef Q4P_S
        }
    }
}

inline void q4p_q5_k_dot1_8tok_nosum(
    thread const Q4pX8& xs, uint nt, device const uchar* r0,
    uint blocks, uint in_dim, uint lane, thread Q4pAcc8& a0)
{
    a0 = Q4P_ZERO8;
    if ((blocks & 1u) != 0u || (in_dim & 255u) != 0u) {
        for (uint b = 0u; b < blocks; ++b) {
            device const uchar* blk0 = r0 + ulong(b) * 176ul;
            float d0 = float(*(device const half*)(blk0)), dm0 = float(*(device const half*)(blk0 + 2u));
            uint sl0, sh0, ml0, mh0;
            q4p_unpack_k4_scales(blk0, sl0, sh0, ml0, mh0);
            uchar qh0 = blk0[16u + lane];
            uint k_base = b * 256u;
            #pragma unroll
            for (uint ch = 0u; ch < 4u; ++ch) {
                uint s = (ch & 1u) * 16u, u1 = 1u << (ch * 2u), u2 = u1 << 1u;
                uint sc0 = (ch < 2u) ? sl0 : sh0, mn0 = (ch < 2u) ? ml0 : mh0;
                uchar q0 = blk0[48u + ch * 32u + lane];
                float q0l = float((q0 & 0x0Fu) + (((qh0 & u1) != 0u) ? 16u : 0u));
                float q0h = float((q0 >> 4u)   + (((qh0 & u2) != 0u) ? 16u : 0u));
                float w0l = fma(d0 * float((sc0 >> s) & 0xFFu), q0l, -(dm0 * float((mn0 >> s) & 0xFFu)));
                float w0h = fma(d0 * float((sc0 >> (s + 8u)) & 0xFFu), q0h, -(dm0 * float((mn0 >> (s + 8u)) & 0xFFu)));
                uint il = k_base + ch * 64u + lane, ih = il + 32u;
                if (il < in_dim) {
                    #define Q4P_S(K) { a0.v##K = fma(w0l, xs.p##K[il], a0.v##K); }
                    Q4P_FOR8(Q4P_S)
                    #undef Q4P_S
                }
                if (ih < in_dim) {
                    #define Q4P_S(K) { a0.v##K = fma(w0h, xs.p##K[ih], a0.v##K); }
                    Q4P_FOR8(Q4P_S)
                    #undef Q4P_S
                }
            }
        }
        return;
    }
    uint hl2 = (lane & 15u) << 1u;
    for (uint b = lane >> 4u; b < blocks; b += 2u) {
        device const uchar* blk0 = r0 + ulong(b) * 176ul;
        float d0 = float(*(device const half*)(blk0)), dm0 = float(*(device const half*)(blk0 + 2u));
        uint sl0, sh0, ml0, mh0;
        q4p_unpack_k4_scales(blk0, sl0, sh0, ml0, mh0);
        uint qh0 = uint(*(device const ushort*)(blk0 + 16u + hl2));
        device const uchar* qs0 = blk0 + 48u + hl2;
        uint k_base = b * 256u + hl2;
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            uint il = k_base + ch * 64u, s = (ch & 1u) * 16u, qhs = ch * 2u;
            uint sc0 = (ch < 2u) ? sl0 : sh0, mn0 = (ch < 2u) ? ml0 : mh0;
            ushort q0 = *(device const ushort*)(qs0 + ch * 32u);
            float ds0l = d0 * float((sc0 >> s) & 0xFFu), ds0h = d0 * float((sc0 >> (s + 8u)) & 0xFFu);
            float dm0l = -(dm0 * float((mn0 >> s) & 0xFFu)), dm0h = -(dm0 * float((mn0 >> (s + 8u)) & 0xFFu));
            float2 q0l = float2(float((q0 & 0x0Fu) | (((qh0 >> qhs) & 1u) << 4u)), float(((q0 >> 8u) & 0x0Fu) | (((qh0 >> (qhs + 8u)) & 1u) << 4u)));
            float2 q0h = float2(float(((q0 >> 4u) & 0x0Fu) | (((qh0 >> (qhs + 1u)) & 1u) << 4u)), float((q0 >> 12u) | (((qh0 >> (qhs + 9u)) & 1u) << 4u)));
            float2 w0l = fma(ds0l, q0l, dm0l), w0h = fma(ds0h, q0h, dm0h);
            #define Q4P_S(K) { \
                float2 xl = *(device const float2*)(xs.p##K + il), xh = *(device const float2*)(xs.p##K + il + 32u); \
                a0.v##K = fma(w0l.x, xl.x, fma(w0l.y, xl.y, fma(w0h.x, xh.x, fma(w0h.y, xh.y, a0.v##K)))); \
            }
            Q4P_FOR8(Q4P_S)
            #undef Q4P_S
        }
    }
}

inline void q4p_q5_k_dot2_8tok_nosum(
    thread const Q4pX8& xs, uint nt, device const uchar* r0, device const uchar* r1,
    uint blocks, uint in_dim, uint lane, thread Q4pAcc8& a0, thread Q4pAcc8& a1)
{
    a0 = Q4P_ZERO8; a1 = Q4P_ZERO8;
    if ((blocks & 1u) != 0u || (in_dim & 255u) != 0u) {
        for (uint b = 0u; b < blocks; ++b) {
            ulong boff = ulong(b) * 176ul;
            device const uchar* blk0 = r0 + boff;
            device const uchar* blk1 = r1 + boff;
            float d0 = float(*(device const half*)(blk0)), dm0 = float(*(device const half*)(blk0 + 2u));
            float d1 = float(*(device const half*)(blk1)), dm1 = float(*(device const half*)(blk1 + 2u));
            uint sl0, sh0, ml0, mh0, sl1, sh1, ml1, mh1;
            q4p_unpack_k4_scales(blk0, sl0, sh0, ml0, mh0);
            q4p_unpack_k4_scales(blk1, sl1, sh1, ml1, mh1);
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
                if (il < in_dim) {
                    #define Q4P_S(K) { float v = xs.p##K[il]; a0.v##K = fma(w0l, v, a0.v##K); a1.v##K = fma(w1l, v, a1.v##K); }
                    Q4P_FOR8(Q4P_S)
                    #undef Q4P_S
                }
                if (ih < in_dim) {
                    #define Q4P_S(K) { float v = xs.p##K[ih]; a0.v##K = fma(w0h, v, a0.v##K); a1.v##K = fma(w1h, v, a1.v##K); }
                    Q4P_FOR8(Q4P_S)
                    #undef Q4P_S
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
        q4p_unpack_k4_scales(blk0, sl0, sh0, ml0, mh0);
        q4p_unpack_k4_scales(blk1, sl1, sh1, ml1, mh1);
        uint qh0 = uint(*(device const ushort*)(blk0 + 16u + hl2));
        uint qh1 = uint(*(device const ushort*)(blk1 + 16u + hl2));
        device const uchar* qs0 = blk0 + 48u + hl2;
        device const uchar* qs1 = blk1 + 48u + hl2;
        uint k_base = b * 256u + hl2;
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            uint il = k_base + ch * 64u, s = (ch & 1u) * 16u, qhs = ch * 2u;
            uint sc0 = (ch < 2u) ? sl0 : sh0, mn0 = (ch < 2u) ? ml0 : mh0;
            uint sc1 = (ch < 2u) ? sl1 : sh1, mn1 = (ch < 2u) ? ml1 : mh1;
            ushort q0 = *(device const ushort*)(qs0 + ch * 32u);
            ushort q1 = *(device const ushort*)(qs1 + ch * 32u);
            float ds0l = d0 * float((sc0 >> s) & 0xFFu), ds0h = d0 * float((sc0 >> (s + 8u)) & 0xFFu);
            float dm0l = -(dm0 * float((mn0 >> s) & 0xFFu)), dm0h = -(dm0 * float((mn0 >> (s + 8u)) & 0xFFu));
            float ds1l = d1 * float((sc1 >> s) & 0xFFu), ds1h = d1 * float((sc1 >> (s + 8u)) & 0xFFu);
            float dm1l = -(dm1 * float((mn1 >> s) & 0xFFu)), dm1h = -(dm1 * float((mn1 >> (s + 8u)) & 0xFFu));
            float2 q0l = float2(float((q0 & 0x0Fu) | (((qh0 >> qhs) & 1u) << 4u)), float(((q0 >> 8u) & 0x0Fu) | (((qh0 >> (qhs + 8u)) & 1u) << 4u)));
            float2 q0h = float2(float(((q0 >> 4u) & 0x0Fu) | (((qh0 >> (qhs + 1u)) & 1u) << 4u)), float((q0 >> 12u) | (((qh0 >> (qhs + 9u)) & 1u) << 4u)));
            float2 q1l = float2(float((q1 & 0x0Fu) | (((qh1 >> qhs) & 1u) << 4u)), float(((q1 >> 8u) & 0x0Fu) | (((qh1 >> (qhs + 8u)) & 1u) << 4u)));
            float2 q1h = float2(float(((q1 >> 4u) & 0x0Fu) | (((qh1 >> (qhs + 1u)) & 1u) << 4u)), float((q1 >> 12u) | (((qh1 >> (qhs + 9u)) & 1u) << 4u)));
            float2 w0l = fma(ds0l, q0l, dm0l), w0h = fma(ds0h, q0h, dm0h);
            float2 w1l = fma(ds1l, q1l, dm1l), w1h = fma(ds1h, q1h, dm1h);
            #define Q4P_S(K) { \
                float2 xl = *(device const float2*)(xs.p##K + il), xh = *(device const float2*)(xs.p##K + il + 32u); \
                a0.v##K = fma(w0l.x, xl.x, fma(w0l.y, xl.y, fma(w0h.x, xh.x, fma(w0h.y, xh.y, a0.v##K)))); \
                a1.v##K = fma(w1l.x, xl.x, fma(w1l.y, xl.y, fma(w1h.x, xh.x, fma(w1h.y, xh.y, a1.v##K)))); \
            }
            Q4P_FOR8(Q4P_S)
            #undef Q4P_S
        }
    }
}

inline void q4p_q6_k_decode_half(
    device const uchar* blk, uint half_idx, uint hl2, uint is, float d,
    thread float4& w_even, thread float4& w_odd)
{
    device const uchar* ql = blk + half_idx * 64u + hl2;
    ushort qll = *(device const ushort*)(ql);
    ushort qlh = *(device const ushort*)(ql + 32u);
    ushort qhb = *(device const ushort*)(blk + 128u + half_idx * 32u + hl2);
    device const uchar* sc = blk + 192u + half_idx * 8u + is;
    float s0 = d * float(as_type<char>(sc[0u])), s2 = d * float(as_type<char>(sc[2u]));
    float s4 = d * float(as_type<char>(sc[4u])), s6 = d * float(as_type<char>(sc[6u]));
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

inline void q4p_q6_k_dot1_8tok_nosum(
    thread const Q4pX8& xs, uint nt, device const uchar* r0,
    uint blocks, uint in_dim, uint lane, thread Q4pAcc8& a0)
{
    a0 = Q4P_ZERO8;
    if ((blocks & 1u) != 0u || (in_dim & 255u) != 0u) {
        uint is = lane >> 4u;
        for (uint b = 0u; b < blocks; ++b) {
            device const uchar* blk0 = r0 + ulong(b) * 210ul;
            float d0 = float(*(device const half*)(blk0 + 208u));
            uint k_base = b * 256u;
            for (uint h = 0u; h < 2u; ++h) {
                uint h_base = k_base + h * 128u, i0 = h_base + lane;
                uchar ql0a = blk0[h * 64u + lane], ql0b = blk0[h * 64u + lane + 32u], qh0 = blk0[128u + h * 32u + lane];
                device const uchar* sc0 = blk0 + 192u + h * 8u + is;
                float4 w0 = d0 * float4(
                    float(as_type<char>(sc0[0u])) * float(int((ql0a & 0x0Fu) | (((qh0 >> 0u) & 3u) << 4u)) - 32),
                    float(as_type<char>(sc0[2u])) * float(int((ql0b & 0x0Fu) | (((qh0 >> 2u) & 3u) << 4u)) - 32),
                    float(as_type<char>(sc0[4u])) * float(int((ql0a >> 4u)   | (((qh0 >> 4u) & 3u) << 4u)) - 32),
                    float(as_type<char>(sc0[6u])) * float(int((ql0b >> 4u)   | (((qh0 >> 6u) & 3u) << 4u)) - 32));
                #define Q4P_S(K) { \
                    float4 xv = float4( \
                        (i0 < in_dim) ? xs.p##K[i0] : 0.0f, (i0 + 32u < in_dim) ? xs.p##K[i0 + 32u] : 0.0f, \
                        (i0 + 64u < in_dim) ? xs.p##K[i0 + 64u] : 0.0f, (i0 + 96u < in_dim) ? xs.p##K[i0 + 96u] : 0.0f); \
                    a0.v##K += dot(w0, xv); \
                }
                Q4P_FOR8(Q4P_S)
                #undef Q4P_S
            }
        }
        return;
    }
    uint hl = lane & 15u, hl2 = hl << 1u, is = hl >> 3u;
    for (uint b = lane >> 4u; b < blocks; b += 2u) {
        device const uchar* blk0 = r0 + ulong(b) * 210ul;
        float d0 = float(*(device const half*)(blk0 + 208u));
        uint k_base = b * 256u + hl2;
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            uint i0 = k_base + h * 128u;
            float4 w0e, w0o;
            q4p_q6_k_decode_half(blk0, h, hl2, is, d0, w0e, w0o);
            #define Q4P_S(K) { \
                device const float* xt = xs.p##K + i0; \
                float2 x0 = *(device const float2*)(xt), x1 = *(device const float2*)(xt + 32u); \
                float2 x2 = *(device const float2*)(xt + 64u), x3 = *(device const float2*)(xt + 96u); \
                float4 p0 = fma(w0o, float4(x0.y, x1.y, x2.y, x3.y), w0e * float4(x0.x, x1.x, x2.x, x3.x)); \
                a0.v##K += (p0.x + p0.y) + (p0.z + p0.w); \
            }
            Q4P_FOR8(Q4P_S)
            #undef Q4P_S
        }
    }
}

inline void q4p_q6_k_dot2_8tok_nosum(
    thread const Q4pX8& xs, uint nt, device const uchar* r0, device const uchar* r1,
    uint blocks, uint in_dim, uint lane, thread Q4pAcc8& a0, thread Q4pAcc8& a1)
{
    a0 = Q4P_ZERO8; a1 = Q4P_ZERO8;
    if ((blocks & 1u) != 0u || (in_dim & 255u) != 0u) {
        uint is = lane >> 4u;
        for (uint b = 0u; b < blocks; ++b) {
            ulong boff = ulong(b) * 210ul;
            device const uchar* blk0 = r0 + boff;
            device const uchar* blk1 = r1 + boff;
            float d0 = float(*(device const half*)(blk0 + 208u)), d1 = float(*(device const half*)(blk1 + 208u));
            uint k_base = b * 256u;
            for (uint h = 0u; h < 2u; ++h) {
                uint h_base = k_base + h * 128u, i0 = h_base + lane;
                uchar ql0a = blk0[h * 64u + lane], ql0b = blk0[h * 64u + lane + 32u], qh0 = blk0[128u + h * 32u + lane];
                uchar ql1a = blk1[h * 64u + lane], ql1b = blk1[h * 64u + lane + 32u], qh1 = blk1[128u + h * 32u + lane];
                device const uchar* sc0 = blk0 + 192u + h * 8u + is;
                device const uchar* sc1 = blk1 + 192u + h * 8u + is;
                float4 w0 = d0 * float4(
                    float(as_type<char>(sc0[0u])) * float(int((ql0a & 0x0Fu) | (((qh0 >> 0u) & 3u) << 4u)) - 32),
                    float(as_type<char>(sc0[2u])) * float(int((ql0b & 0x0Fu) | (((qh0 >> 2u) & 3u) << 4u)) - 32),
                    float(as_type<char>(sc0[4u])) * float(int((ql0a >> 4u)   | (((qh0 >> 4u) & 3u) << 4u)) - 32),
                    float(as_type<char>(sc0[6u])) * float(int((ql0b >> 4u)   | (((qh0 >> 6u) & 3u) << 4u)) - 32));
                float4 w1 = d1 * float4(
                    float(as_type<char>(sc1[0u])) * float(int((ql1a & 0x0Fu) | (((qh1 >> 0u) & 3u) << 4u)) - 32),
                    float(as_type<char>(sc1[2u])) * float(int((ql1b & 0x0Fu) | (((qh1 >> 2u) & 3u) << 4u)) - 32),
                    float(as_type<char>(sc1[4u])) * float(int((ql1a >> 4u)   | (((qh1 >> 4u) & 3u) << 4u)) - 32),
                    float(as_type<char>(sc1[6u])) * float(int((ql1b >> 4u)   | (((qh1 >> 6u) & 3u) << 4u)) - 32));
                #define Q4P_S(K) { \
                    float4 xv = float4( \
                        (i0 < in_dim) ? xs.p##K[i0] : 0.0f, (i0 + 32u < in_dim) ? xs.p##K[i0 + 32u] : 0.0f, \
                        (i0 + 64u < in_dim) ? xs.p##K[i0 + 64u] : 0.0f, (i0 + 96u < in_dim) ? xs.p##K[i0 + 96u] : 0.0f); \
                    a0.v##K += dot(w0, xv); a1.v##K += dot(w1, xv); \
                }
                Q4P_FOR8(Q4P_S)
                #undef Q4P_S
            }
        }
        return;
    }
    uint hl = lane & 15u, hl2 = hl << 1u, is = hl >> 3u;
    for (uint b = lane >> 4u; b < blocks; b += 2u) {
        ulong boff = ulong(b) * 210ul;
        device const uchar* blk0 = r0 + boff;
        device const uchar* blk1 = r1 + boff;
        float d0 = float(*(device const half*)(blk0 + 208u)), d1 = float(*(device const half*)(blk1 + 208u));
        uint k_base = b * 256u + hl2;
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            uint i0 = k_base + h * 128u;
            float4 w0e, w0o, w1e, w1o;
            q4p_q6_k_decode_half(blk0, h, hl2, is, d0, w0e, w0o);
            q4p_q6_k_decode_half(blk1, h, hl2, is, d1, w1e, w1o);
            #define Q4P_S(K) { \
                device const float* xt = xs.p##K + i0; \
                float2 x0 = *(device const float2*)(xt), x1 = *(device const float2*)(xt + 32u); \
                float2 x2 = *(device const float2*)(xt + 64u), x3 = *(device const float2*)(xt + 96u); \
                float4 xe = float4(x0.x, x1.x, x2.x, x3.x), xo = float4(x0.y, x1.y, x2.y, x3.y); \
                float4 p0 = fma(w0o, xo, w0e * xe), p1 = fma(w1o, xo, w1e * xe); \
                a0.v##K += (p0.x + p0.y) + (p0.z + p0.w); \
                a1.v##K += (p1.x + p1.y) + (p1.z + p1.w); \
            }
            Q4P_FOR8(Q4P_S)
            #undef Q4P_S
        }
    }
}

// --- Expert-Grouped MoE gate_up_swiglu kernels: grid=(ceil(ffn/2), num_experts), tg=(32, 2) ---
// Each SIMD-group processes 1 row x 8 tokens per micro-batch (reads gate & up weights ONCE per 8 tokens).

#define Q4P_GU_RED(K) { g.v##K = simd_sum(g.v##K); u.v##K = simd_sum(u.v##K); }
#define Q4P_GU_ST(K)  { MoeHidden[ulong(tk##K * p.top_k + sl##K) * ulong(p.ffn_dim) + ulong(row)] = q4p_silu(g.v##K) * u.v##K; }

#define DEFINE_Q4P_MOE_GATE_UP_GROUPED(NAME, WTYPE, SETUP_LUT, ROW_OFF_EXPR, DOT_CALL) \
kernel void NAME( \
    device const float* Cur [[buffer(0)]], \
    device const WTYPE* GateSlab [[buffer(1)]], \
    device const WTYPE* UpSlab [[buffer(2)]], \
    device const uint* ExpCounts [[buffer(3)]], \
    device const uint* ExpOffsets [[buffer(4)]], \
    device const uint* AssignTok [[buffer(5)]], \
    device const uint* AssignSlot [[buffer(6)]], \
    device float* MoeHidden [[buffer(7)]], \
    constant Q4pMoeGateUpGroupParams& p [[buffer(8)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 tptg [[thread_position_in_threadgroup]]) \
{ \
    uint eid = tgid.y, cnt = ExpCounts[eid]; \
    if (cnt == 0u) { return; } \
    SETUP_LUT \
    uint row = tgid.x * 2u + tptg.y; \
    if (row >= p.ffn_dim) { return; } \
    uint start = ExpOffsets[eid]; \
    ulong row_off = ROW_OFF_EXPR; \
    device const WTYPE* gp = GateSlab + row_off; \
    device const WTYPE* up = UpSlab + row_off; \
    for (uint t0 = 0u; t0 < cnt; t0 += 8u) { \
        uint nt = min(8u, cnt - t0); \
        uint tk0 = AssignTok[start + t0], sl0 = AssignSlot[start + t0]; \
        uint tk1 = (nt > 1u) ? AssignTok[start + t0 + 1u] : tk0, sl1 = (nt > 1u) ? AssignSlot[start + t0 + 1u] : sl0; \
        uint tk2 = (nt > 2u) ? AssignTok[start + t0 + 2u] : tk0, sl2 = (nt > 2u) ? AssignSlot[start + t0 + 2u] : sl0; \
        uint tk3 = (nt > 3u) ? AssignTok[start + t0 + 3u] : tk0, sl3 = (nt > 3u) ? AssignSlot[start + t0 + 3u] : sl0; \
        uint tk4 = (nt > 4u) ? AssignTok[start + t0 + 4u] : tk0, sl4 = (nt > 4u) ? AssignSlot[start + t0 + 4u] : sl0; \
        uint tk5 = (nt > 5u) ? AssignTok[start + t0 + 5u] : tk0, sl5 = (nt > 5u) ? AssignSlot[start + t0 + 5u] : sl0; \
        uint tk6 = (nt > 6u) ? AssignTok[start + t0 + 6u] : tk0, sl6 = (nt > 6u) ? AssignSlot[start + t0 + 6u] : sl0; \
        uint tk7 = (nt > 7u) ? AssignTok[start + t0 + 7u] : tk0, sl7 = (nt > 7u) ? AssignSlot[start + t0 + 7u] : sl0; \
        Q4pX8 xs = { \
            Cur + ulong(tk0) * ulong(p.in_dim), Cur + ulong(tk1) * ulong(p.in_dim), \
            Cur + ulong(tk2) * ulong(p.in_dim), Cur + ulong(tk3) * ulong(p.in_dim), \
            Cur + ulong(tk4) * ulong(p.in_dim), Cur + ulong(tk5) * ulong(p.in_dim), \
            Cur + ulong(tk6) * ulong(p.in_dim), Cur + ulong(tk7) * ulong(p.in_dim) \
        }; \
        Q4pAcc8 g, u; \
        DOT_CALL; \
        Q4P_FOR8(Q4P_GU_RED) \
        if (tptg.x == 0u) { Q4P_FOR8(Q4P_GU_ST) } \
    } \
}

#define Q4P_NO_LUT
#define Q4P_IQ4_LUT \
    threadgroup char tg_lut[16]; \
    if (tptg.y == 0u && tptg.x < 16u) { tg_lut[tptg.x] = Q4P_KVALUES_IQ4NL[tptg.x]; } \
    threadgroup_barrier(mem_flags::mem_threadgroup);

DEFINE_Q4P_MOE_GATE_UP_GROUPED(tv_q4p_moe_gate_up_grouped_q4_k, uchar, Q4P_NO_LUT,
    (ulong(eid) * ulong(p.ffn_dim) + ulong(row)) * ulong(p.blocks_per_row) * 144ul,
    q4p_q4_k_dot2_8tok_nosum(xs, nt, gp, up, p.blocks_per_row, p.in_dim, tptg.x, g, u))
DEFINE_Q4P_MOE_GATE_UP_GROUPED(tv_q4p_moe_gate_up_grouped_q5_k, uchar, Q4P_NO_LUT,
    (ulong(eid) * ulong(p.ffn_dim) + ulong(row)) * ulong(p.blocks_per_row) * 176ul,
    q4p_q5_k_dot2_8tok_nosum(xs, nt, gp, up, p.blocks_per_row, p.in_dim, tptg.x, g, u))
DEFINE_Q4P_MOE_GATE_UP_GROUPED(tv_q4p_moe_gate_up_grouped_q6_k, uchar, Q4P_NO_LUT,
    (ulong(eid) * ulong(p.ffn_dim) + ulong(row)) * ulong(p.blocks_per_row) * 210ul,
    q4p_q6_k_dot2_8tok_nosum(xs, nt, gp, up, p.blocks_per_row, p.in_dim, tptg.x, g, u))
DEFINE_Q4P_MOE_GATE_UP_GROUPED(tv_q4p_moe_gate_up_grouped_iq4_xs, uchar, Q4P_IQ4_LUT,
    (ulong(eid) * ulong(p.ffn_dim) + ulong(row)) * ulong(p.blocks_per_row) * 136ul,
    q4p_iq4_xs_dot2_8tok_nosum(xs, nt, gp, up, p.blocks_per_row, p.in_dim, tptg.x, tg_lut, g, u))
DEFINE_Q4P_MOE_GATE_UP_GROUPED(tv_q4p_moe_gate_up_grouped_f32, float, Q4P_NO_LUT,
    (ulong(eid) * ulong(p.ffn_dim) + ulong(row)) * ulong(p.in_dim),
    q4p_f32_dot2_8tok_nosum(xs, nt, gp, up, p.in_dim, tptg.x, g, u))

// --- Expert-Grouped MoE down kernels: grid=(ceil(hidden/2), num_experts), tg=(32, 2) ---
// Each SIMD-group processes 1 row x 8 tokens per micro-batch (8 scalar regs, reads down weights ONCE per 8 tokens).

#define Q4P_DN_RED(K) { a.v##K = simd_sum(a.v##K); }
#define Q4P_DN_ST(K)  { MoeSlotOut[ulong(idx##K) * ulong(p.out_dim) + ulong(row)] = a.v##K; }

#define DEFINE_Q4P_MOE_DOWN_GROUPED(NAME, WTYPE, SETUP_LUT, ROW_STRIDE_EXPR, DOT_CALL) \
kernel void NAME( \
    device const float* MoeHidden [[buffer(0)]], \
    device const WTYPE* DownSlab [[buffer(1)]], \
    device const uint* ExpCounts [[buffer(2)]], \
    device const uint* ExpOffsets [[buffer(3)]], \
    device const uint* AssignTok [[buffer(4)]], \
    device const uint* AssignSlot [[buffer(5)]], \
    device float* MoeSlotOut [[buffer(6)]], \
    constant Q4pMoeDownGroupParams& p [[buffer(7)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 tptg [[thread_position_in_threadgroup]]) \
{ \
    uint eid = tgid.y, cnt = ExpCounts[eid]; \
    if (cnt == 0u) { return; } \
    SETUP_LUT \
    uint row = tgid.x * 2u + tptg.y; \
    if (row >= p.out_dim) { return; } \
    uint start = ExpOffsets[eid]; \
    ulong row_stride = ROW_STRIDE_EXPR; \
    device const WTYPE* r0 = DownSlab + (ulong(eid) * ulong(p.out_dim) + ulong(row)) * row_stride; \
    for (uint t0 = 0u; t0 < cnt; t0 += 8u) { \
        uint nt = min(8u, cnt - t0); \
        uint idx0 = AssignTok[start + t0] * p.top_k + AssignSlot[start + t0]; \
        uint idx1 = (nt > 1u) ? (AssignTok[start + t0 + 1u] * p.top_k + AssignSlot[start + t0 + 1u]) : idx0; \
        uint idx2 = (nt > 2u) ? (AssignTok[start + t0 + 2u] * p.top_k + AssignSlot[start + t0 + 2u]) : idx0; \
        uint idx3 = (nt > 3u) ? (AssignTok[start + t0 + 3u] * p.top_k + AssignSlot[start + t0 + 3u]) : idx0; \
        uint idx4 = (nt > 4u) ? (AssignTok[start + t0 + 4u] * p.top_k + AssignSlot[start + t0 + 4u]) : idx0; \
        uint idx5 = (nt > 5u) ? (AssignTok[start + t0 + 5u] * p.top_k + AssignSlot[start + t0 + 5u]) : idx0; \
        uint idx6 = (nt > 6u) ? (AssignTok[start + t0 + 6u] * p.top_k + AssignSlot[start + t0 + 6u]) : idx0; \
        uint idx7 = (nt > 7u) ? (AssignTok[start + t0 + 7u] * p.top_k + AssignSlot[start + t0 + 7u]) : idx0; \
        Q4pX8 xs = { \
            MoeHidden + ulong(idx0) * ulong(p.in_dim), MoeHidden + ulong(idx1) * ulong(p.in_dim), \
            MoeHidden + ulong(idx2) * ulong(p.in_dim), MoeHidden + ulong(idx3) * ulong(p.in_dim), \
            MoeHidden + ulong(idx4) * ulong(p.in_dim), MoeHidden + ulong(idx5) * ulong(p.in_dim), \
            MoeHidden + ulong(idx6) * ulong(p.in_dim), MoeHidden + ulong(idx7) * ulong(p.in_dim) \
        }; \
        Q4pAcc8 a; \
        DOT_CALL; \
        Q4P_FOR8(Q4P_DN_RED) \
        if (tptg.x == 0u) { Q4P_FOR8(Q4P_DN_ST) } \
    } \
}

DEFINE_Q4P_MOE_DOWN_GROUPED(tv_q4p_moe_down_grouped_q4_k, uchar, Q4P_NO_LUT,
    ulong(p.blocks_per_row) * 144ul,
    q4p_q4_k_dot1_8tok_nosum(xs, nt, r0, p.blocks_per_row, p.in_dim, tptg.x, a))
DEFINE_Q4P_MOE_DOWN_GROUPED(tv_q4p_moe_down_grouped_q5_k, uchar, Q4P_NO_LUT,
    ulong(p.blocks_per_row) * 176ul,
    q4p_q5_k_dot1_8tok_nosum(xs, nt, r0, p.blocks_per_row, p.in_dim, tptg.x, a))
DEFINE_Q4P_MOE_DOWN_GROUPED(tv_q4p_moe_down_grouped_q6_k, uchar, Q4P_NO_LUT,
    ulong(p.blocks_per_row) * 210ul,
    q4p_q6_k_dot1_8tok_nosum(xs, nt, r0, p.blocks_per_row, p.in_dim, tptg.x, a))
DEFINE_Q4P_MOE_DOWN_GROUPED(tv_q4p_moe_down_grouped_iq4_xs, uchar, Q4P_IQ4_LUT,
    ulong(p.blocks_per_row) * 136ul,
    q4p_iq4_xs_dot1_8tok_nosum(xs, nt, r0, p.blocks_per_row, p.in_dim, tptg.x, tg_lut, a))
DEFINE_Q4P_MOE_DOWN_GROUPED(tv_q4p_moe_down_grouped_f32, float, Q4P_NO_LUT,
    ulong(p.in_dim),
    q4p_f32_dot1_8tok_nosum(xs, nt, r0, p.in_dim, tptg.x, a))

// --- Deterministic Weighted Slot Reduction + Shared Expert + HC Combine ---
// Grid: (ceil(hidden_size / 256), M, 1), Threadgroup: (256, 1, 1)
kernel void tv_q4p_moe_reduce_shexp_hc_64(
    device const float* MoeSlotOut [[buffer(0)]],
    device const float* TopWeights [[buffer(1)]],
    device const float* ShexpOut [[buffer(2)]],
    device const float* HcInject [[buffer(3)]],
    device float* ResHc [[buffer(4)]],
    constant Q4pMoeReduceParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    uint d = tgid.x * 256u + tid2.x;
    uint m = tgid.y;
    if (d >= p.hidden_size || m >= p.m_tokens) { return; }
    device const float* w = TopWeights + ulong(m) * ulong(p.top_k + 1u);
    float total = 0.0f;
    ulong base_slot = ulong(m) * ulong(p.top_k);
    for (uint s = 0u; s < p.top_k; ++s) {
        total = fma(w[s], MoeSlotOut[(base_slot + ulong(s)) * ulong(p.hidden_size) + ulong(d)], total);
    }
    total = fma(w[p.top_k], ShexpOut[ulong(m) * ulong(p.hidden_size) + ulong(d)], total);
    device const float* inj = HcInject + ulong(m) * ulong(p.hc_count);
    ulong res_base = ulong(m) * ulong(p.hc_count) * ulong(p.hidden_size) + ulong(d);
    for (uint c = 0u; c < p.hc_count; ++c) {
        float hw = 2.0f * q4p_sigmoid(inj[c]);
        ResHc[res_base + ulong(c) * ulong(p.hidden_size)] =
            fma(hw, total, ResHc[res_base + ulong(c) * ulong(p.hidden_size)]);
    }
}
"#;
