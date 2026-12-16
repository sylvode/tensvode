//! Embedded Metal Shading Language (MSL 2.4/3.0) Tiled FlashAttention-2 prefill
//! (`BQ = 4` positions x `8` GQA query heads = `32` queries sharing each `BK = 16` SRAM K/V tile)
//! and `simdgroup_float8x8` expert-grouped MoE GEMM kernels (`IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`).
//!
//! Pure Metal 2.4/3.0 MSL only (no `bfloat`, no Apple9-only features; compatible with both
//! Apple M2 Max / Apple8 and Apple M5 Max GPUs).

#![allow(dead_code)]

#[cfg(feature = "metal")]
pub(crate) const MSL_QWEN4_PREFILL_FA2_KERNELS: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#ifdef TV_USE_METAL4_NAX
using namespace mpp::tensor_ops;
#endif

struct Q4pGqa16Params {
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint rotary_dim;
    uint pos0;
    uint max_seq_len;
    uint fused_q_gate;
    float eps;
    float rope_theta;
    uint q_full_stride_elems;
    uint kv_stride_elems;
    uint q_stride_elems;
    uint m_tokens;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Q4pMoeGateUpGroupParams {
    uint in_dim;
    uint ffn_dim;
    uint blocks_per_row;
    uint top_k;
};

struct Q4pMoeDownGroupParams {
    uint in_dim;
    uint out_dim;
    uint blocks_per_row;
    uint top_k;
};

constant char Q4P_FA2_KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

inline float q4p_fa2_silu(float x) { return x / (1.0f + exp(-x)); }
inline float q4p_fa2_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

inline void q4p_fa2_unpack_k4_scales(
    device const uchar* blk,
    thread uint& sc_lo, thread uint& sc_hi,
    thread uint& m_lo, thread uint& m_hi)
{
    device const uint* sp = (device const uint*)(blk + 4u);
    uint u0 = sp[0], u1 = sp[1], u2 = sp[2];
    sc_lo = u0 & 0x3F3F3F3Fu;
    m_lo  = u1 & 0x3F3F3F3Fu;
    sc_hi = (u2 & 0x0F0F0F0Fu) | ((u0 & 0xC0C0C0C0u) >> 2u);
    m_hi  = ((u2 >> 4u) & 0x0F0F0F0Fu) | ((u1 & 0xC0C0C0C0u) >> 2u);
}

// -----------------------------------------------------------------------------
// 1) Tiled FlashAttention-2 Causal GQA Prefill
//    Grid: (num_kv_heads * ceil(group_size / 8), ceil(m_tokens / 4), 1)
//    Threadgroup: (256, 1, 1) = 8 SIMD-groups (1 Q-head per SIMD-group x 4 Q-positions)
//    TG SRAM: 8 KB K + 8 KB V = 16 KB (BK = 16, head_dim <= 256, head_dim % 4 == 0).
//    32 queries share each coalesced K/V SRAM tile load (32x DRAM traffic reduction).
// -----------------------------------------------------------------------------

kernel void tv_q4p_gqa_flash_prefill_b8(
    device const float* QRot [[buffer(0)]],
    device const float* QGate [[buffer(1)]],
    device const half* KCache [[buffer(2)]],
    device const half* VCache [[buffer(3)]],
    device float* AttnCtx [[buffer(4)]],
    constant Q4pGqa16Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    uint tid = tid2.x;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;

    uint group_size = max(p.num_q_heads / max(p.num_kv_heads, 1u), 1u);
    uint groups_per_kv = (group_size + 7u) >> 3u;
    uint kvh = tgid.x / groups_per_kv;
    uint sub_g = tgid.x - kvh * groups_per_kv;
    uint tok_base = tgid.y * 4u;
    if (kvh >= p.num_kv_heads || tok_base >= p.m_tokens) { return; }

    uint qh = kvh * group_size + sub_g * 8u + sg;
    bool active_sg = (sub_g * 8u + sg < group_size) && (qh < p.num_q_heads);
    uint nq = min(4u, p.m_tokens - tok_base);

    uint hd = p.head_dim;
    uint hd4 = hd >> 2u;
    uint chunks4 = (hd4 + 31u) >> 5u;
    float scale = rsqrt(float(hd));

    threadgroup half4 tg_k4[16 * 64];
    threadgroup half4 tg_v4[16 * 64];

    float4 q_reg[4][2];
    float4 o_acc[4][2];
    float m_acc[4];
    float l_acc[4];
    #pragma unroll
    for (uint qi = 0u; qi < 4u; ++qi) {
        m_acc[qi] = -INFINITY;
        l_acc[qi] = 0.0f;
        q_reg[qi][0] = float4(0.0f); q_reg[qi][1] = float4(0.0f);
        o_acc[qi][0] = float4(0.0f); o_acc[qi][1] = float4(0.0f);
        if (active_sg && qi < nq) {
            ulong q_off4 = (ulong(tok_base + qi) * ulong(p.q_stride_elems) + ulong(qh * hd)) >> 2u;
            device const float4* qp4 = reinterpret_cast<device const float4*>(QRot) + q_off4;
            for (uint c = 0u; c < chunks4; ++c) {
                uint d4 = lane + c * 32u;
                if (d4 < hd4) { q_reg[qi][c] = qp4[d4]; }
            }
        }
    }

    device const half4* k_base4 = reinterpret_cast<device const half4*>(KCache);
    device const half4* v_base4 = reinterpret_cast<device const half4*>(VCache);
    ulong kv_head_base4 = (ulong(kvh) * ulong(p.max_seq_len) * ulong(hd)) >> 2u;

    uint max_seq = p.pos0 + tok_base + nq;
    uint min_seq = p.pos0 + tok_base + 1u;

    for (uint t_base = 0u; t_base < max_seq; t_base += 16u) {
        uint tile_len = min(16u, max_seq - t_base);
        if (hd4 == 64u) {
            uint total4 = tile_len << 6u;
            for (uint idx = tid; idx < total4; idx += 256u) {
                uint r = idx >> 6u;
                uint c4 = idx & 63u;
                ulong row_off4 = kv_head_base4 + ulong(t_base + r) * 64ul;
                tg_k4[idx] = k_base4[row_off4 + c4];
                tg_v4[idx] = v_base4[row_off4 + c4];
            }
        } else {
            uint total4 = tile_len * hd4;
            for (uint idx = tid; idx < total4; idx += 256u) {
                uint r = idx / hd4;
                uint c4 = idx - r * hd4;
                ulong row_off4 = kv_head_base4 + ulong(t_base + r) * ulong(hd4);
                tg_k4[r * 64u + c4] = k_base4[row_off4 + c4];
                tg_v4[r * 64u + c4] = v_base4[row_off4 + c4];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_sg) {
            bool all_causal = (t_base + tile_len <= min_seq);
            for (uint bk = 0u; bk < tile_len; ++bk) {
                uint row_base = bk * 64u;
                float4 k0 = (lane < hd4) ? float4(tg_k4[row_base + lane]) : float4(0.0f);
                float4 v0 = (lane < hd4) ? float4(tg_v4[row_base + lane]) : float4(0.0f);
                float4 k1 = (chunks4 > 1u && lane + 32u < hd4)
                    ? float4(tg_k4[row_base + lane + 32u]) : float4(0.0f);
                float4 v1 = (chunks4 > 1u && lane + 32u < hd4)
                    ? float4(tg_v4[row_base + lane + 32u]) : float4(0.0f);
                uint k_pos = t_base + bk;

                #pragma unroll
                for (uint qi = 0u; qi < 4u; ++qi) {
                    if (qi < nq && (all_causal || k_pos <= p.pos0 + tok_base + qi)) {
                        float4 p0 = q_reg[qi][0] * k0;
                        float dot = (p0.x + p0.y) + (p0.z + p0.w);
                        if (chunks4 > 1u) {
                            float4 p1 = q_reg[qi][1] * k1;
                            dot += (p1.x + p1.y) + (p1.z + p1.w);
                        }
                        float score = simd_sum(dot) * scale;
                        float m_new = max(m_acc[qi], score);
                        constexpr float LOG2E = 1.4426950408889634f;
                        float alpha = (l_acc[qi] > 0.0f) ? exp2((m_acc[qi] - m_new) * LOG2E) : 0.0f;
                        float beta = exp2((score - m_new) * LOG2E);
                        l_acc[qi] = l_acc[qi] * alpha + beta;
                        m_acc[qi] = m_new;
                        o_acc[qi][0] = fma(float4(beta), v0, o_acc[qi][0] * alpha);
                        if (chunks4 > 1u) {
                            o_acc[qi][1] = fma(float4(beta), v1, o_acc[qi][1] * alpha);
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_sg) {
        for (uint qi = 0u; qi < nq; ++qi) {
            float inv_l = (l_acc[qi] > 0.0f) ? (1.0f / l_acc[qi]) : 0.0f;
            ulong o_off4 = (ulong(tok_base + qi) * ulong(p.q_stride_elems) + ulong(qh * hd)) >> 2u;
            device float4* out4 = reinterpret_cast<device float4*>(AttnCtx) + o_off4;
            device const float4* gate4 = reinterpret_cast<device const float4*>(QGate) + o_off4;
            for (uint c = 0u; c < chunks4; ++c) {
                uint d4 = lane + c * 32u;
                if (d4 < hd4) {
                    float4 val = o_acc[qi][c] * inv_l;
                    if (p.fused_q_gate != 0u) {
                        float4 g = gate4[d4];
                        val *= float4(
                            q4p_fa2_sigmoid(g.x), q4p_fa2_sigmoid(g.y),
                            q4p_fa2_sigmoid(g.z), q4p_fa2_sigmoid(g.w));
                    }
                    out4[d4] = val;
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 2) simdgroup_float8x8 Expert-Grouped MoE GEMM (IQ4_XS / Q4_K / Q5_K / Q6_K)
//    Grid: (ceil(out_dim / 32), num_experts, 1), Threadgroup: (128, 1, 1) = 4 SIMD-groups
//    - Full 8-token tiles (cnt >= 8): cooperative dequant into TG SRAM [32][32] +
//      simdgroup_multiply_accumulate (8x8 hardware matrix engine).
//    - Tail tokens (cnt < 8 or cnt % 8 != 0): zero-barrier scalar register path.
// -----------------------------------------------------------------------------

struct Q4pSgX7 {
    device const float* p0; device const float* p1;
    device const float* p2; device const float* p3;
    device const float* p4; device const float* p5;
    device const float* p6;
};

struct Q4pSgAcc7 {
    float v0, v1, v2, v3, v4, v5, v6;
};

#define Q4P_SG_ZERO7 { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f }

#define Q4P_SG_FOR7(F) \
    F(0) \
    if (nt > 1u) { F(1) } \
    if (nt > 2u) { F(2) } \
    if (nt > 3u) { F(3) } \
    if (nt > 4u) { F(4) } \
    if (nt > 5u) { F(5) } \
    if (nt > 6u) { F(6) }

inline void q4p_sg_load_x32(
    device const float* X,
    threadgroup const uint* tg_x_row,
    uint in_dim,
    uint k_tile,
    uint tid,
    threadgroup half* tg_x)
{
    uint xm = tid >> 4u;
    uint xk = (tid & 15u) << 1u;
    uint k = k_tile + xk;
    ulong base = ulong(tg_x_row[xm]) * ulong(in_dim) + ulong(k);
    float2 xv = (k + 1u < in_dim)
        ? *(device const float2*)(X + base)
        : float2((k < in_dim) ? X[base] : 0.0f, 0.0f);
    tg_x[xm * 32u + xk] = half(xv.x);
    tg_x[xm * 32u + xk + 1u] = half(xv.y);
}

inline void q4p_sg_zero_w8(threadgroup half* tg_w, uint rn, uint base) {
    threadgroup half* dst = tg_w + rn * 32u + base;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) { dst[j] = half(0.0h); }
}

inline void q4p_sg_dequant_iq4_xs_32(
    device const uchar* blk, uint ib, uint rn, uint k_grp,
    threadgroup const char* lut, threadgroup half* tg_w)
{
    threadgroup half* dst = tg_w + rn * 32u + k_grp * 4u;
    float d = float(*(device const half*)(blk));
    uint sh = uint(*(device const ushort*)(blk + 2u));
    uint sl = *(device const uint*)(blk + 4u);
    float dl = d * float(int(((sl >> (4u * ib)) & 0x0Fu) | (((sh >> (2u * ib)) & 0x03u) << 4u)) - 32);
    uint q4 = *(device const uint*)(blk + 8u + ib * 16u + k_grp * 4u);
    dst[0u]  = half(dl * float(lut[q4 & 0x0Fu]));
    dst[1u]  = half(dl * float(lut[(q4 >> 8u) & 0x0Fu]));
    dst[2u]  = half(dl * float(lut[(q4 >> 16u) & 0x0Fu]));
    dst[3u]  = half(dl * float(lut[(q4 >> 24u) & 0x0Fu]));
    dst[16u] = half(dl * float(lut[(q4 >> 4u) & 0x0Fu]));
    dst[17u] = half(dl * float(lut[(q4 >> 12u) & 0x0Fu]));
    dst[18u] = half(dl * float(lut[(q4 >> 20u) & 0x0Fu]));
    dst[19u] = half(dl * float(lut[q4 >> 28u]));
}

inline void q4p_sg_dequant_q4_k_half(
    uint q0, uint q1, float ds, float dm, bool hi,
    uint rn, uint base, threadgroup half* tg_w)
{
    threadgroup half* dst = tg_w + rn * 32u + base;
    uint sh = hi ? 4u : 0u;
    dst[0u] = half(fma(ds, float((q0 >> sh) & 0x0Fu), dm));
    dst[1u] = half(fma(ds, float((q0 >> (8u + sh)) & 0x0Fu), dm));
    dst[2u] = half(fma(ds, float((q0 >> (16u + sh)) & 0x0Fu), dm));
    dst[3u] = half(fma(ds, float((q0 >> (24u + sh)) & 0x0Fu), dm));
    dst[4u] = half(fma(ds, float((q1 >> sh) & 0x0Fu), dm));
    dst[5u] = half(fma(ds, float((q1 >> (8u + sh)) & 0x0Fu), dm));
    dst[6u] = half(fma(ds, float((q1 >> (16u + sh)) & 0x0Fu), dm));
    dst[7u] = half(fma(ds, float((q1 >> (24u + sh)) & 0x0Fu), dm));
}

inline void q4p_sg_dequant_q5_k_half(
    uint q0, uint q1, uint qh0, uint qh1, uint qhs, float ds, float dm, bool hi,
    uint rn, uint base, threadgroup half* tg_w)
{
    threadgroup half* dst = tg_w + rn * 32u + base;
    uint sh = hi ? 4u : 0u;
    uint hb = qhs + (hi ? 1u : 0u);
    dst[0u] = half(fma(ds, float(((q0 >> sh) & 0x0Fu) | (((qh0 >> hb) & 1u) << 4u)), dm));
    dst[1u] = half(fma(ds, float(((q0 >> (8u + sh)) & 0x0Fu) | (((qh0 >> (8u + hb)) & 1u) << 4u)), dm));
    dst[2u] = half(fma(ds, float(((q0 >> (16u + sh)) & 0x0Fu) | (((qh0 >> (16u + hb)) & 1u) << 4u)), dm));
    dst[3u] = half(fma(ds, float(((q0 >> (24u + sh)) & 0x0Fu) | (((qh0 >> (24u + hb)) & 1u) << 4u)), dm));
    dst[4u] = half(fma(ds, float(((q1 >> sh) & 0x0Fu) | (((qh1 >> hb) & 1u) << 4u)), dm));
    dst[5u] = half(fma(ds, float(((q1 >> (8u + sh)) & 0x0Fu) | (((qh1 >> (8u + hb)) & 1u) << 4u)), dm));
    dst[6u] = half(fma(ds, float(((q1 >> (16u + sh)) & 0x0Fu) | (((qh1 >> (16u + hb)) & 1u) << 4u)), dm));
    dst[7u] = half(fma(ds, float(((q1 >> (24u + sh)) & 0x0Fu) | (((qh1 >> (24u + hb)) & 1u) << 4u)), dm));
}

inline void q4p_sg_dequant_q6_k_seg(
    device const uchar* ql_p, device const uchar* qh_p,
    uint ql_sh, uint qh_sh, float sc,
    uint rn, uint base, threadgroup half* tg_w)
{
    threadgroup half* dst = tg_w + rn * 32u + base;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint q = ((uint(ql_p[j]) >> ql_sh) & 0x0Fu) | (((uint(qh_p[j]) >> qh_sh) & 3u) << 4u);
        dst[j] = half(sc * float(int(q) - 32));
    }
}

#ifdef TV_USE_METAL4_NAX
#define Q4P_SG_MMA_GU() \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    op.run(tX, tWg, gT); \
    op.run(tX, tWu, uT); \
    threadgroup_barrier(mem_flags::mem_threadgroup)

#define Q4P_SG_MMA_DN() \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    op.run(tX, tW, cT); \
    threadgroup_barrier(mem_flags::mem_threadgroup)
#else
#define Q4P_SG_MMA_GU() \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint ks = 0u; ks < 32u; ks += 8u) { \
        simdgroup_half8x8 a, bg, bu; \
        simdgroup_load(a, &tg_x[ks], 32ul); \
        simdgroup_load(bg, &tg_wg[n0 * 32u + ks], 32ul, ulong2(0ul), true); \
        simdgroup_load(bu, &tg_wu[n0 * 32u + ks], 32ul, ulong2(0ul), true); \
        simdgroup_multiply_accumulate(cg, a, bg, cg); \
        simdgroup_multiply_accumulate(cu, a, bu, cu); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup)

#define Q4P_SG_MMA_DN() \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint ks = 0u; ks < 32u; ks += 8u) { \
        simdgroup_half8x8 a, b; \
        simdgroup_load(a, &tg_x[ks], 32ul); \
        simdgroup_load(b, &tg_w[n0 * 32u + ks], 32ul, ulong2(0ul), true); \
        simdgroup_multiply_accumulate(c, a, b, c); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup)
#endif

// --- Fast scalar register tail helpers (1..7 tokens, zero TG barriers) ---

inline void q4p_sg_tail_iq4_xs_1(
    thread const Q4pSgX7& xs, uint nt, device const uchar* r0,
    uint blocks, uint in_dim, uint lane, threadgroup const char* lut, thread Q4pSgAcc7& a0)
{
    a0 = Q4P_SG_ZERO7;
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
                Q4P_SG_FOR7(Q4P_S)
                #undef Q4P_S
            }
            if (ih < in_dim) {
                #define Q4P_S(K) { a0.v##K = fma(w0h, xs.p##K[ih], a0.v##K); }
                Q4P_SG_FOR7(Q4P_S)
                #undef Q4P_S
            }
        }
    }
}

inline void q4p_sg_tail_q4_k_1(
    thread const Q4pSgX7& xs, uint nt, device const uchar* r0,
    uint blocks, uint in_dim, uint lane, thread Q4pSgAcc7& a0)
{
    a0 = Q4P_SG_ZERO7;
    for (uint b = 0u; b < blocks; ++b) {
        device const uchar* blk0 = r0 + ulong(b) * 144ul;
        float d0 = float(*(device const half*)(blk0)), dm0 = float(*(device const half*)(blk0 + 2u));
        uint sl0, sh0, ml0, mh0;
        q4p_fa2_unpack_k4_scales(blk0, sl0, sh0, ml0, mh0);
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
                Q4P_SG_FOR7(Q4P_S)
                #undef Q4P_S
            }
            if (ih < in_dim) {
                #define Q4P_S(K) { a0.v##K = fma(w0h, xs.p##K[ih], a0.v##K); }
                Q4P_SG_FOR7(Q4P_S)
                #undef Q4P_S
            }
        }
    }
}

inline void q4p_sg_tail_q5_k_1(
    thread const Q4pSgX7& xs, uint nt, device const uchar* r0,
    uint blocks, uint in_dim, uint lane, thread Q4pSgAcc7& a0)
{
    a0 = Q4P_SG_ZERO7;
    for (uint b = 0u; b < blocks; ++b) {
        device const uchar* blk0 = r0 + ulong(b) * 176ul;
        float d0 = float(*(device const half*)(blk0)), dm0 = float(*(device const half*)(blk0 + 2u));
        uint sl0, sh0, ml0, mh0;
        q4p_fa2_unpack_k4_scales(blk0, sl0, sh0, ml0, mh0);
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
                Q4P_SG_FOR7(Q4P_S)
                #undef Q4P_S
            }
            if (ih < in_dim) {
                #define Q4P_S(K) { a0.v##K = fma(w0h, xs.p##K[ih], a0.v##K); }
                Q4P_SG_FOR7(Q4P_S)
                #undef Q4P_S
            }
        }
    }
}

inline void q4p_sg_tail_q6_k_1(
    thread const Q4pSgX7& xs, uint nt, device const uchar* r0,
    uint blocks, uint in_dim, uint lane, thread Q4pSgAcc7& a0)
{
    a0 = Q4P_SG_ZERO7;
    uint is = lane >> 4u;
    for (uint b = 0u; b < blocks; ++b) {
        device const uchar* blk0 = r0 + ulong(b) * 210ul;
        float d0 = float(*(device const half*)(blk0 + 208u));
        uint k_base = b * 256u;
        for (uint h = 0u; h < 2u; ++h) {
            uint i0 = k_base + h * 128u + lane;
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
            Q4P_SG_FOR7(Q4P_S)
            #undef Q4P_S
        }
    }
}

#define Q4P_SG_TAIL_LOAD_GU() \
    uint t0 = cnt & ~7u; \
    uint nt = cnt - t0; \
    if (nt > 0u) { \
        uint tk0 = AssignTok[start + t0], sl0 = AssignSlot[start + t0]; \
        uint tk1 = (nt > 1u) ? AssignTok[start + t0 + 1u] : tk0, sl1 = (nt > 1u) ? AssignSlot[start + t0 + 1u] : sl0; \
        uint tk2 = (nt > 2u) ? AssignTok[start + t0 + 2u] : tk0, sl2 = (nt > 2u) ? AssignSlot[start + t0 + 2u] : sl0; \
        uint tk3 = (nt > 3u) ? AssignTok[start + t0 + 3u] : tk0, sl3 = (nt > 3u) ? AssignSlot[start + t0 + 3u] : sl0; \
        uint tk4 = (nt > 4u) ? AssignTok[start + t0 + 4u] : tk0, sl4 = (nt > 4u) ? AssignSlot[start + t0 + 4u] : sl0; \
        uint tk5 = (nt > 5u) ? AssignTok[start + t0 + 5u] : tk0, sl5 = (nt > 5u) ? AssignSlot[start + t0 + 5u] : sl0; \
        uint tk6 = (nt > 6u) ? AssignTok[start + t0 + 6u] : tk0, sl6 = (nt > 6u) ? AssignSlot[start + t0 + 6u] : sl0; \
        Q4pSgX7 xs = { \
            Cur + ulong(tk0) * ulong(p.in_dim), Cur + ulong(tk1) * ulong(p.in_dim), \
            Cur + ulong(tk2) * ulong(p.in_dim), Cur + ulong(tk3) * ulong(p.in_dim), \
            Cur + ulong(tk4) * ulong(p.in_dim), Cur + ulong(tk5) * ulong(p.in_dim), \
            Cur + ulong(tk6) * ulong(p.in_dim) \
        };

#define Q4P_R_GU(K) { g.v##K = simd_sum(g.v##K); u.v##K = simd_sum(u.v##K); }
#define Q4P_W_GU(K) { MoeHidden[ulong(tk##K * p.top_k + sl##K) * ulong(p.ffn_dim) + ulong(row)] = q4p_fa2_silu(g.v##K) * u.v##K; }
#define Q4P_R_DN(K) { a.v##K = simd_sum(a.v##K); }
#define Q4P_W_DN(K) { MoeSlotOut[ulong(idx##K) * ulong(p.out_dim) + ulong(row)] = a.v##K; }

#define Q4P_SG_TAIL_FINISH_GU(BLK_BYTES, TAIL_FN_G, TAIL_FN_U) \
        for (uint r = 0u; r < 8u; ++r) { \
            uint row = n_base + n0 + r; \
            if (row >= p.ffn_dim) { break; } \
            ulong roff = (ulong(eid) * ulong(p.ffn_dim) + ulong(row)) * ulong(p.blocks_per_row) * ulong(BLK_BYTES); \
            Q4pSgAcc7 g, u; \
            TAIL_FN_G; \
            TAIL_FN_U; \
            Q4P_SG_FOR7(Q4P_R_GU) \
            if (lane == 0u) { \
                Q4P_SG_FOR7(Q4P_W_GU) \
            } \
        } \
    }

#define Q4P_SG_TAIL_LOAD_DN() \
    uint t0 = cnt & ~7u; \
    uint nt = cnt - t0; \
    if (nt > 0u) { \
        uint idx0 = AssignTok[start + t0] * p.top_k + AssignSlot[start + t0]; \
        uint idx1 = (nt > 1u) ? (AssignTok[start + t0 + 1u] * p.top_k + AssignSlot[start + t0 + 1u]) : idx0; \
        uint idx2 = (nt > 2u) ? (AssignTok[start + t0 + 2u] * p.top_k + AssignSlot[start + t0 + 2u]) : idx0; \
        uint idx3 = (nt > 3u) ? (AssignTok[start + t0 + 3u] * p.top_k + AssignSlot[start + t0 + 3u]) : idx0; \
        uint idx4 = (nt > 4u) ? (AssignTok[start + t0 + 4u] * p.top_k + AssignSlot[start + t0 + 4u]) : idx0; \
        uint idx5 = (nt > 5u) ? (AssignTok[start + t0 + 5u] * p.top_k + AssignSlot[start + t0 + 5u]) : idx0; \
        uint idx6 = (nt > 6u) ? (AssignTok[start + t0 + 6u] * p.top_k + AssignSlot[start + t0 + 6u]) : idx0; \
        Q4pSgX7 xs = { \
            MoeHidden + ulong(idx0) * ulong(p.in_dim), MoeHidden + ulong(idx1) * ulong(p.in_dim), \
            MoeHidden + ulong(idx2) * ulong(p.in_dim), MoeHidden + ulong(idx3) * ulong(p.in_dim), \
            MoeHidden + ulong(idx4) * ulong(p.in_dim), MoeHidden + ulong(idx5) * ulong(p.in_dim), \
            MoeHidden + ulong(idx6) * ulong(p.in_dim) \
        };

#define Q4P_SG_TAIL_FINISH_DN(BLK_BYTES, TAIL_FN) \
        for (uint r = 0u; r < 8u; ++r) { \
            uint row = n_base + n0 + r; \
            if (row >= p.out_dim) { break; } \
            ulong roff = (ulong(eid) * ulong(p.out_dim) + ulong(row)) * ulong(p.blocks_per_row) * ulong(BLK_BYTES); \
            Q4pSgAcc7 a; \
            TAIL_FN; \
            Q4P_SG_FOR7(Q4P_R_DN) \
            if (lane == 0u) { \
                Q4P_SG_FOR7(Q4P_W_DN) \
            } \
        } \
    }

#ifdef TV_USE_METAL4_NAX
#define Q4P_SG_GU_PROLOGUE(BLK_BYTES, SETUP_LUT) \
    uint eid = tgid.y, cnt = ExpCounts[eid]; \
    if (cnt == 0u) { return; } \
    uint tid = tptg.x, sg = tid >> 5u, lane = tid & 31u; \
    uint n_base = tgid.x * 32u, n0 = sg * 8u; \
    uint rn = tid >> 2u, k_grp = tid & 3u, base = k_grp * 8u; \
    uint n_row = n_base + rn; \
    uint start = ExpOffsets[eid]; \
    SETUP_LUT \
    threadgroup half tg_x[8 * 32], tg_wg[32 * 32], tg_wu[32 * 32]; \
    threadgroup uint tg_x_row[8], tg_out_row[8]; \
    constexpr auto desc = matmul2d_descriptor( \
        8, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate); \
    matmul2d<desc, execution_simdgroups<4>> op; \
    auto tX  = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_x, dextents<int, 2>(32, 8)); \
    auto tWg = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_wg, dextents<int, 2>(32, 32)); \
    auto tWu = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_wu, dextents<int, 2>(32, 32)); \
    ulong row_bytes = ulong(p.blocks_per_row) * ulong(BLK_BYTES); \
    device const uchar* row_g = GateSlab + (ulong(eid) * ulong(p.ffn_dim) + ulong(n_row)) * row_bytes; \
    device const uchar* row_u = UpSlab + (ulong(eid) * ulong(p.ffn_dim) + ulong(n_row)) * row_bytes; \
    bool valid_row = (n_row < p.ffn_dim);

#define Q4P_SG_GU_INIT_ACC() \
    auto gT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tWg), float>(); \
    auto uT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tWu), float>(); \
    _Pragma("clang loop unroll(full)") \
    for (unsigned short i = 0; i < gT.get_capacity(); ++i) { if (gT.is_valid_element(i)) { gT[i] = 0.0f; uT[i] = 0.0f; } }

#define Q4P_SG_GU_STORE8() \
    _Pragma("clang loop unroll(full)") \
    for (unsigned short i = 0; i < gT.get_capacity(); ++i) { \
        if (gT.is_valid_element(i)) { \
            auto idx = gT.get_multidimensional_index(i); \
            uint row = n_base + uint(idx[0]), m = uint(idx[1]); \
            if (row < p.ffn_dim) { \
                MoeHidden[ulong(tg_out_row[m]) * ulong(p.ffn_dim) + ulong(row)] = q4p_fa2_silu(gT[i]) * uT[i]; \
            } \
        } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup);

#define Q4P_SG_DN_PROLOGUE(BLK_BYTES, SETUP_LUT) \
    uint eid = tgid.y, cnt = ExpCounts[eid]; \
    if (cnt == 0u) { return; } \
    uint tid = tptg.x, sg = tid >> 5u, lane = tid & 31u; \
    uint n_base = tgid.x * 32u, n0 = sg * 8u; \
    uint rn = tid >> 2u, k_grp = tid & 3u, base = k_grp * 8u; \
    uint n_row = n_base + rn; \
    uint start = ExpOffsets[eid]; \
    SETUP_LUT \
    threadgroup half tg_x[8 * 32], tg_w[32 * 32]; \
    threadgroup uint tg_x_row[8]; \
    constexpr auto desc = matmul2d_descriptor( \
        8, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate); \
    matmul2d<desc, execution_simdgroups<4>> op; \
    auto tX = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_x, dextents<int, 2>(32, 8)); \
    auto tW = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_w, dextents<int, 2>(32, 32)); \
    ulong row_bytes = ulong(p.blocks_per_row) * ulong(BLK_BYTES); \
    device const uchar* row_w = DownSlab + (ulong(eid) * ulong(p.out_dim) + ulong(n_row)) * row_bytes; \
    bool valid_row = (n_row < p.out_dim);

#define Q4P_SG_DN_INIT_ACC() \
    auto cT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>(); \
    _Pragma("clang loop unroll(full)") \
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) { cT[i] = 0.0f; } }

#define Q4P_SG_DN_STORE8() \
    _Pragma("clang loop unroll(full)") \
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) { \
        if (cT.is_valid_element(i)) { \
            auto idx = cT.get_multidimensional_index(i); \
            uint row = n_base + uint(idx[0]), m = uint(idx[1]); \
            if (row < p.out_dim) { MoeSlotOut[ulong(tg_x_row[m]) * ulong(p.out_dim) + ulong(row)] = cT[i]; } \
        } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup);
#else
#define Q4P_SG_GU_PROLOGUE(BLK_BYTES, SETUP_LUT) \
    uint eid = tgid.y, cnt = ExpCounts[eid]; \
    if (cnt == 0u) { return; } \
    uint tid = tptg.x, sg = tid >> 5u, lane = tid & 31u; \
    uint n_base = tgid.x * 32u, n0 = sg * 8u; \
    uint rn = tid >> 2u, k_grp = tid & 3u, base = k_grp * 8u; \
    uint n_row = n_base + rn; \
    uint start = ExpOffsets[eid]; \
    SETUP_LUT \
    threadgroup half tg_x[8 * 32], tg_wg[32 * 32], tg_wu[32 * 32]; \
    threadgroup float tg_ep_g[8 * 32], tg_ep_u[8 * 32]; \
    threadgroup uint tg_x_row[8], tg_out_row[8]; \
    ulong row_bytes = ulong(p.blocks_per_row) * ulong(BLK_BYTES); \
    device const uchar* row_g = GateSlab + (ulong(eid) * ulong(p.ffn_dim) + ulong(n_row)) * row_bytes; \
    device const uchar* row_u = UpSlab + (ulong(eid) * ulong(p.ffn_dim) + ulong(n_row)) * row_bytes; \
    bool valid_row = (n_row < p.ffn_dim);

#define Q4P_SG_GU_INIT_ACC() \
    simdgroup_float8x8 cg = simdgroup_float8x8(0.0f); \
    simdgroup_float8x8 cu = simdgroup_float8x8(0.0f);

#define Q4P_SG_GU_STORE8() \
    simdgroup_store(cg, &tg_ep_g[n0], 32ul); \
    simdgroup_store(cu, &tg_ep_u[n0], 32ul); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint idx = tid; idx < 256u; idx += 128u) { \
        uint m = idx >> 5u, col = idx & 31u, row = n_base + col; \
        if (row < p.ffn_dim) { \
            MoeHidden[ulong(tg_out_row[m]) * ulong(p.ffn_dim) + ulong(row)] = q4p_fa2_silu(tg_ep_g[idx]) * tg_ep_u[idx]; \
        } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup);

#define Q4P_SG_DN_PROLOGUE(BLK_BYTES, SETUP_LUT) \
    uint eid = tgid.y, cnt = ExpCounts[eid]; \
    if (cnt == 0u) { return; } \
    uint tid = tptg.x, sg = tid >> 5u, lane = tid & 31u; \
    uint n_base = tgid.x * 32u, n0 = sg * 8u; \
    uint rn = tid >> 2u, k_grp = tid & 3u, base = k_grp * 8u; \
    uint n_row = n_base + rn; \
    uint start = ExpOffsets[eid]; \
    SETUP_LUT \
    threadgroup half tg_x[8 * 32], tg_w[32 * 32]; \
    threadgroup float tg_ep[8 * 32]; \
    threadgroup uint tg_x_row[8]; \
    ulong row_bytes = ulong(p.blocks_per_row) * ulong(BLK_BYTES); \
    device const uchar* row_w = DownSlab + (ulong(eid) * ulong(p.out_dim) + ulong(n_row)) * row_bytes; \
    bool valid_row = (n_row < p.out_dim);

#define Q4P_SG_DN_INIT_ACC() \
    simdgroup_float8x8 c = simdgroup_float8x8(0.0f);

#define Q4P_SG_DN_STORE8() \
    simdgroup_store(c, &tg_ep[n0], 32ul); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint idx = tid; idx < 256u; idx += 128u) { \
        uint m = idx >> 5u, col = idx & 31u, row = n_base + col; \
        if (row < p.out_dim) { \
            MoeSlotOut[ulong(tg_x_row[m]) * ulong(p.out_dim) + ulong(row)] = tg_ep[idx]; \
        } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

#define Q4P_SG_NO_LUT
#define Q4P_SG_IQ4_LUT \
    threadgroup char tg_lut[16]; \
    if (tid < 16u) { tg_lut[tid] = Q4P_FA2_KVALUES_IQ4NL[tid]; } \
    threadgroup_barrier(mem_flags::mem_threadgroup);

// --- IQ4_XS SGMM Gate+Up ---
kernel void tv_q4p_moe_gate_up_sgmm_iq4_xs(
    device const float* Cur [[buffer(0)]],
    device const uchar* GateSlab [[buffer(1)]],
    device const uchar* UpSlab [[buffer(2)]],
    device const uint* ExpCounts [[buffer(3)]],
    device const uint* ExpOffsets [[buffer(4)]],
    device const uint* AssignTok [[buffer(5)]],
    device const uint* AssignSlot [[buffer(6)]],
    device float* MoeHidden [[buffer(7)]],
    constant Q4pMoeGateUpGroupParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    Q4P_SG_GU_PROLOGUE(136ul, Q4P_SG_IQ4_LUT)
    for (uint t0 = 0u; t0 + 8u <= cnt; t0 += 8u) {
        if (tid < 8u) {
            uint tk = AssignTok[start + t0 + tid];
            tg_x_row[tid] = tk;
            tg_out_row[tid] = tk * p.top_k + AssignSlot[start + t0 + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Q4P_SG_GU_INIT_ACC()
        for (uint b = 0u; b < p.blocks_per_row; ++b) {
            device const uchar* bg = row_g + ulong(b) * 136ul;
            device const uchar* bu = row_u + ulong(b) * 136ul;
            for (uint ib = 0u; ib < 8u; ++ib) {
                q4p_sg_load_x32(Cur, tg_x_row, p.in_dim, b * 256u + ib * 32u, tid, tg_x);
                if (valid_row) {
                    q4p_sg_dequant_iq4_xs_32(bg, ib, rn, k_grp, tg_lut, tg_wg);
                    q4p_sg_dequant_iq4_xs_32(bu, ib, rn, k_grp, tg_lut, tg_wu);
                } else {
                    q4p_sg_zero_w8(tg_wg, rn, base);
                    q4p_sg_zero_w8(tg_wu, rn, base);
                }
                Q4P_SG_MMA_GU();
            }
        }
        Q4P_SG_GU_STORE8()
    }
    Q4P_SG_TAIL_LOAD_GU()
    Q4P_SG_TAIL_FINISH_GU(136ul,
        q4p_sg_tail_iq4_xs_1(xs, nt, GateSlab + roff, p.blocks_per_row, p.in_dim, lane, tg_lut, g),
        q4p_sg_tail_iq4_xs_1(xs, nt, UpSlab + roff, p.blocks_per_row, p.in_dim, lane, tg_lut, u))
}

// --- IQ4_XS SGMM Down ---
kernel void tv_q4p_moe_down_sgmm_iq4_xs(
    device const float* MoeHidden [[buffer(0)]],
    device const uchar* DownSlab [[buffer(1)]],
    device const uint* ExpCounts [[buffer(2)]],
    device const uint* ExpOffsets [[buffer(3)]],
    device const uint* AssignTok [[buffer(4)]],
    device const uint* AssignSlot [[buffer(5)]],
    device float* MoeSlotOut [[buffer(6)]],
    constant Q4pMoeDownGroupParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    Q4P_SG_DN_PROLOGUE(136ul, Q4P_SG_IQ4_LUT)
    for (uint t0 = 0u; t0 + 8u <= cnt; t0 += 8u) {
        if (tid < 8u) {
            tg_x_row[tid] = AssignTok[start + t0 + tid] * p.top_k + AssignSlot[start + t0 + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Q4P_SG_DN_INIT_ACC()
        for (uint b = 0u; b < p.blocks_per_row; ++b) {
            device const uchar* bw = row_w + ulong(b) * 136ul;
            for (uint ib = 0u; ib < 8u; ++ib) {
                q4p_sg_load_x32(MoeHidden, tg_x_row, p.in_dim, b * 256u + ib * 32u, tid, tg_x);
                if (valid_row) { q4p_sg_dequant_iq4_xs_32(bw, ib, rn, k_grp, tg_lut, tg_w); }
                else { q4p_sg_zero_w8(tg_w, rn, base); }
                Q4P_SG_MMA_DN();
            }
        }
        Q4P_SG_DN_STORE8()
    }
    Q4P_SG_TAIL_LOAD_DN()
    Q4P_SG_TAIL_FINISH_DN(136ul,
        q4p_sg_tail_iq4_xs_1(xs, nt, DownSlab + roff, p.blocks_per_row, p.in_dim, lane, tg_lut, a))
}

// --- Q4_K SGMM Gate+Up ---
kernel void tv_q4p_moe_gate_up_sgmm_q4_k(
    device const float* Cur [[buffer(0)]],
    device const uchar* GateSlab [[buffer(1)]],
    device const uchar* UpSlab [[buffer(2)]],
    device const uint* ExpCounts [[buffer(3)]],
    device const uint* ExpOffsets [[buffer(4)]],
    device const uint* AssignTok [[buffer(5)]],
    device const uint* AssignSlot [[buffer(6)]],
    device float* MoeHidden [[buffer(7)]],
    constant Q4pMoeGateUpGroupParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    Q4P_SG_GU_PROLOGUE(144ul, Q4P_SG_NO_LUT)
    for (uint t0 = 0u; t0 + 8u <= cnt; t0 += 8u) {
        if (tid < 8u) {
            uint tk = AssignTok[start + t0 + tid];
            tg_x_row[tid] = tk;
            tg_out_row[tid] = tk * p.top_k + AssignSlot[start + t0 + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Q4P_SG_GU_INIT_ACC()
        for (uint b = 0u; b < p.blocks_per_row; ++b) {
            device const uchar* bg = row_g + ulong(b) * 144ul;
            device const uchar* bu = row_u + ulong(b) * 144ul;
            float dg = 0.0f, dmg = 0.0f, du = 0.0f, dmu = 0.0f;
            uint slg = 0u, shg = 0u, mlg = 0u, mhg = 0u, slu = 0u, shu = 0u, mlu = 0u, mhu = 0u;
            if (valid_row) {
                dg = float(*(device const half*)(bg)); dmg = float(*(device const half*)(bg + 2u));
                du = float(*(device const half*)(bu)); dmu = float(*(device const half*)(bu + 2u));
                q4p_fa2_unpack_k4_scales(bg, slg, shg, mlg, mhg);
                q4p_fa2_unpack_k4_scales(bu, slu, shu, mlu, mhu);
            }
            for (uint ch = 0u; ch < 4u; ++ch) {
                uint s = (ch & 1u) * 16u;
                uint scg = (ch < 2u) ? slg : shg, mng = (ch < 2u) ? mlg : mhg;
                uint scu = (ch < 2u) ? slu : shu, mnu = (ch < 2u) ? mlu : mhu;
                uint qg0 = 0u, qg1 = 0u, qu0 = 0u, qu1 = 0u;
                if (valid_row) {
                    device const uchar* qsg = bg + 16u + ch * 32u + base;
                    device const uchar* qsu = bu + 16u + ch * 32u + base;
                    qg0 = *(device const uint*)(qsg); qg1 = *(device const uint*)(qsg + 4u);
                    qu0 = *(device const uint*)(qsu); qu1 = *(device const uint*)(qsu + 4u);
                }
                q4p_sg_load_x32(Cur, tg_x_row, p.in_dim, b * 256u + ch * 64u, tid, tg_x);
                if (valid_row) {
                    q4p_sg_dequant_q4_k_half(qg0, qg1, dg * float((scg >> s) & 0xFFu), -(dmg * float((mng >> s) & 0xFFu)), false, rn, base, tg_wg);
                    q4p_sg_dequant_q4_k_half(qu0, qu1, du * float((scu >> s) & 0xFFu), -(dmu * float((mnu >> s) & 0xFFu)), false, rn, base, tg_wu);
                } else { q4p_sg_zero_w8(tg_wg, rn, base); q4p_sg_zero_w8(tg_wu, rn, base); }
                Q4P_SG_MMA_GU();

                q4p_sg_load_x32(Cur, tg_x_row, p.in_dim, b * 256u + ch * 64u + 32u, tid, tg_x);
                if (valid_row) {
                    q4p_sg_dequant_q4_k_half(qg0, qg1, dg * float((scg >> (s + 8u)) & 0xFFu), -(dmg * float((mng >> (s + 8u)) & 0xFFu)), true, rn, base, tg_wg);
                    q4p_sg_dequant_q4_k_half(qu0, qu1, du * float((scu >> (s + 8u)) & 0xFFu), -(dmu * float((mnu >> (s + 8u)) & 0xFFu)), true, rn, base, tg_wu);
                } else { q4p_sg_zero_w8(tg_wg, rn, base); q4p_sg_zero_w8(tg_wu, rn, base); }
                Q4P_SG_MMA_GU();
            }
        }
        Q4P_SG_GU_STORE8()
    }
    Q4P_SG_TAIL_LOAD_GU()
    Q4P_SG_TAIL_FINISH_GU(144ul,
        q4p_sg_tail_q4_k_1(xs, nt, GateSlab + roff, p.blocks_per_row, p.in_dim, lane, g),
        q4p_sg_tail_q4_k_1(xs, nt, UpSlab + roff, p.blocks_per_row, p.in_dim, lane, u))
}

// --- Q4_K SGMM Down ---
kernel void tv_q4p_moe_down_sgmm_q4_k(
    device const float* MoeHidden [[buffer(0)]],
    device const uchar* DownSlab [[buffer(1)]],
    device const uint* ExpCounts [[buffer(2)]],
    device const uint* ExpOffsets [[buffer(3)]],
    device const uint* AssignTok [[buffer(4)]],
    device const uint* AssignSlot [[buffer(5)]],
    device float* MoeSlotOut [[buffer(6)]],
    constant Q4pMoeDownGroupParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    Q4P_SG_DN_PROLOGUE(144ul, Q4P_SG_NO_LUT)
    for (uint t0 = 0u; t0 + 8u <= cnt; t0 += 8u) {
        if (tid < 8u) {
            tg_x_row[tid] = AssignTok[start + t0 + tid] * p.top_k + AssignSlot[start + t0 + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Q4P_SG_DN_INIT_ACC()
        for (uint b = 0u; b < p.blocks_per_row; ++b) {
            device const uchar* bw = row_w + ulong(b) * 144ul;
            float dw = 0.0f, dmw = 0.0f;
            uint slw = 0u, shw = 0u, mlw = 0u, mhw = 0u;
            if (valid_row) {
                dw = float(*(device const half*)(bw)); dmw = float(*(device const half*)(bw + 2u));
                q4p_fa2_unpack_k4_scales(bw, slw, shw, mlw, mhw);
            }
            for (uint ch = 0u; ch < 4u; ++ch) {
                uint s = (ch & 1u) * 16u;
                uint scw = (ch < 2u) ? slw : shw, mnw = (ch < 2u) ? mlw : mhw;
                uint q0 = 0u, q1 = 0u;
                if (valid_row) {
                    device const uchar* qs = bw + 16u + ch * 32u + base;
                    q0 = *(device const uint*)(qs); q1 = *(device const uint*)(qs + 4u);
                }
                q4p_sg_load_x32(MoeHidden, tg_x_row, p.in_dim, b * 256u + ch * 64u, tid, tg_x);
                if (valid_row) {
                    q4p_sg_dequant_q4_k_half(q0, q1, dw * float((scw >> s) & 0xFFu), -(dmw * float((mnw >> s) & 0xFFu)), false, rn, base, tg_w);
                } else { q4p_sg_zero_w8(tg_w, rn, base); }
                Q4P_SG_MMA_DN();

                q4p_sg_load_x32(MoeHidden, tg_x_row, p.in_dim, b * 256u + ch * 64u + 32u, tid, tg_x);
                if (valid_row) {
                    q4p_sg_dequant_q4_k_half(q0, q1, dw * float((scw >> (s + 8u)) & 0xFFu), -(dmw * float((mnw >> (s + 8u)) & 0xFFu)), true, rn, base, tg_w);
                } else { q4p_sg_zero_w8(tg_w, rn, base); }
                Q4P_SG_MMA_DN();
            }
        }
        Q4P_SG_DN_STORE8()
    }
    Q4P_SG_TAIL_LOAD_DN()
    Q4P_SG_TAIL_FINISH_DN(144ul,
        q4p_sg_tail_q4_k_1(xs, nt, DownSlab + roff, p.blocks_per_row, p.in_dim, lane, a))
}

// --- Q5_K SGMM Gate+Up ---
kernel void tv_q4p_moe_gate_up_sgmm_q5_k(
    device const float* Cur [[buffer(0)]],
    device const uchar* GateSlab [[buffer(1)]],
    device const uchar* UpSlab [[buffer(2)]],
    device const uint* ExpCounts [[buffer(3)]],
    device const uint* ExpOffsets [[buffer(4)]],
    device const uint* AssignTok [[buffer(5)]],
    device const uint* AssignSlot [[buffer(6)]],
    device float* MoeHidden [[buffer(7)]],
    constant Q4pMoeGateUpGroupParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    Q4P_SG_GU_PROLOGUE(176ul, Q4P_SG_NO_LUT)
    for (uint t0 = 0u; t0 + 8u <= cnt; t0 += 8u) {
        if (tid < 8u) {
            uint tk = AssignTok[start + t0 + tid];
            tg_x_row[tid] = tk;
            tg_out_row[tid] = tk * p.top_k + AssignSlot[start + t0 + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Q4P_SG_GU_INIT_ACC()
        for (uint b = 0u; b < p.blocks_per_row; ++b) {
            device const uchar* bg = row_g + ulong(b) * 176ul;
            device const uchar* bu = row_u + ulong(b) * 176ul;
            float dg = 0.0f, dmg = 0.0f, du = 0.0f, dmu = 0.0f;
            uint slg = 0u, shg = 0u, mlg = 0u, mhg = 0u, slu = 0u, shu = 0u, mlu = 0u, mhu = 0u;
            uint qhg0 = 0u, qhg1 = 0u, qhu0 = 0u, qhu1 = 0u;
            if (valid_row) {
                dg = float(*(device const half*)(bg)); dmg = float(*(device const half*)(bg + 2u));
                du = float(*(device const half*)(bu)); dmu = float(*(device const half*)(bu + 2u));
                q4p_fa2_unpack_k4_scales(bg, slg, shg, mlg, mhg);
                q4p_fa2_unpack_k4_scales(bu, slu, shu, mlu, mhu);
                qhg0 = *(device const uint*)(bg + 16u + base); qhg1 = *(device const uint*)(bg + 20u + base);
                qhu0 = *(device const uint*)(bu + 16u + base); qhu1 = *(device const uint*)(bu + 20u + base);
            }
            for (uint ch = 0u; ch < 4u; ++ch) {
                uint s = (ch & 1u) * 16u, qhs = ch * 2u;
                uint scg = (ch < 2u) ? slg : shg, mng = (ch < 2u) ? mlg : mhg;
                uint scu = (ch < 2u) ? slu : shu, mnu = (ch < 2u) ? mlu : mhu;
                uint qg0 = 0u, qg1 = 0u, qu0 = 0u, qu1 = 0u;
                if (valid_row) {
                    device const uchar* qsg = bg + 48u + ch * 32u + base;
                    device const uchar* qsu = bu + 48u + ch * 32u + base;
                    qg0 = *(device const uint*)(qsg); qg1 = *(device const uint*)(qsg + 4u);
                    qu0 = *(device const uint*)(qsu); qu1 = *(device const uint*)(qsu + 4u);
                }
                q4p_sg_load_x32(Cur, tg_x_row, p.in_dim, b * 256u + ch * 64u, tid, tg_x);
                if (valid_row) {
                    q4p_sg_dequant_q5_k_half(qg0, qg1, qhg0, qhg1, qhs, dg * float((scg >> s) & 0xFFu), -(dmg * float((mng >> s) & 0xFFu)), false, rn, base, tg_wg);
                    q4p_sg_dequant_q5_k_half(qu0, qu1, qhu0, qhu1, qhs, du * float((scu >> s) & 0xFFu), -(dmu * float((mnu >> s) & 0xFFu)), false, rn, base, tg_wu);
                } else { q4p_sg_zero_w8(tg_wg, rn, base); q4p_sg_zero_w8(tg_wu, rn, base); }
                Q4P_SG_MMA_GU();

                q4p_sg_load_x32(Cur, tg_x_row, p.in_dim, b * 256u + ch * 64u + 32u, tid, tg_x);
                if (valid_row) {
                    q4p_sg_dequant_q5_k_half(qg0, qg1, qhg0, qhg1, qhs, dg * float((scg >> (s + 8u)) & 0xFFu), -(dmg * float((mng >> (s + 8u)) & 0xFFu)), true, rn, base, tg_wg);
                    q4p_sg_dequant_q5_k_half(qu0, qu1, qhu0, qhu1, qhs, du * float((scu >> (s + 8u)) & 0xFFu), -(dmu * float((mnu >> (s + 8u)) & 0xFFu)), true, rn, base, tg_wu);
                } else { q4p_sg_zero_w8(tg_wg, rn, base); q4p_sg_zero_w8(tg_wu, rn, base); }
                Q4P_SG_MMA_GU();
            }
        }
        Q4P_SG_GU_STORE8()
    }
    Q4P_SG_TAIL_LOAD_GU()
    Q4P_SG_TAIL_FINISH_GU(176ul,
        q4p_sg_tail_q5_k_1(xs, nt, GateSlab + roff, p.blocks_per_row, p.in_dim, lane, g),
        q4p_sg_tail_q5_k_1(xs, nt, UpSlab + roff, p.blocks_per_row, p.in_dim, lane, u))
}

// --- Q5_K SGMM Down ---
kernel void tv_q4p_moe_down_sgmm_q5_k(
    device const float* MoeHidden [[buffer(0)]],
    device const uchar* DownSlab [[buffer(1)]],
    device const uint* ExpCounts [[buffer(2)]],
    device const uint* ExpOffsets [[buffer(3)]],
    device const uint* AssignTok [[buffer(4)]],
    device const uint* AssignSlot [[buffer(5)]],
    device float* MoeSlotOut [[buffer(6)]],
    constant Q4pMoeDownGroupParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    Q4P_SG_DN_PROLOGUE(176ul, Q4P_SG_NO_LUT)
    for (uint t0 = 0u; t0 + 8u <= cnt; t0 += 8u) {
        if (tid < 8u) {
            tg_x_row[tid] = AssignTok[start + t0 + tid] * p.top_k + AssignSlot[start + t0 + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Q4P_SG_DN_INIT_ACC()
        for (uint b = 0u; b < p.blocks_per_row; ++b) {
            device const uchar* bw = row_w + ulong(b) * 176ul;
            float dw = 0.0f, dmw = 0.0f;
            uint slw = 0u, shw = 0u, mlw = 0u, mhw = 0u, qh0 = 0u, qh1 = 0u;
            if (valid_row) {
                dw = float(*(device const half*)(bw)); dmw = float(*(device const half*)(bw + 2u));
                q4p_fa2_unpack_k4_scales(bw, slw, shw, mlw, mhw);
                qh0 = *(device const uint*)(bw + 16u + base); qh1 = *(device const uint*)(bw + 20u + base);
            }
            for (uint ch = 0u; ch < 4u; ++ch) {
                uint s = (ch & 1u) * 16u, qhs = ch * 2u;
                uint scw = (ch < 2u) ? slw : shw, mnw = (ch < 2u) ? mlw : mhw;
                uint q0 = 0u, q1 = 0u;
                if (valid_row) {
                    device const uchar* qs = bw + 48u + ch * 32u + base;
                    q0 = *(device const uint*)(qs); q1 = *(device const uint*)(qs + 4u);
                }
                q4p_sg_load_x32(MoeHidden, tg_x_row, p.in_dim, b * 256u + ch * 64u, tid, tg_x);
                if (valid_row) {
                    q4p_sg_dequant_q5_k_half(q0, q1, qh0, qh1, qhs, dw * float((scw >> s) & 0xFFu), -(dmw * float((mnw >> s) & 0xFFu)), false, rn, base, tg_w);
                } else { q4p_sg_zero_w8(tg_w, rn, base); }
                Q4P_SG_MMA_DN();

                q4p_sg_load_x32(MoeHidden, tg_x_row, p.in_dim, b * 256u + ch * 64u + 32u, tid, tg_x);
                if (valid_row) {
                    q4p_sg_dequant_q5_k_half(q0, q1, qh0, qh1, qhs, dw * float((scw >> (s + 8u)) & 0xFFu), -(dmw * float((mnw >> (s + 8u)) & 0xFFu)), true, rn, base, tg_w);
                } else { q4p_sg_zero_w8(tg_w, rn, base); }
                Q4P_SG_MMA_DN();
            }
        }
        Q4P_SG_DN_STORE8()
    }
    Q4P_SG_TAIL_LOAD_DN()
    Q4P_SG_TAIL_FINISH_DN(176ul,
        q4p_sg_tail_q5_k_1(xs, nt, DownSlab + roff, p.blocks_per_row, p.in_dim, lane, a))
}

// --- Q6_K SGMM Gate+Up ---
kernel void tv_q4p_moe_gate_up_sgmm_q6_k(
    device const float* Cur [[buffer(0)]],
    device const uchar* GateSlab [[buffer(1)]],
    device const uchar* UpSlab [[buffer(2)]],
    device const uint* ExpCounts [[buffer(3)]],
    device const uint* ExpOffsets [[buffer(4)]],
    device const uint* AssignTok [[buffer(5)]],
    device const uint* AssignSlot [[buffer(6)]],
    device float* MoeHidden [[buffer(7)]],
    constant Q4pMoeGateUpGroupParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    Q4P_SG_GU_PROLOGUE(210ul, Q4P_SG_NO_LUT)
    uint is = k_grp >> 1u;
    for (uint t0 = 0u; t0 + 8u <= cnt; t0 += 8u) {
        if (tid < 8u) {
            uint tk = AssignTok[start + t0 + tid];
            tg_x_row[tid] = tk;
            tg_out_row[tid] = tk * p.top_k + AssignSlot[start + t0 + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Q4P_SG_GU_INIT_ACC()
        for (uint b = 0u; b < p.blocks_per_row; ++b) {
            device const uchar* bg = row_g + ulong(b) * 210ul;
            device const uchar* bu = row_u + ulong(b) * 210ul;
            float dg = valid_row ? float(*(device const half*)(bg + 208u)) : 0.0f;
            float du = valid_row ? float(*(device const half*)(bu + 208u)) : 0.0f;
            for (uint h = 0u; h < 2u; ++h) {
                uint h_base = b * 256u + h * 128u;
                device const uchar* scg = bg + 192u + h * 8u + is;
                device const uchar* scu = bu + 192u + h * 8u + is;
                device const uchar* qlg_a = bg + h * 64u + base;
                device const uchar* qlg_b = qlg_a + 32u;
                device const uchar* qhg = bg + 128u + h * 32u + base;
                device const uchar* qlu_a = bu + h * 64u + base;
                device const uchar* qlu_b = qlu_a + 32u;
                device const uchar* qhu = bu + 128u + h * 32u + base;

                q4p_sg_load_x32(Cur, tg_x_row, p.in_dim, h_base, tid, tg_x);
                if (valid_row) {
                    q4p_sg_dequant_q6_k_seg(qlg_a, qhg, 0u, 0u, dg * float(as_type<char>(scg[0u])), rn, base, tg_wg);
                    q4p_sg_dequant_q6_k_seg(qlu_a, qhu, 0u, 0u, du * float(as_type<char>(scu[0u])), rn, base, tg_wu);
                } else { q4p_sg_zero_w8(tg_wg, rn, base); q4p_sg_zero_w8(tg_wu, rn, base); }
                Q4P_SG_MMA_GU();

                q4p_sg_load_x32(Cur, tg_x_row, p.in_dim, h_base + 32u, tid, tg_x);
                if (valid_row) {
                    q4p_sg_dequant_q6_k_seg(qlg_b, qhg, 0u, 2u, dg * float(as_type<char>(scg[2u])), rn, base, tg_wg);
                    q4p_sg_dequant_q6_k_seg(qlu_b, qhu, 0u, 2u, du * float(as_type<char>(scu[2u])), rn, base, tg_wu);
                } else { q4p_sg_zero_w8(tg_wg, rn, base); q4p_sg_zero_w8(tg_wu, rn, base); }
                Q4P_SG_MMA_GU();

                q4p_sg_load_x32(Cur, tg_x_row, p.in_dim, h_base + 64u, tid, tg_x);
                if (valid_row) {
                    q4p_sg_dequant_q6_k_seg(qlg_a, qhg, 4u, 4u, dg * float(as_type<char>(scg[4u])), rn, base, tg_wg);
                    q4p_sg_dequant_q6_k_seg(qlu_a, qhu, 4u, 4u, du * float(as_type<char>(scu[4u])), rn, base, tg_wu);
                } else { q4p_sg_zero_w8(tg_wg, rn, base); q4p_sg_zero_w8(tg_wu, rn, base); }
                Q4P_SG_MMA_GU();

                q4p_sg_load_x32(Cur, tg_x_row, p.in_dim, h_base + 96u, tid, tg_x);
                if (valid_row) {
                    q4p_sg_dequant_q6_k_seg(qlg_b, qhg, 4u, 6u, dg * float(as_type<char>(scg[6u])), rn, base, tg_wg);
                    q4p_sg_dequant_q6_k_seg(qlu_b, qhu, 4u, 6u, du * float(as_type<char>(scu[6u])), rn, base, tg_wu);
                } else { q4p_sg_zero_w8(tg_wg, rn, base); q4p_sg_zero_w8(tg_wu, rn, base); }
                Q4P_SG_MMA_GU();
            }
        }
        Q4P_SG_GU_STORE8()
    }
    Q4P_SG_TAIL_LOAD_GU()
    Q4P_SG_TAIL_FINISH_GU(210ul,
        q4p_sg_tail_q6_k_1(xs, nt, GateSlab + roff, p.blocks_per_row, p.in_dim, lane, g),
        q4p_sg_tail_q6_k_1(xs, nt, UpSlab + roff, p.blocks_per_row, p.in_dim, lane, u))
}

// --- Q6_K SGMM Down ---
kernel void tv_q4p_moe_down_sgmm_q6_k(
    device const float* MoeHidden [[buffer(0)]],
    device const uchar* DownSlab [[buffer(1)]],
    device const uint* ExpCounts [[buffer(2)]],
    device const uint* ExpOffsets [[buffer(3)]],
    device const uint* AssignTok [[buffer(4)]],
    device const uint* AssignSlot [[buffer(5)]],
    device float* MoeSlotOut [[buffer(6)]],
    constant Q4pMoeDownGroupParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    Q4P_SG_DN_PROLOGUE(210ul, Q4P_SG_NO_LUT)
    uint is = k_grp >> 1u;
    for (uint t0 = 0u; t0 + 8u <= cnt; t0 += 8u) {
        if (tid < 8u) {
            tg_x_row[tid] = AssignTok[start + t0 + tid] * p.top_k + AssignSlot[start + t0 + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Q4P_SG_DN_INIT_ACC()
        for (uint b = 0u; b < p.blocks_per_row; ++b) {
            device const uchar* bw = row_w + ulong(b) * 210ul;
            float dw = valid_row ? float(*(device const half*)(bw + 208u)) : 0.0f;
            for (uint h = 0u; h < 2u; ++h) {
                uint h_base = b * 256u + h * 128u;
                device const uchar* scw = bw + 192u + h * 8u + is;
                device const uchar* ql_a = bw + h * 64u + base;
                device const uchar* ql_b = ql_a + 32u;
                device const uchar* qh = bw + 128u + h * 32u + base;

                q4p_sg_load_x32(MoeHidden, tg_x_row, p.in_dim, h_base, tid, tg_x);
                if (valid_row) { q4p_sg_dequant_q6_k_seg(ql_a, qh, 0u, 0u, dw * float(as_type<char>(scw[0u])), rn, base, tg_w); }
                else { q4p_sg_zero_w8(tg_w, rn, base); }
                Q4P_SG_MMA_DN();

                q4p_sg_load_x32(MoeHidden, tg_x_row, p.in_dim, h_base + 32u, tid, tg_x);
                if (valid_row) { q4p_sg_dequant_q6_k_seg(ql_b, qh, 0u, 2u, dw * float(as_type<char>(scw[2u])), rn, base, tg_w); }
                else { q4p_sg_zero_w8(tg_w, rn, base); }
                Q4P_SG_MMA_DN();

                q4p_sg_load_x32(MoeHidden, tg_x_row, p.in_dim, h_base + 64u, tid, tg_x);
                if (valid_row) { q4p_sg_dequant_q6_k_seg(ql_a, qh, 4u, 4u, dw * float(as_type<char>(scw[4u])), rn, base, tg_w); }
                else { q4p_sg_zero_w8(tg_w, rn, base); }
                Q4P_SG_MMA_DN();

                q4p_sg_load_x32(MoeHidden, tg_x_row, p.in_dim, h_base + 96u, tid, tg_x);
                if (valid_row) { q4p_sg_dequant_q6_k_seg(ql_b, qh, 4u, 6u, dw * float(as_type<char>(scw[6u])), rn, base, tg_w); }
                else { q4p_sg_zero_w8(tg_w, rn, base); }
                Q4P_SG_MMA_DN();
            }
        }
        Q4P_SG_DN_STORE8()
    }
    Q4P_SG_TAIL_LOAD_DN()
    Q4P_SG_TAIL_FINISH_DN(210ul,
        q4p_sg_tail_q6_k_1(xs, nt, DownSlab + roff, p.blocks_per_row, p.in_dim, lane, a))
}
"#;

#[cfg(all(test, any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(clippy::unwrap_used, unsafe_code)]
mod tests {
    use core::ffi::c_void;

    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::AnyObject;
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLComputePipelineState,
        MTLCreateSystemDefaultDevice, MTLDevice, MTLResourceOptions,
    };

    use crate::metal_gpu_exec::f32_to_f16_bits;
    use crate::metal_gpu_exec::imp::{
        MtlSize, check_command_buffer_status, compile_library, compile_with_optional_metal4_nax,
        pipeline_from_library,
    };
    use crate::metal_qwen4_prefill16_msl::msl_qwen4_prefill16_kernels;

    use super::MSL_QWEN4_PREFILL_FA2_KERNELS;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GqaParams {
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        pos0: u32,
        max_seq_len: u32,
        fused_q_gate: u32,
        eps: f32,
        rope_theta: f32,
        q_full_stride_elems: u32,
        kv_stride_elems: u32,
        q_stride_elems: u32,
        m_tokens: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MoeGroupParams {
        in_dim: u32,
        out_dim: u32,
        blocks_per_row: u32,
        top_k: u32,
    }

    fn det_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
                (((v >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn det_bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut s = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
        (0..len)
            .map(|_| {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) as u8
            })
            .collect()
    }

    fn synth_quant_slab(
        n_rows: usize,
        blocks_per_row: usize,
        block_bytes: usize,
        d_off: usize,
        dm_off: Option<usize>,
        seed: u64,
    ) -> Vec<u8> {
        let mut buf = det_bytes(n_rows * blocks_per_row * block_bytes, seed);
        let d_bits = f32_to_f16_bits(0.015).to_le_bytes();
        let dm_bits = f32_to_f16_bits(0.005).to_le_bytes();
        for blk in buf.chunks_exact_mut(block_bytes) {
            blk[d_off] = d_bits[0];
            blk[d_off + 1] = d_bits[1];
            if let Some(mo) = dm_off {
                blk[mo] = dm_bits[0];
                blk[mo + 1] = dm_bits[1];
            }
        }
        buf
    }

    fn make_buf_bytes(
        dev: &objc2::runtime::ProtocolObject<dyn MTLDevice>,
        data: &[u8],
    ) -> Retained<objc2::runtime::ProtocolObject<dyn MTLBuffer>> {
        let buf = dev
            .newBufferWithLength_options(data.len().max(16), MTLResourceOptions::StorageModeShared)
            .unwrap();
        // SAFETY: `buf` is StorageModeShared with capacity >= data.len().
        unsafe {
            core::ptr::copy_nonoverlapping(
                data.as_ptr(),
                buf.contents().as_ptr().cast::<u8>(),
                data.len(),
            );
        }
        buf
    }

    fn make_buf_f32(
        dev: &objc2::runtime::ProtocolObject<dyn MTLDevice>,
        data: &[f32],
    ) -> Retained<objc2::runtime::ProtocolObject<dyn MTLBuffer>> {
        let bytes = unsafe {
            core::slice::from_raw_parts(data.as_ptr().cast::<u8>(), core::mem::size_of_val(data))
        };
        make_buf_bytes(dev, bytes)
    }

    fn make_buf_u32(
        dev: &objc2::runtime::ProtocolObject<dyn MTLDevice>,
        data: &[u32],
    ) -> Retained<objc2::runtime::ProtocolObject<dyn MTLBuffer>> {
        let bytes = unsafe {
            core::slice::from_raw_parts(data.as_ptr().cast::<u8>(), core::mem::size_of_val(data))
        };
        make_buf_bytes(dev, bytes)
    }

    fn read_buf_f32(buf: &objc2::runtime::ProtocolObject<dyn MTLBuffer>, len: usize) -> Vec<f32> {
        let mut out = vec![0.0_f32; len];
        // SAFETY: `buf` is StorageModeShared with capacity >= len * 4.
        unsafe {
            core::ptr::copy_nonoverlapping(
                buf.contents().as_ptr().cast::<f32>(),
                out.as_mut_ptr(),
                len,
            );
        }
        out
    }

    fn run_kernel(
        queue: &objc2::runtime::ProtocolObject<dyn MTLCommandQueue>,
        pso: &objc2::runtime::ProtocolObject<dyn MTLComputePipelineState>,
        bufs: &[&objc2::runtime::ProtocolObject<dyn MTLBuffer>],
        params: (*const c_void, usize),
        grid: MtlSize,
        tg: MtlSize,
    ) {
        let cb = queue.commandBuffer().unwrap();
        // SAFETY: Standard Metal compute encoder dispatch on valid command buffer and PSO.
        unsafe {
            let enc: Retained<AnyObject> = msg_send![&*cb, computeCommandEncoder];
            let _: () = msg_send![&*enc, setComputePipelineState: pso];
            for (i, b) in bufs.iter().enumerate() {
                let _: () = msg_send![&*enc, setBuffer: *b, offset: 0usize, atIndex: i];
            }
            let _: () = msg_send![&*enc, setBytes: params.0, length: params.1, atIndex: bufs.len()];
            let _: () = msg_send![&*enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
            let _: () = msg_send![&*enc, endEncoding];
        }
        cb.commit();
        cb.waitUntilCompleted();
        check_command_buffer_status(&cb).unwrap();
    }

    #[test]
    fn gpu_fa2_prefill_parity_hd256() {
        let dev = MTLCreateSystemDefaultDevice().unwrap();
        let queue = dev.newCommandQueue().unwrap();
        let lib_ref = compile_library(&dev, msl_qwen4_prefill16_kernels()).unwrap();
        let lib_fa2 = compile_library(&dev, MSL_QWEN4_PREFILL_FA2_KERNELS).unwrap();
        let pso_ref =
            pipeline_from_library(&dev, &lib_ref, "tv_q4p_gqa_prefill_attn_16tok").unwrap();
        let pso_fa2 = pipeline_from_library(&dev, &lib_fa2, "tv_q4p_gqa_flash_prefill_b8").unwrap();

        let (num_q, num_kv, hd, m, pos0, max_seq) =
            (16usize, 2usize, 256usize, 30usize, 21usize, 64usize);
        let q_stride = num_q * hd;
        let q_rot = det_f32(m * q_stride, 11, 0.4);
        let q_gate = det_f32(m * q_stride, 22, 0.5);
        let k_f16: Vec<u16> = det_f32(num_kv * max_seq * hd, 33, 0.35)
            .into_iter()
            .map(f32_to_f16_bits)
            .collect();
        let v_f16: Vec<u16> = det_f32(num_kv * max_seq * hd, 44, 0.35)
            .into_iter()
            .map(f32_to_f16_bits)
            .collect();
        let k_bytes =
            unsafe { core::slice::from_raw_parts(k_f16.as_ptr().cast::<u8>(), k_f16.len() * 2) };
        let v_bytes =
            unsafe { core::slice::from_raw_parts(v_f16.as_ptr().cast::<u8>(), v_f16.len() * 2) };

        let b_q = make_buf_f32(&dev, &q_rot);
        let b_qg = make_buf_f32(&dev, &q_gate);
        let b_k = make_buf_bytes(&dev, k_bytes);
        let b_v = make_buf_bytes(&dev, v_bytes);
        let b_out_ref = make_buf_f32(&dev, &vec![0.0_f32; m * q_stride]);
        let b_out_fa2 = make_buf_f32(&dev, &vec![0.0_f32; m * q_stride]);

        let params = GqaParams {
            num_q_heads: num_q as u32,
            num_kv_heads: num_kv as u32,
            head_dim: hd as u32,
            rotary_dim: 64,
            pos0: pos0 as u32,
            max_seq_len: max_seq as u32,
            fused_q_gate: 1,
            eps: 1e-6,
            rope_theta: 10_000_000.0,
            q_full_stride_elems: (2 * q_stride) as u32,
            kv_stride_elems: (num_kv * hd) as u32,
            q_stride_elems: q_stride as u32,
            m_tokens: m as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let p_arg = (
            core::ptr::from_ref(&params).cast::<c_void>(),
            core::mem::size_of::<GqaParams>(),
        );

        run_kernel(
            &queue,
            &pso_ref,
            &[&b_q, &b_qg, &b_k, &b_v, &b_out_ref],
            p_arg,
            MtlSize {
                width: num_q,
                height: m,
                depth: 1,
            },
            MtlSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        run_kernel(
            &queue,
            &pso_fa2,
            &[&b_q, &b_qg, &b_k, &b_v, &b_out_fa2],
            p_arg,
            MtlSize {
                width: num_kv,
                height: m.div_ceil(4),
                depth: 1,
            },
            MtlSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );

        let y_ref = read_buf_f32(&b_out_ref, m * q_stride);
        let y_fa2 = read_buf_f32(&b_out_fa2, m * q_stride);
        let max_diff = y_ref
            .iter()
            .zip(&y_fa2)
            .fold(0.0_f32, |a, (&x, &y)| a.max((x - y).abs()));
        assert!(max_diff <= 5e-4, "FA2 vs ref max_diff={max_diff}");
    }

    #[test]
    fn gpu_moe_sgmm_parity_all_kquants() {
        let dev = MTLCreateSystemDefaultDevice().unwrap();
        let queue = dev.newCommandQueue().unwrap();
        let lib_ref = compile_library(&dev, msl_qwen4_prefill16_kernels()).unwrap();
        let lib_sg = compile_with_optional_metal4_nax(&dev, MSL_QWEN4_PREFILL_FA2_KERNELS).unwrap();

        let (num_exp, in_dim, out_dim, top_k, m) = (3usize, 256usize, 70usize, 2usize, 24usize);
        // Expert 0: 19 tokens (2 full 8-tok SGMM tiles + 3 tail), Expert 1: 5 tokens (< 8 tail), Expert 2: 0 tokens.
        let counts = [19u32, 5u32, 0u32];
        let offsets = [0u32, 19u32, 24u32];
        let assign_tok: Vec<u32> = (0..24u32).collect();
        let assign_slot: Vec<u32> = (0..24u32).map(|i| i & 1).collect();

        let x_cur = det_f32(m * in_dim, 101, 0.3);
        let x_hid = det_f32(m * top_k * in_dim, 202, 0.3);
        let b_cur = make_buf_f32(&dev, &x_cur);
        let b_hid = make_buf_f32(&dev, &x_hid);
        let b_cnt = make_buf_u32(&dev, &counts);
        let b_off = make_buf_u32(&dev, &offsets);
        let b_tok = make_buf_u32(&dev, &assign_tok);
        let b_slt = make_buf_u32(&dev, &assign_slot);

        let specs: [(&str, usize, usize, Option<usize>); 4] = [
            ("iq4_xs", 136, 0, None),
            ("q4_k", 144, 0, Some(2)),
            ("q5_k", 176, 0, Some(2)),
            ("q6_k", 210, 208, None),
        ];
        let params = MoeGroupParams {
            in_dim: in_dim as u32,
            out_dim: out_dim as u32,
            blocks_per_row: (in_dim / 256) as u32,
            top_k: top_k as u32,
        };
        let p_arg = (
            core::ptr::from_ref(&params).cast::<c_void>(),
            core::mem::size_of::<MoeGroupParams>(),
        );

        for (tag, blk_bytes, d_off, dm_off) in specs {
            let g_slab = synth_quant_slab(
                num_exp * out_dim,
                1,
                blk_bytes,
                d_off,
                dm_off,
                300 + blk_bytes as u64,
            );
            let u_slab = synth_quant_slab(
                num_exp * out_dim,
                1,
                blk_bytes,
                d_off,
                dm_off,
                500 + blk_bytes as u64,
            );
            let b_g = make_buf_bytes(&dev, &g_slab);
            let b_u = make_buf_bytes(&dev, &u_slab);

            let out_len = m * top_k * out_dim;
            let b_gu_ref = make_buf_f32(&dev, &vec![0.0_f32; out_len]);
            let b_gu_sg = make_buf_f32(&dev, &vec![0.0_f32; out_len]);
            let pso_gu_ref =
                pipeline_from_library(&dev, &lib_ref, &format!("tv_q4p_moe_gate_up_grouped_{tag}"))
                    .unwrap();
            let pso_gu_sg =
                pipeline_from_library(&dev, &lib_sg, &format!("tv_q4p_moe_gate_up_sgmm_{tag}"))
                    .unwrap();

            run_kernel(
                &queue,
                &pso_gu_ref,
                &[
                    &b_cur, &b_g, &b_u, &b_cnt, &b_off, &b_tok, &b_slt, &b_gu_ref,
                ],
                p_arg,
                MtlSize {
                    width: out_dim.div_ceil(2),
                    height: num_exp,
                    depth: 1,
                },
                MtlSize {
                    width: 32,
                    height: 2,
                    depth: 1,
                },
            );
            run_kernel(
                &queue,
                &pso_gu_sg,
                &[&b_cur, &b_g, &b_u, &b_cnt, &b_off, &b_tok, &b_slt, &b_gu_sg],
                p_arg,
                MtlSize {
                    width: out_dim.div_ceil(32),
                    height: num_exp,
                    depth: 1,
                },
                MtlSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );

            let ref_gu = read_buf_f32(&b_gu_ref, out_len);
            let sg_gu = read_buf_f32(&b_gu_sg, out_len);
            let (gu_diff, gu_peak) = ref_gu
                .iter()
                .zip(&sg_gu)
                .fold((0.0_f32, 1.0_f32), |(md, mp), (&x, &y)| {
                    (md.max((x - y).abs()), mp.max(x.abs()))
                });
            let gu_rel = gu_diff / gu_peak;
            assert!(
                gu_rel <= 2e-3,
                "gate_up SGMM {tag} max_diff={gu_diff} peak={gu_peak} rel={gu_rel}"
            );

            let b_dn_ref = make_buf_f32(&dev, &vec![0.0_f32; out_len]);
            let b_dn_sg = make_buf_f32(&dev, &vec![0.0_f32; out_len]);
            let pso_dn_ref =
                pipeline_from_library(&dev, &lib_ref, &format!("tv_q4p_moe_down_grouped_{tag}"))
                    .unwrap();
            let pso_dn_sg =
                pipeline_from_library(&dev, &lib_sg, &format!("tv_q4p_moe_down_sgmm_{tag}"))
                    .unwrap();

            run_kernel(
                &queue,
                &pso_dn_ref,
                &[&b_hid, &b_g, &b_cnt, &b_off, &b_tok, &b_slt, &b_dn_ref],
                p_arg,
                MtlSize {
                    width: out_dim.div_ceil(2),
                    height: num_exp,
                    depth: 1,
                },
                MtlSize {
                    width: 32,
                    height: 2,
                    depth: 1,
                },
            );
            run_kernel(
                &queue,
                &pso_dn_sg,
                &[&b_hid, &b_g, &b_cnt, &b_off, &b_tok, &b_slt, &b_dn_sg],
                p_arg,
                MtlSize {
                    width: out_dim.div_ceil(32),
                    height: num_exp,
                    depth: 1,
                },
                MtlSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );

            let (dn_diff, dn_peak) = read_buf_f32(&b_dn_ref, out_len)
                .iter()
                .zip(read_buf_f32(&b_dn_sg, out_len))
                .fold((0.0_f32, 1.0_f32), |(md, mp), (&x, y)| {
                    (md.max((x - y).abs()), mp.max(x.abs()))
                });
            let dn_rel = dn_diff / dn_peak;
            assert!(
                dn_rel <= 2e-3,
                "down SGMM {tag} max_diff={dn_diff} peak={dn_peak} rel={dn_rel}"
            );
        }
    }
}
