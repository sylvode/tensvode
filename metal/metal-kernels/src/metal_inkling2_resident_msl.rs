//! Pure Metal 2.4/3.0 MSL shader library for single-`MTLCommandBuffer` GPU-resident
//! `inkling2_loop` (`Inkling 2 Mini` / `TML-d24-varloop`) execution.
//!
//! Compatible across Apple Silicon Apple8 (M2 Max 32 GB) through Metal 4 (M5 Max 128 GB):
//! zero `bfloat` or Apple9-only features.

#![allow(dead_code)]

/// Complete MSL source implementing all 48-effective-layer `inkling2_loop` kernels,
/// fused NVFP4/Q5_K SITU MoE, relative-bias SWA/Global attention with zero sink,
/// cross-pass loop controllers, and 2-stage soft-capped Q8_0 LM-head argmax.
pub const MSL_INKLING2_RESIDENT_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

constant char INK2_KVALUES_FP4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

inline float ink2_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float ink2_decode_ue4m3_scale(uchar x) {
    if (x == 0u || x == 0x7Fu) { return 0.0f; }
    int exp_v = int((x >> 3u) & 0x0Fu);
    float man = float(x & 0x07u);
    float raw = (exp_v == 0) ? ldexp(man, -9) : ldexp(1.0f + man * 0.125f, exp_v - 7);
    return raw * 0.5f;
}

inline void ink2_unpack_k4_scales(
    device const uchar* blk,
    thread uint& sc_lo,
    thread uint& sc_hi,
    thread uint& m_lo,
    thread uint& m_hi)
{
    device const uchar* s = blk + 4u;
    uint u0 = uint(s[0]) | (uint(s[1]) << 8u) | (uint(s[2]) << 16u) | (uint(s[3]) << 24u);
    uint u1 = uint(s[4]) | (uint(s[5]) << 8u) | (uint(s[6]) << 16u) | (uint(s[7]) << 24u);
    uint u2 = uint(s[8]) | (uint(s[9]) << 8u) | (uint(s[10]) << 16u) | (uint(s[11]) << 24u);
    sc_lo = u0 & 0x3F3F3F3Fu;
    m_lo  = u1 & 0x3F3F3F3Fu;
    sc_hi = (u2 & 0x0F0F0F0Fu) | ((u0 & 0xC0C0C0C0u) >> 2u);
    m_hi  = ((u2 >> 4u) & 0x0F0F0F0Fu) | ((u1 & 0xC0C0C0C0u) >> 2u);
}

// --- Quantized row dot-product primitives (32-lane SIMD-group cooperative) ---

inline float ink2_f32_row_dot(device const float* X, device const float* row_ptr, uint in_dim, uint lane) {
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

inline float ink2_q8_0_row_dot_nosum(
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
            device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(blk + q_off);
            float4 s = fma(float4(char4(qp[1])), xp[1], float4(char4(qp[0])) * xp[0]);
            acc = fma(d, (s.x + s.y) + (s.z + s.w), acc);
        } else {
            float s = 0.0f;
            for (uint j = 0u; j < 8u; ++j) {
                uint idx = k_base + j;
                if (idx < in_dim) {
                    s = fma(float(as_type<char>(blk[q_off + j])), X[idx], s);
                }
            }
            acc = fma(d, s, acc);
        }
    }
    return acc;
}

inline float2 ink2_q8_0_row_dot2(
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

// NVFP4 (36 B / 64 elems): 4-lane-per-block coalesced dot product (1 sub-block = 16 elems / lane).
inline float ink2_nvfp4_row_dot_nosum(
    device const float* X,
    device const uchar* row_ptr,
    uint blocks,
    uint in_dim,
    uint lane)
{
    uint blk_in_warp = lane >> 2u;
    uint sub = lane & 3u;
    uint q_off = 4u + (sub << 3u);
    uint x_off = sub << 4u;
    float acc = 0.0f;
    for (uint b = blk_in_warp; b < blocks; b += 8u) {
        device const uchar* blk = row_ptr + ulong(b) * 36ul;
        float sc = ink2_decode_ue4m3_scale(blk[sub]);
        device const uchar* qs = blk + q_off;
        uint k_base = b * 64u + x_off;
        if (k_base + 16u <= in_dim) {
            device const float4* xp = reinterpret_cast<device const float4*>(X + k_base);
            float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            uchar q0 = qs[0], q1 = qs[1], q2 = qs[2], q3 = qs[3];
            uchar q4 = qs[4], q5 = qs[5], q6 = qs[6], q7 = qs[7];
            float4 w0 = float4(INK2_KVALUES_FP4[q0 & 0x0Fu], INK2_KVALUES_FP4[q1 & 0x0Fu],
                               INK2_KVALUES_FP4[q2 & 0x0Fu], INK2_KVALUES_FP4[q3 & 0x0Fu]);
            float4 w1 = float4(INK2_KVALUES_FP4[q4 & 0x0Fu], INK2_KVALUES_FP4[q5 & 0x0Fu],
                               INK2_KVALUES_FP4[q6 & 0x0Fu], INK2_KVALUES_FP4[q7 & 0x0Fu]);
            float4 w2 = float4(INK2_KVALUES_FP4[q0 >> 4u], INK2_KVALUES_FP4[q1 >> 4u],
                               INK2_KVALUES_FP4[q2 >> 4u], INK2_KVALUES_FP4[q3 >> 4u]);
            float4 w3 = float4(INK2_KVALUES_FP4[q4 >> 4u], INK2_KVALUES_FP4[q5 >> 4u],
                               INK2_KVALUES_FP4[q6 >> 4u], INK2_KVALUES_FP4[q7 >> 4u]);
            float4 s = fma(w3, x3, fma(w2, x2, fma(w1, x1, w0 * x0)));
            acc = fma(sc, (s.x + s.y) + (s.z + s.w), acc);
        } else {
            float sub_dot = 0.0f;
            for (uint j = 0u; j < 8u; ++j) {
                uchar q = qs[j];
                uint k_lo = k_base + j;
                uint k_hi = k_lo + 8u;
                if (k_lo < in_dim) { sub_dot = fma(float(INK2_KVALUES_FP4[q & 0x0Fu]), X[k_lo], sub_dot); }
                if (k_hi < in_dim) { sub_dot = fma(float(INK2_KVALUES_FP4[q >> 4u]), X[k_hi], sub_dot); }
            }
            acc = fma(sc, sub_dot, acc);
        }
    }
    return acc;
}

// Paired NVFP4 dot product for gate + up sharing X register loads.
inline float2 ink2_nvfp4_row_dot2(
    device const float* X,
    device const uchar* r0,
    device const uchar* r1,
    uint blocks,
    uint in_dim,
    uint lane)
{
    uint blk_in_warp = lane >> 2u;
    uint sub = lane & 3u;
    uint q_off = 4u + (sub << 3u);
    uint x_off = sub << 4u;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint b = blk_in_warp; b < blocks; b += 8u) {
        ulong boff = ulong(b) * 36ul;
        device const uchar* b0 = r0 + boff;
        device const uchar* b1 = r1 + boff;
        float sc0 = ink2_decode_ue4m3_scale(b0[sub]);
        float sc1 = ink2_decode_ue4m3_scale(b1[sub]);
        device const uchar* qs0 = b0 + q_off;
        device const uchar* qs1 = b1 + q_off;
        uint k_base = b * 64u + x_off;
        if (k_base + 16u <= in_dim) {
            device const float4* xp = reinterpret_cast<device const float4*>(X + k_base);
            float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];

            uchar a0 = qs0[0], a1 = qs0[1], a2 = qs0[2], a3 = qs0[3];
            uchar a4 = qs0[4], a5 = qs0[5], a6 = qs0[6], a7 = qs0[7];
            float4 g0 = float4(INK2_KVALUES_FP4[a0 & 0x0Fu], INK2_KVALUES_FP4[a1 & 0x0Fu],
                               INK2_KVALUES_FP4[a2 & 0x0Fu], INK2_KVALUES_FP4[a3 & 0x0Fu]);
            float4 g1 = float4(INK2_KVALUES_FP4[a4 & 0x0Fu], INK2_KVALUES_FP4[a5 & 0x0Fu],
                               INK2_KVALUES_FP4[a6 & 0x0Fu], INK2_KVALUES_FP4[a7 & 0x0Fu]);
            float4 g2 = float4(INK2_KVALUES_FP4[a0 >> 4u], INK2_KVALUES_FP4[a1 >> 4u],
                               INK2_KVALUES_FP4[a2 >> 4u], INK2_KVALUES_FP4[a3 >> 4u]);
            float4 g3 = float4(INK2_KVALUES_FP4[a4 >> 4u], INK2_KVALUES_FP4[a5 >> 4u],
                               INK2_KVALUES_FP4[a6 >> 4u], INK2_KVALUES_FP4[a7 >> 4u]);
            float4 sg = fma(g3, x3, fma(g2, x2, fma(g1, x1, g0 * x0)));
            acc0 = fma(sc0, (sg.x + sg.y) + (sg.z + sg.w), acc0);

            uchar c0 = qs1[0], c1 = qs1[1], c2 = qs1[2], c3 = qs1[3];
            uchar c4 = qs1[4], c5 = qs1[5], c6 = qs1[6], c7 = qs1[7];
            float4 u0 = float4(INK2_KVALUES_FP4[c0 & 0x0Fu], INK2_KVALUES_FP4[c1 & 0x0Fu],
                               INK2_KVALUES_FP4[c2 & 0x0Fu], INK2_KVALUES_FP4[c3 & 0x0Fu]);
            float4 u1 = float4(INK2_KVALUES_FP4[c4 & 0x0Fu], INK2_KVALUES_FP4[c5 & 0x0Fu],
                               INK2_KVALUES_FP4[c6 & 0x0Fu], INK2_KVALUES_FP4[c7 & 0x0Fu]);
            float4 u2 = float4(INK2_KVALUES_FP4[c0 >> 4u], INK2_KVALUES_FP4[c1 >> 4u],
                               INK2_KVALUES_FP4[c2 >> 4u], INK2_KVALUES_FP4[c3 >> 4u]);
            float4 u3 = float4(INK2_KVALUES_FP4[c4 >> 4u], INK2_KVALUES_FP4[c5 >> 4u],
                               INK2_KVALUES_FP4[c6 >> 4u], INK2_KVALUES_FP4[c7 >> 4u]);
            float4 su = fma(u3, x3, fma(u2, x2, fma(u1, x1, u0 * x0)));
            acc1 = fma(sc1, (su.x + su.y) + (su.z + su.w), acc1);
        } else {
            float s0 = 0.0f, s1 = 0.0f;
            for (uint j = 0u; j < 8u; ++j) {
                uchar a = qs0[j], c = qs1[j];
                uint k_lo = k_base + j;
                uint k_hi = k_lo + 8u;
                if (k_lo < in_dim) {
                    float xv = X[k_lo];
                    s0 = fma(float(INK2_KVALUES_FP4[a & 0x0Fu]), xv, s0);
                    s1 = fma(float(INK2_KVALUES_FP4[c & 0x0Fu]), xv, s1);
                }
                if (k_hi < in_dim) {
                    float xv = X[k_hi];
                    s0 = fma(float(INK2_KVALUES_FP4[a >> 4u]), xv, s0);
                    s1 = fma(float(INK2_KVALUES_FP4[c >> 4u]), xv, s1);
                }
            }
            acc0 = fma(sc0, s0, acc0);
            acc1 = fma(sc1, s1, acc1);
        }
    }
    return float2(simd_sum(acc0), simd_sum(acc1));
}

inline float ink2_q5_k_row_dot_nosum(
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
        ink2_unpack_k4_scales(blk, sc_lo, sc_hi, m_lo, m_hi);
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

// --- Parameter structs ---

struct Ink2EmbdParams {
    uint token_id;
    uint n_embd;
    uint blocks;
    float eps;
};

struct Ink2CopyParams {
    uint src_off;
    uint dst_off;
    uint count;
    uint _pad0;
};

struct Ink2RmsNormParams {
    uint n_embd;
    uint dst_off;
    float eps;
    uint has_gamma;
};

struct Ink2MixDepthParams {
    uint n_embd;
    uint n_blocks;
    uint n_queries;
    uint _pad0;
};

struct Ink2GemvParams {
    uint in_dim;
    uint out_dim;
    uint blocks;
    uint _pad0;
};

struct Ink2LoopApplyParams {
    uint n_embd;
    uint rank;
    uint cur_off;
    uint msg_off;
};

struct Ink2ShortConvKParams {
    uint kv_dim;
    uint head_dim;
    uint n_head_kv;
    uint n_conv;
    uint has_dyn;
    uint kv_slot;
    uint pos;
    float qk_clip;
};

struct Ink2ShortConvVParams {
    uint kv_dim;
    uint head_dim;
    uint n_head_kv;
    uint n_conv;
    uint has_dyn;
    uint kv_slot;
    float eps;
    uint _pad0;
};

struct Ink2QRClipParams {
    uint n_head;
    uint head_dim;
    uint d_rel;
    float qk_clip;
    float rel_clip;
    float tau;
    uint _pad0;
    uint _pad1;
};

struct Ink2AttnParams {
    uint n_head;
    uint n_head_kv;
    uint head_dim;
    uint d_rel;
    uint rel_extent;
    uint cache_len;
    uint pos;
    float qk_scale;
};

struct Ink2PostConvParams {
    uint n_embd;
    uint n_conv;
    uint add_res;
    uint _pad0;
};

struct Ink2RouterParams {
    uint n_embd;
    uint n_expert;
    uint top_k;
    uint has_bias;
    float weight_scale;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Ink2MoeGateUpParams {
    uint in_dim;
    uint n_ff;
    uint blocks;
    uint top_k;
    float situ_beta;
    float situ_linear_beta;
    uint _pad0;
    uint _pad1;
};

struct Ink2MoeDownParams {
    uint in_dim;
    uint out_dim;
    uint blocks;
    uint top_k;
};

struct Ink2LmHeadParams {
    uint in_dim;
    uint vocab_size;
    uint blocks;
    float softcap;
};

// --- Kernels ---

// 1) Token embedding lookup (Q8_0) + RMSNorm with gamma (1 TG of 256 threads).
kernel void tv_ink2_embd_q8_0_norm(
    device const uchar* TokenEmbd [[buffer(0)]],
    device const float* NormW [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Ink2EmbdParams& p [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_sq[8];
    ulong row_bytes = ulong(p.blocks) * 34ul;
    device const uchar* row_ptr = TokenEmbd + ulong(p.token_id) * row_bytes;

    float sq = 0.0f;
    for (uint i = tid; i < p.n_embd; i += 256u) {
        uint b = i >> 5u;
        uint j = i & 31u;
        device const uchar* blk = row_ptr + ulong(b) * 34ul;
        float d = float(*(device const half*)(blk));
        float v = d * float(as_type<char>(blk[2u + j]));
        Out[i] = v;
        sq = fma(v, v, sq);
    }
    float s = simd_sum(sq);
    if (lane == 0u) { sg_sq[sgitg] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0u; g < 8u; ++g) { total += sg_sq[g]; }
    float inv = rsqrt(total / float(p.n_embd) + p.eps);
    for (uint i = tid; i < p.n_embd; i += 256u) {
        Out[i] = Out[i] * inv * NormW[i];
    }
}

// 2) Fast GPU buffer copy (for prelude/bank state save & restore).
kernel void tv_ink2_copy_f32(
    device const float* Src [[buffer(0)]],
    device float* Dst [[buffer(1)]],
    constant Ink2CopyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.count) {
        Dst[p.dst_off + gid] = Src[p.src_off + gid];
    }
}

// 3) RMSNorm (optional gamma, optional dst offset) — 1 TG of 256 threads.
kernel void tv_ink2_rmsnorm(
    device const float* Src [[buffer(0)]],
    device const float* Gamma [[buffer(1)]],
    device float* Dst [[buffer(2)]],
    constant Ink2RmsNormParams& p [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_sq[8];
    float sq = 0.0f;
    for (uint i = tid; i < p.n_embd; i += 256u) {
        float v = Src[i];
        sq = fma(v, v, sq);
    }
    float s = simd_sum(sq);
    if (lane == 0u) { sg_sq[sgitg] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0u; g < 8u; ++g) { total += sg_sq[g]; }
    float inv = rsqrt(total / float(p.n_embd) + p.eps);
    if (p.has_gamma != 0u) {
        for (uint i = tid; i < p.n_embd; i += 256u) {
            Dst[p.dst_off + i] = Src[i] * inv * Gamma[i];
        }
    } else {
        for (uint i = tid; i < p.n_embd; i += 256u) {
            Dst[p.dst_off + i] = Src[i] * inv;
        }
    }
}

// 4) Depth attention residual mix: 1 TG of 256 threads per query q in 0..n_queries.
kernel void tv_ink2_mix_depth(
    device const float* BlocksNorm [[buffer(0)]],
    device const float* Cur [[buffer(1)]],
    device const float* Query [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant Ink2MixDepthParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint q_idx = tgid;
    if (q_idx >= p.n_queries) { return; }

    threadgroup float sg_red[8];
    threadgroup float weights[16];

    // Compute inv_rms(Cur) once.
    float cur_sq = 0.0f;
    for (uint i = tid; i < p.n_embd; i += 256u) {
        float v = Cur[i];
        cur_sq = fma(v, v, cur_sq);
    }
    float s0 = simd_sum(cur_sq);
    if (lane == 0u) { sg_red[sgitg] = s0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float cur_total = 0.0f;
    for (uint g = 0u; g < 8u; ++g) { cur_total += sg_red[g]; }
    float cur_inv = rsqrt(cur_total / float(p.n_embd) + 1e-6f);

    device const float* qv = Query + ulong(q_idx) * ulong(p.n_embd);
    float inv_sqrt = rsqrt(float(p.n_embd));
    uint n_states = p.n_blocks + 1u;

    for (uint st = 0u; st < p.n_blocks; ++st) {
        device const float* bv = BlocksNorm + ulong(st) * ulong(p.n_embd);
        float dot = 0.0f;
        for (uint i = tid; i < p.n_embd; i += 256u) {
            dot = fma(bv[i], qv[i], dot);
        }
        float ds = simd_sum(dot);
        if (lane == 0u) { sg_red[sgitg] = ds; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint g = 0u; g < 8u; ++g) { tot += sg_red[g]; }
            weights[st] = tot * inv_sqrt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    {
        float dot = 0.0f;
        for (uint i = tid; i < p.n_embd; i += 256u) {
            dot = fma(Cur[i] * cur_inv, qv[i], dot);
        }
        float ds = simd_sum(dot);
        if (lane == 0u) { sg_red[sgitg] = ds; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint g = 0u; g < 8u; ++g) { tot += sg_red[g]; }
            weights[p.n_blocks] = tot * inv_sqrt;
            float max_s = weights[0];
            for (uint st = 1u; st < n_states; ++st) {
                if (weights[st] > max_s) { max_s = weights[st]; }
            }
            float sum_e = 0.0f;
            for (uint st = 0u; st < n_states; ++st) {
                weights[st] = exp(weights[st] - max_s);
                sum_e += weights[st];
            }
            float inv_sum = 1.0f / sum_e;
            for (uint st = 0u; st < n_states; ++st) {
                weights[st] *= inv_sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* dst = Out + ulong(q_idx) * ulong(p.n_embd);
    float w_cur = weights[p.n_blocks] * cur_inv;
    for (uint i = tid; i < p.n_embd; i += 256u) {
        float acc = Cur[i] * w_cur;
        for (uint st = 0u; st < p.n_blocks; ++st) {
            acc = fma(weights[st], BlocksNorm[ulong(st) * ulong(p.n_embd) + i], acc);
        }
        dst[i] = acc;
    }
}

// 5) Pair RMSNorm (no gamma, 1e-6) into contiguous [norm(cur); norm(msg)] — 2 TGs of 256 threads.
kernel void tv_ink2_rmsnorm_pair(
    device const float* Cur [[buffer(0)]],
    device const float* Msg [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Ink2LoopApplyParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_sq[8];
    device const float* src = (tgid == 0u) ? (Cur + p.cur_off) : (Msg + p.msg_off);
    device float* dst = Out + ulong(tgid) * ulong(p.n_embd);
    float sq = 0.0f;
    for (uint i = tid; i < p.n_embd; i += 256u) {
        float v = src[i];
        sq = fma(v, v, sq);
    }
    float s = simd_sum(sq);
    if (lane == 0u) { sg_sq[sgitg] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0u; g < 8u; ++g) { total += sg_sq[g]; }
    float inv = rsqrt(total / float(p.n_embd) + 1e-6f);
    for (uint i = tid; i < p.n_embd; i += 256u) {
        dst[i] = src[i] * inv;
    }
}

// 6) Fused loop controller apply: out[i] = cur[i] - tanh(forget*h)*cur[i] + tanh(gain*h)*msg[i].
kernel void tv_ink2_loop_ctrl_apply(
    device float* Cur [[buffer(0)]],
    device const float* Msg [[buffer(1)]],
    device const float* H [[buffer(2)]],
    device const float* WGain [[buffer(3)]],
    device const float* WForget [[buffer(4)]],
    constant Ink2LoopApplyParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.n_embd) { return; }
    device const float* gw = WGain + ulong(row) * ulong(p.rank);
    device const float* fw = WForget + ulong(row) * ulong(p.rank);
    float g_acc = 0.0f, f_acc = 0.0f;
    for (uint k = lane; k < p.rank; k += 32u) {
        float hv = H[k];
        g_acc = fma(gw[k], hv, g_acc);
        f_acc = fma(fw[k], hv, f_acc);
    }
    float g_dot = simd_sum(g_acc);
    float f_dot = simd_sum(f_acc);
    if (lane == 0u) {
        float cv = Cur[p.cur_off + row];
        float mv = Msg[p.msg_off + row];
        Cur[p.cur_off + row] = cv - tanh(f_dot) * cv + tanh(g_dot) * mv;
    }
}

// 7) High-speed 4-lane/block 2-row/SG Q8_0 GEMV (8 rows per TG of 128 threads).
kernel void tv_ink2_gemv_q8_0(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Ink2GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row0 = (tgid.x * 4u + tptg.y) * 2u;
    if (row0 >= p.out_dim) { return; }
    ulong row_bytes = ulong(p.blocks) * 34ul;
    device const uchar* r0 = W + ulong(row0) * row_bytes;
    if (row0 + 1u < p.out_dim) {
        float2 res = ink2_q8_0_row_dot2(X, r0, r0 + row_bytes, p.blocks, p.in_dim, lane);
        if (lane == 0u) {
            Out[row0] = res.x;
            Out[row0 + 1u] = res.y;
        }
    } else {
        float res = simd_sum(ink2_q8_0_row_dot_nosum(X, r0, p.blocks, p.in_dim, lane));
        if (lane == 0u) { Out[row0] = res; }
    }
}

// 8) F32 float4 GEMV (4 rows per TG of 128 threads).
kernel void tv_ink2_gemv_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Ink2GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.out_dim) { return; }
    float res = ink2_f32_row_dot(X, W + ulong(row) * ulong(p.in_dim), p.in_dim, lane);
    if (lane == 0u) { Out[row] = res; }
}

// 9) Fused K short-conv + L2 clip + FP16 KV cache store (1 TG of 128 threads per KV head).
kernel void tv_ink2_shortconv_k_clip_store(
    device const float* KRaw [[buffer(0)]],
    device const float* ConvW [[buffer(1)]],
    device const float* DynTaps [[buffer(2)]],
    device float* ConvHist [[buffer(3)]],
    device half* KCache [[buffer(4)]],
    device uint* PosCache [[buffer(5)]],
    constant Ink2ShortConvKParams& p [[buffer(6)]],
    uint kh [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (kh >= p.n_head_kv) { return; }
    threadgroup float sg_sq[4];
    uint d = tid;
    uint c = kh * p.head_dim + d;
    uint hlen = p.n_conv - 1u;
    float scale = rsqrt(float(((p.has_dyn != 0u) ? 2u : 1u) * p.n_conv + 1u));

    float val = 0.0f;
    if (d < p.head_dim) {
        float x_cur = KRaw[c];
        ulong h_off = ulong(c) * ulong(hlen);
        ulong w_off = ulong(c) * ulong(p.n_conv);
        float acc = 0.0f;
        for (uint k = 0u; k < hlen; ++k) {
            acc = fma(ConvHist[h_off + k], ConvW[w_off + k], acc);
        }
        acc = fma(x_cur, ConvW[w_off + hlen], acc);
        if (p.has_dyn != 0u) {
            ulong t_off = ulong(kh) * ulong(p.n_conv);
            acc = fma(x_cur, DynTaps[t_off], acc);
            for (uint lag = 1u; lag < p.n_conv; ++lag) {
                acc = fma(ConvHist[h_off + (hlen - lag)], DynTaps[t_off + lag], acc);
            }
        }
        for (uint k = 0u; k + 1u < hlen; ++k) {
            ConvHist[h_off + k] = ConvHist[h_off + k + 1u];
        }
        if (hlen > 0u) { ConvHist[h_off + hlen - 1u] = x_cur; }
        val = (x_cur + acc) * scale;
    }

    float s = simd_sum(val * val);
    if (lane == 0u) { sg_sq[sgitg] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3];
    float norm = sqrt(total);
    if (norm > p.qk_clip) {
        val *= (p.qk_clip / norm);
    }
    if (d < p.head_dim) {
        KCache[ulong(p.kv_slot) * ulong(p.kv_dim) + c] = half(val);
    }
    if (kh == 0u && tid == 0u) {
        PosCache[p.kv_slot] = p.pos;
    }
}

// 10) Fused V short-conv + no-gamma RMSNorm + FP16 KV cache store (1 TG of 128 threads per KV head).
kernel void tv_ink2_shortconv_v_norm_store(
    device const float* VRaw [[buffer(0)]],
    device const float* ConvW [[buffer(1)]],
    device const float* DynTaps [[buffer(2)]],
    device float* ConvHist [[buffer(3)]],
    device half* VCache [[buffer(4)]],
    constant Ink2ShortConvVParams& p [[buffer(5)]],
    uint kh [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (kh >= p.n_head_kv) { return; }
    threadgroup float sg_sq[4];
    uint d = tid;
    uint c = kh * p.head_dim + d;
    uint hlen = p.n_conv - 1u;
    float scale = rsqrt(float(((p.has_dyn != 0u) ? 2u : 1u) * p.n_conv + 1u));

    float val = 0.0f;
    if (d < p.head_dim) {
        float x_cur = VRaw[c];
        ulong h_off = ulong(c) * ulong(hlen);
        ulong w_off = ulong(c) * ulong(p.n_conv);
        float acc = 0.0f;
        for (uint k = 0u; k < hlen; ++k) {
            acc = fma(ConvHist[h_off + k], ConvW[w_off + k], acc);
        }
        acc = fma(x_cur, ConvW[w_off + hlen], acc);
        if (p.has_dyn != 0u) {
            ulong t_off = ulong(kh) * ulong(p.n_conv);
            acc = fma(x_cur, DynTaps[t_off], acc);
            for (uint lag = 1u; lag < p.n_conv; ++lag) {
                acc = fma(ConvHist[h_off + (hlen - lag)], DynTaps[t_off + lag], acc);
            }
        }
        for (uint k = 0u; k + 1u < hlen; ++k) {
            ConvHist[h_off + k] = ConvHist[h_off + k + 1u];
        }
        if (hlen > 0u) { ConvHist[h_off + hlen - 1u] = x_cur; }
        val = (x_cur + acc) * scale;
    }

    float s = simd_sum(val * val);
    if (lane == 0u) { sg_sq[sgitg] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3];
    float inv = rsqrt(total / float(p.head_dim) + p.eps);
    if (d < p.head_dim) {
        VCache[ulong(p.kv_slot) * ulong(p.kv_dim) + c] = half(val * inv);
    }
}

// 11) Fused Q & R scale + L2 clip + optional global tau (1 TG of 128 threads per query head).
kernel void tv_ink2_q_r_clip_tau(
    device float* Q [[buffer(0)]],
    device const float* QClipW [[buffer(1)]],
    device float* R [[buffer(2)]],
    device const float* RClipW [[buffer(3)]],
    constant Ink2QRClipParams& p [[buffer(4)]],
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (h >= p.n_head) { return; }
    threadgroup float sg_sq[4];

    // Q clip
    float qv = 0.0f;
    uint q_idx = h * p.head_dim + tid;
    if (tid < p.head_dim) {
        qv = Q[q_idx] * QClipW[q_idx];
    }
    float qs = simd_sum(qv * qv);
    if (lane == 0u) { sg_sq[sgitg] = qs; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float q_norm = sqrt(sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]);
    float q_mult = ((q_norm > p.qk_clip) ? (p.qk_clip / q_norm) : 1.0f) * p.tau;
    if (tid < p.head_dim) {
        Q[q_idx] = qv * q_mult;
    }

    // R clip (only first SIMD-group participates since d_rel <= 32)
    if (sgitg == 0u) {
        float rv = 0.0f;
        uint r_idx = h * p.d_rel + lane;
        if (lane < p.d_rel) {
            rv = R[r_idx] * RClipW[r_idx];
        }
        float r_norm = sqrt(simd_sum(rv * rv));
        float r_mult = ((r_norm > p.rel_clip) ? (p.rel_clip / r_norm) : 1.0f) * p.tau;
        if (lane < p.d_rel) {
            R[r_idx] = rv * r_mult;
        }
    }
}

// 12) Zero-barrier 4-way SIMD-group parallel SWA/Global GQA with relative-position bias,
// virtual zero sink, and fused sigmoid output gate.
// 1 TG of 128 threads (4 SIMD-groups) per query head: each SIMD-group handles strided KV
// positions (idx = sgitg, sgitg+4, ...) using float4/half4 registers (4 dims/lane for hd=128)
// with ZERO threadgroup barriers inside the KV loop, merging the 4 partial online-softmax
// accumulators once at the end.
kernel void tv_ink2_gqa_rel_sink_gate(
    device const float* Q [[buffer(0)]],
    device const float* R [[buffer(1)]],
    device const float* Sinks [[buffer(2)]],
    device const float* RelBias [[buffer(3)]],
    device const half* KCache [[buffer(4)]],
    device const half* VCache [[buffer(5)]],
    device const uint* PosCache [[buffer(6)]],
    device const float* GateLogits [[buffer(7)]],
    device float* Out [[buffer(8)]],
    constant Ink2AttnParams& p [[buffer(9)]],
    uint h [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (h >= p.n_head) { return; }

    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float4 sg_acc[4][32];

    uint group_size = p.n_head / p.n_head_kv;
    uint kh = h / group_size;
    uint kv_dim = p.n_head_kv * p.head_dim;
    uint q_base = h * p.head_dim;
    uint d4 = lane * 4u;
    bool full4 = (d4 + 4u <= p.head_dim);

    float4 q4 = float4(0.0f);
    if (full4) {
        q4 = *reinterpret_cast<device const float4*>(Q + q_base + d4);
    } else {
        if (d4 < p.head_dim)      { q4.x = Q[q_base + d4]; }
        if (d4 + 1u < p.head_dim) { q4.y = Q[q_base + d4 + 1u]; }
        if (d4 + 2u < p.head_dim) { q4.z = Q[q_base + d4 + 2u]; }
        if (d4 + 3u < p.head_dim) { q4.w = Q[q_base + d4 + 3u]; }
    }
    float r_val = (lane < p.d_rel) ? R[h * p.d_rel + lane] : 0.0f;
    float sink_h = Sinks[h];

    // SG 0 carries the virtual zero-logit sink (m=0.0, l=1.0); SGs 1..3 start empty.
    float m_max = (sgitg == 0u) ? 0.0f : -INFINITY;
    float l_sum = (sgitg == 0u) ? 1.0f : 0.0f;
    float4 acc4 = float4(0.0f);

    for (uint idx = sgitg; idx < p.cache_len; idx += 4u) {
        ulong kv_base = ulong(idx) * ulong(kv_dim) + ulong(kh * p.head_dim);
        float4 k4 = float4(0.0f);
        if (full4) {
            half4 hk = *reinterpret_cast<device const half4*>(KCache + kv_base + d4);
            k4 = float4(hk);
        } else {
            if (d4 < p.head_dim)      { k4.x = float(KCache[kv_base + d4]); }
            if (d4 + 1u < p.head_dim) { k4.y = float(KCache[kv_base + d4 + 1u]); }
            if (d4 + 2u < p.head_dim) { k4.z = float(KCache[kv_base + d4 + 2u]); }
            if (d4 + 3u < p.head_dim) { k4.w = float(KCache[kv_base + d4 + 3u]); }
        }
        float4 prod = q4 * k4;
        float dot = simd_sum((prod.x + prod.y) + (prod.z + prod.w));

        uint k_pos = PosCache[idx];
        uint dist = (p.pos >= k_pos) ? (p.pos - k_pos) : 0u;
        float rel_b = 0.0f;
        if (dist < p.rel_extent) {
            float rb = (lane < p.d_rel) ? RelBias[ulong(dist) * ulong(p.d_rel) + lane] : 0.0f;
            rel_b = simd_sum(r_val * rb);
        }

        float s = dot * p.qk_scale + rel_b - sink_h;
        float m_new = max(m_max, s);
        float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - m_new);
        float w = exp(s - m_new);
        l_sum = l_sum * alpha + w;
        m_max = m_new;

        float4 v4 = float4(0.0f);
        if (full4) {
            half4 hv = *reinterpret_cast<device const half4*>(VCache + kv_base + d4);
            v4 = float4(hv);
        } else {
            if (d4 < p.head_dim)      { v4.x = float(VCache[kv_base + d4]); }
            if (d4 + 1u < p.head_dim) { v4.y = float(VCache[kv_base + d4 + 1u]); }
            if (d4 + 2u < p.head_dim) { v4.z = float(VCache[kv_base + d4 + 2u]); }
            if (d4 + 3u < p.head_dim) { v4.w = float(VCache[kv_base + d4 + 3u]); }
        }
        acc4 = fma(float4(w), v4, acc4 * alpha);
    }

    if (lane == 0u) {
        sg_m[sgitg] = m_max;
        sg_l[sgitg] = l_sum;
    }
    sg_acc[sgitg][lane] = acc4;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u) {
        float g_max = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
        float total_l = 0.0f;
        float4 total_acc = float4(0.0f);
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            if (sg_l[g] > 0.0f) {
                float sc = exp(sg_m[g] - g_max);
                total_l += sg_l[g] * sc;
                total_acc = fma(float4(sc), sg_acc[g][lane], total_acc);
            }
        }
        float4 out4 = total_acc / total_l;
        if (full4) {
            float4 g4 = *reinterpret_cast<device const float4*>(GateLogits + q_base + d4);
            float4 sig4 = float4(
                ink2_sigmoid(g4.x), ink2_sigmoid(g4.y), ink2_sigmoid(g4.z), ink2_sigmoid(g4.w));
            *reinterpret_cast<device float4*>(Out + q_base + d4) = out4 * sig4;
        } else {
            if (d4 < p.head_dim)      { Out[q_base + d4]      = out4.x * ink2_sigmoid(GateLogits[q_base + d4]); }
            if (d4 + 1u < p.head_dim) { Out[q_base + d4 + 1u] = out4.y * ink2_sigmoid(GateLogits[q_base + d4 + 1u]); }
            if (d4 + 2u < p.head_dim) { Out[q_base + d4 + 2u] = out4.z * ink2_sigmoid(GateLogits[q_base + d4 + 2u]); }
            if (d4 + 3u < p.head_dim) { Out[q_base + d4 + 3u] = out4.w * ink2_sigmoid(GateLogits[q_base + d4 + 3u]); }
        }
    }
}

// 13) Post-attention / Post-FFN static causal short convolution + optional residual add.
kernel void tv_ink2_shortconv_post_res(
    device const float* Cur [[buffer(0)]],
    device const float* ConvW [[buffer(1)]],
    device float* ConvHist [[buffer(2)]],
    device const float* ResInp [[buffer(3)]],
    device float* Out [[buffer(4)]],
    constant Ink2PostConvParams& p [[buffer(5)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= p.n_embd) { return; }
    uint hlen = p.n_conv - 1u;
    float x_cur = Cur[c];
    ulong h_off = ulong(c) * ulong(hlen);
    ulong w_off = ulong(c) * ulong(p.n_conv);
    float acc = 0.0f;
    for (uint k = 0u; k < hlen; ++k) {
        acc = fma(ConvHist[h_off + k], ConvW[w_off + k], acc);
    }
    acc = fma(x_cur, ConvW[w_off + hlen], acc);
    for (uint k = 0u; k + 1u < hlen; ++k) {
        ConvHist[h_off + k] = ConvHist[h_off + k + 1u];
    }
    if (hlen > 0u) { ConvHist[h_off + hlen - 1u] = x_cur; }
    float scale = rsqrt(float(p.n_conv + 1u));
    float y = (x_cur + acc) * scale;
    if (p.add_res != 0u) {
        y += ResInp[c];
    }
    Out[c] = y;
}

// 14) GPU Top-K Sigmoid+Bias MoE Router (1 TG of 256 threads = 8 SIMD-groups).
// Computes router logits from ffn_gate_inp, selects exact top-K by (sigmoid(l) + bias),
// normalizes unbiased probabilities, and writes exp_ids & exp_weights.
kernel void tv_ink2_router_sigmoid_topk(
    device const float* X [[buffer(0)]],
    device const float* GateInpW [[buffer(1)]],
    device const float* Bias [[buffer(2)]],
    device uint* OutIds [[buffer(3)]],
    device float* OutWeights [[buffer(4)]],
    constant Ink2RouterParams& p [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float probs[256];
    threadgroup float sel_scores[256];
    threadgroup float sg_max_v[8];
    threadgroup uint  sg_max_i[8];

    // Step 1: Parallel logits using 8 SIMD-groups (strided by 8 experts).
    for (uint e = sgitg; e < p.n_expert; e += 8u) {
        float l = ink2_f32_row_dot(X, GateInpW + ulong(e) * ulong(p.n_embd), p.n_embd, lane);
        if (lane == 0u) {
            float pr = ink2_sigmoid(l);
            float b = (p.has_bias != 0u) ? Bias[e] : 0.0f;
            probs[e] = pr;
            sel_scores[e] = pr + b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: Parallel Top-K selection across 256 threads.
    float w_sum = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        float my_v = -INFINITY;
        uint my_i = 0xFFFFFFFFu;
        for (uint e = tid; e < p.n_expert; e += 256u) {
            float v = sel_scores[e];
            if (v > my_v || (v == my_v && e < my_i)) {
                my_v = v;
                my_i = e;
            }
        }
        float wmax = simd_max(my_v);
        uint cand = (my_v == wmax) ? my_i : 0xFFFFFFFFu;
        uint widx = simd_min(cand);
        if (lane == 0u) {
            sg_max_v[sgitg] = wmax;
            sg_max_i[sgitg] = widx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float best_v = sg_max_v[0];
            uint best_i = sg_max_i[0];
            for (uint g = 1u; g < 8u; ++g) {
                float gv = sg_max_v[g];
                uint gi = sg_max_i[g];
                if (gv > best_v || (gv == best_v && gi < best_i)) {
                    best_v = gv;
                    best_i = gi;
                }
            }
            OutIds[k] = best_i;
            float pr = probs[best_i];
            OutWeights[k] = pr;
            w_sum += pr;
            sel_scores[best_i] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float denom = max(w_sum + 1e-20f, 1e-20f);
        float mult = p.weight_scale / denom;
        for (uint k = 0u; k < p.top_k; ++k) {
            OutWeights[k] *= mult;
        }
    }
}

// 15) Fused NVFP4 Gate+Up + SITU activation (2 rows/TG = 64 threads for high occupancy, tgid.y = slot).
kernel void tv_ink2_moe_gate_up_situ_nvfp4(
    device const float* X [[buffer(0)]],
    device const uchar* Slab [[buffer(1)]],
    device const float* ExpScales [[buffer(2)]],
    device const uint* ExpIds [[buffer(3)]],
    device float* HiddenOut [[buffer(4)]],
    constant Ink2MoeGateUpParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 2u + tptg.y;
    uint slot = tgid.y;
    if (row >= p.n_ff || slot >= p.top_k) { return; }

    uint eid = ExpIds[slot];
    ulong row_bytes = ulong(p.blocks) * 36ul;
    ulong exp_bytes = ulong(2u * p.n_ff) * row_bytes;
    device const uchar* base = Slab + ulong(eid) * exp_bytes;
    device const uchar* r_gate = base + ulong(row) * row_bytes;
    device const uchar* r_up   = base + ulong(row + p.n_ff) * row_bytes;

    float2 gu = ink2_nvfp4_row_dot2(X, r_gate, r_up, p.blocks, p.in_dim, lane);
    if (lane == 0u) {
        float sc = ExpScales[eid];
        float g = gu.x * sc;
        float u = gu.y * sc;
        float g_act = p.situ_beta * tanh(g / p.situ_beta) * ink2_sigmoid(g);
        float u_act = (p.situ_linear_beta > 0.0f)
            ? (p.situ_linear_beta * tanh(u / p.situ_linear_beta))
            : u;
        HiddenOut[ulong(slot) * ulong(p.n_ff) + ulong(row)] = g_act * u_act;
    }
}

// 16) Fused Q5_K Gate+Up + SITU activation (for blk.20..23, 2 rows/TG = 64 threads).
kernel void tv_ink2_moe_gate_up_situ_q5_k(
    device const float* X [[buffer(0)]],
    device const uchar* Slab [[buffer(1)]],
    device const float* ExpScales [[buffer(2)]],
    device const uint* ExpIds [[buffer(3)]],
    device float* HiddenOut [[buffer(4)]],
    constant Ink2MoeGateUpParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 2u + tptg.y;
    uint slot = tgid.y;
    if (row >= p.n_ff || slot >= p.top_k) { return; }

    uint eid = ExpIds[slot];
    ulong row_bytes = ulong(p.blocks) * 176ul;
    ulong exp_bytes = ulong(2u * p.n_ff) * row_bytes;
    device const uchar* base = Slab + ulong(eid) * exp_bytes;
    float g_dot = simd_sum(ink2_q5_k_row_dot_nosum(X, base + ulong(row) * row_bytes, p.blocks, p.in_dim, lane));
    float u_dot = simd_sum(ink2_q5_k_row_dot_nosum(X, base + ulong(row + p.n_ff) * row_bytes, p.blocks, p.in_dim, lane));
    if (lane == 0u) {
        float sc = ExpScales[eid];
        float g = g_dot * sc;
        float u = u_dot * sc;
        float g_act = p.situ_beta * tanh(g / p.situ_beta) * ink2_sigmoid(g);
        float u_act = (p.situ_linear_beta > 0.0f)
            ? (p.situ_linear_beta * tanh(u / p.situ_linear_beta))
            : u;
        HiddenOut[ulong(slot) * ulong(p.n_ff) + ulong(row)] = g_act * u_act;
    }
}

// 17) Delayed-simd_sum NVFP4 MoE Down projection + Top-K weighted accumulation (2 rows/TG = 64 threads).
kernel void tv_ink2_moe_down_sum_nvfp4(
    device const float* Hidden [[buffer(0)]],
    device const uchar* Slab [[buffer(1)]],
    device const float* ExpScales [[buffer(2)]],
    device const uint* ExpIds [[buffer(3)]],
    device const float* ExpWeights [[buffer(4)]],
    device float* Out [[buffer(5)]],
    constant Ink2MoeDownParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    ulong row_bytes = ulong(p.blocks) * 36ul;
    ulong exp_bytes = ulong(p.out_dim) * row_bytes;

    float total = 0.0f;
    for (uint slot = 0u; slot < p.top_k; ++slot) {
        uint eid = ExpIds[slot];
        float w = ExpWeights[slot] * ExpScales[eid];
        device const float* x_slot = Hidden + ulong(slot) * ulong(p.in_dim);
        device const uchar* row_ptr = Slab + ulong(eid) * exp_bytes + ulong(row) * row_bytes;
        total = fma(w, ink2_nvfp4_row_dot_nosum(x_slot, row_ptr, p.blocks, p.in_dim, lane), total);
    }
    float res = simd_sum(total);
    if (lane == 0u) { Out[row] = res; }
}

// 18) Delayed-simd_sum Q8_0 MoE Down projection + Top-K weighted accumulation (2 rows/TG = 64 threads).
kernel void tv_ink2_moe_down_sum_q8_0(
    device const float* Hidden [[buffer(0)]],
    device const uchar* Slab [[buffer(1)]],
    device const float* ExpScales [[buffer(2)]],
    device const uint* ExpIds [[buffer(3)]],
    device const float* ExpWeights [[buffer(4)]],
    device float* Out [[buffer(5)]],
    constant Ink2MoeDownParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    ulong row_bytes = ulong(p.blocks) * 34ul;
    ulong exp_bytes = ulong(p.out_dim) * row_bytes;

    float total = 0.0f;
    for (uint slot = 0u; slot < p.top_k; ++slot) {
        uint eid = ExpIds[slot];
        float w = ExpWeights[slot] * ExpScales[eid];
        device const float* x_slot = Hidden + ulong(slot) * ulong(p.in_dim);
        device const uchar* row_ptr = Slab + ulong(eid) * exp_bytes + ulong(row) * row_bytes;
        total = fma(w, ink2_q8_0_row_dot_nosum(x_slot, row_ptr, p.blocks, p.in_dim, lane), total);
    }
    float res = simd_sum(total);
    if (lane == 0u) { Out[row] = res; }
}

// 19) Fused Q8_0 LM head + logit softcapping + Stage-1 GPU Argmax (8 rows/TG, 2 rows/SG).
kernel void tv_ink2_lmhead_q8_0_softcap_argmax1(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* PartialVals [[buffer(2)]],
    device uint* PartialIdx [[buffer(3)]],
    constant Ink2LmHeadParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    threadgroup float sg_v[4];
    threadgroup uint  sg_i[4];

    uint lane = tptg.x;
    uint sg = tptg.y;
    uint row0 = (tgid.x * 4u + sg) * 2u;
    ulong row_bytes = ulong(p.blocks) * 34ul;

    float best_v = -INFINITY;
    uint best_i = 0u;
    if (row0 < p.vocab_size) {
        device const uchar* r0 = W + ulong(row0) * row_bytes;
        if (row0 + 1u < p.vocab_size) {
            float2 res = ink2_q8_0_row_dot2(X, r0, r0 + row_bytes, p.blocks, p.in_dim, lane);
            if (lane == 0u) {
                float v0 = (p.softcap > 0.0f) ? (p.softcap * tanh(res.x / p.softcap)) : res.x;
                float v1 = (p.softcap > 0.0f) ? (p.softcap * tanh(res.y / p.softcap)) : res.y;
                if (v1 > v0) {
                    best_v = v1;
                    best_i = row0 + 1u;
                } else {
                    best_v = v0;
                    best_i = row0;
                }
            }
        } else {
            float v0 = simd_sum(ink2_q8_0_row_dot_nosum(X, r0, p.blocks, p.in_dim, lane));
            if (lane == 0u) {
                best_v = (p.softcap > 0.0f) ? (p.softcap * tanh(v0 / p.softcap)) : v0;
                best_i = row0;
            }
        }
    }
    if (lane == 0u) {
        sg_v[sg] = best_v;
        sg_i[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float bv = sg_v[0];
        uint bi = sg_i[0];
        for (uint g = 1u; g < 4u; ++g) {
            if (sg_v[g] > bv || (sg_v[g] == bv && sg_i[g] < bi)) {
                bv = sg_v[g];
                bi = sg_i[g];
            }
        }
        PartialVals[tgid.x] = bv;
        PartialIdx[tgid.x] = bi;
    }
}

// 20) Stage-2 GPU Argmax reduction (1 TG of 256 threads -> single u32 token ID).
kernel void tv_ink2_argmax_stage2(
    device const float* PartialVals [[buffer(0)]],
    device const uint* PartialIdx [[buffer(1)]],
    device uint* OutToken [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];

    float my_v = -INFINITY;
    uint my_i = 0xFFFFFFFFu;
    for (uint i = tid; i < count; i += 256u) {
        float v = PartialVals[i];
        uint idx = PartialIdx[i];
        if (v > my_v || (v == my_v && idx < my_i)) {
            my_v = v;
            my_i = idx;
        }
    }
    float wmax = simd_max(my_v);
    uint cand = (my_v == wmax) ? my_i : 0xFFFFFFFFu;
    uint widx = simd_min(cand);
    if (lane == 0u) {
        sg_v[sgitg] = wmax;
        sg_i[sgitg] = widx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sg_v[0];
        uint bi = sg_i[0];
        for (uint g = 1u; g < 8u; ++g) {
            if (sg_v[g] > bv || (sg_v[g] == bv && sg_i[g] < bi)) {
                bv = sg_v[g];
                bi = sg_i[g];
            }
        }
        OutToken[0] = bi;
    }
}
"#;
