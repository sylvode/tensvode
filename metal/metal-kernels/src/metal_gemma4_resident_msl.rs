//! Embedded Metal Shading Language (MSL 2.4/3.0) kernels for the single-command-buffer
//! GPU-resident Gemma 4 engine (`MetalResidentGemma4Session`).
//!
//! Pure Metal 2.4/3.0 MSL only (zero `bfloat`, zero Apple9-only instructions; compatible
//! from Apple8 / M2 Max through Metal 4 / M5 Max).

#![allow(dead_code)]

/// Embedded MSL kernel suite implementing Gemma 4 quantized GEMV/GEMM (`F32`, `F16`,
/// `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`), fused FFN Gate+Up GeGLU, GPU embedding lookup,
/// PLE normalization/injection, per-head Q/K/V RMSNorm + NEOX RoPE + SWA/Global KV store,
/// scale-1.0 Flash/Split-KV GQA attention, softcap, and 2-stage GPU argmax.
pub(crate) const MSL_GEMMA4_KERNELS: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct G4GemvParams {
    uint in_dim;
    uint out_dim;
    uint blocks_per_row;
    uint m_tokens;
};

struct G4EmbedParams {
    uint hidden_dim;
    uint blocks_per_row;
    uint m_tokens;
    float scale;
};

struct G4PleInitParams {
    uint num_layers;
    uint ple_dim;
    uint m_tokens;
    float proj_eps;
    float proj_scale;
    float tok_scale;
    uint _pad0;
    uint _pad1;
};

struct G4NormParams {
    uint dim;
    uint m_tokens;
    float eps;
    float out_scale;
};

struct G4PleGateParams {
    uint ple_dim;
    uint num_layers;
    uint layer_idx;
    uint m_tokens;
};

struct G4QkvRopeParams {
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint start_pos;
    uint kv_cap;
    uint is_swa;
    uint sliding_window;
    uint owns_kv;
    uint m_tokens;
    float eps;
    uint flags;
    uint _pad1;
};

struct G4AttnParams {
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint start_pos;
    uint kv_cap;
    uint is_swa;
    uint sliding_window;
    uint m_tokens;
    uint num_splits;
    float attn_scale;
    uint _pad1;
    uint _pad2;
};

struct G4SoftcapParams {
    uint count;
    float softcap;
    uint _pad0;
    uint _pad1;
};

struct G4VecParams {
    uint count;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// Exact PyTorch / Gemma 4 tanh-approx GELU, NaN-safe for arbitrary FP32 inputs.
inline float g4_gelu_tanh(float x) {
    const float SQRT_2_OVER_PI = 0.7978845608028654f;
    const float COEFF = 0.044715f;
    float inner = SQRT_2_OVER_PI * (x + COEFF * x * x * x);
    float t = tanh(clamp(inner, -15.0f, 15.0f));
    return 0.5f * x * (1.0f + t);
}

inline float g4_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float g4_ffn_act(float x, bool swiglu) {
    return swiglu ? g4_silu(x) : g4_gelu_tanh(x);
}

inline float g4_read_f16_le(device const uchar* p) {
    return float(*(device const half*)(p));
}

inline void g4_unpack_k4_scales(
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
// 1) Quantized row dot-product helpers (M=1 single/dual row + M<=8 batched)
// -----------------------------------------------------------------------------

inline void g4_q4_unpack4(device const uchar* p, thread float4& ql, thread float4& qh) {
    uchar4 q = uchar4(*(device const packed_uchar4*)(p));
    ql = float4(int(q.x & 0x0Fu) - 8, int(q.y & 0x0Fu) - 8,
                int(q.z & 0x0Fu) - 8, int(q.w & 0x0Fu) - 8);
    qh = float4(int(q.x >> 4u) - 8,   int(q.y >> 4u) - 8,
                int(q.z >> 4u) - 8,   int(q.w >> 4u) - 8);
}

inline float g4_q4_dot8(float4 ql, float4 qh, device const float* xp) {
    float4 xl = *reinterpret_cast<device const float4*>(xp);
    float4 xh = *reinterpret_cast<device const float4*>(xp + 16u);
    float4 s = fma(qh, xh, ql * xl);
    return (s.x + s.y) + (s.z + s.w);
}

inline float g4_q4_0_row_dot(
    device const float* X,
    device const uchar* row_ptr,
    uint blocks,
    uint in_dim,
    uint lane)
{
    uint blk_in_warp = lane >> 2u;
    uint sub_q = lane & 3u;
    uint q_off = 2u + (sub_q << 2u);
    uint x_off = sub_q << 2u;
    float acc = 0.0f;
    for (uint b = blk_in_warp; b < blocks; b += 8u) {
        device const uchar* blk = row_ptr + ulong(b) * 18ul;
        uint k_base = b * 32u + x_off;
        float d = g4_read_f16_le(blk);
        if (k_base + 20u <= in_dim) {
            float4 ql, qh;
            g4_q4_unpack4(blk + q_off, ql, qh);
            acc = fma(d, g4_q4_dot8(ql, qh, X + k_base), acc);
        } else {
            float sub = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                uchar by = blk[q_off + j];
                uint lo = k_base + j;
                uint hi = lo + 16u;
                if (lo < in_dim) { sub = fma(float(int(by & 0x0Fu) - 8), X[lo], sub); }
                if (hi < in_dim) { sub = fma(float(int(by >> 4u) - 8), X[hi], sub); }
            }
            acc = fma(d, sub, acc);
        }
    }
    return simd_sum(acc);
}

inline float2 g4_q4_0_row_dot2(
    device const float* X,
    device const uchar* r0,
    device const uchar* r1,
    uint blocks,
    uint in_dim,
    uint lane)
{
    uint blk_in_warp = lane >> 2u;
    uint sub_q = lane & 3u;
    uint q_off = 2u + (sub_q << 2u);
    uint x_off = sub_q << 2u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = blk_in_warp; b < blocks; b += 8u) {
        ulong boff = ulong(b) * 18ul;
        device const uchar* b0 = r0 + boff;
        device const uchar* b1 = r1 + boff;
        uint k_base = b * 32u + x_off;
        float d0 = g4_read_f16_le(b0);
        float d1 = g4_read_f16_le(b1);
        if (k_base + 20u <= in_dim) {
            float4 q0l, q0h, q1l, q1h;
            g4_q4_unpack4(b0 + q_off, q0l, q0h);
            g4_q4_unpack4(b1 + q_off, q1l, q1h);
            float4 xl = *reinterpret_cast<device const float4*>(X + k_base);
            float4 xh = *reinterpret_cast<device const float4*>(X + k_base + 16u);
            float4 s0 = fma(q0h, xh, q0l * xl);
            float4 s1 = fma(q1h, xh, q1l * xl);
            a0 = fma(d0, (s0.x + s0.y) + (s0.z + s0.w), a0);
            a1 = fma(d1, (s1.x + s1.y) + (s1.z + s1.w), a1);
        } else {
            float s0 = 0.0f, s1 = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                uchar by0 = b0[q_off + j], by1 = b1[q_off + j];
                uint lo = k_base + j, hi = lo + 16u;
                if (lo < in_dim) {
                    float xv = X[lo];
                    s0 = fma(float(int(by0 & 0x0Fu) - 8), xv, s0);
                    s1 = fma(float(int(by1 & 0x0Fu) - 8), xv, s1);
                }
                if (hi < in_dim) {
                    float xv = X[hi];
                    s0 = fma(float(int(by0 >> 4u) - 8), xv, s0);
                    s1 = fma(float(int(by1 >> 4u) - 8), xv, s1);
                }
            }
            a0 = fma(d0, s0, a0);
            a1 = fma(d1, s1, a1);
        }
    }
    return float2(simd_sum(a0), simd_sum(a1));
}

inline float g4_f32_row_dot(device const float* X, device const float* row_ptr, uint in_dim, uint lane) {
    float acc = 0.0f;
    if ((in_dim & 3u) == 0u) {
        uint k4 = in_dim >> 2u;
        device const float4* x4 = reinterpret_cast<device const float4*>(X);
        device const float4* w4 = reinterpret_cast<device const float4*>(row_ptr);
        float4 s4 = float4(0.0f);
        for (uint i = lane; i < k4; i += 32u) { s4 = fma(w4[i], x4[i], s4); }
        acc = (s4.x + s4.y) + (s4.z + s4.w);
    } else {
        for (uint i = lane; i < in_dim; i += 32u) { acc = fma(row_ptr[i], X[i], acc); }
    }
    return simd_sum(acc);
}

inline float g4_f16_row_dot(device const float* X, device const half* row_ptr, uint in_dim, uint lane) {
    float acc = 0.0f;
    if ((in_dim & 3u) == 0u) {
        uint k4 = in_dim >> 2u;
        device const float4* x4 = reinterpret_cast<device const float4*>(X);
        device const half4* w4 = reinterpret_cast<device const half4*>(row_ptr);
        float4 s4 = float4(0.0f);
        for (uint i = lane; i < k4; i += 32u) { s4 = fma(float4(w4[i]), x4[i], s4); }
        acc = (s4.x + s4.y) + (s4.z + s4.w);
    } else {
        for (uint i = lane; i < in_dim; i += 32u) { acc = fma(float(row_ptr[i]), X[i], acc); }
    }
    return simd_sum(acc);
}

inline float2 g4_f16_row_dot2(
    device const float* X,
    device const half* r0,
    device const half* r1,
    uint in_dim,
    uint lane)
{
    if ((in_dim & 3u) == 0u) {
        uint k4 = in_dim >> 2u;
        device const float4* x4 = reinterpret_cast<device const float4*>(X);
        device const half4* w0 = reinterpret_cast<device const half4*>(r0);
        device const half4* w1 = reinterpret_cast<device const half4*>(r1);
        float4 s0 = float4(0.0f), s1 = float4(0.0f);
        for (uint i = lane; i < k4; i += 32u) {
            float4 xv = x4[i];
            s0 = fma(float4(w0[i]), xv, s0);
            s1 = fma(float4(w1[i]), xv, s1);
        }
        return float2(simd_sum((s0.x + s0.y) + (s0.z + s0.w)),
                      simd_sum((s1.x + s1.y) + (s1.z + s1.w)));
    }
    return float2(g4_f16_row_dot(X, r0, in_dim, lane), g4_f16_row_dot(X, r1, in_dim, lane));
}

inline float g4_q8_0_row_dot(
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
        float d = g4_read_f16_le(blk);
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

inline float2 g4_q8_0_row_dot2(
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
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = blk_in_warp; b < blocks; b += 8u) {
        ulong boff = ulong(b) * 34ul;
        device const uchar* b0 = r0 + boff;
        device const uchar* b1 = r1 + boff;
        uint k_base = b * 32u + x_off;
        float d0 = g4_read_f16_le(b0);
        float d1 = g4_read_f16_le(b1);
        if (k_base + 8u <= in_dim) {
            device const float4* xp = reinterpret_cast<device const float4*>(X + k_base);
            float4 xv0 = xp[0], xv1 = xp[1];
            device const packed_char4* q0 = reinterpret_cast<device const packed_char4*>(b0 + q_off);
            device const packed_char4* q1 = reinterpret_cast<device const packed_char4*>(b1 + q_off);
            float4 s0 = fma(float4(char4(q0[1])), xv1, float4(char4(q0[0])) * xv0);
            float4 s1 = fma(float4(char4(q1[1])), xv1, float4(char4(q1[0])) * xv0);
            a0 = fma(d0, (s0.x + s0.y) + (s0.z + s0.w), a0);
            a1 = fma(d1, (s1.x + s1.y) + (s1.z + s1.w), a1);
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
            a0 = fma(d0, s0, a0);
            a1 = fma(d1, s1, a1);
        }
    }
    return float2(simd_sum(a0), simd_sum(a1));
}

inline float g4_q4_k_row_dot(
    device const float* X,
    device const uchar* row_ptr,
    uint blocks,
    uint in_dim,
    uint lane)
{
    float acc = 0.0f;
    for (uint b = 0u; b < blocks; ++b) {
        device const uchar* blk = row_ptr + ulong(b) * 144ul;
        float d = g4_read_f16_le(blk);
        float dmin = g4_read_f16_le(blk + 2u);
        uint sc_lo, sc_hi, m_lo, m_hi;
        g4_unpack_k4_scales(blk, sc_lo, sc_hi, m_lo, m_hi);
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
    return simd_sum(acc);
}

inline float g4_q5_k_row_dot(
    device const float* X,
    device const uchar* row_ptr,
    uint blocks,
    uint in_dim,
    uint lane)
{
    float acc = 0.0f;
    for (uint b = 0u; b < blocks; ++b) {
        device const uchar* blk = row_ptr + ulong(b) * 176ul;
        float d = g4_read_f16_le(blk);
        float dmin = g4_read_f16_le(blk + 2u);
        uint sc_lo, sc_hi, m_lo, m_hi;
        g4_unpack_k4_scales(blk, sc_lo, sc_hi, m_lo, m_hi);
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
    return simd_sum(acc);
}

inline float g4_q6_k_row_dot(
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
        float d = g4_read_f16_le(blk + 208u);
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
    return simd_sum(acc);
}

inline float2 g4_q6_k_row_dot2(
    device const float* X,
    device const uchar* r0,
    device const uchar* r1,
    uint blocks,
    uint in_dim,
    uint lane)
{
    uint is = lane >> 4u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = 0u; b < blocks; ++b) {
        ulong boff = ulong(b) * 210ul;
        device const uchar* blk0 = r0 + boff;
        device const uchar* blk1 = r1 + boff;
        float d0 = g4_read_f16_le(blk0 + 208u);
        float d1 = g4_read_f16_le(blk1 + 208u);
        uint k_base = b * 256u;
        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            uint h_base = k_base + half_idx * 128u;
            uint i0 = h_base + lane;
            uint i1 = i0 + 32u;
            uint i2 = i0 + 64u;
            uint i3 = i0 + 96u;
            float x0 = (i0 < in_dim) ? X[i0] : 0.0f;
            float x1 = (i1 < in_dim) ? X[i1] : 0.0f;
            float x2 = (i2 < in_dim) ? X[i2] : 0.0f;
            float x3 = (i3 < in_dim) ? X[i3] : 0.0f;

            device const uchar* ql0 = blk0 + half_idx * 64u;
            device const uchar* qh0 = blk0 + 128u + half_idx * 32u;
            device const uchar* sc0 = blk0 + 192u + half_idx * 8u;
            uchar l0 = ql0[lane], h0 = ql0[lane + 32u], hb0 = qh0[lane];
            float sub0 = float(as_type<char>(sc0[is + 0u])) * float(int((l0 & 0x0Fu) | (((hb0 >> 0u) & 3u) << 4u)) - 32) * x0;
            sub0 = fma(float(as_type<char>(sc0[is + 2u])) * float(int((h0 & 0x0Fu) | (((hb0 >> 2u) & 3u) << 4u)) - 32), x1, sub0);
            sub0 = fma(float(as_type<char>(sc0[is + 4u])) * float(int((l0 >> 4u)   | (((hb0 >> 4u) & 3u) << 4u)) - 32), x2, sub0);
            sub0 = fma(float(as_type<char>(sc0[is + 6u])) * float(int((h0 >> 4u)   | (((hb0 >> 6u) & 3u) << 4u)) - 32), x3, sub0);
            a0 = fma(d0, sub0, a0);

            device const uchar* ql1 = blk1 + half_idx * 64u;
            device const uchar* qh1 = blk1 + 128u + half_idx * 32u;
            device const uchar* sc1 = blk1 + 192u + half_idx * 8u;
            uchar l1 = ql1[lane], h1 = ql1[lane + 32u], hb1 = qh1[lane];
            float sub1 = float(as_type<char>(sc1[is + 0u])) * float(int((l1 & 0x0Fu) | (((hb1 >> 0u) & 3u) << 4u)) - 32) * x0;
            sub1 = fma(float(as_type<char>(sc1[is + 2u])) * float(int((h1 & 0x0Fu) | (((hb1 >> 2u) & 3u) << 4u)) - 32), x1, sub1);
            sub1 = fma(float(as_type<char>(sc1[is + 4u])) * float(int((l1 >> 4u)   | (((hb1 >> 4u) & 3u) << 4u)) - 32), x2, sub1);
            sub1 = fma(float(as_type<char>(sc1[is + 6u])) * float(int((h1 >> 4u)   | (((hb1 >> 6u) & 3u) << 4u)) - 32), x3, sub1);
            a1 = fma(d1, sub1, a1);
        }
    }
    return float2(simd_sum(a0), simd_sum(a1));
}

// -----------------------------------------------------------------------------
// 2) M=1 GEMV kernels (grid = ceil(out_dim/4), tg = (32, 2, 1))
// -----------------------------------------------------------------------------

kernel void tv_g4_gemv_q4_0(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row0 = (tgid.x * 2u + tptg.y) * 2u;
    if (row0 >= p.out_dim) { return; }
    uint lane = tptg.x;
    ulong rb = ulong(p.blocks_per_row) * 18ul;
    if (row0 + 1u < p.out_dim) {
        device const uchar* r0 = W + ulong(row0) * rb;
        float2 res = g4_q4_0_row_dot2(X, r0, r0 + rb, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) { Out[row0] = res.x; Out[row0 + 1u] = res.y; }
    } else {
        float s = g4_q4_0_row_dot(X, W + ulong(row0) * rb, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) { Out[row0] = s; }
    }
}

kernel void tv_g4_gemv_f16(
    device const float* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row0 = (tgid.x * 2u + tptg.y) * 2u;
    if (row0 >= p.out_dim) { return; }
    uint lane = tptg.x;
    ulong rs = ulong(p.in_dim);
    if (row0 + 1u < p.out_dim) {
        device const half* r0 = W + ulong(row0) * rs;
        float2 res = g4_f16_row_dot2(X, r0, r0 + rs, p.in_dim, lane);
        if (lane == 0u) { Out[row0] = res.x; Out[row0 + 1u] = res.y; }
    } else {
        float s = g4_f16_row_dot(X, W + ulong(row0) * rs, p.in_dim, lane);
        if (lane == 0u) { Out[row0] = s; }
    }
}

kernel void tv_g4_gemv_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row0 = (tgid.x * 2u + tptg.y) * 2u;
    if (row0 >= p.out_dim) { return; }
    uint lane = tptg.x;
    ulong rs = ulong(p.in_dim);
    float s0 = g4_f32_row_dot(X, W + ulong(row0) * rs, p.in_dim, lane);
    if (lane == 0u) { Out[row0] = s0; }
    if (row0 + 1u < p.out_dim) {
        float s1 = g4_f32_row_dot(X, W + ulong(row0 + 1u) * rs, p.in_dim, lane);
        if (lane == 0u) { Out[row0 + 1u] = s1; }
    }
}

kernel void tv_g4_gemv_q8_0(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row0 = (tgid.x * 2u + tptg.y) * 2u;
    if (row0 >= p.out_dim) { return; }
    uint lane = tptg.x;
    ulong rb = ulong(p.blocks_per_row) * 34ul;
    if (row0 + 1u < p.out_dim) {
        device const uchar* r0 = W + ulong(row0) * rb;
        float2 res = g4_q8_0_row_dot2(X, r0, r0 + rb, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) { Out[row0] = res.x; Out[row0 + 1u] = res.y; }
    } else {
        float s = g4_q8_0_row_dot(X, W + ulong(row0) * rb, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) { Out[row0] = s; }
    }
}

kernel void tv_g4_gemv_q4_k(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row0 = (tgid.x * 2u + tptg.y) * 2u;
    if (row0 >= p.out_dim) { return; }
    uint lane = tptg.x;
    ulong rb = ulong(p.blocks_per_row) * 144ul;
    float s0 = g4_q4_k_row_dot(X, W + ulong(row0) * rb, p.blocks_per_row, p.in_dim, lane);
    if (lane == 0u) { Out[row0] = s0; }
    if (row0 + 1u < p.out_dim) {
        float s1 = g4_q4_k_row_dot(X, W + ulong(row0 + 1u) * rb, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) { Out[row0 + 1u] = s1; }
    }
}

kernel void tv_g4_gemv_q5_k(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row0 = (tgid.x * 2u + tptg.y) * 2u;
    if (row0 >= p.out_dim) { return; }
    uint lane = tptg.x;
    ulong rb = ulong(p.blocks_per_row) * 176ul;
    float s0 = g4_q5_k_row_dot(X, W + ulong(row0) * rb, p.blocks_per_row, p.in_dim, lane);
    if (lane == 0u) { Out[row0] = s0; }
    if (row0 + 1u < p.out_dim) {
        float s1 = g4_q5_k_row_dot(X, W + ulong(row0 + 1u) * rb, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) { Out[row0 + 1u] = s1; }
    }
}

kernel void tv_g4_gemv_q6_k(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row0 = (tgid.x * 2u + tptg.y) * 2u;
    if (row0 >= p.out_dim) { return; }
    uint lane = tptg.x;
    ulong rb = ulong(p.blocks_per_row) * 210ul;
    if (row0 + 1u < p.out_dim) {
        device const uchar* r0 = W + ulong(row0) * rb;
        float2 res = g4_q6_k_row_dot2(X, r0, r0 + rb, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) { Out[row0] = res.x; Out[row0 + 1u] = res.y; }
    } else {
        float s = g4_q6_k_row_dot(X, W + ulong(row0) * rb, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) { Out[row0] = s; }
    }
}

// -----------------------------------------------------------------------------
// 3) M=1 Fused FFN Gate+Up GeGLU kernels (grid = ceil(out_dim/2), tg = (32, 2, 1))
// -----------------------------------------------------------------------------

kernel void tv_g4_ffn_geglu_q4_0(
    device const float* X [[buffer(0)]],
    device const uchar* GateW [[buffer(1)]],
    device const uchar* UpW [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant G4GemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    ulong off = ulong(row) * ulong(p.blocks_per_row) * 18ul;
    float2 gu = g4_q4_0_row_dot2(X, GateW + off, UpW + off, p.blocks_per_row, p.in_dim, tptg.x);
    if (tptg.x == 0u) { Out[row] = g4_ffn_act(gu.x, (p.m_tokens & 0x80000000u) != 0u) * gu.y; }
}

kernel void tv_g4_ffn_geglu_q8_0(
    device const float* X [[buffer(0)]],
    device const uchar* GateW [[buffer(1)]],
    device const uchar* UpW [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant G4GemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    ulong off = ulong(row) * ulong(p.blocks_per_row) * 34ul;
    float2 gu = g4_q8_0_row_dot2(X, GateW + off, UpW + off, p.blocks_per_row, p.in_dim, tptg.x);
    if (tptg.x == 0u) { Out[row] = g4_ffn_act(gu.x, (p.m_tokens & 0x80000000u) != 0u) * gu.y; }
}

kernel void tv_g4_ffn_geglu_f16(
    device const float* X [[buffer(0)]],
    device const half* GateW [[buffer(1)]],
    device const half* UpW [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant G4GemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    ulong off = ulong(row) * ulong(p.in_dim);
    float2 gu = g4_f16_row_dot2(X, GateW + off, UpW + off, p.in_dim, tptg.x);
    if (tptg.x == 0u) { Out[row] = g4_ffn_act(gu.x, (p.m_tokens & 0x80000000u) != 0u) * gu.y; }
}

kernel void tv_g4_ffn_geglu_f32(
    device const float* X [[buffer(0)]],
    device const float* GateW [[buffer(1)]],
    device const float* UpW [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant G4GemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    ulong off = ulong(row) * ulong(p.in_dim);
    float g = g4_f32_row_dot(X, GateW + off, p.in_dim, tptg.x);
    float u = g4_f32_row_dot(X, UpW + off, p.in_dim, tptg.x);
    if (tptg.x == 0u) { Out[row] = g4_ffn_act(g, (p.m_tokens & 0x80000000u) != 0u) * u; }
}

kernel void tv_g4_ffn_geglu_q4_k(
    device const float* X [[buffer(0)]],
    device const uchar* GateW [[buffer(1)]],
    device const uchar* UpW [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant G4GemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    ulong off = ulong(row) * ulong(p.blocks_per_row) * 144ul;
    float g = g4_q4_k_row_dot(X, GateW + off, p.blocks_per_row, p.in_dim, tptg.x);
    float u = g4_q4_k_row_dot(X, UpW + off, p.blocks_per_row, p.in_dim, tptg.x);
    if (tptg.x == 0u) { Out[row] = g4_ffn_act(g, (p.m_tokens & 0x80000000u) != 0u) * u; }
}

kernel void tv_g4_ffn_geglu_q5_k(
    device const float* X [[buffer(0)]],
    device const uchar* GateW [[buffer(1)]],
    device const uchar* UpW [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant G4GemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    ulong off = ulong(row) * ulong(p.blocks_per_row) * 176ul;
    float g = g4_q5_k_row_dot(X, GateW + off, p.blocks_per_row, p.in_dim, tptg.x);
    float u = g4_q5_k_row_dot(X, UpW + off, p.blocks_per_row, p.in_dim, tptg.x);
    if (tptg.x == 0u) { Out[row] = g4_ffn_act(g, (p.m_tokens & 0x80000000u) != 0u) * u; }
}

kernel void tv_g4_ffn_geglu_q6_k(
    device const float* X [[buffer(0)]],
    device const uchar* GateW [[buffer(1)]],
    device const uchar* UpW [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant G4GemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    ulong off = ulong(row) * ulong(p.blocks_per_row) * 210ul;
    float2 gu = g4_q6_k_row_dot2(X, GateW + off, UpW + off, p.blocks_per_row, p.in_dim, tptg.x);
    if (tptg.x == 0u) { Out[row] = g4_ffn_act(gu.x, (p.m_tokens & 0x80000000u) != 0u) * gu.y; }
}

// -----------------------------------------------------------------------------
// 4) Batched Prefill GEMM kernels (1 <= m_tokens <= 8, weight read ONCE per chunk!)
//    grid = (ceil(out_dim/2), 1, 1), tg = (32, 2, 1)
// -----------------------------------------------------------------------------

kernel void tv_g4_gemm_m_q4_0(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    uint lane = tptg.x;
    uint m_tok = min(p.m_tokens, 8u);
    uint blk_in_warp = lane >> 2u;
    uint sub_q = lane & 3u;
    uint q_off = 2u + (sub_q << 2u);
    uint x_off = sub_q << 2u;
    device const uchar* row_ptr = W + ulong(row) * ulong(p.blocks_per_row) * 18ul;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ulong in_stride = ulong(p.in_dim);
    for (uint b = blk_in_warp; b < p.blocks_per_row; b += 8u) {
        device const uchar* blk = row_ptr + ulong(b) * 18ul;
        uint k_base = b * 32u + x_off;
        float d = g4_read_f16_le(blk);
        if (k_base + 20u <= p.in_dim) {
            float4 ql, qh;
            g4_q4_unpack4(blk + q_off, ql, qh);
            for (uint m = 0u; m < m_tok; ++m) {
                acc[m] = fma(d, g4_q4_dot8(ql, qh, X + ulong(m) * in_stride + k_base), acc[m]);
            }
        } else {
            for (uint m = 0u; m < m_tok; ++m) {
                device const float* xm = X + ulong(m) * in_stride;
                float sub = 0.0f;
                for (uint j = 0u; j < 4u; ++j) {
                    uchar by = blk[q_off + j];
                    uint lo = k_base + j, hi = lo + 16u;
                    if (lo < p.in_dim) { sub = fma(float(int(by & 0x0Fu) - 8), xm[lo], sub); }
                    if (hi < p.in_dim) { sub = fma(float(int(by >> 4u) - 8), xm[hi], sub); }
                }
                acc[m] = fma(d, sub, acc[m]);
            }
        }
    }
    ulong out_stride = ulong(p.out_dim);
    for (uint m = 0u; m < m_tok; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0u) { Out[ulong(m) * out_stride + row] = s; }
    }
}

kernel void tv_g4_ffn_geglu_m_q4_0(
    device const float* X [[buffer(0)]],
    device const uchar* GateW [[buffer(1)]],
    device const uchar* UpW [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant G4GemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    uint lane = tptg.x;
    bool swiglu = (p.m_tokens & 0x80000000u) != 0u;
    uint m_tok = min(p.m_tokens & 0x7FFFFFFFu, 8u);
    uint blk_in_warp = lane >> 2u;
    uint sub_q = lane & 3u;
    uint q_off = 2u + (sub_q << 2u);
    uint x_off = sub_q << 2u;
    ulong row_off = ulong(row) * ulong(p.blocks_per_row) * 18ul;
    device const uchar* g_ptr = GateW + row_off;
    device const uchar* u_ptr = UpW + row_off;
    float ga[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float ua[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ulong in_stride = ulong(p.in_dim);
    for (uint b = blk_in_warp; b < p.blocks_per_row; b += 8u) {
        ulong boff = ulong(b) * 18ul;
        device const uchar* gb = g_ptr + boff;
        device const uchar* ub = u_ptr + boff;
        uint k_base = b * 32u + x_off;
        float gd = g4_read_f16_le(gb);
        float ud = g4_read_f16_le(ub);
        if (k_base + 20u <= p.in_dim) {
            float4 gql, gqh, uql, uqh;
            g4_q4_unpack4(gb + q_off, gql, gqh);
            g4_q4_unpack4(ub + q_off, uql, uqh);
            for (uint m = 0u; m < m_tok; ++m) {
                device const float* xp = X + ulong(m) * in_stride + k_base;
                float4 xl = *reinterpret_cast<device const float4*>(xp);
                float4 xh = *reinterpret_cast<device const float4*>(xp + 16u);
                float4 gs = fma(gqh, xh, gql * xl);
                float4 us = fma(uqh, xh, uql * xl);
                ga[m] = fma(gd, (gs.x + gs.y) + (gs.z + gs.w), ga[m]);
                ua[m] = fma(ud, (us.x + us.y) + (us.z + us.w), ua[m]);
            }
        } else {
            for (uint m = 0u; m < m_tok; ++m) {
                device const float* xm = X + ulong(m) * in_stride;
                float sg = 0.0f, su = 0.0f;
                for (uint j = 0u; j < 4u; ++j) {
                    uchar gby = gb[q_off + j], uby = ub[q_off + j];
                    uint lo = k_base + j, hi = lo + 16u;
                    if (lo < p.in_dim) {
                        float xv = xm[lo];
                        sg = fma(float(int(gby & 0x0Fu) - 8), xv, sg);
                        su = fma(float(int(uby & 0x0Fu) - 8), xv, su);
                    }
                    if (hi < p.in_dim) {
                        float xv = xm[hi];
                        sg = fma(float(int(gby >> 4u) - 8), xv, sg);
                        su = fma(float(int(uby >> 4u) - 8), xv, su);
                    }
                }
                ga[m] = fma(gd, sg, ga[m]);
                ua[m] = fma(ud, su, ua[m]);
            }
        }
    }
    ulong out_stride = ulong(p.out_dim);
    for (uint m = 0u; m < m_tok; ++m) {
        float g = simd_sum(ga[m]);
        float u = simd_sum(ua[m]);
        if (lane == 0u) { Out[ulong(m) * out_stride + row] = g4_ffn_act(g, swiglu) * u; }
    }
}

kernel void tv_g4_gemm_m_f16(
    device const float* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    uint lane = tptg.x;
    uint m_tok = min(p.m_tokens, 8u);
    device const half* row_ptr = W + ulong(row) * ulong(p.in_dim);
    ulong in_stride = ulong(p.in_dim);
    ulong out_stride = ulong(p.out_dim);
    if ((p.in_dim & 3u) == 0u) {
        uint k4 = p.in_dim >> 2u;
        device const half4* w4 = reinterpret_cast<device const half4*>(row_ptr);
        float4 acc[8];
        for (uint m = 0u; m < m_tok; ++m) { acc[m] = float4(0.0f); }
        for (uint i = lane; i < k4; i += 32u) {
            float4 wv = float4(w4[i]);
            for (uint m = 0u; m < m_tok; ++m) {
                device const float4* x4 = reinterpret_cast<device const float4*>(X + ulong(m) * in_stride);
                acc[m] = fma(wv, x4[i], acc[m]);
            }
        }
        for (uint m = 0u; m < m_tok; ++m) {
            float s = simd_sum((acc[m].x + acc[m].y) + (acc[m].z + acc[m].w));
            if (lane == 0u) { Out[ulong(m) * out_stride + row] = s; }
        }
    } else {
        for (uint m = 0u; m < m_tok; ++m) {
            float s = g4_f16_row_dot(X + ulong(m) * in_stride, row_ptr, p.in_dim, lane);
            if (lane == 0u) { Out[ulong(m) * out_stride + row] = s; }
        }
    }
}

kernel void tv_g4_gemm_m_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    uint lane = tptg.x;
    uint m_tok = min(p.m_tokens, 8u);
    device const float* row_ptr = W + ulong(row) * ulong(p.in_dim);
    ulong in_stride = ulong(p.in_dim);
    ulong out_stride = ulong(p.out_dim);
    for (uint m = 0u; m < m_tok; ++m) {
        float s = g4_f32_row_dot(X + ulong(m) * in_stride, row_ptr, p.in_dim, lane);
        if (lane == 0u) { Out[ulong(m) * out_stride + row] = s; }
    }
}

kernel void tv_g4_gemm_m_q8_0(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    uint lane = tptg.x;
    uint m_tok = min(p.m_tokens, 8u);
    device const uchar* row_ptr = W + ulong(row) * ulong(p.blocks_per_row) * 34ul;
    ulong in_stride = ulong(p.in_dim);
    ulong out_stride = ulong(p.out_dim);
    for (uint m = 0u; m < m_tok; ++m) {
        float s = g4_q8_0_row_dot(X + ulong(m) * in_stride, row_ptr, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) { Out[ulong(m) * out_stride + row] = s; }
    }
}

kernel void tv_g4_gemm_m_q4_k(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    uint lane = tptg.x;
    uint m_tok = min(p.m_tokens, 8u);
    device const uchar* row_ptr = W + ulong(row) * ulong(p.blocks_per_row) * 144ul;
    ulong in_stride = ulong(p.in_dim);
    ulong out_stride = ulong(p.out_dim);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint b = 0u; b < p.blocks_per_row; ++b) {
        device const uchar* blk = row_ptr + ulong(b) * 144ul;
        float d = g4_read_f16_le(blk);
        float dmin = g4_read_f16_le(blk + 2u);
        uint sc_lo, sc_hi, m_lo, m_hi;
        g4_unpack_k4_scales(blk, sc_lo, sc_hi, m_lo, m_hi);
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
            float w_lo = fma(d1, float(q & 0x0Fu), -min1);
            float w_hi = fma(d2, float(q >> 4u), -min2);
            uint idx_lo = k_base + chunk * 64u + lane;
            uint idx_hi = idx_lo + 32u;
            if (idx_hi < p.in_dim) {
                for (uint m = 0u; m < m_tok; ++m) {
                    device const float* xm = X + ulong(m) * in_stride;
                    acc[m] = fma(w_lo, xm[idx_lo], fma(w_hi, xm[idx_hi], acc[m]));
                }
            } else {
                for (uint m = 0u; m < m_tok; ++m) {
                    device const float* xm = X + ulong(m) * in_stride;
                    if (idx_lo < p.in_dim) { acc[m] = fma(w_lo, xm[idx_lo], acc[m]); }
                    if (idx_hi < p.in_dim) { acc[m] = fma(w_hi, xm[idx_hi], acc[m]); }
                }
            }
        }
    }
    for (uint m = 0u; m < m_tok; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0u) { Out[ulong(m) * out_stride + row] = s; }
    }
}

kernel void tv_g4_gemm_m_q5_k(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    uint lane = tptg.x;
    uint m_tok = min(p.m_tokens, 8u);
    device const uchar* row_ptr = W + ulong(row) * ulong(p.blocks_per_row) * 176ul;
    ulong in_stride = ulong(p.in_dim);
    ulong out_stride = ulong(p.out_dim);
    for (uint m = 0u; m < m_tok; ++m) {
        float s = g4_q5_k_row_dot(X + ulong(m) * in_stride, row_ptr, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) { Out[ulong(m) * out_stride + row] = s; }
    }
}

kernel void tv_g4_gemm_m_q6_k(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    uint lane = tptg.x;
    uint is = lane >> 4u;
    uint m_tok = min(p.m_tokens, 8u);
    device const uchar* row_ptr = W + ulong(row) * ulong(p.blocks_per_row) * 210ul;
    ulong in_stride = ulong(p.in_dim);
    ulong out_stride = ulong(p.out_dim);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint b = 0u; b < p.blocks_per_row; ++b) {
        device const uchar* blk = row_ptr + ulong(b) * 210ul;
        device const uchar* ql_all = blk;
        device const uchar* qh_all = blk + 128u;
        device const uchar* sc_all = blk + 192u;
        float d = g4_read_f16_le(blk + 208u);
        uint k_base = b * 256u;
        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            device const uchar* ql = ql_all + half_idx * 64u;
            device const uchar* qh = qh_all + half_idx * 32u;
            device const uchar* sc = sc_all + half_idx * 8u;
            uint h_base = k_base + half_idx * 128u;
            uchar ql_lo = ql[lane];
            uchar ql_hi = ql[lane + 32u];
            uchar qh_b = qh[lane];
            float w0 = d * float(as_type<char>(sc[is + 0u])) * float(int((ql_lo & 0x0Fu) | (((qh_b >> 0u) & 3u) << 4u)) - 32);
            float w1 = d * float(as_type<char>(sc[is + 2u])) * float(int((ql_hi & 0x0Fu) | (((qh_b >> 2u) & 3u) << 4u)) - 32);
            float w2 = d * float(as_type<char>(sc[is + 4u])) * float(int((ql_lo >> 4u)   | (((qh_b >> 4u) & 3u) << 4u)) - 32);
            float w3 = d * float(as_type<char>(sc[is + 6u])) * float(int((ql_hi >> 4u)   | (((qh_b >> 6u) & 3u) << 4u)) - 32);
            uint i0 = h_base + lane, i1 = i0 + 32u, i2 = i0 + 64u, i3 = i0 + 96u;
            if (i3 < p.in_dim) {
                for (uint m = 0u; m < m_tok; ++m) {
                    device const float* xm = X + ulong(m) * in_stride;
                    acc[m] = fma(w0, xm[i0], fma(w1, xm[i1], fma(w2, xm[i2], fma(w3, xm[i3], acc[m]))));
                }
            } else {
                for (uint m = 0u; m < m_tok; ++m) {
                    device const float* xm = X + ulong(m) * in_stride;
                    if (i0 < p.in_dim) { acc[m] = fma(w0, xm[i0], acc[m]); }
                    if (i1 < p.in_dim) { acc[m] = fma(w1, xm[i1], acc[m]); }
                    if (i2 < p.in_dim) { acc[m] = fma(w2, xm[i2], acc[m]); }
                    if (i3 < p.in_dim) { acc[m] = fma(w3, xm[i3], acc[m]); }
                }
            }
        }
    }
    for (uint m = 0u; m < m_tok; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0u) { Out[ulong(m) * out_stride + row] = s; }
    }
}

// -----------------------------------------------------------------------------
// 5) GPU Token Embedding Lookup (dequantizes row(s) of resident token_embd * scale)
//    grid = (ceil(hidden_dim/256), m_tokens, 1), tg = (256, 1, 1)
// -----------------------------------------------------------------------------

kernel void tv_g4_embed_f32(
    device const uchar* Table [[buffer(0)]],
    device const uint* TokenIds [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4EmbedParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= p.hidden_dim || m >= p.m_tokens) { return; }
    device const float* tbl = reinterpret_cast<device const float*>(Table);
    ulong row = ulong(TokenIds[m]);
    Out[ulong(m) * ulong(p.hidden_dim) + d] = tbl[row * ulong(p.hidden_dim) + d] * p.scale;
}

kernel void tv_g4_embed_f16(
    device const uchar* Table [[buffer(0)]],
    device const uint* TokenIds [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4EmbedParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= p.hidden_dim || m >= p.m_tokens) { return; }
    device const half* tbl = reinterpret_cast<device const half*>(Table);
    ulong row = ulong(TokenIds[m]);
    Out[ulong(m) * ulong(p.hidden_dim) + d] = float(tbl[row * ulong(p.hidden_dim) + d]) * p.scale;
}

kernel void tv_g4_embed_q4_0(
    device const uchar* Table [[buffer(0)]],
    device const uint* TokenIds [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4EmbedParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= p.hidden_dim || m >= p.m_tokens) { return; }
    ulong rb = ulong(p.blocks_per_row) * 18ul;
    device const uchar* blk = Table + ulong(TokenIds[m]) * rb + ulong(d >> 5u) * 18ul;
    uint r = d & 31u;
    float sc = g4_read_f16_le(blk);
    uchar by = blk[2u + (r & 15u)];
    int q = (r < 16u) ? (int(by & 0x0Fu) - 8) : (int(by >> 4u) - 8);
    Out[ulong(m) * ulong(p.hidden_dim) + d] = sc * float(q) * p.scale;
}

kernel void tv_g4_embed_q8_0(
    device const uchar* Table [[buffer(0)]],
    device const uint* TokenIds [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4EmbedParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= p.hidden_dim || m >= p.m_tokens) { return; }
    ulong rb = ulong(p.blocks_per_row) * 34ul;
    device const uchar* blk = Table + ulong(TokenIds[m]) * rb + ulong(d >> 5u) * 34ul;
    float sc = g4_read_f16_le(blk);
    float q = float(as_type<char>(blk[2u + (d & 31u)]));
    Out[ulong(m) * ulong(p.hidden_dim) + d] = sc * q * p.scale;
}

kernel void tv_g4_embed_q4_k(
    device const uchar* Table [[buffer(0)]],
    device const uint* TokenIds [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4EmbedParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= p.hidden_dim || m >= p.m_tokens) { return; }
    ulong rb = ulong(p.blocks_per_row) * 144ul;
    device const uchar* blk = Table + ulong(TokenIds[m]) * rb + ulong(d >> 8u) * 144ul;
    uint r = d & 255u;
    uint chunk = r >> 6u;
    uint sub = (r >> 5u) & 1u;
    uint l = r & 31u;
    float d_val = g4_read_f16_le(blk);
    float dmin = g4_read_f16_le(blk + 2u);
    uint sc_lo, sc_hi, m_lo, m_hi;
    g4_unpack_k4_scales(blk, sc_lo, sc_hi, m_lo, m_hi);
    uint sc_w = (chunk < 2u) ? sc_lo : sc_hi;
    uint m_w  = (chunk < 2u) ? m_lo  : m_hi;
    uint sh = ((chunk & 1u) * 2u + sub) * 8u;
    float sc = d_val * float((sc_w >> sh) & 0xFFu);
    float mn = dmin * float((m_w >> sh) & 0xFFu);
    uchar qb = blk[16u + chunk * 32u + l];
    float q = float((sub == 0u) ? (qb & 0x0Fu) : (qb >> 4u));
    Out[ulong(m) * ulong(p.hidden_dim) + d] = fma(sc, q, -mn) * p.scale;
}

kernel void tv_g4_embed_q5_k(
    device const uchar* Table [[buffer(0)]],
    device const uint* TokenIds [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4EmbedParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= p.hidden_dim || m >= p.m_tokens) { return; }
    ulong rb = ulong(p.blocks_per_row) * 176ul;
    device const uchar* blk = Table + ulong(TokenIds[m]) * rb + ulong(d >> 8u) * 176ul;
    uint r = d & 255u;
    uint chunk = r >> 6u;
    uint sub = (r >> 5u) & 1u;
    uint l = r & 31u;
    float d_val = g4_read_f16_le(blk);
    float dmin = g4_read_f16_le(blk + 2u);
    uint sc_lo, sc_hi, m_lo, m_hi;
    g4_unpack_k4_scales(blk, sc_lo, sc_hi, m_lo, m_hi);
    uint sc_w = (chunk < 2u) ? sc_lo : sc_hi;
    uint m_w  = (chunk < 2u) ? m_lo  : m_hi;
    uint sh = ((chunk & 1u) * 2u + sub) * 8u;
    float sc = d_val * float((sc_w >> sh) & 0xFFu);
    float mn = dmin * float((m_w >> sh) & 0xFFu);
    uchar qh_b = blk[16u + l];
    uchar qb = blk[48u + chunk * 32u + l];
    uint bit = 1u << (chunk * 2u + sub);
    float q = float(((sub == 0u) ? (qb & 0x0Fu) : (qb >> 4u)) + (((qh_b & bit) != 0u) ? 16u : 0u));
    Out[ulong(m) * ulong(p.hidden_dim) + d] = fma(sc, q, -mn) * p.scale;
}

kernel void tv_g4_embed_q6_k(
    device const uchar* Table [[buffer(0)]],
    device const uint* TokenIds [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4EmbedParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= p.hidden_dim || m >= p.m_tokens) { return; }
    ulong rb = ulong(p.blocks_per_row) * 210ul;
    device const uchar* blk = Table + ulong(TokenIds[m]) * rb + ulong(d >> 8u) * 210ul;
    uint off = d & 255u;
    uint half_idx = off >> 7u;
    uint rem = off & 127u;
    uint qg = rem >> 5u;
    uint l = rem & 31u;
    uint is = l >> 4u;
    device const uchar* ql = blk + half_idx * 64u;
    device const uchar* qh = blk + 128u + half_idx * 32u;
    device const uchar* sc = blk + 192u + half_idx * 8u;
    float d_val = g4_read_f16_le(blk + 208u);
    uchar hb = qh[l];
    int q;
    float s;
    if (qg == 0u) {
        q = int((ql[l] & 0x0Fu) | (((hb >> 0u) & 3u) << 4u)) - 32;
        s = float(as_type<char>(sc[is + 0u]));
    } else if (qg == 1u) {
        q = int((ql[l + 32u] & 0x0Fu) | (((hb >> 2u) & 3u) << 4u)) - 32;
        s = float(as_type<char>(sc[is + 2u]));
    } else if (qg == 2u) {
        q = int((ql[l] >> 4u) | (((hb >> 4u) & 3u) << 4u)) - 32;
        s = float(as_type<char>(sc[is + 4u]));
    } else {
        q = int((ql[l + 32u] >> 4u) | (((hb >> 6u) & 3u) << 4u)) - 32;
        s = float(as_type<char>(sc[is + 6u]));
    }
    Out[ulong(m) * ulong(p.hidden_dim) + d] = d_val * s * float(q) * p.scale;
}

// -----------------------------------------------------------------------------
// 6) PLE Init, RMSNorm, Residual Add + Scale, GeGLU PLE Gate
// -----------------------------------------------------------------------------

// grid = (num_layers, m_tokens, 1), tg = (256, 1, 1)
kernel void tv_g4_ple_norm_add(
    device const float* PleProj [[buffer(0)]],
    device const float* PleTok [[buffer(1)]],
    device const float* ProjNorm [[buffer(2)]],
    device float* InpPle [[buffer(3)]],
    constant G4PleInitParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint2 tg_dims [[threads_per_threadgroup]])
{
    uint tid = tptg.x;
    uint tg_size = tg_dims.x;
    uint l = tgid.x, m = tgid.y;
    if (l >= p.num_layers || m >= p.m_tokens) { return; }
    ulong base = (ulong(m) * ulong(p.num_layers) + ulong(l)) * ulong(p.ple_dim);
    threadgroup float tg_red[256];
    float sq = 0.0f;
    for (uint i = tid; i < p.ple_dim; i += tg_size) {
        float v = PleProj[base + i];
        sq = fma(v, v, sq);
    }
    tg_red[tid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = rsqrt(tg_red[0] / float(p.ple_dim) + p.proj_eps);
    for (uint i = tid; i < p.ple_dim; i += tg_size) {
        float proj_v = PleProj[base + i] * inv_rms * ProjNorm[i] * p.proj_scale;
        float tok_v = PleTok[base + i] * p.tok_scale;
        InpPle[base + i] = proj_v + tok_v;
    }
}

// grid = (m_tokens, 1, 1), tg = (256, 1, 1)
kernel void tv_g4_rmsnorm(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4NormParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (tgid >= p.m_tokens) { return; }
    ulong base = ulong(tgid) * ulong(p.dim);
    threadgroup float tg_red[256];
    float sq = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) {
        float v = X[base + i];
        sq = fma(v, v, sq);
    }
    tg_red[tid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = rsqrt(tg_red[0] / float(p.dim) + p.eps);
    for (uint i = tid; i < p.dim; i += tg_size) {
        Out[base + i] = X[base + i] * inv_rms * W[i];
    }
}

// Fuses post-branch RMSNorm + residual add + optional layer_output_scale:
// H[m, i] = (H[m, i] + rms_norm(Branch[m], W, eps)[i]) * p.out_scale
// grid = (m_tokens, 1, 1), tg = (256, 1, 1)
kernel void tv_g4_rmsnorm_residual_add_scale(
    device float* H [[buffer(0)]],
    device const float* Branch [[buffer(1)]],
    device const float* W [[buffer(2)]],
    constant G4NormParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (tgid >= p.m_tokens) { return; }
    ulong base = ulong(tgid) * ulong(p.dim);
    float sc = p.out_scale;
    if (p.eps < 0.0f) {
        for (uint i = tid; i < p.dim; i += tg_size) {
            H[base + i] = (H[base + i] + Branch[base + i]) * sc;
        }
        return;
    }
    threadgroup float tg_red[256];
    float sq = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) {
        float v = Branch[base + i];
        sq = fma(v, v, sq);
    }
    tg_red[tid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = rsqrt(tg_red[0] / float(p.dim) + p.eps);
    for (uint i = tid; i < p.dim; i += tg_size) {
        float normed = Branch[base + i] * inv_rms * W[i];
        H[base + i] = (H[base + i] + normed) * sc;
    }
}

// Elementwise gate_out[m, i] = gelu_tanh(gate_out[m, i]) * InpPle[(m * num_layers + layer_idx) * ple_dim + i]
// grid = (ceil(ple_dim/256), m_tokens, 1), tg = (256, 1, 1)
kernel void tv_g4_geglu_mul_ple(
    device float* GateOut [[buffer(0)]],
    device const float* InpPle [[buffer(1)]],
    constant G4PleGateParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x, m = gid.y;
    if (i >= p.ple_dim || m >= p.m_tokens) { return; }
    ulong g_idx = ulong(m) * ulong(p.ple_dim) + i;
    ulong ple_idx = (ulong(m) * ulong(p.num_layers) + ulong(p.layer_idx)) * ulong(p.ple_dim) + i;
    GateOut[g_idx] = g4_gelu_tanh(GateOut[g_idx]) * InpPle[ple_idx];
}

// Elementwise GeGLU/SwiGLU for non-Q4_0 batched prefill fallback (_pad0 != 0 selects SiLU).
kernel void tv_g4_geglu_mul(
    device float* Gate [[buffer(0)]],
    device const float* Up [[buffer(1)]],
    constant G4VecParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count) { return; }
    Gate[gid] = g4_ffn_act(Gate[gid], p._pad0 != 0u) * Up[gid];
}

// -----------------------------------------------------------------------------
// 7) Per-head Q/K/V RMSNorm + NEOX split-half RoPE + KV Cache Store
//    grid = (num_q_heads + (owns_kv ? num_kv_heads : 0), m_tokens, 1), tg = (256, 1, 1)
// -----------------------------------------------------------------------------

kernel void tv_g4_qkv_norm_rope_kv_store(
    device const float* QCur [[buffer(0)]],
    device const float* KCur [[buffer(1)]],
    device const float* VCur [[buffer(2)]],
    device const float* QNorm [[buffer(3)]],
    device const float* KNorm [[buffer(4)]],
    device const float* InvFreqs [[buffer(5)]],
    device float* QRot [[buffer(6)]],
    device half* KCache [[buffer(7)]],
    device half* VCache [[buffer(8)]],
    constant G4QkvRopeParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint2 tg_dims [[threads_per_threadgroup]])
{
    uint tid = tptg.x;
    uint tg_size = tg_dims.x;
    uint h_idx = tgid.x;
    uint m = tgid.y;
    if (m >= p.m_tokens) { return; }
    uint hd = p.head_dim;
    uint half_hd = hd >> 1u;
    uint pos = p.start_pos + m;

    threadgroup float tg_vec[512];
    threadgroup float tg_red[256];

    bool use_v_norm = (p.flags & 1u) != 0u;
    bool qk_norm_after_rope = (p.flags & 2u) != 0u;

    if (h_idx < p.num_q_heads) {
        ulong q_base = (ulong(m) * ulong(p.num_q_heads) + ulong(h_idx)) * ulong(hd);
        if (qk_norm_after_rope) {
            for (uint d = tid; d < hd; d += tg_size) { tg_vec[d] = QCur[q_base + d]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < half_hd; i += tg_size) {
                float angle = float(pos) * InvFreqs[i];
                float cs = cos(angle), sn = sin(angle);
                float x0 = tg_vec[i], x1 = tg_vec[i + half_hd];
                tg_vec[i] = fma(x0, cs, -x1 * sn);
                tg_vec[i + half_hd] = fma(x0, sn, x1 * cs);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sq = 0.0f;
            for (uint d = tid; d < hd; d += tg_size) {
                float v = tg_vec[d];
                sq = fma(v, v, sq);
            }
            tg_red[tid] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
                if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            float inv_rms = rsqrt(tg_red[0] / float(hd) + p.eps);
            for (uint d = tid; d < hd; d += tg_size) {
                QRot[q_base + d] = tg_vec[d] * inv_rms * QNorm[d];
            }
        } else {
            float sq = 0.0f;
            for (uint d = tid; d < hd; d += tg_size) {
                float v = QCur[q_base + d];
                tg_vec[d] = v;
                sq = fma(v, v, sq);
            }
            tg_red[tid] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
                if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            float inv_rms = rsqrt(tg_red[0] / float(hd) + p.eps);
            for (uint d = tid; d < hd; d += tg_size) {
                tg_vec[d] = tg_vec[d] * inv_rms * QNorm[d];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < half_hd; i += tg_size) {
                float angle = float(pos) * InvFreqs[i];
                float cs = cos(angle), sn = sin(angle);
                float x0 = tg_vec[i];
                float x1 = tg_vec[i + half_hd];
                QRot[q_base + i] = fma(x0, cs, -x1 * sn);
                QRot[q_base + i + half_hd] = fma(x0, sn, x1 * cs);
            }
        }
    } else if (p.owns_kv != 0u && h_idx < p.num_q_heads + p.num_kv_heads) {
        uint kvh = h_idx - p.num_q_heads;
        ulong kv_in_base = (ulong(m) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(hd);
        uint slot = (p.is_swa != 0u) ? (pos % p.kv_cap) : pos;
        ulong cache_base = (ulong(kvh) * ulong(p.kv_cap) + ulong(slot)) * ulong(hd);

        // K: weighted RMSNorm + NEOX RoPE (or RoPE -> RMSNorm when qk_norm_after_rope) -> KCache
        if (qk_norm_after_rope) {
            for (uint d = tid; d < hd; d += tg_size) { tg_vec[d] = KCur[kv_in_base + d]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < half_hd; i += tg_size) {
                float angle = float(pos) * InvFreqs[i];
                float cs = cos(angle), sn = sin(angle);
                float x0 = tg_vec[i], x1 = tg_vec[i + half_hd];
                tg_vec[i] = fma(x0, cs, -x1 * sn);
                tg_vec[i + half_hd] = fma(x0, sn, x1 * cs);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sq_k = 0.0f;
            for (uint d = tid; d < hd; d += tg_size) {
                float v = tg_vec[d];
                sq_k = fma(v, v, sq_k);
            }
            tg_red[tid] = sq_k;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
                if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            float inv_rms_k = rsqrt(tg_red[0] / float(hd) + p.eps);
            for (uint d = tid; d < hd; d += tg_size) {
                KCache[cache_base + d] = half(tg_vec[d] * inv_rms_k * KNorm[d]);
            }
        } else {
            float sq_k = 0.0f;
            for (uint d = tid; d < hd; d += tg_size) {
                float v = KCur[kv_in_base + d];
                tg_vec[d] = v;
                sq_k = fma(v, v, sq_k);
            }
            tg_red[tid] = sq_k;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
                if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            float inv_rms_k = rsqrt(tg_red[0] / float(hd) + p.eps);
            for (uint d = tid; d < hd; d += tg_size) {
                tg_vec[d] = tg_vec[d] * inv_rms_k * KNorm[d];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < half_hd; i += tg_size) {
                float angle = float(pos) * InvFreqs[i];
                float cs = cos(angle), sn = sin(angle);
                float x0 = tg_vec[i];
                float x1 = tg_vec[i + half_hd];
                KCache[cache_base + i] = half(fma(x0, cs, -x1 * sn));
                KCache[cache_base + i + half_hd] = half(fma(x0, sn, x1 * cs));
            }
        }

        // V: optional weightless RMSNorm (Gemma 4 only) -> VCache
        if (use_v_norm) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sq_v = 0.0f;
            for (uint d = tid; d < hd; d += tg_size) {
                float v = VCur[kv_in_base + d];
                tg_vec[d] = v;
                sq_v = fma(v, v, sq_v);
            }
            tg_red[tid] = sq_v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
                if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            float inv_rms_v = rsqrt(tg_red[0] / float(hd) + p.eps);
            for (uint d = tid; d < hd; d += tg_size) {
                VCache[cache_base + d] = half(tg_vec[d] * inv_rms_v);
            }
        } else {
            for (uint d = tid; d < hd; d += tg_size) {
                VCache[cache_base + d] = half(VCur[kv_in_base + d]);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 8) Scale-1.0 GQA Attention (SWA ring-buffer + Global linear, M=1..8 & Split-KV)
//    grid = (num_q_heads, m_tokens, 1), tg = (128, 1, 1)
// -----------------------------------------------------------------------------

kernel void tv_g4_attn_decode(
    device const float* QRot [[buffer(0)]],
    device const half* KCache [[buffer(1)]],
    device const half* VCache [[buffer(2)]],
    device float* AttnCtx [[buffer(3)]],
    constant G4AttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint tid = tptg.x;
    uint qh = tgid.x;
    uint m = tgid.y;
    if (qh >= p.num_q_heads || m >= p.m_tokens) { return; }
    uint hd = p.head_dim;
    uint gqa = max(p.num_q_heads / p.num_kv_heads, 1u);
    uint kvh = min(qh / gqa, p.num_kv_heads - 1u);
    uint pos = p.start_pos + m;
    uint win_start = (p.is_swa != 0u && pos + 1u > p.sliding_window)
        ? (pos + 1u - p.sliding_window) : 0u;
    uint seq_count = pos + 1u - win_start;

    threadgroup float tg_q[512];
    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_o[4 * 512];

    ulong q_base = (ulong(m) * ulong(p.num_q_heads) + ulong(qh)) * ulong(hd);
    for (uint d = tid; d < hd; d += 128u) { tg_q[d] = QRot[q_base + d]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint ob = sg * 512u;
    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    ulong kv_head_base = ulong(kvh) * ulong(p.kv_cap) * ulong(hd);

    if ((hd & 3u) == 0u && hd <= 512u) {
        uint hd4 = hd >> 2u;
        float4 qv[4];
        float4 ov[4];
        bool hv[4];
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            uint idx4 = lane + c * 32u;
            hv[c] = idx4 < hd4;
            uint d0 = idx4 << 2u;
            qv[c] = hv[c] ? float4(tg_q[d0], tg_q[d0 + 1u], tg_q[d0 + 2u], tg_q[d0 + 3u]) : float4(0.0f);
            ov[c] = float4(0.0f);
        }
        for (uint idx = sg; idx < seq_count; idx += 4u) {
            uint t_log = win_start + idx;
            uint slot = (p.is_swa != 0u) ? (t_log % p.kv_cap) : t_log;
            ulong row_off = kv_head_base + ulong(slot) * ulong(hd);
            device const half4* kp = (device const half4*)(KCache + row_off);
            device const half4* vp = (device const half4*)(VCache + row_off);
            float4 d4 = float4(0.0f);
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                if (hv[c]) { d4 = fma(qv[c], float4(kp[lane + c * 32u]), d4); }
            }
            float score = simd_sum((d4.x + d4.y) + (d4.z + d4.w)) * p.attn_scale;
            float m_new = max(m_sg, score);
            float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
            float beta = exp(score - m_new);
            l_sg = l_sg * alpha + beta;
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                if (hv[c]) { ov[c] = fma(float4(beta), float4(vp[lane + c * 32u]), ov[c] * alpha); }
            }
            m_sg = m_new;
        }
        if (lane == 0u) { tg_m[sg] = m_sg; tg_l[sg] = l_sg; }
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            if (hv[c]) {
                uint d0 = (lane + c * 32u) << 2u;
                tg_o[ob + d0] = ov[c].x;
                tg_o[ob + d0 + 1u] = ov[c].y;
                tg_o[ob + d0 + 2u] = ov[c].z;
                tg_o[ob + d0 + 3u] = ov[c].w;
            }
        }
    } else {
        uint chunks = (hd + 31u) >> 5u;
        float o_sg[16];
        for (uint c = 0u; c < 16u; ++c) { o_sg[c] = 0.0f; }
        for (uint idx = sg; idx < seq_count; idx += 4u) {
            uint t_log = win_start + idx;
            uint slot = (p.is_swa != 0u) ? (t_log % p.kv_cap) : t_log;
            ulong row_off = kv_head_base + ulong(slot) * ulong(hd);
            float dot = 0.0f;
            for (uint c = 0u; c < chunks; ++c) {
                uint d = lane + c * 32u;
                if (d < hd) { dot = fma(tg_q[d], float(KCache[row_off + d]), dot); }
            }
            float score = simd_sum(dot) * p.attn_scale;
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
        for (uint s = 0u; s < 4u; ++s) { acc = fma(w_s[s], tg_o[s * 512u + d], acc); }
        AttnCtx[q_base + d] = acc * inv_denom;
    }
}

// Split-KV Stage 1 for long Global context (M=1, seq_len >= 1024).
// grid = (num_q_heads, num_splits, 1), tg = (128, 1, 1)
kernel void tv_g4_attn_splitkv_stage1(
    device const float* QRot [[buffer(0)]],
    device const half* KCache [[buffer(1)]],
    device const half* VCache [[buffer(2)]],
    device float* SplitM [[buffer(3)]],
    device float* SplitL [[buffer(4)]],
    device float* SplitO [[buffer(5)]],
    constant G4AttnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint tid = tptg.x;
    uint qh = tgid.x;
    uint sp = tgid.y;
    if (qh >= p.num_q_heads || sp >= p.num_splits) { return; }
    uint hd = p.head_dim;
    uint gqa = max(p.num_q_heads / p.num_kv_heads, 1u);
    uint kvh = min(qh / gqa, p.num_kv_heads - 1u);
    uint seq_len = p.start_pos + 1u;
    uint chunk = (seq_len + p.num_splits - 1u) / p.num_splits;
    uint t_beg = sp * chunk;
    uint t_end = min(t_beg + chunk, seq_len);
    uint part_idx = qh * p.num_splits + sp;
    if (t_beg >= t_end) {
        if (tid == 0u) { SplitM[part_idx] = -INFINITY; SplitL[part_idx] = 0.0f; }
        return;
    }

    threadgroup float tg_q[512], tg_m[4], tg_l[4], tg_o[4 * 512];
    for (uint d = tid; d < hd; d += 128u) { tg_q[d] = QRot[qh * hd + d]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg = tid >> 5u, lane = tid & 31u, ob = sg * 512u;
    float m_sg = -INFINITY, l_sg = 0.0f;
    ulong kv_head_base = ulong(kvh) * ulong(p.kv_cap) * ulong(hd);
    uint hd4 = hd >> 2u;
    float4 qv[4], ov[4];
    bool hv[4];
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        uint idx4 = lane + c * 32u;
        hv[c] = idx4 < hd4;
        uint d0 = idx4 << 2u;
        qv[c] = hv[c] ? float4(tg_q[d0], tg_q[d0 + 1u], tg_q[d0 + 2u], tg_q[d0 + 3u]) : float4(0.0f);
        ov[c] = float4(0.0f);
    }
    for (uint t = t_beg + sg; t < t_end; t += 4u) {
        ulong row_off = kv_head_base + ulong(t) * ulong(hd);
        device const half4* kp = (device const half4*)(KCache + row_off);
        device const half4* vp = (device const half4*)(VCache + row_off);
        float4 d4 = float4(0.0f);
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            if (hv[c]) { d4 = fma(qv[c], float4(kp[lane + c * 32u]), d4); }
        }
        float score = simd_sum((d4.x + d4.y) + (d4.z + d4.w)) * p.attn_scale;
        float m_new = max(m_sg, score);
        float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
        float beta = exp(score - m_new);
        l_sg = l_sg * alpha + beta;
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            if (hv[c]) { ov[c] = fma(float4(beta), float4(vp[lane + c * 32u]), ov[c] * alpha); }
        }
        m_sg = m_new;
    }
    if (lane == 0u) { tg_m[sg] = m_sg; tg_l[sg] = l_sg; }
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        if (hv[c]) {
            uint d0 = (lane + c * 32u) << 2u;
            tg_o[ob + d0] = ov[c].x;
            tg_o[ob + d0 + 1u] = ov[c].y;
            tg_o[ob + d0 + 2u] = ov[c].z;
            tg_o[ob + d0 + 3u] = ov[c].w;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m_part = -INFINITY;
    for (uint s = 0u; s < 4u; ++s) { if (tg_l[s] > 0.0f) { m_part = max(m_part, tg_m[s]); } }
    float l_part = 0.0f, w_s[4];
    for (uint s = 0u; s < 4u; ++s) {
        if (tg_l[s] > 0.0f) { w_s[s] = exp(tg_m[s] - m_part); l_part += w_s[s] * tg_l[s]; }
        else { w_s[s] = 0.0f; }
    }
    if (tid == 0u) { SplitM[part_idx] = m_part; SplitL[part_idx] = l_part; }
    ulong out_base = ulong(part_idx) * ulong(hd);
    for (uint d = tid; d < hd; d += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < 4u; ++s) { acc = fma(w_s[s], tg_o[s * 512u + d], acc); }
        SplitO[out_base + d] = acc;
    }
}

// Split-KV Stage 2 Reduce: grid = (num_q_heads, 1, 1), tg = (256, 1, 1)
kernel void tv_g4_attn_splitkv_reduce(
    device const float* SplitM [[buffer(0)]],
    device const float* SplitL [[buffer(1)]],
    device const float* SplitO [[buffer(2)]],
    device float* AttnCtx [[buffer(3)]],
    constant G4AttnParams& p [[buffer(4)]],
    uint qh [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (qh >= p.num_q_heads) { return; }
    uint hd = p.head_dim;
    uint base_part = qh * p.num_splits;
    float m_global = -INFINITY;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        if (SplitL[base_part + sp] > 0.0f) { m_global = max(m_global, SplitM[base_part + sp]); }
    }
    float denom = 0.0f;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        float l = SplitL[base_part + sp];
        if (l > 0.0f) { denom += exp(SplitM[base_part + sp] - m_global) * l; }
    }
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (uint d = tid; d < hd; d += tg_size) {
        float acc = 0.0f;
        for (uint sp = 0u; sp < p.num_splits; ++sp) {
            float l = SplitL[base_part + sp];
            if (l > 0.0f) {
                float w = exp(SplitM[base_part + sp] - m_global);
                acc = fma(w, SplitO[ulong(base_part + sp) * ulong(hd) + d], acc);
            }
        }
        AttnCtx[qh * hd + d] = acc * inv_denom;
    }
}

// -----------------------------------------------------------------------------
// 9) Logit Softcap + 2-Stage GPU Argmax
// -----------------------------------------------------------------------------

kernel void tv_g4_softcap(
    device float* Logits [[buffer(0)]],
    constant G4SoftcapParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count) { return; }
    float cap = p.softcap;
    float v = Logits[gid];
    Logits[gid] = cap * tanh(clamp(v / cap, -15.0f, 15.0f));
}

kernel void tv_g4_argmax_stage1(
    device const float* Logits [[buffer(0)]],
    device float* Stage1Vals [[buffer(1)]],
    device uint* Stage1Idxs [[buffer(2)]],
    constant G4VecParams& p [[buffer(3)]],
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

kernel void tv_g4_argmax_stage2(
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
"#;
