//! Shared FP32-exact Zero-Spill Specialized Batched Multi-Vector Decode GEMV MSL kernels
//! (`M = 2, 3, 4, 5..=8`) targeting Apple Silicon GPUs (M1..M5 Max, pure Metal 2.4/3.0 MSL).
//!
//! Key architectural properties:
//! - **1x DRAM Weight Read across `M` slots**: unpacks every quantized block (`Q4_0`, `Q4_K`,
//!   `Q5_K`, `Q6_K`, `Q8_0`, `F16`, `F32`) ONCE and reuses it across all `M` active sequences.
//! - **Dedicated Per-`M` Entry Points (`_m2`, `_m3`, `_m4`, `_m8`)**: eliminates AGX worst-case
//!   register allocation bloat from runtime `switch(m_tok)` so `M = 2` and `M = 4` execute at
//!   full Apple GPU occupancy with zero thread-local scratch stack spills.
//! - **Outer-Unpack 1-Row/SG K-Quants (`TG = (32, 4)`)**: unpacks each `Q4_K`/`Q5_K`/`Q6_K`
//!   sub-block `uchar4 -> float4` ONCE outside the `i = 0..M` loop with scalar FP32 accumulators
//!   (<= 36 live registers for `M = 4` vs 120+ with dual-row float4 accumulators).
//! - **Branchless Dual-Row `Q4_0`/`Q8_0`/`F16`/`F32` (`TG = (32, 2)`)**: hoists the `row0 + 1`
//!   bounds check outside the K-loop, halving L1 activation traffic and dispatch overhead.
//! - **FP32 Bit-Exact Parity**: exact FP32 FMA & `simd_sum` order (`temp=0` zero drift).

#![allow(dead_code)]

/// Maximum concurrent decoding tokens supported per single batched-decode kernel invocation.
pub(crate) const MAX_BATCH_DECODE_TOKENS: usize = 8;

/// Embedded MSL source for dedicated zero-spill shared-weight batched decode kernels.
pub(crate) const MSL_BATCH_DECODE_KERNELS: &str = r#"
#include <metal_stdlib>
using namespace metal;

constant uint BD_MAX_M = 8u;

struct BdGemvParams {
    uint in_dim;
    uint out_dim;
    uint blocks_per_row;
    uint m_tokens;
};

struct BdQkvParams {
    uint in_dim;
    uint q_dim;
    uint kv_dim;
    uint blocks_per_row;
    uint m_tokens;
    uint v_is_q6k;
    uint _pad0;
    uint _pad1;
};

struct BdPleGateParams {
    uint in_dim;
    uint ple_dim;
    uint blocks_per_row;
    uint ple_row_offset;
    uint ple_stride_per_tok;
    uint m_tokens;
    uint _pad0;
    uint _pad1;
};

inline float bd_gelu_tanh(float x) {
    const float SQRT_2_OVER_PI = 0.7978845608028654f;
    const float COEFF = 0.044715f;
    float inner = SQRT_2_OVER_PI * (x + COEFF * x * x * x);
    float t = tanh(clamp(inner, -15.0f, 15.0f));
    return 0.5f * x * (1.0f + t);
}

inline float bd_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float bd_ffn_act(float x, bool swiglu) {
    return swiglu ? bd_silu(x) : bd_gelu_tanh(x);
}

inline float bd_read_f16(device const uchar* p) {
    return float(*(device const half*)(p));
}

inline float bd_hsum4(float4 v) {
    return (v.x + v.y) + (v.z + v.w);
}

inline void bd_k4_chunk_scales(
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
// 1) Branchless Zero-Spill Q4_0 / Q8_0 / F16 / F32 Dot Helpers (1 or 2 rows/SG)
// =============================================================================

template <uint M, bool EXACT>
inline void bd_q4_0_row2(
    device const float* X,
    device const uchar* r0,
    device const uchar* r1,
    uint in_dim,
    uint blocks,
    uint m_tok,
    uint lane,
    thread float (&a0)[M],
    thread float (&a1)[M])
{
    uint blk0 = lane >> 2u;
    uint sq = lane & 3u;
    uint q_off = 2u + (sq << 2u);
    uint x_off = sq << 2u;
    #pragma unroll
    for (uint i = 0u; i < M; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }

    for (uint b = blk0; b < blocks; b += 8u) {
        ulong boff = ulong(b) * 18ul;
        device const uchar* p0 = r0 + boff;
        float d0 = bd_read_f16(p0);
        uchar4 q0 = uchar4(*(device const packed_uchar4*)(p0 + q_off));
        float4 ql0 = float4(q0 & 0x0Fu);
        float4 qh0 = float4(q0 >> 4u);

        device const uchar* p1 = r1 + boff;
        float d1 = bd_read_f16(p1);
        uchar4 q1 = uchar4(*(device const packed_uchar4*)(p1 + q_off));
        float4 ql1 = float4(q1 & 0x0Fu);
        float4 qh1 = float4(q1 >> 4u);

        uint x_base = b * 32u + x_off;
        #pragma unroll
        for (uint i = 0u; i < M; ++i) {
            if (EXACT || i < m_tok) {
                device const float* xp = X + ulong(i) * ulong(in_dim) + ulong(x_base);
                float4 xl = *reinterpret_cast<device const float4*>(xp);
                float4 xh = *reinterpret_cast<device const float4*>(xp + 16u);
                float xb = -8.0f * bd_hsum4(xl + xh);
                a0[i] = fma(d0, bd_hsum4(fma(qh0, xh, ql0 * xl)) + xb, a0[i]);
                a1[i] = fma(d1, bd_hsum4(fma(qh1, xh, ql1 * xl)) + xb, a1[i]);
            }
        }
    }
    #pragma unroll
    for (uint i = 0u; i < M; ++i) {
        if (EXACT || i < m_tok) {
            a0[i] = simd_sum(a0[i]);
            a1[i] = simd_sum(a1[i]);
        }
    }
}

template <uint M, bool EXACT>
inline void bd_q4_0_row1(
    device const float* X,
    device const uchar* r0,
    uint in_dim,
    uint blocks,
    uint m_tok,
    uint lane,
    thread float (&a0)[M])
{
    uint blk0 = lane >> 2u;
    uint sq = lane & 3u;
    uint q_off = 2u + (sq << 2u);
    uint x_off = sq << 2u;
    #pragma unroll
    for (uint i = 0u; i < M; ++i) { a0[i] = 0.0f; }

    for (uint b = blk0; b < blocks; b += 8u) {
        device const uchar* p0 = r0 + ulong(b) * 18ul;
        float d0 = bd_read_f16(p0);
        uchar4 q0 = uchar4(*(device const packed_uchar4*)(p0 + q_off));
        float4 ql0 = float4(q0 & 0x0Fu);
        float4 qh0 = float4(q0 >> 4u);
        uint x_base = b * 32u + x_off;
        #pragma unroll
        for (uint i = 0u; i < M; ++i) {
            if (EXACT || i < m_tok) {
                device const float* xp = X + ulong(i) * ulong(in_dim) + ulong(x_base);
                float4 xl = *reinterpret_cast<device const float4*>(xp);
                float4 xh = *reinterpret_cast<device const float4*>(xp + 16u);
                float xb = -8.0f * bd_hsum4(xl + xh);
                a0[i] = fma(d0, bd_hsum4(fma(qh0, xh, ql0 * xl)) + xb, a0[i]);
            }
        }
    }
    #pragma unroll
    for (uint i = 0u; i < M; ++i) {
        if (EXACT || i < m_tok) { a0[i] = simd_sum(a0[i]); }
    }
}

template <uint M, bool EXACT>
inline void bd_q8_0_row2(
    device const float* X,
    device const uchar* r0,
    device const uchar* r1,
    uint in_dim,
    uint blocks,
    uint m_tok,
    uint lane,
    thread float (&a0)[M],
    thread float (&a1)[M])
{
    uint b0 = lane >> 2u;
    uint sq = lane & 3u;
    uint q_off = 2u + sq * 8u;
    uint x_off = sq * 8u;
    #pragma unroll
    for (uint i = 0u; i < M; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }

    for (uint b = b0; b < blocks; b += 8u) {
        ulong boff = ulong(b) * 34ul;
        device const uchar* p0 = r0 + boff;
        float d0 = bd_read_f16(p0);
        float4 ql0 = float4(char4(*(device const packed_char4*)(p0 + q_off)));
        float4 qh0 = float4(char4(*(device const packed_char4*)(p0 + q_off + 4u)));

        device const uchar* p1 = r1 + boff;
        float d1 = bd_read_f16(p1);
        float4 ql1 = float4(char4(*(device const packed_char4*)(p1 + q_off)));
        float4 qh1 = float4(char4(*(device const packed_char4*)(p1 + q_off + 4u)));

        uint x_base = b * 32u + x_off;
        #pragma unroll
        for (uint i = 0u; i < M; ++i) {
            if (EXACT || i < m_tok) {
                device const float* xp = X + ulong(i) * ulong(in_dim) + ulong(x_base);
                float4 xl = *reinterpret_cast<device const float4*>(xp);
                float4 xh = *reinterpret_cast<device const float4*>(xp + 4u);
                a0[i] = fma(d0, bd_hsum4(fma(qh0, xh, ql0 * xl)), a0[i]);
                a1[i] = fma(d1, bd_hsum4(fma(qh1, xh, ql1 * xl)), a1[i]);
            }
        }
    }
    #pragma unroll
    for (uint i = 0u; i < M; ++i) {
        if (EXACT || i < m_tok) {
            a0[i] = simd_sum(a0[i]);
            a1[i] = simd_sum(a1[i]);
        }
    }
}

template <uint M, bool EXACT>
inline void bd_q8_0_row1(
    device const float* X,
    device const uchar* r0,
    uint in_dim,
    uint blocks,
    uint m_tok,
    uint lane,
    thread float (&a0)[M])
{
    uint b0 = lane >> 2u;
    uint sq = lane & 3u;
    uint q_off = 2u + sq * 8u;
    uint x_off = sq * 8u;
    #pragma unroll
    for (uint i = 0u; i < M; ++i) { a0[i] = 0.0f; }

    for (uint b = b0; b < blocks; b += 8u) {
        device const uchar* p0 = r0 + ulong(b) * 34ul;
        float d0 = bd_read_f16(p0);
        float4 ql0 = float4(char4(*(device const packed_char4*)(p0 + q_off)));
        float4 qh0 = float4(char4(*(device const packed_char4*)(p0 + q_off + 4u)));
        uint x_base = b * 32u + x_off;
        #pragma unroll
        for (uint i = 0u; i < M; ++i) {
            if (EXACT || i < m_tok) {
                device const float* xp = X + ulong(i) * ulong(in_dim) + ulong(x_base);
                float4 xl = *reinterpret_cast<device const float4*>(xp);
                float4 xh = *reinterpret_cast<device const float4*>(xp + 4u);
                a0[i] = fma(d0, bd_hsum4(fma(qh0, xh, ql0 * xl)), a0[i]);
            }
        }
    }
    #pragma unroll
    for (uint i = 0u; i < M; ++i) {
        if (EXACT || i < m_tok) { a0[i] = simd_sum(a0[i]); }
    }
}

template <uint M, bool EXACT>
inline void bd_f16_row2(
    device const float* X,
    device const half* r0,
    device const half* r1,
    uint in_dim,
    uint m_tok,
    uint lane,
    thread float (&a0)[M],
    thread float (&a1)[M])
{
    #pragma unroll
    for (uint i = 0u; i < M; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }
    for (uint k = lane * 4u; k + 3u < in_dim; k += 128u) {
        float4 w0 = float4(*reinterpret_cast<device const half4*>(r0 + k));
        float4 w1 = float4(*reinterpret_cast<device const half4*>(r1 + k));
        #pragma unroll
        for (uint i = 0u; i < M; ++i) {
            if (EXACT || i < m_tok) {
                float4 xv = *reinterpret_cast<device const float4*>(X + ulong(i) * ulong(in_dim) + ulong(k));
                a0[i] += bd_hsum4(w0 * xv);
                a1[i] += bd_hsum4(w1 * xv);
            }
        }
    }
    uint tail = (in_dim & ~3u) + lane;
    if (tail < in_dim) {
        float w0 = float(r0[tail]);
        float w1 = float(r1[tail]);
        #pragma unroll
        for (uint i = 0u; i < M; ++i) {
            if (EXACT || i < m_tok) {
                float xv = X[ulong(i) * ulong(in_dim) + ulong(tail)];
                a0[i] = fma(w0, xv, a0[i]);
                a1[i] = fma(w1, xv, a1[i]);
            }
        }
    }
    #pragma unroll
    for (uint i = 0u; i < M; ++i) {
        if (EXACT || i < m_tok) { a0[i] = simd_sum(a0[i]); a1[i] = simd_sum(a1[i]); }
    }
}

template <uint M, bool EXACT>
inline void bd_f16_row1(
    device const float* X,
    device const half* r0,
    uint in_dim,
    uint m_tok,
    uint lane,
    thread float (&a0)[M])
{
    #pragma unroll
    for (uint i = 0u; i < M; ++i) { a0[i] = 0.0f; }
    for (uint k = lane * 4u; k + 3u < in_dim; k += 128u) {
        float4 w0 = float4(*reinterpret_cast<device const half4*>(r0 + k));
        #pragma unroll
        for (uint i = 0u; i < M; ++i) {
            if (EXACT || i < m_tok) {
                float4 xv = *reinterpret_cast<device const float4*>(X + ulong(i) * ulong(in_dim) + ulong(k));
                a0[i] += bd_hsum4(w0 * xv);
            }
        }
    }
    uint tail = (in_dim & ~3u) + lane;
    if (tail < in_dim) {
        float w0 = float(r0[tail]);
        #pragma unroll
        for (uint i = 0u; i < M; ++i) {
            if (EXACT || i < m_tok) {
                a0[i] = fma(w0, X[ulong(i) * ulong(in_dim) + ulong(tail)], a0[i]);
            }
        }
    }
    #pragma unroll
    for (uint i = 0u; i < M; ++i) {
        if (EXACT || i < m_tok) { a0[i] = simd_sum(a0[i]); }
    }
}

template <uint M, bool EXACT>
inline void bd_f32_row2(
    device const float* X,
    device const float* r0,
    device const float* r1,
    uint in_dim,
    uint m_tok,
    uint lane,
    thread float (&a0)[M],
    thread float (&a1)[M])
{
    #pragma unroll
    for (uint i = 0u; i < M; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }
    for (uint k = lane * 4u; k + 3u < in_dim; k += 128u) {
        float4 w0 = *reinterpret_cast<device const float4*>(r0 + k);
        float4 w1 = *reinterpret_cast<device const float4*>(r1 + k);
        #pragma unroll
        for (uint i = 0u; i < M; ++i) {
            if (EXACT || i < m_tok) {
                float4 xv = *reinterpret_cast<device const float4*>(X + ulong(i) * ulong(in_dim) + ulong(k));
                a0[i] += bd_hsum4(w0 * xv);
                a1[i] += bd_hsum4(w1 * xv);
            }
        }
    }
    uint tail = (in_dim & ~3u) + lane;
    if (tail < in_dim) {
        float w0 = r0[tail];
        float w1 = r1[tail];
        #pragma unroll
        for (uint i = 0u; i < M; ++i) {
            if (EXACT || i < m_tok) {
                float xv = X[ulong(i) * ulong(in_dim) + ulong(tail)];
                a0[i] = fma(w0, xv, a0[i]);
                a1[i] = fma(w1, xv, a1[i]);
            }
        }
    }
    #pragma unroll
    for (uint i = 0u; i < M; ++i) {
        if (EXACT || i < m_tok) { a0[i] = simd_sum(a0[i]); a1[i] = simd_sum(a1[i]); }
    }
}

template <uint M, bool EXACT>
inline void bd_f32_row1(
    device const float* X,
    device const float* r0,
    uint in_dim,
    uint m_tok,
    uint lane,
    thread float (&a0)[M])
{
    #pragma unroll
    for (uint i = 0u; i < M; ++i) { a0[i] = 0.0f; }
    for (uint k = lane * 4u; k + 3u < in_dim; k += 128u) {
        float4 w0 = *reinterpret_cast<device const float4*>(r0 + k);
        #pragma unroll
        for (uint i = 0u; i < M; ++i) {
            if (EXACT || i < m_tok) {
                float4 xv = *reinterpret_cast<device const float4*>(X + ulong(i) * ulong(in_dim) + ulong(k));
                a0[i] += bd_hsum4(w0 * xv);
            }
        }
    }
    uint tail = (in_dim & ~3u) + lane;
    if (tail < in_dim) {
        float w0 = r0[tail];
        #pragma unroll
        for (uint i = 0u; i < M; ++i) {
            if (EXACT || i < m_tok) {
                a0[i] = fma(w0, X[ulong(i) * ulong(in_dim) + ulong(tail)], a0[i]);
            }
        }
    }
    #pragma unroll
    for (uint i = 0u; i < M; ++i) {
        if (EXACT || i < m_tok) { a0[i] = simd_sum(a0[i]); }
    }
}

// =============================================================================
// 2) Ultra-Low-Register Outer-Unpack K-Quant Dot Helpers (1 Row/SG, <= 36 Regs!)
//    Unpacks each uchar4 -> float4 ONCE outside the i = 0..M loop and keeps
//    scalar FP32 accumulators strictly in registers with ZERO AGX stack spills!
// =============================================================================

template <uint M, bool EXACT>
inline void bd_q4_k_row1(
    device const float* X,
    device const uchar* r0,
    uint in_dim,
    uint blocks,
    uint m_tok,
    uint lane,
    thread float (&a0)[M])
{
    uint b0 = lane >> 3u;
    uint sub = lane & 7u;
    uint chunk = sub >> 1u;
    uint off = (sub & 1u) * 16u;
    uint q_off = 16u + chunk * 32u + off;
    uint x_off = chunk * 64u + off;
    #pragma unroll
    for (uint i = 0u; i < M; ++i) { a0[i] = 0.0f; }

    for (uint b = b0; b < blocks; b += 4u) {
        device const uchar* blk0 = r0 + ulong(b) * 144ul;
        device const packed_uchar4* qp = reinterpret_cast<device const packed_uchar4*>(blk0 + q_off);
        float lo[M], hi[M], sl[M], sh[M];
        #pragma unroll
        for (uint i = 0u; i < M; ++i) { lo[i] = 0.0f; hi[i] = 0.0f; sl[i] = 0.0f; sh[i] = 0.0f; }

        uint x_base = b * 256u + x_off;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            uchar4 q = uchar4(qp[j]);
            float4 wlo = float4(q & 0x0Fu);
            float4 whi = float4(q >> 4u);
            uint xj = x_base + j * 4u;
            #pragma unroll
            for (uint i = 0u; i < M; ++i) {
                if (EXACT || i < m_tok) {
                    device const float* xp = X + ulong(i) * ulong(in_dim) + ulong(xj);
                    float4 xl = *reinterpret_cast<device const float4*>(xp);
                    float4 xh = *reinterpret_cast<device const float4*>(xp + 32u);
                    lo[i] += dot(wlo, xl);
                    hi[i] += dot(whi, xh);
                    sl[i] += bd_hsum4(xl);
                    sh[i] += bd_hsum4(xh);
                }
            }
        }
        float d1, m1, d2, m2;
        bd_k4_chunk_scales(blk0, chunk, d1, m1, d2, m2);
        #pragma unroll
        for (uint i = 0u; i < M; ++i) {
            if (EXACT || i < m_tok) {
                a0[i] += fma(d1, lo[i], -m1 * sl[i]) + fma(d2, hi[i], -m2 * sh[i]);
            }
        }
    }
    #pragma unroll
    for (uint i = 0u; i < M; ++i) {
        if (EXACT || i < m_tok) { a0[i] = simd_sum(a0[i]); }
    }
}

template <uint M, bool EXACT>
inline void bd_q5_k_row1(
    device const float* X,
    device const uchar* r0,
    uint in_dim,
    uint blocks,
    uint m_tok,
    uint lane,
    thread float (&a0)[M])
{
    uint b0 = lane >> 3u;
    uint sub = lane & 7u;
    uint chunk = sub >> 1u;
    uint off = (sub & 1u) * 16u;
    uint q_off = 48u + chunk * 32u + off;
    uint h_off = 16u + off;
    uint x_off = chunk * 64u + off;
    uint sh_lo = chunk * 2u;
    uint sh_hi = sh_lo + 1u;
    #pragma unroll
    for (uint i = 0u; i < M; ++i) { a0[i] = 0.0f; }

    for (uint b = b0; b < blocks; b += 4u) {
        device const uchar* blk0 = r0 + ulong(b) * 176ul;
        device const packed_uchar4* qp = reinterpret_cast<device const packed_uchar4*>(blk0 + q_off);
        device const packed_uchar4* hp = reinterpret_cast<device const packed_uchar4*>(blk0 + h_off);
        float lo[M], hi[M], sl[M], sh[M];
        #pragma unroll
        for (uint i = 0u; i < M; ++i) { lo[i] = 0.0f; hi[i] = 0.0f; sl[i] = 0.0f; sh[i] = 0.0f; }

        uint x_base = b * 256u + x_off;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            uchar4 q = uchar4(qp[j]);
            uchar4 h = uchar4(hp[j]);
            float4 wlo = float4((q & 0x0Fu) | (((h >> sh_lo) & 1u) << 4u));
            float4 whi = float4((q >> 4u)   | (((h >> sh_hi) & 1u) << 4u));
            uint xj = x_base + j * 4u;
            #pragma unroll
            for (uint i = 0u; i < M; ++i) {
                if (EXACT || i < m_tok) {
                    device const float* xp = X + ulong(i) * ulong(in_dim) + ulong(xj);
                    float4 xl = *reinterpret_cast<device const float4*>(xp);
                    float4 xh = *reinterpret_cast<device const float4*>(xp + 32u);
                    lo[i] += dot(wlo, xl);
                    hi[i] += dot(whi, xh);
                    sl[i] += bd_hsum4(xl);
                    sh[i] += bd_hsum4(xh);
                }
            }
        }
        float d1, m1, d2, m2;
        bd_k4_chunk_scales(blk0, chunk, d1, m1, d2, m2);
        #pragma unroll
        for (uint i = 0u; i < M; ++i) {
            if (EXACT || i < m_tok) {
                a0[i] += fma(d1, lo[i], -m1 * sl[i]) + fma(d2, hi[i], -m2 * sh[i]);
            }
        }
    }
    #pragma unroll
    for (uint i = 0u; i < M; ++i) {
        if (EXACT || i < m_tok) { a0[i] = simd_sum(a0[i]); }
    }
}

template <uint M, bool EXACT>
inline void bd_q6_k_row1(
    device const float* X,
    device const uchar* r0,
    uint in_dim,
    uint blocks,
    uint m_tok,
    uint lane,
    thread float (&a0)[M])
{
    uint b0 = lane >> 4u;
    uint sub = lane & 15u;
    uint half_idx = sub >> 3u;
    uint inner = sub & 7u;
    uint qg = inner >> 1u;
    uint off = (inner & 1u) * 16u;
    uint ql_base = half_idx * 64u + (qg & 1u) * 32u + off;
    uint qh_base = 128u + half_idx * 32u + off;
    uint sc_idx  = half_idx * 8u + qg * 2u + (off >> 4u);
    uint x_off   = half_idx * 128u + qg * 32u + off;
    uint ql_hi   = (qg >> 1u) * 4u;
    uint qh_sh   = qg * 2u;
    #pragma unroll
    for (uint i = 0u; i < M; ++i) { a0[i] = 0.0f; }

    for (uint b = b0; b < blocks; b += 2u) {
        device const uchar* blk0 = r0 + ulong(b) * 210ul;
        device const packed_uchar4* qlp = reinterpret_cast<device const packed_uchar4*>(blk0 + ql_base);
        device const packed_uchar4* qhp = reinterpret_cast<device const packed_uchar4*>(blk0 + qh_base);
        float s[M];
        #pragma unroll
        for (uint i = 0u; i < M; ++i) { s[i] = 0.0f; }

        uint x_base = b * 256u + x_off;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            uchar4 ql = uchar4(qlp[j]);
            uchar4 qh = uchar4(qhp[j]);
            float4 wq = float4(int4(((ql >> ql_hi) & 0x0Fu) | (((qh >> qh_sh) & 3u) << 4u)) - 32);
            uint xj = x_base + j * 4u;
            #pragma unroll
            for (uint i = 0u; i < M; ++i) {
                if (EXACT || i < m_tok) {
                    float4 xv = *reinterpret_cast<device const float4*>(X + ulong(i) * ulong(in_dim) + ulong(xj));
                    s[i] += dot(wq, xv);
                }
            }
        }
        float sc = bd_read_f16(blk0 + 208u) * float(char(blk0[192u + sc_idx]));
        #pragma unroll
        for (uint i = 0u; i < M; ++i) {
            if (EXACT || i < m_tok) { a0[i] = fma(sc, s[i], a0[i]); }
        }
    }
    #pragma unroll
    for (uint i = 0u; i < M; ++i) {
        if (EXACT || i < m_tok) { a0[i] = simd_sum(a0[i]); }
    }
}

// =============================================================================
// 3) Dedicated Per-M Entry Points (_m2, _m3, _m4, _m8)
// =============================================================================

#define BD_INST_4(MACRO, BASE, ...) \
    MACRO(BASE##_m2, 2u, true,  ##__VA_ARGS__) \
    MACRO(BASE##_m3, 3u, true,  ##__VA_ARGS__) \
    MACRO(BASE##_m4, 4u, true,  ##__VA_ARGS__) \
    MACRO(BASE##_m8, 8u, false, ##__VA_ARGS__)

// Dual-row quant GEMV (Q4_0, Q8_0): Grid = (ceil(out_dim / 4), 1), TG = (32, 2)
#define BD_DEF_PAIR_QUANT_GEMV(NAME, M, EXACT, BLK_BYTES, ROW2_FN, ROW1_FN) \
kernel void NAME( \
    device const float* X [[buffer(0)]], \
    device const uchar* W [[buffer(1)]], \
    device float* Out [[buffer(2)]], \
    constant BdGemvParams& p [[buffer(3)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 tptg [[thread_position_in_threadgroup]]) \
{ \
    uint row0 = tgid.x * 4u + tptg.y * 2u; \
    if (row0 >= p.out_dim) { return; } \
    uint lane = tptg.x; \
    uint m_tok = min(p.m_tokens, BD_MAX_M); \
    ulong rb = ulong(p.blocks_per_row) * ulong(BLK_BYTES); \
    device const uchar* ptr0 = W + ulong(row0) * rb; \
    if (row0 + 1u < p.out_dim) { \
        float a0[M], a1[M]; \
        ROW2_FN<M, EXACT>(X, ptr0, ptr0 + rb, p.in_dim, p.blocks_per_row, m_tok, lane, a0, a1); \
        if (lane == 0u) { \
            _Pragma("unroll") \
            for (uint i = 0u; i < (M); ++i) { \
                if ((EXACT) || i < m_tok) { \
                    ulong base = ulong(i) * ulong(p.out_dim); \
                    Out[base + ulong(row0)] = a0[i]; \
                    Out[base + ulong(row0 + 1u)] = a1[i]; \
                } \
            } \
        } \
    } else { \
        float a0[M]; \
        ROW1_FN<M, EXACT>(X, ptr0, p.in_dim, p.blocks_per_row, m_tok, lane, a0); \
        if (lane == 0u) { \
            _Pragma("unroll") \
            for (uint i = 0u; i < (M); ++i) { \
                if ((EXACT) || i < m_tok) { Out[ulong(i) * ulong(p.out_dim) + ulong(row0)] = a0[i]; } \
            } \
        } \
    } \
}

BD_INST_4(BD_DEF_PAIR_QUANT_GEMV, tv_bd_gemv_q4_0, 18u, bd_q4_0_row2, bd_q4_0_row1)
BD_INST_4(BD_DEF_PAIR_QUANT_GEMV, tv_bd_gemv_q8_0, 34u, bd_q8_0_row2, bd_q8_0_row1)

// Single-row K-Quant GEMV (Q4_K, Q5_K, Q6_K): Grid = (ceil(out_dim / 4), 1), TG = (32, 4)
#define BD_DEF_KQUANT_GEMV(NAME, M, EXACT, BLK_BYTES, ROW1_FN) \
kernel void NAME( \
    device const float* X [[buffer(0)]], \
    device const uchar* W [[buffer(1)]], \
    device float* Out [[buffer(2)]], \
    constant BdGemvParams& p [[buffer(3)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 tptg [[thread_position_in_threadgroup]]) \
{ \
    uint row = tgid.x * 4u + tptg.y; \
    if (row >= p.out_dim) { return; } \
    uint lane = tptg.x; \
    uint m_tok = min(p.m_tokens, BD_MAX_M); \
    device const uchar* ptr = W + ulong(row) * ulong(p.blocks_per_row) * ulong(BLK_BYTES); \
    float a0[M]; \
    ROW1_FN<M, EXACT>(X, ptr, p.in_dim, p.blocks_per_row, m_tok, lane, a0); \
    if (lane == 0u) { \
        _Pragma("unroll") \
        for (uint i = 0u; i < (M); ++i) { \
            if ((EXACT) || i < m_tok) { Out[ulong(i) * ulong(p.out_dim) + ulong(row)] = a0[i]; } \
        } \
    } \
}

BD_INST_4(BD_DEF_KQUANT_GEMV, tv_bd_gemv_q4_k, 144u, bd_q4_k_row1)
BD_INST_4(BD_DEF_KQUANT_GEMV, tv_bd_gemv_q5_k, 176u, bd_q5_k_row1)
BD_INST_4(BD_DEF_KQUANT_GEMV, tv_bd_gemv_q6_k, 210u, bd_q6_k_row1)

// Dual-row F16/F32 GEMV: Grid = (ceil(out_dim / 4), 1), TG = (32, 2)
#define BD_DEF_DENSE_GEMV(NAME, M, EXACT, T, ROW2_FN, ROW1_FN) \
kernel void NAME( \
    device const float* X [[buffer(0)]], \
    device const T* W [[buffer(1)]], \
    device float* Out [[buffer(2)]], \
    constant BdGemvParams& p [[buffer(3)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 tptg [[thread_position_in_threadgroup]]) \
{ \
    uint row0 = tgid.x * 4u + tptg.y * 2u; \
    if (row0 >= p.out_dim) { return; } \
    uint lane = tptg.x; \
    uint m_tok = min(p.m_tokens, BD_MAX_M); \
    device const T* ptr0 = W + ulong(row0) * ulong(p.in_dim); \
    if (row0 + 1u < p.out_dim) { \
        float a0[M], a1[M]; \
        ROW2_FN<M, EXACT>(X, ptr0, ptr0 + ulong(p.in_dim), p.in_dim, m_tok, lane, a0, a1); \
        if (lane == 0u) { \
            _Pragma("unroll") \
            for (uint i = 0u; i < (M); ++i) { \
                if ((EXACT) || i < m_tok) { \
                    ulong base = ulong(i) * ulong(p.out_dim); \
                    Out[base + ulong(row0)] = a0[i]; \
                    Out[base + ulong(row0 + 1u)] = a1[i]; \
                } \
            } \
        } \
    } else { \
        float a0[M]; \
        ROW1_FN<M, EXACT>(X, ptr0, p.in_dim, m_tok, lane, a0); \
        if (lane == 0u) { \
            _Pragma("unroll") \
            for (uint i = 0u; i < (M); ++i) { \
                if ((EXACT) || i < m_tok) { Out[ulong(i) * ulong(p.out_dim) + ulong(row0)] = a0[i]; } \
            } \
        } \
    } \
}

BD_INST_4(BD_DEF_DENSE_GEMV, tv_bd_gemv_f16, half,  bd_f16_row2, bd_f16_row1)
BD_INST_4(BD_DEF_DENSE_GEMV, tv_bd_gemv_f32, float, bd_f32_row2, bd_f32_row1)

// Fused QKV Q4_0: Grid = (ceil(total / 4), 1), TG = (32, 2)
#define BD_DEF_QKV_Q4_0(NAME, M, EXACT) \
kernel void NAME( \
    device const float* X [[buffer(0)]], \
    device const uchar* Wq [[buffer(1)]], \
    device const uchar* Wk [[buffer(2)]], \
    device const uchar* Wv [[buffer(3)]], \
    device float* QOut [[buffer(4)]], \
    device float* KOut [[buffer(5)]], \
    device float* VOut [[buffer(6)]], \
    constant BdQkvParams& p [[buffer(7)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 tptg [[thread_position_in_threadgroup]]) \
{ \
    uint row0 = tgid.x * 4u + tptg.y * 2u; \
    uint total = p.q_dim + 2u * p.kv_dim; \
    if (row0 >= total) { return; } \
    uint lane = tptg.x; \
    uint m_tok = min(p.m_tokens, BD_MAX_M); \
    ulong rb = ulong(p.blocks_per_row) * 18ul; \
    device const uchar* mat; \
    device float* dst; \
    uint local_row, dst_stride; \
    if (row0 < p.q_dim) { \
        mat = Wq; dst = QOut; local_row = row0; dst_stride = p.q_dim; \
    } else if (row0 < p.q_dim + p.kv_dim) { \
        mat = Wk; dst = KOut; local_row = row0 - p.q_dim; dst_stride = p.kv_dim; \
    } else { \
        mat = Wv; dst = VOut; local_row = row0 - p.q_dim - p.kv_dim; dst_stride = p.kv_dim; \
    } \
    device const uchar* ptr0 = mat + ulong(local_row) * rb; \
    if (local_row + 1u < dst_stride) { \
        float a0[M], a1[M]; \
        bd_q4_0_row2<M, EXACT>(X, ptr0, ptr0 + rb, p.in_dim, p.blocks_per_row, m_tok, lane, a0, a1); \
        if (lane == 0u) { \
            _Pragma("unroll") \
            for (uint i = 0u; i < (M); ++i) { \
                if ((EXACT) || i < m_tok) { \
                    ulong base = ulong(i) * ulong(dst_stride); \
                    dst[base + ulong(local_row)] = a0[i]; \
                    dst[base + ulong(local_row + 1u)] = a1[i]; \
                } \
            } \
        } \
    } else { \
        float a0[M]; \
        bd_q4_0_row1<M, EXACT>(X, ptr0, p.in_dim, p.blocks_per_row, m_tok, lane, a0); \
        if (lane == 0u) { \
            _Pragma("unroll") \
            for (uint i = 0u; i < (M); ++i) { \
                if ((EXACT) || i < m_tok) { dst[ulong(i) * ulong(dst_stride) + ulong(local_row)] = a0[i]; } \
            } \
        } \
    } \
}

BD_INST_4(BD_DEF_QKV_Q4_0, tv_bd_qkv_q4_0)

// Fused QKV Q4_K/Q6_K: Grid = (ceil(total / 4), 1), TG = (32, 4)
#define BD_DEF_QKV_Q4K(NAME, M, EXACT) \
kernel void NAME( \
    device const float* X [[buffer(0)]], \
    device const uchar* Wq [[buffer(1)]], \
    device const uchar* Wk [[buffer(2)]], \
    device const uchar* Wv [[buffer(3)]], \
    device float* QOut [[buffer(4)]], \
    device float* KOut [[buffer(5)]], \
    device float* VOut [[buffer(6)]], \
    constant BdQkvParams& p [[buffer(7)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 tptg [[thread_position_in_threadgroup]]) \
{ \
    uint row = tgid.x * 4u + tptg.y; \
    uint total = p.q_dim + 2u * p.kv_dim; \
    if (row >= total) { return; } \
    uint lane = tptg.x; \
    uint m_tok = min(p.m_tokens, BD_MAX_M); \
    device const uchar* mat; \
    device float* dst; \
    uint local_row, dst_stride; \
    bool use_q6k = false; \
    if (row < p.q_dim) { \
        mat = Wq; dst = QOut; local_row = row; dst_stride = p.q_dim; \
    } else if (row < p.q_dim + p.kv_dim) { \
        mat = Wk; dst = KOut; local_row = row - p.q_dim; dst_stride = p.kv_dim; \
    } else { \
        mat = Wv; dst = VOut; local_row = row - p.q_dim - p.kv_dim; dst_stride = p.kv_dim; \
        use_q6k = (p.v_is_q6k != 0u); \
    } \
    float a0[M]; \
    if (use_q6k) { \
        bd_q6_k_row1<M, EXACT>(X, mat + ulong(local_row) * ulong(p.blocks_per_row) * 210ul, p.in_dim, p.blocks_per_row, m_tok, lane, a0); \
    } else { \
        bd_q4_k_row1<M, EXACT>(X, mat + ulong(local_row) * ulong(p.blocks_per_row) * 144ul, p.in_dim, p.blocks_per_row, m_tok, lane, a0); \
    } \
    if (lane == 0u) { \
        _Pragma("unroll") \
        for (uint i = 0u; i < (M); ++i) { \
            if ((EXACT) || i < m_tok) { dst[ulong(i) * ulong(dst_stride) + ulong(local_row)] = a0[i]; } \
        } \
    } \
}

BD_INST_4(BD_DEF_QKV_Q4K, tv_bd_qkv_q4k_mixed)

// Fused FFN GeGLU/SwiGLU Q4_0 (single-pass Gate+Up): Grid = (ceil(out_dim / 2), 1), TG = (32, 2)
#define BD_DEF_FFN_Q4_0(NAME, M, EXACT) \
kernel void NAME( \
    device const float* X [[buffer(0)]], \
    device const uchar* GateW [[buffer(1)]], \
    device const uchar* UpW [[buffer(2)]], \
    device float* Out [[buffer(3)]], \
    constant BdGemvParams& p [[buffer(4)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 tptg [[thread_position_in_threadgroup]]) \
{ \
    uint row = tgid.x * 2u + tptg.y; \
    if (row >= p.out_dim) { return; } \
    uint lane = tptg.x; \
    bool swiglu = (p.m_tokens & 0x80000000u) != 0u; \
    uint m_tok = min(p.m_tokens & 0x7FFFFFFFu, BD_MAX_M); \
    ulong roff = ulong(row) * ulong(p.blocks_per_row) * 18ul; \
    float ga[M], ua[M]; \
    bd_q4_0_row2<M, EXACT>(X, GateW + roff, UpW + roff, p.in_dim, p.blocks_per_row, m_tok, lane, ga, ua); \
    if (lane == 0u) { \
        _Pragma("unroll") \
        for (uint i = 0u; i < (M); ++i) { \
            if ((EXACT) || i < m_tok) { \
                Out[ulong(i) * ulong(p.out_dim) + ulong(row)] = bd_ffn_act(ga[i], swiglu) * ua[i]; \
            } \
        } \
    } \
}

BD_INST_4(BD_DEF_FFN_Q4_0, tv_bd_ffn_geglu_q4_0)

// Fused FFN GeGLU/SwiGLU Q4_K (low-reg 1 row/SG, 4 rows/TG): Grid = (ceil(out_dim / 4), 1), TG = (32, 4)
#define BD_DEF_FFN_Q4_K(NAME, M, EXACT) \
kernel void NAME( \
    device const float* X [[buffer(0)]], \
    device const uchar* GateW [[buffer(1)]], \
    device const uchar* UpW [[buffer(2)]], \
    device float* Out [[buffer(3)]], \
    constant BdGemvParams& p [[buffer(4)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 tptg [[thread_position_in_threadgroup]]) \
{ \
    uint row = tgid.x * 4u + tptg.y; \
    if (row >= p.out_dim) { return; } \
    uint lane = tptg.x; \
    bool swiglu = (p.m_tokens & 0x80000000u) != 0u; \
    uint m_tok = min(p.m_tokens & 0x7FFFFFFFu, BD_MAX_M); \
    ulong roff = ulong(row) * ulong(p.blocks_per_row) * 144ul; \
    float ga[M], ua[M]; \
    bd_q4_k_row1<M, EXACT>(X, GateW + roff, p.in_dim, p.blocks_per_row, m_tok, lane, ga); \
    bd_q4_k_row1<M, EXACT>(X, UpW   + roff, p.in_dim, p.blocks_per_row, m_tok, lane, ua); \
    if (lane == 0u) { \
        _Pragma("unroll") \
        for (uint i = 0u; i < (M); ++i) { \
            if ((EXACT) || i < m_tok) { \
                Out[ulong(i) * ulong(p.out_dim) + ulong(row)] = bd_ffn_act(ga[i], swiglu) * ua[i]; \
            } \
        } \
    } \
}

BD_INST_4(BD_DEF_FFN_Q4_K, tv_bd_ffn_geglu_q4_k)

// Fused PLE Gate+Mul Q4_0: Grid = (ceil(ple_dim / 4), 1), TG = (32, 2)
#define BD_DEF_PLE_Q4_0(NAME, M, EXACT) \
kernel void NAME( \
    device const float* X [[buffer(0)]], \
    device const uchar* GateW [[buffer(1)]], \
    device const float* InpPle [[buffer(2)]], \
    device float* Out [[buffer(3)]], \
    constant BdPleGateParams& p [[buffer(4)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 tptg [[thread_position_in_threadgroup]]) \
{ \
    uint row0 = tgid.x * 4u + tptg.y * 2u; \
    if (row0 >= p.ple_dim) { return; } \
    uint lane = tptg.x; \
    uint m_tok = min(p.m_tokens, BD_MAX_M); \
    ulong rb = ulong(p.blocks_per_row) * 18ul; \
    device const uchar* ptr0 = GateW + ulong(row0) * rb; \
    if (row0 + 1u < p.ple_dim) { \
        float a0[M], a1[M]; \
        bd_q4_0_row2<M, EXACT>(X, ptr0, ptr0 + rb, p.in_dim, p.blocks_per_row, m_tok, lane, a0, a1); \
        if (lane == 0u) { \
            _Pragma("unroll") \
            for (uint i = 0u; i < (M); ++i) { \
                if ((EXACT) || i < m_tok) { \
                    ulong ple_base = ulong(i) * ulong(p.ple_stride_per_tok) + ulong(p.ple_row_offset); \
                    ulong out_base = ulong(i) * ulong(p.ple_dim); \
                    Out[out_base + ulong(row0)] = bd_gelu_tanh(a0[i]) * InpPle[ple_base + ulong(row0)]; \
                    Out[out_base + ulong(row0 + 1u)] = bd_gelu_tanh(a1[i]) * InpPle[ple_base + ulong(row0 + 1u)]; \
                } \
            } \
        } \
    } else { \
        float a0[M]; \
        bd_q4_0_row1<M, EXACT>(X, ptr0, p.in_dim, p.blocks_per_row, m_tok, lane, a0); \
        if (lane == 0u) { \
            _Pragma("unroll") \
            for (uint i = 0u; i < (M); ++i) { \
                if ((EXACT) || i < m_tok) { \
                    ulong ple_base = ulong(i) * ulong(p.ple_stride_per_tok) + ulong(p.ple_row_offset); \
                    Out[ulong(i) * ulong(p.ple_dim) + ulong(row0)] = bd_gelu_tanh(a0[i]) * InpPle[ple_base + ulong(row0)]; \
                } \
            } \
        } \
    } \
}

BD_INST_4(BD_DEF_PLE_Q4_0, tv_bd_ple_gate_mul_q4_0)
"#;
