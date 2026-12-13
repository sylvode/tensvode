//! Embedded Metal Shading Language (MSL 2.4/3.0) kernels for Qwen4 MTP (nextn) drafting,
//! generalized M<=4 batched Q8_0 speculative verification / prompt prefill, and GPU-resident
//! state snapshot/rollback.
//!
//! Pure Metal 2.4/3.0 MSL only (no `bfloat`, no Apple9-only features; compatible with both
//! Apple M2 Max / Apple8 and Apple M5 Max GPUs).

#![allow(dead_code)]

/// Embedded MSL source for MTP normalization/concatenation, vectorized GPU buffer copy,
/// and generalized M<=4 batched Q8_0 GEMM / fused Hyper-Connections / Shared-Expert kernels.
pub(crate) const MSL_QWEN4_MTP_KERNELS: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Q4mGemmMParams {
    uint in_dim;
    uint out_dim;
    uint blocks_per_row;
    uint m_tokens;
};

struct Q4mHcDownSiluMParams {
    uint in_dim;
    uint n_lo;
    uint n_inj;
    uint blocks_per_row;
    float inv_hc;
    uint m_tokens;
    uint _pad0;
    uint _pad1;
};

struct Q4mHcUpMixMParams {
    uint in_dim;
    uint hidden_size;
    uint hc_count;
    uint blocks_per_row;
    float inv_hc;
    uint m_tokens;
    uint _pad0;
    uint _pad1;
};

struct Q4mGemmMHcParams {
    uint in_dim;
    uint out_dim;
    uint blocks_per_row;
    uint hc_count;
    uint m_tokens;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Q4mShexpDownMHcParams {
    uint in_dim;
    uint out_dim;
    uint blocks_per_row;
    uint hc_count;
    uint top_k;
    uint m_tokens;
    uint _pad0;
    uint _pad1;
};

struct Q4mHcNormMParams {
    uint hidden_size;
    uint hc_count;
    float eps;
    uint m_tokens;
};

struct Q4mNextnNormParams {
    uint hidden_size;
    uint hc_count;
    float eps;
    uint _pad;
};

struct Q4mCondLookupParams {
    uint hidden_size;
    uint vocab_size;
    uint draft_tok;
    uint blocks_per_row;
};

struct Q4mCondNextnNormParams {
    uint hidden_size;
    uint hc_count;
    float eps;
    uint draft_tok;
};

struct Q4mCopyParams {
    uint count;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Q4mDeltaNetParams {
    uint num_k_heads; uint num_v_heads; uint k_dim; uint v_dim;
    uint conv_channels; float eps; uint _pad0; uint _pad1;
};

inline void q4m_unpack_k4_scales(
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

inline float q4m_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float q4m_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// -----------------------------------------------------------------------------
// 1) Next-token prediction (nextn) enorm / global hnorm / concat kernel
// -----------------------------------------------------------------------------

// Dispatched with 1 threadgroup of 256 threads.
// Computes:
//   e_norm = rms_norm(TokEmbd, Enorm, eps)  over hidden_size
//   h_norm = rms_norm(ResHc, Hnorm, eps)    over hc_count * hidden_size (single global RMS)
// Writes EhIn[s * 2 * hidden_size + 0..hidden_size] = e_norm
//        EhIn[s * 2 * hidden_size + hidden_size..2*hidden_size] = h_norm[s * hidden_size..]
kernel void tv_q4m_nextn_enorm_hnorm_concat(
    device const float* TokEmbd [[buffer(0)]],
    device const float* ResHc [[buffer(1)]],
    device const float* Enorm [[buffer(2)]],
    device const float* Hnorm [[buffer(3)]],
    device float* EhIn [[buffer(4)]],
    constant Q4mNextnNormParams& p [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    uint h_dim = p.hidden_size;
    uint hc_dim = p.hc_count * h_dim;
    threadgroup float tg_e[256];
    threadgroup float tg_h[256];

    float sq_e = 0.0f;
    for (uint i = tid; i < h_dim; i += tg_size) {
        float v = TokEmbd[i];
        sq_e = fma(v, v, sq_e);
    }
    float sq_h = 0.0f;
    for (uint i = tid; i < hc_dim; i += tg_size) {
        float v = ResHc[i];
        sq_h = fma(v, v, sq_h);
    }
    tg_e[tid] = sq_e;
    tg_h[tid] = sq_h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            tg_e[tid] += tg_e[tid + s];
            tg_h[tid] += tg_h[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_e = rsqrt(tg_e[0] / float(h_dim) + p.eps);
    float inv_h = rsqrt(tg_h[0] / float(hc_dim) + p.eps);

    uint stride = 2u * h_dim;
    for (uint s = 0u; s < p.hc_count; ++s) {
        uint out_base = s * stride;
        uint h_base = s * h_dim;
        for (uint i = tid; i < h_dim; i += tg_size) {
            EhIn[out_base + i] = TokEmbd[i] * inv_e * Enorm[i];
            EhIn[out_base + h_dim + i] = ResHc[h_base + i] * inv_h * Hnorm[h_base + i];
        }
    }
}

// -----------------------------------------------------------------------------
// 1b) GPU Conditional token_embd Lookup (Q5_K / Q8_0 / F32) + Conditional NextN Norm
// -----------------------------------------------------------------------------

// Dispatched with 1 threadgroup of 256 threads.
// Chooses tok = (ArgmaxOut0[0] == draft_tok) ? ArgmaxOut1[0] : ArgmaxOut0[0],
// clamped < vocab_size, and decodes Q5_K row `tok` (176 bytes/256-elem block)
// directly into MtpTokEmbdOut[0..hidden_size].
kernel void tv_q4m_cond_lookup_embd_q5_k(
    device const uchar* TokenEmbd [[buffer(0)]],
    device const uint* ArgmaxOut0 [[buffer(1)]],
    device const uint* ArgmaxOut1 [[buffer(2)]],
    device float* MtpTokEmbdOut [[buffer(3)]],
    constant Q4mCondLookupParams& p [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]])
{
    uint y0 = ArgmaxOut0[0];
    uint y1 = ArgmaxOut1[0];
    uint tok = (y0 == p.draft_tok) ? y1 : y0;
    if (tok >= p.vocab_size) {
        tok = (p.vocab_size > 0u) ? (p.vocab_size - 1u) : 0u;
    }
    ulong row_off = ulong(tok) * ulong(p.blocks_per_row) * 176ul;
    device const uchar* row_ptr = TokenEmbd + row_off;

    uint chunk = tid >> 6u;
    uint is_hi = (tid >> 5u) & 1u;
    uint lane  = tid & 31u;
    uint sh    = (chunk & 1u) * 16u + is_hi * 8u;
    uint qh_bit = 1u << (chunk * 2u + is_hi);

    for (uint b = 0u; b < p.blocks_per_row; ++b) {
        uint idx = b * 256u + tid;
        if (idx >= p.hidden_size) { break; }
        device const uchar* blk = row_ptr + ulong(b) * 176ul;
        float d = float(*(device const half*)(blk));
        float dmin = float(*(device const half*)(blk + 2u));
        uint sc_lo, sc_hi, m_lo, m_hi;
        q4m_unpack_k4_scales(blk, sc_lo, sc_hi, m_lo, m_hi);
        uint sc_w = (chunk < 2u) ? sc_lo : sc_hi;
        uint m_w  = (chunk < 2u) ? m_lo  : m_hi;
        float sc = float((sc_w >> sh) & 0xFFu);
        float m  = float((m_w  >> sh) & 0xFFu);
        uchar q_byte = blk[48u + chunk * 32u + lane];
        uchar qh_byte = blk[16u + lane];
        uint q4 = (is_hi != 0u) ? (q_byte >> 4u) : (q_byte & 0x0Fu);
        float q5 = float(q4 + (((qh_byte & qh_bit) != 0u) ? 16u : 0u));
        MtpTokEmbdOut[idx] = fma(d * sc, q5, -(dmin * m));
    }
}

// Dispatched with 1 threadgroup of 256 threads.
// Decodes Q8_0 row `tok` (34 bytes/32-elem block) directly into MtpTokEmbdOut.
kernel void tv_q4m_cond_lookup_embd_q8_0(
    device const uchar* TokenEmbd [[buffer(0)]],
    device const uint* ArgmaxOut0 [[buffer(1)]],
    device const uint* ArgmaxOut1 [[buffer(2)]],
    device float* MtpTokEmbdOut [[buffer(3)]],
    constant Q4mCondLookupParams& p [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    uint y0 = ArgmaxOut0[0];
    uint y1 = ArgmaxOut1[0];
    uint tok = (y0 == p.draft_tok) ? y1 : y0;
    if (tok >= p.vocab_size) {
        tok = (p.vocab_size > 0u) ? (p.vocab_size - 1u) : 0u;
    }
    ulong row_off = ulong(tok) * ulong(p.blocks_per_row) * 34ul;
    device const uchar* row_ptr = TokenEmbd + row_off;

    for (uint i = tid; i < p.hidden_size; i += tg_size) {
        uint b = i >> 5u;
        uint j = i & 31u;
        device const uchar* blk = row_ptr + ulong(b) * 34ul;
        float d = float(*(device const half*)(blk));
        float q = float(as_type<char>(blk[2u + j]));
        MtpTokEmbdOut[i] = d * q;
    }
}

// Dispatched with 1 threadgroup of 256 threads.
// Copies F32 row `tok` directly into MtpTokEmbdOut.
kernel void tv_q4m_cond_lookup_embd_f32(
    device const float* TokenEmbd [[buffer(0)]],
    device const uint* ArgmaxOut0 [[buffer(1)]],
    device const uint* ArgmaxOut1 [[buffer(2)]],
    device float* MtpTokEmbdOut [[buffer(3)]],
    constant Q4mCondLookupParams& p [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    uint y0 = ArgmaxOut0[0];
    uint y1 = ArgmaxOut1[0];
    uint tok = (y0 == p.draft_tok) ? y1 : y0;
    if (tok >= p.vocab_size) {
        tok = (p.vocab_size > 0u) ? (p.vocab_size - 1u) : 0u;
    }
    device const float* row_ptr = TokenEmbd + ulong(tok) * ulong(p.hidden_size);
    for (uint i = tid; i < p.hidden_size; i += tg_size) {
        MtpTokEmbdOut[i] = row_ptr[i];
    }
}

// Dispatched with 1 threadgroup of 256 threads.
// Selects ResHc = (ArgmaxOut0[0] == draft_tok) ? ResHc1 : ResHc0 on GPU,
// then computes enorm(TokEmbd) + global hnorm(ResHc) + per-stream concat into EhIn.
kernel void tv_q4m_cond_nextn_enorm_hnorm_concat(
    device const float* TokEmbd [[buffer(0)]],
    device const float* ResHc0 [[buffer(1)]],
    device const float* ResHc1 [[buffer(2)]],
    device const uint* ArgmaxOut0 [[buffer(3)]],
    device const float* Enorm [[buffer(4)]],
    device const float* Hnorm [[buffer(5)]],
    device float* EhIn [[buffer(6)]],
    constant Q4mCondNextnNormParams& p [[buffer(7)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    device const float* ResHc = (ArgmaxOut0[0] == p.draft_tok) ? ResHc1 : ResHc0;
    uint h_dim = p.hidden_size;
    uint hc_dim = p.hc_count * h_dim;
    threadgroup float tg_e[256];
    threadgroup float tg_h[256];

    float sq_e = 0.0f;
    for (uint i = tid; i < h_dim; i += tg_size) {
        float v = TokEmbd[i];
        sq_e = fma(v, v, sq_e);
    }
    float sq_h = 0.0f;
    for (uint i = tid; i < hc_dim; i += tg_size) {
        float v = ResHc[i];
        sq_h = fma(v, v, sq_h);
    }
    tg_e[tid] = sq_e;
    tg_h[tid] = sq_h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            tg_e[tid] += tg_e[tid + s];
            tg_h[tid] += tg_h[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_e = rsqrt(tg_e[0] / float(h_dim) + p.eps);
    float inv_h = rsqrt(tg_h[0] / float(hc_dim) + p.eps);

    uint stride = 2u * h_dim;
    for (uint s = 0u; s < p.hc_count; ++s) {
        uint out_base = s * stride;
        uint h_base = s * h_dim;
        for (uint i = tid; i < h_dim; i += tg_size) {
            EhIn[out_base + i] = TokEmbd[i] * inv_e * Enorm[i];
            EhIn[out_base + h_dim + i] = ResHc[h_base + i] * inv_h * Hnorm[h_base + i];
        }
    }
}

// -----------------------------------------------------------------------------
// 2) Vectorized GPU-to-GPU f32 buffer copy for state snapshot / rollback
// -----------------------------------------------------------------------------

// Dispatched with grid = (ceil(ceil(count/4) / 256), 1, 1), tg = (256, 1, 1).
kernel void tv_q4m_copy_f32(
    device const float* Src [[buffer(0)]],
    device float* Dst [[buffer(1)]],
    constant Q4mCopyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint idx4 = gid * 4u;
    if (idx4 + 3u < p.count) {
        *(device float4*)(Dst + idx4) = *(device const float4*)(Src + idx4);
    } else {
        for (uint i = idx4; i < p.count; ++i) {
            Dst[i] = Src[i];
        }
    }
}

// -----------------------------------------------------------------------------
// 3) Batched M<=4 grouped RMSNorm across Hyper-Connection streams
// -----------------------------------------------------------------------------

// Dispatched with grid = (hc_count, m_tokens, 1), tg = (256, 1, 1).
// Identical accumulation order to single-token tv_q4r_hc_grouped_rmsnorm.
kernel void tv_q4r_hc_grouped_rms_norm_m(
    device const float* ResHc [[buffer(0)]],
    device const float* NormW [[buffer(1)]],
    device float* HcXn [[buffer(2)]],
    constant Q4mHcNormMParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint2 tg_sz [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint tid = tptg.x;
    uint tg_size = tg_sz.x;
    uint s = tgid.x;
    uint m = tgid.y;
    if (s >= p.hc_count || m >= p.m_tokens) { return; }
    uint w_base = s * p.hidden_size;
    uint base = (m * p.hc_count + s) * p.hidden_size;
    float sq = 0.0f;
    if ((p.hidden_size & 3u) == 0u) {
        uint n4 = p.hidden_size >> 2u;
        device const float4* r4 = reinterpret_cast<device const float4*>(ResHc + base);
        float4 s4 = float4(0.0f);
        for (uint i = tid; i < n4; i += tg_size) {
            float4 v = r4[i];
            s4 = fma(v, v, s4);
        }
        sq = (s4.x + s4.y) + (s4.z + s4.w);
    } else {
        for (uint i = tid; i < p.hidden_size; i += tg_size) {
            float v = ResHc[base + i];
            sq = fma(v, v, sq);
        }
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
        device const float4* w4 = reinterpret_cast<device const float4*>(NormW + w_base);
        device float4* o4 = reinterpret_cast<device float4*>(HcXn + base);
        for (uint i = tid; i < n4; i += tg_size) {
            o4[i] = r4[i] * inv_rms * w4[i];
        }
    } else {
        for (uint i = tid; i < p.hidden_size; i += tg_size) {
            HcXn[base + i] = ResHc[base + i] * inv_rms * NormW[w_base + i];
        }
    }
}

// -----------------------------------------------------------------------------
// 4) Bit-exact M<=4 Q8_0 row dot-product primitives (4 lanes per Q8_0 block)
// -----------------------------------------------------------------------------

// Reads 1 weight row ONCE and computes dot(W[row], X[m]) for all m in 0..m_tokens (<=4).
// Identical accumulation order to single-token q4r_q8_0_row_dot.
inline float q4m_dot8(float4 qa, float4 qb, device const float* xp) {
    device const float4* v = reinterpret_cast<device const float4*>(xp);
    float4 s = fma(qb, v[1], qa * v[0]);
    return (s.x + s.y) + (s.z + s.w);
}

inline void q4m_acc2(
    float4 q0a, float4 q0b, float4 q1a, float4 q1b,
    float d0, float d1, device const float* xp,
    thread float& a0, thread float& a1)
{
    device const float4* v = reinterpret_cast<device const float4*>(xp);
    float4 xa = v[0], xb = v[1];
    float4 s0 = fma(q0b, xb, q0a * xa), s1 = fma(q1b, xb, q1a * xa);
    a0 = fma(d0, (s0.x + s0.y) + (s0.z + s0.w), a0);
    a1 = fma(d1, (s1.x + s1.y) + (s1.z + s1.w), a1);
}

inline void q4m_q8_0_row_dot1_m(
    device const float* X,
    device const uchar* row_ptr,
    uint blocks,
    uint in_dim,
    uint m_tokens,
    uint lane,
    thread float* out_acc)
{
    uint blk_in_warp = lane >> 2u, sub_q = lane & 3u;
    uint q_off = 2u + (sub_q << 3u), x_off = sub_q << 3u;
    ulong stride = ulong(in_dim);
    if (m_tokens == 2u) {
        float a0 = 0.0f, a1 = 0.0f;
        device const float* X0 = X;
        device const float* X1 = X + stride;
        for (uint b = blk_in_warp; b < blocks; b += 8u) {
            device const uchar* blk = row_ptr + ulong(b) * 34ul;
            uint k_base = b * 32u + x_off;
            float d = float(*(device const half*)(blk));
            if (k_base + 8u <= in_dim) {
                device const packed_char4* qv = reinterpret_cast<device const packed_char4*>(blk + q_off);
                float4 qa = float4(char4(qv[0])), qb = float4(char4(qv[1]));
                a0 = fma(d, q4m_dot8(qa, qb, X0 + k_base), a0);
                a1 = fma(d, q4m_dot8(qa, qb, X1 + k_base), a1);
            } else {
                float sub0 = 0.0f, sub1 = 0.0f;
                for (uint j = 0u; j < 8u; ++j) {
                    uint idx = k_base + j;
                    if (idx < in_dim) {
                        float q = float(as_type<char>(blk[q_off + j]));
                        sub0 = fma(q, X0[idx], sub0); sub1 = fma(q, X1[idx], sub1);
                    }
                }
                a0 = fma(d, sub0, a0); a1 = fma(d, sub1, a1);
            }
        }
        out_acc[0] = simd_sum(a0); out_acc[1] = simd_sum(a1);
        return;
    }
    if (m_tokens == 4u) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        device const float* X0 = X;
        device const float* X1 = X + stride;
        device const float* X2 = X + 2ul * stride;
        device const float* X3 = X + 3ul * stride;
        for (uint b = blk_in_warp; b < blocks; b += 8u) {
            device const uchar* blk = row_ptr + ulong(b) * 34ul;
            uint k_base = b * 32u + x_off;
            float d = float(*(device const half*)(blk));
            if (k_base + 8u <= in_dim) {
                device const packed_char4* qv = reinterpret_cast<device const packed_char4*>(blk + q_off);
                float4 qa = float4(char4(qv[0])), qb = float4(char4(qv[1]));
                a0 = fma(d, q4m_dot8(qa, qb, X0 + k_base), a0);
                a1 = fma(d, q4m_dot8(qa, qb, X1 + k_base), a1);
                a2 = fma(d, q4m_dot8(qa, qb, X2 + k_base), a2);
                a3 = fma(d, q4m_dot8(qa, qb, X3 + k_base), a3);
            } else {
                float sub0 = 0.0f, sub1 = 0.0f, sub2 = 0.0f, sub3 = 0.0f;
                for (uint j = 0u; j < 8u; ++j) {
                    uint idx = k_base + j;
                    if (idx < in_dim) {
                        float q = float(as_type<char>(blk[q_off + j]));
                        sub0 = fma(q, X0[idx], sub0); sub1 = fma(q, X1[idx], sub1);
                        sub2 = fma(q, X2[idx], sub2); sub3 = fma(q, X3[idx], sub3);
                    }
                }
                a0 = fma(d, sub0, a0); a1 = fma(d, sub1, a1);
                a2 = fma(d, sub2, a2); a3 = fma(d, sub3, a3);
            }
        }
        out_acc[0] = simd_sum(a0); out_acc[1] = simd_sum(a1);
        out_acc[2] = simd_sum(a2); out_acc[3] = simd_sum(a3);
        return;
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint b = blk_in_warp; b < blocks; b += 8u) {
        device const uchar* blk = row_ptr + ulong(b) * 34ul;
        uint k_base = b * 32u + x_off;
        float d = float(*(device const half*)(blk));
        if (k_base + 8u <= in_dim) {
            device const packed_char4* qv = reinterpret_cast<device const packed_char4*>(blk + q_off);
            float4 qa = float4(char4(qv[0])), qb = float4(char4(qv[1]));
            for (uint m = 0u; m < m_tokens; ++m) {
                acc[m] = fma(d, q4m_dot8(qa, qb, X + ulong(m) * stride + k_base), acc[m]);
            }
        } else {
            for (uint m = 0u; m < m_tokens; ++m) {
                device const float* xm = X + ulong(m) * stride;
                float sub = 0.0f;
                for (uint j = 0u; j < 8u; ++j) {
                    uint idx = k_base + j;
                    if (idx < in_dim) { sub = fma(float(as_type<char>(blk[q_off + j])), xm[idx], sub); }
                }
                acc[m] = fma(d, sub, acc[m]);
            }
        }
    }
    for (uint m = 0u; m < m_tokens; ++m) { out_acc[m] = simd_sum(acc[m]); }
}

// Reads 2 weight rows (r0, r1) ONCE and computes dot(r0, X[m]) and dot(r1, X[m]) for all m < m_tokens.
// Identical accumulation order to single-token q4r_q8_0_row_dot2.
inline void q4m_q8_0_row_dot2_m(
    device const float* X,
    device const uchar* r0,
    device const uchar* r1,
    uint blocks,
    uint in_dim,
    uint m_tokens,
    uint lane,
    thread float* out0,
    thread float* out1)
{
    uint blk_in_warp = lane >> 2u, sub_q = lane & 3u;
    uint q_off = 2u + (sub_q << 3u), x_off = sub_q << 3u;
    ulong stride = ulong(in_dim);
    if (m_tokens == 2u) {
        float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
        device const float* X0 = X;
        device const float* X1 = X + stride;
        for (uint b = blk_in_warp; b < blocks; b += 8u) {
            ulong boff = ulong(b) * 34ul;
            device const uchar* b0 = r0 + boff;
            device const uchar* b1 = r1 + boff;
            uint k_base = b * 32u + x_off;
            float d0 = float(*(device const half*)(b0)), d1 = float(*(device const half*)(b1));
            if (k_base + 8u <= in_dim) {
                device const packed_char4* q0 = reinterpret_cast<device const packed_char4*>(b0 + q_off);
                device const packed_char4* q1 = reinterpret_cast<device const packed_char4*>(b1 + q_off);
                float4 q0a = float4(char4(q0[0])), q0b = float4(char4(q0[1]));
                float4 q1a = float4(char4(q1[0])), q1b = float4(char4(q1[1]));
                q4m_acc2(q0a, q0b, q1a, q1b, d0, d1, X0 + k_base, a00, a10);
                q4m_acc2(q0a, q0b, q1a, q1b, d0, d1, X1 + k_base, a01, a11);
            } else {
                float s00 = 0.0f, s10 = 0.0f, s01 = 0.0f, s11 = 0.0f;
                for (uint j = 0u; j < 8u; ++j) {
                    uint idx = k_base + j;
                    if (idx < in_dim) {
                        float qv0 = float(as_type<char>(b0[q_off + j])), qv1 = float(as_type<char>(b1[q_off + j]));
                        float xv0 = X0[idx], xv1 = X1[idx];
                        s00 = fma(qv0, xv0, s00); s10 = fma(qv1, xv0, s10);
                        s01 = fma(qv0, xv1, s01); s11 = fma(qv1, xv1, s11);
                    }
                }
                a00 = fma(d0, s00, a00); a10 = fma(d1, s10, a10);
                a01 = fma(d0, s01, a01); a11 = fma(d1, s11, a11);
            }
        }
        out0[0] = simd_sum(a00); out0[1] = simd_sum(a01);
        out1[0] = simd_sum(a10); out1[1] = simd_sum(a11);
        return;
    }
    if (m_tokens == 4u) {
        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
        device const float* X0 = X;
        device const float* X1 = X + stride;
        device const float* X2 = X + 2ul * stride;
        device const float* X3 = X + 3ul * stride;
        for (uint b = blk_in_warp; b < blocks; b += 8u) {
            ulong boff = ulong(b) * 34ul;
            device const uchar* b0 = r0 + boff;
            device const uchar* b1 = r1 + boff;
            uint k_base = b * 32u + x_off;
            float d0 = float(*(device const half*)(b0)), d1 = float(*(device const half*)(b1));
            if (k_base + 8u <= in_dim) {
                device const packed_char4* q0 = reinterpret_cast<device const packed_char4*>(b0 + q_off);
                device const packed_char4* q1 = reinterpret_cast<device const packed_char4*>(b1 + q_off);
                float4 q0a = float4(char4(q0[0])), q0b = float4(char4(q0[1]));
                float4 q1a = float4(char4(q1[0])), q1b = float4(char4(q1[1]));
                q4m_acc2(q0a, q0b, q1a, q1b, d0, d1, X0 + k_base, a00, a10);
                q4m_acc2(q0a, q0b, q1a, q1b, d0, d1, X1 + k_base, a01, a11);
                q4m_acc2(q0a, q0b, q1a, q1b, d0, d1, X2 + k_base, a02, a12);
                q4m_acc2(q0a, q0b, q1a, q1b, d0, d1, X3 + k_base, a03, a13);
            } else {
                float s00 = 0.0f, s10 = 0.0f, s01 = 0.0f, s11 = 0.0f;
                float s02 = 0.0f, s12 = 0.0f, s03 = 0.0f, s13 = 0.0f;
                for (uint j = 0u; j < 8u; ++j) {
                    uint idx = k_base + j;
                    if (idx < in_dim) {
                        float qv0 = float(as_type<char>(b0[q_off + j])), qv1 = float(as_type<char>(b1[q_off + j]));
                        float xv0 = X0[idx], xv1 = X1[idx], xv2 = X2[idx], xv3 = X3[idx];
                        s00 = fma(qv0, xv0, s00); s10 = fma(qv1, xv0, s10);
                        s01 = fma(qv0, xv1, s01); s11 = fma(qv1, xv1, s11);
                        s02 = fma(qv0, xv2, s02); s12 = fma(qv1, xv2, s12);
                        s03 = fma(qv0, xv3, s03); s13 = fma(qv1, xv3, s13);
                    }
                }
                a00 = fma(d0, s00, a00); a10 = fma(d1, s10, a10);
                a01 = fma(d0, s01, a01); a11 = fma(d1, s11, a11);
                a02 = fma(d0, s02, a02); a12 = fma(d1, s12, a12);
                a03 = fma(d0, s03, a03); a13 = fma(d1, s13, a13);
            }
        }
        out0[0] = simd_sum(a00); out0[1] = simd_sum(a01); out0[2] = simd_sum(a02); out0[3] = simd_sum(a03);
        out1[0] = simd_sum(a10); out1[1] = simd_sum(a11); out1[2] = simd_sum(a12); out1[3] = simd_sum(a13);
        return;
    }
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint b = blk_in_warp; b < blocks; b += 8u) {
        ulong boff = ulong(b) * 34ul;
        device const uchar* b0 = r0 + boff;
        device const uchar* b1 = r1 + boff;
        uint k_base = b * 32u + x_off;
        float d0 = float(*(device const half*)(b0)), d1 = float(*(device const half*)(b1));
        if (k_base + 8u <= in_dim) {
            device const packed_char4* q0 = reinterpret_cast<device const packed_char4*>(b0 + q_off);
            device const packed_char4* q1 = reinterpret_cast<device const packed_char4*>(b1 + q_off);
            float4 q0a = float4(char4(q0[0])), q0b = float4(char4(q0[1]));
            float4 q1a = float4(char4(q1[0])), q1b = float4(char4(q1[1]));
            for (uint m = 0u; m < m_tokens; ++m) {
                q4m_acc2(q0a, q0b, q1a, q1b, d0, d1, X + ulong(m) * stride + k_base, acc0[m], acc1[m]);
            }
        } else {
            for (uint m = 0u; m < m_tokens; ++m) {
                device const float* xm = X + ulong(m) * stride;
                float s0 = 0.0f, s1 = 0.0f;
                for (uint j = 0u; j < 8u; ++j) {
                    uint idx = k_base + j;
                    if (idx < in_dim) {
                        float qv0 = float(as_type<char>(b0[q_off + j])), qv1 = float(as_type<char>(b1[q_off + j]));
                        float xv = xm[idx];
                        s0 = fma(qv0, xv, s0); s1 = fma(qv1, xv, s1);
                    }
                }
                acc0[m] = fma(d0, s0, acc0[m]); acc1[m] = fma(d1, s1, acc1[m]);
            }
        }
    }
    for (uint m = 0u; m < m_tokens; ++m) { out0[m] = simd_sum(acc0[m]); out1[m] = simd_sum(acc1[m]); }
}

// -----------------------------------------------------------------------------
// 5) Generalized M<=4 batched Q8_0 GEMM and fused Qwen4 HC / Shared-Expert kernels
// -----------------------------------------------------------------------------

// 2 rows per SIMD-group, 2 SIMD-groups per threadgroup (4 rows/TG):
// grid = (ceil(out_dim/4), 1, 1), tg = (32, 2, 1).
kernel void tv_q4r_gemm_m_q8_0(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Q4mGemmMParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row0 = (tgid.x * 2u + tptg.y) * 2u;
    if (row0 >= p.out_dim) { return; }
    uint lane = tptg.x;
    ulong row_bytes = ulong(p.blocks_per_row) * 34ul;
    if (row0 + 1u < p.out_dim) {
        device const uchar* r0 = W + ulong(row0) * row_bytes;
        float res0[4], res1[4];
        q4m_q8_0_row_dot2_m(X, r0, r0 + row_bytes, p.blocks_per_row, p.in_dim, p.m_tokens, lane, res0, res1);
        if (lane == 0u) {
            for (uint m = 0u; m < p.m_tokens; ++m) {
                ulong out_base = ulong(m) * ulong(p.out_dim) + row0;
                Out[out_base] = res0[m];
                Out[out_base + 1u] = res1[m];
            }
        }
    } else {
        float res[4];
        q4m_q8_0_row_dot1_m(X, W + ulong(row0) * row_bytes, p.blocks_per_row, p.in_dim, p.m_tokens, lane, res);
        if (lane == 0u) {
            for (uint m = 0u; m < p.m_tokens; ++m) {
                Out[ulong(m) * ulong(p.out_dim) + row0] = res[m];
            }
        }
    }
}

// Fused M<=4 HC down_inject Q8_0 GEMM + scale(inv_hc) + SiLU:
// grid = (ceil((n_lo + n_inj)/4), 1, 1), tg = (32, 2, 1).
kernel void tv_q4r_hc_down_inject_silu_m_q8_0(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* LoSilu [[buffer(2)]],
    device float* Inject [[buffer(3)]],
    constant Q4mHcDownSiluMParams& p [[buffer(4)]],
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
        float res0[4], res1[4];
        q4m_q8_0_row_dot2_m(X, r0, r0 + row_bytes, p.blocks_per_row, p.in_dim, p.m_tokens, lane, res0, res1);
        if (lane == 0u) {
            uint r1 = row0 + 1u;
            for (uint m = 0u; m < p.m_tokens; ++m) {
                float v0 = res0[m] * p.inv_hc;
                float v1 = res1[m] * p.inv_hc;
                if (row0 < p.n_lo) {
                    LoSilu[m * p.n_lo + row0] = q4m_silu(v0);
                } else {
                    Inject[m * p.n_inj + (row0 - p.n_lo)] = v0;
                }
                if (r1 < p.n_lo) {
                    LoSilu[m * p.n_lo + r1] = q4m_silu(v1);
                } else {
                    Inject[m * p.n_inj + (r1 - p.n_lo)] = v1;
                }
            }
        }
    } else {
        float res[4];
        q4m_q8_0_row_dot1_m(X, W + ulong(row0) * row_bytes, p.blocks_per_row, p.in_dim, p.m_tokens, lane, res);
        if (lane == 0u) {
            for (uint m = 0u; m < p.m_tokens; ++m) {
                float v = res[m] * p.inv_hc;
                if (row0 < p.n_lo) {
                    LoSilu[m * p.n_lo + row0] = q4m_silu(v);
                } else {
                    Inject[m * p.n_inj + (row0 - p.n_lo)] = v;
                }
            }
        }
    }
}

// Fused M<=4 HC up Q8_0 GEMM + sigmoid mix reduce into Cur[m]:
// grid = (ceil(hidden_size/4), 1, 1), tg = (32, 2, 1).
kernel void tv_q4r_hc_up_mix_reduce_m_q8_0(
    device const float* HcLoSilu [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device const float* HcXn [[buffer(2)]],
    device float* Cur [[buffer(3)]],
    constant Q4mHcUpMixMParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint d0 = (tgid.x * 2u + tptg.y) * 2u;
    if (d0 >= p.hidden_size) { return; }
    uint lane = tptg.x;
    ulong row_bytes = ulong(p.blocks_per_row) * 34ul;
    ulong stream_bytes = ulong(p.hidden_size) * row_bytes;
    uint hc_dim = p.hc_count * p.hidden_size;
    if (d0 + 1u < p.hidden_size) {
        if (p.m_tokens == 2u) {
            float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
            if (p.blocks_per_row == 8u && p.in_dim == 256u) {
                uint blk_in_warp = lane >> 2u;
                uint sub_q = lane & 3u;
                uint q_off = 2u + (sub_q << 3u);
                uint k_base = blk_in_warp * 32u + (sub_q << 3u);
                ulong boff = ulong(blk_in_warp) * 34ul;
                device const float4* xp0 = reinterpret_cast<device const float4*>(HcLoSilu + k_base);
                device const float4* xp1 = reinterpret_cast<device const float4*>(HcLoSilu + 256ul + k_base);
                float4 x0a = xp0[0], x0b = xp0[1];
                float4 x1a = xp1[0], x1b = xp1[1];
                for (uint s = 0u; s < p.hc_count; ++s) {
                    device const uchar* r0 = W + ulong(s) * stream_bytes + ulong(d0) * row_bytes;
                    device const uchar* b0 = r0 + boff;
                    device const uchar* b1 = r0 + row_bytes + boff;
                    float d0s = float(*(device const half*)(b0));
                    float d1s = float(*(device const half*)(b1));
                    device const packed_char4* q0 = reinterpret_cast<device const packed_char4*>(b0 + q_off);
                    device const packed_char4* q1 = reinterpret_cast<device const packed_char4*>(b1 + q_off);
                    float4 q0a = float4(char4(q0[0])), q0b = float4(char4(q0[1]));
                    float4 q1a = float4(char4(q1[0])), q1b = float4(char4(q1[1]));
                    float4 s00 = fma(q0b, x0b, q0a * x0a), s10 = fma(q1b, x0b, q1a * x0a);
                    float4 s01 = fma(q0b, x1b, q0a * x1a), s11 = fma(q1b, x1b, q1a * x1a);
                    float g00 = simd_sum(fma(d0s, (s00.x + s00.y) + (s00.z + s00.w), 0.0f));
                    float g10 = simd_sum(fma(d1s, (s10.x + s10.y) + (s10.z + s10.w), 0.0f));
                    float g01 = simd_sum(fma(d0s, (s01.x + s01.y) + (s01.z + s01.w), 0.0f));
                    float g11 = simd_sum(fma(d1s, (s11.x + s11.y) + (s11.z + s11.w), 0.0f));
                    if (lane == 0u) {
                        uint idx0 = s * p.hidden_size + d0;
                        uint idx1 = hc_dim + idx0;
                        acc00 = fma(HcXn[idx0], q4m_sigmoid(g00), acc00);
                        acc10 = fma(HcXn[idx0 + 1u], q4m_sigmoid(g10), acc10);
                        acc01 = fma(HcXn[idx1], q4m_sigmoid(g01), acc01);
                        acc11 = fma(HcXn[idx1 + 1u], q4m_sigmoid(g11), acc11);
                    }
                }
            } else {
                for (uint s = 0u; s < p.hc_count; ++s) {
                    device const uchar* r0 = W + ulong(s) * stream_bytes + ulong(d0) * row_bytes;
                    float g0[2], g1[2];
                    q4m_q8_0_row_dot2_m(
                        HcLoSilu, r0, r0 + row_bytes, p.blocks_per_row, p.in_dim, 2u, lane, g0, g1);
                    if (lane == 0u) {
                        uint idx0 = s * p.hidden_size + d0;
                        uint idx1 = hc_dim + idx0;
                        acc00 = fma(HcXn[idx0], q4m_sigmoid(g0[0]), acc00);
                        acc10 = fma(HcXn[idx0 + 1u], q4m_sigmoid(g1[0]), acc10);
                        acc01 = fma(HcXn[idx1], q4m_sigmoid(g0[1]), acc01);
                        acc11 = fma(HcXn[idx1 + 1u], q4m_sigmoid(g1[1]), acc11);
                    }
                }
            }
            if (lane == 0u) {
                Cur[d0] = acc00 * p.inv_hc;
                Cur[d0 + 1u] = acc10 * p.inv_hc;
                Cur[p.hidden_size + d0] = acc01 * p.inv_hc;
                Cur[p.hidden_size + d0 + 1u] = acc11 * p.inv_hc;
            }
            return;
        }
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint s = 0u; s < p.hc_count; ++s) {
            device const uchar* r0 = W + ulong(s) * stream_bytes + ulong(d0) * row_bytes;
            float g0[4], g1[4];
            q4m_q8_0_row_dot2_m(
                HcLoSilu, r0, r0 + row_bytes, p.blocks_per_row, p.in_dim, p.m_tokens, lane, g0, g1);
            if (lane == 0u) {
                uint s_off = s * p.hidden_size + d0;
                for (uint m = 0u; m < p.m_tokens; ++m) {
                    uint idx = m * hc_dim + s_off;
                    acc0[m] = fma(HcXn[idx], q4m_sigmoid(g0[m]), acc0[m]);
                    acc1[m] = fma(HcXn[idx + 1u], q4m_sigmoid(g1[m]), acc1[m]);
                }
            }
        }
        if (lane == 0u) {
            for (uint m = 0u; m < p.m_tokens; ++m) {
                uint out_base = m * p.hidden_size + d0;
                Cur[out_base] = acc0[m] * p.inv_hc;
                Cur[out_base + 1u] = acc1[m] * p.inv_hc;
            }
        }
    } else {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint s = 0u; s < p.hc_count; ++s) {
            device const uchar* r0 = W + ulong(s) * stream_bytes + ulong(d0) * row_bytes;
            float g[4];
            q4m_q8_0_row_dot1_m(
                HcLoSilu, r0, p.blocks_per_row, p.in_dim, p.m_tokens, lane, g);
            if (lane == 0u) {
                uint s_off = s * p.hidden_size + d0;
                for (uint m = 0u; m < p.m_tokens; ++m) {
                    uint idx = m * hc_dim + s_off;
                    acc[m] = fma(HcXn[idx], q4m_sigmoid(g[m]), acc[m]);
                }
            }
        }
        if (lane == 0u) {
            for (uint m = 0u; m < p.m_tokens; ++m) {
                Cur[m * p.hidden_size + d0] = acc[m] * p.inv_hc;
            }
        }
    }
}

// Fused M<=4 Q8_0 output projection + HC residual combine:
// grid = (ceil(out_dim/4), 1, 1), tg = (32, 2, 1).
kernel void tv_q4r_gemm_m_q8_0_hc_combine(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device const float* Inject [[buffer(2)]],
    device float* ResHc [[buffer(3)]],
    constant Q4mGemmMHcParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row0 = (tgid.x * 2u + tptg.y) * 2u;
    if (row0 >= p.out_dim) { return; }
    uint lane = tptg.x;
    ulong row_bytes = ulong(p.blocks_per_row) * 34ul;
    if (row0 + 1u < p.out_dim) {
        device const uchar* r0 = W + ulong(row0) * row_bytes;
        float res0[4], res1[4];
        q4m_q8_0_row_dot2_m(X, r0, r0 + row_bytes, p.blocks_per_row, p.in_dim, p.m_tokens, lane, res0, res1);
        if (lane == 0u) {
            for (uint m = 0u; m < p.m_tokens; ++m) {
                uint inj_base = m * p.hc_count;
                for (uint s = 0u; s < p.hc_count; ++s) {
                    float w = 2.0f * q4m_sigmoid(Inject[inj_base + s]);
                    uint base = (m * p.hc_count + s) * p.out_dim + row0;
                    ResHc[base] = fma(w, res0[m], ResHc[base]);
                    ResHc[base + 1u] = fma(w, res1[m], ResHc[base + 1u]);
                }
            }
        }
    } else {
        float res[4];
        q4m_q8_0_row_dot1_m(X, W + ulong(row0) * row_bytes, p.blocks_per_row, p.in_dim, p.m_tokens, lane, res);
        if (lane == 0u) {
            for (uint m = 0u; m < p.m_tokens; ++m) {
                uint inj_base = m * p.hc_count;
                for (uint s = 0u; s < p.hc_count; ++s) {
                    float w = 2.0f * q4m_sigmoid(Inject[inj_base + s]);
                    uint idx = (m * p.hc_count + s) * p.out_dim + row0;
                    ResHc[idx] = fma(w, res[m], ResHc[idx]);
                }
            }
        }
    }
}

// Fused M<=4 shared-expert gate + up + SwiGLU for Q8_0 (1 row per SG, 2 SGs/TG):
// grid = (ceil(out_dim/2), 1, 1), tg = (32, 2, 1).
kernel void tv_q4r_shexp_gate_up_swiglu_m_q8_0(
    device const float* X [[buffer(0)]],
    device const uchar* GateW [[buffer(1)]],
    device const uchar* UpW [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant Q4mGemmMParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    ulong row_off = ulong(row) * ulong(p.blocks_per_row) * 34ul;
    if (p.m_tokens == 2u) {
        float g[2], u[2];
        q4m_q8_0_row_dot2_m(
            X, GateW + row_off, UpW + row_off, p.blocks_per_row, p.in_dim, 2u, tptg.x, g, u);
        if (tptg.x == 0u) {
            Out[row] = q4m_silu(g[0]) * u[0];
            Out[p.out_dim + row] = q4m_silu(g[1]) * u[1];
        }
        return;
    }
    float g[4], u[4];
    q4m_q8_0_row_dot2_m(
        X, GateW + row_off, UpW + row_off, p.blocks_per_row, p.in_dim, p.m_tokens, tptg.x, g, u);
    if (tptg.x == 0u) {
        for (uint m = 0u; m < p.m_tokens; ++m) {
            Out[m * p.out_dim + row] = q4m_silu(g[m]) * u[m];
        }
    }
}

// Fused M<=4 shared-expert Q8_0 down + gated add with MoE FfnOut + HC residual combine:
// grid = (ceil(out_dim/4), 1, 1), tg = (32, 2, 1).
kernel void tv_q4r_shexp_down_ffn_combine_m_q8_0(
    device const float* ShexpHidden [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device const float* FfnOut [[buffer(2)]],
    device const float* TopWeights [[buffer(3)]],
    device const float* Inject [[buffer(4)]],
    device float* ResHc [[buffer(5)]],
    constant Q4mShexpDownMHcParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row0 = (tgid.x * 2u + tptg.y) * 2u;
    if (row0 >= p.out_dim) { return; }
    uint lane = tptg.x;
    ulong row_bytes = ulong(p.blocks_per_row) * 34ul;
    uint tw_stride = p.top_k + 1u;
    if (row0 + 1u < p.out_dim) {
        device const uchar* r0 = W + ulong(row0) * row_bytes;
        float sh0[4], sh1[4];
        q4m_q8_0_row_dot2_m(
            ShexpHidden, r0, r0 + row_bytes, p.blocks_per_row, p.in_dim, p.m_tokens, lane, sh0, sh1);
        if (lane == 0u) {
            for (uint m = 0u; m < p.m_tokens; ++m) {
                float scale = TopWeights[m * tw_stride + p.top_k];
                uint ffn_base = m * p.out_dim + row0;
                float t0 = fma(scale, sh0[m], FfnOut[ffn_base]);
                float t1 = fma(scale, sh1[m], FfnOut[ffn_base + 1u]);
                uint inj_base = m * p.hc_count;
                for (uint s = 0u; s < p.hc_count; ++s) {
                    float w = 2.0f * q4m_sigmoid(Inject[inj_base + s]);
                    uint base = (m * p.hc_count + s) * p.out_dim + row0;
                    ResHc[base] = fma(w, t0, ResHc[base]);
                    ResHc[base + 1u] = fma(w, t1, ResHc[base + 1u]);
                }
            }
        }
    } else {
        float sh[4];
        q4m_q8_0_row_dot1_m(
            ShexpHidden, W + ulong(row0) * row_bytes, p.blocks_per_row, p.in_dim, p.m_tokens, lane, sh);
        if (lane == 0u) {
            for (uint m = 0u; m < p.m_tokens; ++m) {
                float scale = TopWeights[m * tw_stride + p.top_k];
                float t = fma(scale, sh[m], FfnOut[m * p.out_dim + row0]);
                uint inj_base = m * p.hc_count;
                for (uint s = 0u; s < p.hc_count; ++s) {
                    float w = 2.0f * q4m_sigmoid(Inject[inj_base + s]);
                    uint idx = (m * p.hc_count + s) * p.out_dim + row0;
                    ResHc[idx] = fma(w, t, ResHc[idx]);
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 6) Fused DeltaNet step + RMSNorm + sigmoid gate + state snapshot write
// -----------------------------------------------------------------------------

// Identical math to tv_q4r_deltanet_fused_step_norm_gate, writing s_new to both
// State and SnapState in a single pass (eliminates separate copy_f32 + barrier).
kernel void tv_q4m_deltanet_fused_step_norm_gate_snap(
    device const float* QkvConv [[buffer(0)]], device const float* QkvZ [[buffer(1)]],
    device const float* Ba [[buffer(2)]], device const float* SsmA [[buffer(3)]],
    device const float* DtBias [[buffer(4)]], device const float* SsmNorm [[buffer(5)]],
    device float* State [[buffer(6)]], device float* DnOut [[buffer(7)]],
    device float* SnapState [[buffer(8)]], constant Q4mDeltaNetParams& p [[buffer(9)]],
    uint vh [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (vh >= p.num_v_heads) { return; }
    uint kh = vh % p.num_k_heads, k_total = p.num_k_heads * p.k_dim;
    uint q_base = kh * p.k_dim, k_base = k_total + kh * p.k_dim;
    uint v_base = 2u * k_total + vh * p.v_dim, z_base = p.conv_channels + vh * p.v_dim;
    threadgroup float tg_q[256], tg_k[256], tg_out[256], tg_red0[256], tg_red1[256];

    float sq_q = 0.0f, sq_k = 0.0f;
    for (uint i = tid; i < p.k_dim; i += tg_size) {
        float qv = QkvConv[q_base + i], kv = QkvConv[k_base + i];
        tg_q[i] = qv; tg_k[i] = kv;
        sq_q = fma(qv, qv, sq_q); sq_k = fma(kv, kv, sq_k);
    }
    tg_red0[tid] = sq_q; tg_red1[tid] = sq_k;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_red0[tid] += tg_red0[tid + s]; tg_red1[tid] += tg_red1[tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_q = rsqrt(tg_red0[0] + p.eps) * rsqrt(float(p.k_dim)), inv_k = rsqrt(tg_red1[0] + p.eps);
    for (uint i = tid; i < p.k_dim; i += tg_size) { tg_q[i] *= inv_q; tg_k[i] *= inv_k; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float beta = q4m_sigmoid(Ba[vh]);
    float a_in = Ba[p.num_v_heads + vh] + DtBias[vh];
    float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
    float decay = exp(sp * SsmA[vh]);
    ulong s_base = ulong(vh) * ulong(p.k_dim) * ulong(p.v_dim);
    float sq_out = 0.0f;
    if (p.k_dim == 128u && p.v_dim == 128u && tg_size == 256u) {
        uint half_k = tid >> 7u, j = tid & 127u, i_start = half_k * 64u;
        ulong col_base = s_base + ulong(i_start) * 128ul + ulong(j);
        float s_local[64], pred_part = 0.0f;
        for (uint ii = 0u; ii < 64u; ++ii) {
            float s_dec = State[col_base + ulong(ii) * 128ul] * decay;
            s_local[ii] = s_dec;
            pred_part = fma(s_dec, tg_k[i_start + ii], pred_part);
        }
        tg_red1[tid] = pred_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float delta = beta * (QkvConv[v_base + j] - (tg_red1[j] + tg_red1[j + 128u]));
        float out_part = 0.0f;
        for (uint ii = 0u; ii < 64u; ++ii) {
            float s_new = fma(tg_k[i_start + ii], delta, s_local[ii]);
            ulong idx = col_base + ulong(ii) * 128ul;
            State[idx] = s_new; SnapState[idx] = s_new;
            out_part = fma(s_new, tg_q[i_start + ii], out_part);
        }
        tg_out[tid] = out_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (half_k == 0u) {
            float out_val = tg_out[j] + tg_out[j + 128u];
            tg_out[j] = out_val; sq_out = out_val * out_val;
        }
    } else {
        for (uint j = tid; j < p.v_dim; j += tg_size) {
            float pred = 0.0f;
            for (uint i = 0u; i < p.k_dim; ++i) {
                pred = fma(State[s_base + ulong(i) * ulong(p.v_dim) + ulong(j)] * decay, tg_k[i], pred);
            }
            float delta = beta * (QkvConv[v_base + j] - pred), out_acc = 0.0f;
            for (uint i = 0u; i < p.k_dim; ++i) {
                ulong idx = s_base + ulong(i) * ulong(p.v_dim) + ulong(j);
                float s_new = fma(tg_k[i], delta, State[idx] * decay);
                State[idx] = s_new; SnapState[idx] = s_new;
                out_acc = fma(s_new, tg_q[i], out_acc);
            }
            tg_out[j] = out_acc; sq_out = fma(out_acc, out_acc, sq_out);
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
        DnOut[vh * p.v_dim + j] = tg_out[j] * inv_rms * SsmNorm[j] * q4m_sigmoid(QkvZ[z_base + j]);
    }
}
"#;
