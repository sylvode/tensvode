//! Embedded Metal Shading Language (MSL 2.4/3.0) kernels for native `Q4_0` dense and LM-head
//! projections (both single-token `M=1` and batched `M<=4`) in `MetalResidentQwen4Session`.
//!
//! Pure Metal 2.4/3.0 MSL only (no `bfloat`, no Apple9-only features; compatible with both
//! Apple M2 Max / Apple8 and Apple M5 Max GPUs).

#![allow(dead_code)]

/// Embedded MSL source for 4-lane-per-block pure-register `Q4_0` (18 bytes / 32 weights)
/// single-token (`M=1`) and batched (`M<=4`) GEMV/GEMM and fused HC / Shared-Expert kernels.
pub(crate) const MSL_QWEN4_Q4_KERNELS: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Q4rGemvParams { uint in_dim; uint out_dim; uint blocks_per_row; uint _pad; };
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

struct Q4mGemmMParams { uint in_dim; uint out_dim; uint blocks_per_row; uint m_tokens; };
struct Q4mHcDownSiluMParams {
    uint in_dim; uint n_lo; uint n_inj; uint blocks_per_row;
    float inv_hc; uint m_tokens; uint _pad0; uint _pad1;
};
struct Q4mHcUpMixMParams {
    uint in_dim; uint hidden_size; uint hc_count; uint blocks_per_row;
    float inv_hc; uint m_tokens; uint _pad0; uint _pad1;
};
struct Q4mGemmMHcParams {
    uint in_dim; uint out_dim; uint blocks_per_row; uint hc_count;
    uint m_tokens; uint _pad0; uint _pad1; uint _pad2;
};
struct Q4mShexpDownMHcParams {
    uint in_dim; uint out_dim; uint blocks_per_row; uint hc_count;
    uint top_k; uint m_tokens; uint _pad0; uint _pad1;
};

inline float q4_silu(float x) { return x / (1.0f + exp(-x)); }
inline float q4_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

// Standard GGML Q4_0 block (18 bytes per 32 weights):
// - bytes 0..2:  half d (2-byte aligned since 18 % 2 == 0)
// - bytes 2..18: 16 bytes qs[0..16]; low nibble - 8 -> weight j, high nibble - 8 -> weight j+16.
// 4 lanes per block (8 blocks per SIMD-group step):
// Each lane loads 4 contiguous bytes (packed_uchar4) = 8 weights (4 low + 4 high).
inline void q4_unpack4(device const uchar* p, thread float4& ql, thread float4& qh) {
    uchar4 q = uchar4(*(device const packed_uchar4*)(p));
    ql = float4(int(q.x & 0x0Fu) - 8, int(q.y & 0x0Fu) - 8,
                int(q.z & 0x0Fu) - 8, int(q.w & 0x0Fu) - 8);
    qh = float4(int(q.x >> 4u) - 8,   int(q.y >> 4u) - 8,
                int(q.z >> 4u) - 8,   int(q.w >> 4u) - 8);
}

inline float q4_dot8(float4 ql, float4 qh, device const float* xp) {
    float4 xl = *reinterpret_cast<device const float4*>(xp);
    float4 xh = *reinterpret_cast<device const float4*>(xp + 16u);
    float4 s = fma(qh, xh, ql * xl);
    return (s.x + s.y) + (s.z + s.w);
}

inline void q4_acc2(
    float4 q0l, float4 q0h, float4 q1l, float4 q1h,
    float d0, float d1, device const float* xp,
    thread float& a0, thread float& a1)
{
    float4 xl = *reinterpret_cast<device const float4*>(xp);
    float4 xh = *reinterpret_cast<device const float4*>(xp + 16u);
    float4 s0 = fma(q0h, xh, q0l * xl);
    float4 s1 = fma(q1h, xh, q1l * xl);
    a0 = fma(d0, (s0.x + s0.y) + (s0.z + s0.w), a0);
    a1 = fma(d1, (s1.x + s1.y) + (s1.z + s1.w), a1);
}

// -----------------------------------------------------------------------------
// 1) Single-token (M=1) Q4_0 row dot-product primitives (4 lanes per block)
// -----------------------------------------------------------------------------

inline float q4r_q4_0_row_dot(
    device const float* X,
    device const uchar* row_ptr,
    uint blocks,
    uint in_dim,
    uint lane)
{
    uint blk_in_warp = lane >> 2u, sub_q = lane & 3u;
    uint q_off = 2u + (sub_q << 2u), x_off = sub_q << 2u;
    float acc = 0.0f;
    for (uint b = blk_in_warp; b < blocks; b += 8u) {
        device const uchar* blk = row_ptr + ulong(b) * 18ul;
        uint k_base = b * 32u + x_off;
        float d = float(*(device const half*)(blk));
        if (k_base + 20u <= in_dim) {
            float4 ql, qh;
            q4_unpack4(blk + q_off, ql, qh);
            acc = fma(d, q4_dot8(ql, qh, X + k_base), acc);
        } else {
            float sub = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                uchar byte = blk[q_off + j];
                uint idx_lo = k_base + j;
                uint idx_hi = idx_lo + 16u;
                if (idx_lo < in_dim) { sub = fma(float(int(byte & 0x0Fu) - 8), X[idx_lo], sub); }
                if (idx_hi < in_dim) { sub = fma(float(int(byte >> 4u) - 8), X[idx_hi], sub); }
            }
            acc = fma(d, sub, acc);
        }
    }
    return simd_sum(acc);
}

inline float2 q4r_q4_0_row_dot2(
    device const float* X,
    device const uchar* r0,
    device const uchar* r1,
    uint blocks,
    uint in_dim,
    uint lane)
{
    uint blk_in_warp = lane >> 2u, sub_q = lane & 3u;
    uint q_off = 2u + (sub_q << 2u), x_off = sub_q << 2u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = blk_in_warp; b < blocks; b += 8u) {
        ulong boff = ulong(b) * 18ul;
        device const uchar* b0 = r0 + boff;
        device const uchar* b1 = r1 + boff;
        uint k_base = b * 32u + x_off;
        float d0 = float(*(device const half*)(b0));
        float d1 = float(*(device const half*)(b1));
        if (k_base + 20u <= in_dim) {
            float4 q0l, q0h, q1l, q1h;
            q4_unpack4(b0 + q_off, q0l, q0h);
            q4_unpack4(b1 + q_off, q1l, q1h);
            q4_acc2(q0l, q0h, q1l, q1h, d0, d1, X + k_base, a0, a1);
        } else {
            float s0 = 0.0f, s1 = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                uchar by0 = b0[q_off + j], by1 = b1[q_off + j];
                uint idx_lo = k_base + j;
                uint idx_hi = idx_lo + 16u;
                if (idx_lo < in_dim) {
                    float xv = X[idx_lo];
                    s0 = fma(float(int(by0 & 0x0Fu) - 8), xv, s0);
                    s1 = fma(float(int(by1 & 0x0Fu) - 8), xv, s1);
                }
                if (idx_hi < in_dim) {
                    float xv = X[idx_hi];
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

// -----------------------------------------------------------------------------
// 2) Single-token (M=1) Q4_0 GEMV and fused HC / Shared-Expert kernels
// -----------------------------------------------------------------------------

// grid = (ceil(out_dim/4), 1, 1), tg = (32, 2, 1).
kernel void tv_q4r_gemv_q4_0(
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
    ulong row_bytes = ulong(p.blocks_per_row) * 18ul;
    if (row0 + 1u < p.out_dim) {
        device const uchar* r0 = W + ulong(row0) * row_bytes;
        float2 res = q4r_q4_0_row_dot2(X, r0, r0 + row_bytes, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) { Out[row0] = res.x; Out[row0 + 1u] = res.y; }
    } else {
        float sum = q4r_q4_0_row_dot(X, W + ulong(row0) * row_bytes, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) { Out[row0] = sum; }
    }
}

// grid = (ceil(out_dim/2), 1, 1), tg = (32, 2, 1).
kernel void tv_q4r_shexp_gate_up_swiglu_q4_0(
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
    ulong row_off = ulong(row) * ulong(p.blocks_per_row) * 18ul;
    float2 gu = q4r_q4_0_row_dot2(X, GateW + row_off, UpW + row_off, p.blocks_per_row, p.in_dim, tptg.x);
    if (tptg.x == 0u) { Out[row] = q4_silu(gu.x) * gu.y; }
}

// grid = (ceil((n_lo + n_inj)/4), 1, 1), tg = (32, 2, 1).
kernel void tv_q4r_hc_down_inject_silu_q4_0(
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
    ulong row_bytes = ulong(p.blocks_per_row) * 18ul;
    if (row0 + 1u < total) {
        device const uchar* r0 = W + ulong(row0) * row_bytes;
        float2 res = q4r_q4_0_row_dot2(X, r0, r0 + row_bytes, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) {
            float v0 = res.x * p.inv_hc, v1 = res.y * p.inv_hc;
            if (row0 < p.n_lo) { LoSilu[row0] = q4_silu(v0); } else { Inject[row0 - p.n_lo] = v0; }
            uint r1 = row0 + 1u;
            if (r1 < p.n_lo) { LoSilu[r1] = q4_silu(v1); } else { Inject[r1 - p.n_lo] = v1; }
        }
    } else {
        float sum = q4r_q4_0_row_dot(X, W + ulong(row0) * row_bytes, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) {
            float v = sum * p.inv_hc;
            if (row0 < p.n_lo) { LoSilu[row0] = q4_silu(v); } else { Inject[row0 - p.n_lo] = v; }
        }
    }
}

// grid = (ceil(hidden_size/4), 1, 1), tg = (32, 2, 1).
kernel void tv_q4r_hc_up_mix_reduce_q4_0(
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
    ulong row_bytes = ulong(p.blocks_per_row) * 18ul;
    ulong stream_bytes = ulong(p.hidden_size) * row_bytes;
    if (p.blocks_per_row == 8u && p.in_dim == 256u && d0 + 1u < p.hidden_size) {
        uint blk_in_warp = lane >> 2u, sub_q = lane & 3u;
        uint q_off = 2u + (sub_q << 2u), k_base = blk_in_warp * 32u + (sub_q << 2u);
        float4 xvl = *reinterpret_cast<device const float4*>(HcLoSilu + k_base);
        float4 xvh = *reinterpret_cast<device const float4*>(HcLoSilu + k_base + 16u);
        ulong d_off = ulong(d0) * row_bytes + ulong(blk_in_warp) * 18ul;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint s = 0u; s < p.hc_count; ++s) {
            device const uchar* b0 = W + ulong(s) * stream_bytes + d_off;
            device const uchar* b1 = b0 + row_bytes;
            float ds0 = float(*(device const half*)(b0));
            float ds1 = float(*(device const half*)(b1));
            float4 q0l, q0h, q1l, q1h;
            q4_unpack4(b0 + q_off, q0l, q0h);
            q4_unpack4(b1 + q_off, q1l, q1h);
            float4 s0 = fma(q0h, xvh, q0l * xvl);
            float4 s1 = fma(q1h, xvh, q1l * xvl);
            float g0 = simd_sum(fma(ds0, (s0.x + s0.y) + (s0.z + s0.w), 0.0f));
            float g1 = simd_sum(fma(ds1, (s1.x + s1.y) + (s1.z + s1.w), 0.0f));
            if (lane == 0u) {
                uint idx = s * p.hidden_size + d0;
                acc0 = fma(HcXn[idx], q4_sigmoid(g0), acc0);
                acc1 = fma(HcXn[idx + 1u], q4_sigmoid(g1), acc1);
            }
        }
        if (lane == 0u) { Cur[d0] = acc0 * p.inv_hc; Cur[d0 + 1u] = acc1 * p.inv_hc; }
    } else if (d0 + 1u < p.hidden_size) {
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint s = 0u; s < p.hc_count; ++s) {
            device const uchar* r0 = W + ulong(s) * stream_bytes + ulong(d0) * row_bytes;
            float2 g = q4r_q4_0_row_dot2(HcLoSilu, r0, r0 + row_bytes, p.blocks_per_row, p.in_dim, lane);
            if (lane == 0u) {
                uint idx = s * p.hidden_size + d0;
                acc0 = fma(HcXn[idx], q4_sigmoid(g.x), acc0);
                acc1 = fma(HcXn[idx + 1u], q4_sigmoid(g.y), acc1);
            }
        }
        if (lane == 0u) { Cur[d0] = acc0 * p.inv_hc; Cur[d0 + 1u] = acc1 * p.inv_hc; }
    } else {
        float acc = 0.0f;
        for (uint s = 0u; s < p.hc_count; ++s) {
            device const uchar* r0 = W + ulong(s) * stream_bytes + ulong(d0) * row_bytes;
            float g = q4r_q4_0_row_dot(HcLoSilu, r0, p.blocks_per_row, p.in_dim, lane);
            if (lane == 0u) { acc = fma(HcXn[s * p.hidden_size + d0], q4_sigmoid(g), acc); }
        }
        if (lane == 0u) { Cur[d0] = acc * p.inv_hc; }
    }
}

// grid = (ceil(out_dim/4), 1, 1), tg = (32, 2, 1).
kernel void tv_q4r_gemv_q4_0_hc_combine(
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
    ulong row_bytes = ulong(p.blocks_per_row) * 18ul;
    if (row0 + 1u < p.out_dim) {
        device const uchar* r0 = W + ulong(row0) * row_bytes;
        float2 res = q4r_q4_0_row_dot2(X, r0, r0 + row_bytes, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) {
            for (uint s = 0u; s < p.hc_count; ++s) {
                float w = 2.0f * q4_sigmoid(Inject[s]);
                uint base = s * p.out_dim + row0;
                ResHc[base] = fma(w, res.x, ResHc[base]);
                ResHc[base + 1u] = fma(w, res.y, ResHc[base + 1u]);
            }
        }
    } else {
        float sum = q4r_q4_0_row_dot(X, W + ulong(row0) * row_bytes, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) {
            for (uint s = 0u; s < p.hc_count; ++s) {
                float w = 2.0f * q4_sigmoid(Inject[s]);
                uint idx = s * p.out_dim + row0;
                ResHc[idx] = fma(w, sum, ResHc[idx]);
            }
        }
    }
}

// grid = (ceil(out_dim/4), 1, 1), tg = (32, 2, 1).
kernel void tv_q4r_shexp_down_ffn_combine_q4_0(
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
    ulong row_bytes = ulong(p.blocks_per_row) * 18ul;
    if (row0 + 1u < p.out_dim) {
        device const uchar* r0 = W + ulong(row0) * row_bytes;
        float2 sh = q4r_q4_0_row_dot2(ShexpHidden, r0, r0 + row_bytes, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) {
            float scale = TopWeights[p.top_k];
            float t0 = fma(scale, sh.x, FfnOut[row0]);
            float t1 = fma(scale, sh.y, FfnOut[row0 + 1u]);
            for (uint s = 0u; s < p.hc_count; ++s) {
                float w = 2.0f * q4_sigmoid(Inject[s]);
                uint base = s * p.out_dim + row0;
                ResHc[base] = fma(w, t0, ResHc[base]);
                ResHc[base + 1u] = fma(w, t1, ResHc[base + 1u]);
            }
        }
    } else {
        float sh = q4r_q4_0_row_dot(ShexpHidden, W + ulong(row0) * row_bytes, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) {
            float scale = TopWeights[p.top_k];
            float t0 = fma(scale, sh, FfnOut[row0]);
            for (uint s = 0u; s < p.hc_count; ++s) {
                float w = 2.0f * q4_sigmoid(Inject[s]);
                uint idx = s * p.out_dim + row0;
                ResHc[idx] = fma(w, t0, ResHc[idx]);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 3) Batched (M<=4) Q4_0 row dot-product primitives (pure registers for M=2, 4)
// -----------------------------------------------------------------------------

inline void q4m_q4_0_row_dot1_m(
    device const float* X,
    device const uchar* row_ptr,
    uint blocks,
    uint in_dim,
    uint m_tokens,
    uint lane,
    thread float* out_acc)
{
    uint blk_in_warp = lane >> 2u, sub_q = lane & 3u;
    uint q_off = 2u + (sub_q << 2u), x_off = sub_q << 2u;
    ulong stride = ulong(in_dim);
    if (m_tokens == 2u) {
        float a0 = 0.0f, a1 = 0.0f;
        device const float* X0 = X;
        device const float* X1 = X + stride;
        for (uint b = blk_in_warp; b < blocks; b += 8u) {
            device const uchar* blk = row_ptr + ulong(b) * 18ul;
            uint k_base = b * 32u + x_off;
            float d = float(*(device const half*)(blk));
            if (k_base + 20u <= in_dim) {
                float4 ql, qh;
                q4_unpack4(blk + q_off, ql, qh);
                a0 = fma(d, q4_dot8(ql, qh, X0 + k_base), a0);
                a1 = fma(d, q4_dot8(ql, qh, X1 + k_base), a1);
            } else {
                float sub0 = 0.0f, sub1 = 0.0f;
                for (uint j = 0u; j < 4u; ++j) {
                    uchar byte = blk[q_off + j];
                    uint idx_lo = k_base + j, idx_hi = idx_lo + 16u;
                    if (idx_lo < in_dim) {
                        float qls = float(int(byte & 0x0Fu) - 8);
                        sub0 = fma(qls, X0[idx_lo], sub0); sub1 = fma(qls, X1[idx_lo], sub1);
                    }
                    if (idx_hi < in_dim) {
                        float qhs = float(int(byte >> 4u) - 8);
                        sub0 = fma(qhs, X0[idx_hi], sub0); sub1 = fma(qhs, X1[idx_hi], sub1);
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
            device const uchar* blk = row_ptr + ulong(b) * 18ul;
            uint k_base = b * 32u + x_off;
            float d = float(*(device const half*)(blk));
            if (k_base + 20u <= in_dim) {
                float4 ql, qh;
                q4_unpack4(blk + q_off, ql, qh);
                a0 = fma(d, q4_dot8(ql, qh, X0 + k_base), a0);
                a1 = fma(d, q4_dot8(ql, qh, X1 + k_base), a1);
                a2 = fma(d, q4_dot8(ql, qh, X2 + k_base), a2);
                a3 = fma(d, q4_dot8(ql, qh, X3 + k_base), a3);
            } else {
                float sub0 = 0.0f, sub1 = 0.0f, sub2 = 0.0f, sub3 = 0.0f;
                for (uint j = 0u; j < 4u; ++j) {
                    uchar byte = blk[q_off + j];
                    uint idx_lo = k_base + j, idx_hi = idx_lo + 16u;
                    if (idx_lo < in_dim) {
                        float qls = float(int(byte & 0x0Fu) - 8);
                        sub0 = fma(qls, X0[idx_lo], sub0); sub1 = fma(qls, X1[idx_lo], sub1);
                        sub2 = fma(qls, X2[idx_lo], sub2); sub3 = fma(qls, X3[idx_lo], sub3);
                    }
                    if (idx_hi < in_dim) {
                        float qhs = float(int(byte >> 4u) - 8);
                        sub0 = fma(qhs, X0[idx_hi], sub0); sub1 = fma(qhs, X1[idx_hi], sub1);
                        sub2 = fma(qhs, X2[idx_hi], sub2); sub3 = fma(qhs, X3[idx_hi], sub3);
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
        device const uchar* blk = row_ptr + ulong(b) * 18ul;
        uint k_base = b * 32u + x_off;
        float d = float(*(device const half*)(blk));
        if (k_base + 20u <= in_dim) {
            float4 ql, qh;
            q4_unpack4(blk + q_off, ql, qh);
            for (uint m = 0u; m < m_tokens; ++m) {
                acc[m] = fma(d, q4_dot8(ql, qh, X + ulong(m) * stride + k_base), acc[m]);
            }
        } else {
            for (uint m = 0u; m < m_tokens; ++m) {
                device const float* xm = X + ulong(m) * stride;
                float sub = 0.0f;
                for (uint j = 0u; j < 4u; ++j) {
                    uchar byte = blk[q_off + j];
                    uint idx_lo = k_base + j, idx_hi = idx_lo + 16u;
                    if (idx_lo < in_dim) { sub = fma(float(int(byte & 0x0Fu) - 8), xm[idx_lo], sub); }
                    if (idx_hi < in_dim) { sub = fma(float(int(byte >> 4u) - 8), xm[idx_hi], sub); }
                }
                acc[m] = fma(d, sub, acc[m]);
            }
        }
    }
    for (uint m = 0u; m < m_tokens; ++m) { out_acc[m] = simd_sum(acc[m]); }
}

inline void q4m_q4_0_row_dot2_m(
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
    uint q_off = 2u + (sub_q << 2u), x_off = sub_q << 2u;
    ulong stride = ulong(in_dim);
    if (m_tokens == 2u) {
        float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
        device const float* X0 = X;
        device const float* X1 = X + stride;
        for (uint b = blk_in_warp; b < blocks; b += 8u) {
            ulong boff = ulong(b) * 18ul;
            device const uchar* b0 = r0 + boff;
            device const uchar* b1 = r1 + boff;
            uint k_base = b * 32u + x_off;
            float d0 = float(*(device const half*)(b0));
            float d1 = float(*(device const half*)(b1));
            if (k_base + 20u <= in_dim) {
                float4 q0l, q0h, q1l, q1h;
                q4_unpack4(b0 + q_off, q0l, q0h);
                q4_unpack4(b1 + q_off, q1l, q1h);
                q4_acc2(q0l, q0h, q1l, q1h, d0, d1, X0 + k_base, a00, a10);
                q4_acc2(q0l, q0h, q1l, q1h, d0, d1, X1 + k_base, a01, a11);
            } else {
                float s00 = 0.0f, s10 = 0.0f, s01 = 0.0f, s11 = 0.0f;
                for (uint j = 0u; j < 4u; ++j) {
                    uchar by0 = b0[q_off + j], by1 = b1[q_off + j];
                    uint idx_lo = k_base + j, idx_hi = idx_lo + 16u;
                    if (idx_lo < in_dim) {
                        float qv0 = float(int(by0 & 0x0Fu) - 8), qv1 = float(int(by1 & 0x0Fu) - 8);
                        float xv0 = X0[idx_lo], xv1 = X1[idx_lo];
                        s00 = fma(qv0, xv0, s00); s10 = fma(qv1, xv0, s10);
                        s01 = fma(qv0, xv1, s01); s11 = fma(qv1, xv1, s11);
                    }
                    if (idx_hi < in_dim) {
                        float qv0 = float(int(by0 >> 4u) - 8), qv1 = float(int(by1 >> 4u) - 8);
                        float xv0 = X0[idx_hi], xv1 = X1[idx_hi];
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
            ulong boff = ulong(b) * 18ul;
            device const uchar* b0 = r0 + boff;
            device const uchar* b1 = r1 + boff;
            uint k_base = b * 32u + x_off;
            float d0 = float(*(device const half*)(b0));
            float d1 = float(*(device const half*)(b1));
            if (k_base + 20u <= in_dim) {
                float4 q0l, q0h, q1l, q1h;
                q4_unpack4(b0 + q_off, q0l, q0h);
                q4_unpack4(b1 + q_off, q1l, q1h);
                q4_acc2(q0l, q0h, q1l, q1h, d0, d1, X0 + k_base, a00, a10);
                q4_acc2(q0l, q0h, q1l, q1h, d0, d1, X1 + k_base, a01, a11);
                q4_acc2(q0l, q0h, q1l, q1h, d0, d1, X2 + k_base, a02, a12);
                q4_acc2(q0l, q0h, q1l, q1h, d0, d1, X3 + k_base, a03, a13);
            } else {
                float s00 = 0.0f, s10 = 0.0f, s01 = 0.0f, s11 = 0.0f;
                float s02 = 0.0f, s12 = 0.0f, s03 = 0.0f, s13 = 0.0f;
                for (uint j = 0u; j < 4u; ++j) {
                    uchar by0 = b0[q_off + j], by1 = b1[q_off + j];
                    uint idx_lo = k_base + j, idx_hi = idx_lo + 16u;
                    if (idx_lo < in_dim) {
                        float qv0 = float(int(by0 & 0x0Fu) - 8), qv1 = float(int(by1 & 0x0Fu) - 8);
                        float xv0 = X0[idx_lo], xv1 = X1[idx_lo], xv2 = X2[idx_lo], xv3 = X3[idx_lo];
                        s00 = fma(qv0, xv0, s00); s10 = fma(qv1, xv0, s10);
                        s01 = fma(qv0, xv1, s01); s11 = fma(qv1, xv1, s11);
                        s02 = fma(qv0, xv2, s02); s12 = fma(qv1, xv2, s12);
                        s03 = fma(qv0, xv3, s03); s13 = fma(qv1, xv3, s13);
                    }
                    if (idx_hi < in_dim) {
                        float qv0 = float(int(by0 >> 4u) - 8), qv1 = float(int(by1 >> 4u) - 8);
                        float xv0 = X0[idx_hi], xv1 = X1[idx_hi], xv2 = X2[idx_hi], xv3 = X3[idx_hi];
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
        out0[0] = simd_sum(a00); out0[1] = simd_sum(a01);
        out0[2] = simd_sum(a02); out0[3] = simd_sum(a03);
        out1[0] = simd_sum(a10); out1[1] = simd_sum(a11);
        out1[2] = simd_sum(a12); out1[3] = simd_sum(a13);
        return;
    }
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint b = blk_in_warp; b < blocks; b += 8u) {
        ulong boff = ulong(b) * 18ul;
        device const uchar* b0 = r0 + boff;
        device const uchar* b1 = r1 + boff;
        uint k_base = b * 32u + x_off;
        float d0 = float(*(device const half*)(b0));
        float d1 = float(*(device const half*)(b1));
        if (k_base + 20u <= in_dim) {
            float4 q0l, q0h, q1l, q1h;
            q4_unpack4(b0 + q_off, q0l, q0h);
            q4_unpack4(b1 + q_off, q1l, q1h);
            for (uint m = 0u; m < m_tokens; ++m) {
                q4_acc2(q0l, q0h, q1l, q1h, d0, d1, X + ulong(m) * stride + k_base, acc0[m], acc1[m]);
            }
        } else {
            for (uint m = 0u; m < m_tokens; ++m) {
                device const float* xm = X + ulong(m) * stride;
                float s0 = 0.0f, s1 = 0.0f;
                for (uint j = 0u; j < 4u; ++j) {
                    uchar by0 = b0[q_off + j], by1 = b1[q_off + j];
                    uint idx_lo = k_base + j, idx_hi = idx_lo + 16u;
                    if (idx_lo < in_dim) {
                        float xv = xm[idx_lo];
                        s0 = fma(float(int(by0 & 0x0Fu) - 8), xv, s0);
                        s1 = fma(float(int(by1 & 0x0Fu) - 8), xv, s1);
                    }
                    if (idx_hi < in_dim) {
                        float xv = xm[idx_hi];
                        s0 = fma(float(int(by0 >> 4u) - 8), xv, s0);
                        s1 = fma(float(int(by1 >> 4u) - 8), xv, s1);
                    }
                }
                acc0[m] = fma(d0, s0, acc0[m]);
                acc1[m] = fma(d1, s1, acc1[m]);
            }
        }
    }
    for (uint m = 0u; m < m_tokens; ++m) {
        out0[m] = simd_sum(acc0[m]);
        out1[m] = simd_sum(acc1[m]);
    }
}

// -----------------------------------------------------------------------------
// 4) Generalized M<=4 batched Q4_0 GEMM and fused HC / Shared-Expert kernels
// -----------------------------------------------------------------------------

// grid = (ceil(out_dim/4), 1, 1), tg = (32, 2, 1).
kernel void tv_q4r_gemm_m_q4_0(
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
    ulong row_bytes = ulong(p.blocks_per_row) * 18ul;
    if (row0 + 1u < p.out_dim) {
        device const uchar* r0 = W + ulong(row0) * row_bytes;
        float res0[4], res1[4];
        q4m_q4_0_row_dot2_m(X, r0, r0 + row_bytes, p.blocks_per_row, p.in_dim, p.m_tokens, lane, res0, res1);
        if (lane == 0u) {
            for (uint m = 0u; m < p.m_tokens; ++m) {
                ulong out_base = ulong(m) * ulong(p.out_dim) + row0;
                Out[out_base] = res0[m];
                Out[out_base + 1u] = res1[m];
            }
        }
    } else {
        float res[4];
        q4m_q4_0_row_dot1_m(X, W + ulong(row0) * row_bytes, p.blocks_per_row, p.in_dim, p.m_tokens, lane, res);
        if (lane == 0u) {
            for (uint m = 0u; m < p.m_tokens; ++m) {
                Out[ulong(m) * ulong(p.out_dim) + row0] = res[m];
            }
        }
    }
}

// grid = (ceil((n_lo + n_inj)/4), 1, 1), tg = (32, 2, 1).
kernel void tv_q4r_hc_down_inject_silu_m_q4_0(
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
    ulong row_bytes = ulong(p.blocks_per_row) * 18ul;
    if (row0 + 1u < total) {
        device const uchar* r0 = W + ulong(row0) * row_bytes;
        float res0[4], res1[4];
        q4m_q4_0_row_dot2_m(X, r0, r0 + row_bytes, p.blocks_per_row, p.in_dim, p.m_tokens, lane, res0, res1);
        if (lane == 0u) {
            uint r1 = row0 + 1u;
            for (uint m = 0u; m < p.m_tokens; ++m) {
                float v0 = res0[m] * p.inv_hc;
                float v1 = res1[m] * p.inv_hc;
                if (row0 < p.n_lo) { LoSilu[m * p.n_lo + row0] = q4_silu(v0); }
                else { Inject[m * p.n_inj + (row0 - p.n_lo)] = v0; }
                if (r1 < p.n_lo) { LoSilu[m * p.n_lo + r1] = q4_silu(v1); }
                else { Inject[m * p.n_inj + (r1 - p.n_lo)] = v1; }
            }
        }
    } else {
        float res[4];
        q4m_q4_0_row_dot1_m(X, W + ulong(row0) * row_bytes, p.blocks_per_row, p.in_dim, p.m_tokens, lane, res);
        if (lane == 0u) {
            for (uint m = 0u; m < p.m_tokens; ++m) {
                float v = res[m] * p.inv_hc;
                if (row0 < p.n_lo) { LoSilu[m * p.n_lo + row0] = q4_silu(v); }
                else { Inject[m * p.n_inj + (row0 - p.n_lo)] = v; }
            }
        }
    }
}

// grid = (ceil(hidden_size/4), 1, 1), tg = (32, 2, 1).
kernel void tv_q4r_hc_up_mix_reduce_m_q4_0(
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
    ulong row_bytes = ulong(p.blocks_per_row) * 18ul;
    ulong stream_bytes = ulong(p.hidden_size) * row_bytes;
    uint hc_dim = p.hc_count * p.hidden_size;
    if (d0 + 1u < p.hidden_size) {
        if (p.m_tokens == 2u) {
            float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
            if (p.blocks_per_row == 8u && p.in_dim == 256u) {
                uint blk_in_warp = lane >> 2u, sub_q = lane & 3u;
                uint q_off = 2u + (sub_q << 2u), k_base = blk_in_warp * 32u + (sub_q << 2u);
                ulong boff = ulong(blk_in_warp) * 18ul;
                float4 x0l = *reinterpret_cast<device const float4*>(HcLoSilu + k_base);
                float4 x0h = *reinterpret_cast<device const float4*>(HcLoSilu + k_base + 16u);
                float4 x1l = *reinterpret_cast<device const float4*>(HcLoSilu + 256ul + k_base);
                float4 x1h = *reinterpret_cast<device const float4*>(HcLoSilu + 256ul + k_base + 16u);
                for (uint s = 0u; s < p.hc_count; ++s) {
                    device const uchar* r0 = W + ulong(s) * stream_bytes + ulong(d0) * row_bytes;
                    device const uchar* b0 = r0 + boff;
                    device const uchar* b1 = r0 + row_bytes + boff;
                    float d0s = float(*(device const half*)(b0));
                    float d1s = float(*(device const half*)(b1));
                    float4 q0l, q0h, q1l, q1h;
                    q4_unpack4(b0 + q_off, q0l, q0h);
                    q4_unpack4(b1 + q_off, q1l, q1h);
                    float4 s00 = fma(q0h, x0h, q0l * x0l), s10 = fma(q1h, x0h, q1l * x0l);
                    float4 s01 = fma(q0h, x1h, q0l * x1l), s11 = fma(q1h, x1h, q1l * x1l);
                    float g00 = simd_sum(fma(d0s, (s00.x + s00.y) + (s00.z + s00.w), 0.0f));
                    float g10 = simd_sum(fma(d1s, (s10.x + s10.y) + (s10.z + s10.w), 0.0f));
                    float g01 = simd_sum(fma(d0s, (s01.x + s01.y) + (s01.z + s01.w), 0.0f));
                    float g11 = simd_sum(fma(d1s, (s11.x + s11.y) + (s11.z + s11.w), 0.0f));
                    if (lane == 0u) {
                        uint idx0 = s * p.hidden_size + d0;
                        uint idx1 = hc_dim + idx0;
                        acc00 = fma(HcXn[idx0], q4_sigmoid(g00), acc00);
                        acc10 = fma(HcXn[idx0 + 1u], q4_sigmoid(g10), acc10);
                        acc01 = fma(HcXn[idx1], q4_sigmoid(g01), acc01);
                        acc11 = fma(HcXn[idx1 + 1u], q4_sigmoid(g11), acc11);
                    }
                }
            } else {
                for (uint s = 0u; s < p.hc_count; ++s) {
                    device const uchar* r0 = W + ulong(s) * stream_bytes + ulong(d0) * row_bytes;
                    float g0[2], g1[2];
                    q4m_q4_0_row_dot2_m(
                        HcLoSilu, r0, r0 + row_bytes, p.blocks_per_row, p.in_dim, 2u, lane, g0, g1);
                    if (lane == 0u) {
                        uint idx0 = s * p.hidden_size + d0;
                        uint idx1 = hc_dim + idx0;
                        acc00 = fma(HcXn[idx0], q4_sigmoid(g0[0]), acc00);
                        acc10 = fma(HcXn[idx0 + 1u], q4_sigmoid(g1[0]), acc10);
                        acc01 = fma(HcXn[idx1], q4_sigmoid(g0[1]), acc01);
                        acc11 = fma(HcXn[idx1 + 1u], q4_sigmoid(g1[1]), acc11);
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
            q4m_q4_0_row_dot2_m(
                HcLoSilu, r0, r0 + row_bytes, p.blocks_per_row, p.in_dim, p.m_tokens, lane, g0, g1);
            if (lane == 0u) {
                uint s_off = s * p.hidden_size + d0;
                for (uint m = 0u; m < p.m_tokens; ++m) {
                    uint idx = m * hc_dim + s_off;
                    acc0[m] = fma(HcXn[idx], q4_sigmoid(g0[m]), acc0[m]);
                    acc1[m] = fma(HcXn[idx + 1u], q4_sigmoid(g1[m]), acc1[m]);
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
            q4m_q4_0_row_dot1_m(
                HcLoSilu, r0, p.blocks_per_row, p.in_dim, p.m_tokens, lane, g);
            if (lane == 0u) {
                uint s_off = s * p.hidden_size + d0;
                for (uint m = 0u; m < p.m_tokens; ++m) {
                    uint idx = m * hc_dim + s_off;
                    acc[m] = fma(HcXn[idx], q4_sigmoid(g[m]), acc[m]);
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

// grid = (ceil(out_dim/4), 1, 1), tg = (32, 2, 1).
kernel void tv_q4r_gemm_m_q4_0_hc_combine(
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
    ulong row_bytes = ulong(p.blocks_per_row) * 18ul;
    if (row0 + 1u < p.out_dim) {
        device const uchar* r0 = W + ulong(row0) * row_bytes;
        float res0[4], res1[4];
        q4m_q4_0_row_dot2_m(X, r0, r0 + row_bytes, p.blocks_per_row, p.in_dim, p.m_tokens, lane, res0, res1);
        if (lane == 0u) {
            for (uint m = 0u; m < p.m_tokens; ++m) {
                uint inj_base = m * p.hc_count;
                for (uint s = 0u; s < p.hc_count; ++s) {
                    float w = 2.0f * q4_sigmoid(Inject[inj_base + s]);
                    uint base = (m * p.hc_count + s) * p.out_dim + row0;
                    ResHc[base] = fma(w, res0[m], ResHc[base]);
                    ResHc[base + 1u] = fma(w, res1[m], ResHc[base + 1u]);
                }
            }
        }
    } else {
        float res[4];
        q4m_q4_0_row_dot1_m(X, W + ulong(row0) * row_bytes, p.blocks_per_row, p.in_dim, p.m_tokens, lane, res);
        if (lane == 0u) {
            for (uint m = 0u; m < p.m_tokens; ++m) {
                uint inj_base = m * p.hc_count;
                for (uint s = 0u; s < p.hc_count; ++s) {
                    float w = 2.0f * q4_sigmoid(Inject[inj_base + s]);
                    uint idx = (m * p.hc_count + s) * p.out_dim + row0;
                    ResHc[idx] = fma(w, res[m], ResHc[idx]);
                }
            }
        }
    }
}

// grid = (ceil(out_dim/2), 1, 1), tg = (32, 2, 1).
kernel void tv_q4r_shexp_gate_up_swiglu_m_q4_0(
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
    ulong row_off = ulong(row) * ulong(p.blocks_per_row) * 18ul;
    if (p.m_tokens == 2u) {
        float g[2], u[2];
        q4m_q4_0_row_dot2_m(
            X, GateW + row_off, UpW + row_off, p.blocks_per_row, p.in_dim, 2u, tptg.x, g, u);
        if (tptg.x == 0u) {
            Out[row] = q4_silu(g[0]) * u[0];
            Out[p.out_dim + row] = q4_silu(g[1]) * u[1];
        }
        return;
    }
    float g[4], u[4];
    q4m_q4_0_row_dot2_m(
        X, GateW + row_off, UpW + row_off, p.blocks_per_row, p.in_dim, p.m_tokens, tptg.x, g, u);
    if (tptg.x == 0u) {
        for (uint m = 0u; m < p.m_tokens; ++m) {
            Out[m * p.out_dim + row] = q4_silu(g[m]) * u[m];
        }
    }
}

// grid = (ceil(out_dim/4), 1, 1), tg = (32, 2, 1).
kernel void tv_q4r_shexp_down_ffn_combine_m_q4_0(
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
    ulong row_bytes = ulong(p.blocks_per_row) * 18ul;
    uint tw_stride = p.top_k + 1u;
    if (row0 + 1u < p.out_dim) {
        device const uchar* r0 = W + ulong(row0) * row_bytes;
        float sh0[4], sh1[4];
        q4m_q4_0_row_dot2_m(
            ShexpHidden, r0, r0 + row_bytes, p.blocks_per_row, p.in_dim, p.m_tokens, lane, sh0, sh1);
        if (lane == 0u) {
            for (uint m = 0u; m < p.m_tokens; ++m) {
                float scale = TopWeights[m * tw_stride + p.top_k];
                uint ffn_base = m * p.out_dim + row0;
                float t0 = fma(scale, sh0[m], FfnOut[ffn_base]);
                float t1 = fma(scale, sh1[m], FfnOut[ffn_base + 1u]);
                uint inj_base = m * p.hc_count;
                for (uint s = 0u; s < p.hc_count; ++s) {
                    float w = 2.0f * q4_sigmoid(Inject[inj_base + s]);
                    uint base = (m * p.hc_count + s) * p.out_dim + row0;
                    ResHc[base] = fma(w, t0, ResHc[base]);
                    ResHc[base + 1u] = fma(w, t1, ResHc[base + 1u]);
                }
            }
        }
    } else {
        float sh[4];
        q4m_q4_0_row_dot1_m(
            ShexpHidden, W + ulong(row0) * row_bytes, p.blocks_per_row, p.in_dim, p.m_tokens, lane, sh);
        if (lane == 0u) {
            for (uint m = 0u; m < p.m_tokens; ++m) {
                float scale = TopWeights[m * tw_stride + p.top_k];
                float t = fma(scale, sh[m], FfnOut[m * p.out_dim + row0]);
                uint inj_base = m * p.hc_count;
                for (uint s = 0u; s < p.hc_count; ++s) {
                    float w = 2.0f * q4_sigmoid(Inject[inj_base + s]);
                    uint idx = (m * p.hc_count + s) * p.out_dim + row0;
                    ResHc[idx] = fma(w, t, ResHc[idx]);
                }
            }
        }
    }
}
"#;
