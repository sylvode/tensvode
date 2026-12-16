//! High-performance Metal Shading Language (MSL 2.4/3.0 + optional Metal 4 NAX) kernels for
//! `MetalResidentGemma4Session` targeting Apple Silicon GPUs (M1..M5 Max).
//!
//! Hardware-tuned across three pillars on Apple M5 Max:
//! 1. SWA + Global Grouped-MQA/GQA Split-KV FlashDecoding (`tv_g4_attn_grouped_splitkv_s1` +
//!    `tv_g4_attn_splitkv_reduce_fast`): shares each K/V load across all `gqa` query heads
//!    (8x DRAM reduction on E2B, 4x on E4B) and splits context across all 40 GPU cores.
//! 2. Dual-path Apple M5 Metal 4 NAX (`mpp::tensor_ops::matmul2d`) / M1..M4
//!    `simdgroup_half8x8 -> float8x8` batched prefill GEMMs (`BM=32x32` compact 4 KB SRAM tile
//!    + `BM=64x64` wide tile + fused `64x32` FFN GeGLU/SwiGLU) and Tiled FlashAttention-2.
//! 3. Zero-spill `M = 1` decode kernels: branchless 4-lane/block 2-row/SG `Q4_0` GEMV with
//!    `-8 * x_sum` algebraic bias elimination, fused QKV projection, fused FFN GeGLU/SwiGLU,
//!    fused PLE gate+mul, 4-row/SG `F16` GEMV (900+ GB/s), and `float4` + `simd_sum` fused
//!    `post_norm + residual_add_scale + next_rmsnorm`.
//!
//! Pure Metal 2.4/3.0 MSL with automatic `#ifdef TV_USE_METAL4_NAX` promotion on Apple M5+ /
//! macOS 26+ (zero `bfloat`, zero Apple9-only intrinsics).

#![allow(dead_code)]

/// Embedded high-performance MSL kernel suite for `MetalResidentGemma4Session`.
pub(crate) const MSL_GEMMA4_FAST_KERNELS: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#ifdef TV_USE_METAL4_NAX
using namespace mpp::tensor_ops;
#endif

struct G4FastGemvParams {
    uint in_dim;
    uint out_dim;
    uint blocks_per_row;
    uint m_tokens;
};

struct G4FastQkvGemvParams {
    uint in_dim;
    uint q_dim;
    uint kv_dim;
    uint blocks_per_row;
};

struct G4FastPleGateGemvParams {
    uint in_dim;
    uint ple_dim;
    uint blocks_per_row;
    uint ple_row_offset;
};

struct G4FastPleInitParams {
    uint num_layers;
    uint ple_dim;
    uint m_tokens;
    float proj_eps;
    float proj_scale;
    float tok_scale;
    uint _pad0;
    uint _pad1;
};

struct G4FastNormParams {
    uint dim;
    uint m_tokens;
    float eps;
    float out_scale;
};

struct G4FastResNextNormParams {
    uint dim;
    uint m_tokens;
    float post_eps;
    float out_scale;
    float next_eps;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct G4FastQkvRopeParams {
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

struct G4FastAttnParams {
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

constant float G4F_LOG2E = 1.4426950408889634f;

inline float g4f_gelu_tanh(float x) {
    const float SQRT_2_OVER_PI = 0.7978845608028654f;
    const float COEFF = 0.044715f;
    float inner = SQRT_2_OVER_PI * (x + COEFF * x * x * x);
    float t = tanh(clamp(inner, -15.0f, 15.0f));
    return 0.5f * x * (1.0f + t);
}

inline float g4f_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float g4f_ffn_act(float x, bool swiglu) {
    return swiglu ? g4f_silu(x) : g4f_gelu_tanh(x);
}

inline float g4f_read_f16(device const uchar* p) {
    return float(*(device const half*)(p));
}

// =============================================================================
// 1) Zero-Spill M=1 Branchless Q4_0 & F16 GEMV + Fused QKV / FFN / PLE Kernels
// =============================================================================

// Branchless 4-lane/block 2-row Q4_0 dot product with `-8 * x_sum` algebraic bias elimination.
// Precondition: in_dim == blocks * 32. Zero register spilling -> full occupancy (500+ GB/s).
inline float2 g4f_q4_0_dot2(
    device const float* X,
    device const uchar* r0,
    device const uchar* r1,
    uint blocks,
    uint lane)
{
    uint blk0 = lane >> 2u;
    uint sq = lane & 3u;
    uint q_off = 2u + (sq << 2u);
    uint x_off = sq << 2u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = blk0; b < blocks; b += 8u) {
        ulong bo = ulong(b) * 18ul;
        device const uchar* b0 = r0 + bo;
        device const uchar* b1 = r1 + bo;
        device const float* xp = X + b * 32u + x_off;
        float4 xl = *reinterpret_cast<device const float4*>(xp);
        float4 xh = *reinterpret_cast<device const float4*>(xp + 16u);
        float4 xs4 = xl + xh;
        float xb = -8.0f * ((xs4.x + xs4.y) + (xs4.z + xs4.w));

        float d0 = g4f_read_f16(b0);
        uchar4 q0 = uchar4(*(device const packed_uchar4*)(b0 + q_off));
        float4 s0 = fma(float4(q0 >> 4u), xh, float4(q0 & 0x0Fu) * xl);
        a0 = fma(d0, ((s0.x + s0.y) + (s0.z + s0.w)) + xb, a0);

        float d1 = g4f_read_f16(b1);
        uchar4 q1 = uchar4(*(device const packed_uchar4*)(b1 + q_off));
        float4 s1 = fma(float4(q1 >> 4u), xh, float4(q1 & 0x0Fu) * xl);
        a1 = fma(d1, ((s1.x + s1.y) + (s1.z + s1.w)) + xb, a1);
    }
    return float2(simd_sum(a0), simd_sum(a1));
}

inline float g4f_q4_0_dot1(
    device const float* X,
    device const uchar* r0,
    uint blocks,
    uint lane)
{
    uint blk0 = lane >> 2u;
    uint sq = lane & 3u;
    uint q_off = 2u + (sq << 2u);
    uint x_off = sq << 2u;
    float a0 = 0.0f;
    for (uint b = blk0; b < blocks; b += 8u) {
        device const uchar* p0 = r0 + ulong(b) * 18ul;
        device const float* xp = X + b * 32u + x_off;
        float4 xl = *reinterpret_cast<device const float4*>(xp);
        float4 xh = *reinterpret_cast<device const float4*>(xp + 16u);
        float4 xs4 = xl + xh;
        float xb = -8.0f * ((xs4.x + xs4.y) + (xs4.z + xs4.w));
        float d0 = g4f_read_f16(p0);
        uchar4 q0 = uchar4(*(device const packed_uchar4*)(p0 + q_off));
        float4 s0 = fma(float4(q0 >> 4u), xh, float4(q0 & 0x0Fu) * xl);
        a0 = fma(d0, ((s0.x + s0.y) + (s0.z + s0.w)) + xb, a0);
    }
    return simd_sum(a0);
}

// 2 rows/SG x 2 SGs/TG = 4 rows/TG. Grid = (ceil(out_dim / 4), 1, 1), TG = (32, 2, 1).
kernel void tv_g4_gemv_q4_0_fast(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4FastGemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row0 = (tgid.x * 2u + tptg.y) * 2u;
    if (row0 >= p.out_dim) { return; }
    uint lane = tptg.x;
    ulong rb = ulong(p.blocks_per_row) * 18ul;
    if (row0 + 1u < p.out_dim) {
        device const uchar* base = W + ulong(row0) * rb;
        float2 res = g4f_q4_0_dot2(X, base, base + rb, p.blocks_per_row, lane);
        if (lane == 0u) { Out[row0] = res.x; Out[row0 + 1u] = res.y; }
    } else {
        float v = g4f_q4_0_dot1(X, W + ulong(row0) * rb, p.blocks_per_row, lane);
        if (lane == 0u) { Out[row0] = v; }
    }
}

// Fused Q+K+V Q4_0 projection for KV-owning layers (M=1).
// Precondition: q_dim % 4 == 0 && kv_dim % 4 == 0 && in_dim == blocks_per_row * 32.
// Grid = ((q_dim + 2*kv_dim) / 4, 1, 1), TG = (32, 2, 1).
kernel void tv_g4_qkv_gemv_q4_0(
    device const float* X [[buffer(0)]],
    device const uchar* Wq [[buffer(1)]],
    device const uchar* Wk [[buffer(2)]],
    device const uchar* Wv [[buffer(3)]],
    device float* QOut [[buffer(4)]],
    device float* KOut [[buffer(5)]],
    device float* VOut [[buffer(6)]],
    constant G4FastQkvGemvParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row0 = (tgid.x * 2u + tptg.y) * 2u;
    uint total = p.q_dim + 2u * p.kv_dim;
    if (row0 >= total) { return; }
    uint lane = tptg.x;
    ulong rb = ulong(p.blocks_per_row) * 18ul;
    device const uchar* mat;
    device float* dst;
    uint local_row;
    if (row0 < p.q_dim) {
        mat = Wq; dst = QOut; local_row = row0;
    } else if (row0 < p.q_dim + p.kv_dim) {
        mat = Wk; dst = KOut; local_row = row0 - p.q_dim;
    } else {
        mat = Wv; dst = VOut; local_row = row0 - p.q_dim - p.kv_dim;
    }
    device const uchar* base = mat + ulong(local_row) * rb;
    float2 res = g4f_q4_0_dot2(X, base, base + rb, p.blocks_per_row, lane);
    if (lane == 0u) { dst[local_row] = res.x; dst[local_row + 1u] = res.y; }
}

// Branchless Fused FFN Gate+Up + GeGLU/SwiGLU Q4_0 (M=1): 1 output row (2 weight rows)/SG.
// Grid = (ceil(out_dim / 2), 1, 1), TG = (32, 2, 1).
kernel void tv_g4_ffn_geglu_q4_0_fast(
    device const float* X [[buffer(0)]],
    device const uchar* GateW [[buffer(1)]],
    device const uchar* UpW [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant G4FastGemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    ulong off = ulong(row) * ulong(p.blocks_per_row) * 18ul;
    float2 gu = g4f_q4_0_dot2(X, GateW + off, UpW + off, p.blocks_per_row, tptg.x);
    if (tptg.x == 0u) {
        Out[row] = g4f_ffn_act(gu.x, (p.m_tokens & 0x80000000u) != 0u) * gu.y;
    }
}

// Fused PLE inp_gate Q4_0 GEMV + gelu_tanh(g) * InpPle[ple_row_offset + row] (M=1).
// Grid = (ceil(ple_dim / 4), 1, 1), TG = (32, 2, 1).
kernel void tv_g4_ple_gate_mul_q4_0(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device const float* InpPle [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant G4FastPleGateGemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row0 = (tgid.x * 2u + tptg.y) * 2u;
    if (row0 >= p.ple_dim) { return; }
    uint lane = tptg.x;
    ulong rb = ulong(p.blocks_per_row) * 18ul;
    device const float* ple = InpPle + ulong(p.ple_row_offset);
    if (row0 + 1u < p.ple_dim) {
        device const uchar* base = W + ulong(row0) * rb;
        float2 res = g4f_q4_0_dot2(X, base, base + rb, p.blocks_per_row, lane);
        if (lane == 0u) {
            Out[row0] = g4f_gelu_tanh(res.x) * ple[row0];
            Out[row0 + 1u] = g4f_gelu_tanh(res.y) * ple[row0 + 1u];
        }
    } else {
        float v = g4f_q4_0_dot1(X, W + ulong(row0) * rb, p.blocks_per_row, lane);
        if (lane == 0u) { Out[row0] = g4f_gelu_tanh(v) * ple[row0]; }
    }
}

// 4-row/SG vectorized F16 GEMV (hits 900+ GB/s on per_layer_model_proj M=1).
// Grid = (ceil(out_dim / 8), 1, 1), TG = (32, 2, 1).
kernel void tv_g4_gemv_f16_fast(
    device const float* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4FastGemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row0 = (tgid.x * 2u + tptg.y) * 4u;
    if (row0 >= p.out_dim) { return; }
    uint lane = tptg.x;
    uint k4 = p.in_dim >> 2u;
    device const float4* x4 = reinterpret_cast<device const float4*>(X);
    ulong rs = ulong(p.in_dim);
    if (row0 + 3u < p.out_dim) {
        device const half4* w0 = reinterpret_cast<device const half4*>(W + ulong(row0) * rs);
        device const half4* w1 = reinterpret_cast<device const half4*>(W + ulong(row0 + 1u) * rs);
        device const half4* w2 = reinterpret_cast<device const half4*>(W + ulong(row0 + 2u) * rs);
        device const half4* w3 = reinterpret_cast<device const half4*>(W + ulong(row0 + 3u) * rs);
        float4 s0 = float4(0.0f), s1 = float4(0.0f), s2 = float4(0.0f), s3 = float4(0.0f);
        for (uint i = lane; i < k4; i += 32u) {
            float4 xv = x4[i];
            s0 = fma(float4(w0[i]), xv, s0);
            s1 = fma(float4(w1[i]), xv, s1);
            s2 = fma(float4(w2[i]), xv, s2);
            s3 = fma(float4(w3[i]), xv, s3);
        }
        float v0 = simd_sum((s0.x + s0.y) + (s0.z + s0.w));
        float v1 = simd_sum((s1.x + s1.y) + (s1.z + s1.w));
        float v2 = simd_sum((s2.x + s2.y) + (s2.z + s2.w));
        float v3 = simd_sum((s3.x + s3.y) + (s3.z + s3.w));
        if (lane == 0u) {
            Out[row0] = v0; Out[row0 + 1u] = v1; Out[row0 + 2u] = v2; Out[row0 + 3u] = v3;
        }
    } else {
        for (uint r = row0; r < p.out_dim && r < row0 + 4u; ++r) {
            device const half4* wr = reinterpret_cast<device const half4*>(W + ulong(r) * rs);
            float4 s = float4(0.0f);
            for (uint i = lane; i < k4; i += 32u) { s = fma(float4(wr[i]), x4[i], s); }
            float v = simd_sum((s.x + s.y) + (s.z + s.w));
            if (lane == 0u) { Out[r] = v; }
        }
    }
}

// =============================================================================
// 2) Vectorized float4 + simd_sum Norms, Fused ResAdd+NextNorm & QKV Norm+RoPE
// =============================================================================

inline float g4f_tg_reduce_sum(float val, uint tid, uint tg_size, uint sg, uint lane, threadgroup float* tg_red) {
    val = simd_sum(val);
    if (lane == 0u) { tg_red[sg] = val; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_size + 31u) >> 5u;
    float total = simd_sum((tid < n_sg) ? tg_red[tid] : 0.0f);
    if (tid == 0u) { tg_red[0] = total; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return tg_red[0];
}

// grid = (m_tokens, 1, 1), tg = (256, 1, 1)
kernel void tv_g4_rmsnorm_fast(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4FastNormParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tgid >= p.m_tokens) { return; }
    ulong base = ulong(tgid) * ulong(p.dim);
    threadgroup float tg_red[32];
    float sq = 0.0f;
    if ((p.dim & 3u) == 0u) {
        uint n4 = p.dim >> 2u;
        device const float4* x4 = reinterpret_cast<device const float4*>(X + base);
        float4 s4 = float4(0.0f);
        for (uint i = tid; i < n4; i += tg_size) { float4 v = x4[i]; s4 = fma(v, v, s4); }
        sq = (s4.x + s4.y) + (s4.z + s4.w);
        float total = g4f_tg_reduce_sum(sq, tid, tg_size, sg, lane, tg_red);
        float inv_rms = rsqrt(total / float(p.dim) + p.eps);
        device const float4* w4 = reinterpret_cast<device const float4*>(W);
        device float4* o4 = reinterpret_cast<device float4*>(Out + base);
        for (uint i = tid; i < n4; i += tg_size) { o4[i] = x4[i] * inv_rms * w4[i]; }
    } else {
        for (uint i = tid; i < p.dim; i += tg_size) { float v = X[base + i]; sq = fma(v, v, sq); }
        float total = g4f_tg_reduce_sum(sq, tid, tg_size, sg, lane, tg_red);
        float inv_rms = rsqrt(total / float(p.dim) + p.eps);
        for (uint i = tid; i < p.dim; i += tg_size) { Out[base + i] = X[base + i] * inv_rms * W[i]; }
    }
}

// Fuses post-branch RMSNorm (optional if post_eps < 0) + residual add + layer_output_scale
// AND immediately computes next RMSNorm(H, NextW, next_eps) -> XNorm!
// grid = (m_tokens, 1, 1), tg = (256, 1, 1)
kernel void tv_g4_res_add_next_norm_fast(
    device float* H [[buffer(0)]],
    device const float* Branch [[buffer(1)]],
    device const float* PostW [[buffer(2)]],
    device const float* NextW [[buffer(3)]],
    device float* XNorm [[buffer(4)]],
    constant G4FastResNextNormParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tgid >= p.m_tokens) { return; }
    ulong base = ulong(tgid) * ulong(p.dim);
    float sc = p.out_scale;
    threadgroup float tg_red[32];

    if ((p.dim & 3u) == 0u) {
        uint n4 = p.dim >> 2u;
        device float4* h4 = reinterpret_cast<device float4*>(H + base);
        device const float4* b4 = reinterpret_cast<device const float4*>(Branch + base);
        device const float4* pw4 = reinterpret_cast<device const float4*>(PostW);
        device const float4* nw4 = reinterpret_cast<device const float4*>(NextW);
        device float4* x4 = reinterpret_cast<device float4*>(XNorm + base);

        float inv_rms_b = 1.0f;
        bool use_post = (p.post_eps >= 0.0f);
        if (use_post) {
            float4 s4 = float4(0.0f);
            for (uint i = tid; i < n4; i += tg_size) { float4 v = b4[i]; s4 = fma(v, v, s4); }
            float total_b = g4f_tg_reduce_sum((s4.x + s4.y) + (s4.z + s4.w), tid, tg_size, sg, lane, tg_red);
            inv_rms_b = rsqrt(total_b / float(p.dim) + p.post_eps);
        }

        float4 sq4 = float4(0.0f);
        for (uint i = tid; i < n4; i += tg_size) {
            float4 bv = use_post ? (b4[i] * inv_rms_b * pw4[i]) : b4[i];
            float4 hv = (h4[i] + bv) * sc;
            h4[i] = hv;
            sq4 = fma(hv, hv, sq4);
        }
        float total_h = g4f_tg_reduce_sum((sq4.x + sq4.y) + (sq4.z + sq4.w), tid, tg_size, sg, lane, tg_red);
        float inv_rms_h = rsqrt(total_h / float(p.dim) + p.next_eps);
        for (uint i = tid; i < n4; i += tg_size) {
            x4[i] = h4[i] * inv_rms_h * nw4[i];
        }
    } else {
        float inv_rms_b = 1.0f;
        bool use_post = (p.post_eps >= 0.0f);
        if (use_post) {
            float sq_b = 0.0f;
            for (uint i = tid; i < p.dim; i += tg_size) { float v = Branch[base + i]; sq_b = fma(v, v, sq_b); }
            float total_b = g4f_tg_reduce_sum(sq_b, tid, tg_size, sg, lane, tg_red);
            inv_rms_b = rsqrt(total_b / float(p.dim) + p.post_eps);
        }
        float sq_h = 0.0f;
        for (uint i = tid; i < p.dim; i += tg_size) {
            float bv = use_post ? (Branch[base + i] * inv_rms_b * PostW[i]) : Branch[base + i];
            float hv = (H[base + i] + bv) * sc;
            H[base + i] = hv;
            sq_h = fma(hv, hv, sq_h);
        }
        float total_h = g4f_tg_reduce_sum(sq_h, tid, tg_size, sg, lane, tg_red);
        float inv_rms_h = rsqrt(total_h / float(p.dim) + p.next_eps);
        for (uint i = tid; i < p.dim; i += tg_size) {
            XNorm[base + i] = H[base + i] * inv_rms_h * NextW[i];
        }
    }
}

// Fast float4 + simd_sum post-branch residual add + scale (when no next norm follows).
// grid = (m_tokens, 1, 1), tg = (256, 1, 1)
kernel void tv_g4_res_add_scale_fast(
    device float* H [[buffer(0)]],
    device const float* Branch [[buffer(1)]],
    device const float* W [[buffer(2)]],
    constant G4FastNormParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tgid >= p.m_tokens) { return; }
    ulong base = ulong(tgid) * ulong(p.dim);
    float sc = p.out_scale;
    threadgroup float tg_red[32];
    if ((p.dim & 3u) == 0u) {
        uint n4 = p.dim >> 2u;
        device float4* h4 = reinterpret_cast<device float4*>(H + base);
        device const float4* b4 = reinterpret_cast<device const float4*>(Branch + base);
        if (p.eps < 0.0f) {
            for (uint i = tid; i < n4; i += tg_size) { h4[i] = (h4[i] + b4[i]) * sc; }
            return;
        }
        float4 s4 = float4(0.0f);
        for (uint i = tid; i < n4; i += tg_size) { float4 v = b4[i]; s4 = fma(v, v, s4); }
        float total = g4f_tg_reduce_sum((s4.x + s4.y) + (s4.z + s4.w), tid, tg_size, sg, lane, tg_red);
        float inv_rms = rsqrt(total / float(p.dim) + p.eps);
        device const float4* w4 = reinterpret_cast<device const float4*>(W);
        for (uint i = tid; i < n4; i += tg_size) { h4[i] = (h4[i] + b4[i] * inv_rms * w4[i]) * sc; }
    } else {
        if (p.eps < 0.0f) {
            for (uint i = tid; i < p.dim; i += tg_size) { H[base + i] = (H[base + i] + Branch[base + i]) * sc; }
            return;
        }
        float sq = 0.0f;
        for (uint i = tid; i < p.dim; i += tg_size) { float v = Branch[base + i]; sq = fma(v, v, sq); }
        float total = g4f_tg_reduce_sum(sq, tid, tg_size, sg, lane, tg_red);
        float inv_rms = rsqrt(total / float(p.dim) + p.eps);
        for (uint i = tid; i < p.dim; i += tg_size) {
            H[base + i] = (H[base + i] + Branch[base + i] * inv_rms * W[i]) * sc;
        }
    }
}

// Fast simd_sum PLE norm + add. grid = (num_layers, m_tokens, 1), tg = (256, 1, 1).
kernel void tv_g4_ple_norm_add_fast(
    device const float* PleProj [[buffer(0)]],
    device const float* PleTok [[buffer(1)]],
    device const float* ProjNorm [[buffer(2)]],
    device float* InpPle [[buffer(3)]],
    constant G4FastPleInitParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint2 tg_dims [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tid = tptg.x, tg_size = tg_dims.x;
    uint l = tgid.x, m = tgid.y;
    if (l >= p.num_layers || m >= p.m_tokens) { return; }
    ulong base = (ulong(m) * ulong(p.num_layers) + ulong(l)) * ulong(p.ple_dim);
    threadgroup float tg_red[32];
    float sq = 0.0f;
    for (uint i = tid; i < p.ple_dim; i += tg_size) {
        float v = PleProj[base + i];
        sq = fma(v, v, sq);
    }
    float total = g4f_tg_reduce_sum(sq, tid, tg_size, sg, lane, tg_red);
    float inv_rms_sc = rsqrt(total / float(p.ple_dim) + p.proj_eps) * p.proj_scale;
    for (uint i = tid; i < p.ple_dim; i += tg_size) {
        InpPle[base + i] = fma(PleProj[base + i] * inv_rms_sc, ProjNorm[i], PleTok[base + i] * p.tok_scale);
    }
}

// Fast simd_sum + sincos Q/K/V RMSNorm + NEOX RoPE + KV Cache Store.
// grid = (num_q_heads + (owns_kv ? num_kv_heads : 0), m_tokens, 1), tg = (256, 1, 1).
kernel void tv_g4_qkv_norm_rope_kv_store_fast(
    device const float* QCur [[buffer(0)]],
    device const float* KCur [[buffer(1)]],
    device const float* VCur [[buffer(2)]],
    device const float* QNorm [[buffer(3)]],
    device const float* KNorm [[buffer(4)]],
    device const float* InvFreqs [[buffer(5)]],
    device float* QRot [[buffer(6)]],
    device half* KCache [[buffer(7)]],
    device half* VCache [[buffer(8)]],
    constant G4FastQkvRopeParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint2 tg_dims [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tid = tptg.x, tg_size = tg_dims.x;
    uint h_idx = tgid.x, m = tgid.y;
    if (m >= p.m_tokens) { return; }
    uint hd = p.head_dim;
    uint half_hd = hd >> 1u;
    uint pos = p.start_pos + m;
    threadgroup float tg_vec[512];
    threadgroup float tg_red[32];
    bool use_v_norm = (p.flags & 1u) != 0u;
    bool qk_norm_after_rope = (p.flags & 2u) != 0u;

    if (h_idx < p.num_q_heads) {
        ulong q_base = (ulong(m) * ulong(p.num_q_heads) + ulong(h_idx)) * ulong(hd);
        if (qk_norm_after_rope) {
            for (uint d = tid; d < hd; d += tg_size) { tg_vec[d] = QCur[q_base + d]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < half_hd; i += tg_size) {
                float cs;
                float sn = sincos(float(pos) * InvFreqs[i], cs);
                float x0 = tg_vec[i], x1 = tg_vec[i + half_hd];
                tg_vec[i] = fma(x0, cs, -x1 * sn);
                tg_vec[i + half_hd] = fma(x0, sn, x1 * cs);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sq = 0.0f;
            for (uint d = tid; d < hd; d += tg_size) { float v = tg_vec[d]; sq = fma(v, v, sq); }
            float inv_rms = rsqrt(g4f_tg_reduce_sum(sq, tid, tg_size, sg, lane, tg_red) / float(hd) + p.eps);
            for (uint d = tid; d < hd; d += tg_size) { QRot[q_base + d] = tg_vec[d] * inv_rms * QNorm[d]; }
        } else {
            float sq = 0.0f;
            for (uint d = tid; d < hd; d += tg_size) {
                float v = QCur[q_base + d];
                tg_vec[d] = v;
                sq = fma(v, v, sq);
            }
            float inv_rms = rsqrt(g4f_tg_reduce_sum(sq, tid, tg_size, sg, lane, tg_red) / float(hd) + p.eps);
            for (uint d = tid; d < hd; d += tg_size) { tg_vec[d] = tg_vec[d] * inv_rms * QNorm[d]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < half_hd; i += tg_size) {
                float cs;
                float sn = sincos(float(pos) * InvFreqs[i], cs);
                float x0 = tg_vec[i], x1 = tg_vec[i + half_hd];
                QRot[q_base + i] = fma(x0, cs, -x1 * sn);
                QRot[q_base + i + half_hd] = fma(x0, sn, x1 * cs);
            }
        }
    } else if (p.owns_kv != 0u && h_idx < p.num_q_heads + p.num_kv_heads) {
        uint kvh = h_idx - p.num_q_heads;
        ulong kv_in_base = (ulong(m) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(hd);
        uint slot = (p.is_swa != 0u) ? (pos % p.kv_cap) : pos;
        ulong cache_base = (ulong(kvh) * ulong(p.kv_cap) + ulong(slot)) * ulong(hd);

        if (qk_norm_after_rope) {
            for (uint d = tid; d < hd; d += tg_size) { tg_vec[d] = KCur[kv_in_base + d]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < half_hd; i += tg_size) {
                float cs;
                float sn = sincos(float(pos) * InvFreqs[i], cs);
                float x0 = tg_vec[i], x1 = tg_vec[i + half_hd];
                tg_vec[i] = fma(x0, cs, -x1 * sn);
                tg_vec[i + half_hd] = fma(x0, sn, x1 * cs);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sq_k = 0.0f;
            for (uint d = tid; d < hd; d += tg_size) { float v = tg_vec[d]; sq_k = fma(v, v, sq_k); }
            float inv_rms_k = rsqrt(g4f_tg_reduce_sum(sq_k, tid, tg_size, sg, lane, tg_red) / float(hd) + p.eps);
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
            float inv_rms_k = rsqrt(g4f_tg_reduce_sum(sq_k, tid, tg_size, sg, lane, tg_red) / float(hd) + p.eps);
            for (uint d = tid; d < hd; d += tg_size) { tg_vec[d] = tg_vec[d] * inv_rms_k * KNorm[d]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < half_hd; i += tg_size) {
                float cs;
                float sn = sincos(float(pos) * InvFreqs[i], cs);
                float x0 = tg_vec[i], x1 = tg_vec[i + half_hd];
                KCache[cache_base + i] = half(fma(x0, cs, -x1 * sn));
                KCache[cache_base + i + half_hd] = half(fma(x0, sn, x1 * cs));
            }
        }

        if (use_v_norm) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sq_v = 0.0f;
            for (uint d = tid; d < hd; d += tg_size) {
                float v = VCur[kv_in_base + d];
                tg_vec[d] = v;
                sq_v = fma(v, v, sq_v);
            }
            float inv_rms_v = rsqrt(g4f_tg_reduce_sum(sq_v, tid, tg_size, sg, lane, tg_red) / float(hd) + p.eps);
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

// =============================================================================
// 3) Pillar 1: SWA + Global Grouped-MQA/GQA Split-KV FlashDecoding (M = 1)
//    Grid = (num_kv_heads, num_splits, 1), TG = (32 * gqa, 1, 1) (gqa <= 8).
//    Cooperative BK = 4 half4 K/V tile into 8 KB SRAM shared by ALL gqa Q heads!
// =============================================================================

kernel void tv_g4_attn_grouped_splitkv_s1(
    device const float* QRot [[buffer(0)]],
    device const half* KCache [[buffer(1)]],
    device const half* VCache [[buffer(2)]],
    device float* SplitM [[buffer(3)]],
    device float* SplitL [[buffer(4)]],
    device float* SplitO [[buffer(5)]],
    constant G4FastAttnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint2 tg_dims [[threads_per_threadgroup]])
{
    uint kvh = tgid.x;
    uint sp = tgid.y;
    if (kvh >= p.num_kv_heads || sp >= p.num_splits) { return; }
    uint tid = tptg.x;
    uint tg_size = tg_dims.x;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint gqa = p.num_q_heads / p.num_kv_heads;
    uint qh = kvh * gqa + sg;

    uint pos = p.start_pos;
    uint win_start = (p.is_swa != 0u && pos + 1u > p.sliding_window)
        ? (pos + 1u - p.sliding_window) : 0u;
    uint seq_count = pos + 1u - win_start;
    uint chunk = (seq_count + p.num_splits - 1u) / p.num_splits;
    uint i_beg = sp * chunk;
    uint i_end = min(i_beg + chunk, seq_count);
    uint part_idx = qh * p.num_splits + sp;

    if (i_beg >= i_end) {
        if (lane == 0u && sg < gqa) {
            SplitM[part_idx] = -INFINITY;
            SplitL[part_idx] = 0.0f;
        }
        return;
    }

    uint hd = p.head_dim;
    uint hd4 = hd >> 2u;
    uint chunks4 = (hd4 + 31u) >> 5u;
    float4 qv[4];
    float4 ov[4];
    bool hv[4];
    device const float4* q4 = reinterpret_cast<device const float4*>(QRot + ulong(qh) * ulong(hd));
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        uint d4 = lane + c * 32u;
        hv[c] = (c < chunks4) && (d4 < hd4);
        qv[c] = hv[c] ? q4[d4] : float4(0.0f);
        ov[c] = float4(0.0f);
    }

    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    float qk_scale_log2 = p.attn_scale * G4F_LOG2E;
    device const half4* k_all4 = reinterpret_cast<device const half4*>(KCache);
    device const half4* v_all4 = reinterpret_cast<device const half4*>(VCache);
    ulong kv_head_base4 = (ulong(kvh) * ulong(p.kv_cap) * ulong(hd)) >> 2u;

    threadgroup half4 tg_k4[4 * 128];
    threadgroup half4 tg_v4[4 * 128];

    for (uint i_base = i_beg; i_base < i_end; i_base += 4u) {
        uint tile = min(4u, i_end - i_base);
        uint total4 = tile * hd4;
        for (uint idx = tid; idx < total4; idx += tg_size) {
            uint r = idx / hd4;
            uint c4 = idx - r * hd4;
            uint t_log = win_start + i_base + r;
            uint slot = (p.is_swa != 0u) ? (t_log % p.kv_cap) : t_log;
            ulong off4 = kv_head_base4 + ulong(slot) * ulong(hd4) + ulong(c4);
            tg_k4[r * 128u + c4] = k_all4[off4];
            tg_v4[r * 128u + c4] = v_all4[off4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0u; r < tile; ++r) {
            uint rbase = r * 128u;
            float4 d4 = float4(0.0f);
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                if (hv[c]) { d4 = fma(qv[c], float4(tg_k4[rbase + lane + c * 32u]), d4); }
            }
            float score_l2 = simd_sum((d4.x + d4.y) + (d4.z + d4.w)) * qk_scale_log2;
            float m_new = max(m_sg, score_l2);
            float alpha = (l_sg > 0.0f) ? exp2(m_sg - m_new) : 0.0f;
            float beta = exp2(score_l2 - m_new);
            l_sg = fma(l_sg, alpha, beta);
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                if (hv[c]) { ov[c] = fma(float4(beta), float4(tg_v4[rbase + lane + c * 32u]), ov[c] * alpha); }
            }
            m_sg = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg < gqa) {
        if (lane == 0u) {
            SplitM[part_idx] = m_sg;
            SplitL[part_idx] = l_sg;
        }
        device float4* out4 = reinterpret_cast<device float4*>(SplitO + ulong(part_idx) * ulong(hd));
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            if (hv[c]) { out4[lane + c * 32u] = ov[c]; }
        }
    }
}

// Fast Split-KV Stage 2 Reduce (matches log2-scaled SplitM from tv_g4_attn_grouped_splitkv_s1).
// Grid = (num_q_heads, 1, 1), TG = (128, 1, 1).
kernel void tv_g4_attn_splitkv_reduce_fast(
    device const float* SplitM [[buffer(0)]],
    device const float* SplitL [[buffer(1)]],
    device const float* SplitO [[buffer(2)]],
    device float* AttnCtx [[buffer(3)]],
    constant G4FastAttnParams& p [[buffer(4)]],
    uint qh [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (qh >= p.num_q_heads) { return; }
    uint hd = p.head_dim;
    uint hd4 = hd >> 2u;
    uint base_part = qh * p.num_splits;
    threadgroup float tg_w[64];

    if (tid == 0u) {
        float m_global = -INFINITY;
        for (uint sp = 0u; sp < p.num_splits; ++sp) {
            if (SplitL[base_part + sp] > 0.0f) { m_global = max(m_global, SplitM[base_part + sp]); }
        }
        float denom = 0.0f;
        for (uint sp = 0u; sp < p.num_splits; ++sp) {
            float l = SplitL[base_part + sp];
            if (l > 0.0f) {
                float w = exp2(SplitM[base_part + sp] - m_global);
                tg_w[sp] = w;
                denom = fma(w, l, denom);
            } else {
                tg_w[sp] = 0.0f;
            }
        }
        float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        for (uint sp = 0u; sp < p.num_splits; ++sp) { tg_w[sp] *= inv_d; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float4* so4 = reinterpret_cast<device const float4*>(SplitO);
    device float4* out4 = reinterpret_cast<device float4*>(AttnCtx + ulong(qh) * ulong(hd));
    for (uint d4 = tid; d4 < hd4; d4 += tg_size) {
        float4 acc = float4(0.0f);
        for (uint sp = 0u; sp < p.num_splits; ++sp) {
            float w = tg_w[sp];
            if (w > 0.0f) {
                acc = fma(float4(w), so4[ulong(base_part + sp) * ulong(hd4) + d4], acc);
            }
        }
        out4[d4] = acc;
    }
}

// =============================================================================
// 4) Pillar 2A: Tiled FlashAttention-2 Prefill (SWA ring-buffer + Global causal)
// =============================================================================

// Grid = (num_kv_heads, ceil(m_tokens / 4), 1), TG = (32 * gqa, 1, 1) (gqa <= 8, hd <= 256).
kernel void tv_g4_attn_flash_prefill_hd256(
    device const float* QRot [[buffer(0)]],
    device const half* KCache [[buffer(1)]],
    device const half* VCache [[buffer(2)]],
    device float* AttnCtx [[buffer(3)]],
    constant G4FastAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint2 tg_dims [[threads_per_threadgroup]])
{
    uint kvh = tgid.x;
    uint tok_base = tgid.y * 4u;
    if (kvh >= p.num_kv_heads || tok_base >= p.m_tokens) { return; }
    uint tid = tptg.x, tg_size = tg_dims.x;
    uint sg = tid >> 5u, lane = tid & 31u;
    uint gqa = p.num_q_heads / p.num_kv_heads;
    uint qh = kvh * gqa + sg;
    bool active_sg = (sg < gqa) && (qh < p.num_q_heads);
    uint nq = min(4u, p.m_tokens - tok_base);

    uint hd = p.head_dim;
    uint hd4 = hd >> 2u;
    uint chunks4 = (hd4 + 31u) >> 5u;
    float qk_scale_l2 = p.attn_scale * G4F_LOG2E;

    threadgroup half4 tg_k4[16 * 64];
    threadgroup half4 tg_v4[16 * 64];

    float4 q_reg[4][2];
    float4 o_acc[4][2];
    float m_acc[4];
    float l_acc[4];
    ulong q_tok_stride4 = (ulong(p.num_q_heads) * ulong(hd)) >> 2u;
    device const float4* q_all4 = reinterpret_cast<device const float4*>(QRot);
    #pragma unroll
    for (uint qi = 0u; qi < 4u; ++qi) {
        m_acc[qi] = -INFINITY;
        l_acc[qi] = 0.0f;
        q_reg[qi][0] = float4(0.0f); q_reg[qi][1] = float4(0.0f);
        o_acc[qi][0] = float4(0.0f); o_acc[qi][1] = float4(0.0f);
        if (active_sg && qi < nq) {
            device const float4* qp4 = q_all4 + ulong(tok_base + qi) * q_tok_stride4 + ulong(qh) * ulong(hd4);
            if (lane < hd4) { q_reg[qi][0] = qp4[lane]; }
            if (chunks4 > 1u && lane + 32u < hd4) { q_reg[qi][1] = qp4[lane + 32u]; }
        }
    }

    device const half4* k_all4 = reinterpret_cast<device const half4*>(KCache);
    device const half4* v_all4 = reinterpret_cast<device const half4*>(VCache);
    ulong kv_head_base4 = (ulong(kvh) * ulong(p.kv_cap) * ulong(hd)) >> 2u;

    uint pos0 = p.start_pos + tok_base;
    uint min_k = (p.is_swa != 0u && pos0 + 1u > p.sliding_window) ? (pos0 + 1u - p.sliding_window) : 0u;
    uint max_k = pos0 + nq;

    for (uint t_base = min_k; t_base < max_k; t_base += 16u) {
        uint tile = min(16u, max_k - t_base);
        uint total4 = tile * hd4;
        for (uint idx = tid; idx < total4; idx += tg_size) {
            uint r = idx / hd4;
            uint c4 = idx - r * hd4;
            uint k_pos = t_base + r;
            uint slot = (p.is_swa != 0u) ? (k_pos % p.kv_cap) : k_pos;
            ulong off4 = kv_head_base4 + ulong(slot) * ulong(hd4) + ulong(c4);
            tg_k4[r * 64u + c4] = k_all4[off4];
            tg_v4[r * 64u + c4] = v_all4[off4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_sg) {
            bool all_causal = (t_base + tile <= pos0 + 1u);
            bool all_in_win = (p.is_swa == 0u) || (t_base + p.sliding_window > pos0 + nq - 1u);
            bool fast_tile = all_causal && all_in_win;
            for (uint r = 0u; r < tile; ++r) {
                uint rb = r * 64u;
                float4 k0 = (lane < hd4) ? float4(tg_k4[rb + lane]) : float4(0.0f);
                float4 v0 = (lane < hd4) ? float4(tg_v4[rb + lane]) : float4(0.0f);
                float4 k1 = (chunks4 > 1u && lane + 32u < hd4) ? float4(tg_k4[rb + lane + 32u]) : float4(0.0f);
                float4 v1 = (chunks4 > 1u && lane + 32u < hd4) ? float4(tg_v4[rb + lane + 32u]) : float4(0.0f);
                uint k_pos = t_base + r;

                #pragma unroll
                for (uint qi = 0u; qi < 4u; ++qi) {
                    uint pos_q = pos0 + qi;
                    if (qi < nq && (fast_tile || (k_pos <= pos_q && (p.is_swa == 0u || k_pos + p.sliding_window > pos_q)))) {
                        float4 d4 = q_reg[qi][0] * k0;
                        if (chunks4 > 1u) { d4 = fma(q_reg[qi][1], k1, d4); }
                        float score_l2 = simd_sum((d4.x + d4.y) + (d4.z + d4.w)) * qk_scale_l2;
                        float m_new = max(m_acc[qi], score_l2);
                        float alpha = (l_acc[qi] > 0.0f) ? exp2(m_acc[qi] - m_new) : 0.0f;
                        float beta = exp2(score_l2 - m_new);
                        l_acc[qi] = fma(l_acc[qi], alpha, beta);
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
        device float4* out_all4 = reinterpret_cast<device float4*>(AttnCtx);
        for (uint qi = 0u; qi < nq; ++qi) {
            float inv_l = (l_acc[qi] > 0.0f) ? (1.0f / l_acc[qi]) : 0.0f;
            device float4* op4 = out_all4 + ulong(tok_base + qi) * q_tok_stride4 + ulong(qh) * ulong(hd4);
            if (lane < hd4) { op4[lane] = o_acc[qi][0] * inv_l; }
            if (chunks4 > 1u && lane + 32u < hd4) { op4[lane + 32u] = o_acc[qi][1] * inv_l; }
        }
    }
}

// Grid = (num_kv_heads, ceil(m_tokens / 2), 1), TG = (32 * gqa, 1, 1) (gqa <= 8, hd <= 512).
kernel void tv_g4_attn_flash_prefill_hd512(
    device const float* QRot [[buffer(0)]],
    device const half* KCache [[buffer(1)]],
    device const half* VCache [[buffer(2)]],
    device float* AttnCtx [[buffer(3)]],
    constant G4FastAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint2 tg_dims [[threads_per_threadgroup]])
{
    uint kvh = tgid.x;
    uint tok_base = tgid.y * 2u;
    if (kvh >= p.num_kv_heads || tok_base >= p.m_tokens) { return; }
    uint tid = tptg.x, tg_size = tg_dims.x;
    uint sg = tid >> 5u, lane = tid & 31u;
    uint gqa = p.num_q_heads / p.num_kv_heads;
    uint qh = kvh * gqa + sg;
    bool active_sg = (sg < gqa) && (qh < p.num_q_heads);
    uint nq = min(2u, p.m_tokens - tok_base);

    uint hd = p.head_dim;
    uint hd4 = hd >> 2u;
    float qk_scale_l2 = p.attn_scale * G4F_LOG2E;

    threadgroup half4 tg_k4[8 * 128];
    threadgroup half4 tg_v4[8 * 128];

    float4 q_reg[2][4];
    float4 o_acc[2][4];
    float m_acc[2] = {-INFINITY, -INFINITY};
    float l_acc[2] = {0.0f, 0.0f};
    ulong q_tok_stride4 = (ulong(p.num_q_heads) * ulong(hd)) >> 2u;
    device const float4* q_all4 = reinterpret_cast<device const float4*>(QRot);
    #pragma unroll
    for (uint qi = 0u; qi < 2u; ++qi) {
        device const float4* qp4 = q_all4 + ulong(tok_base + qi) * q_tok_stride4 + ulong(qh) * ulong(hd4);
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            uint d4 = lane + c * 32u;
            q_reg[qi][c] = (active_sg && qi < nq && d4 < hd4) ? qp4[d4] : float4(0.0f);
            o_acc[qi][c] = float4(0.0f);
        }
    }

    device const half4* k_all4 = reinterpret_cast<device const half4*>(KCache);
    device const half4* v_all4 = reinterpret_cast<device const half4*>(VCache);
    ulong kv_head_base4 = (ulong(kvh) * ulong(p.kv_cap) * ulong(hd)) >> 2u;

    uint pos0 = p.start_pos + tok_base;
    uint min_k = (p.is_swa != 0u && pos0 + 1u > p.sliding_window) ? (pos0 + 1u - p.sliding_window) : 0u;
    uint max_k = pos0 + nq;

    for (uint t_base = min_k; t_base < max_k; t_base += 8u) {
        uint tile = min(8u, max_k - t_base);
        uint total4 = tile * hd4;
        for (uint idx = tid; idx < total4; idx += tg_size) {
            uint r = idx / hd4;
            uint c4 = idx - r * hd4;
            uint k_pos = t_base + r;
            uint slot = (p.is_swa != 0u) ? (k_pos % p.kv_cap) : k_pos;
            ulong off4 = kv_head_base4 + ulong(slot) * ulong(hd4) + ulong(c4);
            tg_k4[r * 128u + c4] = k_all4[off4];
            tg_v4[r * 128u + c4] = v_all4[off4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_sg) {
            bool all_causal = (t_base + tile <= pos0 + 1u);
            bool all_in_win = (p.is_swa == 0u) || (t_base + p.sliding_window > pos0 + nq - 1u);
            bool fast_tile = all_causal && all_in_win;
            for (uint r = 0u; r < tile; ++r) {
                uint rb = r * 128u;
                float4 kv[4], vv[4];
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    uint d4 = lane + c * 32u;
                    kv[c] = (d4 < hd4) ? float4(tg_k4[rb + d4]) : float4(0.0f);
                    vv[c] = (d4 < hd4) ? float4(tg_v4[rb + d4]) : float4(0.0f);
                }
                uint k_pos = t_base + r;
                #pragma unroll
                for (uint qi = 0u; qi < 2u; ++qi) {
                    uint pos_q = pos0 + qi;
                    if (qi < nq && (fast_tile || (k_pos <= pos_q && (p.is_swa == 0u || k_pos + p.sliding_window > pos_q)))) {
                        float4 d4 = q_reg[qi][0] * kv[0];
                        d4 = fma(q_reg[qi][1], kv[1], d4);
                        d4 = fma(q_reg[qi][2], kv[2], d4);
                        d4 = fma(q_reg[qi][3], kv[3], d4);
                        float score_l2 = simd_sum((d4.x + d4.y) + (d4.z + d4.w)) * qk_scale_l2;
                        float m_new = max(m_acc[qi], score_l2);
                        float alpha = (l_acc[qi] > 0.0f) ? exp2(m_acc[qi] - m_new) : 0.0f;
                        float beta = exp2(score_l2 - m_new);
                        l_acc[qi] = fma(l_acc[qi], alpha, beta);
                        m_acc[qi] = m_new;
                        #pragma unroll
                        for (uint c = 0u; c < 4u; ++c) {
                            o_acc[qi][c] = fma(float4(beta), vv[c], o_acc[qi][c] * alpha);
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_sg) {
        device float4* out_all4 = reinterpret_cast<device float4*>(AttnCtx);
        for (uint qi = 0u; qi < nq; ++qi) {
            float inv_l = (l_acc[qi] > 0.0f) ? (1.0f / l_acc[qi]) : 0.0f;
            device float4* op4 = out_all4 + ulong(tok_base + qi) * q_tok_stride4 + ulong(qh) * ulong(hd4);
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                uint d4 = lane + c * 32u;
                if (d4 < hd4) { op4[d4] = o_acc[qi][c] * inv_l; }
            }
        }
    }
}

// =============================================================================
// 5) Pillar 2B: Dual-Path M5 Metal 4 NAX / M1..M4 simdgroup_half8x8 GEMMs
//    - BM=32, BN=32, BK=32 (4 KB SRAM, 4x parallelism for ffn_down / wo / wq)
//    - BM=64, BN=64, BK=32 (8 KB SRAM, wide-N projections)
//    - BM=64, BN=32, BK=32 fused FFN Gate+Up GeGLU/SwiGLU
// =============================================================================

inline void g4f_load_x64x32_h(
    device const float* X, uint m_base, uint m_tokens, uint k_base, uint in_dim,
    bool exact_k, uint tid, threadgroup half* tg_x)
{
    uint xm = tid >> 3u, xk = (tid & 7u) * 4u, gk = k_base + xk;
    for (uint rm = 0u; rm < 64u; rm += 16u) {
        uint m = m_base + rm + xm, dst = (rm + xm) * 32u + xk;
        if (m < m_tokens && (exact_k || gk + 4u <= in_dim)) {
            *reinterpret_cast<threadgroup half4*>(tg_x + dst) =
                half4(*reinterpret_cast<device const float4*>(X + ulong(m) * ulong(in_dim) + ulong(gk)));
        } else {
            for (uint j = 0u; j < 4u; ++j) {
                tg_x[dst + j] = (m < m_tokens && gk + j < in_dim)
                    ? half(X[ulong(m) * ulong(in_dim) + ulong(gk + j)]) : half(0.0h);
            }
        }
    }
}

#ifdef TV_USE_METAL4_NAX
#define G4F_GEMM64_PROLOGUE() \
    constexpr auto desc = matmul2d_descriptor( \
        64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate); \
    matmul2d<desc, execution_simdgroups<4>> op; \
    auto tX = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_x, dextents<int, 2>(32, 64)); \
    auto tW = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_w, dextents<int, 2>(32, 64)); \
    auto cT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>(); \
    _Pragma("clang loop unroll(full)") \
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) { cT[i] = 0.0f; } }

#define G4F_GEMM64_MMA_STEP() \
    op.run(tX, tW, cT); \
    threadgroup_barrier(mem_flags::mem_threadgroup)

#define G4F_GEMM64_STORE() \
    _Pragma("clang loop unroll(full)") \
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) { \
        if (cT.is_valid_element(i)) { \
            auto idx = cT.get_multidimensional_index(i); \
            uint n = n_base + uint(idx[0]), m = m_base + uint(idx[1]); \
            if (m < p.m_tokens && n < p.out_dim) { Out[ulong(m) * ulong(p.out_dim) + ulong(n)] = cT[i]; } \
        } \
    }
#else
#define G4F_GEMM64_PROLOGUE() \
    uint m0 = (sg >> 1u) * 32u, n0 = (sg & 1u) * 32u; \
    threadgroup float tg_ep[4 * 64]; \
    simdgroup_float8x8 acc[4][4]; \
    for (uint mi = 0u; mi < 4u; ++mi) for (uint nj = 0u; nj < 4u; ++nj) acc[mi][nj] = simdgroup_float8x8(0.0f);

#define G4F_GEMM64_MMA_STEP() \
    for (uint k_sub = 0u; k_sub < 32u; k_sub += 8u) { \
        simdgroup_half8x8 a[4]; \
        simdgroup_load(a[0], &tg_x[(m0 + 0u)  * 32u + k_sub], 32ul); \
        simdgroup_load(a[1], &tg_x[(m0 + 8u)  * 32u + k_sub], 32ul); \
        simdgroup_load(a[2], &tg_x[(m0 + 16u) * 32u + k_sub], 32ul); \
        simdgroup_load(a[3], &tg_x[(m0 + 24u) * 32u + k_sub], 32ul); \
        for (uint nj = 0u; nj < 4u; ++nj) { \
            simdgroup_half8x8 bj; \
            simdgroup_load(bj, &tg_w[(n0 + nj * 8u) * 32u + k_sub], 32ul, ulong2(0ul), true); \
            simdgroup_multiply_accumulate(acc[0][nj], a[0], bj, acc[0][nj]); \
            simdgroup_multiply_accumulate(acc[1][nj], a[1], bj, acc[1][nj]); \
            simdgroup_multiply_accumulate(acc[2][nj], a[2], bj, acc[2][nj]); \
            simdgroup_multiply_accumulate(acc[3][nj], a[3], bj, acc[3][nj]); \
        } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup)

#define G4F_GEMM64_STORE() \
    threadgroup float* ep = &tg_ep[sg * 64u]; \
    for (uint mi = 0u; mi < 4u; ++mi) for (uint nj = 0u; nj < 4u; ++nj) { \
        simdgroup_store(acc[mi][nj], ep, 8ul); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint idx = lane; idx < 64u; idx += 32u) { \
            uint m = m_base + m0 + mi * 8u + (idx >> 3u), n = n_base + n0 + nj * 8u + (idx & 7u); \
            if (m < p.m_tokens && n < p.out_dim) { Out[ulong(m) * ulong(p.out_dim) + ulong(n)] = ep[idx]; } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
    }
#endif

#define G4F_GEMM64_SIG(WTYPE) \
    device const float* X [[buffer(0)]], device const WTYPE* W [[buffer(1)]], \
    device float* Out [[buffer(2)]], constant G4FastGemvParams& p [[buffer(3)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint2 tptg [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]

// Compact BM = 32, BN = 32, BK = 32 Q4_0 GEMM (4 KB SRAM, 1.4-2.0x faster on narrow-N / medium-M).
// Grid = (ceil(out_dim / 32), ceil(m_tokens / 32), 1), TG = (128, 1, 1).
kernel void tv_g4_gemm32_q4_0(G4F_GEMM64_SIG(uchar)) {
    uint tid = tptg.x, n_base = tgid.x * 32u, m_base = tgid.y * 32u;
    threadgroup half tg_x[32 * 32], tg_w[32 * 32];
#ifdef TV_USE_METAL4_NAX
    constexpr auto desc = matmul2d_descriptor(
        32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tX = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_x, dextents<int, 2>(32, 32));
    auto tW = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_w, dextents<int, 2>(32, 32));
    auto cT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) { cT[i] = 0.0f; } }
#else
    uint m0 = (sg >> 1u) * 16u, n0 = (sg & 1u) * 16u;
    threadgroup float tg_ep[4 * 64];
    simdgroup_float8x8 acc[2][2];
    for (uint mi = 0u; mi < 2u; ++mi) for (uint nj = 0u; nj < 2u; ++nj) acc[mi][nj] = simdgroup_float8x8(0.0f);
#endif
    uint xm = tid >> 3u, xk = (tid & 7u) * 4u;
    uint rn = tid >> 3u, j0 = (tid & 7u) * 2u;
    bool exact_k = (p.in_dim == p.blocks_per_row * 32u);
    for (uint b = 0u; b < p.blocks_per_row; ++b) {
        uint k_base = b * 32u;
        for (uint rm = 0u; rm < 32u; rm += 16u) {
            uint m = m_base + rm + xm, dst = (rm + xm) * 32u + xk;
            if (m < p.m_tokens && (exact_k || k_base + xk + 4u <= p.in_dim)) {
                *reinterpret_cast<threadgroup half4*>(tg_x + dst) =
                    half4(*reinterpret_cast<device const float4*>(X + ulong(m) * ulong(p.in_dim) + ulong(k_base + xk)));
            } else {
                for (uint j = 0u; j < 4u; ++j) {
                    tg_x[dst + j] = (m < p.m_tokens && k_base + xk + j < p.in_dim)
                        ? half(X[ulong(m) * ulong(p.in_dim) + ulong(k_base + xk + j)]) : half(0.0h);
                }
            }
        }
        for (uint ro = 0u; ro < 32u; ro += 16u) {
            uint rl = ro + rn, n_row = n_base + rl;
            if (n_row < p.out_dim) {
                device const uchar* blk = W + (ulong(n_row) * ulong(p.blocks_per_row) + ulong(b)) * 18ul;
                half dh = *(device const half*)blk;
                uchar b0 = blk[2u + j0], b1 = blk[2u + j0 + 1u];
                *reinterpret_cast<threadgroup half2*>(tg_w + rl * 32u + j0) =
                    half2(half(int(b0 & 0x0Fu) - 8), half(int(b1 & 0x0Fu) - 8)) * dh;
                *reinterpret_cast<threadgroup half2*>(tg_w + rl * 32u + 16u + j0) =
                    half2(half(int(b0 >> 4u) - 8), half(int(b1 >> 4u) - 8)) * dh;
            } else {
                *reinterpret_cast<threadgroup half2*>(tg_w + rl * 32u + j0) = half2(0.0h);
                *reinterpret_cast<threadgroup half2*>(tg_w + rl * 32u + 16u + j0) = half2(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef TV_USE_METAL4_NAX
        op.run(tX, tW, cT);
#else
        for (uint k_sub = 0u; k_sub < 32u; k_sub += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &tg_x[(m0 + 0u) * 32u + k_sub], 32ul);
            simdgroup_load(a1, &tg_x[(m0 + 8u) * 32u + k_sub], 32ul);
            simdgroup_load(b0, &tg_w[(n0 + 0u) * 32u + k_sub], 32ul, ulong2(0ul), true);
            simdgroup_load(b1, &tg_w[(n0 + 8u) * 32u + k_sub], 32ul, ulong2(0ul), true);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#ifdef TV_USE_METAL4_NAX
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint n = n_base + uint(idx[0]), m = m_base + uint(idx[1]);
            if (m < p.m_tokens && n < p.out_dim) { Out[ulong(m) * ulong(p.out_dim) + ulong(n)] = cT[i]; }
        }
    }
#else
    threadgroup float* ep = &tg_ep[sg * 64u];
    for (uint mi = 0u; mi < 2u; ++mi) for (uint nj = 0u; nj < 2u; ++nj) {
        simdgroup_store(acc[mi][nj], ep, 8ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 64u; idx += 32u) {
            uint m = m_base + m0 + mi * 8u + (idx >> 3u), n = n_base + n0 + nj * 8u + (idx & 7u);
            if (m < p.m_tokens && n < p.out_dim) { Out[ulong(m) * ulong(p.out_dim) + ulong(n)] = ep[idx]; }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
}

// Grid = (ceil(out_dim / 64), ceil(m_tokens / 64), 1), TG = (128, 1, 1).
kernel void tv_g4_gemm64_q4_0(G4F_GEMM64_SIG(uchar)) {
    uint tid = tptg.x, n_base = tgid.x * 64u, m_base = tgid.y * 64u;
    threadgroup half tg_x[64 * 32], tg_w[64 * 32];
    G4F_GEMM64_PROLOGUE();
    uint rn = tid >> 3u, j0 = (tid & 7u) * 2u;
    bool exact_k = (p.in_dim == p.blocks_per_row * 32u);
    for (uint b = 0u; b < p.blocks_per_row; ++b) {
        g4f_load_x64x32_h(X, m_base, p.m_tokens, b * 32u, p.in_dim, exact_k, tid, tg_x);
        for (uint ro = 0u; ro < 64u; ro += 16u) {
            uint rl = ro + rn, n_row = n_base + rl;
            if (n_row < p.out_dim) {
                device const uchar* blk = W + (ulong(n_row) * ulong(p.blocks_per_row) + ulong(b)) * 18ul;
                half dh = *(device const half*)blk;
                uchar b0 = blk[2u + j0], b1 = blk[2u + j0 + 1u];
                *reinterpret_cast<threadgroup half2*>(tg_w + rl * 32u + j0) =
                    half2(half(int(b0 & 0x0Fu) - 8), half(int(b1 & 0x0Fu) - 8)) * dh;
                *reinterpret_cast<threadgroup half2*>(tg_w + rl * 32u + 16u + j0) =
                    half2(half(int(b0 >> 4u) - 8), half(int(b1 >> 4u) - 8)) * dh;
            } else {
                *reinterpret_cast<threadgroup half2*>(tg_w + rl * 32u + j0) = half2(0.0h);
                *reinterpret_cast<threadgroup half2*>(tg_w + rl * 32u + 16u + j0) = half2(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        G4F_GEMM64_MMA_STEP();
    }
    G4F_GEMM64_STORE();
}

kernel void tv_g4_gemm64_f16(G4F_GEMM64_SIG(half)) {
    uint tid = tptg.x, n_base = tgid.x * 64u, m_base = tgid.y * 64u;
    threadgroup half tg_x[64 * 32], tg_w[64 * 32];
    G4F_GEMM64_PROLOGUE();
    uint rn = tid >> 3u, k0 = (tid & 7u) * 4u, n_blocks = (p.in_dim + 31u) >> 5u;
    bool exact_k = (p.in_dim == n_blocks * 32u);
    for (uint b = 0u; b < n_blocks; ++b) {
        uint k_base = b * 32u;
        g4f_load_x64x32_h(X, m_base, p.m_tokens, k_base, p.in_dim, exact_k, tid, tg_x);
        for (uint ro = 0u; ro < 64u; ro += 16u) {
            uint rl = ro + rn, n_row = n_base + rl;
            if (n_row < p.out_dim) {
                ulong row_off = ulong(n_row) * ulong(p.in_dim) + ulong(k_base);
                if (exact_k || k_base + k0 + 4u <= p.in_dim) {
                    *reinterpret_cast<threadgroup half4*>(tg_w + rl * 32u + k0) =
                        *reinterpret_cast<device const half4*>(W + row_off + k0);
                } else {
                    for (uint j = 0u; j < 4u; ++j) {
                        uint gk = k_base + k0 + j;
                        tg_w[rl * 32u + k0 + j] = (gk < p.in_dim) ? W[row_off + k0 + j] : half(0.0h);
                    }
                }
            } else {
                *reinterpret_cast<threadgroup half4*>(tg_w + rl * 32u + k0) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        G4F_GEMM64_MMA_STEP();
    }
    G4F_GEMM64_STORE();
}

kernel void tv_g4_gemm64_q8_0(G4F_GEMM64_SIG(uchar)) {
    uint tid = tptg.x, n_base = tgid.x * 64u, m_base = tgid.y * 64u;
    threadgroup half tg_x[64 * 32], tg_w[64 * 32];
    G4F_GEMM64_PROLOGUE();
    uint rn = tid >> 3u, k0 = (tid & 7u) * 4u;
    bool exact_k = (p.in_dim == p.blocks_per_row * 32u);
    for (uint b = 0u; b < p.blocks_per_row; ++b) {
        g4f_load_x64x32_h(X, m_base, p.m_tokens, b * 32u, p.in_dim, exact_k, tid, tg_x);
        for (uint ro = 0u; ro < 64u; ro += 16u) {
            uint rl = ro + rn, n_row = n_base + rl;
            if (n_row < p.out_dim) {
                device const uchar* blk = W + (ulong(n_row) * ulong(p.blocks_per_row) + ulong(b)) * 34ul;
                float d = float(*(device const half*)blk);
                char4 q4 = char4(*reinterpret_cast<device const packed_char4*>(blk + 2u + k0));
                *reinterpret_cast<threadgroup half4*>(tg_w + rl * 32u + k0) = half4(float4(q4) * d);
            } else {
                *reinterpret_cast<threadgroup half4*>(tg_w + rl * 32u + k0) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        G4F_GEMM64_MMA_STEP();
    }
    G4F_GEMM64_STORE();
}

kernel void tv_g4_gemm64_f32(G4F_GEMM64_SIG(float)) {
    uint tid = tptg.x, n_base = tgid.x * 64u, m_base = tgid.y * 64u;
    threadgroup half tg_x[64 * 32], tg_w[64 * 32];
    G4F_GEMM64_PROLOGUE();
    uint rn = tid >> 3u, k0 = (tid & 7u) * 4u, n_blocks = (p.in_dim + 31u) >> 5u;
    bool exact_k = (p.in_dim == n_blocks * 32u);
    for (uint b = 0u; b < n_blocks; ++b) {
        uint k_base = b * 32u;
        g4f_load_x64x32_h(X, m_base, p.m_tokens, k_base, p.in_dim, exact_k, tid, tg_x);
        for (uint ro = 0u; ro < 64u; ro += 16u) {
            uint rl = ro + rn, n_row = n_base + rl;
            if (n_row < p.out_dim) {
                ulong row_off = ulong(n_row) * ulong(p.in_dim) + ulong(k_base);
                if (exact_k || k_base + k0 + 4u <= p.in_dim) {
                    *reinterpret_cast<threadgroup half4*>(tg_w + rl * 32u + k0) =
                        half4(*reinterpret_cast<device const float4*>(W + row_off + k0));
                } else {
                    for (uint j = 0u; j < 4u; ++j) {
                        uint gk = k_base + k0 + j;
                        tg_w[rl * 32u + k0 + j] = (gk < p.in_dim) ? half(W[row_off + k0 + j]) : half(0.0h);
                    }
                }
            } else {
                *reinterpret_cast<threadgroup half4*>(tg_w + rl * 32u + k0) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        G4F_GEMM64_MMA_STEP();
    }
    G4F_GEMM64_STORE();
}

// Fused Batched FFN Gate+Up + GeGLU/SwiGLU Q4_0 (BM = 64, BN = 32, BK = 32, 8 KB SRAM).
// Grid = (ceil(out_dim / 32), ceil(m_tokens / 64), 1), TG = (128, 1, 1).
kernel void tv_g4_ffn_geglu_gemm64_q4_0(
    device const float* X [[buffer(0)]],
    device const uchar* GateW [[buffer(1)]],
    device const uchar* UpW [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant G4FastGemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tid = tptg.x;
    uint n_base = tgid.x * 32u;
    uint m_base = tgid.y * 64u;
    bool swiglu = (p.m_tokens & 0x80000000u) != 0u;
    uint m_tok = p.m_tokens & 0x7FFFFFFFu;

    threadgroup half tg_x[64 * 32];
    threadgroup half tg_wg[32 * 32];
    threadgroup half tg_wu[32 * 32];

#ifdef TV_USE_METAL4_NAX
    constexpr auto desc = matmul2d_descriptor(
        64, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tX  = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_x,  dextents<int, 2>(32, 64));
    auto tWg = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_wg, dextents<int, 2>(32, 32));
    auto tWu = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_wu, dextents<int, 2>(32, 32));
    auto gT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tWg), float>();
    auto uT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tWu), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < gT.get_capacity(); ++i) {
        if (gT.is_valid_element(i)) { gT[i] = 0.0f; uT[i] = 0.0f; }
    }
#else
    uint m0 = (sg >> 1u) * 32u;
    uint n0 = (sg & 1u) * 16u;
    threadgroup float tg_ep[4 * 128];
    simdgroup_float8x8 g_acc[4][2], u_acc[4][2];
    for (uint mi = 0u; mi < 4u; ++mi) {
        g_acc[mi][0] = simdgroup_float8x8(0.0f); g_acc[mi][1] = simdgroup_float8x8(0.0f);
        u_acc[mi][0] = simdgroup_float8x8(0.0f); u_acc[mi][1] = simdgroup_float8x8(0.0f);
    }
#endif

    uint rn = tid >> 3u, j0 = (tid & 7u) * 2u;
    bool exact_k = (p.in_dim == p.blocks_per_row * 32u);

    for (uint b = 0u; b < p.blocks_per_row; ++b) {
        g4f_load_x64x32_h(X, m_base, m_tok, b * 32u, p.in_dim, exact_k, tid, tg_x);
        for (uint ro = 0u; ro < 32u; ro += 16u) {
            uint rl = ro + rn, n_row = n_base + rl;
            if (n_row < p.out_dim) {
                ulong bo = (ulong(n_row) * ulong(p.blocks_per_row) + ulong(b)) * 18ul;
                device const uchar* gb = GateW + bo;
                half gd = *(device const half*)gb;
                uchar gb0 = gb[2u + j0], gb1 = gb[2u + j0 + 1u];
                *reinterpret_cast<threadgroup half2*>(tg_wg + rl * 32u + j0) =
                    half2(half(int(gb0 & 0x0Fu) - 8), half(int(gb1 & 0x0Fu) - 8)) * gd;
                *reinterpret_cast<threadgroup half2*>(tg_wg + rl * 32u + 16u + j0) =
                    half2(half(int(gb0 >> 4u) - 8), half(int(gb1 >> 4u) - 8)) * gd;

                device const uchar* ub = UpW + bo;
                half ud = *(device const half*)ub;
                uchar ub0 = ub[2u + j0], ub1 = ub[2u + j0 + 1u];
                *reinterpret_cast<threadgroup half2*>(tg_wu + rl * 32u + j0) =
                    half2(half(int(ub0 & 0x0Fu) - 8), half(int(ub1 & 0x0Fu) - 8)) * ud;
                *reinterpret_cast<threadgroup half2*>(tg_wu + rl * 32u + 16u + j0) =
                    half2(half(int(ub0 >> 4u) - 8), half(int(ub1 >> 4u) - 8)) * ud;
            } else {
                *reinterpret_cast<threadgroup half2*>(tg_wg + rl * 32u + j0) = half2(0.0h);
                *reinterpret_cast<threadgroup half2*>(tg_wg + rl * 32u + 16u + j0) = half2(0.0h);
                *reinterpret_cast<threadgroup half2*>(tg_wu + rl * 32u + j0) = half2(0.0h);
                *reinterpret_cast<threadgroup half2*>(tg_wu + rl * 32u + 16u + j0) = half2(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef TV_USE_METAL4_NAX
        op.run(tX, tWg, gT);
        op.run(tX, tWu, uT);
#else
        for (uint k_sub = 0u; k_sub < 32u; k_sub += 8u) {
            simdgroup_half8x8 a[4], bg0, bg1, bu0, bu1;
            simdgroup_load(a[0], &tg_x[(m0 + 0u)  * 32u + k_sub], 32ul);
            simdgroup_load(a[1], &tg_x[(m0 + 8u)  * 32u + k_sub], 32ul);
            simdgroup_load(a[2], &tg_x[(m0 + 16u) * 32u + k_sub], 32ul);
            simdgroup_load(a[3], &tg_x[(m0 + 24u) * 32u + k_sub], 32ul);
            simdgroup_load(bg0, &tg_wg[(n0 + 0u) * 32u + k_sub], 32ul, ulong2(0ul), true);
            simdgroup_load(bg1, &tg_wg[(n0 + 8u) * 32u + k_sub], 32ul, ulong2(0ul), true);
            simdgroup_load(bu0, &tg_wu[(n0 + 0u) * 32u + k_sub], 32ul, ulong2(0ul), true);
            simdgroup_load(bu1, &tg_wu[(n0 + 8u) * 32u + k_sub], 32ul, ulong2(0ul), true);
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

#ifdef TV_USE_METAL4_NAX
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < gT.get_capacity(); ++i) {
        if (gT.is_valid_element(i)) {
            auto idx = gT.get_multidimensional_index(i);
            uint n = n_base + uint(idx[0]);
            uint m = m_base + uint(idx[1]);
            if (m < m_tok && n < p.out_dim) {
                Out[ulong(m) * ulong(p.out_dim) + ulong(n)] = g4f_ffn_act(gT[i], swiglu) * uT[i];
            }
        }
    }
#else
    threadgroup float* ep_g = &tg_ep[sg * 128u];
    threadgroup float* ep_u = ep_g + 64u;
    for (uint mi = 0u; mi < 4u; ++mi) {
        for (uint nj = 0u; nj < 2u; ++nj) {
            simdgroup_store(g_acc[mi][nj], ep_g, 8ul);
            simdgroup_store(u_acc[mi][nj], ep_u, 8ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 64u; idx += 32u) {
                uint m = m_base + m0 + mi * 8u + (idx >> 3u);
                uint n = n_base + n0 + nj * 8u + (idx & 7u);
                if (m < m_tok && n < p.out_dim) {
                    Out[ulong(m) * ulong(p.out_dim) + ulong(n)] = g4f_ffn_act(ep_g[idx], swiglu) * ep_u[idx];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#endif
}
"#;
