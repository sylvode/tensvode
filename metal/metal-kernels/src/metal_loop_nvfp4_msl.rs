//! Pure Metal 2.4/3.0 compute kernels for looped NVFP4/MXFP8/mHC/SWA inference:
//! - `tv_loop_gemv_nvfp4`: 4-lane/block pure-register SIMD GEMV for FP4 E2M1 + per-16-element scale
//! - `tv_loop_gemv_mxfp8`: SIMD GEMV for OCP MXFP8 (E4M3 elements + E8M0 power-of-2 per-32 scale)
//! - `tv_loop_mhc_2stream_sinkhorn`: Fused 2-stream mHC 20-iter Sinkhorn-Knopp + dual-stream mix
//! - `tv_loop_swa_ring_attn`: Circular sliding-window ring-buffer attention with QK L2 clip
//!   and gamma-free Value RMSNorm (O(1) memory at arbitrary context length)
//!
//! Compatible with both Apple M2 Max (Apple8) and Apple M5 Max GPUs (no `bfloat`, no Apple9-only
//! instructions). When compiled without macOS/iOS `feature = "metal"`, all GPU entry points
//! deterministically return `CoreError::Unsupported`.
#![allow(dead_code)]

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
use tensvode_core_error::{CoreError, CoreResult};

/// FP4 E2M1 magnitude lookup table for 3-bit unsigned codes `0..=7`.
pub const NVFP4_E2M1_MAG_LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
/// Number of FP4 E2M1 weights sharing one block scale.
pub const NVFP4_BLOCK_ELEMS: usize = 16;
/// Packed byte size of one 16-element NVFP4 nibble block (2 nibbles/byte).
pub const NVFP4_BLOCK_BYTES: usize = 8;
/// Number of MXFP8 E4M3 weights sharing one E8M0 power-of-2 block exponent.
pub const MXFP8_BLOCK_ELEMS: usize = 32;

/// Configuration for circular sliding-window attention (`tv_loop_swa_ring_attn`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwaRingAttnConfig {
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub window_size: usize,
    pub total_seen: usize,
    pub attn_scale: f32,
    pub qk_clip_norm: f32,
    pub value_norm_no_gamma: bool,
    pub norm_eps: f32,
}

/// Decodes a 4-bit FP4 E2M1 nibble (`bit 3 = sign`, `bits 2..0 = magnitude index`) to `f32`.
#[must_use]
pub fn decode_nvfp4_e2m1(nibble: u8) -> f32 {
    let mag = NVFP4_E2M1_MAG_LUT[(nibble & 0x07) as usize];
    if (nibble & 0x08) != 0 { -mag } else { mag }
}

/// Decodes an OCP FP8 E4M3 byte to `f32` (`bias = 7`, subnormal for `e == 0`, `0.0` for NaN `0x7F`/`0xFF`).
#[must_use]
pub fn decode_fp8_e4m3(byte: u8) -> f32 {
    let sign = if (byte & 0x80) != 0 {
        -1.0_f32
    } else {
        1.0_f32
    };
    let exp = (byte >> 3) & 0x0F;
    let mant = byte & 0x07;
    if exp == 0 {
        return sign * f32::from(mant) * (1.0_f32 / 512.0_f32);
    }
    if exp == 15 && mant == 7 {
        return 0.0_f32;
    }
    let bits =
        (u32::from(byte & 0x80) << 24) | ((u32::from(exp) + 120) << 23) | (u32::from(mant) << 20);
    f32::from_bits(bits)
}

/// Decodes an OCP E8M0 unsigned 8-bit shared block exponent (`2^(e - 127)`) to `f32`.
#[must_use]
pub fn decode_e8m0_scale(e8m0: u8) -> f32 {
    if e8m0 == 255 {
        return 0.0_f32;
    }
    if e8m0 == 0 {
        return f32::from_bits(0x0040_0000);
    }
    f32::from_bits(u32::from(e8m0) << 23)
}

/// Pure Metal 2.4/3.0 MSL source for NVFP4 GEMV, MXFP8 GEMV, 2-stream mHC Sinkhorn, and SWA Ring Attention.
pub const MSL_LOOP_NVFP4_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

constant float NVFP4_LUT[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };

struct Nvfp4GemvParams { uint in_dim; uint out_dim; uint blocks_per_row; float tensor_scale; };
struct Mxfp8GemvParams { uint in_dim; uint out_dim; uint blocks_per_row; uint _pad0; };
struct MhcSinkhornParams { uint dim; uint sinkhorn_iters; float post_mix0; float post_mix1; };
struct SwaRingAttnParams {
    uint num_q_heads; uint num_kv_heads; uint head_dim; uint window_size;
    uint total_seen; float attn_scale; float qk_clip_norm; uint value_norm_no_gamma;
    float norm_eps; uint _pad0; uint _pad1; uint _pad2;
};

static inline float decode_e2m1(uchar nib) {
    float mag = NVFP4_LUT[nib & 0x07u];
    return ((nib & 0x08u) != 0u) ? -mag : mag;
}

static inline float decode_e4m3(uchar b) {
    uint exp = uint((b >> 3u) & 0x0Fu);
    uint mant = uint(b & 0x07u);
    if (exp == 0u) {
        float val = float(mant) * (1.0f / 512.0f);
        return ((b & 0x80u) != 0u) ? -val : val;
    }
    if (exp == 15u && mant == 7u) { return 0.0f; }
    return as_type<float>((uint(b & 0x80u) << 24u) | ((exp + 120u) << 23u) | (mant << 20u));
}

static inline float decode_e8m0(uchar e) {
    if (e == 255u) { return 0.0f; }
    if (e == 0u) { return as_type<float>(0x00400000u); }
    return as_type<float>(uint(e) << 23u);
}

// 4-Lane/Block pure-register SIMD GEMV for native FP4 E2M1 with 16-element per-block scales.
kernel void tv_loop_gemv_nvfp4(
    device const float* X [[buffer(0)]],
    device const uchar* WPacked [[buffer(1)]],
    device const float* Scales [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant Nvfp4GemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.out_dim) { return; }
    uint sub_lane = lane & 3u;
    uint blk_group = lane >> 2u;
    uint blocks = p.blocks_per_row;
    ulong row_q_off = ulong(row) * ulong(blocks) * 8ul;
    ulong row_s_off = ulong(row) * ulong(blocks);
    float acc = 0.0f;
    for (uint b = blk_group; b < blocks; b += 8u) {
        float scale = Scales[row_s_off + ulong(b)];
        device const uchar* q_ptr = WPacked + row_q_off + ulong(b) * 8ul + ulong(sub_lane) * 2ul;
        uchar b0 = q_ptr[0];
        uchar b1 = q_ptr[1];
        uint k0 = b * 16u + sub_lane * 4u;
        float sub = 0.0f;
        if (k0 + 4u <= p.in_dim) {
            float4 xv = float4(X[k0], X[k0 + 1u], X[k0 + 2u], X[k0 + 3u]);
            float4 wv = float4(decode_e2m1(b0 & 0x0Fu), decode_e2m1(b0 >> 4u),
                               decode_e2m1(b1 & 0x0Fu), decode_e2m1(b1 >> 4u));
            sub = dot(wv, xv);
        } else {
            uchar nibs[4] = { uchar(b0 & 0x0Fu), uchar(b0 >> 4u), uchar(b1 & 0x0Fu), uchar(b1 >> 4u) };
            for (uint j = 0u; j < 4u; ++j) {
                if (k0 + j < p.in_dim) { sub = fma(decode_e2m1(nibs[j]), X[k0 + j], sub); }
            }
        }
        acc = fma(scale, sub, acc);
    }
    float sum = simd_sum(acc);
    if (lane == 0u) { Out[row] = sum * p.tensor_scale; }
}

// Native OCP MXFP8 (E4M3 elements + E8M0 power-of-2 scale per 32 elements) SIMD GEMV.
kernel void tv_loop_gemv_mxfp8(
    device const float* X [[buffer(0)]],
    device const uchar* WE4M3 [[buffer(1)]],
    device const uchar* ScalesE8M0 [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant Mxfp8GemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.out_dim) { return; }
    uint blocks = p.blocks_per_row;
    ulong row_q_off = ulong(row) * ulong(p.in_dim);
    ulong row_s_off = ulong(row) * ulong(blocks);
    float acc = 0.0f;
    for (uint b = 0u; b < blocks; ++b) {
        uint k = b * 32u + lane;
        if (k < p.in_dim) {
            float scale = decode_e8m0(ScalesE8M0[row_s_off + ulong(b)]);
            acc = fma(decode_e4m3(WE4M3[row_q_off + ulong(k)]) * scale, X[k], acc);
        }
    }
    float sum = simd_sum(acc);
    if (lane == 0u) { Out[row] = sum; }
}

// Fused 2-Stream mHC 20-iteration Sinkhorn-Knopp doubly stochastic matrix + dual-stream mix.
kernel void tv_loop_mhc_2stream_sinkhorn(
    device const float* Stream0 [[buffer(0)]],
    device const float* Stream1 [[buffer(1)]],
    device const float* SublayerOut [[buffer(2)]],
    device const float* Logits4 [[buffer(3)]],
    device float* Out0 [[buffer(4)]],
    device float* Out1 [[buffer(5)]],
    device float* OutH [[buffer(6)]],
    constant MhcSinkhornParams& p [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.dim) { return; }
    float l00 = Logits4[0], l01 = Logits4[1], l10 = Logits4[2], l11 = Logits4[3];
    float m_max = max(max(l00, l01), max(l10, l11));
    float a00 = exp(l00 - m_max), a01 = exp(l01 - m_max);
    float a10 = exp(l10 - m_max), a11 = exp(l11 - m_max);
    for (uint it = 0u; it < p.sinkhorn_iters; ++it) {
        float r0 = max(a00 + a01, 1e-12f), r1 = max(a10 + a11, 1e-12f);
        a00 /= r0; a01 /= r0; a10 /= r1; a11 /= r1;
        float c0 = max(a00 + a10, 1e-12f), c1 = max(a01 + a11, 1e-12f);
        a00 /= c0; a10 /= c0; a01 /= c1; a11 /= c1;
    }
    if (gid == 0u) { OutH[0] = a00; OutH[1] = a01; OutH[2] = a10; OutH[3] = a11; }
    float s0 = Stream0[gid], s1 = Stream1[gid], f = SublayerOut[gid];
    Out0[gid] = fma(a00, s0, fma(a01, s1, p.post_mix0 * f));
    Out1[gid] = fma(a10, s0, fma(a11, s1, p.post_mix1 * f));
}

// Circular sliding-window ring-buffer attention with QK L2 clipping and gamma-free Value RMSNorm.
kernel void tv_loop_swa_ring_attn(
    device const float* Q [[buffer(0)]],
    device const float* KRing [[buffer(1)]],
    device const float* VRing [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant SwaRingAttnParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]])
{
    uint qh = tgid;
    if (qh >= p.num_q_heads) { return; }
    uint gqa_ratio = max(1u, p.num_q_heads / max(1u, p.num_kv_heads));
    uint kvh = qh / gqa_ratio;
    uint hd = p.head_dim;
    device const float* q_ptr = Q + ulong(qh) * ulong(hd);

    float q_reg[8]; float acc_reg[8]; float q_sq = 0.0f;
    for (uint c = 0u; c < 8u; ++c) {
        uint d = c * 32u + lane;
        float qv = (d < hd) ? q_ptr[d] : 0.0f;
        q_reg[c] = qv; acc_reg[c] = 0.0f; q_sq = fma(qv, qv, q_sq);
    }
    float q_norm = sqrt(simd_sum(q_sq));
    float q_clip = (p.qk_clip_norm > 0.0f && q_norm > p.qk_clip_norm) ? (p.qk_clip_norm / q_norm) : 1.0f;
    for (uint c = 0u; c < 8u; ++c) { q_reg[c] *= q_clip; }

    uint valid_len = min(p.total_seen, p.window_size);
    uint logical_start = (p.total_seen > p.window_size) ? (p.total_seen - p.window_size) : 0u;
    ulong kv_head_stride = ulong(p.window_size) * ulong(hd);
    device const float* k_base = KRing + ulong(kvh) * kv_head_stride;
    device const float* v_base = VRing + ulong(kvh) * kv_head_stride;

    float m_prev = -INFINITY, l_prev = 0.0f;
    float inv_hd = 1.0f / float(max(1u, hd));
    for (uint step = 0u; step < valid_len; ++step) {
        uint slot = (logical_start + step) % p.window_size;
        device const float* k_ptr = k_base + ulong(slot) * ulong(hd);
        device const float* v_ptr = v_base + ulong(slot) * ulong(hd);
        float dot_acc = 0.0f, k_sq = 0.0f, v_sq = 0.0f;
        for (uint c = 0u; c < 8u; ++c) {
            uint d = c * 32u + lane;
            if (d < hd) {
                float kv = k_ptr[d], vv = v_ptr[d];
                dot_acc = fma(q_reg[c], kv, dot_acc);
                k_sq = fma(kv, kv, k_sq);
                v_sq = fma(vv, vv, v_sq);
            }
        }
        float k_norm = sqrt(simd_sum(k_sq));
        float k_clip = (p.qk_clip_norm > 0.0f && k_norm > p.qk_clip_norm) ? (p.qk_clip_norm / k_norm) : 1.0f;
        float score = simd_sum(dot_acc) * k_clip * p.attn_scale;
        float v_scale = (p.value_norm_no_gamma != 0u) ? rsqrt(simd_sum(v_sq) * inv_hd + p.norm_eps) : 1.0f;
        float m_new = max(m_prev, score);
        float alpha = (step == 0u) ? 0.0f : exp(m_prev - m_new);
        float beta = exp(score - m_new);
        l_prev = l_prev * alpha + beta;
        for (uint c = 0u; c < 8u; ++c) {
            uint d = c * 32u + lane;
            if (d < hd) { acc_reg[c] = fma(beta * v_scale, v_ptr[d], acc_reg[c] * alpha); }
        }
        m_prev = m_new;
    }
    float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    device float* out_ptr = Out + ulong(qh) * ulong(hd);
    for (uint c = 0u; c < 8u; ++c) {
        uint d = c * 32u + lane;
        if (d < hd) { out_ptr[d] = acc_reg[c] * inv_l; }
    }
}
"#;

/// FP64 CPU reference for `tv_loop_gemv_nvfp4`.
#[must_use]
pub fn cpu_ref_gemv_nvfp4_f64(
    x: &[f32],
    w_packed: &[u8],
    scales: &[f32],
    tensor_scale: f32,
    in_dim: usize,
    out_dim: usize,
) -> Vec<f64> {
    let blocks = in_dim.div_ceil(NVFP4_BLOCK_ELEMS);
    let mut out = vec![0.0_f64; out_dim];
    for (row, out_val) in out.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        for b in 0..blocks {
            let scale = f64::from(scales[row * blocks + b]);
            let q_base = (row * blocks + b) * NVFP4_BLOCK_BYTES;
            let mut sub = 0.0_f64;
            for j in 0..NVFP4_BLOCK_BYTES {
                let byte = w_packed[q_base + j];
                let k_lo = b * NVFP4_BLOCK_ELEMS + j * 2;
                if k_lo < in_dim {
                    sub += f64::from(decode_nvfp4_e2m1(byte & 0x0F)) * f64::from(x[k_lo]);
                }
                if k_lo + 1 < in_dim {
                    sub += f64::from(decode_nvfp4_e2m1(byte >> 4)) * f64::from(x[k_lo + 1]);
                }
            }
            acc += scale * sub;
        }
        *out_val = acc * f64::from(tensor_scale);
    }
    out
}

/// FP64 CPU reference for `tv_loop_gemv_mxfp8`.
#[must_use]
pub fn cpu_ref_gemv_mxfp8_f64(
    x: &[f32],
    w_e4m3: &[u8],
    scales_e8m0: &[u8],
    in_dim: usize,
    out_dim: usize,
) -> Vec<f64> {
    let blocks = in_dim.div_ceil(MXFP8_BLOCK_ELEMS);
    let mut out = vec![0.0_f64; out_dim];
    for (row, out_val) in out.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        for b in 0..blocks {
            let scale = f64::from(decode_e8m0_scale(scales_e8m0[row * blocks + b]));
            let k_start = b * MXFP8_BLOCK_ELEMS;
            for k in k_start..(k_start + MXFP8_BLOCK_ELEMS).min(in_dim) {
                acc += (f64::from(decode_fp8_e4m3(w_e4m3[row * in_dim + k])) * scale)
                    * f64::from(x[k]);
            }
        }
        *out_val = acc;
    }
    out
}

/// FP64 CPU reference for `tv_loop_mhc_2stream_sinkhorn`.
#[must_use]
pub fn cpu_ref_mhc_2stream_sinkhorn_f64(
    stream0: &[f32],
    stream1: &[f32],
    sublayer_out: &[f32],
    logits4: [f32; 4],
    post_mix: [f32; 2],
    iters: u32,
) -> (Vec<f64>, Vec<f64>, [f64; 4]) {
    let l = logits4.map(f64::from);
    let m = l[0].max(l[1]).max(l[2].max(l[3]));
    let (mut a00, mut a01, mut a10, mut a11) = (
        (l[0] - m).exp(),
        (l[1] - m).exp(),
        (l[2] - m).exp(),
        (l[3] - m).exp(),
    );
    for _ in 0..iters {
        let (r0, r1) = ((a00 + a01).max(1e-12), (a10 + a11).max(1e-12));
        a00 /= r0;
        a01 /= r0;
        a10 /= r1;
        a11 /= r1;
        let (c0, c1) = ((a00 + a10).max(1e-12), (a01 + a11).max(1e-12));
        a00 /= c0;
        a10 /= c0;
        a01 /= c1;
        a11 /= c1;
    }
    let dim = stream0.len();
    let (mut o0, mut o1) = (vec![0.0_f64; dim], vec![0.0_f64; dim]);
    for i in 0..dim {
        let (s0, s1, f) = (
            f64::from(stream0[i]),
            f64::from(stream1[i]),
            f64::from(sublayer_out[i]),
        );
        o0[i] = a00 * s0 + a01 * s1 + f64::from(post_mix[0]) * f;
        o1[i] = a10 * s0 + a11 * s1 + f64::from(post_mix[1]) * f;
    }
    (o0, o1, [a00, a01, a10, a11])
}

/// FP64 CPU reference for `tv_loop_swa_ring_attn`.
#[must_use]
pub fn cpu_ref_swa_ring_attn_f64(
    q: &[f32],
    k_ring: &[f32],
    v_ring: &[f32],
    cfg: SwaRingAttnConfig,
) -> Vec<f64> {
    let gqa_ratio = (cfg.num_q_heads / cfg.num_kv_heads.max(1)).max(1);
    let valid_len = cfg.total_seen.min(cfg.window_size);
    let logical_start = cfg.total_seen.saturating_sub(cfg.window_size);
    let hd = cfg.head_dim;
    let mut out = vec![0.0_f64; cfg.num_q_heads * hd];
    for qh in 0..cfg.num_q_heads {
        let kvh = qh / gqa_ratio;
        let q_s = &q[qh * hd..(qh + 1) * hd];
        let q_n = q_s
            .iter()
            .map(|&v| f64::from(v).powi(2))
            .sum::<f64>()
            .sqrt();
        let q_c = if cfg.qk_clip_norm > 0.0 && q_n > f64::from(cfg.qk_clip_norm) {
            f64::from(cfg.qk_clip_norm) / q_n
        } else {
            1.0
        };
        let mut scores = Vec::with_capacity(valid_len);
        let mut max_s = f64::NEG_INFINITY;
        for step in 0..valid_len {
            let slot = (logical_start + step) % cfg.window_size;
            let k_s = &k_ring
                [(kvh * cfg.window_size + slot) * hd..(kvh * cfg.window_size + slot + 1) * hd];
            let k_n = k_s
                .iter()
                .map(|&v| f64::from(v).powi(2))
                .sum::<f64>()
                .sqrt();
            let k_c = if cfg.qk_clip_norm > 0.0 && k_n > f64::from(cfg.qk_clip_norm) {
                f64::from(cfg.qk_clip_norm) / k_n
            } else {
                1.0
            };
            let dot: f64 = q_s
                .iter()
                .zip(k_s)
                .map(|(&a, &b)| (f64::from(a) * q_c) * (f64::from(b) * k_c))
                .sum();
            let s = dot * f64::from(cfg.attn_scale);
            if s > max_s {
                max_s = s;
            }
            scores.push((slot, s));
        }
        let mut sum_e = 0.0_f64;
        let weights: Vec<(usize, f64)> = scores
            .into_iter()
            .map(|(sl, s)| {
                let w = (s - max_s).exp();
                sum_e += w;
                (sl, w)
            })
            .collect();
        let inv_l = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
        for (slot, w) in weights {
            let v_s = &v_ring
                [(kvh * cfg.window_size + slot) * hd..(kvh * cfg.window_size + slot + 1) * hd];
            let vs = if cfg.value_norm_no_gamma {
                let msq =
                    v_s.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / (hd.max(1) as f64);
                1.0 / (msq + f64::from(cfg.norm_eps)).sqrt()
            } else {
                1.0
            };
            let p = w * inv_l * vs;
            for d in 0..hd {
                out[qh * hd + d] += p * f64::from(v_s[d]);
            }
        }
    }
    out
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
mod imp {
    use core::ffi::c_void;
    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, ProtocolObject};
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLComputePipelineState,
        MTLCreateSystemDefaultDevice, MTLDevice,
    };
    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_core_types::DeviceId;

    use super::{
        MSL_LOOP_NVFP4_SOURCE, MXFP8_BLOCK_ELEMS, NVFP4_BLOCK_BYTES, NVFP4_BLOCK_ELEMS,
        SwaRingAttnConfig,
    };
    use crate::metal_gpu_exec::imp::{
        MtlSize, alloc_shared_buffer, check_command_buffer_status, compile_library,
        create_shared_f32_buffer, create_shared_u8_buffer, pipeline_from_library,
        read_shared_output_buffer,
    };

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Nvfp4GemvParams {
        in_dim: u32,
        out_dim: u32,
        blocks_per_row: u32,
        tensor_scale: f32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Mxfp8GemvParams {
        in_dim: u32,
        out_dim: u32,
        blocks_per_row: u32,
        _pad0: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MhcSinkhornParams {
        dim: u32,
        sinkhorn_iters: u32,
        post_mix0: f32,
        post_mix1: f32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SwaRingAttnParams {
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        window_size: u32,
        total_seen: u32,
        attn_scale: f32,
        qk_clip_norm: f32,
        value_norm_no_gamma: u32,
        norm_eps: f32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    /// Native Apple Silicon Metal executor for NVFP4, MXFP8, 2-stream mHC Sinkhorn, and SWA Ring Attention.
    pub struct MetalLoopKernelExecutor {
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        nvfp4_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        mxfp8_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        mhc_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        swa_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    }

    impl MetalLoopKernelExecutor {
        pub fn new() -> CoreResult<Self> {
            let device = MTLCreateSystemDefaultDevice().ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLCreateSystemDefaultDevice returned nil",
            })?;
            let queue = device.newCommandQueue().ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLDevice::newCommandQueue returned nil",
            })?;
            let lib = compile_library(&device, MSL_LOOP_NVFP4_SOURCE)?;
            Ok(Self {
                nvfp4_pso: pipeline_from_library(&device, &lib, "tv_loop_gemv_nvfp4")?,
                mxfp8_pso: pipeline_from_library(&device, &lib, "tv_loop_gemv_mxfp8")?,
                mhc_pso: pipeline_from_library(&device, &lib, "tv_loop_mhc_2stream_sinkhorn")?,
                swa_pso: pipeline_from_library(&device, &lib, "tv_loop_swa_ring_attn")?,
                device,
                queue,
            })
        }

        fn dispatch<P: Copy>(
            &self,
            pso: &ProtocolObject<dyn MTLComputePipelineState>,
            buffers: &[&ProtocolObject<dyn MTLBuffer>],
            params: &P,
            tg: MtlSize,
            tptg: MtlSize,
        ) -> CoreResult<()> {
            let cmd = self.queue.commandBuffer().ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "commandBuffer returned nil",
            })?;
            // SAFETY: `cmd` is a valid MTLCommandBuffer; returns autoreleased encoder or nil.
            let enc: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd, computeCommandEncoder] };
            let enc = enc.ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "computeCommandEncoder returned nil",
            })?;
            let p_ptr = core::ptr::from_ref(params).cast::<c_void>();
            // SAFETY: `enc` is an active compute encoder and all buffers live past completion.
            unsafe {
                let _: () = msg_send![&*enc, setComputePipelineState: pso];
                for (idx, buf) in buffers.iter().enumerate() {
                    let _: () = msg_send![&*enc, setBuffer: *buf, offset: 0_usize, atIndex: idx];
                }
                let _: () = msg_send![&*enc, setBytes: p_ptr, length: core::mem::size_of::<P>(), atIndex: buffers.len()];
                let _: () = msg_send![&*enc, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
                let _: () = msg_send![&*enc, endEncoding];
            }
            cmd.commit();
            cmd.waitUntilCompleted();
            check_command_buffer_status(&cmd)
        }

        pub fn gemv_nvfp4(
            &self,
            x: &[f32],
            w_packed: &[u8],
            scales: &[f32],
            tensor_scale: f32,
            in_dim: usize,
            out_dim: usize,
        ) -> CoreResult<Vec<f32>> {
            let blocks = in_dim.div_ceil(NVFP4_BLOCK_ELEMS);
            if in_dim == 0
                || out_dim == 0
                || x.len() != in_dim
                || w_packed.len() != out_dim * blocks * NVFP4_BLOCK_BYTES
                || scales.len() != out_dim * blocks
            {
                return Err(CoreError::InvalidLayout(
                    "tv_loop_gemv_nvfp4 layout mismatch",
                ));
            }
            let buf_x = create_shared_f32_buffer(&self.device, x)?;
            let buf_w = create_shared_u8_buffer(&self.device, w_packed)?;
            let buf_s = create_shared_f32_buffer(&self.device, scales)?;
            let buf_out = alloc_shared_buffer(&self.device, out_dim * 4)?;
            let params = Nvfp4GemvParams {
                in_dim: u32::try_from(in_dim)
                    .map_err(|_| CoreError::InvalidLayout("in_dim > u32"))?,
                out_dim: u32::try_from(out_dim)
                    .map_err(|_| CoreError::InvalidLayout("out_dim > u32"))?,
                blocks_per_row: u32::try_from(blocks)
                    .map_err(|_| CoreError::InvalidLayout("blocks > u32"))?,
                tensor_scale,
            };
            self.dispatch(
                &self.nvfp4_pso,
                &[&*buf_x, &*buf_w, &*buf_s, &*buf_out],
                &params,
                MtlSize {
                    width: out_dim.div_ceil(4),
                    height: 1,
                    depth: 1,
                },
                MtlSize {
                    width: 32,
                    height: 4,
                    depth: 1,
                },
            )?;
            read_shared_output_buffer(&buf_out, out_dim)
        }

        pub fn gemv_mxfp8(
            &self,
            x: &[f32],
            w_e4m3: &[u8],
            scales_e8m0: &[u8],
            in_dim: usize,
            out_dim: usize,
        ) -> CoreResult<Vec<f32>> {
            let blocks = in_dim.div_ceil(MXFP8_BLOCK_ELEMS);
            if in_dim == 0
                || out_dim == 0
                || x.len() != in_dim
                || w_e4m3.len() != out_dim * in_dim
                || scales_e8m0.len() != out_dim * blocks
            {
                return Err(CoreError::InvalidLayout(
                    "tv_loop_gemv_mxfp8 layout mismatch",
                ));
            }
            let buf_x = create_shared_f32_buffer(&self.device, x)?;
            let buf_w = create_shared_u8_buffer(&self.device, w_e4m3)?;
            let buf_s = create_shared_u8_buffer(&self.device, scales_e8m0)?;
            let buf_out = alloc_shared_buffer(&self.device, out_dim * 4)?;
            let params = Mxfp8GemvParams {
                in_dim: u32::try_from(in_dim)
                    .map_err(|_| CoreError::InvalidLayout("in_dim > u32"))?,
                out_dim: u32::try_from(out_dim)
                    .map_err(|_| CoreError::InvalidLayout("out_dim > u32"))?,
                blocks_per_row: u32::try_from(blocks)
                    .map_err(|_| CoreError::InvalidLayout("blocks > u32"))?,
                _pad0: 0,
            };
            self.dispatch(
                &self.mxfp8_pso,
                &[&*buf_x, &*buf_w, &*buf_s, &*buf_out],
                &params,
                MtlSize {
                    width: out_dim.div_ceil(4),
                    height: 1,
                    depth: 1,
                },
                MtlSize {
                    width: 32,
                    height: 4,
                    depth: 1,
                },
            )?;
            read_shared_output_buffer(&buf_out, out_dim)
        }

        pub fn mhc_2stream_sinkhorn(
            &self,
            stream0: &[f32],
            stream1: &[f32],
            sublayer_out: &[f32],
            logits4: [f32; 4],
            post_mix: [f32; 2],
            sinkhorn_iters: u32,
        ) -> CoreResult<(Vec<f32>, Vec<f32>, [f32; 4])> {
            let dim = stream0.len();
            if dim == 0 || stream1.len() != dim || sublayer_out.len() != dim {
                return Err(CoreError::InvalidLayout(
                    "tv_loop_mhc_2stream_sinkhorn dim mismatch",
                ));
            }
            let buf_s0 = create_shared_f32_buffer(&self.device, stream0)?;
            let buf_s1 = create_shared_f32_buffer(&self.device, stream1)?;
            let buf_sub = create_shared_f32_buffer(&self.device, sublayer_out)?;
            let buf_log = create_shared_f32_buffer(&self.device, &logits4)?;
            let buf_o0 = alloc_shared_buffer(&self.device, dim * 4)?;
            let buf_o1 = alloc_shared_buffer(&self.device, dim * 4)?;
            let buf_h = alloc_shared_buffer(&self.device, 16)?;
            let params = MhcSinkhornParams {
                dim: u32::try_from(dim).map_err(|_| CoreError::InvalidLayout("dim > u32"))?,
                sinkhorn_iters,
                post_mix0: post_mix[0],
                post_mix1: post_mix[1],
            };
            let tptg_w = 64_usize.min(dim);
            self.dispatch(
                &self.mhc_pso,
                &[
                    &*buf_s0, &*buf_s1, &*buf_sub, &*buf_log, &*buf_o0, &*buf_o1, &*buf_h,
                ],
                &params,
                MtlSize {
                    width: dim.div_ceil(tptg_w),
                    height: 1,
                    depth: 1,
                },
                MtlSize {
                    width: tptg_w,
                    height: 1,
                    depth: 1,
                },
            )?;
            let out0 = read_shared_output_buffer(&buf_o0, dim)?;
            let out1 = read_shared_output_buffer(&buf_o1, dim)?;
            let hv = read_shared_output_buffer(&buf_h, 4)?;
            Ok((out0, out1, [hv[0], hv[1], hv[2], hv[3]]))
        }

        pub fn swa_ring_attn(
            &self,
            q: &[f32],
            k_ring: &[f32],
            v_ring: &[f32],
            cfg: SwaRingAttnConfig,
        ) -> CoreResult<Vec<f32>> {
            let expected_q = cfg.num_q_heads * cfg.head_dim;
            let expected_kv = cfg.num_kv_heads * cfg.window_size * cfg.head_dim;
            if cfg.num_q_heads == 0
                || cfg.num_kv_heads == 0
                || cfg.head_dim == 0
                || cfg.head_dim > 256
                || cfg.window_size == 0
                || q.len() != expected_q
                || k_ring.len() != expected_kv
                || v_ring.len() != expected_kv
            {
                return Err(CoreError::InvalidLayout(
                    "tv_loop_swa_ring_attn invalid layout",
                ));
            }
            let buf_q = create_shared_f32_buffer(&self.device, q)?;
            let buf_k = create_shared_f32_buffer(&self.device, k_ring)?;
            let buf_v = create_shared_f32_buffer(&self.device, v_ring)?;
            let buf_out = alloc_shared_buffer(&self.device, expected_q * 4)?;
            let params = SwaRingAttnParams {
                num_q_heads: u32::try_from(cfg.num_q_heads)
                    .map_err(|_| CoreError::InvalidLayout("q_heads > u32"))?,
                num_kv_heads: u32::try_from(cfg.num_kv_heads)
                    .map_err(|_| CoreError::InvalidLayout("kv_heads > u32"))?,
                head_dim: u32::try_from(cfg.head_dim)
                    .map_err(|_| CoreError::InvalidLayout("head_dim > u32"))?,
                window_size: u32::try_from(cfg.window_size)
                    .map_err(|_| CoreError::InvalidLayout("window > u32"))?,
                total_seen: u32::try_from(cfg.total_seen)
                    .map_err(|_| CoreError::InvalidLayout("total_seen > u32"))?,
                attn_scale: cfg.attn_scale,
                qk_clip_norm: cfg.qk_clip_norm,
                value_norm_no_gamma: u32::from(cfg.value_norm_no_gamma),
                norm_eps: cfg.norm_eps,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            self.dispatch(
                &self.swa_pso,
                &[&*buf_q, &*buf_k, &*buf_v, &*buf_out],
                &params,
                MtlSize {
                    width: cfg.num_q_heads,
                    height: 1,
                    depth: 1,
                },
                MtlSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            )?;
            read_shared_output_buffer(&buf_out, expected_q)
        }
    }
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unused_imports)]
pub use imp::MetalLoopKernelExecutor;

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
pub struct MetalLoopKernelExecutor;

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
impl MetalLoopKernelExecutor {
    pub fn new() -> CoreResult<Self> {
        Err(CoreError::Unsupported(
            "MetalLoopKernelExecutor requires macOS/iOS with feature = \"metal\"",
        ))
    }
    pub fn gemv_nvfp4(
        &self,
        _x: &[f32],
        _w: &[u8],
        _s: &[f32],
        _ts: f32,
        _k: usize,
        _n: usize,
    ) -> CoreResult<Vec<f32>> {
        Err(CoreError::Unsupported(
            "tv_loop_gemv_nvfp4 requires metal feature",
        ))
    }
    pub fn gemv_mxfp8(
        &self,
        _x: &[f32],
        _w: &[u8],
        _s: &[u8],
        _k: usize,
        _n: usize,
    ) -> CoreResult<Vec<f32>> {
        Err(CoreError::Unsupported(
            "tv_loop_gemv_mxfp8 requires metal feature",
        ))
    }
    pub fn mhc_2stream_sinkhorn(
        &self,
        _s0: &[f32],
        _s1: &[f32],
        _sub: &[f32],
        _l4: [f32; 4],
        _pm: [f32; 2],
        _it: u32,
    ) -> CoreResult<(Vec<f32>, Vec<f32>, [f32; 4])> {
        Err(CoreError::Unsupported(
            "tv_loop_mhc_2stream_sinkhorn requires metal feature",
        ))
    }
    pub fn swa_ring_attn(
        &self,
        _q: &[f32],
        _k: &[f32],
        _v: &[f32],
        _cfg: SwaRingAttnConfig,
    ) -> CoreResult<Vec<f32>> {
        Err(CoreError::Unsupported(
            "tv_loop_swa_ring_attn requires metal feature",
        ))
    }
}

#[cfg(all(test, any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn max_abs_err(gpu: &[f32], cpu_f64: &[f64]) -> f64 {
        assert_eq!(gpu.len(), cpu_f64.len());
        gpu.iter()
            .zip(cpu_f64)
            .map(|(&g, &c)| (f64::from(g) - c).abs())
            .fold(0.0_f64, f64::max)
    }

    #[test]
    fn metal_loop_nvfp4_gemv_gpu_parity() {
        let exec = MetalLoopKernelExecutor::new().unwrap();
        let (in_dim, out_dim) = (128, 64);
        let blocks = in_dim / NVFP4_BLOCK_ELEMS;
        let x: Vec<f32> = (0..in_dim)
            .map(|i| ((i as f32) * 0.17).sin() * 0.5)
            .collect();
        let w_packed: Vec<u8> = (0..out_dim * blocks * NVFP4_BLOCK_BYTES)
            .map(|i| (((i * 7 + 3) & 0x0F) as u8) | ((((i * 11 + 5) & 0x0F) as u8) << 4))
            .collect();
        let scales: Vec<f32> = (0..out_dim * blocks)
            .map(|i| 0.05 + 0.02 * ((i % 7) as f32))
            .collect();
        let gpu = exec
            .gemv_nvfp4(&x, &w_packed, &scales, 0.75, in_dim, out_dim)
            .unwrap();
        let cpu = cpu_ref_gemv_nvfp4_f64(&x, &w_packed, &scales, 0.75, in_dim, out_dim);
        let err = max_abs_err(&gpu, &cpu);
        assert!(err <= 1e-4, "NVFP4 GPU parity failed: max_abs_err = {err}");
    }

    #[test]
    fn metal_loop_mxfp8_gemv_gpu_parity() {
        let exec = MetalLoopKernelExecutor::new().unwrap();
        let (in_dim, out_dim) = (128, 64);
        let blocks = in_dim / MXFP8_BLOCK_ELEMS;
        let x: Vec<f32> = (0..in_dim)
            .map(|i| ((i as f32) * 0.23).cos() * 0.4)
            .collect();
        let w_e4m3: Vec<u8> = (0..out_dim * in_dim)
            .map(|i| {
                let r = ((i * 29 + 13) % 256) as u8;
                if (r & 0x7F) == 0x7F { 0x38 } else { r }
            })
            .collect();
        let scales_e8m0: Vec<u8> = (0..out_dim * blocks).map(|i| 122 + (i % 7) as u8).collect();
        let gpu = exec
            .gemv_mxfp8(&x, &w_e4m3, &scales_e8m0, in_dim, out_dim)
            .unwrap();
        let cpu = cpu_ref_gemv_mxfp8_f64(&x, &w_e4m3, &scales_e8m0, in_dim, out_dim);
        let err = max_abs_err(&gpu, &cpu);
        assert!(err <= 1e-4, "MXFP8 GPU parity failed: max_abs_err = {err}");
    }

    #[test]
    fn metal_loop_mhc_2stream_sinkhorn_gpu_parity() {
        let exec = MetalLoopKernelExecutor::new().unwrap();
        let dim = 256;
        let s0: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.11).sin()).collect();
        let s1: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.19).cos()).collect();
        let sub: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.07).sin() * 0.3).collect();
        let (g0, g1, gh) = exec
            .mhc_2stream_sinkhorn(&s0, &s1, &sub, [0.85, -0.35, -0.20, 1.15], [0.65, 0.35], 20)
            .unwrap();
        let (c0, c1, ch) = cpu_ref_mhc_2stream_sinkhorn_f64(
            &s0,
            &s1,
            &sub,
            [0.85, -0.35, -0.20, 1.15],
            [0.65, 0.35],
            20,
        );
        assert!((gh[0] + gh[1] - 1.0).abs() <= 1e-5 && (gh[2] + gh[3] - 1.0).abs() <= 1e-5);
        assert!((gh[0] + gh[2] - 1.0).abs() <= 1e-5 && (gh[1] + gh[3] - 1.0).abs() <= 1e-5);
        assert!(
            max_abs_err(&g0, &c0) <= 1e-4
                && max_abs_err(&g1, &c1) <= 1e-4
                && max_abs_err(&gh, &ch) <= 1e-4
        );
    }

    #[test]
    fn metal_loop_swa_ring_attn_gpu_parity() {
        let exec = MetalLoopKernelExecutor::new().unwrap();
        let cfg = SwaRingAttnConfig {
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            window_size: 1024,
            total_seen: 1357,
            attn_scale: 1.0 / (64.0_f32).sqrt(),
            qk_clip_norm: 3.5,
            value_norm_no_gamma: true,
            norm_eps: 1e-6,
        };
        let q: Vec<f32> = (0..cfg.num_q_heads * cfg.head_dim)
            .map(|i| ((i as f32) * 0.29).sin() * 1.2)
            .collect();
        let kv_len = cfg.num_kv_heads * cfg.window_size * cfg.head_dim;
        let k_ring: Vec<f32> = (0..kv_len)
            .map(|i| ((i as f32) * 0.13).cos() * 0.9)
            .collect();
        let v_ring: Vec<f32> = (0..kv_len)
            .map(|i| ((i as f32) * 0.17).sin() * 0.8)
            .collect();
        let gpu = exec.swa_ring_attn(&q, &k_ring, &v_ring, cfg).unwrap();
        let cpu = cpu_ref_swa_ring_attn_f64(&q, &k_ring, &v_ring, cfg);
        let err = max_abs_err(&gpu, &cpu);
        assert!(
            err <= 1e-4,
            "SWA Ring Attn GPU parity failed: max_abs_err = {err}"
        );
    }
}
