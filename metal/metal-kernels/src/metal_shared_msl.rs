//! Shared Apple Silicon Metal 2.4/3.0 MSL primitive headers reused across model kernels.
//!
//! Centralizes roofline-verified constant-cache LUTs, vectorized quantized dot helpers,
//! and K-quant scale unpackers so resident and speculative verification kernels compose
//! proven building blocks instead of duplicating shader logic.
//!
//! Hardware compatibility: Apple8 (M2 Max, 32 GB) through Metal 4 (M5 Max, 128 GB) —
//! zero `bfloat`, zero Apple9-only features.

#![allow(dead_code)]

/// Shared MSL header providing activations, constant-cache NVFP4/UE4M3 LUTs,
/// aligned `Q8_0` and `NVFP4` vectorized dot-product primitives, and K-quant scale decoding.
pub const MSL_SHARED_PRIMITIVES_HEADER: &str = r#"
#include <metal_stdlib>
using namespace metal;

// GGML NVFP4 E2M1 lookup table (2x-scaled, paired with 0.5x-scaled TV_UE4M3_LUT).
// Constant cache broadcasts in 1 cycle on Apple Silicon.
constant float TV_FP4_LUT[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
};

// Precomputed GGML NVFP4 UE4M3 256-entry decode table (0.5x-scaled, 1 KB in constant cache).
constant float TV_UE4M3_LUT[256] = {
    0.0f, 0.0009765625f, 0.001953125f, 0.0029296875f, 0.00390625f, 0.0048828125f, 0.005859375f, 0.0068359375f,
    0.0078125f, 0.0087890625f, 0.009765625f, 0.0107421875f, 0.01171875f, 0.0126953125f, 0.013671875f, 0.0146484375f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 0.0f,
    0.0f, 0.0009765625f, 0.001953125f, 0.0029296875f, 0.00390625f, 0.0048828125f, 0.005859375f, 0.0068359375f,
    0.0078125f, 0.0087890625f, 0.009765625f, 0.0107421875f, 0.01171875f, 0.0126953125f, 0.013671875f, 0.0146484375f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f
};

inline float tv_sigmoid(float x) {
    return 1.0f / (1.0f + exp(clamp(-x, -80.0f, 80.0f)));
}

inline float tv_safe_tanh(float x) {
    return tanh(clamp(x, -20.0f, 20.0f));
}

inline float tv_silu(float x) {
    return x / (1.0f + exp(clamp(-x, -80.0f, 80.0f)));
}

// Vectorized 8-element Q8_0 dot product (pre-scaled weight float4 pairs).
inline float tv_q8_dot_pair(float4 w0, float4 w1, device const float* xptr) {
    device const float4* xp = reinterpret_cast<device const float4*>(xptr);
    float4 s = fma(w1, xp[1], w0 * xp[0]);
    return (s.x + s.y) + (s.z + s.w);
}

// Vectorized 16-element NVFP4 dot product (pre-scaled weight float4 quads).
inline float tv_fp4_dot_quad(float4 w0, float4 w1, float4 w2, float4 w3, device const float* xptr) {
    device const float4* xp = reinterpret_cast<device const float4*>(xptr);
    float4 s = fma(w3, xp[3], fma(w2, xp[2], fma(w1, xp[1], w0 * xp[0])));
    return (s.x + s.y) + (s.z + s.w);
}

// Branchless pure-ALU GGML NVFP4 E2M1 decode (2x-scaled, bit-identical to TV_FP4_LUT[0..15]).
// Eliminates dynamic constant-cache array serialization across SIMD lanes on Apple8 GPUs.
inline float tv_e2m1_2x(uint n) {
    uint e = (n >> 1u) & 3u;
    uint m = n & 1u;
    uint mag = (e == 0u) ? m : ((2u | m) << (e - 1u));
    return float(((n & 8u) != 0u) ? -int(mag) : int(mag));
}

// Branchless pure-ALU GGML NVFP4 UE4M3 scale decode (0.5x-scaled, bit-identical to TV_UE4M3_LUT[0..255]).
// Eliminates dynamic constant-cache array serialization across SIMD lanes on Apple8 GPUs.
inline float tv_decode_ue4m3(uchar u) {
    if (u == 0x7Fu) { return 0.0f; }
    uint b = uint(u) & 0x7Fu;
    uint e = b >> 3u;
    uint m = b & 7u;
    return (e == 0u)
        ? (float(m) * 0.0009765625f)
        : as_type<float>(((e + 119u) << 23u) | (m << 20u));
}

// Unpacks 8 E2M1 FP4 weights from 1 packed uint32 word into 2 float4 vectors (low/high nibbles).
// Using 8-element halves cuts live weight+input registers in half on Apple8 (M2 Max) GPUs.
inline void tv_decode_fp4x8(uint q, thread float4& wlo, thread float4& whi) {
    wlo = float4(tv_e2m1_2x(q & 0xFu), tv_e2m1_2x((q >> 8u) & 0xFu),
                 tv_e2m1_2x((q >> 16u) & 0xFu), tv_e2m1_2x((q >> 24u) & 0xFu));
    whi = float4(tv_e2m1_2x((q >> 4u) & 0xFu), tv_e2m1_2x((q >> 12u) & 0xFu),
                 tv_e2m1_2x((q >> 20u) & 0xFu), tv_e2m1_2x((q >> 28u) & 0xFu));
}

inline float tv_fp4_dot_pair(float4 wlo, float4 whi, device const float* xptr, uint idx_lo, uint idx_hi) {
    device const float4* xp = reinterpret_cast<device const float4*>(xptr);
    float4 s = fma(whi, xp[idx_hi], wlo * xp[idx_lo]);
    return (s.x + s.y) + (s.z + s.w);
}

// Unpacks 16 E2M1 FP4 weights from 2 packed uint32 words into 4 float4 vectors.
inline void tv_decode_fp4x16(
    uint qlo,
    uint qhi,
    float scale,
    thread float4& w0,
    thread float4& w1,
    thread float4& w2,
    thread float4& w3)
{
    w0 = float4(tv_e2m1_2x(qlo & 0xFu), tv_e2m1_2x((qlo >> 8u) & 0xFu),
                tv_e2m1_2x((qlo >> 16u) & 0xFu), tv_e2m1_2x((qlo >> 24u) & 0xFu)) * scale;
    w1 = float4(tv_e2m1_2x(qhi & 0xFu), tv_e2m1_2x((qhi >> 8u) & 0xFu),
                tv_e2m1_2x((qhi >> 16u) & 0xFu), tv_e2m1_2x((qhi >> 24u) & 0xFu)) * scale;
    w2 = float4(tv_e2m1_2x((qlo >> 4u) & 0xFu), tv_e2m1_2x((qlo >> 12u) & 0xFu),
                tv_e2m1_2x((qlo >> 20u) & 0xFu), tv_e2m1_2x((qlo >> 28u) & 0xFu)) * scale;
    w3 = float4(tv_e2m1_2x((qhi >> 4u) & 0xFu), tv_e2m1_2x((qhi >> 12u) & 0xFu),
                tv_e2m1_2x((qhi >> 20u) & 0xFu), tv_e2m1_2x((qhi >> 28u) & 0xFu)) * scale;
}

// Unpacks 6-bit K-quant (Q4_K / Q5_K) scales and mins into packed 8-bit lanes.
inline void tv_unpack_k4_scales(
    device const uchar* blk,
    thread uint& sc_lo,
    thread uint& sc_hi,
    thread uint& mn_lo,
    thread uint& mn_hi)
{
    device const uchar* sc = blk + 4u;
    uint s0 = sc[0] & 63u;
    uint s1 = sc[1] & 63u;
    uint s2 = sc[2] & 63u;
    uint s3 = sc[3] & 63u;
    uint m0 = sc[4] & 63u;
    uint m1 = sc[5] & 63u;
    uint m2 = sc[6] & 63u;
    uint m3 = sc[7] & 63u;
    uint s4 = (sc[8]  & 0x0Fu) | ((sc[0] >> 6u) << 4u);
    uint s5 = (sc[9]  & 0x0Fu) | ((sc[1] >> 6u) << 4u);
    uint s6 = (sc[10] & 0x0Fu) | ((sc[2] >> 6u) << 4u);
    uint s7 = (sc[11] & 0x0Fu) | ((sc[3] >> 6u) << 4u);
    uint m4 = (sc[8]  >> 4u)   | ((sc[4] >> 6u) << 4u);
    uint m5 = (sc[9]  >> 4u)   | ((sc[5] >> 6u) << 4u);
    uint m6 = (sc[10] >> 4u)   | ((sc[6] >> 6u) << 4u);
    uint m7 = (sc[11] >> 4u)   | ((sc[7] >> 6u) << 4u);
    sc_lo = s0 | (s1 << 8u) | (s2 << 16u) | (s3 << 24u);
    sc_hi = s4 | (s5 << 8u) | (s6 << 16u) | (s7 << 24u);
    mn_lo = m0 | (m1 << 8u) | (m2 << 16u) | (m3 << 24u);
    mn_hi = m4 | (m5 << 8u) | (m6 << 16u) | (m7 << 24u);
}
"#;

/// Composes a model-specific MSL body with the shared Apple Silicon Metal primitive header.
pub fn compose_msl_with_shared(body: &str) -> String {
    let mut out = String::with_capacity(MSL_SHARED_PRIMITIVES_HEADER.len() + body.len() + 2);
    out.push_str(MSL_SHARED_PRIMITIVES_HEADER);
    out.push('\n');
    out.push_str(body);
    out
}
