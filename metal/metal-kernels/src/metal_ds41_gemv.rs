//! Zero-copy resident Apple Silicon Metal GPU kernels & batched command-buffer pipelines for
//! real DeepSeek-V4.1-Flash-1214 inference:
//! - [`Ds41SharedBuffer`]: single-allocation UMA `MTLBuffer` (`MTLResourceStorageModeShared`) on
//!   macOS/iOS `--features metal` (zero extra RAM, zero per-token copies), or 4-byte-aligned host
//!   backing on non-Metal builds.
//! - Vectorized 128-byte cache-line coalesced MSL GEMV kernels:
//!   - `tv_ds41_fp8_32x32_gemv`: 2D `32x32` `FP8 E4M3FN` + `UE8M0`
//!   - `tv_ds41_mxfp4_gemv`: `MXFP4` (`I8` packed) + `1x32 UE8M0`
//!   - `tv_ds41_bf16_gemv`: `BF16` (`lm_head`, router gate, BF16 projections)
//!   - `tv_ds41_wo_a_grouped_fp8_gemv` / `tv_ds41_wo_a_grouped_bf16_gemv`: block-diagonal `wo_a`
//!   - `tv_ds41_act_quant_fp8_ue8m0`: 32-lane SIMD dynamic FP8 activation quantization
//!   - `tv_ds41_swiglu_actquant_fused`: fused `clamp(limit) + SiLU + route_weight + BF16 + FP8`
//!   - `tv_ds41_moe_accum_bf16`: multi-expert FP32 accumulate + shared add + BF16 round
//!   - `tv_ds41_indexer_score_fp4`: 1M-context packed FP4+UE8M0 Indexer K-cache scorer
//! - Single-command-buffer batched pipelines (`gpu_ds41_resident_gemv_pair`,
//!   `gpu_ds41_resident_wo_ab`, `gpu_ds41_resident_moe_fused`) collapsing ~28 GPU round-trips per
//!   layer down to ~4–5.

/// Combined Metal Shading Language source for resident DeepSeek-V4.1 inference kernels.
pub const MSL_DS41_REAL_GEMV_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

constant float DS41_FP4_LUT[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

struct Ds41Fp8Params {
    uint rows;
    uint cols;
    uint scale_cols;
    uint round_bf16;
};

struct Ds41Mxfp4Params {
    uint rows;
    uint cols;
    uint packed_cols;
    uint scale_cols;
    uint round_bf16;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Ds41Bf16Params {
    uint rows;
    uint cols;
    uint round_bf16;
    uint _pad;
};

struct Ds41WoAFp8Params {
    uint o_groups;
    uint o_rank;
    uint group_in;
    uint scale_cols;
};

struct Ds41WoABf16Params {
    uint o_groups;
    uint o_rank;
    uint group_in;
    uint _pad;
};

struct Ds41ActQuantParams {
    uint len;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Ds41SwiGluParams {
    uint len;
    float limit;
    float route_weight;
    uint do_act_quant;
};

struct Ds41MoeAccumParams {
    uint dim;
    uint n_routed;
    uint _pad0;
    uint _pad1;
};

struct Ds41RmsNormParams {
    uint len;
    float eps;
    uint _pad0;
    uint _pad1;
};

struct Ds41IndexerParams {
    uint avail_k;
    uint q_comp_len;
    uint n_ih;
    uint ihd;
};

inline float ds41_bf16_round(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        return x;
    }
    uint lsb = (bits >> 16u) & 1u;
    uint rounded = bits + (0x7FFFu + lsb);
    return as_type<float>(rounded & 0xFFFF0000u);
}

inline float ds41_ue8m0_to_f32(uchar u) {
    float norm = as_type<float>(uint(u) << 23u);
    float z = as_type<float>(0x00400000u);
    float nanv = as_type<float>(0x7FC00000u);
    return (u == 0u) ? z : ((u == 255u) ? nanv : norm);
}

inline float ds41_fp8_e4m3_to_f32(uchar bits) {
    uint sign = uint(bits & 0x80u) << 24u;
    uint exp = (uint(bits) >> 3u) & 0x0Fu;
    uint mant = uint(bits) & 0x07u;
    float norm = as_type<float>(sign | ((exp + 120u) << 23u) | (mant << 20u));
    float sub = as_type<float>(sign | as_type<uint>(float(mant) * (1.0f / 512.0f)));
    float res = (exp == 0u) ? sub : norm;
    return (exp == 15u && mant == 7u) ? as_type<float>(0x7FC00000u) : res;
}

inline uchar ds41_f32_to_fp8_e4m3_rne(float val) {
    uint bits = as_type<uint>(val);
    uchar sign = uchar((bits >> 31u) << 7u);
    int exp32 = int((bits >> 23u) & 0xFFu);
    uint mant32 = bits & 0x007FFFFFu;
    if (exp32 == 255) {
        return (mant32 != 0u) ? (sign | 0x7Fu) : (sign | 0x7Eu);
    }
    if (exp32 == 0) {
        return sign;
    }
    int unbiased = exp32 - 127;
    if (unbiased < -10) {
        return sign;
    }
    if (unbiased < -6) {
        uint sig = 0x00800000u | mant32;
        uint shift = uint(14 - unbiased);
        uint q = sig >> shift;
        uint guard_bit = 1u << (shift - 1u);
        bool guard = (sig & guard_bit) != 0u;
        bool sticky = (sig & (guard_bit - 1u)) != 0u;
        bool round_up = guard && (sticky || ((q & 1u) != 0u));
        uint q_rounded = q + uint(round_up);
        if (q_rounded >= 8u) {
            return sign | uchar(1u << 3u);
        }
        return sign | uchar(q_rounded);
    }
    int exp_out = unbiased + 7;
    bool guard = (mant32 & (1u << 19u)) != 0u;
    bool sticky = (mant32 & ((1u << 19u) - 1u)) != 0u;
    bool lsb = ((mant32 >> 20u) & 1u) != 0u;
    bool round_up = guard && (sticky || lsb);
    uint mant_out = (mant32 >> 20u) + uint(round_up);
    if (mant_out >= 8u) {
        mant_out = 0u;
        exp_out += 1;
    }
    if (exp_out > 15 || (exp_out == 15 && mant_out >= 7u)) {
        return sign | 0x7Eu;
    }
    return sign | uchar(uint(exp_out) << 3u) | uchar(mant_out);
}

inline int ds41_fast_log2_ceil(float x) {
    uint bits = as_type<uint>(x);
    int exp = int((bits >> 23u) & 0xFFu);
    uint man = bits & 0x007FFFFFu;
    return exp - 127 + int(man != 0u);
}

inline float ds41_fast_pow2(int exp) {
    int biased = clamp(exp + 127, 0, 254);
    return as_type<float>(uint(biased) << 23u);
}

inline float ds41_simd32_act_quant_fp8_ue8m0(float val, bool valid) {
    float a = valid ? fabs(val) : 0.0f;
    float amax = max(simd_max(a), 1e-4f);
    float scale = ds41_fast_pow2(ds41_fast_log2_ceil(amax * (1.0f / 448.0f)));
    float inv_s = 1.0f / scale;
    float clamped = clamp(val * inv_s, -448.0f, 448.0f);
    uchar q = ds41_f32_to_fp8_e4m3_rne(clamped);
    return ds41_bf16_round(ds41_fp8_e4m3_to_f32(q) * scale);
}

// 4 rows per threadgroup, 32-lane SIMD reduction over K.
// Fast path (`cols % 32 == 0`): 8 lanes x uchar4 = 1 contiguous 32-byte scale block;
// 32 lanes read 1 exact 128-byte cache line per step with 1 scale decode per 4 weights.
kernel void tv_ds41_fp8_32x32_gemv(
    device const uchar* W [[buffer(0)]],
    device const uchar* S [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant Ds41Fp8Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.rows) {
        return;
    }
    device const uchar* w_row = W + ulong(row) * ulong(p.cols);
    device const uchar* s_row = S + ulong(row >> 5u) * ulong(p.scale_cols);
    float acc = 0.0f;
    if ((p.cols & 31u) == 0u) {
        uint num_blocks = p.cols >> 5u;
        uint grp = lane >> 3u;
        uint sub = lane & 7u;
        for (uint b = grp; b < num_blocks; b += 4u) {
            float sc = ds41_ue8m0_to_f32(s_row[b]);
            uint col = (b << 5u) + (sub << 2u);
            uchar4 wb = *reinterpret_cast<device const uchar4*>(w_row + col);
            float4 xf = *reinterpret_cast<device const float4*>(X + col);
            float4 wf = float4(
                ds41_fp8_e4m3_to_f32(wb.x),
                ds41_fp8_e4m3_to_f32(wb.y),
                ds41_fp8_e4m3_to_f32(wb.z),
                ds41_fp8_e4m3_to_f32(wb.w));
            acc = fma(dot(wf, xf), sc, acc);
        }
    } else {
        for (uint col = lane; col < p.cols; col += 32u) {
            float sc = ds41_ue8m0_to_f32(s_row[col >> 5u]);
            float wv = ds41_fp8_e4m3_to_f32(w_row[col]) * sc;
            acc = fma(wv, X[col], acc);
        }
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        Y[row] = (p.round_bf16 != 0u) ? ds41_bf16_round(sum) : sum;
    }
}

// 4 rows per threadgroup, 32-lane SIMD reduction over K.
// Fast path (`cols % 32 == 0`): 4 lanes x uint (16 packed bytes = 32 FP4 weights = 1 scale block);
// 32 lanes read 1 exact 128-byte cache line (256 weights) per iteration!
kernel void tv_ds41_mxfp4_gemv(
    device const uchar* WPacked [[buffer(0)]],
    device const uchar* WScales [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant Ds41Mxfp4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.rows) {
        return;
    }
    device const uchar* w_row = WPacked + ulong(row) * ulong(p.packed_cols);
    device const uchar* s_row = WScales + ulong(row) * ulong(p.scale_cols);
    float acc = 0.0f;
    if ((p.cols & 31u) == 0u) {
        uint num_blocks = p.cols >> 5u;
        uint grp = lane >> 2u;
        uint sub = lane & 3u;
        for (uint b = grp; b < num_blocks; b += 8u) {
            float sc = ds41_ue8m0_to_f32(s_row[b]);
            uint byte_off = (b << 4u) + (sub << 2u);
            uint packed4 = *reinterpret_cast<device const uint*>(w_row + byte_off);
            uint col = (b << 5u) + (sub << 3u);
            float4 x0 = *reinterpret_cast<device const float4*>(X + col);
            float4 x1 = *reinterpret_cast<device const float4*>(X + col + 4u);
            float4 w0 = float4(
                DS41_FP4_LUT[packed4 & 0x0Fu],
                DS41_FP4_LUT[(packed4 >> 4u) & 0x0Fu],
                DS41_FP4_LUT[(packed4 >> 8u) & 0x0Fu],
                DS41_FP4_LUT[(packed4 >> 12u) & 0x0Fu]);
            float4 w1 = float4(
                DS41_FP4_LUT[(packed4 >> 16u) & 0x0Fu],
                DS41_FP4_LUT[(packed4 >> 20u) & 0x0Fu],
                DS41_FP4_LUT[(packed4 >> 24u) & 0x0Fu],
                DS41_FP4_LUT[(packed4 >> 28u) & 0x0Fu]);
            acc = fma(dot(w0, x0) + dot(w1, x1), sc, acc);
        }
    } else {
        for (uint j = lane; j < p.packed_cols; j += 32u) {
            uint col_even = j << 1u;
            float sc = ds41_ue8m0_to_f32(s_row[col_even >> 5u]);
            uchar packed = w_row[j];
            float w0 = DS41_FP4_LUT[packed & 0x0Fu] * sc;
            float w1 = DS41_FP4_LUT[(packed >> 4u) & 0x0Fu] * sc;
            acc = fma(w0, X[col_even], acc);
            acc = fma(w1, X[col_even + 1u], acc);
        }
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        Y[row] = (p.round_bf16 != 0u) ? ds41_bf16_round(sum) : sum;
    }
}

// 4 rows per threadgroup, 32-lane vectorized ushort4 BF16 GEMV (256 bytes/step coalesced).
kernel void tv_ds41_bf16_gemv(
    device const ushort* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant Ds41Bf16Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.rows) {
        return;
    }
    device const ushort* w_row = W + ulong(row) * ulong(p.cols);
    float acc = 0.0f;
    if ((p.cols & 3u) == 0u) {
        uint col4 = p.cols >> 2u;
        device const ushort4* w4 = reinterpret_cast<device const ushort4*>(w_row);
        device const float4* x4 = reinterpret_cast<device const float4*>(X);
        float4 acc4 = float4(0.0f);
        for (uint i = lane; i < col4; i += 32u) {
            float4 wf = as_type<float4>(uint4(w4[i]) << 16u);
            acc4 = fma(wf, x4[i], acc4);
        }
        acc = (acc4.x + acc4.y) + (acc4.z + acc4.w);
    } else {
        for (uint col = lane; col < p.cols; col += 32u) {
            float wv = as_type<float>(uint(w_row[col]) << 16u);
            acc = fma(wv, X[col], acc);
        }
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        Y[row] = (p.round_bf16 != 0u) ? ds41_bf16_round(sum) : sum;
    }
}

// Block-diagonal `wo_a` directly from native FP8 32x32 + UE8M0 with bit-exact BF16 weight rounding
// matching `convert.py` (`bf16(fp8 * scale)`), halving RAM/bandwidth vs pre-dequantized BF16!
kernel void tv_ds41_wo_a_grouped_fp8_gemv(
    device const uchar* W [[buffer(0)]],
    device const uchar* S [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant Ds41WoAFp8Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    uint total_rows = p.o_groups * p.o_rank;
    if (row >= total_rows) {
        return;
    }
    uint g = row / p.o_rank;
    device const float* x_g = X + ulong(g) * ulong(p.group_in);
    device const uchar* w_row = W + ulong(row) * ulong(p.group_in);
    device const uchar* s_row = S + ulong(row >> 5u) * ulong(p.scale_cols);
    float acc = 0.0f;
    if ((p.group_in & 31u) == 0u) {
        uint num_blocks = p.group_in >> 5u;
        uint grp = lane >> 3u;
        uint sub = lane & 7u;
        for (uint b = grp; b < num_blocks; b += 4u) {
            float sc = ds41_ue8m0_to_f32(s_row[b]);
            uint col = (b << 5u) + (sub << 2u);
            uchar4 wb = *reinterpret_cast<device const uchar4*>(w_row + col);
            float4 xf = *reinterpret_cast<device const float4*>(x_g + col);
            float4 wf = float4(
                ds41_bf16_round(ds41_fp8_e4m3_to_f32(wb.x) * sc),
                ds41_bf16_round(ds41_fp8_e4m3_to_f32(wb.y) * sc),
                ds41_bf16_round(ds41_fp8_e4m3_to_f32(wb.z) * sc),
                ds41_bf16_round(ds41_fp8_e4m3_to_f32(wb.w) * sc));
            acc += dot(wf, xf);
        }
    } else {
        for (uint col = lane; col < p.group_in; col += 32u) {
            float sc = ds41_ue8m0_to_f32(s_row[col >> 5u]);
            float wv = ds41_bf16_round(ds41_fp8_e4m3_to_f32(w_row[col]) * sc);
            acc = fma(wv, x_g[col], acc);
        }
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        Y[row] = ds41_bf16_round(sum);
    }
}

// Block-diagonal `wo_a` for BF16 weights (synthetic/micro test fallback).
kernel void tv_ds41_wo_a_grouped_bf16_gemv(
    device const ushort* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant Ds41WoABf16Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    uint total_rows = p.o_groups * p.o_rank;
    if (row >= total_rows) {
        return;
    }
    uint g = row / p.o_rank;
    device const float* x_g = X + ulong(g) * ulong(p.group_in);
    device const ushort* w_row = W + ulong(row) * ulong(p.group_in);
    float acc = 0.0f;
    if ((p.group_in & 3u) == 0u) {
        uint col4 = p.group_in >> 2u;
        device const ushort4* w4 = reinterpret_cast<device const ushort4*>(w_row);
        device const float4* x4 = reinterpret_cast<device const float4*>(x_g);
        float4 acc4 = float4(0.0f);
        for (uint i = lane; i < col4; i += 32u) {
            float4 wf = as_type<float4>(uint4(w4[i]) << 16u);
            acc4 = fma(wf, x4[i], acc4);
        }
        acc = (acc4.x + acc4.y) + (acc4.z + acc4.w);
    } else {
        for (uint col = lane; col < p.group_in; col += 32u) {
            float wv = as_type<float>(uint(w_row[col]) << 16u);
            acc = fma(wv, x_g[col], acc);
        }
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        Y[row] = ds41_bf16_round(sum);
    }
}

// 32-lane SIMD dynamic block-32 FP8 UE8M0 activation quantization (exact match to `kernel.py`).
kernel void tv_ds41_act_quant_fp8_ue8m0(
    device const float* In [[buffer(0)]],
    device float* Out [[buffer(1)]],
    constant Ds41ActQuantParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]])
{
    uint idx = tgid * 32u + lane;
    bool valid = idx < p.len;
    float val = valid ? In[idx] : 0.0f;
    float q = ds41_simd32_act_quant_fp8_ue8m0(val, valid);
    if (valid) {
        Out[idx] = q;
    }
}

// Fused SwiGLU (`limit` clamp + SiLU + route_weight + BF16 round) + optional FP8 UE8M0 act_quant.
kernel void tv_ds41_swiglu_actquant_fused(
    device const float* Gate [[buffer(0)]],
    device const float* Up [[buffer(1)]],
    device float* ActOut [[buffer(2)]],
    constant Ds41SwiGluParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]])
{
    uint idx = tgid * 32u + lane;
    bool valid = idx < p.len;
    float val = 0.0f;
    if (valid) {
        float g = Gate[idx];
        float u = Up[idx];
        if (p.limit > 0.0f) {
            u = clamp(u, -p.limit, p.limit);
            g = min(g, p.limit);
        }
        float silu = g / (1.0f + exp(-g));
        val = ds41_bf16_round(silu * u * p.route_weight);
    }
    if (p.do_act_quant != 0u) {
        float q = ds41_simd32_act_quant_fp8_ue8m0(val, valid);
        if (valid) {
            ActOut[idx] = q;
        }
    } else if (valid) {
        ActOut[idx] = val;
    }
}

// Sums `n_routed` expert outputs (rows 0..n_routed) in FP32, adds shared output (row n_routed),
// and writes BF16-rounded result matching `forward_moe_token`.
kernel void tv_ds41_moe_accum_bf16(
    device const float* ExpertOuts [[buffer(0)]],
    device float* Y [[buffer(1)]],
    constant Ds41MoeAccumParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.dim) {
        return;
    }
    float acc = 0.0f;
    for (uint e = 0u; e < p.n_routed; ++e) {
        acc += ExpertOuts[ulong(e) * ulong(p.dim) + ulong(gid)];
    }
    float shared_v = ExpertOuts[ulong(p.n_routed) * ulong(p.dim) + ulong(gid)];
    Y[gid] = ds41_bf16_round(acc + shared_v);
}

// Single-threadgroup (256 threads) RMSNorm + BF16 rounding (for fused `wq_a -> q_norm -> wq_b`).
kernel void tv_ds41_rmsnorm_bf16(
    device const float* In [[buffer(0)]],
    device const float* Weight [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Ds41RmsNormParams& p [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]])
{
    threadgroup float smem[8];
    float local_sq = 0.0f;
    for (uint i = tid; i < p.len; i += 256u) {
        float v = In[i];
        local_sq = fma(v, v, local_sq);
    }
    float sg_sq = simd_sum(local_sq);
    if (simd_lane == 0u) {
        smem[simd_gid] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = 0.0f;
    if (simd_gid == 0u) {
        float lane_v = (simd_lane < 8u) ? smem[simd_lane] : 0.0f;
        total_sq = simd_sum(lane_v);
        if (simd_lane == 0u) {
            smem[0] = rsqrt(total_sq / float(p.len) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];
    for (uint i = tid; i < p.len; i += 256u) {
        Out[i] = ds41_bf16_round(In[i] * inv * Weight[i]);
    }
}

// 1M-context packed FP4+UE8M0 Indexer K-cache scorer.
// 1 SIMD group (32 lanes) per key slot `j`: reads `k_packed[j]` (64 B) + `k_scales[j]` (4 B) ONCE
// into 4 float registers per lane (when `ihd == 128`), then scores all `n_ih` query heads in L1!
kernel void tv_ds41_indexer_score_fp4(
    device const uchar* KPacked [[buffer(0)]],
    device const uchar* KScales [[buffer(1)]],
    device const float* Q [[buffer(2)]],
    device const float* WProj [[buffer(3)]],
    device float* Scores [[buffer(4)]],
    constant Ds41IndexerParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint j = tgid.x * 4u + tptg.y;
    if (j >= p.avail_k) {
        return;
    }
    if (j >= p.q_comp_len) {
        if (lane == 0u) {
            Scores[j] = -INFINITY;
        }
        return;
    }
    uint packed_row = p.ihd >> 1u;
    uint scale_row = (p.ihd + 31u) >> 5u;
    device const uchar* kp = KPacked + ulong(j) * ulong(packed_row);
    device const uchar* ks = KScales + ulong(j) * ulong(scale_row);

    if (p.ihd == 128u) {
        // 32 lanes x 4 elements = 128 elements; 8 lanes per 32-element UE8M0 scale block!
        uint blk = lane >> 3u;
        float sc = ds41_ue8m0_to_f32(ks[blk]);
        uint byte_off = lane << 1u;
        uchar b0 = kp[byte_off];
        uchar b1 = kp[byte_off + 1u];
        float4 k4 = float4(
            ds41_bf16_round(DS41_FP4_LUT[b0 & 0x0Fu] * sc),
            ds41_bf16_round(DS41_FP4_LUT[(b0 >> 4u) & 0x0Fu] * sc),
            ds41_bf16_round(DS41_FP4_LUT[b1 & 0x0Fu] * sc),
            ds41_bf16_round(DS41_FP4_LUT[(b1 >> 4u) & 0x0Fu] * sc));
        uint col = lane << 2u;
        float total = 0.0f;
        for (uint h = 0u; h < p.n_ih; ++h) {
            float4 q4 = *reinterpret_cast<device const float4*>(Q + ulong(h) * 128ul + ulong(col));
            float d = simd_sum(dot(q4, k4));
            if (lane == 0u && d > 0.0f) {
                total += d * WProj[h];
            }
        }
        if (lane == 0u) {
            Scores[j] = total;
        }
    } else {
        float total = 0.0f;
        for (uint h = 0u; h < p.n_ih; ++h) {
            device const float* q_h = Q + ulong(h) * ulong(p.ihd);
            float partial = 0.0f;
            for (uint d = lane; d < p.ihd; d += 32u) {
                float sc = ds41_ue8m0_to_f32(ks[d >> 5u]);
                uchar pb = kp[d >> 1u];
                uint nib = ((d & 1u) == 0u) ? (pb & 0x0Fu) : ((pb >> 4u) & 0x0Fu);
                float kv = ds41_bf16_round(DS41_FP4_LUT[nib] * sc);
                partial = fma(q_h[d], kv, partial);
            }
            float dot_h = simd_sum(partial);
            if (lane == 0u && dot_h > 0.0f) {
                total += dot_h * WProj[h];
            }
        }
        if (lane == 0u) {
            Scores[j] = total;
        }
    }
}
"#;

/// Borrowed reference to a resident linear weight matrix stored in [`Ds41SharedBuffer`].
#[derive(Clone, Copy)]
pub enum Ds41ResidentLinearRef<'a> {
    Fp8Block32 {
        weights: &'a Ds41SharedBuffer,
        scales: &'a Ds41SharedBuffer,
        rows: usize,
        cols: usize,
    },
    Mxfp4 {
        packed: &'a Ds41SharedBuffer,
        scales: &'a Ds41SharedBuffer,
        rows: usize,
        cols: usize,
    },
    Bf16 {
        data: &'a Ds41SharedBuffer,
        rows: usize,
        cols: usize,
    },
    /// Zero-LUT 4D implicit lattice SWAR (`tv.ds_ih4_swar_v1`, `0.5..=4.5 bpw`).
    Ih4Swar {
        swar_words: &'a Ds41SharedBuffer,
        scales: &'a Ds41SharedBuffer,
        rows: usize,
        cols: usize,
        group_size: usize,
        bits_per_4: u8,
    },
}

impl Ds41ResidentLinearRef<'_> {
    #[must_use]
    pub const fn rows(&self) -> usize {
        match self {
            Self::Fp8Block32 { rows, .. }
            | Self::Mxfp4 { rows, .. }
            | Self::Bf16 { rows, .. }
            | Self::Ih4Swar { rows, .. } => *rows,
        }
    }

    #[must_use]
    pub const fn cols(&self) -> usize {
        match self {
            Self::Fp8Block32 { cols, .. }
            | Self::Mxfp4 { cols, .. }
            | Self::Bf16 { cols, .. }
            | Self::Ih4Swar { cols, .. } => *cols,
        }
    }

    #[must_use]
    pub const fn needs_fp8_act_quant(&self) -> bool {
        matches!(self, Self::Fp8Block32 { .. } | Self::Mxfp4 { .. })
    }
}

/// Borrowed reference to one MoE expert (`w1`, `w2`, `w3`) + routing weight for fused GPU batching.
#[derive(Clone, Copy)]
pub struct Ds41ResidentExpertRef<'a> {
    pub w1: Ds41ResidentLinearRef<'a>,
    pub w2: Ds41ResidentLinearRef<'a>,
    pub w3: Ds41ResidentLinearRef<'a>,
    pub route_weight: f32,
}

/// Resident GPU arguments for one layer's full pipelined
/// `HC_attn -> QKV -> RoPE -> KV write -> SparseAttn64H -> wo_ab -> HC_post -> HC_ffn -> Gate+TopK`.
pub struct Ds41PipeLayerAttnArgs<'a> {
    pub hc_attn_fn_w: &'a Ds41SharedBuffer,
    pub hc_attn_base: [f32; 24],
    pub hc_attn_scale: [f32; 3],
    pub attn_norm: &'a Ds41SharedBuffer,
    pub wq_a: Ds41ResidentLinearRef<'a>,
    pub q_norm: &'a Ds41SharedBuffer,
    pub wq_b: Ds41ResidentLinearRef<'a>,
    pub wkv: Ds41ResidentLinearRef<'a>,
    pub kv_norm: &'a Ds41SharedBuffer,
    pub window_kv: &'a Ds41SharedBuffer,
    pub window_slot: usize,
    pub win_valid: usize,
    pub comp_packed: Option<&'a Ds41SharedBuffer>,
    pub comp_scales: Option<&'a Ds41SharedBuffer>,
    pub comp_idxs: &'a [i32],
    pub comp_offset: i32,
    pub comp_len: usize,
    pub attn_sink: &'a Ds41SharedBuffer,
    pub rope_sincos: &'a [(f32, f32)],
    pub n_heads: usize,
    pub head_dim: usize,
    pub wo_a: Ds41ResidentLinearRef<'a>,
    pub o_groups: usize,
    pub o_rank: usize,
    pub group_in: usize,
    pub wo_b: Ds41ResidentLinearRef<'a>,
    pub hc_ffn_fn_w: &'a Ds41SharedBuffer,
    pub hc_ffn_base: [f32; 24],
    pub hc_ffn_scale: [f32; 3],
    pub ffn_norm: &'a Ds41SharedBuffer,
    pub gate_weight: Ds41ResidentLinearRef<'a>,
    pub gate_bias: &'a Ds41SharedBuffer,
    pub n_experts: usize,
    pub top_k: usize,
    pub gate_inv_temp: f32,
    pub routed_scaling: f32,
    pub scoring_mode: u32,
    pub norm_topk_prob: bool,
    pub rms_eps: f64,
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
mod imp {
    use core::ffi::c_void;
    use std::sync::{Mutex, MutexGuard, OnceLock};

    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, ProtocolObject};
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLComputePipelineState,
        MTLCreateSystemDefaultDevice, MTLDevice, MTLResourceOptions,
    };
    use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

    use super::{
        Ds41PipeLayerAttnArgs, Ds41ResidentExpertRef, Ds41ResidentLinearRef,
        MSL_DS41_REAL_GEMV_SOURCE,
    };
    use crate::metal_ds41_pipe_msl::MSL_DS41_PHASE2_KERNELS;
    use crate::metal_gpu_exec::imp::{
        MtlSize, alloc_shared_buffer, check_command_buffer_status, compile_library,
        create_shared_f32_buffer, create_shared_u8_buffer, create_shared_u16_buffer,
        pipeline_from_library, read_shared_output_buffer,
    };

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41Fp8Params {
        rows: u32,
        cols: u32,
        scale_cols: u32,
        round_bf16: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41Mxfp4Params {
        rows: u32,
        cols: u32,
        packed_cols: u32,
        scale_cols: u32,
        round_bf16: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41Bf16Params {
        rows: u32,
        cols: u32,
        round_bf16: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41WoAFp8Params {
        o_groups: u32,
        o_rank: u32,
        group_in: u32,
        scale_cols: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41WoABf16Params {
        o_groups: u32,
        o_rank: u32,
        group_in: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41ActQuantParams {
        len: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41SwiGluParams {
        len: u32,
        limit: f32,
        route_weight: f32,
        do_act_quant: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41MoeAccumParams {
        dim: u32,
        n_routed: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41RmsNormParams {
        len: u32,
        eps: f32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41IndexerParams {
        avail_k: u32,
        q_comp_len: u32,
        n_ih: u32,
        ihd: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41Ih4Params {
        rows: u32,
        cols: u32,
        group_size: u32,
        bits_per_4: u32,
        words_per_row: u32,
        groups_per_row: u32,
        round_bf16: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41WoAIh4Params {
        o_groups: u32,
        o_rank: u32,
        group_in: u32,
        group_size: u32,
        bits_per_4: u32,
        words_per_row: u32,
        groups_per_row: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41HcDotParams {
        flat_len: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41HcSinkhornParams {
        base: [f32; 24],
        scale: [f32; 3],
        _pad: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41HcPreNormParams {
        dim: u32,
        eps: f32,
        pre_offset: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41HcPostParams {
        dim: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41RopeHeadsParams {
        n_heads: u32,
        head_dim: u32,
        half_rd: u32,
        inverse: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41KvWriteParams {
        head_dim: u32,
        half_rd: u32,
        slot_idx: u32,
        eps: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41SparseAttnParams {
        n_heads: u32,
        head_dim: u32,
        win_valid: u32,
        n_comp: u32,
        comp_offset: i32,
        comp_len: u32,
        half_rd: u32,
        scale: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41GateTopkParams {
        n_experts: u32,
        top_k: u32,
        inv_temp: f32,
        routed_scaling: f32,
        scoring_mode: u32,
        norm_topk_prob: u32,
        _pad0: u32,
        _pad1: u32,
    }

    struct ScratchSlot {
        buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        cap_bytes: usize,
    }

    impl ScratchSlot {
        fn ensure(
            slot: &mut Option<Self>,
            device: &ProtocolObject<dyn MTLDevice>,
            needed_bytes: usize,
        ) -> CoreResult<()> {
            let need = needed_bytes.max(16);
            let realloc = slot.as_ref().is_none_or(|s| s.cap_bytes < need);
            if realloc {
                let cap = need.next_power_of_two().max(4096);
                let buf = alloc_shared_buffer(device, cap)?;
                *slot = Some(Self {
                    buf,
                    cap_bytes: cap,
                });
            }
            Ok(())
        }
    }

    struct Ds41MetalScratch {
        x: Option<ScratchSlot>,
        x_q: Option<ScratchSlot>,
        y: Option<ScratchSlot>,
        y2: Option<ScratchSlot>,
        mid: Option<ScratchSlot>,
        mid_q: Option<ScratchSlot>,
        q_norm_w: Option<ScratchSlot>,
        q_out: Option<ScratchSlot>,
        moe_gate: Option<ScratchSlot>,
        moe_up: Option<ScratchSlot>,
        moe_act: Option<ScratchSlot>,
        moe_outs: Option<ScratchSlot>,
        idx_q: Option<ScratchSlot>,
        idx_w: Option<ScratchSlot>,
        idx_scores: Option<ScratchSlot>,
        pipe_h4_a: Option<ScratchSlot>,
        pipe_h4_b: Option<ScratchSlot>,
        pipe_m: Option<ScratchSlot>,
        pipe_attn_coeffs: Option<ScratchSlot>,
        pipe_ffn_coeffs: Option<ScratchSlot>,
        pipe_sincos: Option<ScratchSlot>,
        pipe_comp_idxs: Option<ScratchSlot>,
        pipe_o_flat: Option<ScratchSlot>,
        pipe_o_flat_q: Option<ScratchSlot>,
        pipe_gate_raw: Option<ScratchSlot>,
        pipe_route_ids: Option<ScratchSlot>,
        pipe_route_w: Option<ScratchSlot>,
        pipe_dummy: Option<ScratchSlot>,
    }

    impl Ds41MetalScratch {
        const fn new() -> Self {
            Self {
                x: None,
                x_q: None,
                y: None,
                y2: None,
                mid: None,
                mid_q: None,
                q_norm_w: None,
                q_out: None,
                moe_gate: None,
                moe_up: None,
                moe_act: None,
                moe_outs: None,
                idx_q: None,
                idx_w: None,
                idx_scores: None,
                pipe_h4_a: None,
                pipe_h4_b: None,
                pipe_m: None,
                pipe_attn_coeffs: None,
                pipe_ffn_coeffs: None,
                pipe_sincos: None,
                pipe_comp_idxs: None,
                pipe_o_flat: None,
                pipe_o_flat_q: None,
                pipe_gate_raw: None,
                pipe_route_ids: None,
                pipe_route_w: None,
                pipe_dummy: None,
            }
        }
    }

    struct Ds41MetalRuntime {
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        pso_fp8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_mxfp4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_ih4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_wo_a_fp8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_wo_a_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_wo_a_ih4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_act_quant: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_swiglu_aq: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_moe_accum: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_rmsnorm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_indexer: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_hc_dot: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_hc_sinkhorn: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_hc_pre_norm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_hc_post: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_rope_heads: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_kv_write: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_sparse_attn: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_gate_topk: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        scratch: Mutex<Ds41MetalScratch>,
    }

    // SAFETY: Apple Metal `MTLDevice`, `MTLCommandQueue`, and immutable `MTLComputePipelineState`
    // objects are thread-safe by Apple Metal specification; mutable scratch buffers are guarded
    // by `Mutex<Ds41MetalScratch>`.
    unsafe impl Send for Ds41MetalRuntime {}
    unsafe impl Sync for Ds41MetalRuntime {}

    static DS41_METAL_RUNTIME: OnceLock<Result<Ds41MetalRuntime, String>> = OnceLock::new();

    fn ds41_runtime() -> CoreResult<&'static Ds41MetalRuntime> {
        let res = DS41_METAL_RUNTIME.get_or_init(|| {
            let device = MTLCreateSystemDefaultDevice()
                .ok_or_else(|| "no Apple Metal GPU device available".to_string())?;
            let queue = device
                .newCommandQueue()
                .ok_or_else(|| "failed creating MTLCommandQueue".to_string())?;
            let full_src = format!("{MSL_DS41_REAL_GEMV_SOURCE}\n{MSL_DS41_PHASE2_KERNELS}");
            let lib = compile_library(&device, &full_src).map_err(|e| e.to_string())?;
            let pso_fp8 = pipeline_from_library(&device, &lib, "tv_ds41_fp8_32x32_gemv")
                .map_err(|e| e.to_string())?;
            let pso_mxfp4 = pipeline_from_library(&device, &lib, "tv_ds41_mxfp4_gemv")
                .map_err(|e| e.to_string())?;
            let pso_bf16 = pipeline_from_library(&device, &lib, "tv_ds41_bf16_gemv")
                .map_err(|e| e.to_string())?;
            let pso_ih4 = pipeline_from_library(&device, &lib, "tv_ds41_ih4_swar_gemv")
                .map_err(|e| e.to_string())?;
            let pso_wo_a_fp8 =
                pipeline_from_library(&device, &lib, "tv_ds41_wo_a_grouped_fp8_gemv")
                    .map_err(|e| e.to_string())?;
            let pso_wo_a_bf16 =
                pipeline_from_library(&device, &lib, "tv_ds41_wo_a_grouped_bf16_gemv")
                    .map_err(|e| e.to_string())?;
            let pso_wo_a_ih4 =
                pipeline_from_library(&device, &lib, "tv_ds41_wo_a_grouped_ih4_gemv")
                    .map_err(|e| e.to_string())?;
            let pso_act_quant = pipeline_from_library(&device, &lib, "tv_ds41_act_quant_fp8_ue8m0")
                .map_err(|e| e.to_string())?;
            let pso_swiglu_aq =
                pipeline_from_library(&device, &lib, "tv_ds41_swiglu_actquant_fused")
                    .map_err(|e| e.to_string())?;
            let pso_moe_accum = pipeline_from_library(&device, &lib, "tv_ds41_moe_accum_bf16")
                .map_err(|e| e.to_string())?;
            let pso_rmsnorm = pipeline_from_library(&device, &lib, "tv_ds41_rmsnorm_bf16")
                .map_err(|e| e.to_string())?;
            let pso_indexer = pipeline_from_library(&device, &lib, "tv_ds41_indexer_score_fp4")
                .map_err(|e| e.to_string())?;
            let pso_hc_dot = pipeline_from_library(&device, &lib, "tv_ds41_hc_dot24_and_rms")
                .map_err(|e| e.to_string())?;
            let pso_hc_sinkhorn = pipeline_from_library(&device, &lib, "tv_ds41_hc_sinkhorn")
                .map_err(|e| e.to_string())?;
            let pso_hc_pre_norm =
                pipeline_from_library(&device, &lib, "tv_ds41_hc_pre_and_rmsnorm")
                    .map_err(|e| e.to_string())?;
            let pso_hc_post = pipeline_from_library(&device, &lib, "tv_ds41_hc_post_comb_bf16")
                .map_err(|e| e.to_string())?;
            let pso_rope_heads = pipeline_from_library(&device, &lib, "tv_ds41_rope_heads_inplace")
                .map_err(|e| e.to_string())?;
            let pso_kv_write =
                pipeline_from_library(&device, &lib, "tv_ds41_kv_norm_rope_aq_write")
                    .map_err(|e| e.to_string())?;
            let pso_sparse_attn = pipeline_from_library(&device, &lib, "tv_ds41_sparse_attn_64h")
                .map_err(|e| e.to_string())?;
            let pso_gate_topk = pipeline_from_library(&device, &lib, "tv_ds41_gate_topk_route")
                .map_err(|e| e.to_string())?;
            Ok(Ds41MetalRuntime {
                device,
                queue,
                pso_fp8,
                pso_mxfp4,
                pso_bf16,
                pso_ih4,
                pso_wo_a_fp8,
                pso_wo_a_bf16,
                pso_wo_a_ih4,
                pso_act_quant,
                pso_swiglu_aq,
                pso_moe_accum,
                pso_rmsnorm,
                pso_indexer,
                pso_hc_dot,
                pso_hc_sinkhorn,
                pso_hc_pre_norm,
                pso_hc_post,
                pso_rope_heads,
                pso_kv_write,
                pso_sparse_attn,
                pso_gate_topk,
                scratch: Mutex::new(Ds41MetalScratch::new()),
            })
        });
        res.as_ref().map_err(|msg| {
            CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "ds41_metal_runtime",
                msg.clone(),
            )
        })
    }

    /// Zero-copy UMA shared weight buffer backed by a single `MTLBuffer` on Apple Metal.
    pub struct Ds41SharedBuffer {
        buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        byte_len: usize,
    }

    // SAFETY: `MTLBuffer` (`StorageModeShared`) is reference-counted and safe to share read-only
    // across CPU threads and GPU command queues; mutation requires `&mut self`.
    unsafe impl Send for Ds41SharedBuffer {}
    unsafe impl Sync for Ds41SharedBuffer {}

    impl core::fmt::Debug for Ds41SharedBuffer {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("Ds41SharedBuffer")
                .field("byte_len", &self.byte_len)
                .field("metal", &true)
                .finish()
        }
    }

    impl Clone for Ds41SharedBuffer {
        fn clone(&self) -> Self {
            Self::from_bytes(self.as_bytes()).unwrap_or_else(|_| {
                let rt = ds41_runtime().ok();
                if let Some(rt) = rt
                    && let Ok(buf) = alloc_shared_buffer(&rt.device, self.byte_len.max(16))
                {
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            self.as_bytes().as_ptr(),
                            buf.contents().as_ptr().cast::<u8>(),
                            self.byte_len,
                        );
                    }
                    return Self {
                        buf,
                        byte_len: self.byte_len,
                    };
                }
                Self {
                    buf: self.buf.clone(),
                    byte_len: self.byte_len,
                }
            })
        }
    }

    impl Ds41SharedBuffer {
        /// Allocates a single zeroed page-aligned UMA `MTLBuffer` of `byte_len` bytes.
        pub fn alloc_zeroed(byte_len: usize) -> CoreResult<Self> {
            let rt = ds41_runtime()?;
            let alloc_len = byte_len.max(16);
            let buf = rt
                .device
                .newBufferWithLength_options(alloc_len, MTLResourceOptions::StorageModeShared)
                .ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::KernelUnsupported,
                        "Ds41SharedBuffer::alloc_zeroed",
                        format!("failed allocating shared MTLBuffer of {alloc_len} bytes"),
                    )
                })?;
            Ok(Self { buf, byte_len })
        }

        /// Allocates a UMA `MTLBuffer` and copies `bytes` into it once.
        pub fn from_bytes(bytes: &[u8]) -> CoreResult<Self> {
            let mut sb = Self::alloc_zeroed(bytes.len())?;
            if !bytes.is_empty() {
                sb.as_bytes_mut().copy_from_slice(bytes);
            }
            Ok(sb)
        }

        /// Allocates a UMA `MTLBuffer` from a `u16` slice (native little-endian BF16).
        pub fn from_u16_slice(data: &[u16]) -> CoreResult<Self> {
            let byte_len = data.len().saturating_mul(2);
            let mut sb = Self::alloc_zeroed(byte_len)?;
            if !data.is_empty() {
                let dst = sb.as_bytes_mut();
                for (i, &w) in data.iter().enumerate() {
                    let le = w.to_le_bytes();
                    dst[i * 2] = le[0];
                    dst[i * 2 + 1] = le[1];
                }
            }
            Ok(sb)
        }

        /// Allocates a UMA `MTLBuffer` from a `u32` slice (native little-endian SWAR words).
        pub fn from_u32_slice(data: &[u32]) -> CoreResult<Self> {
            let byte_len = data.len().saturating_mul(4);
            let sb = Self::alloc_zeroed(byte_len)?;
            if !data.is_empty() {
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        data.as_ptr(),
                        sb.buf.contents().as_ptr().cast::<u32>(),
                        data.len(),
                    );
                }
            }
            Ok(sb)
        }

        /// Allocates a UMA `MTLBuffer` from an `f32` slice (norms, biases, HC weights, KV).
        pub fn from_f32_slice(data: &[f32]) -> CoreResult<Self> {
            let byte_len = data.len().saturating_mul(4);
            let sb = Self::alloc_zeroed(byte_len)?;
            if !data.is_empty() {
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        data.as_ptr(),
                        sb.buf.contents().as_ptr().cast::<f32>(),
                        data.len(),
                    );
                }
            }
            Ok(sb)
        }

        #[must_use]
        pub fn as_f32_slice(&self) -> &[f32] {
            let n = self.byte_len / 4;
            if n == 0 {
                return &[];
            }
            // SAFETY: `MTLBuffer::contents()` is page-aligned (>= 4096 B, hence 4-byte aligned).
            unsafe { core::slice::from_raw_parts(self.buf.contents().as_ptr().cast::<f32>(), n) }
        }

        #[must_use]
        pub fn as_f32_slice_mut(&mut self) -> &mut [f32] {
            let n = self.byte_len / 4;
            if n == 0 {
                return &mut [];
            }
            // SAFETY: Page-aligned `MTLBuffer`, exclusive `&mut self`.
            unsafe {
                core::slice::from_raw_parts_mut(self.buf.contents().as_ptr().cast::<f32>(), n)
            }
        }

        #[must_use]
        pub fn as_u32_slice(&self) -> &[u32] {
            let n = self.byte_len / 4;
            if n == 0 {
                return &[];
            }
            // SAFETY: Page-aligned `MTLBuffer`.
            unsafe { core::slice::from_raw_parts(self.buf.contents().as_ptr().cast::<u32>(), n) }
        }

        #[must_use]
        pub const fn len(&self) -> usize {
            self.byte_len
        }

        #[must_use]
        pub const fn is_empty(&self) -> bool {
            self.byte_len == 0
        }

        #[must_use]
        pub const fn is_metal_backed(&self) -> bool {
            true
        }

        #[must_use]
        pub fn as_bytes(&self) -> &[u8] {
            if self.byte_len == 0 {
                return &[];
            }
            // SAFETY: `self.buf` was allocated with `>= self.byte_len` bytes in StorageModeShared.
            unsafe {
                core::slice::from_raw_parts(
                    self.buf.contents().as_ptr().cast::<u8>(),
                    self.byte_len,
                )
            }
        }

        #[must_use]
        pub fn as_bytes_mut(&mut self) -> &mut [u8] {
            if self.byte_len == 0 {
                return &mut [];
            }
            // SAFETY: Exclusive `&mut self` guarantees no concurrent CPU or GPU reader.
            unsafe {
                core::slice::from_raw_parts_mut(
                    self.buf.contents().as_ptr().cast::<u8>(),
                    self.byte_len,
                )
            }
        }

        #[must_use]
        pub fn as_u16_slice(&self) -> &[u16] {
            let n = self.byte_len / 2;
            if n == 0 {
                return &[];
            }
            // SAFETY: `MTLBuffer::contents()` is page-aligned (>= 4096 B, hence 2-byte aligned)
            // and Apple Silicon is little-endian.
            unsafe { core::slice::from_raw_parts(self.buf.contents().as_ptr().cast::<u16>(), n) }
        }

        #[inline]
        pub(crate) fn mtl_buf(&self) -> &ProtocolObject<dyn MTLBuffer> {
            &self.buf
        }
    }

    #[inline]
    unsafe fn write_f32_to_buf(buf: &ProtocolObject<dyn MTLBuffer>, src: &[f32]) {
        if !src.is_empty() {
            unsafe {
                core::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    buf.contents().as_ptr().cast::<f32>(),
                    src.len(),
                );
            }
        }
    }

    #[inline]
    unsafe fn read_f32_from_buf(buf: &ProtocolObject<dyn MTLBuffer>, len: usize) -> Vec<f32> {
        let mut out = vec![0.0_f32; len];
        if len > 0 {
            unsafe {
                core::ptr::copy_nonoverlapping(
                    buf.contents().as_ptr().cast::<f32>(),
                    out.as_mut_ptr(),
                    len,
                );
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_linear_dispatch(
        enc: &AnyObject,
        rt: &Ds41MetalRuntime,
        w: Ds41ResidentLinearRef<'_>,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        x_off: usize,
        y_buf: &ProtocolObject<dyn MTLBuffer>,
        y_off: usize,
        round_bf16: bool,
    ) {
        let rb = u32::from(round_bf16);
        let x_obj: &AnyObject = unsafe { &*(core::ptr::from_ref(x_buf).cast::<AnyObject>()) };
        let y_obj: &AnyObject = unsafe { &*(core::ptr::from_ref(y_buf).cast::<AnyObject>()) };
        match w {
            Ds41ResidentLinearRef::Fp8Block32 {
                weights,
                scales,
                rows,
                cols,
            } => {
                let pso_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(&*rt.pso_fp8).cast::<AnyObject>()) };
                let w_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(weights.mtl_buf()).cast::<AnyObject>()) };
                let s_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(scales.mtl_buf()).cast::<AnyObject>()) };
                let params = Ds41Fp8Params {
                    rows: rows as u32,
                    cols: cols as u32,
                    scale_cols: cols.div_ceil(32) as u32,
                    round_bf16: rb,
                };
                let grid = MtlSize {
                    width: rows.div_ceil(4),
                    height: 1,
                    depth: 1,
                };
                let tg = MtlSize {
                    width: 32,
                    height: 4,
                    depth: 1,
                };
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                    let _: () = msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                    let _: () = msg_send![enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                    let _: () = msg_send![enc, setBuffer: x_obj, offset: x_off, atIndex: 2usize];
                    let _: () = msg_send![enc, setBuffer: y_obj, offset: y_off, atIndex: 3usize];
                    let _: () = msg_send![
                        enc,
                        setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                        length: core::mem::size_of::<Ds41Fp8Params>(),
                        atIndex: 4usize
                    ];
                    let _: () =
                        msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
                }
            }
            Ds41ResidentLinearRef::Mxfp4 {
                packed,
                scales,
                rows,
                cols,
            } => {
                let pso_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(&*rt.pso_mxfp4).cast::<AnyObject>()) };
                let w_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(packed.mtl_buf()).cast::<AnyObject>()) };
                let s_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(scales.mtl_buf()).cast::<AnyObject>()) };
                let params = Ds41Mxfp4Params {
                    rows: rows as u32,
                    cols: cols as u32,
                    packed_cols: (cols / 2) as u32,
                    scale_cols: cols.div_ceil(32) as u32,
                    round_bf16: rb,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let grid = MtlSize {
                    width: rows.div_ceil(4),
                    height: 1,
                    depth: 1,
                };
                let tg = MtlSize {
                    width: 32,
                    height: 4,
                    depth: 1,
                };
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                    let _: () = msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                    let _: () = msg_send![enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                    let _: () = msg_send![enc, setBuffer: x_obj, offset: x_off, atIndex: 2usize];
                    let _: () = msg_send![enc, setBuffer: y_obj, offset: y_off, atIndex: 3usize];
                    let _: () = msg_send![
                        enc,
                        setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                        length: core::mem::size_of::<Ds41Mxfp4Params>(),
                        atIndex: 4usize
                    ];
                    let _: () =
                        msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
                }
            }
            Ds41ResidentLinearRef::Bf16 { data, rows, cols } => {
                let pso_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(&*rt.pso_bf16).cast::<AnyObject>()) };
                let w_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(data.mtl_buf()).cast::<AnyObject>()) };
                let params = Ds41Bf16Params {
                    rows: rows as u32,
                    cols: cols as u32,
                    round_bf16: rb,
                    _pad: 0,
                };
                let grid = MtlSize {
                    width: rows.div_ceil(4),
                    height: 1,
                    depth: 1,
                };
                let tg = MtlSize {
                    width: 32,
                    height: 4,
                    depth: 1,
                };
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                    let _: () = msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                    let _: () = msg_send![enc, setBuffer: x_obj, offset: x_off, atIndex: 1usize];
                    let _: () = msg_send![enc, setBuffer: y_obj, offset: y_off, atIndex: 2usize];
                    let _: () = msg_send![
                        enc,
                        setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                        length: core::mem::size_of::<Ds41Bf16Params>(),
                        atIndex: 3usize
                    ];
                    let _: () =
                        msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
                }
            }
            Ds41ResidentLinearRef::Ih4Swar {
                swar_words,
                scales,
                rows,
                cols,
                group_size,
                bits_per_4,
            } => {
                let pso_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(&*rt.pso_ih4).cast::<AnyObject>()) };
                let w_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(swar_words.mtl_buf()).cast::<AnyObject>()) };
                let s_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(scales.mtl_buf()).cast::<AnyObject>()) };
                let quads = cols / 4;
                let words_per_row = (quads * usize::from(bits_per_4)).div_ceil(32);
                let groups_per_row = cols.div_ceil(group_size.max(4));
                let params = Ds41Ih4Params {
                    rows: rows as u32,
                    cols: cols as u32,
                    group_size: group_size as u32,
                    bits_per_4: u32::from(bits_per_4),
                    words_per_row: words_per_row as u32,
                    groups_per_row: groups_per_row as u32,
                    round_bf16: rb,
                    _pad: 0,
                };
                let grid = MtlSize {
                    width: rows.div_ceil(4),
                    height: 1,
                    depth: 1,
                };
                let tg = MtlSize {
                    width: 32,
                    height: 4,
                    depth: 1,
                };
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                    let _: () = msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                    let _: () = msg_send![enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                    let _: () = msg_send![enc, setBuffer: x_obj, offset: x_off, atIndex: 2usize];
                    let _: () = msg_send![enc, setBuffer: y_obj, offset: y_off, atIndex: 3usize];
                    let _: () = msg_send![
                        enc,
                        setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                        length: core::mem::size_of::<Ds41Ih4Params>(),
                        atIndex: 4usize
                    ];
                    let _: () =
                        msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
                }
            }
        }
    }

    unsafe fn encode_act_quant_dispatch(
        enc: &AnyObject,
        rt: &Ds41MetalRuntime,
        in_buf: &ProtocolObject<dyn MTLBuffer>,
        in_off: usize,
        out_buf: &ProtocolObject<dyn MTLBuffer>,
        out_off: usize,
        len: usize,
    ) {
        let pso_obj: &AnyObject =
            unsafe { &*(core::ptr::from_ref(&*rt.pso_act_quant).cast::<AnyObject>()) };
        let in_obj: &AnyObject = unsafe { &*(core::ptr::from_ref(in_buf).cast::<AnyObject>()) };
        let out_obj: &AnyObject = unsafe { &*(core::ptr::from_ref(out_buf).cast::<AnyObject>()) };
        let params = Ds41ActQuantParams {
            len: len as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let grid = MtlSize {
            width: len.div_ceil(32),
            height: 1,
            depth: 1,
        };
        let tg = MtlSize {
            width: 32,
            height: 1,
            depth: 1,
        };
        unsafe {
            let _: () = msg_send![enc, setComputePipelineState: pso_obj];
            let _: () = msg_send![enc, setBuffer: in_obj, offset: in_off, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: out_obj, offset: out_off, atIndex: 1usize];
            let _: () = msg_send![
                enc,
                setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                length: core::mem::size_of::<Ds41ActQuantParams>(),
                atIndex: 2usize
            ];
            let _: () = msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
        }
    }

    /// Returns Apple Metal `recommendedMaxWorkingSetSize` in bytes if a Metal device is present.
    #[must_use]
    pub fn gpu_ds41_recommended_working_set_bytes() -> Option<usize> {
        let rt = ds41_runtime().ok()?;
        let bytes = rt.device.recommendedMaxWorkingSetSize();
        usize::try_from(bytes).ok()
    }

    /// Executes a single resident zero-copy GEMV on Apple Metal GPU using reusable scratch buffers.
    pub fn gpu_ds41_resident_gemv(
        w: Ds41ResidentLinearRef<'_>,
        x: &[f32],
        round_bf16: bool,
    ) -> CoreResult<Vec<f32>> {
        let rows = w.rows();
        let cols = w.cols();
        if rows == 0 || cols == 0 || x.len() != cols {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "gpu_ds41_resident_gemv",
                "resident GEMV shape mismatch",
            ));
        }
        let rt = ds41_runtime()?;
        let mut sc = rt.scratch.lock().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "gpu_ds41_resident_gemv",
                "Metal scratch mutex poisoned",
            )
        })?;
        let x_bytes = cols * 4;
        let y_bytes = rows * 4;
        ScratchSlot::ensure(&mut sc.x, &rt.device, x_bytes)?;
        ScratchSlot::ensure(&mut sc.x_q, &rt.device, x_bytes)?;
        ScratchSlot::ensure(&mut sc.y, &rt.device, y_bytes)?;
        let x_buf = &*sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
        let x_q_buf = &*sc.x_q.as_ref().ok_or(CoreError::InvalidLayout("x_q"))?.buf;
        let y_buf = &*sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;

        unsafe { write_f32_to_buf(x_buf, x) };
        let cmd_buf = rt.queue.commandBuffer().ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "gpu_ds41_resident_gemv",
                "failed allocating MTLCommandBuffer",
            )
        })?;
        unsafe {
            let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
            let enc: Retained<AnyObject> = msg_send![cmd_obj, computeCommandEncoder];
            let active_x = if w.needs_fp8_act_quant() {
                encode_act_quant_dispatch(&enc, rt, x_buf, 0, x_q_buf, 0, cols);
                x_q_buf
            } else {
                x_buf
            };
            encode_linear_dispatch(&enc, rt, w, active_x, 0, y_buf, 0, round_bf16);
            let _: () = msg_send![&*enc, endEncoding];
        }
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf)?;
        Ok(unsafe { read_f32_from_buf(y_buf, rows) })
    }

    /// Executes two independent resident projections sharing the same input `x` (e.g. `wq_a` + `wkv`)
    /// inside ONE single `MTLCommandBuffer`, quantizing `x` once on GPU.
    pub fn gpu_ds41_resident_gemv_pair(
        w1: Ds41ResidentLinearRef<'_>,
        w2: Ds41ResidentLinearRef<'_>,
        x: &[f32],
        round_bf16: bool,
    ) -> CoreResult<(Vec<f32>, Vec<f32>)> {
        let cols = x.len();
        if w1.cols() != cols || w2.cols() != cols || cols == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "gpu_ds41_resident_gemv_pair",
                "resident GEMV pair shape mismatch",
            ));
        }
        let r1 = w1.rows();
        let r2 = w2.rows();
        let rt = ds41_runtime()?;
        let mut sc = rt.scratch.lock().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "gpu_ds41_resident_gemv_pair",
                "Metal scratch mutex poisoned",
            )
        })?;
        ScratchSlot::ensure(&mut sc.x, &rt.device, cols * 4)?;
        ScratchSlot::ensure(&mut sc.x_q, &rt.device, cols * 4)?;
        ScratchSlot::ensure(&mut sc.y, &rt.device, r1 * 4)?;
        ScratchSlot::ensure(&mut sc.y2, &rt.device, r2 * 4)?;
        let x_buf = &*sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
        let x_q_buf = &*sc.x_q.as_ref().ok_or(CoreError::InvalidLayout("x_q"))?.buf;
        let y1_buf = &*sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
        let y2_buf = &*sc.y2.as_ref().ok_or(CoreError::InvalidLayout("y2"))?.buf;

        unsafe { write_f32_to_buf(x_buf, x) };
        let cmd_buf = rt.queue.commandBuffer().ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "gpu_ds41_resident_gemv_pair",
                "failed allocating MTLCommandBuffer",
            )
        })?;
        unsafe {
            let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
            let enc: Retained<AnyObject> = msg_send![cmd_obj, computeCommandEncoder];
            if w1.needs_fp8_act_quant() || w2.needs_fp8_act_quant() {
                encode_act_quant_dispatch(&enc, rt, x_buf, 0, x_q_buf, 0, cols);
            }
            let x1 = if w1.needs_fp8_act_quant() {
                x_q_buf
            } else {
                x_buf
            };
            let x2 = if w2.needs_fp8_act_quant() {
                x_q_buf
            } else {
                x_buf
            };
            encode_linear_dispatch(&enc, rt, w1, x1, 0, y1_buf, 0, round_bf16);
            encode_linear_dispatch(&enc, rt, w2, x2, 0, y2_buf, 0, round_bf16);
            let _: () = msg_send![&*enc, endEncoding];
        }
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf)?;
        Ok(unsafe { (read_f32_from_buf(y1_buf, r1), read_f32_from_buf(y2_buf, r2)) })
    }

    /// Executes `act_quant(x) -> (wq_a, wkv) -> rmsnorm(q_norm) -> [act_quant] -> wq_b` in
    /// **ONE SINGLE `MTLCommandBuffer`**, returning `(qr, q_flat, kv_raw)`!
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn gpu_ds41_resident_qkv_fused(
        wq_a: Ds41ResidentLinearRef<'_>,
        q_norm: &[f32],
        rms_eps: f64,
        wq_b: Ds41ResidentLinearRef<'_>,
        wkv: Ds41ResidentLinearRef<'_>,
        x: &[f32],
    ) -> CoreResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let cols = x.len();
        let q_rank = wq_a.rows();
        let q_out_len = wq_b.rows();
        let kv_len = wkv.rows();
        if cols == 0
            || wq_a.cols() != cols
            || wkv.cols() != cols
            || q_norm.len() != q_rank
            || wq_b.cols() != q_rank
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "gpu_ds41_resident_qkv_fused",
                "QKV fused shape mismatch",
            ));
        }
        let rt = ds41_runtime()?;
        let mut sc = rt.scratch.lock().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "gpu_ds41_resident_qkv_fused",
                "Metal scratch mutex poisoned",
            )
        })?;
        ScratchSlot::ensure(&mut sc.x, &rt.device, cols * 4)?;
        ScratchSlot::ensure(&mut sc.x_q, &rt.device, cols * 4)?;
        ScratchSlot::ensure(&mut sc.y, &rt.device, q_rank * 4)?;
        ScratchSlot::ensure(&mut sc.y2, &rt.device, kv_len * 4)?;
        ScratchSlot::ensure(&mut sc.q_norm_w, &rt.device, q_rank * 4)?;
        ScratchSlot::ensure(&mut sc.mid, &rt.device, q_rank * 4)?;
        ScratchSlot::ensure(&mut sc.mid_q, &rt.device, q_rank * 4)?;
        ScratchSlot::ensure(&mut sc.q_out, &rt.device, q_out_len * 4)?;

        let x_buf = &*sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
        let x_q_buf = &*sc.x_q.as_ref().ok_or(CoreError::InvalidLayout("x_q"))?.buf;
        let qr_raw_buf = &*sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
        let kv_raw_buf = &*sc.y2.as_ref().ok_or(CoreError::InvalidLayout("y2"))?.buf;
        let qn_buf = &*sc
            .q_norm_w
            .as_ref()
            .ok_or(CoreError::InvalidLayout("q_norm_w"))?
            .buf;
        let qr_buf = &*sc.mid.as_ref().ok_or(CoreError::InvalidLayout("mid"))?.buf;
        let qr_q_buf = &*sc
            .mid_q
            .as_ref()
            .ok_or(CoreError::InvalidLayout("mid_q"))?
            .buf;
        let q_out_buf = &*sc
            .q_out
            .as_ref()
            .ok_or(CoreError::InvalidLayout("q_out"))?
            .buf;

        unsafe {
            write_f32_to_buf(x_buf, x);
            write_f32_to_buf(qn_buf, q_norm);
        }
        let cmd_buf = rt.queue.commandBuffer().ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "gpu_ds41_resident_qkv_fused",
                "failed allocating MTLCommandBuffer",
            )
        })?;
        unsafe {
            let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
            let enc: Retained<AnyObject> = msg_send![cmd_obj, computeCommandEncoder];

            if wq_a.needs_fp8_act_quant() || wkv.needs_fp8_act_quant() {
                encode_act_quant_dispatch(&enc, rt, x_buf, 0, x_q_buf, 0, cols);
            }
            let x_a = if wq_a.needs_fp8_act_quant() {
                x_q_buf
            } else {
                x_buf
            };
            let x_kv = if wkv.needs_fp8_act_quant() {
                x_q_buf
            } else {
                x_buf
            };
            encode_linear_dispatch(&enc, rt, wq_a, x_a, 0, qr_raw_buf, 0, true);
            encode_linear_dispatch(&enc, rt, wkv, x_kv, 0, kv_raw_buf, 0, true);

            let pso_rms: &AnyObject = &*(core::ptr::from_ref(&*rt.pso_rmsnorm).cast::<AnyObject>());
            let in_obj: &AnyObject = &*(core::ptr::from_ref(qr_raw_buf).cast::<AnyObject>());
            let w_obj: &AnyObject = &*(core::ptr::from_ref(qn_buf).cast::<AnyObject>());
            let out_obj: &AnyObject = &*(core::ptr::from_ref(qr_buf).cast::<AnyObject>());
            let rms_params = Ds41RmsNormParams {
                len: q_rank as u32,
                eps: rms_eps as f32,
                _pad0: 0,
                _pad1: 0,
            };
            let grid_rms = MtlSize {
                width: 1,
                height: 1,
                depth: 1,
            };
            let tg_rms = MtlSize {
                width: 256,
                height: 1,
                depth: 1,
            };
            let _: () = msg_send![&*enc, setComputePipelineState: pso_rms];
            let _: () = msg_send![&*enc, setBuffer: in_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![&*enc, setBuffer: w_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![&*enc, setBuffer: out_obj, offset: 0usize, atIndex: 2usize];
            let _: () = msg_send![
                &*enc,
                setBytes: core::ptr::from_ref(&rms_params).cast::<c_void>(),
                length: core::mem::size_of::<Ds41RmsNormParams>(),
                atIndex: 3usize
            ];
            let _: () =
                msg_send![&*enc, dispatchThreadgroups: grid_rms, threadsPerThreadgroup: tg_rms];

            let x_b = if wq_b.needs_fp8_act_quant() {
                encode_act_quant_dispatch(&enc, rt, qr_buf, 0, qr_q_buf, 0, q_rank);
                qr_q_buf
            } else {
                qr_buf
            };
            encode_linear_dispatch(&enc, rt, wq_b, x_b, 0, q_out_buf, 0, true);
            let _: () = msg_send![&*enc, endEncoding];
        }
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf)?;
        Ok(unsafe {
            (
                read_f32_from_buf(qr_buf, q_rank),
                read_f32_from_buf(q_out_buf, q_out_len),
                read_f32_from_buf(kv_raw_buf, kv_len),
            )
        })
    }

    /// Executes `act_quant(o_flat) -> grouped wo_a -> [act_quant] -> wo_b` in ONE single
    /// `MTLCommandBuffer` directly from resident UMA buffers.
    pub fn gpu_ds41_resident_wo_ab(
        wo_a: Ds41ResidentLinearRef<'_>,
        o_groups: usize,
        o_rank: usize,
        group_in: usize,
        wo_b: Ds41ResidentLinearRef<'_>,
        o_flat_raw: &[f32],
    ) -> CoreResult<Vec<f32>> {
        let mid_len = o_groups.saturating_mul(o_rank);
        let in_len = o_groups.saturating_mul(group_in);
        let out_len = wo_b.rows();
        if o_flat_raw.len() != in_len || wo_b.cols() != mid_len || mid_len == 0 || out_len == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "gpu_ds41_resident_wo_ab",
                "wo_a/wo_b shape mismatch",
            ));
        }
        let rt = ds41_runtime()?;
        let mut sc = rt.scratch.lock().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "gpu_ds41_resident_wo_ab",
                "Metal scratch mutex poisoned",
            )
        })?;
        ScratchSlot::ensure(&mut sc.x, &rt.device, in_len * 4)?;
        ScratchSlot::ensure(&mut sc.x_q, &rt.device, in_len * 4)?;
        ScratchSlot::ensure(&mut sc.mid, &rt.device, mid_len * 4)?;
        ScratchSlot::ensure(&mut sc.mid_q, &rt.device, mid_len * 4)?;
        ScratchSlot::ensure(&mut sc.y, &rt.device, out_len * 4)?;

        let x_buf = &*sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
        let x_q_buf = &*sc.x_q.as_ref().ok_or(CoreError::InvalidLayout("x_q"))?.buf;
        let mid_buf = &*sc.mid.as_ref().ok_or(CoreError::InvalidLayout("mid"))?.buf;
        let mid_q_buf = &*sc
            .mid_q
            .as_ref()
            .ok_or(CoreError::InvalidLayout("mid_q"))?
            .buf;
        let y_buf = &*sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;

        unsafe { write_f32_to_buf(x_buf, o_flat_raw) };
        let cmd_buf = rt.queue.commandBuffer().ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "gpu_ds41_resident_wo_ab",
                "failed allocating MTLCommandBuffer",
            )
        })?;
        unsafe {
            let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
            let enc: Retained<AnyObject> = msg_send![cmd_obj, computeCommandEncoder];

            // 1. Dynamic FP8 UE8M0 act_quant on `o_flat` (matches `model.py` L783).
            encode_act_quant_dispatch(&enc, rt, x_buf, 0, x_q_buf, 0, in_len);

            // 2. Block-diagonal `wo_a` (`[o_groups * o_rank, group_in]`, BF16-rounded output).
            let x_q_obj: &AnyObject = &*(core::ptr::from_ref(x_q_buf).cast::<AnyObject>());
            let mid_obj: &AnyObject = &*(core::ptr::from_ref(mid_buf).cast::<AnyObject>());
            let grid_a = MtlSize {
                width: mid_len.div_ceil(4),
                height: 1,
                depth: 1,
            };
            let tg_a = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            match wo_a {
                Ds41ResidentLinearRef::Fp8Block32 {
                    weights, scales, ..
                } => {
                    let pso_obj: &AnyObject =
                        &*(core::ptr::from_ref(&*rt.pso_wo_a_fp8).cast::<AnyObject>());
                    let w_obj: &AnyObject =
                        &*(core::ptr::from_ref(weights.mtl_buf()).cast::<AnyObject>());
                    let s_obj: &AnyObject =
                        &*(core::ptr::from_ref(scales.mtl_buf()).cast::<AnyObject>());
                    let params = Ds41WoAFp8Params {
                        o_groups: o_groups as u32,
                        o_rank: o_rank as u32,
                        group_in: group_in as u32,
                        scale_cols: group_in.div_ceil(32) as u32,
                    };
                    let _: () = msg_send![&*enc, setComputePipelineState: pso_obj];
                    let _: () = msg_send![&*enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                    let _: () = msg_send![&*enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                    let _: () =
                        msg_send![&*enc, setBuffer: x_q_obj, offset: 0usize, atIndex: 2usize];
                    let _: () =
                        msg_send![&*enc, setBuffer: mid_obj, offset: 0usize, atIndex: 3usize];
                    let _: () = msg_send![
                        &*enc,
                        setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                        length: core::mem::size_of::<Ds41WoAFp8Params>(),
                        atIndex: 4usize
                    ];
                    let _: () =
                        msg_send![&*enc, dispatchThreadgroups: grid_a, threadsPerThreadgroup: tg_a];
                }
                Ds41ResidentLinearRef::Bf16 { data, .. } => {
                    let pso_obj: &AnyObject =
                        &*(core::ptr::from_ref(&*rt.pso_wo_a_bf16).cast::<AnyObject>());
                    let w_obj: &AnyObject =
                        &*(core::ptr::from_ref(data.mtl_buf()).cast::<AnyObject>());
                    let params = Ds41WoABf16Params {
                        o_groups: o_groups as u32,
                        o_rank: o_rank as u32,
                        group_in: group_in as u32,
                        _pad: 0,
                    };
                    let _: () = msg_send![&*enc, setComputePipelineState: pso_obj];
                    let _: () = msg_send![&*enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                    let _: () =
                        msg_send![&*enc, setBuffer: x_q_obj, offset: 0usize, atIndex: 1usize];
                    let _: () =
                        msg_send![&*enc, setBuffer: mid_obj, offset: 0usize, atIndex: 2usize];
                    let _: () = msg_send![
                        &*enc,
                        setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                        length: core::mem::size_of::<Ds41WoABf16Params>(),
                        atIndex: 3usize
                    ];
                    let _: () =
                        msg_send![&*enc, dispatchThreadgroups: grid_a, threadsPerThreadgroup: tg_a];
                }
                Ds41ResidentLinearRef::Ih4Swar {
                    swar_words,
                    scales,
                    group_size,
                    bits_per_4,
                    ..
                } => {
                    let pso_obj: &AnyObject =
                        &*(core::ptr::from_ref(&*rt.pso_wo_a_ih4).cast::<AnyObject>());
                    let w_obj: &AnyObject =
                        &*(core::ptr::from_ref(swar_words.mtl_buf()).cast::<AnyObject>());
                    let s_obj: &AnyObject =
                        &*(core::ptr::from_ref(scales.mtl_buf()).cast::<AnyObject>());
                    let quads = group_in / 4;
                    let words_per_row = (quads * usize::from(bits_per_4)).div_ceil(32);
                    let groups_per_row = group_in.div_ceil(group_size.max(4));
                    let params = Ds41WoAIh4Params {
                        o_groups: o_groups as u32,
                        o_rank: o_rank as u32,
                        group_in: group_in as u32,
                        group_size: group_size as u32,
                        bits_per_4: u32::from(bits_per_4),
                        words_per_row: words_per_row as u32,
                        groups_per_row: groups_per_row as u32,
                        _pad: 0,
                    };
                    let _: () = msg_send![&*enc, setComputePipelineState: pso_obj];
                    let _: () = msg_send![&*enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                    let _: () = msg_send![&*enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                    let _: () =
                        msg_send![&*enc, setBuffer: x_q_obj, offset: 0usize, atIndex: 2usize];
                    let _: () =
                        msg_send![&*enc, setBuffer: mid_obj, offset: 0usize, atIndex: 3usize];
                    let _: () = msg_send![
                        &*enc,
                        setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                        length: core::mem::size_of::<Ds41WoAIh4Params>(),
                        atIndex: 4usize
                    ];
                    let _: () =
                        msg_send![&*enc, dispatchThreadgroups: grid_a, threadsPerThreadgroup: tg_a];
                }
                Ds41ResidentLinearRef::Mxfp4 { .. } => {
                    let _: () = msg_send![&*enc, endEncoding];
                    return Err(CoreError::quant(
                        QuantErrorCode::UnknownFormat,
                        "gpu_ds41_resident_wo_ab",
                        "MXFP4 wo_a not supported",
                    ));
                }
            }

            // 3. Optional act_quant + `wo_b` projection (BF16-rounded output).
            let active_mid = if wo_b.needs_fp8_act_quant() {
                encode_act_quant_dispatch(&enc, rt, mid_buf, 0, mid_q_buf, 0, mid_len);
                mid_q_buf
            } else {
                mid_buf
            };
            encode_linear_dispatch(&enc, rt, wo_b, active_mid, 0, y_buf, 0, true);
            let _: () = msg_send![&*enc, endEncoding];
        }
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf)?;
        Ok(unsafe { read_f32_from_buf(y_buf, out_len) })
    }

    /// Executes 64-head zero-barrier GPU Sparse Attention (`WindowKv` + packed 1M FP4 `CompKv` +
    /// `AttnSink` + inverse RoPE) fused directly with `act_quant -> wo_a -> [act_quant] -> wo_b`
    /// in **ONE SINGLE `MTLCommandBuffer`** (used by `kv_source`/`index_source` layers `L2, L8, ...`).
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_ds41_resident_sparse_attn_wo_ab(
        q_flat: &[f32],
        window_kv: &Ds41SharedBuffer,
        win_valid: usize,
        comp_packed: Option<&Ds41SharedBuffer>,
        comp_scales: Option<&Ds41SharedBuffer>,
        comp_idxs: &[i32],
        comp_offset: i32,
        comp_len: usize,
        attn_sink: &Ds41SharedBuffer,
        rope_sincos: &[(f32, f32)],
        n_heads: usize,
        head_dim: usize,
        wo_a: Ds41ResidentLinearRef<'_>,
        o_groups: usize,
        o_rank: usize,
        group_in: usize,
        wo_b: Ds41ResidentLinearRef<'_>,
    ) -> CoreResult<Vec<f32>> {
        let o_flat_len = n_heads * head_dim;
        let mid_len = o_groups * o_rank;
        let out_len = wo_b.rows();
        if q_flat.len() != o_flat_len || head_dim > 512 || wo_b.cols() != mid_len {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "gpu_ds41_resident_sparse_attn_wo_ab",
                "sparse attention + wo_ab shape mismatch",
            ));
        }
        let rt = ds41_runtime()?;
        let mut sc = rt.scratch.lock().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "gpu_ds41_resident_sparse_attn_wo_ab",
                "Metal scratch mutex poisoned",
            )
        })?;
        ScratchSlot::ensure(&mut sc.q_out, &rt.device, o_flat_len * 4)?;
        ScratchSlot::ensure(&mut sc.pipe_o_flat, &rt.device, o_flat_len * 4)?;
        ScratchSlot::ensure(&mut sc.pipe_o_flat_q, &rt.device, o_flat_len * 4)?;
        ScratchSlot::ensure(
            &mut sc.pipe_sincos,
            &rt.device,
            rope_sincos.len().max(16) * 8,
        )?;
        ScratchSlot::ensure(
            &mut sc.pipe_comp_idxs,
            &rt.device,
            comp_idxs.len().max(16) * 4,
        )?;
        ScratchSlot::ensure(&mut sc.pipe_dummy, &rt.device, 64)?;
        ScratchSlot::ensure(&mut sc.mid, &rt.device, mid_len * 4)?;
        ScratchSlot::ensure(&mut sc.mid_q, &rt.device, mid_len * 4)?;
        ScratchSlot::ensure(&mut sc.y, &rt.device, out_len * 4)?;

        let q_buf = &*sc
            .q_out
            .as_ref()
            .ok_or(CoreError::InvalidLayout("q_out"))?
            .buf;
        let o_buf = &*sc
            .pipe_o_flat
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_o_flat"))?
            .buf;
        let o_q_buf = &*sc
            .pipe_o_flat_q
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_o_flat_q"))?
            .buf;
        let sc_buf = &*sc
            .pipe_sincos
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_sincos"))?
            .buf;
        let ci_buf = &*sc
            .pipe_comp_idxs
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_comp_idxs"))?
            .buf;
        let dummy_buf = &*sc
            .pipe_dummy
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_dummy"))?
            .buf;
        let mid_buf = &*sc.mid.as_ref().ok_or(CoreError::InvalidLayout("mid"))?.buf;
        let mid_q_buf = &*sc
            .mid_q
            .as_ref()
            .ok_or(CoreError::InvalidLayout("mid_q"))?
            .buf;
        let y_buf = &*sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;

        unsafe {
            write_f32_to_buf(q_buf, q_flat);
            if !rope_sincos.is_empty() {
                let dst = sc_buf.contents().as_ptr().cast::<f32>();
                for (i, &(s, c)) in rope_sincos.iter().enumerate() {
                    *dst.add(i * 2) = s;
                    *dst.add(i * 2 + 1) = c;
                }
            }
            if !comp_idxs.is_empty() {
                core::ptr::copy_nonoverlapping(
                    comp_idxs.as_ptr(),
                    ci_buf.contents().as_ptr().cast::<i32>(),
                    comp_idxs.len(),
                );
            }
        }

        let cmd_buf = rt.queue.commandBuffer().ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "gpu_ds41_resident_sparse_attn_wo_ab",
                "failed allocating MTLCommandBuffer",
            )
        })?;
        unsafe {
            let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
            let enc: Retained<AnyObject> = msg_send![cmd_obj, computeCommandEncoder];

            let q_obj: &AnyObject = &*(core::ptr::from_ref(q_buf).cast::<AnyObject>());
            let wkv_obj: &AnyObject =
                &*(core::ptr::from_ref(window_kv.mtl_buf()).cast::<AnyObject>());
            let cp_obj: &AnyObject = match comp_packed {
                Some(b) => &*(core::ptr::from_ref(b.mtl_buf()).cast::<AnyObject>()),
                None => &*(core::ptr::from_ref(dummy_buf).cast::<AnyObject>()),
            };
            let cs_obj: &AnyObject = match comp_scales {
                Some(b) => &*(core::ptr::from_ref(b.mtl_buf()).cast::<AnyObject>()),
                None => &*(core::ptr::from_ref(dummy_buf).cast::<AnyObject>()),
            };
            let ci_obj: &AnyObject = &*(core::ptr::from_ref(ci_buf).cast::<AnyObject>());
            let sink_obj: &AnyObject =
                &*(core::ptr::from_ref(attn_sink.mtl_buf()).cast::<AnyObject>());
            let sc_obj: &AnyObject = &*(core::ptr::from_ref(sc_buf).cast::<AnyObject>());
            let o_obj: &AnyObject = &*(core::ptr::from_ref(o_buf).cast::<AnyObject>());
            let o_q_obj: &AnyObject = &*(core::ptr::from_ref(o_q_buf).cast::<AnyObject>());
            let mid_obj: &AnyObject = &*(core::ptr::from_ref(mid_buf).cast::<AnyObject>());

            // 1. Zero-barrier 64-head GPU Sparse Attention + Inverse RoPE -> `o_buf`.
            let sa_p = Ds41SparseAttnParams {
                n_heads: n_heads as u32,
                head_dim: head_dim as u32,
                win_valid: win_valid as u32,
                n_comp: comp_idxs.len() as u32,
                comp_offset,
                comp_len: comp_len as u32,
                half_rd: rope_sincos.len() as u32,
                scale: (head_dim as f32).sqrt().recip(),
            };
            let pso_sa: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_sparse_attn).cast::<AnyObject>());
            let _: () = msg_send![&*enc, setComputePipelineState: pso_sa];
            let _: () = msg_send![&*enc, setBuffer: q_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![&*enc, setBuffer: wkv_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![&*enc, setBuffer: cp_obj, offset: 0usize, atIndex: 2usize];
            let _: () = msg_send![&*enc, setBuffer: cs_obj, offset: 0usize, atIndex: 3usize];
            let _: () = msg_send![&*enc, setBuffer: ci_obj, offset: 0usize, atIndex: 4usize];
            let _: () = msg_send![&*enc, setBuffer: sink_obj, offset: 0usize, atIndex: 5usize];
            let _: () = msg_send![&*enc, setBuffer: sc_obj, offset: 0usize, atIndex: 6usize];
            let _: () = msg_send![&*enc, setBuffer: o_obj, offset: 0usize, atIndex: 7usize];
            let _: () = msg_send![
                &*enc,
                setBytes: core::ptr::from_ref(&sa_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41SparseAttnParams>(),
                atIndex: 8usize
            ];
            let _: () = msg_send![
                &*enc,
                dispatchThreadgroups: MtlSize { width: n_heads, height: 1, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
            ];

            // 2. `act_quant(o_buf) -> grouped wo_a -> [act_quant] -> wo_b -> y_buf`.
            encode_act_quant_dispatch(&enc, rt, o_buf, 0, o_q_buf, 0, o_flat_len);
            let grid_a = MtlSize {
                width: mid_len.div_ceil(4),
                height: 1,
                depth: 1,
            };
            let tg_a = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            match wo_a {
                Ds41ResidentLinearRef::Fp8Block32 {
                    weights, scales, ..
                } => {
                    let pso_obj: &AnyObject =
                        &*(core::ptr::from_ref(&*rt.pso_wo_a_fp8).cast::<AnyObject>());
                    let w_obj: &AnyObject =
                        &*(core::ptr::from_ref(weights.mtl_buf()).cast::<AnyObject>());
                    let s_obj: &AnyObject =
                        &*(core::ptr::from_ref(scales.mtl_buf()).cast::<AnyObject>());
                    let params = Ds41WoAFp8Params {
                        o_groups: o_groups as u32,
                        o_rank: o_rank as u32,
                        group_in: group_in as u32,
                        scale_cols: group_in.div_ceil(32) as u32,
                    };
                    let _: () = msg_send![&*enc, setComputePipelineState: pso_obj];
                    let _: () = msg_send![&*enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                    let _: () = msg_send![&*enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                    let _: () =
                        msg_send![&*enc, setBuffer: o_q_obj, offset: 0usize, atIndex: 2usize];
                    let _: () =
                        msg_send![&*enc, setBuffer: mid_obj, offset: 0usize, atIndex: 3usize];
                    let _: () = msg_send![
                        &*enc,
                        setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                        length: core::mem::size_of::<Ds41WoAFp8Params>(),
                        atIndex: 4usize
                    ];
                    let _: () =
                        msg_send![&*enc, dispatchThreadgroups: grid_a, threadsPerThreadgroup: tg_a];
                }
                Ds41ResidentLinearRef::Bf16 { data, .. } => {
                    let pso_obj: &AnyObject =
                        &*(core::ptr::from_ref(&*rt.pso_wo_a_bf16).cast::<AnyObject>());
                    let w_obj: &AnyObject =
                        &*(core::ptr::from_ref(data.mtl_buf()).cast::<AnyObject>());
                    let params = Ds41WoABf16Params {
                        o_groups: o_groups as u32,
                        o_rank: o_rank as u32,
                        group_in: group_in as u32,
                        _pad: 0,
                    };
                    let _: () = msg_send![&*enc, setComputePipelineState: pso_obj];
                    let _: () = msg_send![&*enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                    let _: () =
                        msg_send![&*enc, setBuffer: o_q_obj, offset: 0usize, atIndex: 1usize];
                    let _: () =
                        msg_send![&*enc, setBuffer: mid_obj, offset: 0usize, atIndex: 2usize];
                    let _: () = msg_send![
                        &*enc,
                        setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                        length: core::mem::size_of::<Ds41WoABf16Params>(),
                        atIndex: 3usize
                    ];
                    let _: () =
                        msg_send![&*enc, dispatchThreadgroups: grid_a, threadsPerThreadgroup: tg_a];
                }
                Ds41ResidentLinearRef::Ih4Swar {
                    swar_words,
                    scales,
                    group_size,
                    bits_per_4,
                    ..
                } => {
                    let pso_obj: &AnyObject =
                        &*(core::ptr::from_ref(&*rt.pso_wo_a_ih4).cast::<AnyObject>());
                    let w_obj: &AnyObject =
                        &*(core::ptr::from_ref(swar_words.mtl_buf()).cast::<AnyObject>());
                    let s_obj: &AnyObject =
                        &*(core::ptr::from_ref(scales.mtl_buf()).cast::<AnyObject>());
                    let quads = group_in / 4;
                    let params = Ds41WoAIh4Params {
                        o_groups: o_groups as u32,
                        o_rank: o_rank as u32,
                        group_in: group_in as u32,
                        group_size: group_size as u32,
                        bits_per_4: u32::from(bits_per_4),
                        words_per_row: (quads * usize::from(bits_per_4)).div_ceil(32) as u32,
                        groups_per_row: group_in.div_ceil(group_size.max(4)) as u32,
                        _pad: 0,
                    };
                    let _: () = msg_send![&*enc, setComputePipelineState: pso_obj];
                    let _: () = msg_send![&*enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                    let _: () = msg_send![&*enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                    let _: () =
                        msg_send![&*enc, setBuffer: o_q_obj, offset: 0usize, atIndex: 2usize];
                    let _: () =
                        msg_send![&*enc, setBuffer: mid_obj, offset: 0usize, atIndex: 3usize];
                    let _: () = msg_send![
                        &*enc,
                        setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                        length: core::mem::size_of::<Ds41WoAIh4Params>(),
                        atIndex: 4usize
                    ];
                    let _: () =
                        msg_send![&*enc, dispatchThreadgroups: grid_a, threadsPerThreadgroup: tg_a];
                }
                Ds41ResidentLinearRef::Mxfp4 { .. } => {
                    let _: () = msg_send![&*enc, endEncoding];
                    return Err(CoreError::quant(
                        QuantErrorCode::UnknownFormat,
                        "gpu_ds41_resident_sparse_attn_wo_ab",
                        "MXFP4 wo_a not supported",
                    ));
                }
            }
            let active_mid = if wo_b.needs_fp8_act_quant() {
                encode_act_quant_dispatch(&enc, rt, mid_buf, 0, mid_q_buf, 0, mid_len);
                mid_q_buf
            } else {
                mid_buf
            };
            encode_linear_dispatch(&enc, rt, wo_b, active_mid, 0, y_buf, 0, true);
            let _: () = msg_send![&*enc, endEncoding];
        }
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf)?;
        Ok(unsafe { read_f32_from_buf(y_buf, out_len) })
    }

    /// Executes ALL top-k routed experts AND the shared expert (`21` GEMVs + `7` fused
    /// SwiGLU/act_quant kernels + final BF16 accumulate) in **ONE SINGLE `MTLCommandBuffer`**!
    pub fn gpu_ds41_resident_moe_fused(
        x_raw: &[f32],
        routed: &[Ds41ResidentExpertRef<'_>],
        shared: Ds41ResidentExpertRef<'_>,
        swiglu_limit: f32,
    ) -> CoreResult<Vec<f32>> {
        let dim = x_raw.len();
        if dim == 0 || shared.w2.rows() != dim {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "gpu_ds41_resident_moe_fused",
                "MoE fused shape mismatch",
            ));
        }
        let n_routed = routed.len();
        let total_experts = n_routed + 1;
        let max_inter = routed
            .iter()
            .map(|e| e.w1.rows())
            .chain(core::iter::once(shared.w1.rows()))
            .max()
            .unwrap_or(0);
        if max_inter == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "gpu_ds41_resident_moe_fused",
                "empty MoE expert intermediate dimension",
            ));
        }

        let rt = ds41_runtime()?;
        let mut sc = rt.scratch.lock().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "gpu_ds41_resident_moe_fused",
                "Metal scratch mutex poisoned",
            )
        })?;
        let inter_stride = max_inter.next_multiple_of(64) * 4;
        let out_stride = dim * 4;
        ScratchSlot::ensure(&mut sc.x, &rt.device, dim * 4)?;
        ScratchSlot::ensure(&mut sc.x_q, &rt.device, dim * 4)?;
        ScratchSlot::ensure(&mut sc.moe_gate, &rt.device, total_experts * inter_stride)?;
        ScratchSlot::ensure(&mut sc.moe_up, &rt.device, total_experts * inter_stride)?;
        ScratchSlot::ensure(&mut sc.moe_act, &rt.device, total_experts * inter_stride)?;
        ScratchSlot::ensure(&mut sc.moe_outs, &rt.device, total_experts * out_stride)?;
        ScratchSlot::ensure(&mut sc.y, &rt.device, out_stride)?;

        let x_buf = &*sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
        let x_q_buf = &*sc.x_q.as_ref().ok_or(CoreError::InvalidLayout("x_q"))?.buf;
        let gate_buf = &*sc
            .moe_gate
            .as_ref()
            .ok_or(CoreError::InvalidLayout("moe_gate"))?
            .buf;
        let up_buf = &*sc
            .moe_up
            .as_ref()
            .ok_or(CoreError::InvalidLayout("moe_up"))?
            .buf;
        let act_buf = &*sc
            .moe_act
            .as_ref()
            .ok_or(CoreError::InvalidLayout("moe_act"))?
            .buf;
        let outs_buf = &*sc
            .moe_outs
            .as_ref()
            .ok_or(CoreError::InvalidLayout("moe_outs"))?
            .buf;
        let y_buf = &*sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;

        unsafe { write_f32_to_buf(x_buf, x_raw) };
        let cmd_buf = rt.queue.commandBuffer().ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "gpu_ds41_resident_moe_fused",
                "failed allocating MTLCommandBuffer",
            )
        })?;

        unsafe {
            let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
            let enc: Retained<AnyObject> = msg_send![cmd_obj, computeCommandEncoder];

            // 1. Quantize `x` ONCE for all FP8/MXFP4 experts!
            let any_needs_aq = routed
                .iter()
                .chain(core::iter::once(&shared))
                .any(|e| e.w1.needs_fp8_act_quant() || e.w3.needs_fp8_act_quant());
            if any_needs_aq {
                encode_act_quant_dispatch(&enc, rt, x_buf, 0, x_q_buf, 0, dim);
            }

            let gate_obj: &AnyObject = &*(core::ptr::from_ref(gate_buf).cast::<AnyObject>());
            let up_obj: &AnyObject = &*(core::ptr::from_ref(up_buf).cast::<AnyObject>());
            let act_obj: &AnyObject = &*(core::ptr::from_ref(act_buf).cast::<AnyObject>());
            let pso_swiglu: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_swiglu_aq).cast::<AnyObject>());

            // 2. Phase 1: ALL `w1` + ALL `w3` GEMVs across routed + shared (zero intra-phase hazards!).
            for (slot_idx, exp) in routed.iter().chain(core::iter::once(&shared)).enumerate() {
                let inter_off = slot_idx * inter_stride;
                let x_for_w1 = if exp.w1.needs_fp8_act_quant() {
                    x_q_buf
                } else {
                    x_buf
                };
                let x_for_w3 = if exp.w3.needs_fp8_act_quant() {
                    x_q_buf
                } else {
                    x_buf
                };
                encode_linear_dispatch(&enc, rt, exp.w1, x_for_w1, 0, gate_buf, inter_off, true);
                encode_linear_dispatch(&enc, rt, exp.w3, x_for_w3, 0, up_buf, inter_off, true);
            }

            // 3. Phase 2: ALL fused `SwiGLU + act_quant` dispatches.
            let _: () = msg_send![&*enc, setComputePipelineState: pso_swiglu];
            for (slot_idx, exp) in routed.iter().chain(core::iter::once(&shared)).enumerate() {
                let inter_off = slot_idx * inter_stride;
                let inter_len = exp.w1.rows();
                let sg_params = Ds41SwiGluParams {
                    len: inter_len as u32,
                    limit: swiglu_limit,
                    route_weight: exp.route_weight,
                    do_act_quant: u32::from(exp.w2.needs_fp8_act_quant()),
                };
                let grid_sg = MtlSize {
                    width: inter_len.div_ceil(32),
                    height: 1,
                    depth: 1,
                };
                let tg_sg = MtlSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                };
                let _: () =
                    msg_send![&*enc, setBuffer: gate_obj, offset: inter_off, atIndex: 0usize];
                let _: () = msg_send![&*enc, setBuffer: up_obj, offset: inter_off, atIndex: 1usize];
                let _: () =
                    msg_send![&*enc, setBuffer: act_obj, offset: inter_off, atIndex: 2usize];
                let _: () = msg_send![
                    &*enc,
                    setBytes: core::ptr::from_ref(&sg_params).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41SwiGluParams>(),
                    atIndex: 3usize
                ];
                let _: () =
                    msg_send![&*enc, dispatchThreadgroups: grid_sg, threadsPerThreadgroup: tg_sg];
            }

            // 4. Phase 3: ALL `w2` GEMVs across routed + shared (zero intra-phase hazards!).
            for (slot_idx, exp) in routed.iter().chain(core::iter::once(&shared)).enumerate() {
                let inter_off = slot_idx * inter_stride;
                let out_off = slot_idx * out_stride;
                encode_linear_dispatch(
                    &enc, rt, exp.w2, act_buf, inter_off, outs_buf, out_off, true,
                );
            }

            // 3. Final accumulate (`sum(routed) + shared`, rounded to BF16).
            let pso_acc: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_moe_accum).cast::<AnyObject>());
            let outs_obj: &AnyObject = &*(core::ptr::from_ref(outs_buf).cast::<AnyObject>());
            let y_obj: &AnyObject = &*(core::ptr::from_ref(y_buf).cast::<AnyObject>());
            let acc_params = Ds41MoeAccumParams {
                dim: dim as u32,
                n_routed: n_routed as u32,
                _pad0: 0,
                _pad1: 0,
            };
            let grid_acc = MtlSize {
                width: dim.div_ceil(256),
                height: 1,
                depth: 1,
            };
            let tg_acc = MtlSize {
                width: 256,
                height: 1,
                depth: 1,
            };
            let _: () = msg_send![&*enc, setComputePipelineState: pso_acc];
            let _: () = msg_send![&*enc, setBuffer: outs_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![&*enc, setBuffer: y_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![
                &*enc,
                setBytes: core::ptr::from_ref(&acc_params).cast::<c_void>(),
                length: core::mem::size_of::<Ds41MoeAccumParams>(),
                atIndex: 2usize
            ];
            let _: () =
                msg_send![&*enc, dispatchThreadgroups: grid_acc, threadsPerThreadgroup: tg_acc];

            let _: () = msg_send![&*enc, endEncoding];
        }
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf)?;
        Ok(unsafe { read_f32_from_buf(y_buf, dim) })
    }

    /// 1M-context Metal GPU Indexer scorer reading packed FP4+UE8M0 `K` buffers directly.
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_ds41_indexer_score_fp4(
        k_packed: &Ds41SharedBuffer,
        k_scales: &Ds41SharedBuffer,
        q: &[f32],
        w_proj: &[f32],
        avail_k: usize,
        q_comp_len: usize,
        n_ih: usize,
        ihd: usize,
    ) -> CoreResult<Vec<f32>> {
        if avail_k == 0 || n_ih == 0 || ihd == 0 || q.len() != n_ih * ihd || w_proj.len() != n_ih {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "gpu_ds41_indexer_score_fp4",
                "indexer score shape mismatch",
            ));
        }
        let rt = ds41_runtime()?;
        let mut sc = rt.scratch.lock().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "gpu_ds41_indexer_score_fp4",
                "Metal scratch mutex poisoned",
            )
        })?;
        ScratchSlot::ensure(&mut sc.idx_q, &rt.device, q.len() * 4)?;
        ScratchSlot::ensure(&mut sc.idx_w, &rt.device, w_proj.len() * 4)?;
        ScratchSlot::ensure(&mut sc.idx_scores, &rt.device, avail_k * 4)?;

        let q_buf = &*sc
            .idx_q
            .as_ref()
            .ok_or(CoreError::InvalidLayout("idx_q"))?
            .buf;
        let w_buf = &*sc
            .idx_w
            .as_ref()
            .ok_or(CoreError::InvalidLayout("idx_w"))?
            .buf;
        let s_buf = &*sc
            .idx_scores
            .as_ref()
            .ok_or(CoreError::InvalidLayout("idx_scores"))?
            .buf;

        unsafe {
            write_f32_to_buf(q_buf, q);
            write_f32_to_buf(w_buf, w_proj);
        }
        let cmd_buf = rt.queue.commandBuffer().ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "gpu_ds41_indexer_score_fp4",
                "failed allocating MTLCommandBuffer",
            )
        })?;
        let params = Ds41IndexerParams {
            avail_k: avail_k as u32,
            q_comp_len: q_comp_len as u32,
            n_ih: n_ih as u32,
            ihd: ihd as u32,
        };
        unsafe {
            let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
            let enc: Retained<AnyObject> = msg_send![cmd_obj, computeCommandEncoder];
            let pso_obj: &AnyObject = &*(core::ptr::from_ref(&*rt.pso_indexer).cast::<AnyObject>());
            let kp_obj: &AnyObject =
                &*(core::ptr::from_ref(k_packed.mtl_buf()).cast::<AnyObject>());
            let ks_obj: &AnyObject =
                &*(core::ptr::from_ref(k_scales.mtl_buf()).cast::<AnyObject>());
            let q_obj: &AnyObject = &*(core::ptr::from_ref(q_buf).cast::<AnyObject>());
            let w_obj: &AnyObject = &*(core::ptr::from_ref(w_buf).cast::<AnyObject>());
            let sc_obj: &AnyObject = &*(core::ptr::from_ref(s_buf).cast::<AnyObject>());
            let grid = MtlSize {
                width: avail_k.div_ceil(4),
                height: 1,
                depth: 1,
            };
            let tg = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            let _: () = msg_send![&*enc, setComputePipelineState: pso_obj];
            let _: () = msg_send![&*enc, setBuffer: kp_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![&*enc, setBuffer: ks_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![&*enc, setBuffer: q_obj, offset: 0usize, atIndex: 2usize];
            let _: () = msg_send![&*enc, setBuffer: w_obj, offset: 0usize, atIndex: 3usize];
            let _: () = msg_send![&*enc, setBuffer: sc_obj, offset: 0usize, atIndex: 4usize];
            let _: () = msg_send![
                &*enc,
                setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                length: core::mem::size_of::<Ds41IndexerParams>(),
                atIndex: 5usize
            ];
            let _: () = msg_send![&*enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
            let _: () = msg_send![&*enc, endEncoding];
        }
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf)?;
        Ok(unsafe { read_f32_from_buf(s_buf, avail_k) })
    }

    /// Pipelined zero-sync Apple Metal decode executor: keeps 4-stream `h4` and `pre_mix` resident
    /// on GPU across layers, overlapping Layer `L`'s `MoE + HC_post` with Layer `L+1`'s
    /// `HC_attn -> QKV -> RoPE -> SparseAttn64H -> wo_ab -> HC_post -> HC_ffn -> Gate+TopK` inside
    /// ONE single `MTLCommandBuffer` (1 GPU sync per layer instead of 4, and 0 syncs for `lm_head`).
    pub struct Ds41MetalDecodePipe {
        rt: &'static Ds41MetalRuntime,
        sc: MutexGuard<'static, Ds41MetalScratch>,
        active_cmd: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
        active_enc: Option<Retained<AnyObject>>,
        h4_flip: bool,
        dim: usize,
        inter_stride: usize,
        max_comp_idxs: usize,
    }

    impl Drop for Ds41MetalDecodePipe {
        fn drop(&mut self) {
            if let Some(enc) = self.active_enc.take() {
                unsafe {
                    let _: () = msg_send![&*enc, endEncoding];
                }
            }
            self.active_cmd = None;
        }
    }

    impl Ds41MetalDecodePipe {
        #[allow(clippy::too_many_arguments)]
        pub fn begin(
            h4_init: &[f32],
            pre_mix_init: &[f32; 4],
            dim: usize,
            max_q_out: usize,
            max_o_flat: usize,
            max_mid: usize,
            max_inter: usize,
            max_routed_plus_shared: usize,
            max_experts: usize,
            max_comp_idxs: usize,
            max_vocab: usize,
        ) -> CoreResult<Self> {
            let rt = ds41_runtime()?;
            let mut sc = rt.scratch.lock().map_err(|_| {
                CoreError::quant(
                    QuantErrorCode::SnapshotLeaseConflict,
                    "Ds41MetalDecodePipe::begin",
                    "Metal scratch mutex poisoned",
                )
            })?;
            let flat_len = dim * 4;
            let inter_stride = max_inter.next_multiple_of(64) * 4;
            let max_y = dim.max(max_vocab).max(max_o_flat).max(max_q_out);

            ScratchSlot::ensure(&mut sc.x, &rt.device, dim.max(max_o_flat) * 4)?;
            ScratchSlot::ensure(&mut sc.x_q, &rt.device, dim.max(max_o_flat) * 4)?;
            ScratchSlot::ensure(&mut sc.y, &rt.device, max_y * 4)?;
            ScratchSlot::ensure(&mut sc.y2, &rt.device, dim.max(max_q_out) * 4)?;
            ScratchSlot::ensure(&mut sc.mid, &rt.device, max_mid.max(dim) * 4)?;
            ScratchSlot::ensure(&mut sc.mid_q, &rt.device, max_mid.max(dim) * 4)?;
            ScratchSlot::ensure(&mut sc.q_out, &rt.device, max_q_out * 4)?;
            ScratchSlot::ensure(
                &mut sc.moe_gate,
                &rt.device,
                max_routed_plus_shared * inter_stride,
            )?;
            ScratchSlot::ensure(
                &mut sc.moe_up,
                &rt.device,
                max_routed_plus_shared * inter_stride,
            )?;
            ScratchSlot::ensure(
                &mut sc.moe_act,
                &rt.device,
                max_routed_plus_shared * inter_stride,
            )?;
            ScratchSlot::ensure(
                &mut sc.moe_outs,
                &rt.device,
                max_routed_plus_shared * dim * 4,
            )?;

            ScratchSlot::ensure(&mut sc.pipe_h4_a, &rt.device, flat_len * 4)?;
            ScratchSlot::ensure(&mut sc.pipe_h4_b, &rt.device, flat_len * 4)?;
            ScratchSlot::ensure(&mut sc.pipe_m, &rt.device, 32 * 4)?;
            ScratchSlot::ensure(&mut sc.pipe_attn_coeffs, &rt.device, 32 * 4)?;
            ScratchSlot::ensure(&mut sc.pipe_ffn_coeffs, &rt.device, 32 * 4)?;
            ScratchSlot::ensure(&mut sc.pipe_sincos, &rt.device, 256 * 8)?;
            ScratchSlot::ensure(
                &mut sc.pipe_comp_idxs,
                &rt.device,
                max_comp_idxs.max(16) * 4,
            )?;
            ScratchSlot::ensure(&mut sc.pipe_o_flat, &rt.device, max_o_flat * 4)?;
            ScratchSlot::ensure(&mut sc.pipe_o_flat_q, &rt.device, max_o_flat * 4)?;
            ScratchSlot::ensure(&mut sc.pipe_gate_raw, &rt.device, max_experts.max(16) * 4)?;
            ScratchSlot::ensure(&mut sc.pipe_route_ids, &rt.device, 32 * 4)?;
            ScratchSlot::ensure(&mut sc.pipe_route_w, &rt.device, 32 * 4)?;
            ScratchSlot::ensure(&mut sc.pipe_dummy, &rt.device, 64)?;

            let h4_a = &*sc
                .pipe_h4_a
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_h4_a"))?
                .buf;
            let ffn_c = &*sc
                .pipe_ffn_coeffs
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_ffn_coeffs"))?
                .buf;
            unsafe {
                write_f32_to_buf(h4_a, h4_init);
                write_f32_to_buf(ffn_c, pre_mix_init);
            }

            Ok(Self {
                rt,
                sc,
                active_cmd: None,
                active_enc: None,
                h4_flip: false,
                dim,
                inter_stride,
                max_comp_idxs: max_comp_idxs.max(16),
            })
        }

        fn ensure_open_encoder(&mut self) -> CoreResult<()> {
            if self.active_enc.is_some() {
                return Ok(());
            }
            let cmd_buf = self.rt.queue.commandBuffer().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::KernelUnsupported,
                    "Ds41MetalDecodePipe",
                    "failed allocating MTLCommandBuffer",
                )
            })?;
            let enc: Retained<AnyObject> = unsafe {
                let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
                msg_send![cmd_obj, computeCommandEncoder]
            };
            self.active_cmd = Some(cmd_buf);
            self.active_enc = Some(enc);
            Ok(())
        }

        fn commit_and_wait(&mut self) -> CoreResult<()> {
            if let Some(enc) = self.active_enc.take() {
                unsafe {
                    let _: () = msg_send![&*enc, endEncoding];
                }
            }
            if let Some(cmd) = self.active_cmd.take() {
                cmd.commit();
                cmd.waitUntilCompleted();
                check_command_buffer_status(&cmd)?;
            }
            Ok(())
        }

        /// Encodes a full layer from `HC_attn` through `Gate + Top-K` onto the current open
        /// command buffer (overlapping the previous layer's `MoE + HC_post`), commits ONCE, and
        /// returns `(expert_ids, route_weights)`.
        pub fn run_layer_attn_through_gate(
            &mut self,
            args: &Ds41PipeLayerAttnArgs<'_>,
        ) -> CoreResult<(Vec<usize>, Vec<f32>)> {
            let dim = self.dim;
            let flat_len = dim * 4;
            let q_rank = args.wq_a.rows();
            let o_mid_len = args.o_groups * args.o_rank;
            let o_flat_len = args.n_heads * args.head_dim;
            if args.comp_idxs.len() > self.max_comp_idxs {
                self.commit_and_wait()?;
                ScratchSlot::ensure(
                    &mut self.sc.pipe_comp_idxs,
                    &self.rt.device,
                    args.comp_idxs.len() * 4,
                )?;
                self.max_comp_idxs = args.comp_idxs.len();
            }

            // Write `sincos` & `comp_idxs` before encoding (idle while previous layer's MoE runs).
            {
                let sc_buf = &*self
                    .sc
                    .pipe_sincos
                    .as_ref()
                    .ok_or(CoreError::InvalidLayout("pipe_sincos"))?
                    .buf;
                if !args.rope_sincos.is_empty() {
                    unsafe {
                        let dst = sc_buf.contents().as_ptr().cast::<f32>();
                        for (i, &(s, c)) in args.rope_sincos.iter().enumerate() {
                            *dst.add(i * 2) = s;
                            *dst.add(i * 2 + 1) = c;
                        }
                    }
                }
                if !args.comp_idxs.is_empty() {
                    let ci_buf = &*self
                        .sc
                        .pipe_comp_idxs
                        .as_ref()
                        .ok_or(CoreError::InvalidLayout("pipe_comp_idxs"))?
                        .buf;
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            args.comp_idxs.as_ptr(),
                            ci_buf.contents().as_ptr().cast::<i32>(),
                            args.comp_idxs.len(),
                        );
                    }
                }
            }

            self.ensure_open_encoder()?;
            let rt = self.rt;
            let h4_a = &*self
                .sc
                .pipe_h4_a
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_h4_a"))?
                .buf;
            let h4_b = &*self
                .sc
                .pipe_h4_b
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_h4_b"))?
                .buf;
            let (h4_cur, h4_next) = if self.h4_flip {
                (h4_b, h4_a)
            } else {
                (h4_a, h4_b)
            };
            let m_buf = &*self
                .sc
                .pipe_m
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_m"))?
                .buf;
            let attn_c = &*self
                .sc
                .pipe_attn_coeffs
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_attn_coeffs"))?
                .buf;
            let ffn_c = &*self
                .sc
                .pipe_ffn_coeffs
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_ffn_coeffs"))?
                .buf;
            let x_buf = &*self.sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
            let x_q_buf = &*self
                .sc
                .x_q
                .as_ref()
                .ok_or(CoreError::InvalidLayout("x_q"))?
                .buf;
            let qr_raw_buf = &*self.sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
            let kv_raw_buf = &*self
                .sc
                .y2
                .as_ref()
                .ok_or(CoreError::InvalidLayout("y2"))?
                .buf;
            let mid_buf = &*self
                .sc
                .mid
                .as_ref()
                .ok_or(CoreError::InvalidLayout("mid"))?
                .buf;
            let mid_q_buf = &*self
                .sc
                .mid_q
                .as_ref()
                .ok_or(CoreError::InvalidLayout("mid_q"))?
                .buf;
            let q_out_buf = &*self
                .sc
                .q_out
                .as_ref()
                .ok_or(CoreError::InvalidLayout("q_out"))?
                .buf;
            let sincos_buf = &*self
                .sc
                .pipe_sincos
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_sincos"))?
                .buf;
            let comp_idxs_buf = &*self
                .sc
                .pipe_comp_idxs
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_comp_idxs"))?
                .buf;
            let o_flat_buf = &*self
                .sc
                .pipe_o_flat
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_o_flat"))?
                .buf;
            let o_flat_q_buf = &*self
                .sc
                .pipe_o_flat_q
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_o_flat_q"))?
                .buf;
            let gate_raw_buf = &*self
                .sc
                .pipe_gate_raw
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_gate_raw"))?
                .buf;
            let route_ids_buf = &*self
                .sc
                .pipe_route_ids
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_route_ids"))?
                .buf;
            let route_w_buf = &*self
                .sc
                .pipe_route_w
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_route_w"))?
                .buf;
            let dummy_buf = &*self
                .sc
                .pipe_dummy
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_dummy"))?
                .buf;
            let enc: &AnyObject = self
                .active_enc
                .as_deref()
                .ok_or(CoreError::InvalidLayout("active_enc"))?;

            unsafe {
                let h4_cur_obj: &AnyObject = &*(core::ptr::from_ref(h4_cur).cast::<AnyObject>());
                let h4_next_obj: &AnyObject = &*(core::ptr::from_ref(h4_next).cast::<AnyObject>());
                let m_obj: &AnyObject = &*(core::ptr::from_ref(m_buf).cast::<AnyObject>());
                let attn_c_obj: &AnyObject = &*(core::ptr::from_ref(attn_c).cast::<AnyObject>());
                let ffn_c_obj: &AnyObject = &*(core::ptr::from_ref(ffn_c).cast::<AnyObject>());
                let x_obj: &AnyObject = &*(core::ptr::from_ref(x_buf).cast::<AnyObject>());

                // 1. Attention HC coeffs (`dot24 + rms` -> `sinkhorn` -> `attn_c`) + collapse & attn_norm (`ffn_c[0..4]` -> `x_buf`).
                let hc_dot_p = Ds41HcDotParams {
                    flat_len: flat_len as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let pso_hc_dot: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_hc_dot).cast::<AnyObject>());
                let fn_attn_obj: &AnyObject =
                    &*(core::ptr::from_ref(args.hc_attn_fn_w.mtl_buf()).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_hc_dot];
                let _: () = msg_send![enc, setBuffer: h4_cur_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: fn_attn_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: m_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&hc_dot_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41HcDotParams>(),
                    atIndex: 3usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: 25, height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                ];

                let sk_attn_p = Ds41HcSinkhornParams {
                    base: args.hc_attn_base,
                    scale: args.hc_attn_scale,
                    _pad: 0.0,
                };
                let pso_sk: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_hc_sinkhorn).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_sk];
                let _: () = msg_send![enc, setBuffer: m_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: attn_c_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&sk_attn_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41HcSinkhornParams>(),
                    atIndex: 2usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: 1, height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
                ];

                let pre_attn_p = Ds41HcPreNormParams {
                    dim: dim as u32,
                    eps: args.rms_eps as f32,
                    pre_offset: 0,
                    _pad: 0,
                };
                let pso_pre: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_hc_pre_norm).cast::<AnyObject>());
                let anorm_obj: &AnyObject =
                    &*(core::ptr::from_ref(args.attn_norm.mtl_buf()).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_pre];
                let _: () = msg_send![enc, setBuffer: h4_cur_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: ffn_c_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: anorm_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: x_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&pre_attn_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41HcPreNormParams>(),
                    atIndex: 4usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: 1, height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                ];

                // 2. QKV projections (`wq_a`, `wkv`, `q_norm`, `wq_b`).
                if args.wq_a.needs_fp8_act_quant() || args.wkv.needs_fp8_act_quant() {
                    encode_act_quant_dispatch(enc, rt, x_buf, 0, x_q_buf, 0, dim);
                }
                let x_a = if args.wq_a.needs_fp8_act_quant() {
                    x_q_buf
                } else {
                    x_buf
                };
                let x_kv = if args.wkv.needs_fp8_act_quant() {
                    x_q_buf
                } else {
                    x_buf
                };
                encode_linear_dispatch(enc, rt, args.wq_a, x_a, 0, qr_raw_buf, 0, true);
                encode_linear_dispatch(enc, rt, args.wkv, x_kv, 0, kv_raw_buf, 0, true);

                let pso_rms: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_rmsnorm).cast::<AnyObject>());
                let qr_raw_obj: &AnyObject =
                    &*(core::ptr::from_ref(qr_raw_buf).cast::<AnyObject>());
                let qn_obj: &AnyObject =
                    &*(core::ptr::from_ref(args.q_norm.mtl_buf()).cast::<AnyObject>());
                let mid_obj: &AnyObject = &*(core::ptr::from_ref(mid_buf).cast::<AnyObject>());
                let rms_q_p = Ds41RmsNormParams {
                    len: q_rank as u32,
                    eps: args.rms_eps as f32,
                    _pad0: 0,
                    _pad1: 0,
                };
                let _: () = msg_send![enc, setComputePipelineState: pso_rms];
                let _: () = msg_send![enc, setBuffer: qr_raw_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: qn_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: mid_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&rms_q_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41RmsNormParams>(),
                    atIndex: 3usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: 1, height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                ];

                let x_b = if args.wq_b.needs_fp8_act_quant() {
                    encode_act_quant_dispatch(enc, rt, mid_buf, 0, mid_q_buf, 0, q_rank);
                    mid_q_buf
                } else {
                    mid_buf
                };
                encode_linear_dispatch(enc, rt, args.wq_b, x_b, 0, q_out_buf, 0, true);

                // 3. RoPE on `q_out` + `kv_norm -> RoPE -> act_quant -> window_kv[slot]`.
                let q_out_obj: &AnyObject = &*(core::ptr::from_ref(q_out_buf).cast::<AnyObject>());
                let sc_obj: &AnyObject = &*(core::ptr::from_ref(sincos_buf).cast::<AnyObject>());
                let rope_p = Ds41RopeHeadsParams {
                    n_heads: args.n_heads as u32,
                    head_dim: args.head_dim as u32,
                    half_rd: args.rope_sincos.len() as u32,
                    inverse: 0,
                };
                let pso_rope: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_rope_heads).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_rope];
                let _: () = msg_send![enc, setBuffer: q_out_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: sc_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&rope_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41RopeHeadsParams>(),
                    atIndex: 2usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: args.n_heads, height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
                ];

                let kv_raw_obj: &AnyObject =
                    &*(core::ptr::from_ref(kv_raw_buf).cast::<AnyObject>());
                let kvn_obj: &AnyObject =
                    &*(core::ptr::from_ref(args.kv_norm.mtl_buf()).cast::<AnyObject>());
                let wkv_obj: &AnyObject =
                    &*(core::ptr::from_ref(args.window_kv.mtl_buf()).cast::<AnyObject>());
                let kvw_p = Ds41KvWriteParams {
                    head_dim: args.head_dim as u32,
                    half_rd: args.rope_sincos.len() as u32,
                    slot_idx: args.window_slot as u32,
                    eps: args.rms_eps as f32,
                };
                let pso_kvw: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_kv_write).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_kvw];
                let _: () = msg_send![enc, setBuffer: kv_raw_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: kvn_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: sc_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: wkv_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&kvw_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41KvWriteParams>(),
                    atIndex: 4usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: 1, height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                ];

                // 4. 64-head online-softmax sparse attention directly over GPU `window_kv` + packed 1M FP4 KV!
                let cp_obj: &AnyObject = match args.comp_packed {
                    Some(b) => &*(core::ptr::from_ref(b.mtl_buf()).cast::<AnyObject>()),
                    None => &*(core::ptr::from_ref(dummy_buf).cast::<AnyObject>()),
                };
                let cs_obj: &AnyObject = match args.comp_scales {
                    Some(b) => &*(core::ptr::from_ref(b.mtl_buf()).cast::<AnyObject>()),
                    None => &*(core::ptr::from_ref(dummy_buf).cast::<AnyObject>()),
                };
                let ci_obj: &AnyObject = &*(core::ptr::from_ref(comp_idxs_buf).cast::<AnyObject>());
                let sink_obj: &AnyObject =
                    &*(core::ptr::from_ref(args.attn_sink.mtl_buf()).cast::<AnyObject>());
                let oflat_obj: &AnyObject = &*(core::ptr::from_ref(o_flat_buf).cast::<AnyObject>());
                let sa_p = Ds41SparseAttnParams {
                    n_heads: args.n_heads as u32,
                    head_dim: args.head_dim as u32,
                    win_valid: args.win_valid as u32,
                    n_comp: args.comp_idxs.len() as u32,
                    comp_offset: args.comp_offset,
                    comp_len: args.comp_len as u32,
                    half_rd: args.rope_sincos.len() as u32,
                    scale: (args.head_dim as f32).sqrt().recip(),
                };
                let pso_sa: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_sparse_attn).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_sa];
                let _: () = msg_send![enc, setBuffer: q_out_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: wkv_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: cp_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: cs_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![enc, setBuffer: ci_obj, offset: 0usize, atIndex: 4usize];
                let _: () = msg_send![enc, setBuffer: sink_obj, offset: 0usize, atIndex: 5usize];
                let _: () = msg_send![enc, setBuffer: sc_obj, offset: 0usize, atIndex: 6usize];
                let _: () = msg_send![enc, setBuffer: oflat_obj, offset: 0usize, atIndex: 7usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&sa_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41SparseAttnParams>(),
                    atIndex: 8usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: args.n_heads, height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
                ];

                // 5. `act_quant(o_flat) -> wo_a -> [act_quant] -> wo_b -> y_buf`.
                encode_act_quant_dispatch(enc, rt, o_flat_buf, 0, o_flat_q_buf, 0, o_flat_len);
                let oflat_q_obj: &AnyObject =
                    &*(core::ptr::from_ref(o_flat_q_buf).cast::<AnyObject>());
                let grid_a = MtlSize {
                    width: o_mid_len.div_ceil(4),
                    height: 1,
                    depth: 1,
                };
                let tg_a = MtlSize {
                    width: 32,
                    height: 4,
                    depth: 1,
                };
                match args.wo_a {
                    Ds41ResidentLinearRef::Fp8Block32 {
                        weights, scales, ..
                    } => {
                        let pso_obj: &AnyObject =
                            &*(core::ptr::from_ref(&*rt.pso_wo_a_fp8).cast::<AnyObject>());
                        let w_obj: &AnyObject =
                            &*(core::ptr::from_ref(weights.mtl_buf()).cast::<AnyObject>());
                        let s_obj: &AnyObject =
                            &*(core::ptr::from_ref(scales.mtl_buf()).cast::<AnyObject>());
                        let p = Ds41WoAFp8Params {
                            o_groups: args.o_groups as u32,
                            o_rank: args.o_rank as u32,
                            group_in: args.group_in as u32,
                            scale_cols: args.group_in.div_ceil(32) as u32,
                        };
                        let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                        let _: () =
                            msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                        let _: () =
                            msg_send![enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                        let _: () =
                            msg_send![enc, setBuffer: oflat_q_obj, offset: 0usize, atIndex: 2usize];
                        let _: () =
                            msg_send![enc, setBuffer: mid_obj, offset: 0usize, atIndex: 3usize];
                        let _: () = msg_send![
                            enc,
                            setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                            length: core::mem::size_of::<Ds41WoAFp8Params>(),
                            atIndex: 4usize
                        ];
                        let _: () = msg_send![enc, dispatchThreadgroups: grid_a, threadsPerThreadgroup: tg_a];
                    }
                    Ds41ResidentLinearRef::Bf16 { data, .. } => {
                        let pso_obj: &AnyObject =
                            &*(core::ptr::from_ref(&*rt.pso_wo_a_bf16).cast::<AnyObject>());
                        let w_obj: &AnyObject =
                            &*(core::ptr::from_ref(data.mtl_buf()).cast::<AnyObject>());
                        let p = Ds41WoABf16Params {
                            o_groups: args.o_groups as u32,
                            o_rank: args.o_rank as u32,
                            group_in: args.group_in as u32,
                            _pad: 0,
                        };
                        let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                        let _: () =
                            msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                        let _: () =
                            msg_send![enc, setBuffer: oflat_q_obj, offset: 0usize, atIndex: 1usize];
                        let _: () =
                            msg_send![enc, setBuffer: mid_obj, offset: 0usize, atIndex: 2usize];
                        let _: () = msg_send![
                            enc,
                            setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                            length: core::mem::size_of::<Ds41WoABf16Params>(),
                            atIndex: 3usize
                        ];
                        let _: () = msg_send![enc, dispatchThreadgroups: grid_a, threadsPerThreadgroup: tg_a];
                    }
                    Ds41ResidentLinearRef::Ih4Swar {
                        swar_words,
                        scales,
                        group_size,
                        bits_per_4,
                        ..
                    } => {
                        let pso_obj: &AnyObject =
                            &*(core::ptr::from_ref(&*rt.pso_wo_a_ih4).cast::<AnyObject>());
                        let w_obj: &AnyObject =
                            &*(core::ptr::from_ref(swar_words.mtl_buf()).cast::<AnyObject>());
                        let s_obj: &AnyObject =
                            &*(core::ptr::from_ref(scales.mtl_buf()).cast::<AnyObject>());
                        let quads = args.group_in / 4;
                        let p = Ds41WoAIh4Params {
                            o_groups: args.o_groups as u32,
                            o_rank: args.o_rank as u32,
                            group_in: args.group_in as u32,
                            group_size: group_size as u32,
                            bits_per_4: u32::from(bits_per_4),
                            words_per_row: (quads * usize::from(bits_per_4)).div_ceil(32) as u32,
                            groups_per_row: args.group_in.div_ceil(group_size.max(4)) as u32,
                            _pad: 0,
                        };
                        let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                        let _: () =
                            msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                        let _: () =
                            msg_send![enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                        let _: () =
                            msg_send![enc, setBuffer: oflat_q_obj, offset: 0usize, atIndex: 2usize];
                        let _: () =
                            msg_send![enc, setBuffer: mid_obj, offset: 0usize, atIndex: 3usize];
                        let _: () = msg_send![
                            enc,
                            setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                            length: core::mem::size_of::<Ds41WoAIh4Params>(),
                            atIndex: 4usize
                        ];
                        let _: () = msg_send![enc, dispatchThreadgroups: grid_a, threadsPerThreadgroup: tg_a];
                    }
                    Ds41ResidentLinearRef::Mxfp4 { .. } => {
                        return Err(CoreError::quant(
                            QuantErrorCode::UnknownFormat,
                            "Ds41MetalDecodePipe",
                            "MXFP4 wo_a unsupported",
                        ));
                    }
                }
                let active_mid = if args.wo_b.needs_fp8_act_quant() {
                    encode_act_quant_dispatch(enc, rt, mid_buf, 0, mid_q_buf, 0, o_mid_len);
                    mid_q_buf
                } else {
                    mid_buf
                };
                encode_linear_dispatch(enc, rt, args.wo_b, active_mid, 0, qr_raw_buf, 0, true);

                // 6. `hc_post_comb_bf16(h4_cur, attn_out=qr_raw_buf, attn_c -> h4_next)`.
                let hc_post_p = Ds41HcPostParams {
                    dim: dim as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let pso_post: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_hc_post).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_post];
                let _: () = msg_send![enc, setBuffer: h4_cur_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: qr_raw_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: attn_c_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: h4_next_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&hc_post_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41HcPostParams>(),
                    atIndex: 4usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: dim.div_ceil(256), height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                ];

                // 7. FFN HC coeffs (`h4_next` -> `ffn_c`) + collapse (`attn_c[0..4]`) & `ffn_norm` -> `x_buf`.
                let fn_ffn_obj: &AnyObject =
                    &*(core::ptr::from_ref(args.hc_ffn_fn_w.mtl_buf()).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_hc_dot];
                let _: () = msg_send![enc, setBuffer: h4_next_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: fn_ffn_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: m_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&hc_dot_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41HcDotParams>(),
                    atIndex: 3usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: 25, height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                ];

                let sk_ffn_p = Ds41HcSinkhornParams {
                    base: args.hc_ffn_base,
                    scale: args.hc_ffn_scale,
                    _pad: 0.0,
                };
                let _: () = msg_send![enc, setComputePipelineState: pso_sk];
                let _: () = msg_send![enc, setBuffer: m_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: ffn_c_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&sk_ffn_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41HcSinkhornParams>(),
                    atIndex: 2usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: 1, height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
                ];

                let fnorm_obj: &AnyObject =
                    &*(core::ptr::from_ref(args.ffn_norm.mtl_buf()).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_pre];
                let _: () = msg_send![enc, setBuffer: h4_next_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: attn_c_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: fnorm_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: x_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&pre_attn_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41HcPreNormParams>(),
                    atIndex: 4usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: 1, height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                ];

                // 8. Router gate GEMV + Top-K selection (`out_ids`, `out_weights`).
                let x_g = if args.gate_weight.needs_fp8_act_quant() {
                    encode_act_quant_dispatch(enc, rt, x_buf, 0, x_q_buf, 0, dim);
                    x_q_buf
                } else {
                    x_buf
                };
                encode_linear_dispatch(enc, rt, args.gate_weight, x_g, 0, gate_raw_buf, 0, false);

                let gate_raw_obj: &AnyObject =
                    &*(core::ptr::from_ref(gate_raw_buf).cast::<AnyObject>());
                let gbias_obj: &AnyObject =
                    &*(core::ptr::from_ref(args.gate_bias.mtl_buf()).cast::<AnyObject>());
                let rids_obj: &AnyObject =
                    &*(core::ptr::from_ref(route_ids_buf).cast::<AnyObject>());
                let rw_obj: &AnyObject = &*(core::ptr::from_ref(route_w_buf).cast::<AnyObject>());
                let gt_p = Ds41GateTopkParams {
                    n_experts: args.n_experts as u32,
                    top_k: args.top_k as u32,
                    inv_temp: args.gate_inv_temp,
                    routed_scaling: args.routed_scaling,
                    scoring_mode: args.scoring_mode,
                    norm_topk_prob: u32::from(args.norm_topk_prob),
                    _pad0: 0,
                    _pad1: 0,
                };
                let pso_gt: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_gate_topk).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_gt];
                let _: () =
                    msg_send![enc, setBuffer: gate_raw_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: gbias_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: rids_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: rw_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&gt_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41GateTopkParams>(),
                    atIndex: 4usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: 1, height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
                ];
            }

            // Flip ping-pong: `h4_next` is now the active post-attention `h4`!
            self.h4_flip = !self.h4_flip;
            // Single sync per layer: commits previous layer's MoE + this layer's Attn..Gate!
            self.commit_and_wait()?;

            let k = args.top_k;
            let mut ids = Vec::with_capacity(k);
            let mut ws = Vec::with_capacity(k);
            let rids_buf = &*self
                .sc
                .pipe_route_ids
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_route_ids"))?
                .buf;
            let rw_buf = &*self
                .sc
                .pipe_route_w
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_route_w"))?
                .buf;
            unsafe {
                let id_ptr = rids_buf.contents().as_ptr().cast::<u32>();
                let w_ptr = rw_buf.contents().as_ptr().cast::<f32>();
                for i in 0..k {
                    ids.push(*id_ptr.add(i) as usize);
                    ws.push(*w_ptr.add(i));
                }
            }
            Ok((ids, ws))
        }

        /// Encodes 3-phase fused MoE (`routed` + `shared`) + `hc_post_comb_bf16` onto a fresh open
        /// command buffer **WITHOUT waiting**, so Layer `L+1`'s attention appends right onto it!
        pub fn encode_layer_moe_and_hc_post(
            &mut self,
            routed: &[Ds41ResidentExpertRef<'_>],
            shared: Ds41ResidentExpertRef<'_>,
            swiglu_limit: f32,
        ) -> CoreResult<()> {
            self.ensure_open_encoder()?;
            let rt = self.rt;
            let dim = self.dim;
            let inter_stride = self.inter_stride;
            let out_stride = dim * 4;
            let n_routed = routed.len();

            let x_buf = &*self.sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
            let x_q_buf = &*self
                .sc
                .x_q
                .as_ref()
                .ok_or(CoreError::InvalidLayout("x_q"))?
                .buf;
            let gate_buf = &*self
                .sc
                .moe_gate
                .as_ref()
                .ok_or(CoreError::InvalidLayout("moe_gate"))?
                .buf;
            let up_buf = &*self
                .sc
                .moe_up
                .as_ref()
                .ok_or(CoreError::InvalidLayout("moe_up"))?
                .buf;
            let act_buf = &*self
                .sc
                .moe_act
                .as_ref()
                .ok_or(CoreError::InvalidLayout("moe_act"))?
                .buf;
            let outs_buf = &*self
                .sc
                .moe_outs
                .as_ref()
                .ok_or(CoreError::InvalidLayout("moe_outs"))?
                .buf;
            let moe_y_buf = &*self.sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
            let ffn_c = &*self
                .sc
                .pipe_ffn_coeffs
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_ffn_coeffs"))?
                .buf;
            let h4_a = &*self
                .sc
                .pipe_h4_a
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_h4_a"))?
                .buf;
            let h4_b = &*self
                .sc
                .pipe_h4_b
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_h4_b"))?
                .buf;
            let (h4_cur, h4_next) = if self.h4_flip {
                (h4_b, h4_a)
            } else {
                (h4_a, h4_b)
            };
            let enc: &AnyObject = self
                .active_enc
                .as_deref()
                .ok_or(CoreError::InvalidLayout("active_enc"))?;

            unsafe {
                let any_needs_aq = routed
                    .iter()
                    .chain(core::iter::once(&shared))
                    .any(|e| e.w1.needs_fp8_act_quant() || e.w3.needs_fp8_act_quant());
                if any_needs_aq {
                    encode_act_quant_dispatch(enc, rt, x_buf, 0, x_q_buf, 0, dim);
                }

                // Phase 1: ALL `w1` + `w3` GEMVs.
                for (slot_idx, exp) in routed.iter().chain(core::iter::once(&shared)).enumerate() {
                    let inter_off = slot_idx * inter_stride;
                    let x1 = if exp.w1.needs_fp8_act_quant() {
                        x_q_buf
                    } else {
                        x_buf
                    };
                    let x3 = if exp.w3.needs_fp8_act_quant() {
                        x_q_buf
                    } else {
                        x_buf
                    };
                    encode_linear_dispatch(enc, rt, exp.w1, x1, 0, gate_buf, inter_off, true);
                    encode_linear_dispatch(enc, rt, exp.w3, x3, 0, up_buf, inter_off, true);
                }

                // Phase 2: ALL fused `SwiGLU + act_quant`.
                let gate_obj: &AnyObject = &*(core::ptr::from_ref(gate_buf).cast::<AnyObject>());
                let up_obj: &AnyObject = &*(core::ptr::from_ref(up_buf).cast::<AnyObject>());
                let act_obj: &AnyObject = &*(core::ptr::from_ref(act_buf).cast::<AnyObject>());
                let pso_sg: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_swiglu_aq).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_sg];
                for (slot_idx, exp) in routed.iter().chain(core::iter::once(&shared)).enumerate() {
                    let inter_off = slot_idx * inter_stride;
                    let inter_len = exp.w1.rows();
                    let sg_p = Ds41SwiGluParams {
                        len: inter_len as u32,
                        limit: swiglu_limit,
                        route_weight: exp.route_weight,
                        do_act_quant: u32::from(exp.w2.needs_fp8_act_quant()),
                    };
                    let _: () =
                        msg_send![enc, setBuffer: gate_obj, offset: inter_off, atIndex: 0usize];
                    let _: () =
                        msg_send![enc, setBuffer: up_obj, offset: inter_off, atIndex: 1usize];
                    let _: () =
                        msg_send![enc, setBuffer: act_obj, offset: inter_off, atIndex: 2usize];
                    let _: () = msg_send![
                        enc,
                        setBytes: core::ptr::from_ref(&sg_p).cast::<c_void>(),
                        length: core::mem::size_of::<Ds41SwiGluParams>(),
                        atIndex: 3usize
                    ];
                    let _: () = msg_send![
                        enc,
                        dispatchThreadgroups: MtlSize { width: inter_len.div_ceil(32), height: 1, depth: 1 },
                        threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
                    ];
                }

                // Phase 3: ALL `w2` GEMVs.
                for (slot_idx, exp) in routed.iter().chain(core::iter::once(&shared)).enumerate() {
                    let inter_off = slot_idx * inter_stride;
                    let out_off = slot_idx * out_stride;
                    encode_linear_dispatch(
                        enc, rt, exp.w2, act_buf, inter_off, outs_buf, out_off, true,
                    );
                }

                // Phase 4: MoE accumulate -> `moe_y_buf`.
                let pso_acc: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_moe_accum).cast::<AnyObject>());
                let outs_obj: &AnyObject = &*(core::ptr::from_ref(outs_buf).cast::<AnyObject>());
                let y_obj: &AnyObject = &*(core::ptr::from_ref(moe_y_buf).cast::<AnyObject>());
                let acc_p = Ds41MoeAccumParams {
                    dim: dim as u32,
                    n_routed: n_routed as u32,
                    _pad0: 0,
                    _pad1: 0,
                };
                let _: () = msg_send![enc, setComputePipelineState: pso_acc];
                let _: () = msg_send![enc, setBuffer: outs_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: y_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&acc_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41MoeAccumParams>(),
                    atIndex: 2usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: dim.div_ceil(256), height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                ];

                // Phase 5: `hc_post_comb_bf16(h4_cur, moe_y_buf, ffn_c -> h4_next)`.
                let hc_post_p = Ds41HcPostParams {
                    dim: dim as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let pso_post: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_hc_post).cast::<AnyObject>());
                let h4_cur_obj: &AnyObject = &*(core::ptr::from_ref(h4_cur).cast::<AnyObject>());
                let h4_next_obj: &AnyObject = &*(core::ptr::from_ref(h4_next).cast::<AnyObject>());
                let ffn_c_obj: &AnyObject = &*(core::ptr::from_ref(ffn_c).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_post];
                let _: () = msg_send![enc, setBuffer: h4_cur_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: y_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: ffn_c_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: h4_next_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&hc_post_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41HcPostParams>(),
                    atIndex: 4usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: dim.div_ceil(256), height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                ];
            }

            self.h4_flip = !self.h4_flip;
            Ok(())
        }

        /// Reads the post-FFN-normed `x_buf` back to host (used only if a routed expert is a
        /// non-GPU `TVRQ` fallback variant).
        pub fn read_normed_x(&mut self) -> CoreResult<Vec<f32>> {
            self.commit_and_wait()?;
            let x_buf = &*self.sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
            Ok(unsafe { read_f32_from_buf(x_buf, self.dim) })
        }

        /// Commits any pending GPU work and returns the current `(h4_streams, pre_mix)`.
        pub fn sync_read_state(&mut self) -> CoreResult<(Vec<f32>, [f32; 4])> {
            self.commit_and_wait()?;
            let h4_cur = if self.h4_flip {
                &*self
                    .sc
                    .pipe_h4_b
                    .as_ref()
                    .ok_or(CoreError::InvalidLayout("pipe_h4_b"))?
                    .buf
            } else {
                &*self
                    .sc
                    .pipe_h4_a
                    .as_ref()
                    .ok_or(CoreError::InvalidLayout("pipe_h4_a"))?
                    .buf
            };
            let ffn_c = &*self
                .sc
                .pipe_ffn_coeffs
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_ffn_coeffs"))?
                .buf;
            let h4 = unsafe { read_f32_from_buf(h4_cur, self.dim * 4) };
            let mut pre = [0.0_f32; 4];
            unsafe {
                core::ptr::copy_nonoverlapping(
                    ffn_c.contents().as_ptr().cast::<f32>(),
                    pre.as_mut_ptr(),
                    4,
                );
            }
            Ok((h4, pre))
        }

        /// Uploads host `(h4_streams, pre_mix)` back into the GPU pipe after a host-side layer
        /// (e.g. Engram injection or compressor/indexer layer).
        pub fn upload_state(&mut self, h4: &[f32], pre_mix: &[f32; 4]) -> CoreResult<()> {
            self.commit_and_wait()?;
            self.h4_flip = false;
            let h4_a = &*self
                .sc
                .pipe_h4_a
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_h4_a"))?
                .buf;
            let ffn_c = &*self
                .sc
                .pipe_ffn_coeffs
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_ffn_coeffs"))?
                .buf;
            unsafe {
                write_f32_to_buf(h4_a, h4);
                write_f32_to_buf(ffn_c, pre_mix);
            }
            Ok(())
        }

        /// Appends final 4-stream collapse + `final_norm` + `lm_head` directly onto the last
        /// layer's open command buffer (ZERO extra GPU sync!) and returns `[vocab_size]` logits.
        pub fn finish_with_final_norm_and_lm_head(
            mut self,
            final_norm: &Ds41SharedBuffer,
            rms_eps: f64,
            lm_head: Ds41ResidentLinearRef<'_>,
        ) -> CoreResult<Vec<f32>> {
            let vocab = lm_head.rows();
            self.ensure_open_encoder()?;
            let rt = self.rt;
            let dim = self.dim;
            let h4_cur = if self.h4_flip {
                &*self
                    .sc
                    .pipe_h4_b
                    .as_ref()
                    .ok_or(CoreError::InvalidLayout("pipe_h4_b"))?
                    .buf
            } else {
                &*self
                    .sc
                    .pipe_h4_a
                    .as_ref()
                    .ok_or(CoreError::InvalidLayout("pipe_h4_a"))?
                    .buf
            };
            let ffn_c = &*self
                .sc
                .pipe_ffn_coeffs
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_ffn_coeffs"))?
                .buf;
            let x_buf = &*self.sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
            let x_q_buf = &*self
                .sc
                .x_q
                .as_ref()
                .ok_or(CoreError::InvalidLayout("x_q"))?
                .buf;
            let y_buf = &*self.sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
            let enc: &AnyObject = self
                .active_enc
                .as_deref()
                .ok_or(CoreError::InvalidLayout("active_enc"))?;

            unsafe {
                let pso_pre: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_hc_pre_norm).cast::<AnyObject>());
                let h4_obj: &AnyObject = &*(core::ptr::from_ref(h4_cur).cast::<AnyObject>());
                let pre_obj: &AnyObject = &*(core::ptr::from_ref(ffn_c).cast::<AnyObject>());
                let fn_obj: &AnyObject =
                    &*(core::ptr::from_ref(final_norm.mtl_buf()).cast::<AnyObject>());
                let x_obj: &AnyObject = &*(core::ptr::from_ref(x_buf).cast::<AnyObject>());
                let pre_p = Ds41HcPreNormParams {
                    dim: dim as u32,
                    eps: rms_eps as f32,
                    pre_offset: 0,
                    _pad: 0,
                };
                let _: () = msg_send![enc, setComputePipelineState: pso_pre];
                let _: () = msg_send![enc, setBuffer: h4_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: pre_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: fn_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: x_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&pre_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41HcPreNormParams>(),
                    atIndex: 4usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: 1, height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                ];

                let x_lm = if lm_head.needs_fp8_act_quant() {
                    encode_act_quant_dispatch(enc, rt, x_buf, 0, x_q_buf, 0, dim);
                    x_q_buf
                } else {
                    x_buf
                };
                encode_linear_dispatch(enc, rt, lm_head, x_lm, 0, y_buf, 0, false);
            }

            self.commit_and_wait()?;
            let y_out = &*self.sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
            Ok(unsafe { read_f32_from_buf(y_out, vocab) })
        }
    }

    // --- Legacy slice-based wrappers retained for backward compatibility & unit tests ---

    #[allow(clippy::too_many_arguments)]
    fn run_compute(
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        buffers: &[&ProtocolObject<dyn MTLBuffer>],
        params_ptr: *const c_void,
        params_len: usize,
        params_index: usize,
        rows: usize,
        out_buf: &ProtocolObject<dyn MTLBuffer>,
    ) -> CoreResult<Vec<f32>> {
        let cmd_buf = queue.commandBuffer().ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "gpu_ds41_metal",
                "failed allocating MTLCommandBuffer",
            )
        })?;
        unsafe {
            let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
            let enc: Retained<AnyObject> = msg_send![cmd_obj, computeCommandEncoder];
            let pso_obj: &AnyObject = &*(core::ptr::from_ref(pso).cast::<AnyObject>());
            let _: () = msg_send![&*enc, setComputePipelineState: pso_obj];
            for (idx, buf) in buffers.iter().enumerate() {
                let b_obj: &AnyObject = &*(core::ptr::from_ref(*buf).cast::<AnyObject>());
                let _: () = msg_send![&*enc, setBuffer: b_obj, offset: 0usize, atIndex: idx];
            }
            let _: () =
                msg_send![&*enc, setBytes: params_ptr, length: params_len, atIndex: params_index];
            let grid = MtlSize {
                width: rows.div_ceil(4),
                height: 1,
                depth: 1,
            };
            let tg = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            let _: () = msg_send![&*enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
            let _: () = msg_send![&*enc, endEncoding];
        }
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf)?;
        read_shared_output_buffer(out_buf, rows)
    }

    pub fn gpu_ds41_fp8_32x32_gemv(
        weights: &[u8],
        scales: &[u8],
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> CoreResult<Vec<f32>> {
        let scale_cols = cols.div_ceil(32);
        let scale_rows = rows.div_ceil(32);
        if rows == 0
            || cols == 0
            || x.len() != cols
            || weights.len() != rows.saturating_mul(cols)
            || scales.len() != scale_rows.saturating_mul(scale_cols)
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "gpu_ds41_fp8_32x32_gemv",
                "FP8 32x32 GEMV shape mismatch",
            ));
        }
        let rt = ds41_runtime()?;
        let bw = create_shared_u8_buffer(&rt.device, weights)?;
        let bs = create_shared_u8_buffer(&rt.device, scales)?;
        let bx = create_shared_f32_buffer(&rt.device, x)?;
        let by = alloc_shared_buffer(&rt.device, rows * core::mem::size_of::<f32>())?;
        let params = Ds41Fp8Params {
            rows: rows as u32,
            cols: cols as u32,
            scale_cols: scale_cols as u32,
            round_bf16: 0,
        };
        run_compute(
            &rt.queue,
            &rt.pso_fp8,
            &[&*bw, &*bs, &*bx, &*by],
            core::ptr::from_ref(&params).cast::<c_void>(),
            core::mem::size_of::<Ds41Fp8Params>(),
            4,
            rows,
            &by,
        )
    }

    pub fn gpu_ds41_mxfp4_gemv(
        w_packed: &[u8],
        w_scales: &[u8],
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> CoreResult<Vec<f32>> {
        let packed_cols = cols / 2;
        let scale_cols = cols.div_ceil(32);
        if rows == 0
            || cols == 0
            || !cols.is_multiple_of(2)
            || x.len() != cols
            || w_packed.len() != rows.saturating_mul(packed_cols)
            || w_scales.len() != rows.saturating_mul(scale_cols)
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "gpu_ds41_mxfp4_gemv",
                "MXFP4 GEMV shape mismatch",
            ));
        }
        let rt = ds41_runtime()?;
        let bw = create_shared_u8_buffer(&rt.device, w_packed)?;
        let bs = create_shared_u8_buffer(&rt.device, w_scales)?;
        let bx = create_shared_f32_buffer(&rt.device, x)?;
        let by = alloc_shared_buffer(&rt.device, rows * core::mem::size_of::<f32>())?;
        let params = Ds41Mxfp4Params {
            rows: rows as u32,
            cols: cols as u32,
            packed_cols: packed_cols as u32,
            scale_cols: scale_cols as u32,
            round_bf16: 0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        run_compute(
            &rt.queue,
            &rt.pso_mxfp4,
            &[&*bw, &*bs, &*bx, &*by],
            core::ptr::from_ref(&params).cast::<c_void>(),
            core::mem::size_of::<Ds41Mxfp4Params>(),
            4,
            rows,
            &by,
        )
    }

    pub fn gpu_ds41_bf16_gemv(
        w_bf16: &[u16],
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> CoreResult<Vec<f32>> {
        if rows == 0 || cols == 0 || x.len() != cols || w_bf16.len() != rows.saturating_mul(cols) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "gpu_ds41_bf16_gemv",
                "BF16 GEMV shape mismatch",
            ));
        }
        let rt = ds41_runtime()?;
        let bw = create_shared_u16_buffer(&rt.device, w_bf16)?;
        let bx = create_shared_f32_buffer(&rt.device, x)?;
        let by = alloc_shared_buffer(&rt.device, rows * core::mem::size_of::<f32>())?;
        let params = Ds41Bf16Params {
            rows: rows as u32,
            cols: cols as u32,
            round_bf16: 0,
            _pad: 0,
        };
        run_compute(
            &rt.queue,
            &rt.pso_bf16,
            &[&*bw, &*bx, &*by],
            core::ptr::from_ref(&params).cast::<c_void>(),
            core::mem::size_of::<Ds41Bf16Params>(),
            3,
            rows,
            &by,
        )
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
#[allow(unsafe_code)]
mod imp {
    use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

    use super::{Ds41PipeLayerAttnArgs, Ds41ResidentExpertRef, Ds41ResidentLinearRef};

    /// 4-byte-aligned host weight buffer (non-Metal fallback for [`Ds41SharedBuffer`]).
    #[derive(Clone)]
    pub struct Ds41SharedBuffer {
        words: Vec<u32>,
        byte_len: usize,
    }

    impl core::fmt::Debug for Ds41SharedBuffer {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("Ds41SharedBuffer")
                .field("byte_len", &self.byte_len)
                .field("metal", &false)
                .finish()
        }
    }

    impl Ds41SharedBuffer {
        pub fn alloc_zeroed(byte_len: usize) -> CoreResult<Self> {
            Ok(Self {
                words: vec![0_u32; byte_len.div_ceil(4)],
                byte_len,
            })
        }

        pub fn from_bytes(bytes: &[u8]) -> CoreResult<Self> {
            let mut sb = Self::alloc_zeroed(bytes.len())?;
            if !bytes.is_empty() {
                sb.as_bytes_mut().copy_from_slice(bytes);
            }
            Ok(sb)
        }

        pub fn from_u16_slice(data: &[u16]) -> CoreResult<Self> {
            let mut sb = Self::alloc_zeroed(data.len().saturating_mul(2))?;
            if !data.is_empty() {
                let dst = sb.as_bytes_mut();
                for (i, &w) in data.iter().enumerate() {
                    let le = w.to_le_bytes();
                    dst[i * 2] = le[0];
                    dst[i * 2 + 1] = le[1];
                }
            }
            Ok(sb)
        }

        pub fn from_u32_slice(data: &[u32]) -> CoreResult<Self> {
            Ok(Self {
                words: data.to_vec(),
                byte_len: data.len().saturating_mul(4),
            })
        }

        pub fn from_f32_slice(data: &[f32]) -> CoreResult<Self> {
            Ok(Self {
                words: data.iter().map(|&v| v.to_bits()).collect(),
                byte_len: data.len().saturating_mul(4),
            })
        }

        #[must_use]
        pub fn as_f32_slice(&self) -> &[f32] {
            let n = self.byte_len / 4;
            if n == 0 {
                return &[];
            }
            unsafe { core::slice::from_raw_parts(self.words.as_ptr().cast::<f32>(), n) }
        }

        #[must_use]
        pub fn as_f32_slice_mut(&mut self) -> &mut [f32] {
            let n = self.byte_len / 4;
            if n == 0 {
                return &mut [];
            }
            unsafe { core::slice::from_raw_parts_mut(self.words.as_mut_ptr().cast::<f32>(), n) }
        }

        #[must_use]
        pub fn as_u32_slice(&self) -> &[u32] {
            let n = self.byte_len / 4;
            &self.words[..n]
        }

        #[must_use]
        pub const fn len(&self) -> usize {
            self.byte_len
        }

        #[must_use]
        pub const fn is_empty(&self) -> bool {
            self.byte_len == 0
        }

        #[must_use]
        pub const fn is_metal_backed(&self) -> bool {
            false
        }

        #[must_use]
        pub fn as_bytes(&self) -> &[u8] {
            if self.byte_len == 0 {
                return &[];
            }
            // SAFETY: `words.len() * 4 >= self.byte_len`, `u8` has alignment 1.
            unsafe { core::slice::from_raw_parts(self.words.as_ptr().cast::<u8>(), self.byte_len) }
        }

        #[must_use]
        pub fn as_bytes_mut(&mut self) -> &mut [u8] {
            if self.byte_len == 0 {
                return &mut [];
            }
            // SAFETY: `words.len() * 4 >= self.byte_len`, exclusive `&mut self`.
            unsafe {
                core::slice::from_raw_parts_mut(self.words.as_mut_ptr().cast::<u8>(), self.byte_len)
            }
        }

        #[must_use]
        pub fn as_u16_slice(&self) -> &[u16] {
            let n = self.byte_len / 2;
            if n == 0 {
                return &[];
            }
            // SAFETY: `Vec<u32>` is 4-byte aligned (>= 2) and `words.len() * 2 >= n`.
            unsafe { core::slice::from_raw_parts(self.words.as_ptr().cast::<u16>(), n) }
        }
    }

    fn unsupported(ctx: &'static str) -> CoreError {
        CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            ctx,
            "live DS4.1 Metal GPU GEMV requires macOS/iOS with feature = \"metal\"",
        )
    }

    #[must_use]
    pub const fn gpu_ds41_recommended_working_set_bytes() -> Option<usize> {
        None
    }

    pub fn gpu_ds41_fp8_32x32_gemv(
        _weights: &[u8],
        _scales: &[u8],
        _x: &[f32],
        _rows: usize,
        _cols: usize,
    ) -> CoreResult<Vec<f32>> {
        Err(unsupported("gpu_ds41_fp8_32x32_gemv"))
    }

    pub fn gpu_ds41_mxfp4_gemv(
        _w_packed: &[u8],
        _w_scales: &[u8],
        _x: &[f32],
        _rows: usize,
        _cols: usize,
    ) -> CoreResult<Vec<f32>> {
        Err(unsupported("gpu_ds41_mxfp4_gemv"))
    }

    pub fn gpu_ds41_bf16_gemv(
        _w_bf16: &[u16],
        _x: &[f32],
        _rows: usize,
        _cols: usize,
    ) -> CoreResult<Vec<f32>> {
        Err(unsupported("gpu_ds41_bf16_gemv"))
    }

    pub fn gpu_ds41_resident_gemv(
        _w: Ds41ResidentLinearRef<'_>,
        _x: &[f32],
        _round_bf16: bool,
    ) -> CoreResult<Vec<f32>> {
        Err(unsupported("gpu_ds41_resident_gemv"))
    }

    pub fn gpu_ds41_resident_gemv_pair(
        _w1: Ds41ResidentLinearRef<'_>,
        _w2: Ds41ResidentLinearRef<'_>,
        _x: &[f32],
        _round_bf16: bool,
    ) -> CoreResult<(Vec<f32>, Vec<f32>)> {
        Err(unsupported("gpu_ds41_resident_gemv_pair"))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn gpu_ds41_resident_qkv_fused(
        _wq_a: Ds41ResidentLinearRef<'_>,
        _q_norm: &[f32],
        _rms_eps: f64,
        _wq_b: Ds41ResidentLinearRef<'_>,
        _wkv: Ds41ResidentLinearRef<'_>,
        _x: &[f32],
    ) -> CoreResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        Err(unsupported("gpu_ds41_resident_qkv_fused"))
    }

    pub fn gpu_ds41_resident_wo_ab(
        _wo_a: Ds41ResidentLinearRef<'_>,
        _o_groups: usize,
        _o_rank: usize,
        _group_in: usize,
        _wo_b: Ds41ResidentLinearRef<'_>,
        _o_flat_raw: &[f32],
    ) -> CoreResult<Vec<f32>> {
        Err(unsupported("gpu_ds41_resident_wo_ab"))
    }

    pub fn gpu_ds41_resident_moe_fused(
        _x_raw: &[f32],
        _routed: &[Ds41ResidentExpertRef<'_>],
        _shared: Ds41ResidentExpertRef<'_>,
        _swiglu_limit: f32,
    ) -> CoreResult<Vec<f32>> {
        Err(unsupported("gpu_ds41_resident_moe_fused"))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gpu_ds41_resident_sparse_attn_wo_ab(
        _q_flat: &[f32],
        _window_kv: &Ds41SharedBuffer,
        _win_valid: usize,
        _comp_packed: Option<&Ds41SharedBuffer>,
        _comp_scales: Option<&Ds41SharedBuffer>,
        _comp_idxs: &[i32],
        _comp_offset: i32,
        _comp_len: usize,
        _attn_sink: &Ds41SharedBuffer,
        _rope_sincos: &[(f32, f32)],
        _n_heads: usize,
        _head_dim: usize,
        _wo_a: Ds41ResidentLinearRef<'_>,
        _o_groups: usize,
        _o_rank: usize,
        _group_in: usize,
        _wo_b: Ds41ResidentLinearRef<'_>,
    ) -> CoreResult<Vec<f32>> {
        Err(unsupported("gpu_ds41_resident_sparse_attn_wo_ab"))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gpu_ds41_indexer_score_fp4(
        _k_packed: &Ds41SharedBuffer,
        _k_scales: &Ds41SharedBuffer,
        _q: &[f32],
        _w_proj: &[f32],
        _avail_k: usize,
        _q_comp_len: usize,
        _n_ih: usize,
        _ihd: usize,
    ) -> CoreResult<Vec<f32>> {
        Err(unsupported("gpu_ds41_indexer_score_fp4"))
    }

    /// Non-Metal stub for [`Ds41MetalDecodePipe`].
    pub struct Ds41MetalDecodePipe;

    impl Ds41MetalDecodePipe {
        #[allow(clippy::too_many_arguments)]
        pub fn begin(
            _h4_init: &[f32],
            _pre_mix_init: &[f32; 4],
            _dim: usize,
            _max_q_out: usize,
            _max_o_flat: usize,
            _max_mid: usize,
            _max_inter: usize,
            _max_routed_plus_shared: usize,
            _max_experts: usize,
            _max_comp_idxs: usize,
            _max_vocab: usize,
        ) -> CoreResult<Self> {
            Err(unsupported("Ds41MetalDecodePipe::begin"))
        }

        pub fn run_layer_attn_through_gate(
            &mut self,
            _args: &Ds41PipeLayerAttnArgs<'_>,
        ) -> CoreResult<(Vec<usize>, Vec<f32>)> {
            Err(unsupported(
                "Ds41MetalDecodePipe::run_layer_attn_through_gate",
            ))
        }

        pub fn encode_layer_moe_and_hc_post(
            &mut self,
            _routed: &[Ds41ResidentExpertRef<'_>],
            _shared: Ds41ResidentExpertRef<'_>,
            _swiglu_limit: f32,
        ) -> CoreResult<()> {
            Err(unsupported(
                "Ds41MetalDecodePipe::encode_layer_moe_and_hc_post",
            ))
        }

        pub fn read_normed_x(&mut self) -> CoreResult<Vec<f32>> {
            Err(unsupported("Ds41MetalDecodePipe::read_normed_x"))
        }

        pub fn sync_read_state(&mut self) -> CoreResult<(Vec<f32>, [f32; 4])> {
            Err(unsupported("Ds41MetalDecodePipe::sync_read_state"))
        }

        pub fn upload_state(&mut self, _h4: &[f32], _pre_mix: &[f32; 4]) -> CoreResult<()> {
            Err(unsupported("Ds41MetalDecodePipe::upload_state"))
        }

        pub fn finish_with_final_norm_and_lm_head(
            self,
            _final_norm: &Ds41SharedBuffer,
            _rms_eps: f64,
            _lm_head: Ds41ResidentLinearRef<'_>,
        ) -> CoreResult<Vec<f32>> {
            Err(unsupported(
                "Ds41MetalDecodePipe::finish_with_final_norm_and_lm_head",
            ))
        }
    }
}

pub use imp::{
    Ds41MetalDecodePipe, Ds41SharedBuffer, gpu_ds41_bf16_gemv, gpu_ds41_fp8_32x32_gemv,
    gpu_ds41_indexer_score_fp4, gpu_ds41_mxfp4_gemv, gpu_ds41_recommended_working_set_bytes,
    gpu_ds41_resident_gemv, gpu_ds41_resident_gemv_pair, gpu_ds41_resident_moe_fused,
    gpu_ds41_resident_qkv_fused, gpu_ds41_resident_sparse_attn_wo_ab, gpu_ds41_resident_wo_ab,
};

#[cfg(all(test, any(target_os = "macos", target_os = "ios"), feature = "metal"))]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use tensvode_core_dtype::{
        bf16_to_f32, f32_to_bf16, fp4_e2m1_to_f32, fp8_e4m3_to_f32, ue8m0_to_f32,
    };

    #[test]
    fn metal_ds41_fp8_mxfp4_bf16_gemv_match_cpu_reference() {
        let rows = 512_usize;
        let cols = 1024_usize;
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.05)
            .collect();

        // 1. FP8 32x32 + UE8M0
        let fp8_pool: [u8; 8] = [0x00, 0x30, 0x38, 0x3C, 0x40, 0xB0, 0xB8, 0xBC];
        let mut w_fp8 = vec![0_u8; rows * cols];
        for (i, b) in w_fp8.iter_mut().enumerate() {
            *b = fp8_pool[(i * 7 + 1) & 7];
        }
        let s_rows = rows.div_ceil(32);
        let s_cols = cols.div_ceil(32);
        let mut s_fp8 = vec![127_u8; s_rows * s_cols];
        for (i, s) in s_fp8.iter_mut().enumerate() {
            *s = 124 + (i % 5) as u8;
        }
        let y_gpu = gpu_ds41_fp8_32x32_gemv(&w_fp8, &s_fp8, &x, rows, cols).unwrap();
        let mut max_err_fp8 = 0.0_f32;
        for r in 0..rows {
            let mut acc = 0.0_f64;
            for c in 0..cols {
                let sc = ue8m0_to_f32(s_fp8[(r / 32) * s_cols + (c / 32)]);
                acc += f64::from(fp8_e4m3_to_f32(w_fp8[r * cols + c]) * sc) * f64::from(x[c]);
            }
            max_err_fp8 = max_err_fp8.max((y_gpu[r] - acc as f32).abs());
        }
        assert!(
            max_err_fp8 < 1e-3,
            "FP8 32x32 Metal vs CPU err {max_err_fp8}"
        );

        // 2. MXFP4 I8 + UE8M0
        let packed_cols = cols / 2;
        let mut w_fp4 = vec![0_u8; rows * packed_cols];
        for (i, b) in w_fp4.iter_mut().enumerate() {
            *b = ((i * 37 + 11) & 0xFF) as u8;
        }
        let mut s_fp4 = vec![126_u8; rows * s_cols];
        for (i, s) in s_fp4.iter_mut().enumerate() {
            *s = 123 + (i % 6) as u8;
        }
        let y_fp4 = gpu_ds41_mxfp4_gemv(&w_fp4, &s_fp4, &x, rows, cols).unwrap();
        let mut max_err_fp4 = 0.0_f32;
        for r in 0..rows {
            let mut acc = 0.0_f64;
            for j in 0..packed_cols {
                let c0 = j * 2;
                let sc = ue8m0_to_f32(s_fp4[r * s_cols + (c0 / 32)]);
                let p = w_fp4[r * packed_cols + j];
                acc += f64::from(fp4_e2m1_to_f32(p & 0x0F) * sc) * f64::from(x[c0]);
                acc += f64::from(fp4_e2m1_to_f32((p >> 4) & 0x0F) * sc) * f64::from(x[c0 + 1]);
            }
            max_err_fp4 = max_err_fp4.max((y_fp4[r] - acc as f32).abs());
        }
        assert!(max_err_fp4 < 1e-3, "MXFP4 Metal vs CPU err {max_err_fp4}");

        // 3. BF16 (resident shared buffer!)
        let w_bf16: Vec<u16> = (0..rows * cols)
            .map(|i| f32_to_bf16((((i * 13 + 5) % 23) as f32 - 11.0) * 0.04))
            .collect();
        let sb_bf16 = Ds41SharedBuffer::from_u16_slice(&w_bf16).unwrap();
        assert!(sb_bf16.is_metal_backed());
        let y_bf16 = gpu_ds41_resident_gemv(
            Ds41ResidentLinearRef::Bf16 {
                data: &sb_bf16,
                rows,
                cols,
            },
            &x,
            false,
        )
        .unwrap();
        let mut max_err_bf16 = 0.0_f32;
        for r in 0..rows {
            let mut acc = 0.0_f64;
            for c in 0..cols {
                acc += f64::from(bf16_to_f32(w_bf16[r * cols + c])) * f64::from(x[c]);
            }
            max_err_bf16 = max_err_bf16.max((y_bf16[r] - acc as f32).abs());
        }
        assert!(
            max_err_bf16 < 1e-3,
            "BF16 resident Metal vs CPU err {max_err_bf16}"
        );
    }

    #[test]
    fn metal_ds41_indexer_fp4_matches_cpu_reference() {
        let avail_k = 1024_usize;
        let q_comp_len = 900_usize;
        let n_ih = 32_usize;
        let ihd = 128_usize;
        let mut kp_vec = vec![0_u8; avail_k * (ihd / 2)];
        let mut ks_vec = vec![125_u8; avail_k * (ihd / 32)];
        for (i, b) in kp_vec.iter_mut().enumerate() {
            *b = ((i * 53 + 7) & 0xFF) as u8;
        }
        for (i, s) in ks_vec.iter_mut().enumerate() {
            *s = 124 + (i % 5) as u8;
        }
        let kp = Ds41SharedBuffer::from_bytes(&kp_vec).unwrap();
        let ks = Ds41SharedBuffer::from_bytes(&ks_vec).unwrap();
        let q: Vec<f32> = (0..n_ih * ihd)
            .map(|i| (((i * 19 + 1) % 23) as f32 - 11.0) * 0.03)
            .collect();
        let w_proj: Vec<f32> = (0..n_ih).map(|h| 0.02 * (h as f32 + 1.0)).collect();

        let gpu = gpu_ds41_indexer_score_fp4(&kp, &ks, &q, &w_proj, avail_k, q_comp_len, n_ih, ihd)
            .unwrap();
        let mut max_err = 0.0_f32;
        for j in 0..avail_k {
            if j >= q_comp_len {
                assert!(gpu[j].is_infinite() && gpu[j].is_sign_negative());
                continue;
            }
            let mut sum = 0.0_f32;
            for h in 0..n_ih {
                let mut dot = 0.0_f32;
                for d in 0..ihd {
                    let sc = ue8m0_to_f32(ks_vec[j * (ihd / 32) + d / 32]);
                    let pb = kp_vec[j * (ihd / 2) + d / 2];
                    let nib = if d % 2 == 0 {
                        pb & 0x0F
                    } else {
                        (pb >> 4) & 0x0F
                    };
                    let kv = bf16_to_f32(f32_to_bf16(fp4_e2m1_to_f32(nib) * sc));
                    dot += q[h * ihd + d] * kv;
                }
                sum += dot.max(0.0) * w_proj[h];
            }
            max_err = max_err.max((gpu[j] - sum).abs());
        }
        assert!(max_err < 1e-3, "Indexer FP4 GPU vs CPU err {max_err}");
    }

    #[test]
    fn metal_ds41_1m_context_indexer_524k_slots_live_gpu_speed() {
        // 524,288 compressed slots = full 1,048,576 (1M) token context at ratio=2 (35.6 MB packed!).
        let avail_k = 524_288_usize;
        let n_ih = 32_usize;
        let ihd = 128_usize;
        let kp = Ds41SharedBuffer::alloc_zeroed(avail_k * (ihd / 2)).unwrap();
        let ks = Ds41SharedBuffer::from_bytes(&vec![127_u8; avail_k * (ihd / 32)]).unwrap();
        let q = vec![0.125_f32; n_ih * ihd];
        let w_proj = vec![0.05_f32; n_ih];
        // Warmup
        let _ =
            gpu_ds41_indexer_score_fp4(&kp, &ks, &q, &w_proj, avail_k, avail_k, n_ih, ihd).unwrap();
        let t0 = std::time::Instant::now();
        let scores =
            gpu_ds41_indexer_score_fp4(&kp, &ks, &q, &w_proj, avail_k, avail_k, n_ih, ihd).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(scores.len(), avail_k);
        assert!(scores[0].is_finite());
        assert!(
            ms < 50.0,
            "1M-context GPU indexer scan took {ms:.2} ms (expected < 50 ms on Apple Silicon)"
        );
        eprintln!(
            "METAL_1M_INDEXER_524K: packed_bytes={} score_ms={:.2}",
            kp.len() + ks.len(),
            ms
        );
    }

    #[test]
    fn metal_ds41_ih4_swar_all_rates_match_cpu_codec() {
        use tensvode_quant_codec::{Ih4Rate, decode_ih4_swar, encode_ih4_swar};

        let rows = 128_usize;
        let cols = 512_usize;
        let group_size = 32_usize;
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i * 23 + 7) % 31) as f32 - 15.0) * 0.04)
            .collect();
        let w_f32: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 19 + 11) % 37) as f32 - 18.0) * 0.03)
            .collect();

        for rate in [
            Ih4Rate::Bpw05,
            Ih4Rate::Bpw10,
            Ih4Rate::Bpw15,
            Ih4Rate::Bpw20,
            Ih4Rate::Bpw25,
            Ih4Rate::Bpw30,
            Ih4Rate::Bpw40,
            Ih4Rate::Bpw45,
        ] {
            let mut all_words = Vec::new();
            let mut all_scales = Vec::new();
            let mut ref_y = vec![0.0_f32; rows];
            for r in 0..rows {
                let enc =
                    encode_ih4_swar(&w_f32[r * cols..(r + 1) * cols], rate, group_size).unwrap();
                let dec = decode_ih4_swar(&enc).unwrap();
                let mut acc = 0.0_f64;
                for c in 0..cols {
                    acc += f64::from(dec[c]) * f64::from(x[c]);
                }
                ref_y[r] = acc as f32;
                all_words.extend_from_slice(&enc.swar_words);
                all_scales.extend_from_slice(&enc.scales_f16_le);
            }
            let sb_w = Ds41SharedBuffer::from_u32_slice(&all_words).unwrap();
            let sb_s = Ds41SharedBuffer::from_bytes(&all_scales).unwrap();
            let gpu_y = gpu_ds41_resident_gemv(
                Ds41ResidentLinearRef::Ih4Swar {
                    swar_words: &sb_w,
                    scales: &sb_s,
                    rows,
                    cols,
                    group_size,
                    bits_per_4: rate.bits_per_4(),
                },
                &x,
                false,
            )
            .unwrap();
            let max_err = gpu_y
                .iter()
                .zip(ref_y.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err < 1e-3,
                "IH-4 SWAR rate={rate:?} (b4={}) Metal vs CPU err {max_err}",
                rate.bits_per_4()
            );
        }
    }
}
