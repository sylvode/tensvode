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
