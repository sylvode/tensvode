//! Quantized weight (Q4_0) and symmetric INT8 KV cache support for the Apple Silicon
//! GPU-resident Metal Transformer decode session.

use crate::metal_gpu_exec::f32_to_f16_bits;

/// Number of weights per Q4_0 quantization block.
pub const Q4_0_BLOCK_ELEMS: usize = 32;

/// Encoded byte size of a single Q4_0 block (2-byte FP16 scale + 16 packed 4-bit nibble bytes).
pub const Q4_0_BLOCK_BYTES: usize = 18;

/// Weight storage precision for linear projections in `MetalResidentDecodeSession`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResidentWeightPrecision {
    /// IEEE-754 FP16 transposed `[out_features, in_features]` weights.
    #[default]
    Fp16,
    /// Block-wise 4-bit symmetric quantized weights (32 weights per 18-byte block).
    Q4_0,
}

/// Key/Value cache storage format in `MetalResidentDecodeSession`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResidentKvFormat {
    /// IEEE-754 FP16 KV cache.
    #[default]
    Fp16,
    /// Per-(position, kv_head) symmetric INT8 KV cache with FP16 scales.
    Int8,
}

/// Configuration options controlling weight precision and KV cache format for
/// `MetalResidentDecodeSession::new_with_options`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResidentSessionOptions {
    pub weight_precision: ResidentWeightPrecision,
    pub kv_format: ResidentKvFormat,
}

/// Transposes a row-major `[in_features, out_features]` FP32 weight matrix into
/// `[out_features, in_features]` Q4_0 packed blocks.
///
/// Each 32-element group along `in_features` is quantized into 18 bytes:
/// - bytes `0..2`: little-endian IEEE-754 `half` scale `d = max_abs / 7.0`
/// - bytes `2..18`: 16 packed bytes where low nibble `(qs[j] & 0x0F) - 8` stores element `j`
///   and high nibble `(qs[j] >> 4) - 8` stores element `j + 16`.
///
/// If `in_features` is not a multiple of 32, the trailing elements of the final block are
/// zero-padded cleanly.
#[must_use]
pub fn pack_f32_to_q4_0_rowmajor(
    weight_in_out: &[f32],
    in_features: usize,
    out_features: usize,
) -> Vec<u8> {
    if in_features == 0 || out_features == 0 {
        return Vec::new();
    }
    let blocks_per_row = in_features.div_ceil(Q4_0_BLOCK_ELEMS);
    let total_bytes = out_features
        .saturating_mul(blocks_per_row)
        .saturating_mul(Q4_0_BLOCK_BYTES);
    let mut out = Vec::with_capacity(total_bytes);
    let mut block_vals = [0.0_f32; Q4_0_BLOCK_ELEMS];

    for col in 0..out_features {
        for b in 0..blocks_per_row {
            let k_base = b * Q4_0_BLOCK_ELEMS;
            let mut max_abs = 0.0_f32;
            for (j, slot) in block_vals.iter_mut().enumerate() {
                let k = k_base + j;
                let v = if k < in_features {
                    weight_in_out[k * out_features + col]
                } else {
                    0.0_f32
                };
                *slot = v;
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }

            let d = if max_abs > 0.0 {
                max_abs / 7.0_f32
            } else {
                0.0_f32
            };
            let inv_d = if d > 0.0 { 1.0_f32 / d } else { 0.0_f32 };
            let d_bits = f32_to_f16_bits(d).to_le_bytes();
            out.push(d_bits[0]);
            out.push(d_bits[1]);

            for j in 0..16 {
                let q_lo = quantize_q4_nibble(block_vals[j], inv_d);
                let q_hi = quantize_q4_nibble(block_vals[j + 16], inv_d);
                out.push((q_lo & 0x0F) | ((q_hi & 0x0F) << 4));
            }
        }
    }
    out
}

#[inline]
fn quantize_q4_nibble(val: f32, inv_d: f32) -> u8 {
    let q = (val * inv_d).round().clamp(-8.0_f32, 7.0_f32) as i32;
    (q + 8) as u8
}

/// Embedded Metal Shading Language kernels for Q4_0 resident GEMV and symmetric INT8 KV
/// RoPE write + parallel Split-KV Flash-Decoding.
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(crate) const MSL_RESIDENT_QUANT_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct GemvQ4BiasParams {
    uint k;
    uint n;
    uint blocks_per_row;
    uint has_bias;
};

struct RopeKvInt8Params {
    uint pos;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint kv_dim;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct GqaDecodeInt8Params {
    uint pos;
    uint num_q_heads;
    uint num_kv_heads;
    uint gqa_ratio;
    uint head_dim;
    uint kv_dim;
    uint _pad0;
    uint _pad1;
};

// SIMD-group 32-thread fused Q4_0 dequantization GEMV with optional FP32 bias.
// Dispatched with threadsPerThreadgroup = (32, 4, 1) -> 4 output rows per threadgroup.
kernel void tv_msl_gemv_q4_0_bias_simd(
    device const float* X [[buffer(0)]],
    device const uchar* Q4 [[buffer(1)]],
    device const float* Bias [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant GemvQ4BiasParams& params [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint col = tgid.x * 4u + tptg.y;
    if (col >= params.n) {
        return;
    }
    uint blocks = params.blocks_per_row;
    uint row_byte_off = col * blocks * 18u;
    float acc = 0.0f;
    for (uint b = lane; b < blocks; b += 32u) {
        device const uchar* blk = Q4 + row_byte_off + b * 18u;
        ushort d_bits = ushort(blk[0]) | (ushort(blk[1]) << 8u);
        float d = float(as_type<half>(d_bits));
        uint k_base = b * 32u;
        float sub = 0.0f;
        if (k_base + 32u <= params.k) {
            device const float* xb = X + k_base;
            for (uint j = 0u; j < 16u; ++j) {
                uchar q = blk[2u + j];
                float w_lo = float(int(q & 0x0Fu) - 8);
                float w_hi = float(int(q >> 4u) - 8);
                sub = fma(w_lo, xb[j], sub);
                sub = fma(w_hi, xb[j + 16u], sub);
            }
        } else {
            for (uint j = 0u; j < 16u; ++j) {
                uchar q = blk[2u + j];
                uint idx_lo = k_base + j;
                uint idx_hi = k_base + j + 16u;
                if (idx_lo < params.k) {
                    float w_lo = float(int(q & 0x0Fu) - 8);
                    sub = fma(w_lo, X[idx_lo], sub);
                }
                if (idx_hi < params.k) {
                    float w_hi = float(int(q >> 4u) - 8);
                    sub = fma(w_hi, X[idx_hi], sub);
                }
            }
        }
        acc = fma(d, sub, acc);
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        if (params.has_bias != 0u) {
            sum += Bias[col];
        }
        Y[col] = sum;
    }
}

// SIMD-group 32-thread fused Q4_0 GEMV with residual accumulation: Hidden[col] += dot(Q4[col,:], X).
kernel void tv_msl_gemv_q4_0_add_res_simd(
    device const float* X [[buffer(0)]],
    device const uchar* Q4 [[buffer(1)]],
    device float* Hidden [[buffer(2)]],
    constant GemvQ4BiasParams& params [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint col = tgid.x * 4u + tptg.y;
    if (col >= params.n) {
        return;
    }
    uint blocks = params.blocks_per_row;
    uint row_byte_off = col * blocks * 18u;
    float acc = 0.0f;
    for (uint b = lane; b < blocks; b += 32u) {
        device const uchar* blk = Q4 + row_byte_off + b * 18u;
        ushort d_bits = ushort(blk[0]) | (ushort(blk[1]) << 8u);
        float d = float(as_type<half>(d_bits));
        uint k_base = b * 32u;
        float sub = 0.0f;
        if (k_base + 32u <= params.k) {
            device const float* xb = X + k_base;
            for (uint j = 0u; j < 16u; ++j) {
                uchar q = blk[2u + j];
                float w_lo = float(int(q & 0x0Fu) - 8);
                float w_hi = float(int(q >> 4u) - 8);
                sub = fma(w_lo, xb[j], sub);
                sub = fma(w_hi, xb[j + 16u], sub);
            }
        } else {
            for (uint j = 0u; j < 16u; ++j) {
                uchar q = blk[2u + j];
                uint idx_lo = k_base + j;
                uint idx_hi = k_base + j + 16u;
                if (idx_lo < params.k) {
                    float w_lo = float(int(q & 0x0Fu) - 8);
                    sub = fma(w_lo, X[idx_lo], sub);
                }
                if (idx_hi < params.k) {
                    float w_hi = float(int(q >> 4u) - 8);
                    sub = fma(w_hi, X[idx_hi], sub);
                }
            }
        }
        acc = fma(d, sub, acc);
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        Hidden[col] += sum;
    }
}

// NeoX half-split RoPE on Q & K + per-(pos, kv_head) symmetric INT8 quantization writing
// `char` KV cache and `half` per-head scales.
// Dispatched with 1 SIMD group (32 threads) per query head: grid = (num_q_heads, 1, 1).
kernel void tv_msl_rope_kv_write_int8(
    device float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const float* InvFreqs [[buffer(3)]],
    device char* K_cache [[buffer(4)]],
    device char* V_cache [[buffer(5)]],
    device half* K_scales [[buffer(6)]],
    device half* V_scales [[buffer(7)]],
    constant RopeKvInt8Params& params [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint head = tgid;
    if (head >= params.num_q_heads) {
        return;
    }
    uint half_dim = params.head_dim >> 1u;
    uint q_base = head * params.head_dim;

    for (uint i = lane; i < half_dim; i += 32u) {
        float angle = float(params.pos) * InvFreqs[i];
        float cs = cos(angle);
        float sn = sin(angle);
        float q0 = Q[q_base + i];
        float q1 = Q[q_base + half_dim + i];
        Q[q_base + i] = q0 * cs - q1 * sn;
        Q[q_base + half_dim + i] = q1 * cs + q0 * sn;
    }

    if (head < params.num_kv_heads) {
        uint kv_head_base = head * params.head_dim;
        float rk0_reg[4];
        float rk1_reg[4];
        float v0_reg[4];
        float v1_reg[4];
        float k_max = 0.0f;
        float v_max = 0.0f;

        uint num_pair_chunks = (half_dim + 31u) >> 5u;
        for (uint c = 0u; c < num_pair_chunks; ++c) {
            uint i = c * 32u + lane;
            if (i < half_dim) {
                float angle = float(params.pos) * InvFreqs[i];
                float cs = cos(angle);
                float sn = sin(angle);
                float k0 = K[kv_head_base + i];
                float k1 = K[kv_head_base + half_dim + i];
                float rk0 = k0 * cs - k1 * sn;
                float rk1 = k1 * cs + k0 * sn;
                float vv0 = V[kv_head_base + i];
                float vv1 = V[kv_head_base + half_dim + i];
                rk0_reg[c] = rk0;
                rk1_reg[c] = rk1;
                v0_reg[c] = vv0;
                v1_reg[c] = vv1;
                k_max = max(k_max, max(fabs(rk0), fabs(rk1)));
                v_max = max(v_max, max(fabs(vv0), fabs(vv1)));
            }
        }

        float k_absmax = simd_max(k_max);
        float v_absmax = simd_max(v_max);
        float k_scale = (k_absmax > 0.0f) ? (k_absmax / 127.0f) : 1.0f;
        float v_scale = (v_absmax > 0.0f) ? (v_absmax / 127.0f) : 1.0f;
        float k_inv = (k_absmax > 0.0f) ? (127.0f / k_absmax) : 0.0f;
        float v_inv = (v_absmax > 0.0f) ? (127.0f / v_absmax) : 0.0f;

        if (lane == 0u) {
            uint scale_idx = params.pos * params.num_kv_heads + head;
            K_scales[scale_idx] = half(k_scale);
            V_scales[scale_idx] = half(v_scale);
        }

        uint cache_base = params.pos * params.kv_dim + kv_head_base;
        for (uint c = 0u; c < num_pair_chunks; ++c) {
            uint i = c * 32u + lane;
            if (i < half_dim) {
                K_cache[cache_base + i] = char(clamp(rint(rk0_reg[c] * k_inv), -127.0f, 127.0f));
                K_cache[cache_base + half_dim + i] =
                    char(clamp(rint(rk1_reg[c] * k_inv), -127.0f, 127.0f));
                V_cache[cache_base + i] = char(clamp(rint(v0_reg[c] * v_inv), -127.0f, 127.0f));
                V_cache[cache_base + half_dim + i] =
                    char(clamp(rint(v1_reg[c] * v_inv), -127.0f, 127.0f));
            }
        }
    }
}

// Parallel Split-KV threadgroup Flash-Decoding over symmetric INT8 KV cache + FP16 scales.
// Dispatched with 1 threadgroup per query head (128 threads = 4 SIMD groups).
kernel void tv_msl_gqa_decode_int8kv_simd(
    device const float* Q [[buffer(0)]],
    device const char* K_cache [[buffer(1)]],
    device const char* V_cache [[buffer(2)]],
    device const half* K_scales [[buffer(3)]],
    device const half* V_scales [[buffer(4)]],
    device float* Out [[buffer(5)]],
    constant GqaDecodeInt8Params& params [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint qh = tgid;
    if (qh >= params.num_q_heads) {
        return;
    }

    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_acc[4 * 256];

    uint q_base = qh * params.head_dim;
    uint kv_head = qh / params.gqa_ratio;
    uint kv_len = params.pos + 1u;
    float scale = rsqrt(float(params.head_dim));
    uint num_chunks = (params.head_dim + 31u) >> 5u;

    float q_reg[8];
    float acc_reg[8];
    for (uint c = 0u; c < num_chunks; ++c) {
        uint d = c * 32u + lane;
        q_reg[c] = (d < params.head_dim) ? Q[q_base + d] : 0.0f;
        acc_reg[c] = 0.0f;
    }

    float m_sg = -INFINITY;
    float l_sg = 0.0f;

    for (uint t = sg_id; t < kv_len; t += 4u) {
        uint kv_base = t * params.kv_dim + kv_head * params.head_dim;
        uint scale_idx = t * params.num_kv_heads + kv_head;
        float k_scale = float(K_scales[scale_idx]);
        float v_scale = float(V_scales[scale_idx]);

        float dot = 0.0f;
        for (uint c = 0u; c < num_chunks; ++c) {
            uint d = c * 32u + lane;
            if (d < params.head_dim) {
                dot = fma(q_reg[c], float(K_cache[kv_base + d]), dot);
            }
        }
        float score = simd_sum(dot) * k_scale * scale;
        float m_new = max(m_sg, score);
        float alpha = (t == sg_id) ? 0.0f : exp(m_sg - m_new);
        float beta = exp(score - m_new);
        float beta_v = beta * v_scale;
        l_sg = l_sg * alpha + beta;
        for (uint c = 0u; c < num_chunks; ++c) {
            uint d = c * 32u + lane;
            if (d < params.head_dim) {
                acc_reg[c] = fma(beta_v, float(V_cache[kv_base + d]), acc_reg[c] * alpha);
            }
        }
        m_sg = m_new;
    }

    if (lane == 0u) {
        tg_m[sg_id] = m_sg;
        tg_l[sg_id] = l_sg;
    }
    for (uint c = 0u; c < num_chunks; ++c) {
        uint d = c * 32u + lane;
        if (d < params.head_dim) {
            tg_acc[sg_id * 256u + d] = acc_reg[c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float m_global = -INFINITY;
        for (uint g = 0u; g < 4u; ++g) {
            if (tg_l[g] > 0.0f) {
                m_global = max(m_global, tg_m[g]);
            }
        }
        float l_total = 0.0f;
        float merged[8];
        for (uint c = 0u; c < num_chunks; ++c) {
            merged[c] = 0.0f;
        }
        for (uint g = 0u; g < 4u; ++g) {
            if (tg_l[g] > 0.0f) {
                float w_g = exp(tg_m[g] - m_global);
                l_total += tg_l[g] * w_g;
                for (uint c = 0u; c < num_chunks; ++c) {
                    uint d = c * 32u + lane;
                    if (d < params.head_dim) {
                        merged[c] = fma(w_g, tg_acc[g * 256u + d], merged[c]);
                    }
                }
            }
        }
        float inv_l = 1.0f / max(l_total, 1e-12f);
        for (uint c = 0u; c < num_chunks; ++c) {
            uint d = c * 32u + lane;
            if (d < params.head_dim) {
                Out[q_base + d] = merged[c] * inv_l;
            }
        }
    }
}
"#;

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::metal_gpu_exec::f16_bits_to_f32;

    #[test]
    fn pack_f32_to_q4_0_rowmajor_handles_padding_and_roundtrip_accuracy() {
        let in_features = 40;
        let out_features = 5;
        let mut weights = vec![0.0_f32; in_features * out_features];
        for k in 0..in_features {
            for col in 0..out_features {
                weights[k * out_features + col] =
                    (((k * 19 + col * 31 + 7) % 61) as f32 - 30.0) * 0.04;
            }
        }
        let packed = pack_f32_to_q4_0_rowmajor(&weights, in_features, out_features);
        let blocks_per_row = in_features.div_ceil(Q4_0_BLOCK_ELEMS);
        assert_eq!(blocks_per_row, 2);
        assert_eq!(
            packed.len(),
            out_features * blocks_per_row * Q4_0_BLOCK_BYTES
        );

        for col in 0..out_features {
            for b in 0..blocks_per_row {
                let off = (col * blocks_per_row + b) * Q4_0_BLOCK_BYTES;
                let d_bits = u16::from_le_bytes([packed[off], packed[off + 1]]);
                let d = f16_bits_to_f32(d_bits);
                for j in 0..16 {
                    let q = packed[off + 2 + j];
                    let w_lo = ((i32::from(q & 0x0F)) - 8) as f32 * d;
                    let w_hi = ((i32::from(q >> 4)) - 8) as f32 * d;
                    let idx_lo = b * 32 + j;
                    let idx_hi = b * 32 + j + 16;
                    if idx_lo < in_features {
                        let orig = weights[idx_lo * out_features + col];
                        assert!(
                            (orig - w_lo).abs() <= d * 0.6 + 1e-3,
                            "Q4_0 lo mismatch at col={col} k={idx_lo}: orig={orig}, deq={w_lo}, d={d}"
                        );
                    } else {
                        assert_eq!(w_lo, 0.0);
                    }
                    if idx_hi < in_features {
                        let orig = weights[idx_hi * out_features + col];
                        assert!(
                            (orig - w_hi).abs() <= d * 0.6 + 1e-3,
                            "Q4_0 hi mismatch at col={col} k={idx_hi}: orig={orig}, deq={w_hi}, d={d}"
                        );
                    } else {
                        assert_eq!(w_hi, 0.0);
                    }
                }
            }
        }
    }
}
