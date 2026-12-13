//! Embedded MSL 2.4/3.0 kernels for batched multi-token resident prefill GEMM.

#![allow(dead_code)]

pub(crate) const MSL_RESIDENT_PREFILL_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct BatchEmbedParams {
    uint batch;
    uint hidden_dim;
    uint vocab_size;
    uint _pad;
    uint token_ids[16];
};

struct BatchRmsNormParams {
    uint batch;
    uint hidden;
    float eps;
    uint _pad;
};

struct BatchGemmFp16Params {
    uint batch;
    uint k;
    uint n;
    uint has_bias;
};

struct BatchGemmQ4Params {
    uint batch;
    uint k;
    uint n;
    uint blocks_per_row;
    uint has_bias;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct BatchRopeKvParams {
    uint start_pos;
    uint batch;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint q_dim;
    uint kv_dim;
    uint _pad;
};

struct BatchGqaCausalParams {
    uint start_pos;
    uint batch;
    uint num_q_heads;
    uint num_kv_heads;
    uint gqa_ratio;
    uint head_dim;
    uint q_dim;
    uint kv_dim;
};

struct BatchSwiGluParams {
    uint total_elems;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// 1. Batched FP16 token embedding lookup: Hidden[b, d] = float(Embed[token_ids[b], d]).
kernel void tv_msl_prefill_embed_f16_batch(
    device const half* Embed [[buffer(0)]],
    device float* Hidden [[buffer(1)]],
    constant BatchEmbedParams& params [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint b = gid.y;
    if (d >= params.hidden_dim || b >= params.batch) {
        return;
    }
    uint row = min(params.token_ids[b], params.vocab_size - 1u);
    Hidden[b * params.hidden_dim + d] = float(Embed[row * params.hidden_dim + d]);
}

// 2. Batched SIMD-group RMSNorm: 1 threadgroup of 256 threads (8 SIMD groups) per token row.
kernel void tv_msl_prefill_rmsnorm_batch(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant BatchRmsNormParams& params [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]])
{
    uint b = tgid;
    if (b >= params.batch) {
        return;
    }
    device const float* x_row = X + b * params.hidden;
    device float* y_row = Y + b * params.hidden;

    threadgroup float sg_sums[8];
    float sq = 0.0f;
    for (uint i = tid; i < params.hidden; i += 256u) {
        float v = x_row[i];
        sq = fma(v, v, sq);
    }
    float sg_sq = simd_sum(sq);
    if (simd_lane_id == 0u) {
        sg_sums[simd_group_id] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group_id == 0u) {
        float v = (simd_lane_id < 8u) ? sg_sums[simd_lane_id] : 0.0f;
        float total_sq = simd_sum(v);
        if (simd_lane_id == 0u) {
            sg_sums[0] = rsqrt(total_sq / float(params.hidden) + params.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = sg_sums[0];
    for (uint i = tid; i < params.hidden; i += 256u) {
        y_row[i] = x_row[i] * inv_rms * W[i];
    }
}

// 3. Batched FP16 tiled GEMM with optional FP32 bias: Y[b, col] = dot(W[col, :], X[b, :]) + bias.
// Reads each FP16 weight row ONCE across all B <= 16 prompt tokens in the chunk.
// Dispatched with threadsPerThreadgroup = (32, 4, 1) -> 4 output columns per threadgroup.
kernel void fp16_gemm_batch_bias(
    device const float* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device const float* Bias [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant BatchGemmFp16Params& params [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint col = tgid.x * 4u + tptg.y;
    if (col >= params.n) {
        return;
    }
    uint batch = min(params.batch, 16u);
    device const half* w_row = W + col * params.k;

    float acc[16];
    #pragma unroll
    for (uint b = 0u; b < 16u; ++b) {
        acc[b] = 0.0f;
    }

    if ((params.k & 3u) == 0u) {
        uint k4 = params.k >> 2u;
        device const half4* w4 = reinterpret_cast<device const half4*>(w_row);
        device const float4* x4 = reinterpret_cast<device const float4*>(X);
        if (batch == 16u) {
            for (uint i = lane; i < k4; i += 32u) {
                float4 wv = float4(w4[i]);
                #pragma unroll
                for (uint b = 0u; b < 16u; ++b) {
                    float4 xv = x4[b * k4 + i];
                    acc[b] = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, acc[b]))));
                }
            }
        } else {
            for (uint i = lane; i < k4; i += 32u) {
                float4 wv = float4(w4[i]);
                #pragma unroll
                for (uint b = 0u; b < 16u; ++b) {
                    if (b < batch) {
                        float4 xv = x4[b * k4 + i];
                        acc[b] = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, acc[b]))));
                    }
                }
            }
        }
    } else {
        for (uint i = lane; i < params.k; i += 32u) {
            float wv = float(w_row[i]);
            #pragma unroll
            for (uint b = 0u; b < 16u; ++b) {
                if (b < batch) {
                    acc[b] = fma(wv, X[b * params.k + i], acc[b]);
                }
            }
        }
    }

    float bias_val = (params.has_bias != 0u) ? Bias[col] : 0.0f;
    #pragma unroll
    for (uint b = 0u; b < 16u; ++b) {
        if (b < batch) {
            float sum = simd_sum(acc[b]);
            if (lane == 0u) {
                Y[b * params.n + col] = sum + bias_val;
            }
        }
    }
}

// 4. Batched FP16 tiled GEMM fused with residual add: Hidden[b, col] += dot(W[col, :], X[b, :]).
kernel void fp16_gemm_batch_add_res(
    device const float* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device float* Hidden [[buffer(2)]],
    constant BatchGemmFp16Params& params [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint col = tgid.x * 4u + tptg.y;
    if (col >= params.n) {
        return;
    }
    uint batch = min(params.batch, 16u);
    device const half* w_row = W + col * params.k;

    float acc[16];
    #pragma unroll
    for (uint b = 0u; b < 16u; ++b) {
        acc[b] = 0.0f;
    }

    if ((params.k & 3u) == 0u) {
        uint k4 = params.k >> 2u;
        device const half4* w4 = reinterpret_cast<device const half4*>(w_row);
        device const float4* x4 = reinterpret_cast<device const float4*>(X);
        if (batch == 16u) {
            for (uint i = lane; i < k4; i += 32u) {
                float4 wv = float4(w4[i]);
                #pragma unroll
                for (uint b = 0u; b < 16u; ++b) {
                    float4 xv = x4[b * k4 + i];
                    acc[b] = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, acc[b]))));
                }
            }
        } else {
            for (uint i = lane; i < k4; i += 32u) {
                float4 wv = float4(w4[i]);
                #pragma unroll
                for (uint b = 0u; b < 16u; ++b) {
                    if (b < batch) {
                        float4 xv = x4[b * k4 + i];
                        acc[b] = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, acc[b]))));
                    }
                }
            }
        }
    } else {
        for (uint i = lane; i < params.k; i += 32u) {
            float wv = float(w_row[i]);
            #pragma unroll
            for (uint b = 0u; b < 16u; ++b) {
                if (b < batch) {
                    acc[b] = fma(wv, X[b * params.k + i], acc[b]);
                }
            }
        }
    }

    #pragma unroll
    for (uint b = 0u; b < 16u; ++b) {
        if (b < batch) {
            float sum = simd_sum(acc[b]);
            if (lane == 0u) {
                Hidden[b * params.n + col] += sum;
            }
        }
    }
}

// 5. Batched Q4_0 dequantized GEMM with optional FP32 bias: Y[b, col] = dot(Q4[col, :], X[b, :]) + bias.
// Each 18-byte Q4_0 block is read and unpacked ONCE across all B <= 16 tokens in the chunk.
kernel void q4_0_gemm_batch_bias(
    device const float* X [[buffer(0)]],
    device const uchar* Q4 [[buffer(1)]],
    device const float* Bias [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant BatchGemmQ4Params& params [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint col = tgid.x * 4u + tptg.y;
    if (col >= params.n) {
        return;
    }
    uint batch = min(params.batch, 16u);
    uint blocks = params.blocks_per_row;
    uint row_byte_off = col * blocks * 18u;

    float acc[16];
    #pragma unroll
    for (uint t = 0u; t < 16u; ++t) {
        acc[t] = 0.0f;
    }

    for (uint blk_idx = lane; blk_idx < blocks; blk_idx += 32u) {
        device const uchar* blk = Q4 + row_byte_off + blk_idx * 18u;
        ushort d_bits = ushort(blk[0]) | (ushort(blk[1]) << 8u);
        float d = float(as_type<half>(d_bits));
        uint k_base = blk_idx * 32u;

        if (k_base + 32u <= params.k) {
            if (batch == 16u) {
                for (uint j = 0u; j < 16u; ++j) {
                    uchar q = blk[2u + j];
                    float w_lo = float(int(q & 0x0Fu) - 8) * d;
                    float w_hi = float(int(q >> 4u) - 8) * d;
                    #pragma unroll
                    for (uint t = 0u; t < 16u; ++t) {
                        device const float* xb = X + t * params.k + k_base;
                        acc[t] = fma(w_lo, xb[j], fma(w_hi, xb[j + 16u], acc[t]));
                    }
                }
            } else {
                for (uint j = 0u; j < 16u; ++j) {
                    uchar q = blk[2u + j];
                    float w_lo = float(int(q & 0x0Fu) - 8) * d;
                    float w_hi = float(int(q >> 4u) - 8) * d;
                    #pragma unroll
                    for (uint t = 0u; t < 16u; ++t) {
                        if (t < batch) {
                            device const float* xb = X + t * params.k + k_base;
                            acc[t] = fma(w_lo, xb[j], fma(w_hi, xb[j + 16u], acc[t]));
                        }
                    }
                }
            }
        } else {
            for (uint j = 0u; j < 16u; ++j) {
                uchar q = blk[2u + j];
                uint idx_lo = k_base + j;
                uint idx_hi = k_base + j + 16u;
                float w_lo = float(int(q & 0x0Fu) - 8) * d;
                float w_hi = float(int(q >> 4u) - 8) * d;
                #pragma unroll
                for (uint t = 0u; t < 16u; ++t) {
                    if (t < batch) {
                        uint row_off = t * params.k;
                        if (idx_lo < params.k) {
                            acc[t] = fma(w_lo, X[row_off + idx_lo], acc[t]);
                        }
                        if (idx_hi < params.k) {
                            acc[t] = fma(w_hi, X[row_off + idx_hi], acc[t]);
                        }
                    }
                }
            }
        }
    }

    float bias_val = (params.has_bias != 0u) ? Bias[col] : 0.0f;
    #pragma unroll
    for (uint t = 0u; t < 16u; ++t) {
        if (t < batch) {
            float sum = simd_sum(acc[t]);
            if (lane == 0u) {
                Y[t * params.n + col] = sum + bias_val;
            }
        }
    }
}

// 6. Batched Q4_0 dequantized GEMM fused with residual add: Hidden[b, col] += dot(Q4[col, :], X[b, :]).
kernel void q4_0_gemm_batch_add_res(
    device const float* X [[buffer(0)]],
    device const uchar* Q4 [[buffer(1)]],
    device float* Hidden [[buffer(2)]],
    constant BatchGemmQ4Params& params [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint col = tgid.x * 4u + tptg.y;
    if (col >= params.n) {
        return;
    }
    uint batch = min(params.batch, 16u);
    uint blocks = params.blocks_per_row;
    uint row_byte_off = col * blocks * 18u;

    float acc[16];
    #pragma unroll
    for (uint t = 0u; t < 16u; ++t) {
        acc[t] = 0.0f;
    }

    for (uint blk_idx = lane; blk_idx < blocks; blk_idx += 32u) {
        device const uchar* blk = Q4 + row_byte_off + blk_idx * 18u;
        ushort d_bits = ushort(blk[0]) | (ushort(blk[1]) << 8u);
        float d = float(as_type<half>(d_bits));
        uint k_base = blk_idx * 32u;

        if (k_base + 32u <= params.k) {
            if (batch == 16u) {
                for (uint j = 0u; j < 16u; ++j) {
                    uchar q = blk[2u + j];
                    float w_lo = float(int(q & 0x0Fu) - 8) * d;
                    float w_hi = float(int(q >> 4u) - 8) * d;
                    #pragma unroll
                    for (uint t = 0u; t < 16u; ++t) {
                        device const float* xb = X + t * params.k + k_base;
                        acc[t] = fma(w_lo, xb[j], fma(w_hi, xb[j + 16u], acc[t]));
                    }
                }
            } else {
                for (uint j = 0u; j < 16u; ++j) {
                    uchar q = blk[2u + j];
                    float w_lo = float(int(q & 0x0Fu) - 8) * d;
                    float w_hi = float(int(q >> 4u) - 8) * d;
                    #pragma unroll
                    for (uint t = 0u; t < 16u; ++t) {
                        if (t < batch) {
                            device const float* xb = X + t * params.k + k_base;
                            acc[t] = fma(w_lo, xb[j], fma(w_hi, xb[j + 16u], acc[t]));
                        }
                    }
                }
            }
        } else {
            for (uint j = 0u; j < 16u; ++j) {
                uchar q = blk[2u + j];
                uint idx_lo = k_base + j;
                uint idx_hi = k_base + j + 16u;
                float w_lo = float(int(q & 0x0Fu) - 8) * d;
                float w_hi = float(int(q >> 4u) - 8) * d;
                #pragma unroll
                for (uint t = 0u; t < 16u; ++t) {
                    if (t < batch) {
                        uint row_off = t * params.k;
                        if (idx_lo < params.k) {
                            acc[t] = fma(w_lo, X[row_off + idx_lo], acc[t]);
                        }
                        if (idx_hi < params.k) {
                            acc[t] = fma(w_hi, X[row_off + idx_hi], acc[t]);
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint t = 0u; t < 16u; ++t) {
        if (t < batch) {
            float sum = simd_sum(acc[t]);
            if (lane == 0u) {
                Hidden[t * params.n + col] += sum;
            }
        }
    }
}

// 7a. Batched NeoX half-split RoPE on Q & K + fused FP16 KV cache write for `start_pos .. start_pos + batch`.
kernel void tv_msl_prefill_rope_kv_write_f16_batch(
    device float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const float* InvFreqs [[buffer(3)]],
    device half* K_cache [[buffer(4)]],
    device half* V_cache [[buffer(5)]],
    constant BatchRopeKvParams& params [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint i = gid.x;
    uint head = gid.y;
    uint b = gid.z;
    uint half_dim = params.head_dim >> 1u;
    if (i >= half_dim || head >= params.num_q_heads || b >= params.batch) {
        return;
    }
    uint pos = params.start_pos + b;
    float angle = float(pos) * InvFreqs[i];
    float cs = cos(angle);
    float sn = sin(angle);

    uint q_base = b * params.q_dim + head * params.head_dim;
    float q0 = Q[q_base + i];
    float q1 = Q[q_base + half_dim + i];
    Q[q_base + i] = q0 * cs - q1 * sn;
    Q[q_base + half_dim + i] = q1 * cs + q0 * sn;

    if (head < params.num_kv_heads) {
        uint kv_in_base = b * params.kv_dim + head * params.head_dim;
        float k0 = K[kv_in_base + i];
        float k1 = K[kv_in_base + half_dim + i];
        float rk0 = k0 * cs - k1 * sn;
        float rk1 = k1 * cs + k0 * sn;
        uint cache_base = pos * params.kv_dim + head * params.head_dim;
        K_cache[cache_base + i] = half(rk0);
        K_cache[cache_base + half_dim + i] = half(rk1);
        V_cache[cache_base + i] = half(V[kv_in_base + i]);
        V_cache[cache_base + half_dim + i] = half(V[kv_in_base + half_dim + i]);
    }
}

// 7b. Batched NeoX half-split RoPE on Q & K + per-(pos, kv_head) symmetric INT8 KV cache write.
// Dispatched with 1 SIMD group (32 threads) per (head, b): grid = (num_q_heads, batch, 1).
kernel void tv_msl_prefill_rope_kv_write_int8_batch(
    device float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const float* InvFreqs [[buffer(3)]],
    device char* K_cache [[buffer(4)]],
    device char* V_cache [[buffer(5)]],
    device half* K_scales [[buffer(6)]],
    device half* V_scales [[buffer(7)]],
    constant BatchRopeKvParams& params [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint head = tgid.x;
    uint b = tgid.y;
    if (head >= params.num_q_heads || b >= params.batch) {
        return;
    }
    uint pos = params.start_pos + b;
    uint half_dim = params.head_dim >> 1u;
    uint q_base = b * params.q_dim + head * params.head_dim;

    for (uint i = lane; i < half_dim; i += 32u) {
        float angle = float(pos) * InvFreqs[i];
        float cs = cos(angle);
        float sn = sin(angle);
        float q0 = Q[q_base + i];
        float q1 = Q[q_base + half_dim + i];
        Q[q_base + i] = q0 * cs - q1 * sn;
        Q[q_base + half_dim + i] = q1 * cs + q0 * sn;
    }

    if (head < params.num_kv_heads) {
        uint kv_in_base = b * params.kv_dim + head * params.head_dim;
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
                float angle = float(pos) * InvFreqs[i];
                float cs = cos(angle);
                float sn = sin(angle);
                float k0 = K[kv_in_base + i];
                float k1 = K[kv_in_base + half_dim + i];
                float rk0 = k0 * cs - k1 * sn;
                float rk1 = k1 * cs + k0 * sn;
                float vv0 = V[kv_in_base + i];
                float vv1 = V[kv_in_base + half_dim + i];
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
            uint scale_idx = pos * params.num_kv_heads + head;
            K_scales[scale_idx] = half(k_scale);
            V_scales[scale_idx] = half(v_scale);
        }

        uint cache_base = pos * params.kv_dim + head * params.head_dim;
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

// 8a. Batched causal multi-token GQA attention over FP16 KV cache.
// Dispatched with 1 threadgroup (128 threads = 4 SIMD groups) per (query_head, token_in_chunk).
kernel void tv_msl_prefill_gqa_causal_f16kv_batch(
    device const float* Q [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant BatchGqaCausalParams& params [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint qh = tgid.x;
    uint b = tgid.y;
    if (qh >= params.num_q_heads || b >= params.batch) {
        return;
    }

    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_acc[4 * 256];

    uint q_base = b * params.q_dim + qh * params.head_dim;
    uint kv_head = qh / params.gqa_ratio;
    uint kv_len = params.start_pos + b + 1u;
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
        float dot = 0.0f;
        for (uint c = 0u; c < num_chunks; ++c) {
            uint d = c * 32u + lane;
            if (d < params.head_dim) {
                dot = fma(q_reg[c], float(K_cache[kv_base + d]), dot);
            }
        }
        float score = simd_sum(dot) * scale;
        float m_new = max(m_sg, score);
        float alpha = (t == sg_id) ? 0.0f : exp(m_sg - m_new);
        float beta = exp(score - m_new);
        l_sg = l_sg * alpha + beta;
        for (uint c = 0u; c < num_chunks; ++c) {
            uint d = c * 32u + lane;
            if (d < params.head_dim) {
                acc_reg[c] = fma(beta, float(V_cache[kv_base + d]), acc_reg[c] * alpha);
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

// 8b. Batched causal multi-token GQA attention over symmetric INT8 KV cache + FP16 scales.
kernel void tv_msl_prefill_gqa_causal_int8kv_batch(
    device const float* Q [[buffer(0)]],
    device const char* K_cache [[buffer(1)]],
    device const char* V_cache [[buffer(2)]],
    device const half* K_scales [[buffer(3)]],
    device const half* V_scales [[buffer(4)]],
    device float* Out [[buffer(5)]],
    constant BatchGqaCausalParams& params [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint qh = tgid.x;
    uint b = tgid.y;
    if (qh >= params.num_q_heads || b >= params.batch) {
        return;
    }

    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_acc[4 * 256];

    uint q_base = b * params.q_dim + qh * params.head_dim;
    uint kv_head = qh / params.gqa_ratio;
    uint kv_len = params.start_pos + b + 1u;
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

// 9. Batched in-place SwiGLU activation: Gate[i] = silu(Gate[i]) * Up[i].
kernel void tv_msl_prefill_swiglu_batch(
    device float* Gate [[buffer(0)]],
    device const float* Up [[buffer(1)]],
    constant BatchSwiGluParams& params [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= params.total_elems) {
        return;
    }
    float g = Gate[gid];
    float silu = g / (1.0f + exp(-g));
    Gate[gid] = silu * Up[gid];
}
"#;
