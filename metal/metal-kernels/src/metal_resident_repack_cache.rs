//! Embedded MSL decode shader library, quantized weight repacking/upload, and
//! per-layer KV-cache & scratch allocation for `MetalResidentDecodeSession`.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLCreateSystemDefaultDevice, MTLDevice};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::DeviceId;

use crate::metal_gpu_exec::imp::{
    alloc_shared_buffer, compile_library, create_shared_f32_buffer, create_shared_u8_buffer,
    create_shared_u16_buffer, pipeline_from_library,
};
use crate::metal_gpu_exec::{convert_f32_to_f16, transpose_f32_kn_to_f16_nk};
use crate::metal_resident::{
    MetalResidentDecodeSession, ResidentLayerWeightsRef, ResidentTransformerSpec,
    validate_session_inputs,
};
use crate::metal_resident_quant::{
    MSL_RESIDENT_QUANT_SOURCE, ResidentKvFormat, ResidentSessionOptions, ResidentWeightPrecision,
    pack_f32_to_q4_0_rowmajor,
};

pub(crate) const MSL_RESIDENT_DECODE_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct EmbedParams {
    uint token_id;
    uint hidden_dim;
    uint vocab_size;
    uint _pad;
};

struct RmsNorm1RowParams {
    uint hidden;
    float eps;
    uint _pad0;
    uint _pad1;
};

struct GemvBiasParams {
    uint k;
    uint n;
    uint has_bias;
    uint _pad;
};

struct RopeKvParams {
    uint pos;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint kv_dim;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct GqaDecodeParams {
    uint pos;
    uint num_q_heads;
    uint gqa_ratio;
    uint head_dim;
    uint kv_dim;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct SwiGluParams {
    uint n;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct ArgmaxParams {
    uint vocab_size;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// 1. Token embedding lookup from resident FP16 embedding table into FP32 hidden state.
kernel void tv_msl_embed_f16(
    device const half* Embed [[buffer(0)]],
    device float* Hidden [[buffer(1)]],
    constant EmbedParams& params [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= params.hidden_dim) {
        return;
    }
    uint row = min(params.token_id, params.vocab_size - 1u);
    Hidden[gid] = float(Embed[row * params.hidden_dim + gid]);
}

// 2. Single-row SIMD-group parallel RMSNorm executed in 1 threadgroup of 256 threads (8 SIMD groups).
kernel void tv_msl_rmsnorm_1row_simd(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant RmsNorm1RowParams& params [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sg_sums[8];
    float sq = 0.0f;
    for (uint i = tid; i < params.hidden; i += 256u) {
        float v = X[i];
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
        Y[i] = X[i] * inv_rms * W[i];
    }
}

// 3. SIMD-group FP16 GEMV with optional FP32 bias addition.
// Dispatched with threadsPerThreadgroup = (32, 4, 1) -> 4 output rows per threadgroup.
kernel void tv_msl_gemv_f16_bias_simd(
    device const float* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device const float* Bias [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant GemvBiasParams& params [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint col = tgid.x * 4u + tptg.y;
    if (col >= params.n) {
        return;
    }
    device const half* w_row = W + col * params.k;
    float acc = 0.0f;
    if ((params.k & 3u) == 0u) {
        uint k4 = params.k >> 2u;
        device const half4* w4 = reinterpret_cast<device const half4*>(w_row);
        device const float4* x4 = reinterpret_cast<device const float4*>(X);
        float4 acc4 = float4(0.0f);
        for (uint i = lane; i < k4; i += 32u) {
            acc4 = fma(float4(w4[i]), x4[i], acc4);
        }
        acc = (acc4.x + acc4.y) + (acc4.z + acc4.w);
    } else {
        for (uint i = lane; i < params.k; i += 32u) {
            acc = fma(float(w_row[i]), X[i], acc);
        }
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        if (params.has_bias != 0u) {
            sum += Bias[col];
        }
        Y[col] = sum;
    }
}

// 4. NeoX half-split RoPE applied to Q (in-place) and K, plus fused FP16 KV cache write at `pos`.
// Pair indexing (i, i + head_dim / 2) matches `tensvode_model_rope::apply_rope_with_positions`.
kernel void tv_msl_rope_kv_write_f16(
    device float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const float* InvFreqs [[buffer(3)]],
    device half* K_cache [[buffer(4)]],
    device half* V_cache [[buffer(5)]],
    constant RopeKvParams& params [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x;
    uint head = gid.y;
    uint half_dim = params.head_dim >> 1u;
    if (i >= half_dim || head >= params.num_q_heads) {
        return;
    }
    float angle = float(params.pos) * InvFreqs[i];
    float cs = cos(angle);
    float sn = sin(angle);

    uint q_base = head * params.head_dim;
    float q0 = Q[q_base + i];
    float q1 = Q[q_base + half_dim + i];
    Q[q_base + i] = q0 * cs - q1 * sn;
    Q[q_base + half_dim + i] = q1 * cs + q0 * sn;

    if (head < params.num_kv_heads) {
        uint kv_head_base = head * params.head_dim;
        float k0 = K[kv_head_base + i];
        float k1 = K[kv_head_base + half_dim + i];
        float rk0 = k0 * cs - k1 * sn;
        float rk1 = k1 * cs + k0 * sn;
        uint cache_base = params.pos * params.kv_dim + kv_head_base;
        K_cache[cache_base + i] = half(rk0);
        K_cache[cache_base + half_dim + i] = half(rk1);
        V_cache[cache_base + i] = half(V[kv_head_base + i]);
        V_cache[cache_base + half_dim + i] = half(V[kv_head_base + half_dim + i]);
    }
}

// 5. Parallel Split-KV threadgroup Flash-Decoding over resident FP16 KV cache (0..=pos).
// Dispatched with 1 threadgroup per query head (128 threads = 4 SIMD groups).
// Each SIMD group processes disjoint KV positions `t = sg_id; t < kv_len; t += 4` with online
// softmax, then all 4 SIMD groups merge in O(1) via threadgroup shared memory.
kernel void tv_msl_gqa_decode_f16kv_simd(
    device const float* Q [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant GqaDecodeParams& params [[buffer(4)]],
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

// 6. SIMD-group FP16 GEMV fused with residual accumulation: Hidden[col] += dot(W[col, :], X[:]).
kernel void tv_msl_gemv_f16_add_res_simd(
    device const float* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device float* Hidden [[buffer(2)]],
    constant GemvBiasParams& params [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint col = tgid.x * 4u + tptg.y;
    if (col >= params.n) {
        return;
    }
    device const half* w_row = W + col * params.k;
    float acc = 0.0f;
    if ((params.k & 3u) == 0u) {
        uint k4 = params.k >> 2u;
        device const half4* w4 = reinterpret_cast<device const half4*>(w_row);
        device const float4* x4 = reinterpret_cast<device const float4*>(X);
        float4 acc4 = float4(0.0f);
        for (uint i = lane; i < k4; i += 32u) {
            acc4 = fma(float4(w4[i]), x4[i], acc4);
        }
        acc = (acc4.x + acc4.y) + (acc4.z + acc4.w);
    } else {
        for (uint i = lane; i < params.k; i += 32u) {
            acc = fma(float(w_row[i]), X[i], acc);
        }
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        Hidden[col] += sum;
    }
}

// 7. In-place SwiGLU activation: Gate[i] = silu(Gate[i]) * Up[i].
kernel void tv_msl_swiglu_mul(
    device float* Gate [[buffer(0)]],
    device const float* Up [[buffer(1)]],
    constant SwiGluParams& params [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= params.n) {
        return;
    }
    float g = Gate[gid];
    float silu = g / (1.0f + exp(-g));
    Gate[gid] = silu * Up[gid];
}

// 8. Single-threadgroup greedy argmax over FP32 logits.
kernel void tv_msl_argmax_f32(
    device const float* Logits [[buffer(0)]],
    device uint* OutIdx [[buffer(1)]],
    constant ArgmaxParams& params [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sg_val[8];
    threadgroup uint sg_idx[8];

    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = tid; i < params.vocab_size; i += 256u) {
        float v = Logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    for (uint offset = 16u; offset > 0u; offset >>= 1u) {
        float other_v = simd_shuffle_down(best_v, offset);
        uint other_i = simd_shuffle_down(best_i, offset);
        if (other_v > best_v || (other_v == best_v && other_i < best_i)) {
            best_v = other_v;
            best_i = other_i;
        }
    }

    if (simd_lane_id == 0u) {
        sg_val[simd_group_id] = best_v;
        sg_idx[simd_group_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float final_v = sg_val[0];
        uint final_i = sg_idx[0];
        for (uint g = 1u; g < 8u; ++g) {
            if (sg_val[g] > final_v || (sg_val[g] == final_v && sg_idx[g] < final_i)) {
                final_v = sg_val[g];
                final_i = sg_idx[g];
            }
        }
        OutIdx[0] = final_i;
    }
}
"#;

pub(crate) struct ResidentLayerBuffers {
    pub(crate) attn_norm: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) q_w: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) k_w: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) v_w: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) o_w: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) q_bias: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    pub(crate) k_bias: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    pub(crate) v_bias: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    pub(crate) ffn_norm: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) gate_w: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) up_w: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) down_w: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) k_cache: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) v_cache: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) k_scales: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    pub(crate) v_scales: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
}

fn upload_linear_weight(
    device: &ProtocolObject<dyn MTLDevice>,
    weight_in_out: &[f32],
    in_features: usize,
    out_features: usize,
    precision: ResidentWeightPrecision,
) -> CoreResult<Retained<ProtocolObject<dyn MTLBuffer>>> {
    match precision {
        ResidentWeightPrecision::Fp16 => {
            let transposed = transpose_f32_kn_to_f16_nk(weight_in_out, in_features, out_features);
            create_shared_u16_buffer(device, &transposed)
        }
        ResidentWeightPrecision::Q4_0 => {
            let packed = pack_f32_to_q4_0_rowmajor(weight_in_out, in_features, out_features);
            create_shared_u8_buffer(device, &packed)
        }
    }
}

impl MetalResidentDecodeSession {
    /// Uploads all Transformer weights once as GPU-resident FP16 buffers, pre-allocates
    /// scratch activations and per-layer FP16 KV caches, and compiles all fused decode PSOs.
    pub fn new(
        spec: ResidentTransformerSpec,
        embed_table: &[f32],
        layers: &[ResidentLayerWeightsRef<'_>],
        final_norm: &[f32],
        lm_head_w: &[f32],
    ) -> CoreResult<Self> {
        Self::new_with_options(
            spec,
            embed_table,
            layers,
            final_norm,
            lm_head_w,
            ResidentSessionOptions::default(),
        )
    }

    /// Uploads all Transformer weights with configurable weight precision (`Fp16` or `Q4_0`)
    /// and KV cache format (`Fp16` or symmetric `Int8`), pre-allocates scratch activations
    /// and per-layer KV caches, and compiles all fused decode PSOs.
    pub fn new_with_options(
        spec: ResidentTransformerSpec,
        embed_table: &[f32],
        layers: &[ResidentLayerWeightsRef<'_>],
        final_norm: &[f32],
        lm_head_w: &[f32],
        options: ResidentSessionOptions,
    ) -> CoreResult<Self> {
        validate_session_inputs(&spec, embed_table, layers, final_norm, lm_head_w)?;

        let device = MTLCreateSystemDefaultDevice().ok_or(CoreError::Unsupported(
            "MTLCreateSystemDefaultDevice returned nil",
        ))?;
        let queue = device.newCommandQueue().ok_or(CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "MTLDevice::newCommandQueue returned nil",
        })?;

        let lib = compile_library(&device, MSL_RESIDENT_DECODE_SOURCE)?;
        let quant_lib = if options.weight_precision == ResidentWeightPrecision::Q4_0
            || options.kv_format == ResidentKvFormat::Int8
        {
            Some(compile_library(&device, MSL_RESIDENT_QUANT_SOURCE)?)
        } else {
            None
        };

        let embed_pso = pipeline_from_library(&device, &lib, "tv_msl_embed_f16")?;
        let rmsnorm_pso = pipeline_from_library(&device, &lib, "tv_msl_rmsnorm_1row_simd")?;
        let (gemv_bias_pso, gemv_add_res_pso) = match options.weight_precision {
            ResidentWeightPrecision::Fp16 => (
                pipeline_from_library(&device, &lib, "tv_msl_gemv_f16_bias_simd")?,
                pipeline_from_library(&device, &lib, "tv_msl_gemv_f16_add_res_simd")?,
            ),
            ResidentWeightPrecision::Q4_0 => {
                let qlib = quant_lib.as_deref().ok_or(CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "quantized MSL library not initialized",
                })?;
                (
                    pipeline_from_library(&device, qlib, "tv_msl_gemv_q4_0_bias_simd")?,
                    pipeline_from_library(&device, qlib, "tv_msl_gemv_q4_0_add_res_simd")?,
                )
            }
        };
        let (rope_kv_pso, gqa_decode_pso) = match options.kv_format {
            ResidentKvFormat::Fp16 => (
                pipeline_from_library(&device, &lib, "tv_msl_rope_kv_write_f16")?,
                pipeline_from_library(&device, &lib, "tv_msl_gqa_decode_f16kv_simd")?,
            ),
            ResidentKvFormat::Int8 => {
                let qlib = quant_lib.as_deref().ok_or(CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "quantized MSL library not initialized",
                })?;
                (
                    pipeline_from_library(&device, qlib, "tv_msl_rope_kv_write_int8")?,
                    pipeline_from_library(&device, qlib, "tv_msl_gqa_decode_int8kv_simd")?,
                )
            }
        };
        let swiglu_pso = pipeline_from_library(&device, &lib, "tv_msl_swiglu_mul")?;
        let argmax_pso = pipeline_from_library(&device, &lib, "tv_msl_argmax_f32")?;

        let q_dim = spec.q_dim();
        let kv_dim = spec.kv_dim();
        let kv_elem_bytes = match options.kv_format {
            ResidentKvFormat::Fp16 => core::mem::size_of::<u16>(),
            ResidentKvFormat::Int8 => core::mem::size_of::<i8>(),
        };
        let init_kv_cap = crate::metal_resident_1m::initial_kv_capacity_for_1m(spec.max_seq_len);
        let kv_cache_bytes = init_kv_cap
            .checked_mul(kv_dim)
            .and_then(|n| n.checked_mul(kv_elem_bytes))
            .ok_or(CoreError::InvalidLayout("KV cache byte size overflow"))?;
        let kv_scale_bytes = init_kv_cap
            .checked_mul(spec.num_kv_heads)
            .and_then(|n| n.checked_mul(core::mem::size_of::<u16>()))
            .ok_or(CoreError::InvalidLayout("KV scale byte size overflow"))?;

        let embed_f16 = convert_f32_to_f16(embed_table);
        let embed_buf = create_shared_u16_buffer(&device, &embed_f16)?;
        let final_norm_buf = create_shared_f32_buffer(&device, final_norm)?;
        let lm_head_buf = upload_linear_weight(
            &device,
            lm_head_w,
            spec.hidden_dim,
            spec.vocab_size,
            options.weight_precision,
        )?;

        let inv_freqs_host = crate::metal_resident_1m::compute_yarn_inv_freqs_f32(
            spec.head_dim,
            spec.rope_theta,
            spec.max_seq_len,
        );
        let inv_freqs = create_shared_f32_buffer(&device, &inv_freqs_host)?;
        let dummy_bias = create_shared_f32_buffer(&device, &[0.0_f32])?;

        let mut gpu_layers = Vec::with_capacity(spec.num_layers);
        for layer in layers {
            let attn_norm = create_shared_f32_buffer(&device, layer.attn_norm)?;
            let q_w = upload_linear_weight(
                &device,
                layer.q_w,
                spec.hidden_dim,
                q_dim,
                options.weight_precision,
            )?;
            let k_w = upload_linear_weight(
                &device,
                layer.k_w,
                spec.hidden_dim,
                kv_dim,
                options.weight_precision,
            )?;
            let v_w = upload_linear_weight(
                &device,
                layer.v_w,
                spec.hidden_dim,
                kv_dim,
                options.weight_precision,
            )?;
            let o_w = upload_linear_weight(
                &device,
                layer.o_w,
                q_dim,
                spec.hidden_dim,
                options.weight_precision,
            )?;
            let q_bias = match layer.q_bias {
                Some(b) => Some(create_shared_f32_buffer(&device, b)?),
                None => None,
            };
            let k_bias = match layer.k_bias {
                Some(b) => Some(create_shared_f32_buffer(&device, b)?),
                None => None,
            };
            let v_bias = match layer.v_bias {
                Some(b) => Some(create_shared_f32_buffer(&device, b)?),
                None => None,
            };
            let ffn_norm = create_shared_f32_buffer(&device, layer.ffn_norm)?;
            let gate_w = upload_linear_weight(
                &device,
                layer.gate_w,
                spec.hidden_dim,
                spec.ffn_dim,
                options.weight_precision,
            )?;
            let up_w = upload_linear_weight(
                &device,
                layer.up_w,
                spec.hidden_dim,
                spec.ffn_dim,
                options.weight_precision,
            )?;
            let down_w = upload_linear_weight(
                &device,
                layer.down_w,
                spec.ffn_dim,
                spec.hidden_dim,
                options.weight_precision,
            )?;
            let k_cache = alloc_shared_buffer(&device, kv_cache_bytes)?;
            let v_cache = alloc_shared_buffer(&device, kv_cache_bytes)?;
            let (k_scales, v_scales) = match options.kv_format {
                ResidentKvFormat::Fp16 => (None, None),
                ResidentKvFormat::Int8 => (
                    Some(alloc_shared_buffer(&device, kv_scale_bytes)?),
                    Some(alloc_shared_buffer(&device, kv_scale_bytes)?),
                ),
            };
            gpu_layers.push(ResidentLayerBuffers {
                attn_norm,
                q_w,
                k_w,
                v_w,
                o_w,
                q_bias,
                k_bias,
                v_bias,
                ffn_norm,
                gate_w,
                up_w,
                down_w,
                k_cache,
                v_cache,
                k_scales,
                v_scales,
            });
        }

        let f32_bytes = core::mem::size_of::<f32>();
        let hidden_buf = alloc_shared_buffer(&device, spec.hidden_dim * f32_bytes)?;
        let normed_buf = alloc_shared_buffer(&device, spec.hidden_dim * f32_bytes)?;
        let q_buf = alloc_shared_buffer(&device, q_dim * f32_bytes)?;
        let k_buf = alloc_shared_buffer(&device, kv_dim * f32_bytes)?;
        let v_buf = alloc_shared_buffer(&device, kv_dim * f32_bytes)?;
        let attn_out_buf = alloc_shared_buffer(&device, q_dim * f32_bytes)?;
        let gate_buf = alloc_shared_buffer(&device, spec.ffn_dim * f32_bytes)?;
        let up_buf = alloc_shared_buffer(&device, spec.ffn_dim * f32_bytes)?;
        let logits_buf = alloc_shared_buffer(&device, spec.vocab_size * f32_bytes)?;
        let argmax_buf = alloc_shared_buffer(&device, core::mem::size_of::<u32>())?;

        Ok(Self {
            spec,
            options,
            current_pos: 0,
            kv_capacity: init_kv_cap,
            device,
            queue,
            embed_pso,
            rmsnorm_pso,
            gemv_bias_pso,
            rope_kv_pso,
            gqa_decode_pso,
            gemv_add_res_pso,
            swiglu_pso,
            argmax_pso,
            embed_table: embed_buf,
            layers: gpu_layers,
            final_norm: final_norm_buf,
            lm_head_w: lm_head_buf,
            inv_freqs,
            dummy_bias,
            hidden_buf,
            normed_buf,
            q_buf,
            k_buf,
            v_buf,
            attn_out_buf,
            gate_buf,
            up_buf,
            logits_buf,
            argmax_buf,
        })
    }
}
