//! Single-command-buffer GPU-resident Transformer decode session for Apple Silicon Metal.
//!
//! Uploads all Transformer weights once at session creation as transposed `[out, in]` FP16
//! `MTLBuffer`s (`StorageModeShared`), pre-allocates all intermediate activation buffers and the
//! full per-layer FP16 GPU KV cache, and encodes every layer plus final RMSNorm and LM head into
//! a single `MTLCommandBuffer` / `MTLComputeCommandEncoder` per decode token with zero CPU
//! round-trips between layers.

use tensvode_core_error::{CoreError, CoreResult};

/// Static architecture specification for a GPU-resident autoregressive Transformer decode session.
#[derive(Clone, Debug, PartialEq)]
pub struct ResidentTransformerSpec {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub num_layers: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub max_seq_len: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
}

impl ResidentTransformerSpec {
    /// Validates all architectural invariants required by the GPU-resident decode session.
    pub fn validate(&self) -> CoreResult<()> {
        if self.vocab_size == 0
            || self.hidden_dim == 0
            || self.num_layers == 0
            || self.num_q_heads == 0
            || self.num_kv_heads == 0
            || self.head_dim == 0
            || self.ffn_dim == 0
            || self.max_seq_len == 0
        {
            return Err(CoreError::InvalidLayout(
                "ResidentTransformerSpec dimensions must all be non-zero",
            ));
        }
        if self.head_dim % 2 != 0 || self.head_dim > 256 {
            return Err(CoreError::InvalidLayout(
                "ResidentTransformerSpec requires even head_dim <= 256",
            ));
        }
        if self.num_q_heads % self.num_kv_heads != 0 {
            return Err(CoreError::InvalidLayout(
                "ResidentTransformerSpec requires num_q_heads divisible by num_kv_heads",
            ));
        }
        if self.rope_theta <= 0.0 || !self.rope_theta.is_finite() {
            return Err(CoreError::Config(
                "ResidentTransformerSpec requires finite positive rope_theta",
            ));
        }
        Ok(())
    }

    /// Returns `num_q_heads * head_dim`.
    #[must_use]
    pub const fn q_dim(&self) -> usize {
        self.num_q_heads * self.head_dim
    }

    /// Returns `num_kv_heads * head_dim`.
    #[must_use]
    pub const fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }
}

/// Borrowed host FP32 weight slices for a single Transformer decoder layer.
///
/// Linear projection weights use `[in_features, out_features]` row-major layout (matching
/// `LinearLayer` and `gpu_matmul_f32`) and are transposed to `[out_features, in_features]` FP16
/// once during `MetalResidentDecodeSession::new`.
#[derive(Clone, Copy, Debug)]
pub struct ResidentLayerWeightsRef<'a> {
    pub attn_norm: &'a [f32],
    pub q_w: &'a [f32],
    pub k_w: &'a [f32],
    pub v_w: &'a [f32],
    pub o_w: &'a [f32],
    pub q_bias: Option<&'a [f32]>,
    pub k_bias: Option<&'a [f32]>,
    pub v_bias: Option<&'a [f32]>,
    pub ffn_norm: &'a [f32],
    pub gate_w: &'a [f32],
    pub up_w: &'a [f32],
    pub down_w: &'a [f32],
}

fn validate_session_inputs(
    spec: &ResidentTransformerSpec,
    embed_table: &[f32],
    layers: &[ResidentLayerWeightsRef<'_>],
    final_norm: &[f32],
    lm_head_w: &[f32],
) -> CoreResult<()> {
    spec.validate()?;
    let q_dim = spec.q_dim();
    let kv_dim = spec.kv_dim();
    if embed_table.len() != spec.vocab_size.saturating_mul(spec.hidden_dim) {
        return Err(CoreError::InvalidLayout(
            "embed_table length does not match vocab_size * hidden_dim",
        ));
    }
    if layers.len() != spec.num_layers {
        return Err(CoreError::InvalidLayout(
            "layers slice length does not match spec.num_layers",
        ));
    }
    if final_norm.len() != spec.hidden_dim {
        return Err(CoreError::InvalidLayout(
            "final_norm length does not match hidden_dim",
        ));
    }
    if lm_head_w.len() != spec.hidden_dim.saturating_mul(spec.vocab_size) {
        return Err(CoreError::InvalidLayout(
            "lm_head_w length does not match hidden_dim * vocab_size",
        ));
    }
    for layer in layers {
        if layer.attn_norm.len() != spec.hidden_dim
            || layer.ffn_norm.len() != spec.hidden_dim
            || layer.q_w.len() != spec.hidden_dim.saturating_mul(q_dim)
            || layer.k_w.len() != spec.hidden_dim.saturating_mul(kv_dim)
            || layer.v_w.len() != spec.hidden_dim.saturating_mul(kv_dim)
            || layer.o_w.len() != q_dim.saturating_mul(spec.hidden_dim)
            || layer.gate_w.len() != spec.hidden_dim.saturating_mul(spec.ffn_dim)
            || layer.up_w.len() != spec.hidden_dim.saturating_mul(spec.ffn_dim)
            || layer.down_w.len() != spec.ffn_dim.saturating_mul(spec.hidden_dim)
        {
            return Err(CoreError::InvalidLayout(
                "layer weight slice length does not match ResidentTransformerSpec",
            ));
        }
        if let Some(qb) = layer.q_bias {
            if qb.len() != q_dim {
                return Err(CoreError::InvalidLayout("q_bias length mismatch"));
            }
        }
        if let Some(kb) = layer.k_bias {
            if kb.len() != kv_dim {
                return Err(CoreError::InvalidLayout("k_bias length mismatch"));
            }
        }
        if let Some(vb) = layer.v_bias {
            if vb.len() != kv_dim {
                return Err(CoreError::InvalidLayout("v_bias length mismatch"));
            }
        }
    }
    Ok(())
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

    use super::{ResidentLayerWeightsRef, ResidentTransformerSpec, validate_session_inputs};
    use crate::metal_gpu_exec::imp::{
        MtlSize, alloc_shared_buffer, check_command_buffer_status, compile_library,
        create_shared_f32_buffer, create_shared_u8_buffer, create_shared_u16_buffer,
        pipeline_from_library, read_shared_output_buffer, read_shared_u32_scalar,
    };
    use crate::metal_gpu_exec::{convert_f32_to_f16, transpose_f32_kn_to_f16_nk};
    use crate::metal_resident_quant::{
        MSL_RESIDENT_QUANT_SOURCE, Q4_0_BLOCK_ELEMS, ResidentKvFormat, ResidentSessionOptions,
        ResidentWeightPrecision, pack_f32_to_q4_0_rowmajor,
    };

    const MSL_RESIDENT_DECODE_SOURCE: &str = r#"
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

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct EmbedParams {
        token_id: u32,
        hidden_dim: u32,
        vocab_size: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RmsNorm1RowParams {
        hidden: u32,
        eps: f32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GemvBiasParams {
        k: u32,
        n: u32,
        has_bias: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GemvQ4BiasParams {
        k: u32,
        n: u32,
        blocks_per_row: u32,
        has_bias: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RopeKvParams {
        pos: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        kv_dim: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GqaDecodeParams {
        pos: u32,
        num_q_heads: u32,
        gqa_ratio: u32,
        head_dim: u32,
        kv_dim: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GqaDecodeInt8Params {
        pos: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        gqa_ratio: u32,
        head_dim: u32,
        kv_dim: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SwiGluParams {
        n: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ArgmaxParams {
        vocab_size: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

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

    /// GPU-resident single-command-buffer Transformer decode session for Apple Silicon.
    pub struct MetalResidentDecodeSession {
        pub(crate) spec: ResidentTransformerSpec,
        pub(crate) options: ResidentSessionOptions,
        pub(crate) current_pos: usize,
        pub(crate) kv_capacity: usize,
        pub(crate) device: Retained<ProtocolObject<dyn MTLDevice>>,
        pub(crate) queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        // Compiled compute pipelines
        embed_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        rmsnorm_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        gemv_bias_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        rope_kv_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        gqa_decode_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        gemv_add_res_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        swiglu_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        argmax_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        // Resident model weights
        pub(crate) embed_table: Retained<ProtocolObject<dyn MTLBuffer>>,
        pub(crate) layers: Vec<ResidentLayerBuffers>,
        pub(crate) final_norm: Retained<ProtocolObject<dyn MTLBuffer>>,
        pub(crate) lm_head_w: Retained<ProtocolObject<dyn MTLBuffer>>,
        pub(crate) inv_freqs: Retained<ProtocolObject<dyn MTLBuffer>>,
        pub(crate) dummy_bias: Retained<ProtocolObject<dyn MTLBuffer>>,
        // Pre-allocated scratch activation buffers
        hidden_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        normed_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        q_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        k_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        v_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        attn_out_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        gate_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        up_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        logits_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        argmax_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    }

    // SAFETY: All held Metal objects are thread-safe per Apple Metal documentation; mutable
    // decode state (`current_pos`, scratch buffers, KV cache) requires `&mut self`.
    unsafe impl Send for MetalResidentDecodeSession {}

    impl core::fmt::Debug for MetalResidentDecodeSession {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("MetalResidentDecodeSession")
                .field("spec", &self.spec)
                .field("options", &self.options)
                .field("current_pos", &self.current_pos)
                .finish()
        }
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
                let transposed =
                    transpose_f32_kn_to_f16_nk(weight_in_out, in_features, out_features);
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
            let init_kv_cap =
                crate::metal_resident_1m::initial_kv_capacity_for_1m(spec.max_seq_len);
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

        /// Returns the immutable architecture specification of this decode session.
        #[must_use]
        pub const fn spec(&self) -> &ResidentTransformerSpec {
            &self.spec
        }

        /// Returns the active quantization and KV cache format options for this session.
        #[must_use]
        pub const fn options(&self) -> ResidentSessionOptions {
            self.options
        }

        /// Returns the next KV position tracked by this session.
        #[must_use]
        pub const fn current_pos(&self) -> usize {
            self.current_pos
        }

        /// Resets the KV cache sequence position back to 0 for a new generation sequence.
        pub fn reset_kv(&mut self) {
            self.current_pos = 0;
        }

        /// Encodes all layers, final RMSNorm, and LM head for a single token at sequence position
        /// `pos` into ONE `MTLCommandBuffer` and returns the FP32 vocabulary logits.
        pub fn step_token_logits(&mut self, token_id: u32, pos: usize) -> CoreResult<Vec<f32>> {
            self.encode_and_wait(token_id, pos, false)?;
            read_shared_output_buffer(&self.logits_buf, self.spec.vocab_size)
        }

        /// Encodes all layers, final RMSNorm, LM head, and GPU greedy argmax into ONE
        /// `MTLCommandBuffer`, avoiding full-vocab host readback.
        pub fn step_token_argmax(&mut self, token_id: u32, pos: usize) -> CoreResult<u32> {
            self.encode_and_wait(token_id, pos, true)?;
            read_shared_u32_scalar(&self.argmax_buf)
        }

        /// Encodes all `token_ids.len()` sequential verification positions starting at `start_pos`
        /// into ONE SINGLE `MTLCommandBuffer` and returns concatenated FP32 logits of length
        /// `token_ids.len() * spec.vocab_size`.
        pub fn step_batch_logits(
            &mut self,
            token_ids: &[u32],
            start_pos: usize,
        ) -> CoreResult<Vec<f32>> {
            if token_ids.is_empty() {
                return Ok(Vec::new());
            }
            let end_pos = start_pos
                .checked_add(token_ids.len())
                .ok_or(CoreError::InvalidLayout("batch decode position overflow"))?;
            if end_pos > self.spec.max_seq_len {
                return Err(CoreError::ResourceExhausted(
                    "batch decode positions exceed ResidentTransformerSpec.max_seq_len",
                ));
            }
            self.ensure_kv_capacity(end_pos)?;
            for &tok in token_ids {
                if (tok as usize) >= self.spec.vocab_size {
                    return Err(CoreError::InvalidLayout(
                        "token_id out of bounds for ResidentTransformerSpec.vocab_size",
                    ));
                }
            }

            let total_elems = token_ids.len().checked_mul(self.spec.vocab_size).ok_or(
                CoreError::InvalidLayout("batch logits element count overflow"),
            )?;
            let total_bytes = total_elems
                .checked_mul(core::mem::size_of::<f32>())
                .ok_or(CoreError::InvalidLayout("batch logits byte size overflow"))?;
            let batch_logits_buf = alloc_shared_buffer(&self.device, total_bytes)?;
            let step_stride_bytes = self.spec.vocab_size * core::mem::size_of::<f32>();

            let cmd_buf = self.queue.commandBuffer().ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLCommandQueue::commandBuffer returned nil",
            })?;
            // SAFETY: `cmd_buf` is a valid `MTLCommandBuffer`; `computeCommandEncoder` returns
            // an autoreleased `id<MTLComputeCommandEncoder>` or nil.
            let encoder: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd_buf, computeCommandEncoder] };
            let encoder = encoder.ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLCommandBuffer::computeCommandEncoder returned nil",
            })?;

            for (step_idx, &token_id) in token_ids.iter().enumerate() {
                let pos = start_pos + step_idx;
                let out_offset = step_idx * step_stride_bytes;
                self.encode_single_token_step(
                    &encoder,
                    token_id,
                    pos,
                    Some((&batch_logits_buf, out_offset)),
                    false,
                )?;
            }

            // SAFETY: Ends the single compute command encoder for this batched command buffer.
            unsafe {
                let _: () = msg_send![&*encoder, endEncoding];
            }

            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf)?;
            self.current_pos = end_pos;
            read_shared_output_buffer(&batch_logits_buf, total_elems)
        }

        fn encode_and_wait(
            &mut self,
            token_id: u32,
            pos: usize,
            run_argmax: bool,
        ) -> CoreResult<()> {
            if (token_id as usize) >= self.spec.vocab_size {
                return Err(CoreError::InvalidLayout(
                    "token_id out of bounds for ResidentTransformerSpec.vocab_size",
                ));
            }
            if pos >= self.spec.max_seq_len {
                return Err(CoreError::ResourceExhausted(
                    "decode position exceeds ResidentTransformerSpec.max_seq_len",
                ));
            }
            self.ensure_kv_capacity(pos + 1)?;

            let cmd_buf = self.queue.commandBuffer().ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLCommandQueue::commandBuffer returned nil",
            })?;
            // SAFETY: `cmd_buf` is a valid `MTLCommandBuffer`; `computeCommandEncoder` returns
            // an autoreleased `id<MTLComputeCommandEncoder>` or nil.
            let encoder: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd_buf, computeCommandEncoder] };
            let encoder = encoder.ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLCommandBuffer::computeCommandEncoder returned nil",
            })?;

            self.encode_single_token_step(
                &encoder,
                token_id,
                pos,
                Some((&self.logits_buf, 0)),
                run_argmax,
            )?;

            // SAFETY: Ends the single compute command encoder for this command buffer.
            unsafe {
                let _: () = msg_send![&*encoder, endEncoding];
            }

            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf)?;
            self.current_pos = pos + 1;
            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        fn encode_linear_bias(
            &self,
            encoder: &AnyObject,
            x: &ProtocolObject<dyn MTLBuffer>,
            w: &ProtocolObject<dyn MTLBuffer>,
            bias: &ProtocolObject<dyn MTLBuffer>,
            y: &ProtocolObject<dyn MTLBuffer>,
            y_offset: usize,
            k: usize,
            n: usize,
            has_bias: bool,
        ) {
            let grid = MtlSize {
                width: n.div_ceil(4),
                height: 1,
                depth: 1,
            };
            let tg = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            match self.options.weight_precision {
                ResidentWeightPrecision::Fp16 => {
                    let params = GemvBiasParams {
                        k: k as u32,
                        n: n as u32,
                        has_bias: u32::from(has_bias),
                        _pad: 0,
                    };
                    encode_gemv_bias_raw(
                        encoder,
                        &self.gemv_bias_pso,
                        x,
                        w,
                        bias,
                        y,
                        y_offset,
                        core::ptr::from_ref(&params).cast::<c_void>(),
                        core::mem::size_of::<GemvBiasParams>(),
                        grid,
                        tg,
                    );
                }
                ResidentWeightPrecision::Q4_0 => {
                    let params = GemvQ4BiasParams {
                        k: k as u32,
                        n: n as u32,
                        blocks_per_row: k.div_ceil(Q4_0_BLOCK_ELEMS) as u32,
                        has_bias: u32::from(has_bias),
                    };
                    encode_gemv_bias_raw(
                        encoder,
                        &self.gemv_bias_pso,
                        x,
                        w,
                        bias,
                        y,
                        y_offset,
                        core::ptr::from_ref(&params).cast::<c_void>(),
                        core::mem::size_of::<GemvQ4BiasParams>(),
                        grid,
                        tg,
                    );
                }
            }
        }

        fn encode_linear_add_res(
            &self,
            encoder: &AnyObject,
            x: &ProtocolObject<dyn MTLBuffer>,
            w: &ProtocolObject<dyn MTLBuffer>,
            hidden: &ProtocolObject<dyn MTLBuffer>,
            k: usize,
            n: usize,
        ) {
            let grid = MtlSize {
                width: n.div_ceil(4),
                height: 1,
                depth: 1,
            };
            let tg = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            match self.options.weight_precision {
                ResidentWeightPrecision::Fp16 => {
                    let params = GemvBiasParams {
                        k: k as u32,
                        n: n as u32,
                        has_bias: 0,
                        _pad: 0,
                    };
                    encode_gemv_add_res_raw(
                        encoder,
                        &self.gemv_add_res_pso,
                        x,
                        w,
                        hidden,
                        core::ptr::from_ref(&params).cast::<c_void>(),
                        core::mem::size_of::<GemvBiasParams>(),
                        grid,
                        tg,
                    );
                }
                ResidentWeightPrecision::Q4_0 => {
                    let params = GemvQ4BiasParams {
                        k: k as u32,
                        n: n as u32,
                        blocks_per_row: k.div_ceil(Q4_0_BLOCK_ELEMS) as u32,
                        has_bias: 0,
                    };
                    encode_gemv_add_res_raw(
                        encoder,
                        &self.gemv_add_res_pso,
                        x,
                        w,
                        hidden,
                        core::ptr::from_ref(&params).cast::<c_void>(),
                        core::mem::size_of::<GemvQ4BiasParams>(),
                        grid,
                        tg,
                    );
                }
            }
        }

        pub(crate) fn encode_single_token_step(
            &self,
            encoder: &AnyObject,
            token_id: u32,
            pos: usize,
            logits_out: Option<(&ProtocolObject<dyn MTLBuffer>, usize)>,
            run_argmax: bool,
        ) -> CoreResult<()> {
            let hidden_u32 = self.spec.hidden_dim as u32;
            let vocab_u32 = self.spec.vocab_size as u32;
            let q_dim = self.spec.q_dim();
            let kv_dim = self.spec.kv_dim();
            let kv_dim_u32 = kv_dim as u32;
            let ffn_dim_u32 = self.spec.ffn_dim as u32;
            let half_dim = self.spec.head_dim / 2;
            let gqa_ratio = (self.spec.num_q_heads / self.spec.num_kv_heads) as u32;

            // 1. Embedding lookup: embed_table[token_id] -> hidden_buf
            let embed_params = EmbedParams {
                token_id,
                hidden_dim: hidden_u32,
                vocab_size: vocab_u32,
                _pad: 0,
            };
            let embed_tg_x = self.spec.hidden_dim.clamp(1, 256);
            let embed_grid = MtlSize {
                width: self.spec.hidden_dim.div_ceil(embed_tg_x),
                height: 1,
                depth: 1,
            };
            let embed_tg = MtlSize {
                width: embed_tg_x,
                height: 1,
                depth: 1,
            };
            // SAFETY: All pipelines and buffers belong to `self` and stay alive past
            // `waitUntilCompleted()`. Struct parameter pointers are copied immediately by Metal.
            unsafe {
                let _: () = msg_send![encoder, setComputePipelineState: &*self.embed_pso];
                let _: () = msg_send![
                    encoder,
                    setBuffer: &*self.embed_table,
                    offset: 0_usize,
                    atIndex: 0_usize
                ];
                let _: () = msg_send![
                    encoder,
                    setBuffer: &*self.hidden_buf,
                    offset: 0_usize,
                    atIndex: 1_usize
                ];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&embed_params).cast::<c_void>(),
                    length: core::mem::size_of::<EmbedParams>(),
                    atIndex: 2_usize
                ];
                let _: () = msg_send![
                    encoder,
                    dispatchThreadgroups: embed_grid,
                    threadsPerThreadgroup: embed_tg
                ];
            }

            let norm_params = RmsNorm1RowParams {
                hidden: hidden_u32,
                eps: self.spec.rms_eps,
                _pad0: 0,
                _pad1: 0,
            };
            let norm_grid = MtlSize {
                width: 1,
                height: 1,
                depth: 1,
            };
            let norm_tg = MtlSize {
                width: 256,
                height: 1,
                depth: 1,
            };
            let rope_params = RopeKvParams {
                pos: pos as u32,
                num_q_heads: self.spec.num_q_heads as u32,
                num_kv_heads: self.spec.num_kv_heads as u32,
                head_dim: self.spec.head_dim as u32,
                kv_dim: kv_dim_u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let rope_tg_x = half_dim.clamp(1, 32);
            let rope_tg_y = self.spec.num_q_heads.clamp(1, 8);
            let rope_f16_grid = MtlSize {
                width: half_dim.div_ceil(rope_tg_x),
                height: self.spec.num_q_heads.div_ceil(rope_tg_y),
                depth: 1,
            };
            let rope_f16_tg = MtlSize {
                width: rope_tg_x,
                height: rope_tg_y,
                depth: 1,
            };
            let rope_int8_grid = MtlSize {
                width: self.spec.num_q_heads,
                height: 1,
                depth: 1,
            };
            let rope_int8_tg = MtlSize {
                width: 32,
                height: 1,
                depth: 1,
            };
            let gqa_params = GqaDecodeParams {
                pos: pos as u32,
                num_q_heads: self.spec.num_q_heads as u32,
                gqa_ratio,
                head_dim: self.spec.head_dim as u32,
                kv_dim: kv_dim_u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let gqa_int8_params = GqaDecodeInt8Params {
                pos: pos as u32,
                num_q_heads: self.spec.num_q_heads as u32,
                num_kv_heads: self.spec.num_kv_heads as u32,
                gqa_ratio,
                head_dim: self.spec.head_dim as u32,
                kv_dim: kv_dim_u32,
                _pad0: 0,
                _pad1: 0,
            };
            let gqa_grid = MtlSize {
                width: self.spec.num_q_heads,
                height: 1,
                depth: 1,
            };
            // Parallel Split-KV Flash-Decoding: 128 threads = 4 SIMD groups per query head.
            let gqa_tg = MtlSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            let swiglu_params = SwiGluParams {
                n: ffn_dim_u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let swiglu_tg_x = self.spec.ffn_dim.clamp(1, 256);
            let swiglu_grid = MtlSize {
                width: self.spec.ffn_dim.div_ceil(swiglu_tg_x),
                height: 1,
                depth: 1,
            };
            let swiglu_tg = MtlSize {
                width: swiglu_tg_x,
                height: 1,
                depth: 1,
            };

            // 2. Encode all Transformer decoder layers into the SAME compute encoder.
            for layer in &self.layers {
                encode_rmsnorm(
                    encoder,
                    &self.rmsnorm_pso,
                    &self.hidden_buf,
                    &layer.attn_norm,
                    &self.normed_buf,
                    &norm_params,
                    norm_grid,
                    norm_tg,
                );

                self.encode_linear_bias(
                    encoder,
                    &self.normed_buf,
                    &layer.q_w,
                    layer.q_bias.as_deref().unwrap_or(&self.dummy_bias),
                    &self.q_buf,
                    0,
                    self.spec.hidden_dim,
                    q_dim,
                    layer.q_bias.is_some(),
                );
                self.encode_linear_bias(
                    encoder,
                    &self.normed_buf,
                    &layer.k_w,
                    layer.k_bias.as_deref().unwrap_or(&self.dummy_bias),
                    &self.k_buf,
                    0,
                    self.spec.hidden_dim,
                    kv_dim,
                    layer.k_bias.is_some(),
                );
                self.encode_linear_bias(
                    encoder,
                    &self.normed_buf,
                    &layer.v_w,
                    layer.v_bias.as_deref().unwrap_or(&self.dummy_bias),
                    &self.v_buf,
                    0,
                    self.spec.hidden_dim,
                    kv_dim,
                    layer.v_bias.is_some(),
                );

                // 2c-2d. NeoX RoPE + KV cache write + parallel Split-KV Flash-Decoding
                match self.options.kv_format {
                    ResidentKvFormat::Fp16 => {
                        // SAFETY: Valid encoder, PSO, buffers, and parameter struct pointer.
                        unsafe {
                            let _: () =
                                msg_send![encoder, setComputePipelineState: &*self.rope_kv_pso];
                            let _: () = msg_send![encoder, setBuffer: &*self.q_buf, offset: 0_usize, atIndex: 0_usize];
                            let _: () = msg_send![encoder, setBuffer: &*self.k_buf, offset: 0_usize, atIndex: 1_usize];
                            let _: () = msg_send![encoder, setBuffer: &*self.v_buf, offset: 0_usize, atIndex: 2_usize];
                            let _: () = msg_send![encoder, setBuffer: &*self.inv_freqs, offset: 0_usize, atIndex: 3_usize];
                            let _: () = msg_send![encoder, setBuffer: &*layer.k_cache, offset: 0_usize, atIndex: 4_usize];
                            let _: () = msg_send![encoder, setBuffer: &*layer.v_cache, offset: 0_usize, atIndex: 5_usize];
                            let _: () = msg_send![
                                encoder,
                                setBytes: core::ptr::from_ref(&rope_params).cast::<c_void>(),
                                length: core::mem::size_of::<RopeKvParams>(),
                                atIndex: 6_usize
                            ];
                            let _: () = msg_send![
                                encoder,
                                dispatchThreadgroups: rope_f16_grid,
                                threadsPerThreadgroup: rope_f16_tg
                            ];

                            let _: () =
                                msg_send![encoder, setComputePipelineState: &*self.gqa_decode_pso];
                            let _: () = msg_send![encoder, setBuffer: &*self.q_buf, offset: 0_usize, atIndex: 0_usize];
                            let _: () = msg_send![encoder, setBuffer: &*layer.k_cache, offset: 0_usize, atIndex: 1_usize];
                            let _: () = msg_send![encoder, setBuffer: &*layer.v_cache, offset: 0_usize, atIndex: 2_usize];
                            let _: () = msg_send![encoder, setBuffer: &*self.attn_out_buf, offset: 0_usize, atIndex: 3_usize];
                            let _: () = msg_send![
                                encoder,
                                setBytes: core::ptr::from_ref(&gqa_params).cast::<c_void>(),
                                length: core::mem::size_of::<GqaDecodeParams>(),
                                atIndex: 4_usize
                            ];
                            let _: () = msg_send![
                                encoder,
                                dispatchThreadgroups: gqa_grid,
                                threadsPerThreadgroup: gqa_tg
                            ];
                        }
                    }
                    ResidentKvFormat::Int8 => {
                        let k_scales = layer.k_scales.as_deref().ok_or(CoreError::DeviceFault {
                            device: DeviceId(0),
                            reason: "INT8 KV scale buffer missing for K",
                        })?;
                        let v_scales = layer.v_scales.as_deref().ok_or(CoreError::DeviceFault {
                            device: DeviceId(0),
                            reason: "INT8 KV scale buffer missing for V",
                        })?;
                        // SAFETY: Valid encoder, PSO, buffers, and parameter struct pointer.
                        unsafe {
                            let _: () =
                                msg_send![encoder, setComputePipelineState: &*self.rope_kv_pso];
                            let _: () = msg_send![encoder, setBuffer: &*self.q_buf, offset: 0_usize, atIndex: 0_usize];
                            let _: () = msg_send![encoder, setBuffer: &*self.k_buf, offset: 0_usize, atIndex: 1_usize];
                            let _: () = msg_send![encoder, setBuffer: &*self.v_buf, offset: 0_usize, atIndex: 2_usize];
                            let _: () = msg_send![encoder, setBuffer: &*self.inv_freqs, offset: 0_usize, atIndex: 3_usize];
                            let _: () = msg_send![encoder, setBuffer: &*layer.k_cache, offset: 0_usize, atIndex: 4_usize];
                            let _: () = msg_send![encoder, setBuffer: &*layer.v_cache, offset: 0_usize, atIndex: 5_usize];
                            let _: () = msg_send![encoder, setBuffer: k_scales, offset: 0_usize, atIndex: 6_usize];
                            let _: () = msg_send![encoder, setBuffer: v_scales, offset: 0_usize, atIndex: 7_usize];
                            let _: () = msg_send![
                                encoder,
                                setBytes: core::ptr::from_ref(&rope_params).cast::<c_void>(),
                                length: core::mem::size_of::<RopeKvParams>(),
                                atIndex: 8_usize
                            ];
                            let _: () = msg_send![
                                encoder,
                                dispatchThreadgroups: rope_int8_grid,
                                threadsPerThreadgroup: rope_int8_tg
                            ];

                            let _: () =
                                msg_send![encoder, setComputePipelineState: &*self.gqa_decode_pso];
                            let _: () = msg_send![encoder, setBuffer: &*self.q_buf, offset: 0_usize, atIndex: 0_usize];
                            let _: () = msg_send![encoder, setBuffer: &*layer.k_cache, offset: 0_usize, atIndex: 1_usize];
                            let _: () = msg_send![encoder, setBuffer: &*layer.v_cache, offset: 0_usize, atIndex: 2_usize];
                            let _: () = msg_send![encoder, setBuffer: k_scales, offset: 0_usize, atIndex: 3_usize];
                            let _: () = msg_send![encoder, setBuffer: v_scales, offset: 0_usize, atIndex: 4_usize];
                            let _: () = msg_send![encoder, setBuffer: &*self.attn_out_buf, offset: 0_usize, atIndex: 5_usize];
                            let _: () = msg_send![
                                encoder,
                                setBytes: core::ptr::from_ref(&gqa_int8_params).cast::<c_void>(),
                                length: core::mem::size_of::<GqaDecodeInt8Params>(),
                                atIndex: 6_usize
                            ];
                            let _: () = msg_send![
                                encoder,
                                dispatchThreadgroups: gqa_grid,
                                threadsPerThreadgroup: gqa_tg
                            ];
                        }
                    }
                }

                // 2e. Fused O_proj + residual add: hidden += attn_out * o_w
                self.encode_linear_add_res(
                    encoder,
                    &self.attn_out_buf,
                    &layer.o_w,
                    &self.hidden_buf,
                    q_dim,
                    self.spec.hidden_dim,
                );

                // 2f. Pre-FFN RMSNorm: hidden -> normed
                encode_rmsnorm(
                    encoder,
                    &self.rmsnorm_pso,
                    &self.hidden_buf,
                    &layer.ffn_norm,
                    &self.normed_buf,
                    &norm_params,
                    norm_grid,
                    norm_tg,
                );

                // 2g. FFN gate & up projections
                self.encode_linear_bias(
                    encoder,
                    &self.normed_buf,
                    &layer.gate_w,
                    &self.dummy_bias,
                    &self.gate_buf,
                    0,
                    self.spec.hidden_dim,
                    self.spec.ffn_dim,
                    false,
                );
                self.encode_linear_bias(
                    encoder,
                    &self.normed_buf,
                    &layer.up_w,
                    &self.dummy_bias,
                    &self.up_buf,
                    0,
                    self.spec.hidden_dim,
                    self.spec.ffn_dim,
                    false,
                );

                // 2h. In-place SwiGLU: gate = silu(gate) * up
                // SAFETY: Valid encoder, PSO, buffers, and parameter struct pointer.
                unsafe {
                    let _: () = msg_send![encoder, setComputePipelineState: &*self.swiglu_pso];
                    let _: () = msg_send![encoder, setBuffer: &*self.gate_buf, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![encoder, setBuffer: &*self.up_buf, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![
                        encoder,
                        setBytes: core::ptr::from_ref(&swiglu_params).cast::<c_void>(),
                        length: core::mem::size_of::<SwiGluParams>(),
                        atIndex: 2_usize
                    ];
                    let _: () = msg_send![
                        encoder,
                        dispatchThreadgroups: swiglu_grid,
                        threadsPerThreadgroup: swiglu_tg
                    ];
                }

                // 2i. Fused down_proj + residual add: hidden += gate * down_w
                self.encode_linear_add_res(
                    encoder,
                    &self.gate_buf,
                    &layer.down_w,
                    &self.hidden_buf,
                    self.spec.ffn_dim,
                    self.spec.hidden_dim,
                );
            }

            let Some((logits_out, logits_byte_offset)) = logits_out else {
                return Ok(());
            };

            // 3. Final RMSNorm: hidden -> normed
            encode_rmsnorm(
                encoder,
                &self.rmsnorm_pso,
                &self.hidden_buf,
                &self.final_norm,
                &self.normed_buf,
                &norm_params,
                norm_grid,
                norm_tg,
            );

            // 4. LM Head projection: normed -> logits_out + logits_byte_offset
            self.encode_linear_bias(
                encoder,
                &self.normed_buf,
                &self.lm_head_w,
                &self.dummy_bias,
                logits_out,
                logits_byte_offset,
                self.spec.hidden_dim,
                self.spec.vocab_size,
                false,
            );

            // 5. Optional on-GPU greedy argmax
            if run_argmax {
                let argmax_params = ArgmaxParams {
                    vocab_size: vocab_u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                // SAFETY: Valid encoder, PSO, buffers, and parameter struct pointer.
                unsafe {
                    let _: () = msg_send![encoder, setComputePipelineState: &*self.argmax_pso];
                    let _: () = msg_send![encoder, setBuffer: logits_out, offset: logits_byte_offset, atIndex: 0_usize];
                    let _: () = msg_send![encoder, setBuffer: &*self.argmax_buf, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![
                        encoder,
                        setBytes: core::ptr::from_ref(&argmax_params).cast::<c_void>(),
                        length: core::mem::size_of::<ArgmaxParams>(),
                        atIndex: 2_usize
                    ];
                    let _: () = msg_send![
                        encoder,
                        dispatchThreadgroups: norm_grid,
                        threadsPerThreadgroup: norm_tg
                    ];
                }
            }
            Ok(())
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_rmsnorm(
        encoder: &AnyObject,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        x: &ProtocolObject<dyn MTLBuffer>,
        w: &ProtocolObject<dyn MTLBuffer>,
        y: &ProtocolObject<dyn MTLBuffer>,
        params: &RmsNorm1RowParams,
        grid: MtlSize,
        tg: MtlSize,
    ) {
        // SAFETY: Active `MTLComputeCommandEncoder`, valid PSO and resident buffers.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: pso];
            let _: () = msg_send![encoder, setBuffer: x, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: w, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: y, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(params).cast::<c_void>(),
                length: core::mem::size_of::<RmsNorm1RowParams>(),
                atIndex: 3_usize
            ];
            let _: () = msg_send![
                encoder,
                dispatchThreadgroups: grid,
                threadsPerThreadgroup: tg
            ];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gemv_bias_raw(
        encoder: &AnyObject,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        x: &ProtocolObject<dyn MTLBuffer>,
        w: &ProtocolObject<dyn MTLBuffer>,
        bias: &ProtocolObject<dyn MTLBuffer>,
        y: &ProtocolObject<dyn MTLBuffer>,
        y_offset: usize,
        params_ptr: *const c_void,
        params_len: usize,
        grid: MtlSize,
        tg: MtlSize,
    ) {
        // SAFETY: Active `MTLComputeCommandEncoder`, valid PSO, resident buffers, and param pointer.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: pso];
            let _: () = msg_send![encoder, setBuffer: x, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: w, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: bias, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: y, offset: y_offset, atIndex: 3_usize];
            let _: () = msg_send![
                encoder,
                setBytes: params_ptr,
                length: params_len,
                atIndex: 4_usize
            ];
            let _: () = msg_send![
                encoder,
                dispatchThreadgroups: grid,
                threadsPerThreadgroup: tg
            ];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gemv_add_res_raw(
        encoder: &AnyObject,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        x: &ProtocolObject<dyn MTLBuffer>,
        w: &ProtocolObject<dyn MTLBuffer>,
        hidden: &ProtocolObject<dyn MTLBuffer>,
        params_ptr: *const c_void,
        params_len: usize,
        grid: MtlSize,
        tg: MtlSize,
    ) {
        // SAFETY: Active `MTLComputeCommandEncoder`, valid PSO, resident buffers, and param pointer.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: pso];
            let _: () = msg_send![encoder, setBuffer: x, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: w, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: hidden, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![
                encoder,
                setBytes: params_ptr,
                length: params_len,
                atIndex: 3_usize
            ];
            let _: () = msg_send![
                encoder,
                dispatchThreadgroups: grid,
                threadsPerThreadgroup: tg
            ];
        }
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
mod imp {
    use tensvode_core_error::{CoreError, CoreResult};

    use super::{ResidentLayerWeightsRef, ResidentTransformerSpec, validate_session_inputs};
    use crate::metal_resident_quant::ResidentSessionOptions;

    /// Stub GPU-resident Transformer decode session compiled when Apple Metal support is disabled.
    #[derive(Debug)]
    pub struct MetalResidentDecodeSession {
        spec: ResidentTransformerSpec,
        options: ResidentSessionOptions,
        current_pos: usize,
    }

    impl MetalResidentDecodeSession {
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

        pub fn new_with_options(
            spec: ResidentTransformerSpec,
            embed_table: &[f32],
            layers: &[ResidentLayerWeightsRef<'_>],
            final_norm: &[f32],
            lm_head_w: &[f32],
            options: ResidentSessionOptions,
        ) -> CoreResult<Self> {
            let _ = options;
            validate_session_inputs(&spec, embed_table, layers, final_norm, lm_head_w)?;
            Err(CoreError::Unsupported(
                "MetalResidentDecodeSession requires macOS/iOS with feature = \"metal\"",
            ))
        }

        #[must_use]
        pub const fn spec(&self) -> &ResidentTransformerSpec {
            &self.spec
        }

        #[must_use]
        pub const fn options(&self) -> ResidentSessionOptions {
            self.options
        }

        #[must_use]
        pub const fn current_pos(&self) -> usize {
            self.current_pos
        }

        pub fn reset_kv(&mut self) {
            self.current_pos = 0;
        }

        pub fn step_token_logits(&mut self, token_id: u32, pos: usize) -> CoreResult<Vec<f32>> {
            let _ = (token_id, pos);
            Err(CoreError::Unsupported(
                "MetalResidentDecodeSession requires macOS/iOS with feature = \"metal\"",
            ))
        }

        pub fn step_token_argmax(&mut self, token_id: u32, pos: usize) -> CoreResult<u32> {
            let _ = (token_id, pos);
            Err(CoreError::Unsupported(
                "MetalResidentDecodeSession requires macOS/iOS with feature = \"metal\"",
            ))
        }

        pub fn step_batch_logits(
            &mut self,
            token_ids: &[u32],
            start_pos: usize,
        ) -> CoreResult<Vec<f32>> {
            let _ = (token_ids, start_pos);
            Err(CoreError::Unsupported(
                "MetalResidentDecodeSession requires macOS/iOS with feature = \"metal\"",
            ))
        }
    }
}

pub use imp::MetalResidentDecodeSession;
