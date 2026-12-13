//! Generic architecture-driven resident Metal 2.4/3.0 engine for Qwen2, Qwen3, Qwen3-MoE,
//! Llama, Gemma-3, Mistral, SenseNova-Loop-9B, and Inkling 2 Mini / TML-d24-varloop-research.
#![allow(dead_code, unused_imports)]

use tensvode_core_error::{CoreError, CoreResult};

use crate::metal_resident_quant::ResidentWeightPrecision;

/// Supported modern LLM architecture families for the generic resident Metal engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenericResidentFamily {
    Qwen2,
    Qwen3,
    Qwen3MoE,
    Llama,
    Gemma3,
    Mistral,
    SenseNovaLoop,
    Inkling2VarLoop,
}

/// Pure configuration-driven architecture specification for the generic resident Metal engine.
#[derive(Clone, Debug, PartialEq)]
pub struct GenericResidentArchSpec {
    pub family: GenericResidentFamily,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub qk_norm: bool,
    pub qkv_bias: bool,
    pub partial_rotary_factor: f32,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub sliding_window_size: Option<usize>,
    pub final_logit_softcap: Option<f32>,
    pub loop_start: usize,
    pub loop_end: usize,
    pub loop_passes: usize,
    pub num_experts: usize,
    pub top_k_experts: usize,
}

impl GenericResidentArchSpec {
    /// Validates all architectural invariants for the generic resident Metal engine.
    pub fn validate(&self) -> CoreResult<()> {
        if self.hidden_size == 0
            || self.num_layers == 0
            || self.num_heads == 0
            || self.num_kv_heads == 0
            || self.head_dim == 0
            || self.intermediate_size == 0
            || self.vocab_size == 0
            || self.max_seq_len == 0
        {
            return Err(CoreError::InvalidLayout(
                "GenericResidentArchSpec dimensions must be non-zero",
            ));
        }
        if self.head_dim % 2 != 0 || self.head_dim > 256 {
            return Err(CoreError::InvalidLayout("head_dim must be even and <= 256"));
        }
        if self.num_heads % self.num_kv_heads != 0 {
            return Err(CoreError::InvalidLayout(
                "num_heads must be divisible by num_kv_heads",
            ));
        }
        if !self.partial_rotary_factor.is_finite()
            || !(0.0..=1.0).contains(&self.partial_rotary_factor)
        {
            return Err(CoreError::Config(
                "partial_rotary_factor must be in [0.0, 1.0]",
            ));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(CoreError::Config("rope_theta must be finite and positive"));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(CoreError::Config(
                "rms_norm_eps must be finite and positive",
            ));
        }
        if self.sliding_window_size == Some(0) {
            return Err(CoreError::Config(
                "sliding_window_size must be non-zero when set",
            ));
        }
        if let Some(cap) = self.final_logit_softcap {
            if !cap.is_finite() || cap <= 0.0 {
                return Err(CoreError::Config(
                    "final_logit_softcap must be finite and positive",
                ));
            }
        }
        if self.loop_passes == 0
            || self.loop_start > self.loop_end
            || self.loop_end > self.num_layers
        {
            return Err(CoreError::Config(
                "invalid loop_start..loop_end or loop_passes",
            ));
        }
        if self.num_experts > 0 {
            if self.top_k_experts == 0
                || self.top_k_experts > self.num_experts
                || self.num_experts > 256
            {
                return Err(CoreError::Config(
                    "MoE requires 1 <= top_k_experts <= num_experts <= 256",
                ));
            }
        } else if self.top_k_experts != 0 {
            return Err(CoreError::Config(
                "top_k_experts must be 0 when num_experts == 0",
            ));
        }
        Ok(())
    }

    #[must_use]
    pub const fn q_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }
    #[must_use]
    pub const fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }
    #[must_use]
    pub fn rotary_dim(&self) -> usize {
        (((self.head_dim as f32) * self.partial_rotary_factor).round() as usize & !1)
            .min(self.head_dim)
    }
    #[must_use]
    pub fn kv_capacity(&self) -> usize {
        self.sliding_window_size
            .map_or(self.max_seq_len, |w| w.min(self.max_seq_len))
    }
    #[must_use]
    pub const fn total_kv_slots(&self) -> usize {
        let loop_len = self.loop_end - self.loop_start;
        (self.num_layers - loop_len) + loop_len * self.loop_passes
    }

    /// Ordered `(phys_layer, kv_slot)` schedule for `active_passes` with zero weight duplication.
    pub fn execution_schedule(&self, active_passes: usize) -> CoreResult<Vec<(usize, usize)>> {
        if active_passes == 0 || active_passes > self.loop_passes {
            return Err(CoreError::Config(
                "active_passes must be in 1..=spec.loop_passes",
            ));
        }
        let prelude = self.loop_start;
        let loop_len = self.loop_end - self.loop_start;
        let epilogue_base = prelude + loop_len * self.loop_passes;
        let mut sched = Vec::with_capacity(
            prelude + loop_len * active_passes + (self.num_layers - self.loop_end),
        );
        for l in 0..prelude {
            sched.push((l, l));
        }
        for pass in 0..active_passes {
            for off in 0..loop_len {
                sched.push((self.loop_start + off, prelude + pass * loop_len + off));
            }
        }
        for l in self.loop_end..self.num_layers {
            sched.push((l, epilogue_base + (l - self.loop_end)));
        }
        Ok(sched)
    }
}

/// Borrowed host FP32 weights for one physical Transformer layer (`[in_features, out_features]`).
#[derive(Clone, Copy, Debug)]
pub struct GenericLayerWeightsRef<'a> {
    pub attn_norm: &'a [f32],
    pub q_w: &'a [f32],
    pub k_w: &'a [f32],
    pub v_w: &'a [f32],
    pub o_w: &'a [f32],
    pub q_bias: Option<&'a [f32]>,
    pub k_bias: Option<&'a [f32]>,
    pub v_bias: Option<&'a [f32]>,
    pub q_norm: Option<&'a [f32]>,
    pub k_norm: Option<&'a [f32]>,
    pub ffn_norm: &'a [f32],
    pub router_w: Option<&'a [f32]>,
    pub gate_w: &'a [f32],
    pub up_w: &'a [f32],
    pub down_w: &'a [f32],
}

fn validate_generic_inputs(
    spec: &GenericResidentArchSpec,
    embed_table: &[f32],
    layers: &[GenericLayerWeightsRef<'_>],
    final_norm: &[f32],
    lm_head_w: &[f32],
) -> CoreResult<()> {
    spec.validate()?;
    let (h, qd, kvd, inter, fm) = (
        spec.hidden_size,
        spec.q_dim(),
        spec.kv_dim(),
        spec.intermediate_size,
        spec.num_experts.max(1),
    );
    if embed_table.len() != spec.vocab_size.saturating_mul(h)
        || layers.len() != spec.num_layers
        || final_norm.len() != h
        || lm_head_w.len() != h.saturating_mul(spec.vocab_size)
    {
        return Err(CoreError::InvalidLayout(
            "top-level weight slice length mismatch",
        ));
    }
    for l in layers {
        if l.attn_norm.len() != h
            || l.ffn_norm.len() != h
            || l.q_w.len() != h.saturating_mul(qd)
            || l.k_w.len() != h.saturating_mul(kvd)
            || l.v_w.len() != h.saturating_mul(kvd)
            || l.o_w.len() != qd.saturating_mul(h)
            || l.gate_w.len() != fm.saturating_mul(h.saturating_mul(inter))
            || l.up_w.len() != fm.saturating_mul(h.saturating_mul(inter))
            || l.down_w.len() != fm.saturating_mul(inter.saturating_mul(h))
        {
            return Err(CoreError::InvalidLayout(
                "layer weight slice length mismatch",
            ));
        }
        if spec.qkv_bias
            && !matches!((l.q_bias, l.k_bias, l.v_bias), (Some(qb), Some(kb), Some(vb)) if qb.len() == qd && kb.len() == kvd && vb.len() == kvd)
        {
            return Err(CoreError::InvalidLayout(
                "qkv_bias slices missing or wrong length",
            ));
        }
        if spec.qk_norm
            && !matches!((l.q_norm, l.k_norm), (Some(qn), Some(kn)) if qn.len() == spec.head_dim && kn.len() == spec.head_dim)
        {
            return Err(CoreError::InvalidLayout(
                "qk_norm slices missing or wrong length",
            ));
        }
        if spec.num_experts > 0
            && !matches!(l.router_w, Some(rw) if rw.len() == h.saturating_mul(spec.num_experts))
        {
            return Err(CoreError::InvalidLayout(
                "MoE router_w missing or wrong length",
            ));
        }
    }
    Ok(())
}

/// Pure Metal 2.4/3.0 MSL kernel library for generic multi-architecture resident decode.
pub const MSL_GENERIC_RESIDENT_KERNELS: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct EmbedParams { uint token_id; uint hidden; uint vocab; uint _pad; };
struct RmsParams { uint hidden; float eps; uint _pad0; uint _pad1; };
struct HeadRmsParams { uint num_heads; uint head_dim; float eps; uint _pad; };
struct GemvParams { uint k; uint n; uint blocks_per_row; uint expert_stride; uint expert_slot; uint flags; uint _pad0; uint _pad1; };
struct RopeKvParams { uint pos; uint kv_cap; uint num_q_heads; uint num_kv_heads; uint head_dim; uint rotary_dim; uint kv_dim; uint _pad; };
struct GqaSwaParams { uint pos; uint window_start; uint kv_cap; uint num_q_heads; uint gqa_ratio; uint head_dim; uint kv_dim; float scale; };
struct RouterParams { uint num_experts; uint top_k; uint _pad0; uint _pad1; };
struct SoftcapParams { uint vocab; float cap; uint _pad0; uint _pad1; };
struct VecParams { uint n; uint _pad0; uint _pad1; uint _pad2; };

kernel void tv_gen_embed_f16(
    device const half* table [[buffer(0)]], device float* out [[buffer(1)]],
    constant EmbedParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]])
{
    if (tid < p.hidden && p.token_id < p.vocab) { out[tid] = float(table[p.token_id * p.hidden + tid]); }
}

kernel void tv_gen_rmsnorm(
    device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]], constant RmsParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float shared[8];
    float ss = 0.0f;
    for (uint i = tid; i < p.hidden; i += tg_size) { float v = x[i]; ss += v * v; }
    ss = simd_sum(ss);
    uint sg = tid / 32u, lane = tid % 32u;
    if (lane == 0u) { shared[sg] = ss; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_size + 31u) / 32u;
    if (sg == 0u) {
        float total = simd_sum((lane < n_sg) ? shared[lane] : 0.0f);
        if (lane == 0u) { shared[0] = rsqrt(total / float(p.hidden) + p.eps); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = shared[0];
    for (uint i = tid; i < p.hidden; i += tg_size) { y[i] = x[i] * inv_rms * w[i]; }
}

kernel void tv_gen_head_rmsnorm(
    device float* x [[buffer(0)]], device const float* w [[buffer(1)]],
    constant HeadRmsParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    if (tgid >= p.num_heads) { return; }
    device float* row = x + tgid * p.head_dim;
    float ss = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) { float v = row[d]; ss += v * v; }
    float inv_rms = rsqrt(simd_sum(ss) / float(p.head_dim) + p.eps);
    for (uint d = lane; d < p.head_dim; d += 32u) { row[d] = row[d] * inv_rms * w[d]; }
}

kernel void tv_gen_gemv_f16(
    device const float* x [[buffer(0)]], device const half* w [[buffer(1)]],
    device const float* bias [[buffer(2)]], device const uint* expert_ids [[buffer(3)]],
    device const float* expert_weights [[buffer(4)]], device float* out [[buffer(5)]],
    constant GemvParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 4u + tid.y;
    if (row >= p.n) { return; }
    uint base = (p.expert_slot == 0xFFFFFFFFu) ? 0u : (expert_ids[p.expert_slot] * p.expert_stride);
    device const half* w_row = w + base + row * p.k;
    float acc = 0.0f;
    for (uint j = tid.x; j < p.k; j += 32u) { acc += x[j] * float(w_row[j]); }
    float sum = simd_sum(acc);
    if (tid.x == 0u) {
        if ((p.flags & 1u) != 0u) { sum += bias[row]; }
        if ((p.flags & 4u) != 0u) { sum *= expert_weights[p.expert_slot]; }
        if ((p.flags & 2u) != 0u) { out[row] += sum; } else { out[row] = sum; }
    }
}

kernel void tv_gen_gemv_q4_0(
    device const float* x [[buffer(0)]], device const uchar* q4 [[buffer(1)]],
    device const float* bias [[buffer(2)]], device const uint* expert_ids [[buffer(3)]],
    device const float* expert_weights [[buffer(4)]], device float* out [[buffer(5)]],
    constant GemvParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 4u + tid.y;
    if (row >= p.n) { return; }
    uint base = (p.expert_slot == 0xFFFFFFFFu) ? 0u : (expert_ids[p.expert_slot] * p.expert_stride);
    device const uchar* w_row = q4 + base + row * p.blocks_per_row * 18u;
    float acc = 0.0f;
    for (uint b = 0u; b < p.blocks_per_row; ++b) {
        device const uchar* blk = w_row + b * 18u;
        ushort bits = ushort(blk[0]) | ushort(ushort(blk[1]) << 8u);
        float d = float(as_type<half>(bits));
        uint k_idx = b * 32u + tid.x;
        if (k_idx < p.k) {
            uchar bv = blk[2u + (tid.x & 15u)];
            uchar nib = (tid.x < 16u) ? (bv & 0x0Fu) : (bv >> 4u);
            acc += x[k_idx] * ((float(nib) - 8.0f) * d);
        }
    }
    float sum = simd_sum(acc);
    if (tid.x == 0u) {
        if ((p.flags & 1u) != 0u) { sum += bias[row]; }
        if ((p.flags & 4u) != 0u) { sum *= expert_weights[p.expert_slot]; }
        if ((p.flags & 2u) != 0u) { out[row] += sum; } else { out[row] = sum; }
    }
}

kernel void tv_gen_rope_kv_write(
    device float* q [[buffer(0)]], device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]], device const float* inv_freqs [[buffer(3)]],
    device half* k_cache [[buffer(4)]], device half* v_cache [[buffer(5)]],
    constant RopeKvParams& p [[buffer(6)]], uint2 tid [[thread_position_in_grid]])
{
    uint d = tid.x, h = tid.y;
    if (d >= p.head_dim || h >= p.num_q_heads) { return; }
    uint half_rot = p.rotary_dim / 2u;
    uint kv_off = (p.pos % p.kv_cap) * p.kv_dim + h * p.head_dim;
    if (d < half_rot) {
        float ang = float(p.pos) * inv_freqs[d], c = cos(ang), s = sin(ang);
        uint q_off = h * p.head_dim;
        float q0 = q[q_off + d], q1 = q[q_off + d + half_rot];
        q[q_off + d] = q0 * c - q1 * s;
        q[q_off + d + half_rot] = q0 * s + q1 * c;
        if (h < p.num_kv_heads) {
            uint ki = h * p.head_dim;
            float k0 = k[ki + d], k1 = k[ki + d + half_rot];
            k_cache[kv_off + d] = half(k0 * c - k1 * s);
            k_cache[kv_off + d + half_rot] = half(k0 * s + k1 * c);
            v_cache[kv_off + d] = half(v[ki + d]);
            v_cache[kv_off + d + half_rot] = half(v[ki + d + half_rot]);
        }
    } else if (d >= p.rotary_dim && h < p.num_kv_heads) {
        uint ki = h * p.head_dim;
        k_cache[kv_off + d] = half(k[ki + d]);
        v_cache[kv_off + d] = half(v[ki + d]);
    }
}

kernel void tv_gen_gqa_swa_attn(
    device const float* q [[buffer(0)]], device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]], device float* out [[buffer(3)]],
    constant GqaSwaParams& p [[buffer(4)]],
    uint qh [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    if (qh >= p.num_q_heads) { return; }
    uint kv_h = qh / p.gqa_ratio, n_it = (p.head_dim + 31u) / 32u;
    device const float* q_row = q + qh * p.head_dim;
    float q_reg[8], acc[8];
    for (uint i = 0u; i < n_it; ++i) {
        uint d = lane + i * 32u;
        q_reg[i] = (d < p.head_dim) ? q_row[d] : 0.0f;
        acc[i] = 0.0f;
    }
    float m_prev = -INFINITY, l_prev = 0.0f;
    for (uint t = p.window_start; t <= p.pos; ++t) {
        uint kv_off = (t % p.kv_cap) * p.kv_dim + kv_h * p.head_dim;
        float dot = 0.0f;
        for (uint i = 0u; i < n_it; ++i) {
            uint d = lane + i * 32u;
            if (d < p.head_dim) { dot += q_reg[i] * float(k_cache[kv_off + d]); }
        }
        float score = simd_sum(dot) * p.scale, m_new = max(m_prev, score);
        float alpha = exp(m_prev - m_new), beta = exp(score - m_new);
        l_prev = l_prev * alpha + beta;
        for (uint i = 0u; i < n_it; ++i) {
            uint d = lane + i * 32u;
            if (d < p.head_dim) { acc[i] = acc[i] * alpha + beta * float(v_cache[kv_off + d]); }
        }
        m_prev = m_new;
    }
    float inv_l = 1.0f / max(l_prev, 1e-12f);
    device float* out_row = out + qh * p.head_dim;
    for (uint i = 0u; i < n_it; ++i) {
        uint d = lane + i * 32u;
        if (d < p.head_dim) { out_row[d] = acc[i] * inv_l; }
    }
}

kernel void tv_gen_swiglu(
    device float* gate [[buffer(0)]], device const float* up [[buffer(1)]],
    constant VecParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]])
{
    if (tid < p.n) { float g = gate[tid]; gate[tid] = (g / (1.0f + exp(-g))) * up[tid]; }
}

kernel void tv_gen_moe_router_topk(
    device const float* logits [[buffer(0)]], device uint* top_ids [[buffer(1)]],
    device float* top_weights [[buffer(2)]], constant RouterParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) { return; }
    float probs[256]; bool used[256];
    float max_v = -INFINITY;
    for (uint e = 0u; e < p.num_experts; ++e) { max_v = max(max_v, logits[e]); used[e] = false; }
    float sum_e = 0.0f;
    for (uint e = 0u; e < p.num_experts; ++e) { probs[e] = exp(logits[e] - max_v); sum_e += probs[e]; }
    float inv_s = 1.0f / max(sum_e, 1e-12f);
    for (uint e = 0u; e < p.num_experts; ++e) { probs[e] *= inv_s; }
    float top_sum = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint best_e = 0u; float best_p = -1.0f;
        for (uint e = 0u; e < p.num_experts; ++e) {
            if (!used[e] && probs[e] > best_p) { best_p = probs[e]; best_e = e; }
        }
        used[best_e] = true; top_ids[k] = best_e; top_weights[k] = best_p; top_sum += best_p;
    }
    float inv_t = 1.0f / max(top_sum, 1e-12f);
    for (uint k = 0u; k < p.top_k; ++k) { top_weights[k] *= inv_t; }
}

kernel void tv_gen_logit_softcap(
    device float* logits [[buffer(0)]], constant SoftcapParams& p [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < p.vocab) { logits[tid] = p.cap * tanh(logits[tid] / p.cap); }
}

kernel void tv_gen_argmax(
    device const float* logits [[buffer(0)]], device uint* out_id [[buffer(1)]],
    constant VecParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]], uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float bv[256]; threadgroup uint bi[256];
    float mv = -INFINITY; uint mi = 0u;
    for (uint i = tid; i < p.n; i += tg_size) { float v = logits[i]; if (v > mv) { mv = v; mi = i; } }
    bv[tid] = mv; bi[tid] = mi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2u; s > 0u; s >>= 1u) {
        if (tid < s && (bv[tid + s] > bv[tid] || (bv[tid + s] == bv[tid] && bi[tid + s] < bi[tid]))) {
            bv[tid] = bv[tid + s]; bi[tid] = bi[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) { out_id[0] = bi[0]; }
}
"#;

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
        GenericLayerWeightsRef, GenericResidentArchSpec, MSL_GENERIC_RESIDENT_KERNELS,
        validate_generic_inputs,
    };
    use crate::metal_gpu_exec::imp::{
        MtlSize, alloc_shared_buffer, check_command_buffer_status, compile_library,
        create_shared_f32_buffer, create_shared_u8_buffer, create_shared_u16_buffer,
        pipeline_from_library, read_shared_output_buffer, read_shared_u32_scalar,
    };
    use crate::metal_gpu_exec::{convert_f32_to_f16, transpose_f32_kn_to_f16_nk};
    use crate::metal_resident_quant::{
        Q4_0_BLOCK_BYTES, Q4_0_BLOCK_ELEMS, ResidentWeightPrecision, pack_f32_to_q4_0_rowmajor,
    };

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct EmbedParams {
        token_id: u32,
        hidden: u32,
        vocab: u32,
        _p: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RmsParams {
        hidden: u32,
        eps: f32,
        _p0: u32,
        _p1: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct HeadRmsParams {
        num_heads: u32,
        head_dim: u32,
        eps: f32,
        _p: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GemvParams {
        k: u32,
        n: u32,
        bpr: u32,
        stride: u32,
        slot: u32,
        flags: u32,
        _p0: u32,
        _p1: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RopeKvParams {
        pos: u32,
        kv_cap: u32,
        nq: u32,
        nkv: u32,
        hd: u32,
        rot: u32,
        kvd: u32,
        _p: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GqaSwaParams {
        pos: u32,
        ws: u32,
        kv_cap: u32,
        nq: u32,
        gqa: u32,
        hd: u32,
        kvd: u32,
        scale: f32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RouterParams {
        ne: u32,
        tk: u32,
        _p0: u32,
        _p1: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SoftcapParams {
        vocab: u32,
        cap: f32,
        _p0: u32,
        _p1: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VecParams {
        n: u32,
        _p0: u32,
        _p1: u32,
        _p2: u32,
    }

    type MtlBuf = Retained<ProtocolObject<dyn MTLBuffer>>;
    type MtlPso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

    struct PhysicalLayerBuffers {
        attn_norm: MtlBuf,
        q_w: MtlBuf,
        k_w: MtlBuf,
        v_w: MtlBuf,
        o_w: MtlBuf,
        q_bias: Option<MtlBuf>,
        k_bias: Option<MtlBuf>,
        v_bias: Option<MtlBuf>,
        q_norm: Option<MtlBuf>,
        k_norm: Option<MtlBuf>,
        ffn_norm: MtlBuf,
        router_w: Option<MtlBuf>,
        gate_w: MtlBuf,
        up_w: MtlBuf,
        down_w: MtlBuf,
    }
    struct KvSlotBuffers {
        k_cache: MtlBuf,
        v_cache: MtlBuf,
    }

    /// Single-command-buffer generic multi-architecture GPU-resident Metal decode session.
    pub struct MetalGenericResidentSession {
        spec: GenericResidentArchSpec,
        precision: ResidentWeightPrecision,
        current_pos: usize,
        _device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        embed_pso: MtlPso,
        rmsnorm_pso: MtlPso,
        head_rmsnorm_pso: MtlPso,
        gemv_pso: MtlPso,
        rope_kv_pso: MtlPso,
        gqa_swa_pso: MtlPso,
        swiglu_pso: MtlPso,
        router_pso: MtlPso,
        softcap_pso: MtlPso,
        argmax_pso: MtlPso,
        embed_table: MtlBuf,
        layers: Vec<PhysicalLayerBuffers>,
        kv_slots: Vec<KvSlotBuffers>,
        final_norm: MtlBuf,
        lm_head_w: MtlBuf,
        inv_freqs: MtlBuf,
        dummy_f32: MtlBuf,
        dummy_u32: MtlBuf,
        hidden_buf: MtlBuf,
        normed_buf: MtlBuf,
        q_buf: MtlBuf,
        k_buf: MtlBuf,
        v_buf: MtlBuf,
        attn_out_buf: MtlBuf,
        gate_buf: MtlBuf,
        up_buf: MtlBuf,
        router_logits_buf: MtlBuf,
        expert_ids_buf: MtlBuf,
        expert_weights_buf: MtlBuf,
        logits_buf: MtlBuf,
        argmax_buf: MtlBuf,
    }

    // SAFETY: All Metal objects are thread-safe to transfer; mutable decode state requires `&mut self`.
    unsafe impl Send for MetalGenericResidentSession {}

    fn upload_matrix(
        device: &ProtocolObject<dyn MTLDevice>,
        weights: &[f32],
        in_f: usize,
        out_f: usize,
        num_experts: usize,
        precision: ResidentWeightPrecision,
    ) -> CoreResult<MtlBuf> {
        let (count, mat_elems) = (num_experts.max(1), in_f * out_f);
        match precision {
            ResidentWeightPrecision::Fp16 => {
                let mut packed = Vec::with_capacity(count * mat_elems);
                for e in 0..count {
                    packed.extend_from_slice(&transpose_f32_kn_to_f16_nk(
                        &weights[e * mat_elems..(e + 1) * mat_elems],
                        in_f,
                        out_f,
                    ));
                }
                create_shared_u16_buffer(device, &packed)
            }
            ResidentWeightPrecision::Q4_0 => {
                let bpr = in_f.div_ceil(Q4_0_BLOCK_ELEMS);
                let mut packed = Vec::with_capacity(count * out_f * bpr * Q4_0_BLOCK_BYTES);
                for e in 0..count {
                    packed.extend_from_slice(&pack_f32_to_q4_0_rowmajor(
                        &weights[e * mat_elems..(e + 1) * mat_elems],
                        in_f,
                        out_f,
                    ));
                }
                create_shared_u8_buffer(device, &packed)
            }
        }
    }

    fn expert_stride(in_f: usize, out_f: usize, precision: ResidentWeightPrecision) -> u32 {
        match precision {
            ResidentWeightPrecision::Fp16 => (in_f * out_f) as u32,
            ResidentWeightPrecision::Q4_0 => {
                (out_f * in_f.div_ceil(Q4_0_BLOCK_ELEMS) * Q4_0_BLOCK_BYTES) as u32
            }
        }
    }

    // SAFETY: Caller ensures `encoder`, `pso`, and all `bufs` outlive GPU command completion.
    unsafe fn dispatch<P>(
        enc: &AnyObject,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        bufs: &[&ProtocolObject<dyn MTLBuffer>],
        params: &P,
        grid: MtlSize,
        tg: MtlSize,
    ) {
        let _: () = msg_send![enc, setComputePipelineState: pso];
        for (i, b) in bufs.iter().enumerate() {
            let _: () = msg_send![enc, setBuffer: *b, offset: 0_usize, atIndex: i];
        }
        let _: () = msg_send![enc, setBytes: core::ptr::from_ref(params).cast::<c_void>(), length: core::mem::size_of::<P>(), atIndex: bufs.len()];
        let _: () = msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
    }

    impl MetalGenericResidentSession {
        pub fn new(
            spec: GenericResidentArchSpec,
            embed_table: &[f32],
            layers: &[GenericLayerWeightsRef<'_>],
            final_norm: &[f32],
            lm_head_w: &[f32],
        ) -> CoreResult<Self> {
            Self::new_with_precision(
                spec,
                embed_table,
                layers,
                final_norm,
                lm_head_w,
                ResidentWeightPrecision::Fp16,
            )
        }

        pub fn new_with_precision(
            spec: GenericResidentArchSpec,
            embed_table: &[f32],
            layers: &[GenericLayerWeightsRef<'_>],
            final_norm: &[f32],
            lm_head_w: &[f32],
            precision: ResidentWeightPrecision,
        ) -> CoreResult<Self> {
            validate_generic_inputs(&spec, embed_table, layers, final_norm, lm_head_w)?;
            let device = MTLCreateSystemDefaultDevice().ok_or(CoreError::Unsupported(
                "MTLCreateSystemDefaultDevice returned nil",
            ))?;
            let queue = device.newCommandQueue().ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "newCommandQueue returned nil",
            })?;
            let lib = compile_library(&device, MSL_GENERIC_RESIDENT_KERNELS)?;
            let gemv_ep = match precision {
                ResidentWeightPrecision::Fp16 => "tv_gen_gemv_f16",
                ResidentWeightPrecision::Q4_0 => "tv_gen_gemv_q4_0",
            };

            let (h, qd, kvd, inter, vocab) = (
                spec.hidden_size,
                spec.q_dim(),
                spec.kv_dim(),
                spec.intermediate_size,
                spec.vocab_size,
            );
            let rot = spec.rotary_dim();
            let inv_vals: Vec<f32> = if rot == 0 {
                vec![0.0]
            } else {
                (0..rot / 2)
                    .map(|i| 1.0_f32 / spec.rope_theta.powf((2 * i) as f32 / rot as f32))
                    .collect()
            };

            let mut gpu_layers = Vec::with_capacity(spec.num_layers);
            for l in layers {
                gpu_layers.push(PhysicalLayerBuffers {
                    attn_norm: create_shared_f32_buffer(&device, l.attn_norm)?,
                    q_w: upload_matrix(&device, l.q_w, h, qd, 1, precision)?,
                    k_w: upload_matrix(&device, l.k_w, h, kvd, 1, precision)?,
                    v_w: upload_matrix(&device, l.v_w, h, kvd, 1, precision)?,
                    o_w: upload_matrix(&device, l.o_w, qd, h, 1, precision)?,
                    q_bias: l
                        .q_bias
                        .map(|b| create_shared_f32_buffer(&device, b))
                        .transpose()?,
                    k_bias: l
                        .k_bias
                        .map(|b| create_shared_f32_buffer(&device, b))
                        .transpose()?,
                    v_bias: l
                        .v_bias
                        .map(|b| create_shared_f32_buffer(&device, b))
                        .transpose()?,
                    q_norm: l
                        .q_norm
                        .map(|b| create_shared_f32_buffer(&device, b))
                        .transpose()?,
                    k_norm: l
                        .k_norm
                        .map(|b| create_shared_f32_buffer(&device, b))
                        .transpose()?,
                    ffn_norm: create_shared_f32_buffer(&device, l.ffn_norm)?,
                    router_w: l
                        .router_w
                        .map(|rw| upload_matrix(&device, rw, h, spec.num_experts, 1, precision))
                        .transpose()?,
                    gate_w: upload_matrix(
                        &device,
                        l.gate_w,
                        h,
                        inter,
                        spec.num_experts,
                        precision,
                    )?,
                    up_w: upload_matrix(&device, l.up_w, h, inter, spec.num_experts, precision)?,
                    down_w: upload_matrix(
                        &device,
                        l.down_w,
                        inter,
                        h,
                        spec.num_experts,
                        precision,
                    )?,
                });
            }

            let kv_bytes = spec.kv_capacity() * kvd * core::mem::size_of::<u16>();
            let mut kv_slots = Vec::with_capacity(spec.total_kv_slots());
            for _ in 0..spec.total_kv_slots() {
                kv_slots.push(KvSlotBuffers {
                    k_cache: alloc_shared_buffer(&device, kv_bytes)?,
                    v_cache: alloc_shared_buffer(&device, kv_bytes)?,
                });
            }

            let (f32_b, ne, tk) = (
                core::mem::size_of::<f32>(),
                spec.num_experts.max(1),
                spec.top_k_experts.max(1),
            );
            Ok(Self {
                spec,
                precision,
                current_pos: 0,
                _device: device.clone(),
                queue,
                embed_pso: pipeline_from_library(&device, &lib, "tv_gen_embed_f16")?,
                rmsnorm_pso: pipeline_from_library(&device, &lib, "tv_gen_rmsnorm")?,
                head_rmsnorm_pso: pipeline_from_library(&device, &lib, "tv_gen_head_rmsnorm")?,
                gemv_pso: pipeline_from_library(&device, &lib, gemv_ep)?,
                rope_kv_pso: pipeline_from_library(&device, &lib, "tv_gen_rope_kv_write")?,
                gqa_swa_pso: pipeline_from_library(&device, &lib, "tv_gen_gqa_swa_attn")?,
                swiglu_pso: pipeline_from_library(&device, &lib, "tv_gen_swiglu")?,
                router_pso: pipeline_from_library(&device, &lib, "tv_gen_moe_router_topk")?,
                softcap_pso: pipeline_from_library(&device, &lib, "tv_gen_logit_softcap")?,
                argmax_pso: pipeline_from_library(&device, &lib, "tv_gen_argmax")?,
                embed_table: create_shared_u16_buffer(&device, &convert_f32_to_f16(embed_table))?,
                layers: gpu_layers,
                kv_slots,
                final_norm: create_shared_f32_buffer(&device, final_norm)?,
                lm_head_w: upload_matrix(&device, lm_head_w, h, vocab, 1, precision)?,
                inv_freqs: create_shared_f32_buffer(&device, &inv_vals)?,
                dummy_f32: create_shared_f32_buffer(&device, &[0.0_f32])?,
                dummy_u32: alloc_shared_buffer(&device, core::mem::size_of::<u32>())?,
                hidden_buf: alloc_shared_buffer(&device, h * f32_b)?,
                normed_buf: alloc_shared_buffer(&device, h * f32_b)?,
                q_buf: alloc_shared_buffer(&device, qd * f32_b)?,
                k_buf: alloc_shared_buffer(&device, kvd * f32_b)?,
                v_buf: alloc_shared_buffer(&device, kvd * f32_b)?,
                attn_out_buf: alloc_shared_buffer(&device, qd * f32_b)?,
                gate_buf: alloc_shared_buffer(&device, inter * f32_b)?,
                up_buf: alloc_shared_buffer(&device, inter * f32_b)?,
                router_logits_buf: alloc_shared_buffer(&device, ne * f32_b)?,
                expert_ids_buf: alloc_shared_buffer(&device, tk * core::mem::size_of::<u32>())?,
                expert_weights_buf: alloc_shared_buffer(&device, tk * f32_b)?,
                logits_buf: alloc_shared_buffer(&device, vocab * f32_b)?,
                argmax_buf: alloc_shared_buffer(&device, core::mem::size_of::<u32>())?,
            })
        }

        #[must_use]
        pub const fn spec(&self) -> &GenericResidentArchSpec {
            &self.spec
        }
        #[must_use]
        pub fn num_physical_layers(&self) -> usize {
            self.layers.len()
        }
        #[must_use]
        pub fn num_kv_slots(&self) -> usize {
            self.kv_slots.len()
        }
        pub fn reset_kv(&mut self) {
            self.current_pos = 0;
        }

        pub fn step_token_logits(&mut self, token_id: u32, pos: usize) -> CoreResult<Vec<f32>> {
            self.step_token_logits_with_passes(token_id, pos, self.spec.loop_passes)
        }
        pub fn step_token_logits_with_passes(
            &mut self,
            token_id: u32,
            pos: usize,
            active_passes: usize,
        ) -> CoreResult<Vec<f32>> {
            self.encode_and_wait(token_id, pos, active_passes, false)?;
            read_shared_output_buffer(&self.logits_buf, self.spec.vocab_size)
        }
        pub fn step_token_argmax(&mut self, token_id: u32, pos: usize) -> CoreResult<u32> {
            self.encode_and_wait(token_id, pos, self.spec.loop_passes, true)?;
            read_shared_u32_scalar(&self.argmax_buf)
        }

        fn encode_and_wait(
            &mut self,
            token_id: u32,
            pos: usize,
            active_passes: usize,
            run_argmax: bool,
        ) -> CoreResult<()> {
            if (token_id as usize) >= self.spec.vocab_size || pos >= self.spec.max_seq_len {
                return Err(CoreError::InvalidLayout("token_id or pos out of bounds"));
            }
            let schedule = self.spec.execution_schedule(active_passes)?;
            let cmd = self.queue.commandBuffer().ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "commandBuffer nil",
            })?;
            // SAFETY: Objective-C message send to create a compute command encoder on `cmd`.
            let enc_opt: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd, computeCommandEncoder] };
            let enc = enc_opt.ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "computeCommandEncoder nil",
            })?;

            let (h, qd, kvd, inter, kv_cap) = (
                self.spec.hidden_size,
                self.spec.q_dim(),
                self.spec.kv_dim(),
                self.spec.intermediate_size,
                self.spec.kv_capacity(),
            );
            let ws = self
                .spec
                .sliding_window_size
                .map_or(0, |w| (pos + 1).saturating_sub(w));
            let s1 = |w: usize| MtlSize {
                width: w,
                height: 1,
                depth: 1,
            };
            let gemv_tg = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            let norm_p = RmsParams {
                hidden: h as u32,
                eps: self.spec.rms_norm_eps,
                _p0: 0,
                _p1: 0,
            };
            let mk_gemv = |k: usize, n: usize, stride: u32, slot: u32, flags: u32| GemvParams {
                k: k as u32,
                n: n as u32,
                bpr: k.div_ceil(Q4_0_BLOCK_ELEMS) as u32,
                stride,
                slot,
                flags,
                _p0: 0,
                _p1: 0,
            };

            // SAFETY: All pipelines and buffers belong to `self` and outlive `waitUntilCompleted()`.
            unsafe {
                let emb_tx = h.clamp(1, 256);
                dispatch(
                    &enc,
                    &self.embed_pso,
                    &[&*self.embed_table, &*self.hidden_buf],
                    &EmbedParams {
                        token_id,
                        hidden: h as u32,
                        vocab: self.spec.vocab_size as u32,
                        _p: 0,
                    },
                    s1(h.div_ceil(emb_tx)),
                    s1(emb_tx),
                );

                let (rtx, rty) = (
                    self.spec.head_dim.clamp(1, 32),
                    self.spec.num_heads.clamp(1, 8),
                );
                let rope_grid = MtlSize {
                    width: self.spec.head_dim.div_ceil(rtx),
                    height: self.spec.num_heads.div_ceil(rty),
                    depth: 1,
                };
                let rope_tg = MtlSize {
                    width: rtx,
                    height: rty,
                    depth: 1,
                };
                let rope_p = RopeKvParams {
                    pos: pos as u32,
                    kv_cap: kv_cap as u32,
                    nq: self.spec.num_heads as u32,
                    nkv: self.spec.num_kv_heads as u32,
                    hd: self.spec.head_dim as u32,
                    rot: self.spec.rotary_dim() as u32,
                    kvd: kvd as u32,
                    _p: 0,
                };
                let gqa_p = GqaSwaParams {
                    pos: pos as u32,
                    ws: ws as u32,
                    kv_cap: kv_cap as u32,
                    nq: self.spec.num_heads as u32,
                    gqa: (self.spec.num_heads / self.spec.num_kv_heads) as u32,
                    hd: self.spec.head_dim as u32,
                    kvd: kvd as u32,
                    scale: 1.0_f32 / (self.spec.head_dim as f32).sqrt(),
                };
                let sw_tx = inter.clamp(1, 256);
                let sw_p = VecParams {
                    n: inter as u32,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                let (g_stride, d_stride) = (
                    expert_stride(h, inter, self.precision),
                    expert_stride(inter, h, self.precision),
                );
                let bias_flag = u32::from(self.spec.qkv_bias);
                let (df, du) = (&*self.dummy_f32, &*self.dummy_u32);

                for (phys_idx, kv_slot) in schedule {
                    let (layer, kv) = (&self.layers[phys_idx], &self.kv_slots[kv_slot]);
                    dispatch(
                        &enc,
                        &self.rmsnorm_pso,
                        &[&*self.hidden_buf, &*layer.attn_norm, &*self.normed_buf],
                        &norm_p,
                        s1(1),
                        s1(256),
                    );
                    let qb: &ProtocolObject<dyn MTLBuffer> = layer.q_bias.as_deref().unwrap_or(df);
                    let kb: &ProtocolObject<dyn MTLBuffer> = layer.k_bias.as_deref().unwrap_or(df);
                    let vb: &ProtocolObject<dyn MTLBuffer> = layer.v_bias.as_deref().unwrap_or(df);
                    dispatch(
                        &enc,
                        &self.gemv_pso,
                        &[&*self.normed_buf, &*layer.q_w, qb, du, df, &*self.q_buf],
                        &mk_gemv(h, qd, 0, u32::MAX, bias_flag),
                        s1(qd.div_ceil(4)),
                        gemv_tg,
                    );
                    dispatch(
                        &enc,
                        &self.gemv_pso,
                        &[&*self.normed_buf, &*layer.k_w, kb, du, df, &*self.k_buf],
                        &mk_gemv(h, kvd, 0, u32::MAX, bias_flag),
                        s1(kvd.div_ceil(4)),
                        gemv_tg,
                    );
                    dispatch(
                        &enc,
                        &self.gemv_pso,
                        &[&*self.normed_buf, &*layer.v_w, vb, du, df, &*self.v_buf],
                        &mk_gemv(h, kvd, 0, u32::MAX, bias_flag),
                        s1(kvd.div_ceil(4)),
                        gemv_tg,
                    );

                    if let (Some(qn), Some(kn)) = (layer.q_norm.as_deref(), layer.k_norm.as_deref())
                    {
                        dispatch(
                            &enc,
                            &self.head_rmsnorm_pso,
                            &[&*self.q_buf, qn],
                            &HeadRmsParams {
                                num_heads: self.spec.num_heads as u32,
                                head_dim: self.spec.head_dim as u32,
                                eps: self.spec.rms_norm_eps,
                                _p: 0,
                            },
                            s1(self.spec.num_heads),
                            s1(32),
                        );
                        dispatch(
                            &enc,
                            &self.head_rmsnorm_pso,
                            &[&*self.k_buf, kn],
                            &HeadRmsParams {
                                num_heads: self.spec.num_kv_heads as u32,
                                head_dim: self.spec.head_dim as u32,
                                eps: self.spec.rms_norm_eps,
                                _p: 0,
                            },
                            s1(self.spec.num_kv_heads),
                            s1(32),
                        );
                    }
                    dispatch(
                        &enc,
                        &self.rope_kv_pso,
                        &[
                            &*self.q_buf,
                            &*self.k_buf,
                            &*self.v_buf,
                            &*self.inv_freqs,
                            &*kv.k_cache,
                            &*kv.v_cache,
                        ],
                        &rope_p,
                        rope_grid,
                        rope_tg,
                    );
                    dispatch(
                        &enc,
                        &self.gqa_swa_pso,
                        &[
                            &*self.q_buf,
                            &*kv.k_cache,
                            &*kv.v_cache,
                            &*self.attn_out_buf,
                        ],
                        &gqa_p,
                        s1(self.spec.num_heads),
                        s1(32),
                    );
                    dispatch(
                        &enc,
                        &self.gemv_pso,
                        &[
                            &*self.attn_out_buf,
                            &*layer.o_w,
                            df,
                            du,
                            df,
                            &*self.hidden_buf,
                        ],
                        &mk_gemv(qd, h, 0, u32::MAX, 2),
                        s1(h.div_ceil(4)),
                        gemv_tg,
                    );
                    dispatch(
                        &enc,
                        &self.rmsnorm_pso,
                        &[&*self.hidden_buf, &*layer.ffn_norm, &*self.normed_buf],
                        &norm_p,
                        s1(1),
                        s1(256),
                    );

                    if let Some(rw) = layer.router_w.as_deref() {
                        dispatch(
                            &enc,
                            &self.gemv_pso,
                            &[&*self.normed_buf, rw, df, du, df, &*self.router_logits_buf],
                            &mk_gemv(h, self.spec.num_experts, 0, u32::MAX, 0),
                            s1(self.spec.num_experts.div_ceil(4)),
                            gemv_tg,
                        );
                        dispatch(
                            &enc,
                            &self.router_pso,
                            &[
                                &*self.router_logits_buf,
                                &*self.expert_ids_buf,
                                &*self.expert_weights_buf,
                            ],
                            &RouterParams {
                                ne: self.spec.num_experts as u32,
                                tk: self.spec.top_k_experts as u32,
                                _p0: 0,
                                _p1: 0,
                            },
                            s1(1),
                            s1(1),
                        );
                        for k_slot in 0..self.spec.top_k_experts {
                            let sl = k_slot as u32;
                            dispatch(
                                &enc,
                                &self.gemv_pso,
                                &[
                                    &*self.normed_buf,
                                    &*layer.gate_w,
                                    df,
                                    &*self.expert_ids_buf,
                                    &*self.expert_weights_buf,
                                    &*self.gate_buf,
                                ],
                                &mk_gemv(h, inter, g_stride, sl, 0),
                                s1(inter.div_ceil(4)),
                                gemv_tg,
                            );
                            dispatch(
                                &enc,
                                &self.gemv_pso,
                                &[
                                    &*self.normed_buf,
                                    &*layer.up_w,
                                    df,
                                    &*self.expert_ids_buf,
                                    &*self.expert_weights_buf,
                                    &*self.up_buf,
                                ],
                                &mk_gemv(h, inter, g_stride, sl, 0),
                                s1(inter.div_ceil(4)),
                                gemv_tg,
                            );
                            dispatch(
                                &enc,
                                &self.swiglu_pso,
                                &[&*self.gate_buf, &*self.up_buf],
                                &sw_p,
                                s1(inter.div_ceil(sw_tx)),
                                s1(sw_tx),
                            );
                            dispatch(
                                &enc,
                                &self.gemv_pso,
                                &[
                                    &*self.gate_buf,
                                    &*layer.down_w,
                                    df,
                                    &*self.expert_ids_buf,
                                    &*self.expert_weights_buf,
                                    &*self.hidden_buf,
                                ],
                                &mk_gemv(inter, h, d_stride, sl, 2 | 4),
                                s1(h.div_ceil(4)),
                                gemv_tg,
                            );
                        }
                    } else {
                        dispatch(
                            &enc,
                            &self.gemv_pso,
                            &[
                                &*self.normed_buf,
                                &*layer.gate_w,
                                df,
                                du,
                                df,
                                &*self.gate_buf,
                            ],
                            &mk_gemv(h, inter, 0, u32::MAX, 0),
                            s1(inter.div_ceil(4)),
                            gemv_tg,
                        );
                        dispatch(
                            &enc,
                            &self.gemv_pso,
                            &[&*self.normed_buf, &*layer.up_w, df, du, df, &*self.up_buf],
                            &mk_gemv(h, inter, 0, u32::MAX, 0),
                            s1(inter.div_ceil(4)),
                            gemv_tg,
                        );
                        dispatch(
                            &enc,
                            &self.swiglu_pso,
                            &[&*self.gate_buf, &*self.up_buf],
                            &sw_p,
                            s1(inter.div_ceil(sw_tx)),
                            s1(sw_tx),
                        );
                        dispatch(
                            &enc,
                            &self.gemv_pso,
                            &[
                                &*self.gate_buf,
                                &*layer.down_w,
                                df,
                                du,
                                df,
                                &*self.hidden_buf,
                            ],
                            &mk_gemv(inter, h, 0, u32::MAX, 2),
                            s1(h.div_ceil(4)),
                            gemv_tg,
                        );
                    }
                }

                dispatch(
                    &enc,
                    &self.rmsnorm_pso,
                    &[&*self.hidden_buf, &*self.final_norm, &*self.normed_buf],
                    &norm_p,
                    s1(1),
                    s1(256),
                );
                dispatch(
                    &enc,
                    &self.gemv_pso,
                    &[
                        &*self.normed_buf,
                        &*self.lm_head_w,
                        df,
                        du,
                        df,
                        &*self.logits_buf,
                    ],
                    &mk_gemv(h, self.spec.vocab_size, 0, u32::MAX, 0),
                    s1(self.spec.vocab_size.div_ceil(4)),
                    gemv_tg,
                );
                if let Some(cap) = self.spec.final_logit_softcap {
                    let tx = self.spec.vocab_size.clamp(1, 256);
                    dispatch(
                        &enc,
                        &self.softcap_pso,
                        &[&*self.logits_buf],
                        &SoftcapParams {
                            vocab: self.spec.vocab_size as u32,
                            cap,
                            _p0: 0,
                            _p1: 0,
                        },
                        s1(self.spec.vocab_size.div_ceil(tx)),
                        s1(tx),
                    );
                }
                if run_argmax {
                    dispatch(
                        &enc,
                        &self.argmax_pso,
                        &[&*self.logits_buf, &*self.argmax_buf],
                        &VecParams {
                            n: self.spec.vocab_size as u32,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        },
                        s1(1),
                        s1(256),
                    );
                }
                let _: () = msg_send![&*enc, endEncoding];
            }
            cmd.commit();
            cmd.waitUntilCompleted();
            check_command_buffer_status(&cmd)?;
            self.current_pos = pos + 1;
            Ok(())
        }
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
mod imp {
    use tensvode_core_error::{CoreError, CoreResult};

    use super::{GenericLayerWeightsRef, GenericResidentArchSpec};
    use crate::metal_resident_quant::ResidentWeightPrecision;

    /// Non-Metal stub for `MetalGenericResidentSession`.
    pub struct MetalGenericResidentSession {
        spec: GenericResidentArchSpec,
    }

    impl MetalGenericResidentSession {
        pub fn new(
            spec: GenericResidentArchSpec,
            _: &[f32],
            _: &[GenericLayerWeightsRef<'_>],
            _: &[f32],
            _: &[f32],
        ) -> CoreResult<Self> {
            let _ = spec;
            Err(CoreError::Unsupported(
                "MetalGenericResidentSession requires Apple Metal (`--features metal`)",
            ))
        }
        pub fn new_with_precision(
            spec: GenericResidentArchSpec,
            e: &[f32],
            l: &[GenericLayerWeightsRef<'_>],
            fnw: &[f32],
            lm: &[f32],
            _: ResidentWeightPrecision,
        ) -> CoreResult<Self> {
            Self::new(spec, e, l, fnw, lm)
        }
        #[must_use]
        pub const fn spec(&self) -> &GenericResidentArchSpec {
            &self.spec
        }
        #[must_use]
        pub fn num_physical_layers(&self) -> usize {
            self.spec.num_layers
        }
        #[must_use]
        pub fn num_kv_slots(&self) -> usize {
            self.spec.total_kv_slots()
        }
        pub fn reset_kv(&mut self) {}
        pub fn step_token_logits(&mut self, _: u32, _: usize) -> CoreResult<Vec<f32>> {
            Err(CoreError::Unsupported(
                "MetalGenericResidentSession requires Apple Metal (`--features metal`)",
            ))
        }
        pub fn step_token_logits_with_passes(
            &mut self,
            _: u32,
            _: usize,
            _: usize,
        ) -> CoreResult<Vec<f32>> {
            Err(CoreError::Unsupported(
                "MetalGenericResidentSession requires Apple Metal (`--features metal`)",
            ))
        }
        pub fn step_token_argmax(&mut self, _: u32, _: usize) -> CoreResult<u32> {
            Err(CoreError::Unsupported(
                "MetalGenericResidentSession requires Apple Metal (`--features metal`)",
            ))
        }
    }
}

pub use imp::MetalGenericResidentSession;

#[cfg(test)]
#[allow(clippy::unwrap_used, unused_variables)]
mod tests {
    use super::*;

    struct OwnedLayer {
        attn_norm: Vec<f32>,
        q_w: Vec<f32>,
        k_w: Vec<f32>,
        v_w: Vec<f32>,
        o_w: Vec<f32>,
        q_bias: Option<Vec<f32>>,
        k_bias: Option<Vec<f32>>,
        v_bias: Option<Vec<f32>>,
        q_norm: Option<Vec<f32>>,
        k_norm: Option<Vec<f32>>,
        ffn_norm: Vec<f32>,
        router_w: Option<Vec<f32>>,
        gate_w: Vec<f32>,
        up_w: Vec<f32>,
        down_w: Vec<f32>,
    }

    impl OwnedLayer {
        fn as_ref(&self) -> GenericLayerWeightsRef<'_> {
            GenericLayerWeightsRef {
                attn_norm: &self.attn_norm,
                q_w: &self.q_w,
                k_w: &self.k_w,
                v_w: &self.v_w,
                o_w: &self.o_w,
                q_bias: self.q_bias.as_deref(),
                k_bias: self.k_bias.as_deref(),
                v_bias: self.v_bias.as_deref(),
                q_norm: self.q_norm.as_deref(),
                k_norm: self.k_norm.as_deref(),
                ffn_norm: &self.ffn_norm,
                router_w: self.router_w.as_deref(),
                gate_w: &self.gate_w,
                up_w: &self.up_w,
                down_w: &self.down_w,
            }
        }
    }

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (((s >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn build_model(
        spec: &GenericResidentArchSpec,
        seed: u64,
    ) -> (Vec<f32>, Vec<OwnedLayer>, Vec<f32>, Vec<f32>) {
        let (h, qd, kvd, inter, ne) = (
            spec.hidden_size,
            spec.q_dim(),
            spec.kv_dim(),
            spec.intermediate_size,
            spec.num_experts.max(1),
        );
        let embed = det_vec(spec.vocab_size * h, seed + 1, 0.35);
        let final_norm = det_vec(h, seed + 2, 0.1)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect();
        let lm_head = det_vec(h * spec.vocab_size, seed + 3, 0.25);
        let layers = (0..spec.num_layers)
            .map(|l| {
                let s = seed + 100 * (l as u64 + 1);
                OwnedLayer {
                    attn_norm: det_vec(h, s + 1, 0.1)
                        .into_iter()
                        .map(|v| 1.0 + v)
                        .collect(),
                    q_w: det_vec(h * qd, s + 2, 0.2),
                    k_w: det_vec(h * kvd, s + 3, 0.2),
                    v_w: det_vec(h * kvd, s + 4, 0.2),
                    o_w: det_vec(qd * h, s + 5, 0.2),
                    q_bias: spec.qkv_bias.then(|| det_vec(qd, s + 6, 0.05)),
                    k_bias: spec.qkv_bias.then(|| det_vec(kvd, s + 7, 0.05)),
                    v_bias: spec.qkv_bias.then(|| det_vec(kvd, s + 8, 0.05)),
                    q_norm: spec.qk_norm.then(|| {
                        det_vec(spec.head_dim, s + 9, 0.1)
                            .into_iter()
                            .map(|v| 1.0 + v)
                            .collect()
                    }),
                    k_norm: spec.qk_norm.then(|| {
                        det_vec(spec.head_dim, s + 10, 0.1)
                            .into_iter()
                            .map(|v| 1.0 + v)
                            .collect()
                    }),
                    ffn_norm: det_vec(h, s + 11, 0.1)
                        .into_iter()
                        .map(|v| 1.0 + v)
                        .collect(),
                    router_w: (spec.num_experts > 0)
                        .then(|| det_vec(h * spec.num_experts, s + 12, 0.3)),
                    gate_w: det_vec(ne * h * inter, s + 13, 0.2),
                    up_w: det_vec(ne * h * inter, s + 14, 0.2),
                    down_w: det_vec(ne * inter * h, s + 15, 0.2),
                }
            })
            .collect();
        (embed, layers, final_norm, lm_head)
    }

    fn rms_f64(x: &[f64], w: &[f32], eps: f64) -> Vec<f64> {
        let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / (x.len() as f64) + eps).sqrt();
        x.iter()
            .zip(w)
            .map(|(&v, &wi)| v * inv * f64::from(wi))
            .collect()
    }

    fn mv_f64(x: &[f64], w: &[f32], in_f: usize, out_f: usize, bias: Option<&[f32]>) -> Vec<f64> {
        (0..out_f)
            .map(|o| {
                let mut acc = bias.map_or(0.0, |b| f64::from(b[o]));
                for i in 0..in_f {
                    acc += x[i] * f64::from(w[i * out_f + o]);
                }
                acc
            })
            .collect()
    }

    fn cpu_ref_forward(
        spec: &GenericResidentArchSpec,
        embed: &[f32],
        layers: &[OwnedLayer],
        final_norm: &[f32],
        lm_head: &[f32],
        tokens: &[u32],
        active_passes: usize,
    ) -> Vec<Vec<f64>> {
        let (h, qd, kvd, inter, kv_cap, rot) = (
            spec.hidden_size,
            spec.q_dim(),
            spec.kv_dim(),
            spec.intermediate_size,
            spec.kv_capacity(),
            spec.rotary_dim(),
        );
        let half_rot = rot / 2;
        let inv_f: Vec<f64> = (0..half_rot)
            .map(|i| 1.0 / f64::from(spec.rope_theta).powf((2 * i) as f64 / rot as f64))
            .collect();
        let sched = spec.execution_schedule(active_passes).unwrap();
        let mut kc = vec![vec![0.0_f64; kv_cap * kvd]; spec.total_kv_slots()];
        let mut vc = vec![vec![0.0_f64; kv_cap * kvd]; spec.total_kv_slots()];
        let mut out = Vec::with_capacity(tokens.len());

        for (pos, &tok) in tokens.iter().enumerate() {
            let mut hidden: Vec<f64> = embed[(tok as usize) * h..(tok as usize + 1) * h]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let ws = spec
                .sliding_window_size
                .map_or(0, |w| (pos + 1).saturating_sub(w));
            let slot = pos % kv_cap;
            for &(phys, kv_slot) in &sched {
                let l = &layers[phys];
                let xn = rms_f64(&hidden, &l.attn_norm, f64::from(spec.rms_norm_eps));
                let mut q = mv_f64(&xn, &l.q_w, h, qd, l.q_bias.as_deref());
                let mut k = mv_f64(&xn, &l.k_w, h, kvd, l.k_bias.as_deref());
                let v = mv_f64(&xn, &l.v_w, h, kvd, l.v_bias.as_deref());
                if let (Some(qn), Some(kn)) = (l.q_norm.as_deref(), l.k_norm.as_deref()) {
                    for hd in 0..spec.num_heads {
                        let s = hd * spec.head_dim;
                        let n = rms_f64(&q[s..s + spec.head_dim], qn, f64::from(spec.rms_norm_eps));
                        q[s..s + spec.head_dim].copy_from_slice(&n);
                    }
                    for hd in 0..spec.num_kv_heads {
                        let s = hd * spec.head_dim;
                        let n = rms_f64(&k[s..s + spec.head_dim], kn, f64::from(spec.rms_norm_eps));
                        k[s..s + spec.head_dim].copy_from_slice(&n);
                    }
                }
                for (arr, nh) in [(&mut q, spec.num_heads), (&mut k, spec.num_kv_heads)] {
                    for hd in 0..nh {
                        for d in 0..half_rot {
                            let (s, c) = ((pos as f64) * inv_f[d]).sin_cos();
                            let off = hd * spec.head_dim;
                            let (a0, a1) = (arr[off + d], arr[off + d + half_rot]);
                            arr[off + d] = a0 * c - a1 * s;
                            arr[off + d + half_rot] = a0 * s + a1 * c;
                        }
                    }
                }
                kc[kv_slot][slot * kvd..(slot + 1) * kvd].copy_from_slice(&k);
                vc[kv_slot][slot * kvd..(slot + 1) * kvd].copy_from_slice(&v);
                let (gqa, scale) = (
                    spec.num_heads / spec.num_kv_heads,
                    1.0 / (spec.head_dim as f64).sqrt(),
                );
                let mut attn = vec![0.0_f64; qd];
                for qh in 0..spec.num_heads {
                    let kvh = qh / gqa;
                    let scores: Vec<f64> = (ws..=pos)
                        .map(|t| {
                            let sl = t % kv_cap;
                            (0..spec.head_dim)
                                .map(|d| {
                                    q[qh * spec.head_dim + d]
                                        * kc[kv_slot][sl * kvd + kvh * spec.head_dim + d]
                                })
                                .sum::<f64>()
                                * scale
                        })
                        .collect();
                    let ms = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<f64> = scores.iter().map(|&s| (s - ms).exp()).collect();
                    let denom: f64 = exps.iter().sum();
                    for (idx, t) in (ws..=pos).enumerate() {
                        let (wt, sl) = (exps[idx] / denom, t % kv_cap);
                        for d in 0..spec.head_dim {
                            attn[qh * spec.head_dim + d] +=
                                wt * vc[kv_slot][sl * kvd + kvh * spec.head_dim + d];
                        }
                    }
                }
                for (dst, o) in hidden.iter_mut().zip(mv_f64(&attn, &l.o_w, qd, h, None)) {
                    *dst += o;
                }

                let fn_in = rms_f64(&hidden, &l.ffn_norm, f64::from(spec.rms_norm_eps));
                if let Some(rw) = l.router_w.as_deref() {
                    let rl = mv_f64(&fn_in, rw, h, spec.num_experts, None);
                    let mr = rl.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let mut pr: Vec<f64> = rl.iter().map(|&v| (v - mr).exp()).collect();
                    let sp: f64 = pr.iter().sum();
                    for p in &mut pr {
                        *p /= sp;
                    }
                    let mut ord: Vec<usize> = (0..spec.num_experts).collect();
                    ord.sort_by(|&a, &b| pr[b].total_cmp(&pr[a]).then_with(|| a.cmp(&b)));
                    ord.truncate(spec.top_k_experts);
                    let ts: f64 = ord.iter().map(|&e| pr[e]).sum();
                    for &e in &ord {
                        let ew = pr[e] / ts;
                        let g = mv_f64(
                            &fn_in,
                            &l.gate_w[e * h * inter..(e + 1) * h * inter],
                            h,
                            inter,
                            None,
                        );
                        let u = mv_f64(
                            &fn_in,
                            &l.up_w[e * h * inter..(e + 1) * h * inter],
                            h,
                            inter,
                            None,
                        );
                        let act: Vec<f64> = g
                            .iter()
                            .zip(&u)
                            .map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv)
                            .collect();
                        for (dst, d) in hidden.iter_mut().zip(mv_f64(
                            &act,
                            &l.down_w[e * inter * h..(e + 1) * inter * h],
                            inter,
                            h,
                            None,
                        )) {
                            *dst += ew * d;
                        }
                    }
                } else {
                    let g = mv_f64(&fn_in, &l.gate_w, h, inter, None);
                    let u = mv_f64(&fn_in, &l.up_w, h, inter, None);
                    let act: Vec<f64> = g
                        .iter()
                        .zip(&u)
                        .map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv)
                        .collect();
                    for (dst, d) in hidden
                        .iter_mut()
                        .zip(mv_f64(&act, &l.down_w, inter, h, None))
                    {
                        *dst += d;
                    }
                }
            }
            let fn_out = rms_f64(&hidden, final_norm, f64::from(spec.rms_norm_eps));
            let mut logits = mv_f64(&fn_out, lm_head, h, spec.vocab_size, None);
            if let Some(cap) = spec.final_logit_softcap {
                let c = f64::from(cap);
                for v in &mut logits {
                    *v = c * (*v / c).tanh();
                }
            }
            out.push(logits);
        }
        out
    }

    #[test]
    fn test_generic_resident_qwen3_gpu_fp64_parity() {
        let spec = GenericResidentArchSpec {
            family: GenericResidentFamily::Qwen3,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            intermediate_size: 64,
            vocab_size: 48,
            max_seq_len: 16,
            qk_norm: true,
            qkv_bias: false,
            partial_rotary_factor: 1.0,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            sliding_window_size: None,
            final_logit_softcap: None,
            loop_start: 0,
            loop_end: 0,
            loop_passes: 1,
            num_experts: 0,
            top_k_experts: 0,
        };
        let (embed, layers, final_norm, lm_head) = build_model(&spec, 42);
        let refs: Vec<_> = layers.iter().map(OwnedLayer::as_ref).collect();
        let tokens = [3u32, 11, 27, 5];
        let ref_logits = cpu_ref_forward(&spec, &embed, &layers, &final_norm, &lm_head, &tokens, 1);

        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        {
            let mut sess =
                MetalGenericResidentSession::new(spec, &embed, &refs, &final_norm, &lm_head)
                    .unwrap();
            for (pos, &tok) in tokens.iter().enumerate() {
                let gpu = sess.step_token_logits(tok, pos).unwrap();
                let max_err = gpu
                    .iter()
                    .zip(&ref_logits[pos])
                    .map(|(&g, &r)| (f64::from(g) - r).abs())
                    .fold(0.0_f64, f64::max);
                assert!(max_err <= 5e-3, "Qwen3 pos={pos} max_err={max_err} > 5e-3");
            }
            sess.reset_kv();
            let argmax = sess.step_token_argmax(tokens[0], 0).unwrap();
            let ref_argmax = ref_logits[0]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            assert_eq!(argmax, ref_argmax);
        }
        #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
        assert!(
            MetalGenericResidentSession::new(spec, &embed, &refs, &final_norm, &lm_head).is_err()
        );
    }

    #[test]
    fn test_generic_resident_varloop_swa_softcap_gpu_parity_and_depth_scaling() {
        let spec = GenericResidentArchSpec {
            family: GenericResidentFamily::Inkling2VarLoop,
            hidden_size: 32,
            num_layers: 4,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            intermediate_size: 64,
            vocab_size: 40,
            max_seq_len: 16,
            qk_norm: true,
            qkv_bias: false,
            partial_rotary_factor: 0.25,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            sliding_window_size: Some(2),
            final_logit_softcap: Some(30.0),
            loop_start: 1,
            loop_end: 3,
            loop_passes: 3,
            num_experts: 0,
            top_k_experts: 0,
        };
        let (embed, layers, final_norm, lm_head) = build_model(&spec, 9001);
        let refs: Vec<_> = layers.iter().map(OwnedLayer::as_ref).collect();
        let tokens = [2u32, 9, 17, 25];
        let ref_3p = cpu_ref_forward(&spec, &embed, &layers, &final_norm, &lm_head, &tokens, 3);
        let ref_1p = cpu_ref_forward(&spec, &embed, &layers, &final_norm, &lm_head, &tokens, 1);

        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        {
            let mut sess =
                MetalGenericResidentSession::new(spec, &embed, &refs, &final_norm, &lm_head)
                    .unwrap();
            assert_eq!(sess.num_physical_layers(), 4);
            assert_eq!(sess.num_kv_slots(), 8);

            let mut gpu_3p = Vec::new();
            for (pos, &tok) in tokens.iter().enumerate() {
                let logits = sess.step_token_logits_with_passes(tok, pos, 3).unwrap();
                let max_err = logits
                    .iter()
                    .zip(&ref_3p[pos])
                    .map(|(&g, &r)| (f64::from(g) - r).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_err <= 5e-3,
                    "VarLoop 3-pass pos={pos} max_err={max_err} > 5e-3"
                );
                gpu_3p.push(logits);
            }
            sess.reset_kv();
            let mut max_diff = 0.0_f64;
            for (pos, &tok) in tokens.iter().enumerate() {
                let logits = sess.step_token_logits_with_passes(tok, pos, 1).unwrap();
                let max_err = logits
                    .iter()
                    .zip(&ref_1p[pos])
                    .map(|(&g, &r)| (f64::from(g) - r).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_err <= 5e-3,
                    "VarLoop 1-pass pos={pos} max_err={max_err} > 5e-3"
                );
                for (&a, &b) in logits.iter().zip(&gpu_3p[pos]) {
                    max_diff = max_diff.max(f64::from((a - b).abs()));
                }
            }
            assert!(
                max_diff > 1e-2,
                "1-pass vs 3-pass must produce distinct outputs"
            );
        }
        #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
        assert!(
            MetalGenericResidentSession::new(spec, &embed, &refs, &final_norm, &lm_head).is_err()
        );
    }

    #[test]
    fn test_generic_resident_qwen3_moe_and_q4_0_gpu() {
        let spec = GenericResidentArchSpec {
            family: GenericResidentFamily::Qwen3MoE,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            intermediate_size: 32,
            vocab_size: 32,
            max_seq_len: 8,
            qk_norm: true,
            qkv_bias: false,
            partial_rotary_factor: 1.0,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            sliding_window_size: None,
            final_logit_softcap: None,
            loop_start: 0,
            loop_end: 0,
            loop_passes: 1,
            num_experts: 4,
            top_k_experts: 2,
        };
        let (embed, layers, final_norm, lm_head) = build_model(&spec, 777);
        let refs: Vec<_> = layers.iter().map(OwnedLayer::as_ref).collect();
        let tokens = [1u32, 6, 14];
        let ref_logits = cpu_ref_forward(&spec, &embed, &layers, &final_norm, &lm_head, &tokens, 1);

        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        {
            let mut sess = MetalGenericResidentSession::new(
                spec.clone(),
                &embed,
                &refs,
                &final_norm,
                &lm_head,
            )
            .unwrap();
            for (pos, &tok) in tokens.iter().enumerate() {
                let gpu = sess.step_token_logits(tok, pos).unwrap();
                let max_err = gpu
                    .iter()
                    .zip(&ref_logits[pos])
                    .map(|(&g, &r)| (f64::from(g) - r).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_err <= 5e-3,
                    "Qwen3MoE FP16 pos={pos} max_err={max_err} > 5e-3"
                );
            }
            let mut sess_q4 = MetalGenericResidentSession::new_with_precision(
                spec,
                &embed,
                &refs,
                &final_norm,
                &lm_head,
                ResidentWeightPrecision::Q4_0,
            )
            .unwrap();
            let q4_logits = sess_q4.step_token_logits(tokens[0], 0).unwrap();
            assert!(q4_logits.iter().all(|v| v.is_finite()));
        }
    }
}
