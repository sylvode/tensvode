//! Architecture specification, execution-schedule planning, embedded MSL kernels, and
//! quantized weight upload helpers for the generic GGUF resident Metal engine.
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

pub(crate) fn validate_generic_inputs(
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
pub(crate) mod gpu_plan {
    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use objc2_metal::{MTLBuffer, MTLDevice};
    use tensvode_core_error::CoreResult;

    use crate::metal_gpu_exec::imp::{create_shared_u8_buffer, create_shared_u16_buffer};
    use crate::metal_gpu_exec::transpose_f32_kn_to_f16_nk;
    use crate::metal_resident_quant::{
        Q4_0_BLOCK_BYTES, Q4_0_BLOCK_ELEMS, ResidentWeightPrecision, pack_f32_to_q4_0_rowmajor,
    };

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct EmbedParams {
        pub(crate) token_id: u32,
        pub(crate) hidden: u32,
        pub(crate) vocab: u32,
        pub(crate) _p: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct RmsParams {
        pub(crate) hidden: u32,
        pub(crate) eps: f32,
        pub(crate) _p0: u32,
        pub(crate) _p1: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct HeadRmsParams {
        pub(crate) num_heads: u32,
        pub(crate) head_dim: u32,
        pub(crate) eps: f32,
        pub(crate) _p: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct GemvParams {
        pub(crate) k: u32,
        pub(crate) n: u32,
        pub(crate) bpr: u32,
        pub(crate) stride: u32,
        pub(crate) slot: u32,
        pub(crate) flags: u32,
        pub(crate) _p0: u32,
        pub(crate) _p1: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct RopeKvParams {
        pub(crate) pos: u32,
        pub(crate) kv_cap: u32,
        pub(crate) nq: u32,
        pub(crate) nkv: u32,
        pub(crate) hd: u32,
        pub(crate) rot: u32,
        pub(crate) kvd: u32,
        pub(crate) _p: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct GqaSwaParams {
        pub(crate) pos: u32,
        pub(crate) ws: u32,
        pub(crate) kv_cap: u32,
        pub(crate) nq: u32,
        pub(crate) gqa: u32,
        pub(crate) hd: u32,
        pub(crate) kvd: u32,
        pub(crate) scale: f32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct RouterParams {
        pub(crate) ne: u32,
        pub(crate) tk: u32,
        pub(crate) _p0: u32,
        pub(crate) _p1: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct SoftcapParams {
        pub(crate) vocab: u32,
        pub(crate) cap: f32,
        pub(crate) _p0: u32,
        pub(crate) _p1: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct VecParams {
        pub(crate) n: u32,
        pub(crate) _p0: u32,
        pub(crate) _p1: u32,
        pub(crate) _p2: u32,
    }

    pub(crate) type MtlBuf = Retained<ProtocolObject<dyn MTLBuffer>>;

    pub(crate) struct PhysicalLayerBuffers {
        pub(crate) attn_norm: MtlBuf,
        pub(crate) q_w: MtlBuf,
        pub(crate) k_w: MtlBuf,
        pub(crate) v_w: MtlBuf,
        pub(crate) o_w: MtlBuf,
        pub(crate) q_bias: Option<MtlBuf>,
        pub(crate) k_bias: Option<MtlBuf>,
        pub(crate) v_bias: Option<MtlBuf>,
        pub(crate) q_norm: Option<MtlBuf>,
        pub(crate) k_norm: Option<MtlBuf>,
        pub(crate) ffn_norm: MtlBuf,
        pub(crate) router_w: Option<MtlBuf>,
        pub(crate) gate_w: MtlBuf,
        pub(crate) up_w: MtlBuf,
        pub(crate) down_w: MtlBuf,
    }
    pub(crate) struct KvSlotBuffers {
        pub(crate) k_cache: MtlBuf,
        pub(crate) v_cache: MtlBuf,
    }

    pub(crate) fn upload_matrix(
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

    pub(crate) fn expert_stride(
        in_f: usize,
        out_f: usize,
        precision: ResidentWeightPrecision,
    ) -> u32 {
        match precision {
            ResidentWeightPrecision::Fp16 => (in_f * out_f) as u32,
            ResidentWeightPrecision::Q4_0 => {
                (out_f * in_f.div_ceil(Q4_0_BLOCK_ELEMS) * Q4_0_BLOCK_BYTES) as u32
            }
        }
    }
}
