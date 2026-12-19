//! CUDA GPU-resident accelerator bridge for `Inkling2CausalDecodeSession`.
//!
//! Keeps all 24 physical layers' BF16 attention/router/controller weights, packed 2-bit MoE
//! experts, and BF16 LM-head resident in GPU VRAM. On non-GPU hosts returns `Ok(None)` explicitly
//! (so callers surface `"cpu"` instead of silently claiming GPU residency); on live NVIDIA GPUs
//! any upload or kernel error propagates strictly fail-closed.

#[cfg(feature = "cuda")]
use tensvode_core_error::CoreResult;
#[cfg(feature = "cuda")]
use tensvode_cuda_core::{
    CudaBackendHandle, CudaInkling2CausalLayerRef, CudaInkling2CausalResident,
    CudaInkling2LoopCtrlRef,
};

#[cfg(feature = "cuda")]
use crate::inkling2_fused_decode::Inkling2CausalComputeAccel;
#[cfg(feature = "cuda")]
use crate::inkling2_fused_math::quantize_experts_parallel;
#[cfg(feature = "cuda")]
use crate::inkling2_native_bridge::Inkling2WorkingWeights;

#[cfg(feature = "cuda")]
impl Inkling2CausalComputeAccel for CudaInkling2CausalResident {
    fn device_label(&self) -> &'static str {
        "cuda-resident"
    }

    fn project_attn_inputs(
        &mut self,
        layer_idx: usize,
        q_in: &[f32],
        k_in: &[f32],
        v_in: &[f32],
    ) -> CoreResult<(
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Option<Vec<f32>>,
        Option<Vec<f32>>,
    )> {
        CudaInkling2CausalResident::project_attn_inputs(self, layer_idx, q_in, k_in, v_in)
    }

    fn project_wo(&mut self, layer_idx: usize, attn_out: &[f32]) -> CoreResult<Vec<f32>> {
        CudaInkling2CausalResident::project_wo(self, layer_idx, attn_out)
    }

    fn project_router(&mut self, layer_idx: usize, ffn_normed: &[f32]) -> CoreResult<Vec<f32>> {
        CudaInkling2CausalResident::project_router(self, layer_idx, ffn_normed)
    }

    fn run_moe_2bit_situ(
        &mut self,
        layer_idx: usize,
        x: &[f32],
        exp_ids: &[usize],
        exp_weights: &[f32],
        situ_beta: f32,
        situ_linear_beta: f32,
    ) -> CoreResult<Vec<f32>> {
        CudaInkling2CausalResident::run_moe_2bit_situ(
            self,
            layer_idx,
            x,
            exp_ids,
            exp_weights,
            situ_beta,
            situ_linear_beta,
        )
    }

    fn run_loop_controller(
        &mut self,
        core_idx: usize,
        slot: usize,
        gate_in_2h: &[f32],
    ) -> CoreResult<(Vec<f32>, Vec<f32>)> {
        CudaInkling2CausalResident::run_loop_controller(self, core_idx, slot, gate_in_2h)
    }

    fn project_lm_head(&mut self, final_hidden: &[f32]) -> CoreResult<Vec<f32>> {
        CudaInkling2CausalResident::project_lm_head(self, final_hidden)
    }
}

#[cfg(feature = "cuda")]
struct PackedLayerExperts {
    w13_packed: Vec<u8>,
    w13_scales: Vec<f32>,
    w2_packed: Vec<u8>,
    w2_scales: Vec<f32>,
}

/// Uploads the full causal `Inkling-2` working weights into GPU VRAM when a live NVIDIA CUDA
/// device is present. Returns `Ok(None)` explicitly on non-GPU hosts (or when
/// `TV_INKLING2_CAUSAL_FORCE_CPU=1` is explicitly requested for CPU/CUDA parity verification).
#[cfg(feature = "cuda")]
pub(crate) fn try_build_cuda_causal_resident(
    weights: &Inkling2WorkingWeights,
) -> CoreResult<Option<CudaInkling2CausalResident>> {
    if std::env::var("TV_INKLING2_CAUSAL_FORCE_CPU")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    {
        return Ok(None);
    }
    let handle = CudaBackendHandle::new_sm80();
    if handle.live_driver_and_ctx().is_none() {
        return Ok(None);
    }

    let spec = &weights.spec;
    let n_threads = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4);
    let mut packed_layers = Vec::with_capacity(weights.layers.len());
    for layer in &weights.layers {
        let q13 = quantize_experts_parallel(&layer.experts_w13, n_threads);
        let mut w13_packed = Vec::new();
        let mut w13_scales = Vec::with_capacity(q13.len());
        for (_, p, s) in q13 {
            w13_packed.extend_from_slice(&p);
            w13_scales.push(s);
        }
        let q2 = quantize_experts_parallel(&layer.experts_w2, n_threads);
        let mut w2_packed = Vec::new();
        let mut w2_scales = Vec::with_capacity(q2.len());
        for (_, p, s) in q2 {
            w2_packed.extend_from_slice(&p);
            w2_scales.push(s);
        }
        packed_layers.push(PackedLayerExperts {
            w13_packed,
            w13_scales,
            w2_packed,
            w2_scales,
        });
    }

    let layer_refs: Vec<CudaInkling2CausalLayerRef<'_>> = weights
        .layers
        .iter()
        .zip(packed_layers.iter())
        .map(|(l, pl)| CudaInkling2CausalLayerRef {
            wq_du: &l.wq_du,
            wk_dv: &l.wk_dv,
            wv_dv: &l.wv_dv,
            wo_ud: &l.wo_ud,
            attn_sink_proj: &l.causal.attn_sink_proj,
            attn_gate_proj: l.causal.attn_gate_proj.as_deref(),
            attn_rel_proj: l.causal.attn_rel_proj.as_deref(),
            router_weight: &l.router_weight,
            experts_w13_packed: &pl.w13_packed,
            experts_w13_scales: &pl.w13_scales,
            experts_w2_packed: &pl.w2_packed,
            experts_w2_scales: &pl.w2_scales,
        })
        .collect();

    let loop_ctrls_ref: Vec<[CudaInkling2LoopCtrlRef<'_>; 4]> = weights
        .causal_global
        .loop_layers
        .iter()
        .map(|lw| {
            std::array::from_fn(|slot| CudaInkling2LoopCtrlRef {
                rank: lw.ctrls[slot].rank,
                ctrl_down: &lw.ctrls[slot].ctrl_down,
                ctrl_gain: &lw.ctrls[slot].ctrl_gain,
                ctrl_forget: &lw.ctrls[slot].ctrl_forget,
            })
        })
        .collect();

    let resident = handle.create_inkling2_causal_resident(
        spec.hidden_size,
        spec.q_dim(),
        spec.kv_dim(),
        spec.num_attention_heads,
        weights.causal_global.relative_length.max(1),
        spec.n_routed_experts,
        spec.num_experts_per_tok.min(spec.n_routed_experts).max(1),
        spec.intermediate_size,
        spec.vocab_size,
        &layer_refs,
        &loop_ctrls_ref,
        &weights.lm_head,
    )?;
    Ok(Some(resident))
}
