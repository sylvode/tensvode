//! CUDA GPU-resident accelerator bridge for `Inkling2CausalDecodeSession`.
//!
//! Keeps all 24 physical layers' BF16 attention/router/controller weights, per-group-32 packed
//! MoE experts (`Group32Q4` or `Group32Q2` with IEEE-754 FP16 group scales), and BF16 LM-head
//! resident in GPU VRAM. When TVQPACK v5 compact packed slabs are already present in memory,
//! uploads them directly to VRAM with zero FP32 expansion or re-packing.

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
use crate::inkling2_group_quant::{Inkling2ExpertQuantFormat, Inkling2PackedExpertSlab};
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
    let fallback_fmt = Inkling2ExpertQuantFormat::default_from_env();
    let expert_bits = weights
        .layers
        .first()
        .and_then(|l| l.packed_w13.as_ref().map(|s| s.format.bits()))
        .unwrap_or_else(|| fallback_fmt.bits());

    // Only pack layers that don't already carry compact TVQPACK v5 slabs.
    let mut temp_slabs: Vec<Option<(Inkling2PackedExpertSlab, Inkling2PackedExpertSlab)>> =
        Vec::with_capacity(weights.layers.len());
    for layer in &weights.layers {
        if layer.packed_w13.is_some() && layer.packed_w2.is_some() {
            temp_slabs.push(None);
        } else {
            let s13 = Inkling2PackedExpertSlab::pack_from_f32_experts(
                &layer.experts_w13,
                2 * spec.intermediate_size,
                spec.hidden_size,
                fallback_fmt,
                n_threads,
            )?;
            let s2 = Inkling2PackedExpertSlab::pack_from_f32_experts(
                &layer.experts_w2,
                spec.hidden_size,
                spec.intermediate_size,
                fallback_fmt,
                n_threads,
            )?;
            temp_slabs.push(Some((s13, s2)));
        }
    }

    let layer_refs: Vec<CudaInkling2CausalLayerRef<'_>> = weights
        .layers
        .iter()
        .zip(temp_slabs.iter())
        .map(|(l, tmp)| {
            let (s13, s2) = match (l.packed_w13.as_ref(), l.packed_w2.as_ref(), tmp.as_ref()) {
                (Some(a), Some(b), _) => (a, b),
                (_, _, Some((a, b))) => (a, b),
                _ => unreachable!("either pre-packed or freshly packed slabs exist"),
            };
            CudaInkling2CausalLayerRef {
                wq_du: &l.wq_du,
                wk_dv: &l.wk_dv,
                wv_dv: &l.wv_dv,
                wo_ud: &l.wo_ud,
                attn_sink_proj: &l.causal.attn_sink_proj,
                attn_gate_proj: l.causal.attn_gate_proj.as_deref(),
                attn_rel_proj: l.causal.attn_rel_proj.as_deref(),
                router_weight: &l.router_weight,
                experts_w13_packed: &s13.packed,
                experts_w13_scales_f16: &s13.scales_f16,
                experts_w2_packed: &s2.packed,
                experts_w2_scales_f16: &s2.scales_f16,
            }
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
        expert_bits,
        &layer_refs,
        &loop_ctrls_ref,
        &weights.lm_head,
    )?;
    Ok(Some(resident))
}
