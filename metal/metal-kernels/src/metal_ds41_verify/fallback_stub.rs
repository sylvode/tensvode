use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

use super::{
    Ds41DedupExpertDispatch, Ds41DedupRoutingBatch, Ds41ResidentExpertRef,
    Ds41ResidentLinearRef, Ds41SharedBuffer, Ds41VerifyLayerAttnArgs,
    Ds41VerifySourcePrecompArgs, Ds41VerifySourcePrecompOut,
};

fn unsupported(op: &'static str) -> CoreError {
    CoreError::quant(
        QuantErrorCode::KernelUnsupported,
        op,
        "requires Apple Metal (--features metal)",
    )
}

#[must_use]
pub const fn gpu_ds41_metal4_nax_active() -> bool {
    false
}

pub fn gpu_ds41_batch_gemm(
    _w: Ds41ResidentLinearRef<'_>,
    _x_flat: &[f32],
    _m_tokens: usize,
    _round_bf16: bool,
) -> CoreResult<Vec<f32>> {
    Err(unsupported("gpu_ds41_batch_gemm"))
}

pub fn gpu_ds41_batch_gemm_group(
    _ws: &[(Ds41ResidentLinearRef<'_>, bool)],
    _x_flat: &[f32],
    _m_tokens: usize,
) -> CoreResult<Vec<Vec<f32>>> {
    Err(unsupported("gpu_ds41_batch_gemm_group"))
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_ds41_batch_bidir_attn_wo_ab(
    _q_flat: &[f32],
    _draft_kv_flat: &[f32],
    _window_kv: &Ds41SharedBuffer,
    _win_size: usize,
    _main_valid_len: usize,
    _m_tokens: usize,
    _attn_sink: &Ds41SharedBuffer,
    _rope_sincos_flat: &[(f32, f32)],
    _half_rd: usize,
    _n_heads: usize,
    _head_dim: usize,
    _wo_a: Ds41ResidentLinearRef<'_>,
    _o_groups: usize,
    _o_rank: usize,
    _group_in: usize,
    _wo_b: Ds41ResidentLinearRef<'_>,
) -> CoreResult<Vec<f32>> {
    Err(unsupported("gpu_ds41_batch_bidir_attn_wo_ab"))
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_ds41_batch_sparse_attn_wo_ab(
    _q_flat: &[f32],
    _new_kv_flat: &[f32],
    _window_kv: &Ds41SharedBuffer,
    _win_size: usize,
    _start_pos: usize,
    _m_tokens: usize,
    _commit_new_kv: bool,
    _comp_packed: Option<&Ds41SharedBuffer>,
    _comp_scales: Option<&Ds41SharedBuffer>,
    _comp_idxs_flat: &[i32],
    _comp_stride: usize,
    _n_comp: usize,
    _comp_offset: i32,
    _comp_len: usize,
    _attn_sink: &Ds41SharedBuffer,
    _rope_sincos_flat: &[(f32, f32)],
    _half_rd: usize,
    _n_heads: usize,
    _head_dim: usize,
    _wo_a: Ds41ResidentLinearRef<'_>,
    _o_groups: usize,
    _o_rank: usize,
    _group_in: usize,
    _wo_b: Ds41ResidentLinearRef<'_>,
) -> CoreResult<Vec<f32>> {
    Err(unsupported("gpu_ds41_batch_sparse_attn_wo_ab"))
}

pub fn gpu_ds41_batch_moe_dedup(
    _x_flat: &[f32],
    _m_tokens: usize,
    _unique_routed: &[Ds41DedupExpertDispatch<'_>],
    _shared: Ds41ResidentExpertRef<'_>,
    _swiglu_limit: f32,
) -> CoreResult<Vec<f32>> {
    Err(unsupported("gpu_ds41_batch_moe_dedup"))
}

/// Non-Metal stub for [`Ds41MetalVerifyPipe`].
pub struct Ds41MetalVerifyPipe;

impl Ds41MetalVerifyPipe {
    #[allow(clippy::too_many_arguments)]
    pub fn begin(
        _h4_init_flat: &[f32],
        _pre_mix_init: &[[f32; 4]],
        _m_tokens: usize,
        _dim: usize,
        _max_q_out: usize,
        _max_mid: usize,
        _max_inter: usize,
        _max_experts: usize,
        _max_comp_slots: usize,
        _max_vocab: usize,
    ) -> CoreResult<Self> {
        Err(unsupported("Ds41MetalVerifyPipe::begin"))
    }

    pub fn run_layer_attn_through_gate_dedup(
        &mut self,
        _args: &Ds41VerifyLayerAttnArgs<'_>,
    ) -> CoreResult<Ds41DedupRoutingBatch> {
        Err(unsupported(
            "Ds41MetalVerifyPipe::run_layer_attn_through_gate_dedup",
        ))
    }

    pub fn run_layer_source_qkv_and_precomp(
        &mut self,
        _args: &Ds41VerifyLayerAttnArgs<'_>,
        _pre: &Ds41VerifySourcePrecompArgs<'_>,
    ) -> CoreResult<Ds41VerifySourcePrecompOut> {
        Err(unsupported(
            "Ds41MetalVerifyPipe::run_layer_source_qkv_and_precomp",
        ))
    }

    pub fn run_layer_post_qkv_through_gate_dedup(
        &mut self,
        _args: &Ds41VerifyLayerAttnArgs<'_>,
    ) -> CoreResult<Ds41DedupRoutingBatch> {
        Err(unsupported(
            "Ds41MetalVerifyPipe::run_layer_post_qkv_through_gate_dedup",
        ))
    }

    pub fn encode_layer_moe_dedup_and_hc_post(
        &mut self,
        _unique_routed: &[Ds41DedupExpertDispatch<'_>],
        _shared: Ds41ResidentExpertRef<'_>,
        _swiglu_limit: f32,
    ) -> CoreResult<()> {
        Err(unsupported(
            "Ds41MetalVerifyPipe::encode_layer_moe_dedup_and_hc_post",
        ))
    }

    #[allow(clippy::type_complexity)]
    pub fn sync_read_state(&mut self) -> CoreResult<(Vec<Vec<f32>>, Vec<[f32; 4]>)> {
        Err(unsupported("Ds41MetalVerifyPipe::sync_read_state"))
    }

    pub fn finish_with_final_norm_and_lm_head(
        self,
        _final_norm: &Ds41SharedBuffer,
        _rms_eps: f64,
        _lm_head: Ds41ResidentLinearRef<'_>,
    ) -> CoreResult<Vec<Vec<f32>>> {
        Err(unsupported(
            "Ds41MetalVerifyPipe::finish_with_final_norm_and_lm_head",
        ))
    }
}
