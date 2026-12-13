//! Parameter structs, pipeline bundle, and scratch buffer allocations for
//! batched `M=1..8` `MetalResidentInkling2Session` verification.

use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputePipelineState, MTLDevice};

use crate::metal_gpu_exec::imp::{compile_library, pipeline_from_library};
use crate::metal_inkling2_resident_types::MAX_INK2_RES_BLOCKS;
use crate::metal_inkling2_verify_msl::{
    MAX_INK2_VERIFY_BATCH, build_inkling2_verify_msl_source, build_inkling2_verify_msl_source_m4,
};

use super::super::imp::{MtlBuf, MtlPso, alloc_bytes, alloc_f32};

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2VEmbdParams {
    pub n_embd: u32,
    pub blocks: u32,
    pub batch_m: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2VCopyParams {
    pub src_stride: u32,
    pub dst_stride: u32,
    pub src_off: u32,
    pub dst_off: u32,
    pub count: u32,
    pub batch_m: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2VRmsNormParams {
    pub n_embd: u32,
    pub src_stride: u32,
    pub src_off: u32,
    pub dst_stride: u32,
    pub dst_off: u32,
    pub batch_m: u32,
    pub eps: f32,
    pub has_gamma: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2VMixDepthParams {
    pub n_embd: u32,
    pub n_blocks: u32,
    pub n_queries: u32,
    pub batch_m: u32,
    pub blocks_tok_stride: u32,
    pub out_tok_stride: u32,
    pub gamma_stride: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2VLoopPairParams {
    pub n_embd: u32,
    pub n_branches: u32,
    pub cur_tok_stride: u32,
    pub cur_base: u32,
    pub msg_tok_stride: u32,
    pub msg_base: u32,
    pub batch_m: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2VLoopApplyParams {
    pub n_embd: u32,
    pub rank: u32,
    pub cur_tok_stride: u32,
    pub cur_off: u32,
    pub msg_tok_stride: u32,
    pub msg_off: u32,
    pub h_tok_stride: u32,
    pub batch_m: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2VGemmParams {
    pub in_dim: u32,
    pub out_dim: u32,
    pub blocks: u32,
    pub batch_m: u32,
    pub x_tok_stride: u32,
    pub x_off: u32,
    pub out_tok_stride: u32,
    pub out_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2VWoPostParams {
    pub in_dim: u32,
    pub out_dim: u32,
    pub blocks: u32,
    pub batch_m: u32,
    pub n_conv: u32,
    pub hist_stride: u32,
    pub add_res: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2VShortConvKParams {
    pub kv_dim: u32,
    pub head_dim: u32,
    pub n_head_kv: u32,
    pub n_conv: u32,
    pub hist_stride: u32,
    pub has_dyn: u32,
    pub start_pos: u32,
    pub capacity: u32,
    pub is_swa: u32,
    pub batch_m: u32,
    pub qk_clip: f32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2VShortConvVParams {
    pub kv_dim: u32,
    pub head_dim: u32,
    pub n_head_kv: u32,
    pub n_conv: u32,
    pub hist_stride: u32,
    pub has_dyn: u32,
    pub start_pos: u32,
    pub capacity: u32,
    pub is_swa: u32,
    pub batch_m: u32,
    pub eps: f32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2VQRClipParams {
    pub n_head: u32,
    pub head_dim: u32,
    pub d_rel: u32,
    pub batch_m: u32,
    pub start_pos: u32,
    pub is_swa: u32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_scale_alpha: f32,
    pub log_scale_floor: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2VAttnParams {
    pub n_head: u32,
    pub n_head_kv: u32,
    pub head_dim: u32,
    pub d_rel: u32,
    pub rel_extent: u32,
    pub cache_len: u32,
    pub start_pos: u32,
    pub window_limit: u32,
    pub batch_m: u32,
    pub qk_scale: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2VRouterSelectParams {
    pub n_expert: u32,
    pub top_k: u32,
    pub has_bias: u32,
    pub batch_m: u32,
    pub weight_scale: f32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2VMoeGateUpParams {
    pub in_dim: u32,
    pub n_ff: u32,
    pub blocks: u32,
    pub top_k: u32,
    pub batch_m: u32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2VMoeDownParams {
    pub in_dim: u32,
    pub out_dim: u32,
    pub blocks: u32,
    pub top_k: u32,
    pub batch_m: u32,
    pub n_conv: u32,
    pub hist_stride: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2VLmHeadParams {
    pub in_dim: u32,
    pub vocab_size: u32,
    pub blocks: u32,
    pub batch_m: u32,
    pub n_groups: u32,
    pub softcap: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ink2VCommitConvParams {
    pub n_channels: u32,
    pub hlen: u32,
    pub hist_stride: u32,
    pub accepted: u32,
}

pub(in super::super) struct Ink2VerifyPipelines {
    pub embd_q8_norm: MtlPso,
    pub copy_strided: MtlPso,
    pub rmsnorm: MtlPso,
    pub mix_depth: MtlPso,
    pub mix_depth_rmsnorm: MtlPso,
    pub rmsnorm_pair_batch: MtlPso,
    pub loop_ctrl_apply_f16: MtlPso,
    pub gemm_q8_0: MtlPso,
    pub gemm_q8_0_m4: MtlPso,
    pub wo_q8_postconv_res: MtlPso,
    pub wo_q8_postconv_res_m4: MtlPso,
    pub gemm_f16: MtlPso,
    pub shortconv_k_clip_store: MtlPso,
    pub shortconv_v_norm_store: MtlPso,
    pub q_r_clip_tau: MtlPso,
    pub gqa_rel_sink_gate: MtlPso,
    pub router_topk_dedup_plan: MtlPso,
    pub moe_gate_up_dedup_nvfp4: MtlPso,
    pub moe_gate_up_dedup_nvfp4_m4: MtlPso,
    pub moe_gate_up_dedup_q5_k: MtlPso,
    pub moe_down_stage1_nvfp4: MtlPso,
    pub moe_down_stage1_nvfp4_m4: MtlPso,
    pub moe_down_stage1_q8_0: MtlPso,
    pub moe_down_reduce_postconv_res: MtlPso,
    pub lmhead_q8_argmax1: MtlPso,
    pub lmhead_q8_argmax1_m4: MtlPso,
    pub argmax_stage2: MtlPso,
    pub commit_conv_ring: MtlPso,
}

pub(in super::super) struct Ink2VerifyScratch {
    pub token_ids: MtlBuf,
    pub cur: MtlBuf,
    pub inp_sa: MtlBuf,
    pub ffn_inp: MtlBuf,
    pub prelude: MtlBuf,
    pub bank_out: MtlBuf,
    pub blocks_norm: MtlBuf,
    pub prelude_blocks: MtlBuf,
    pub bank_norm: MtlBuf,
    pub attn_in: MtlBuf,
    pub attn_normed: MtlBuf,
    pub loop_msgs: MtlBuf,
    pub ctrl_pair: MtlBuf,
    pub ctrl_h: MtlBuf,
    pub q_buf: MtlBuf,
    pub k_raw: MtlBuf,
    pub v_raw: MtlBuf,
    pub k_dyn: MtlBuf,
    pub v_dyn: MtlBuf,
    pub r_buf: MtlBuf,
    pub sinks: MtlBuf,
    pub gate_logits: MtlBuf,
    pub attn_out: MtlBuf,
    pub ffn_in: MtlBuf,
    pub ffn_normed: MtlBuf,
    pub router_logits: MtlBuf,
    pub unique_count: MtlBuf,
    pub unique_exp_id: MtlBuf,
    pub unique_mask: MtlBuf,
    pub unique_slot: MtlBuf,
    pub unique_weight: MtlBuf,
    pub moe_hidden: MtlBuf,
    pub moe_down_parts: MtlBuf,
    pub partial_vals: MtlBuf,
    pub partial_idx: MtlBuf,
    pub out_tokens: MtlBuf,
    pub taps_out: MtlBuf,
    pub lm_v_groups: usize,
}

pub(in super::super) fn init_verify_state(
    device: &ProtocolObject<dyn MTLDevice>,
    cfg: &super::super::Inkling2ResidentConfig,
) -> Result<(Ink2VerifyPipelines, Ink2VerifyScratch), String> {
    let msl_src = build_inkling2_verify_msl_source();
    let lib = compile_library(device, &msl_src)
        .map_err(|e| format!("Inkling2 verify MSL compile failed: {e:?}"))?;
    let msl_src_m4 = build_inkling2_verify_msl_source_m4();
    let lib_m4 = compile_library(device, &msl_src_m4)
        .map_err(|e| format!("Inkling2 verify M4 MSL compile failed: {e:?}"))?;
    let pso = |name: &str| {
        pipeline_from_library(device, &lib, name)
            .map_err(|e| format!("Verify PSO `{name}` failed: {e:?}"))
    };
    let pso_m4 = |name: &str| {
        pipeline_from_library(device, &lib_m4, name)
            .map_err(|e| format!("Verify M4 PSO `{name}` failed: {e:?}"))
    };
    let psos = Ink2VerifyPipelines {
        embd_q8_norm: pso("tv_ink2v_embd_q8_0_norm")?,
        copy_strided: pso("tv_ink2v_copy_strided")?,
        rmsnorm: pso("tv_ink2v_rmsnorm")?,
        mix_depth: pso("tv_ink2v_mix_depth")?,
        mix_depth_rmsnorm: pso("tv_ink2v_mix_depth_rmsnorm")?,
        rmsnorm_pair_batch: pso("tv_ink2v_rmsnorm_pair_batch")?,
        loop_ctrl_apply_f16: pso("tv_ink2v_loop_ctrl_apply_f16")?,
        gemm_q8_0: pso("tv_ink2v_gemm_q8_0")?,
        gemm_q8_0_m4: pso_m4("tv_ink2v_gemm_q8_0")?,
        wo_q8_postconv_res: pso("tv_ink2v_wo_q8_postconv_res")?,
        wo_q8_postconv_res_m4: pso_m4("tv_ink2v_wo_q8_postconv_res")?,
        gemm_f16: pso("tv_ink2v_gemm_f16")?,
        shortconv_k_clip_store: pso("tv_ink2v_shortconv_k_clip_store")?,
        shortconv_v_norm_store: pso("tv_ink2v_shortconv_v_norm_store")?,
        q_r_clip_tau: pso("tv_ink2v_q_r_clip_tau")?,
        gqa_rel_sink_gate: pso("tv_ink2v_gqa_rel_sink_gate")?,
        router_topk_dedup_plan: pso("tv_ink2v_router_topk_dedup_plan")?,
        moe_gate_up_dedup_nvfp4: pso("tv_ink2v_moe_gate_up_dedup_nvfp4")?,
        moe_gate_up_dedup_nvfp4_m4: pso_m4("tv_ink2v_moe_gate_up_dedup_nvfp4")?,
        moe_gate_up_dedup_q5_k: pso("tv_ink2v_moe_gate_up_dedup_q5_k")?,
        moe_down_stage1_nvfp4: pso("tv_ink2v_moe_down_stage1_nvfp4")?,
        moe_down_stage1_nvfp4_m4: pso_m4("tv_ink2v_moe_down_stage1_nvfp4")?,
        moe_down_stage1_q8_0: pso("tv_ink2v_moe_down_stage1_q8_0")?,
        moe_down_reduce_postconv_res: pso("tv_ink2v_moe_down_reduce_postconv_res")?,
        lmhead_q8_argmax1: pso("tv_ink2v_lmhead_q8_0_argmax1")?,
        lmhead_q8_argmax1_m4: pso_m4("tv_ink2v_lmhead_q8_0_argmax1")?,
        argmax_stage2: pso("tv_ink2v_argmax_stage2")?,
        commit_conv_ring: pso("tv_ink2v_commit_conv_ring")?,
    };
    if std::env::var("TV_INKLING2_STAGE_PROFILE").ok().as_deref() == Some("1") {
        let items: [(&str, &MtlPso); 10] = [
            ("gemm_q8_m4", &psos.gemm_q8_0_m4),
            ("wo_q8_m4", &psos.wo_q8_postconv_res_m4),
            ("gemm_f16", &psos.gemm_f16),
            ("loop_ctrl", &psos.loop_ctrl_apply_f16),
            ("gqa_rel", &psos.gqa_rel_sink_gate),
            ("router", &psos.router_topk_dedup_plan),
            ("gu_fp4_m4", &psos.moe_gate_up_dedup_nvfp4_m4),
            ("gu_q5_k", &psos.moe_gate_up_dedup_q5_k),
            ("dn_fp4_m4", &psos.moe_down_stage1_nvfp4_m4),
            ("lmhead_m4", &psos.lmhead_q8_argmax1_m4),
        ];
        let mut msg = String::from("[ink2v-pso maxTPTG]");
        for (name, p) in items {
            let max_t = p.maxTotalThreadsPerThreadgroup();
            msg.push_str(&format!(" {name}={max_t}"));
        }
        eprintln!("{msg}");
    }

    let m = MAX_INK2_VERIFY_BATCH;
    let q_dim = cfg.n_head * cfg.head_dim;
    let kv_dim = cfg.n_head_kv * cfg.head_dim;
    let max_u = m * cfg.n_expert_used;
    let lm_v_groups = cfg.vocab_size_unpadded.div_ceil(4);
    let scratch = Ink2VerifyScratch {
        token_ids: alloc_bytes(device, m * 4)?,
        cur: alloc_f32(device, m * cfg.n_embd)?,
        inp_sa: alloc_f32(device, m * cfg.n_embd)?,
        ffn_inp: alloc_f32(device, m * cfg.n_embd)?,
        prelude: alloc_f32(device, m * cfg.n_embd)?,
        bank_out: alloc_f32(device, m * cfg.n_embd)?,
        blocks_norm: alloc_f32(device, m * MAX_INK2_RES_BLOCKS * cfg.n_embd)?,
        prelude_blocks: alloc_f32(device, m * MAX_INK2_RES_BLOCKS * cfg.n_embd)?,
        bank_norm: alloc_f32(device, m * MAX_INK2_RES_BLOCKS * cfg.n_embd)?,
        attn_in: alloc_f32(device, m * 3 * cfg.n_embd)?,
        attn_normed: alloc_f32(device, m * 3 * cfg.n_embd)?,
        loop_msgs: alloc_f32(device, m * 4 * cfg.n_embd)?,
        ctrl_pair: alloc_f32(device, m * 3 * 2 * cfg.n_embd)?,
        ctrl_h: alloc_f32(device, m * 3 * cfg.loop_gate_rank)?,
        q_buf: alloc_f32(device, m * q_dim)?,
        k_raw: alloc_f32(device, m * kv_dim)?,
        v_raw: alloc_f32(device, m * kv_dim)?,
        k_dyn: alloc_f32(device, m * cfg.shortconv_l_cache * cfg.n_head_kv)?,
        v_dyn: alloc_f32(device, m * cfg.shortconv_l_cache * cfg.n_head_kv)?,
        r_buf: alloc_f32(device, m * cfg.n_head * cfg.d_rel)?,
        sinks: alloc_f32(device, m * cfg.n_head)?,
        gate_logits: alloc_f32(device, m * q_dim)?,
        attn_out: alloc_f32(device, m * q_dim)?,
        ffn_in: alloc_f32(device, m * cfg.n_embd)?,
        ffn_normed: alloc_f32(device, m * cfg.n_embd)?,
        router_logits: alloc_f32(device, m * cfg.n_expert)?,
        unique_count: alloc_bytes(device, 4)?,
        unique_exp_id: alloc_bytes(device, max_u * 4)?,
        unique_mask: alloc_bytes(device, max_u * 4)?,
        unique_slot: alloc_bytes(device, max_u * 8 * 4)?,
        unique_weight: alloc_f32(device, max_u * 8)?,
        moe_hidden: alloc_f32(device, max_u * cfg.n_ff_exp)?,
        moe_down_parts: alloc_f32(device, max_u * cfg.n_embd)?,
        partial_vals: alloc_f32(device, m * lm_v_groups)?,
        partial_idx: alloc_bytes(device, m * lm_v_groups * 4)?,
        out_tokens: alloc_bytes(device, m * 4)?,
        taps_out: alloc_f32(device, m * 4 * cfg.n_embd)?,
        lm_v_groups,
    };
    Ok((psos, scratch))
}
