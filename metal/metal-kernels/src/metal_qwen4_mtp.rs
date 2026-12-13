//! GPU-resident Qwen4 MTP (nextn) speculative drafting (including chained K=2/K=3),
//! generalized M<=8 batched Q8_0 parallel verification with GPU expert-deduplicated MoE,
//! and GPU state snapshot/rollback for `MetalResidentQwen4Session`.

use crate::metal_qwen4_resident::{
    Qwen4AttnUpload, Qwen4ExpertTensorSpec, Qwen4HcUpload, Qwen4LayerUpload, Qwen4QuantMatrixSpec,
    Qwen4ResidentConfig,
};

/// Maximum token batch size supported by `step_verify_m_tokens_argmax` (`2..=MAX_VERIFY_M`).
pub const MAX_VERIFY_M: usize = 8;

/// Weight upload for the Qwen4 next-token prediction (MTP / `nextn`) head layer.
#[derive(Clone, Debug)]
pub struct Qwen4MtpUpload {
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    pub eh_proj: Qwen4QuantMatrixSpec,
    pub layer: Qwen4LayerUpload,
    pub hc_head: Qwen4HcUpload,
}

fn validate_mtp_matrix(
    name: &str,
    spec: &Qwen4QuantMatrixSpec,
    expected_rows: usize,
    expected_cols: usize,
) -> Result<(), String> {
    if spec.rows != expected_rows || spec.cols != expected_cols {
        return Err(format!(
            "{name} shape mismatch: got [{}, {}], expected [{expected_rows}, {expected_cols}]",
            spec.rows, spec.cols
        ));
    }
    let expected_bytes = spec
        .kind
        .expected_matrix_bytes(spec.rows, spec.cols)
        .ok_or_else(|| {
            format!(
                "{name} cols ({}) not divisible by {:?} block size ({})",
                spec.cols,
                spec.kind,
                spec.kind.block_elems()
            )
        })?;
    if spec.raw_bytes.len() != expected_bytes {
        return Err(format!(
            "{name} raw_bytes len mismatch: got {}, expected {expected_bytes}",
            spec.raw_bytes.len()
        ));
    }
    Ok(())
}

fn validate_mtp_expert_slab(
    name: &str,
    spec: &Qwen4ExpertTensorSpec,
    expected_experts: usize,
    expected_rows: usize,
    expected_cols: usize,
) -> Result<(), String> {
    if spec.num_experts != expected_experts
        || spec.rows != expected_rows
        || spec.cols != expected_cols
    {
        return Err(format!(
            "{name} shape mismatch: got [{}, {}, {}], expected [{expected_experts}, {expected_rows}, {expected_cols}]",
            spec.num_experts, spec.rows, spec.cols
        ));
    }
    let expected_bytes = spec
        .kind
        .expected_expert_bytes(spec.num_experts, spec.rows, spec.cols)
        .ok_or_else(|| {
            format!(
                "{name} cols ({}) not divisible by {:?} block size ({})",
                spec.cols,
                spec.kind,
                spec.kind.block_elems()
            )
        })?;
    if spec.raw_bytes.len() != expected_bytes {
        return Err(format!(
            "{name} raw_bytes len mismatch: got {}, expected {expected_bytes}",
            spec.raw_bytes.len()
        ));
    }
    Ok(())
}

fn validate_mtp_hc(
    name: &str,
    hc: &Qwen4HcUpload,
    hc_dim: usize,
    hc_low_rank: usize,
    inject_rows: usize,
) -> Result<(), String> {
    if hc.norm.len() != hc_dim {
        return Err(format!(
            "{name}.norm len mismatch: got {}, expected {hc_dim}",
            hc.norm.len()
        ));
    }
    validate_mtp_matrix(
        &format!("{name}.down_inject"),
        &hc.down_inject,
        hc_low_rank + inject_rows,
        hc_dim,
    )?;
    validate_mtp_matrix(&format!("{name}.up"), &hc.up, hc_dim, hc_low_rank)?;
    Ok(())
}

/// Validates a `Qwen4MtpUpload` against the base model's `Qwen4ResidentConfig`.
pub fn validate_mtp_upload(upload: &Qwen4MtpUpload, c: &Qwen4ResidentConfig) -> Result<(), String> {
    let hc_dim = c.hc_count * c.hidden_size;
    if upload.enorm.len() != c.hidden_size {
        return Err(format!(
            "mtp.enorm len mismatch: got {}, expected {}",
            upload.enorm.len(),
            c.hidden_size
        ));
    }
    if upload.hnorm.len() != hc_dim {
        return Err(format!(
            "mtp.hnorm len mismatch: got {}, expected {hc_dim}",
            upload.hnorm.len()
        ));
    }
    validate_mtp_matrix(
        "mtp.eh_proj",
        &upload.eh_proj,
        c.hidden_size,
        2 * c.hidden_size,
    )?;
    if upload.layer.ple.is_some() {
        return Err("mtp.layer must not have PLE weights".to_string());
    }
    validate_mtp_hc(
        "mtp.layer.hc_attn",
        &upload.layer.hc_attn,
        hc_dim,
        c.hc_low_rank,
        c.hc_count,
    )?;
    validate_mtp_hc(
        "mtp.layer.hc_ffn",
        &upload.layer.hc_ffn,
        hc_dim,
        c.hc_low_rank,
        c.hc_count,
    )?;
    validate_mtp_hc("mtp.hc_head", &upload.hc_head, hc_dim, c.hc_low_rank, 0)?;

    let Qwen4AttnUpload::FullAttn(fa) = &upload.layer.attn else {
        return Err("mtp.layer.attn must be FullAttn".to_string());
    };
    let q_total = c.full_attn_heads * c.full_attn_head_dim;
    let kv_total = c.full_attn_kv_heads * c.full_attn_head_dim;
    let wq_rows = if fa.wq.rows == 2 * q_total {
        2 * q_total
    } else {
        q_total
    };
    validate_mtp_matrix("mtp.full_attn.wq", &fa.wq, wq_rows, c.hidden_size)?;
    validate_mtp_matrix("mtp.full_attn.wk", &fa.wk, kv_total, c.hidden_size)?;
    validate_mtp_matrix("mtp.full_attn.wv", &fa.wv, kv_total, c.hidden_size)?;
    validate_mtp_matrix("mtp.full_attn.wo", &fa.wo, c.hidden_size, q_total)?;
    if fa.q_norm.len() != c.full_attn_head_dim || fa.k_norm.len() != c.full_attn_head_dim {
        return Err(format!(
            "mtp.full_attn q_norm/k_norm len must match full_attn_head_dim ({})",
            c.full_attn_head_dim
        ));
    }

    let moe = &upload.layer.moe;
    if moe.router_w.len() != c.num_experts * c.hidden_size {
        return Err(format!(
            "mtp.moe.router_w len mismatch: got {}, expected {}",
            moe.router_w.len(),
            c.num_experts * c.hidden_size
        ));
    }
    if moe.shexp_gate_inp.len() != c.hidden_size {
        return Err(format!(
            "mtp.moe.shexp_gate_inp len mismatch: got {}, expected {}",
            moe.shexp_gate_inp.len(),
            c.hidden_size
        ));
    }
    validate_mtp_expert_slab(
        "mtp.moe.gate_exps",
        &moe.gate_exps,
        c.num_experts,
        c.expert_ffn_dim,
        c.hidden_size,
    )?;
    validate_mtp_expert_slab(
        "mtp.moe.up_exps",
        &moe.up_exps,
        c.num_experts,
        c.expert_ffn_dim,
        c.hidden_size,
    )?;
    validate_mtp_expert_slab(
        "mtp.moe.down_exps",
        &moe.down_exps,
        c.num_experts,
        c.hidden_size,
        c.expert_ffn_dim,
    )?;
    validate_mtp_matrix(
        "mtp.moe.shexp_gate",
        &moe.shexp_gate,
        c.shared_ffn_dim,
        c.hidden_size,
    )?;
    validate_mtp_matrix(
        "mtp.moe.shexp_up",
        &moe.shexp_up,
        c.shared_ffn_dim,
        c.hidden_size,
    )?;
    validate_mtp_matrix(
        "mtp.moe.shexp_down",
        &moe.shexp_down,
        c.hidden_size,
        c.shared_ffn_dim,
    )?;
    Ok(())
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
pub(crate) mod metal_imp {
    use core::ffi::c_void;

    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, ProtocolObject};
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLComputePipelineState, MTLDevice,
    };

    use crate::metal_gpu_exec::imp::{
        MtlSize, check_command_buffer_status, compile_library, pipeline_from_library,
        read_shared_u32_scalar,
    };
    use crate::metal_qwen4_2tok_msl::MSL_QWEN4_2TOK_KERNELS;
    use crate::metal_qwen4_dedup_msl::MSL_QWEN4_DEDUP_KERNELS;
    use crate::metal_qwen4_mtp_msl::MSL_QWEN4_MTP_KERNELS;
    use crate::metal_qwen4_q4_msl::MSL_QWEN4_Q4_KERNELS;
    #[allow(unused_imports)]
    use crate::metal_qwen4_resident::imp::{
        GpuAttnLayer, GpuDeltaNetLayer, GpuFullAttnLayer, GpuHcWeights, GpuLayer, GpuMoeLayer,
        GpuPleLayer, GpuQuantMatrix, MtlBuf, MtlPso, alloc_zeroed_buf, encode_dispatch,
        memory_barrier, mtl_sz, upload_expert_slab, upload_f32_vec, upload_hc, upload_matrix,
        write_shared_f32, write_shared_f32_at, zero_shared_buffer, zero_shared_f32_at,
    };
    use crate::metal_qwen4_resident::{
        MetalResidentQwen4Session, Qwen4AttnUpload, Qwen4QuantKind, Qwen4QuantMatrixSpec,
        Qwen4ResidentConfig,
    };
    #[allow(unused_imports)]
    use crate::metal_qwen4_resident_types::gpu_params::{
        Q4aBatchLoadParams, Q4aDeltaNetParams, Q4aGqaParams, Q4aHcParams, Q4aHcScaleParams,
        Q4aPleConvParams, Q4aRouterParams, Q4aVecParams, Q4rGemvHcParams, Q4rGemvParams,
        Q4rHcDownSiluParams, Q4rHcUpMixParams, Q4rMoeDownParams, Q4rMoeGateUpParams,
        Q4rShexpDownHcParams,
    };

    use super::{MAX_VERIFY_M, Qwen4MtpUpload, validate_mtp_matrix, validate_mtp_upload};

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4mDedupParams {
        m_tokens: u32,
        top_k: u32,
        max_unique: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4mMoeGateUpDedupParams {
        in_dim: u32,
        ffn_dim: u32,
        blocks_per_row: u32,
        top_k: u32,
        m_tokens: u32,
        max_unique: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4mMoeDownDedupParams {
        in_dim: u32,
        out_dim: u32,
        blocks_per_row: u32,
        top_k: u32,
        m_tokens: u32,
        max_unique: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4mGemmMParams {
        in_dim: u32,
        out_dim: u32,
        blocks_per_row: u32,
        m_tokens: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4mHcDownSiluMParams {
        in_dim: u32,
        n_lo: u32,
        n_inj: u32,
        blocks_per_row: u32,
        inv_hc: f32,
        m_tokens: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4mHcUpMixMParams {
        in_dim: u32,
        hidden_size: u32,
        hc_count: u32,
        blocks_per_row: u32,
        inv_hc: f32,
        m_tokens: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4mGemmMHcParams {
        in_dim: u32,
        out_dim: u32,
        blocks_per_row: u32,
        hc_count: u32,
        m_tokens: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4mShexpDownMHcParams {
        in_dim: u32,
        out_dim: u32,
        blocks_per_row: u32,
        hc_count: u32,
        top_k: u32,
        m_tokens: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4mHcNormMParams {
        hidden_size: u32,
        hc_count: u32,
        eps: f32,
        m_tokens: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4mNextnNormParams {
        hidden_size: u32,
        hc_count: u32,
        eps: f32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4mCondLookupParams {
        hidden_size: u32,
        vocab_size: u32,
        draft_tok: u32,
        blocks_per_row: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4mCondNextnNormParams {
        hidden_size: u32,
        hc_count: u32,
        eps: f32,
        draft_tok: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4mCopyParams {
        count: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4mConvMTokParams {
        channels: u32,
        kernel_size: u32,
        hist_steps: u32,
        step_idx0: u32,
        do_snap: u32,
        m_tokens: u32,
        qkv_z_stride_elems: u32,
        _pad0: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4mDeltaNetMTokParams {
        num_k_heads: u32,
        num_v_heads: u32,
        k_dim: u32,
        v_dim: u32,
        conv_channels: u32,
        eps: f32,
        do_snap: u32,
        m_tokens: u32,
        qkv_z_stride_elems: u32,
        ba_stride_elems: u32,
        out_stride_elems: u32,
        _pad0: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct Q4mGqaMTokParams {
        pub(crate) num_q_heads: u32,
        pub(crate) num_kv_heads: u32,
        pub(crate) head_dim: u32,
        pub(crate) rotary_dim: u32,
        pub(crate) pos0: u32,
        pub(crate) max_seq_len: u32,
        pub(crate) fused_q_gate: u32,
        pub(crate) eps: f32,
        pub(crate) rope_theta: f32,
        pub(crate) q_full_stride_elems: u32,
        pub(crate) kv_stride_elems: u32,
        pub(crate) q_stride_elems: u32,
        pub(crate) m_tokens: u32,
        pub(crate) _pad0: u32,
        pub(crate) _pad1: u32,
        pub(crate) _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4mTailLookupParams {
        hidden_size: u32,
        hc_count: u32,
        vocab_size: u32,
        blocks_per_row: u32,
        m_tokens: u32,
        draft0: u32,
        draft1: u32,
        draft2: u32,
        eps: f32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    pub(crate) struct MtpPipelines {
        nextn_enorm_hnorm_concat: MtlPso,
        cond_lookup_embd_q5_k: MtlPso,
        cond_lookup_embd_q8_0: MtlPso,
        cond_lookup_embd_f32: MtlPso,
        cond_nextn_enorm_hnorm_concat: MtlPso,
        select_tail_lookup_q5_k: MtlPso,
        select_tail_lookup_q8_0: MtlPso,
        select_tail_lookup_f32: MtlPso,
        copy_f32: MtlPso,
        hc_grouped_rms_norm_m: MtlPso,
        gemm_m_q8_0: MtlPso,
        gemm_m_q4_0: MtlPso,
        hc_down_silu_m_q8_0: MtlPso,
        hc_down_silu_m_q4_0: MtlPso,
        hc_up_mix_m_q8_0: MtlPso,
        hc_up_mix_m_q4_0: MtlPso,
        gemm_m_q8_0_hc_combine: MtlPso,
        gemm_m_q4_0_hc_combine: MtlPso,
        shexp_gate_up_m_q8_0: MtlPso,
        shexp_gate_up_m_q4_0: MtlPso,
        shexp_down_ffn_combine_m_q8_0: MtlPso,
        shexp_down_ffn_combine_m_q4_0: MtlPso,
        deltanet_step_snap: MtlPso,
        conv1d_silu_mtok_snap: MtlPso,
        deltanet_fused_mtok_snap: MtlPso,
        gqa_qknorm_rope_kv_mtok: MtlPso,
        gqa_decode_attn_mtok: MtlPso,
        gqa_splitkv_stage1: MtlPso,
        gqa_splitkv_reduce: MtlPso,
        dedup_experts: MtlPso,
        moe_gate_up_dedup_f32: MtlPso,
        moe_gate_up_dedup_q4_k: MtlPso,
        moe_gate_up_dedup_q5_k: MtlPso,
        moe_gate_up_dedup_q6_k: MtlPso,
        moe_gate_up_dedup_iq4_xs: MtlPso,
        moe_down_dedup_f32: MtlPso,
        moe_down_dedup_q4_k: MtlPso,
        moe_down_dedup_q5_k: MtlPso,
        moe_down_dedup_q6_k: MtlPso,
        moe_down_dedup_iq4_xs: MtlPso,
    }

    impl MtpPipelines {
        fn compile(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self, String> {
            let lib = compile_library(device, MSL_QWEN4_MTP_KERNELS)
                .map_err(|e| format!("compile Qwen4 MTP MSL: {e}"))?;
            let dedup_lib = compile_library(device, MSL_QWEN4_DEDUP_KERNELS)
                .map_err(|e| format!("compile Qwen4 Dedup MoE MSL: {e}"))?;
            let q4_lib = compile_library(device, MSL_QWEN4_Q4_KERNELS)
                .map_err(|e| format!("compile Qwen4 Q4_0 MSL: {e}"))?;
            let tok2_lib = compile_library(device, MSL_QWEN4_2TOK_KERNELS)
                .map_err(|e| format!("compile Qwen4 2-tok MSL: {e}"))?;
            let p = |name: &str| {
                pipeline_from_library(device, &lib, name)
                    .map_err(|e| format!("compile PSO {name}: {e}"))
            };
            let dp = |name: &str| {
                pipeline_from_library(device, &dedup_lib, name)
                    .map_err(|e| format!("compile PSO {name}: {e}"))
            };
            let qp = |name: &str| {
                pipeline_from_library(device, &q4_lib, name)
                    .map_err(|e| format!("compile PSO {name}: {e}"))
            };
            let t2p = |name: &str| {
                pipeline_from_library(device, &tok2_lib, name)
                    .map_err(|e| format!("compile PSO {name}: {e}"))
            };
            Ok(Self {
                nextn_enorm_hnorm_concat: p("tv_q4m_nextn_enorm_hnorm_concat")?,
                cond_lookup_embd_q5_k: p("tv_q4m_cond_lookup_embd_q5_k")?,
                cond_lookup_embd_q8_0: p("tv_q4m_cond_lookup_embd_q8_0")?,
                cond_lookup_embd_f32: p("tv_q4m_cond_lookup_embd_f32")?,
                cond_nextn_enorm_hnorm_concat: p("tv_q4m_cond_nextn_enorm_hnorm_concat")?,
                select_tail_lookup_q5_k: t2p("tv_q4m_select_verified_tail_and_lookup_embd_q5_k")?,
                select_tail_lookup_q8_0: t2p("tv_q4m_select_verified_tail_and_lookup_embd_q8_0")?,
                select_tail_lookup_f32: t2p("tv_q4m_select_verified_tail_and_lookup_embd_f32")?,
                copy_f32: p("tv_q4m_copy_f32")?,
                hc_grouped_rms_norm_m: p("tv_q4r_hc_grouped_rms_norm_m")?,
                gemm_m_q8_0: p("tv_q4r_gemm_m_q8_0")?,
                gemm_m_q4_0: qp("tv_q4r_gemm_m_q4_0")?,
                hc_down_silu_m_q8_0: p("tv_q4r_hc_down_inject_silu_m_q8_0")?,
                hc_down_silu_m_q4_0: qp("tv_q4r_hc_down_inject_silu_m_q4_0")?,
                hc_up_mix_m_q8_0: p("tv_q4r_hc_up_mix_reduce_m_q8_0")?,
                hc_up_mix_m_q4_0: qp("tv_q4r_hc_up_mix_reduce_m_q4_0")?,
                gemm_m_q8_0_hc_combine: p("tv_q4r_gemm_m_q8_0_hc_combine")?,
                gemm_m_q4_0_hc_combine: qp("tv_q4r_gemm_m_q4_0_hc_combine")?,
                shexp_gate_up_m_q8_0: p("tv_q4r_shexp_gate_up_swiglu_m_q8_0")?,
                shexp_gate_up_m_q4_0: qp("tv_q4r_shexp_gate_up_swiglu_m_q4_0")?,
                shexp_down_ffn_combine_m_q8_0: p("tv_q4r_shexp_down_ffn_combine_m_q8_0")?,
                shexp_down_ffn_combine_m_q4_0: qp("tv_q4r_shexp_down_ffn_combine_m_q4_0")?,
                deltanet_step_snap: p("tv_q4m_deltanet_fused_step_norm_gate_snap")?,
                conv1d_silu_mtok_snap: t2p("tv_q4m_conv1d_silu_mtok_snap")?,
                deltanet_fused_mtok_snap: t2p("tv_q4m_deltanet_fused_mtok_snap")?,
                gqa_qknorm_rope_kv_mtok: t2p("tv_q4m_gqa_qknorm_rope_kv_mtok")?,
                gqa_decode_attn_mtok: t2p("tv_q4m_gqa_decode_attn_mtok")?,
                gqa_splitkv_stage1: t2p("tv_q4m_gqa_splitkv_stage1")?,
                gqa_splitkv_reduce: t2p("tv_q4m_gqa_splitkv_reduce")?,
                dedup_experts: dp("tv_q4m_dedup_experts")?,
                moe_gate_up_dedup_f32: dp("tv_q4m_moe_gate_up_dedup_f32")?,
                moe_gate_up_dedup_q4_k: dp("tv_q4m_moe_gate_up_dedup_q4_k")?,
                moe_gate_up_dedup_q5_k: dp("tv_q4m_moe_gate_up_dedup_q5_k")?,
                moe_gate_up_dedup_q6_k: dp("tv_q4m_moe_gate_up_dedup_q6_k")?,
                moe_gate_up_dedup_iq4_xs: dp("tv_q4m_moe_gate_up_dedup_iq4_xs")?,
                moe_down_dedup_f32: dp("tv_q4m_moe_down_dedup_f32")?,
                moe_down_dedup_q4_k: dp("tv_q4m_moe_down_dedup_q4_k")?,
                moe_down_dedup_q5_k: dp("tv_q4m_moe_down_dedup_q5_k")?,
                moe_down_dedup_q6_k: dp("tv_q4m_moe_down_dedup_q6_k")?,
                moe_down_dedup_iq4_xs: dp("tv_q4m_moe_down_dedup_iq4_xs")?,
            })
        }

        fn moe_gate_up_dedup(&self, kind: Qwen4QuantKind) -> Option<&MtlPso> {
            match kind {
                Qwen4QuantKind::F32 => Some(&self.moe_gate_up_dedup_f32),
                Qwen4QuantKind::Q4K => Some(&self.moe_gate_up_dedup_q4_k),
                Qwen4QuantKind::Q5K => Some(&self.moe_gate_up_dedup_q5_k),
                Qwen4QuantKind::Q6K => Some(&self.moe_gate_up_dedup_q6_k),
                Qwen4QuantKind::Iq4Xs => Some(&self.moe_gate_up_dedup_iq4_xs),
                _ => None,
            }
        }

        fn moe_down_dedup(&self, kind: Qwen4QuantKind) -> Option<&MtlPso> {
            match kind {
                Qwen4QuantKind::F32 => Some(&self.moe_down_dedup_f32),
                Qwen4QuantKind::Q4K => Some(&self.moe_down_dedup_q4_k),
                Qwen4QuantKind::Q5K => Some(&self.moe_down_dedup_q5_k),
                Qwen4QuantKind::Q6K => Some(&self.moe_down_dedup_q6_k),
                Qwen4QuantKind::Iq4Xs => Some(&self.moe_down_dedup_iq4_xs),
                _ => None,
            }
        }
    }

    struct GpuMtpHead {
        enorm: MtlBuf,
        hnorm: MtlBuf,
        eh_proj: GpuQuantMatrix,
        hc_attn: GpuHcWeights,
        full_attn: GpuFullAttnLayer,
        hc_ffn: GpuHcWeights,
        moe: GpuMoeLayer,
        hc_head: GpuHcWeights,
        mtp_tok_embd: MtlBuf,
        eh_in: MtlBuf,
        mtp_res_hc: MtlBuf,
    }

    struct VerifyMScratch {
        token_embd: MtlBuf,
        ple_emb: MtlBuf,
        res_hc: MtlBuf,
        hc_xn: MtlBuf,
        hc_lo_inject: MtlBuf,
        hc_lo_silu: MtlBuf,
        hc_inject: MtlBuf,
        hc_gate: MtlBuf,
        cur: MtlBuf,
        block_out: MtlBuf,
        dn_qkv_z: MtlBuf,
        dn_qkv_conv: MtlBuf,
        dn_ba: MtlBuf,
        dn_out: MtlBuf,
        gqa_q_full: MtlBuf,
        gqa_q_rot: MtlBuf,
        gqa_q_gate: MtlBuf,
        gqa_k_cur: MtlBuf,
        gqa_v_cur: MtlBuf,
        gqa_ctx: MtlBuf,
        gqa_split_m: MtlBuf,
        gqa_split_l: MtlBuf,
        gqa_split_o: MtlBuf,
        moe_router_logits: MtlBuf,
        moe_top_ids: MtlBuf,
        moe_top_weights: MtlBuf,
        moe_hidden: MtlBuf,
        moe_up_tmp: MtlBuf,
        moe_uniq_eids: MtlBuf,
        moe_uniq_mask: MtlBuf,
        moe_uniq_slot: MtlBuf,
        moe_uniq_weight: MtlBuf,
        moe_uniq_count: MtlBuf,
        shexp_gate_out: MtlBuf,
        shexp_up_out: MtlBuf,
        shexp_hidden: MtlBuf,
        shexp_out: MtlBuf,
        logits: MtlBuf,
        argmax_s1_vals: MtlBuf,
        argmax_s1_idxs: MtlBuf,
        argmax_out: MtlBuf,
        mtp_draft_out: MtlBuf,
        snap_dn_states: Vec<Vec<MtlBuf>>,
        snap_dn_conv_hist: Vec<Vec<MtlBuf>>,
        snap_ple_hist: Vec<Vec<MtlBuf>>,
    }

    impl VerifyMScratch {
        fn allocate(
            device: &ProtocolObject<dyn MTLDevice>,
            c: &Qwen4ResidentConfig,
            ple_in_dim: usize,
        ) -> Result<Self, String> {
            let f32_sz = core::mem::size_of::<f32>();
            let u32_sz = core::mem::size_of::<u32>();
            let m = MAX_VERIFY_M;
            let hc_dim = c.hc_count * c.hidden_size;
            let k_total = c.deltanet_num_k_heads * c.deltanet_k_dim;
            let v_total = c.deltanet_num_v_heads * c.deltanet_v_dim;
            let conv_ch = 2 * k_total + v_total;
            let q_total = c.full_attn_heads * c.full_attn_head_dim;
            let kv_total = c.full_attn_kv_heads * c.full_attn_head_dim;
            let max_u = (m * c.expert_top_k).max(1);

            Ok(Self {
                token_embd: alloc_zeroed_buf(device, m * c.hidden_size * f32_sz)?,
                ple_emb: alloc_zeroed_buf(device, m * ple_in_dim.max(1) * f32_sz)?,
                res_hc: alloc_zeroed_buf(device, m * hc_dim * f32_sz)?,
                hc_xn: alloc_zeroed_buf(device, m * hc_dim * f32_sz)?,
                hc_lo_inject: alloc_zeroed_buf(device, m * (c.hc_low_rank + c.hc_count) * f32_sz)?,
                hc_lo_silu: alloc_zeroed_buf(device, m * c.hc_low_rank * f32_sz)?,
                hc_inject: alloc_zeroed_buf(device, m * c.hc_count * f32_sz)?,
                hc_gate: alloc_zeroed_buf(device, m * hc_dim * f32_sz)?,
                cur: alloc_zeroed_buf(device, m * c.hidden_size * f32_sz)?,
                block_out: alloc_zeroed_buf(device, m * c.hidden_size * f32_sz)?,
                dn_qkv_z: alloc_zeroed_buf(device, m * (conv_ch + v_total).max(1) * f32_sz)?,
                dn_qkv_conv: alloc_zeroed_buf(device, 4 * conv_ch.max(1) * f32_sz)?,
                dn_ba: alloc_zeroed_buf(device, m * (2 * c.deltanet_num_v_heads).max(1) * f32_sz)?,
                dn_out: alloc_zeroed_buf(device, m * v_total.max(1) * f32_sz)?,
                gqa_q_full: alloc_zeroed_buf(device, m * (2 * q_total).max(1) * f32_sz)?,
                gqa_q_rot: alloc_zeroed_buf(device, 4 * q_total.max(1) * f32_sz)?,
                gqa_q_gate: alloc_zeroed_buf(device, 4 * q_total.max(1) * f32_sz)?,
                gqa_k_cur: alloc_zeroed_buf(device, m * kv_total.max(1) * f32_sz)?,
                gqa_v_cur: alloc_zeroed_buf(device, m * kv_total.max(1) * f32_sz)?,
                gqa_ctx: alloc_zeroed_buf(device, m * q_total.max(1) * f32_sz)?,
                gqa_split_m: alloc_zeroed_buf(device, 4 * c.full_attn_heads.max(1) * 16 * f32_sz)?,
                gqa_split_l: alloc_zeroed_buf(device, 4 * c.full_attn_heads.max(1) * 16 * f32_sz)?,
                gqa_split_o: alloc_zeroed_buf(device, 4 * q_total.max(1) * 16 * f32_sz)?,
                moe_router_logits: alloc_zeroed_buf(device, m * c.num_experts.max(1) * f32_sz)?,
                moe_top_ids: alloc_zeroed_buf(device, m * c.expert_top_k * u32_sz)?,
                moe_top_weights: alloc_zeroed_buf(device, m * (c.expert_top_k + 1) * f32_sz)?,
                moe_hidden: alloc_zeroed_buf(
                    device,
                    m * c.expert_top_k * c.expert_ffn_dim * f32_sz,
                )?,
                moe_up_tmp: alloc_zeroed_buf(
                    device,
                    m * c.expert_top_k * c.expert_ffn_dim * f32_sz,
                )?,
                moe_uniq_eids: alloc_zeroed_buf(device, max_u * u32_sz)?,
                moe_uniq_mask: alloc_zeroed_buf(device, max_u * u32_sz)?,
                moe_uniq_slot: alloc_zeroed_buf(device, max_u * 8)?,
                moe_uniq_weight: alloc_zeroed_buf(device, max_u * 8 * f32_sz)?,
                moe_uniq_count: alloc_zeroed_buf(device, u32_sz)?,
                shexp_gate_out: alloc_zeroed_buf(device, m * c.shared_ffn_dim * f32_sz)?,
                shexp_up_out: alloc_zeroed_buf(device, m * c.shared_ffn_dim * f32_sz)?,
                shexp_hidden: alloc_zeroed_buf(device, m * c.shared_ffn_dim * f32_sz)?,
                shexp_out: alloc_zeroed_buf(device, m * c.hidden_size * f32_sz)?,
                logits: alloc_zeroed_buf(device, m * c.vocab_size * f32_sz)?,
                argmax_s1_vals: alloc_zeroed_buf(device, m * 256 * f32_sz)?,
                argmax_s1_idxs: alloc_zeroed_buf(device, m * 256 * u32_sz)?,
                argmax_out: alloc_zeroed_buf(device, m * u32_sz)?,
                mtp_draft_out: alloc_zeroed_buf(device, m * u32_sz)?,
                snap_dn_states: Vec::new(),
                snap_dn_conv_hist: Vec::new(),
                snap_ple_hist: Vec::new(),
            })
        }

        fn ensure_snap_slots(
            &mut self,
            device: &ProtocolObject<dyn MTLDevice>,
            layers: &[GpuLayer],
            needed: usize,
        ) -> Result<(), String> {
            let target = needed.min(MAX_VERIFY_M - 1);
            while self.snap_dn_states.len() < target {
                let mut dn_s = Vec::new();
                let mut dn_c = Vec::new();
                let mut ple_c = Vec::new();
                for layer in layers {
                    if let Some(ple) = &layer.ple {
                        ple_c.push(alloc_zeroed_buf(device, ple.conv_hist_bytes)?);
                    }
                    if let GpuAttnLayer::DeltaNet(dn) = &layer.attn {
                        dn_s.push(alloc_zeroed_buf(device, dn.state_bytes)?);
                        dn_c.push(alloc_zeroed_buf(device, dn.conv_hist_bytes)?);
                    }
                }
                self.snap_dn_states.push(dn_s);
                self.snap_dn_conv_hist.push(dn_c);
                self.snap_ple_hist.push(ple_c);
            }
            Ok(())
        }
    }

    /// GPU-resident state for Qwen4 MTP (nextn) drafting and generalized M<=8 batched
    /// speculative verification / prompt prefill.
    pub(crate) struct MtpResidentGpuState {
        psos: MtpPipelines,
        head: Option<GpuMtpHead>,
        token_embd: Option<GpuQuantMatrix>,
        vm: Option<VerifyMScratch>,
    }

    impl MtpResidentGpuState {
        pub(crate) fn new_lazy(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self, String> {
            let psos = MtpPipelines::compile(device)?;
            Ok(Self {
                psos,
                head: None,
                token_embd: None,
                vm: None,
            })
        }

        pub(crate) fn ensure_verify_m(
            &mut self,
            device: &ProtocolObject<dyn MTLDevice>,
            config: &Qwen4ResidentConfig,
            ple_in_dim: usize,
            layers: &[GpuLayer],
            needed_snap_slots: usize,
        ) -> Result<(), String> {
            if self.vm.is_none() {
                self.vm = Some(VerifyMScratch::allocate(device, config, ple_in_dim)?);
            }
            if let Some(vm) = &mut self.vm {
                vm.ensure_snap_slots(device, layers, needed_snap_slots)?;
            }
            Ok(())
        }

        pub(crate) fn reset_kv_cache(&self) {
            if let Some(head) = &self.head {
                zero_shared_buffer(&head.full_attn.k_cache, head.full_attn.kv_cache_bytes);
                zero_shared_buffer(&head.full_attn.v_cache, head.full_attn.kv_cache_bytes);
            }
        }
    }

    pub(crate) fn encode_dispatch_offsets(
        encoder: &AnyObject,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        buffers: &[(&ProtocolObject<dyn MTLBuffer>, usize)],
        bytes_arg: Option<(*const c_void, usize, usize)>,
        grid: MtlSize,
        tg: MtlSize,
    ) {
        // SAFETY: `encoder` is an active `MTLComputeCommandEncoder`, `pso` and all buffers
        // are valid Metal objects kept alive until `cmd_buf.waitUntilCompleted()`.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: pso];
            for (idx, (buf, off)) in buffers.iter().enumerate() {
                let _: () = msg_send![encoder, setBuffer: *buf, offset: *off, atIndex: idx];
            }
            if let Some((ptr, len, idx)) = bytes_arg {
                let _: () = msg_send![encoder, setBytes: ptr, length: len, atIndex: idx];
            }
            let _: () = msg_send![encoder, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
        }
    }

    pub(crate) fn encode_copy_f32_offsets(
        encoder: &AnyObject,
        copy_pso: &ProtocolObject<dyn MTLComputePipelineState>,
        src: &ProtocolObject<dyn MTLBuffer>,
        src_off: usize,
        dst: &ProtocolObject<dyn MTLBuffer>,
        dst_off: usize,
        bytes: usize,
    ) {
        let count = bytes / core::mem::size_of::<f32>();
        if count == 0 {
            return;
        }
        let params = Q4mCopyParams {
            count: count as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let vec4_count = count.div_ceil(4);
        encode_dispatch_offsets(
            encoder,
            copy_pso,
            &[(src, src_off), (dst, dst_off)],
            Some((
                core::ptr::from_ref(&params).cast::<c_void>(),
                core::mem::size_of::<Q4mCopyParams>(),
                2,
            )),
            mtl_sz(vec4_count.div_ceil(256), 1),
            mtl_sz(256, 1),
        );
    }

    pub(crate) fn encode_copy_f32(
        encoder: &AnyObject,
        copy_pso: &ProtocolObject<dyn MTLComputePipelineState>,
        src: &ProtocolObject<dyn MTLBuffer>,
        dst: &ProtocolObject<dyn MTLBuffer>,
        bytes: usize,
    ) {
        encode_copy_f32_offsets(encoder, copy_pso, src, 0, dst, 0, bytes);
    }

    pub(crate) fn read_shared_u32_slice(
        buffer: &ProtocolObject<dyn MTLBuffer>,
        count: usize,
    ) -> Result<Vec<u32>, String> {
        let req_bytes = count.saturating_mul(core::mem::size_of::<u32>());
        if buffer.length() < req_bytes {
            return Err(format!(
                "Metal u32 output buffer shorter than {req_bytes} bytes"
            ));
        }
        let src_ptr = buffer.contents().as_ptr().cast::<u32>();
        // SAFETY: Command buffer has completed, buffer uses `StorageModeShared`,
        // `buffer.length() >= count * 4`, and `src_ptr` is page-aligned.
        let slice = unsafe { core::slice::from_raw_parts(src_ptr, count) };
        Ok(slice.to_vec())
    }

    pub(crate) type ConcurrentEncoderPair = (
        Retained<ProtocolObject<dyn MTLCommandBuffer>>,
        Retained<AnyObject>,
    );

    pub(crate) fn begin_concurrent_encoder(
        queue: &ProtocolObject<dyn MTLCommandQueue>,
    ) -> Result<ConcurrentEncoderPair, String> {
        let cmd_buf = queue
            .commandBuffer()
            .ok_or_else(|| "MTLCommandQueue::commandBuffer returned nil".to_string())?;
        // SAFETY: `cmd_buf` is a valid `MTLCommandBuffer`;
        // `computeCommandEncoderWithDispatchType:` with `MTLDispatchTypeConcurrent` (1)
        // returns an autoreleased `id<MTLComputeCommandEncoder>` or nil.
        let encoder: Option<Retained<AnyObject>> =
            unsafe { msg_send![&*cmd_buf, computeCommandEncoderWithDispatchType: 1usize] };
        let encoder = encoder.ok_or_else(|| {
            "MTLCommandBuffer::computeCommandEncoderWithDispatchType returned nil".to_string()
        })?;
        Ok((cmd_buf, encoder))
    }

    pub(crate) fn finish_and_wait(
        cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
        encoder: &AnyObject,
        label: &str,
    ) -> Result<(), String> {
        // SAFETY: Ends the active compute command encoder for this command buffer.
        unsafe {
            let _: () = msg_send![encoder, endEncoding];
        }
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(cmd_buf)
            .map_err(|e| format!("Metal {label} command buffer failed: {e}"))
    }

    impl MetalResidentQwen4Session {
        /// Uploads the Qwen4 MTP (`nextn`) head weights onto GPU unified memory.
        /// Verification scratch and snapshot buffers are allocated lazily on first
        /// batched verification or prefill call.
        pub fn attach_mtp(&mut self, upload: Qwen4MtpUpload) -> Result<(), String> {
            if self.kv_mode != crate::metal_qwen4_kv_sparse_wire::KvStorageMode::Fp16 {
                return Err("MTP speculative verify requires FP16 KV mode".to_string());
            }
            validate_mtp_upload(&upload, &self.config)?;
            if self.mtp.is_none() {
                self.mtp = Some(MtpResidentGpuState::new_lazy(&self.device)?);
            }

            let c = &self.config;
            let Qwen4AttnUpload::FullAttn(fa) = upload.layer.attn else {
                return Err("mtp.layer.attn must be FullAttn".to_string());
            };
            let q_total = c.full_attn_heads * c.full_attn_head_dim;
            let fused_q_gate = fa.wq.rows == 2 * q_total;
            let kv_cache_bytes = c.full_attn_kv_heads
                * c.max_seq_len
                * c.full_attn_head_dim
                * core::mem::size_of::<u16>();

            let full_attn = GpuFullAttnLayer {
                wq: upload_matrix(&self.device, fa.wq)?,
                wk: upload_matrix(&self.device, fa.wk)?,
                wv: upload_matrix(&self.device, fa.wv)?,
                wo: upload_matrix(&self.device, fa.wo)?,
                q_norm: upload_f32_vec(&self.device, fa.q_norm)?,
                k_norm: upload_f32_vec(&self.device, fa.k_norm)?,
                k_cache: alloc_zeroed_buf(&self.device, kv_cache_bytes)?,
                v_cache: alloc_zeroed_buf(&self.device, kv_cache_bytes)?,
                k_scales: None,
                v_scales: None,
                kv_cache_bytes,
                kv_scales_bytes: 0,
                fused_q_gate,
            };

            let moe = GpuMoeLayer {
                router_w: upload_f32_vec(&self.device, upload.layer.moe.router_w)?,
                shexp_gate_inp: upload_f32_vec(&self.device, upload.layer.moe.shexp_gate_inp)?,
                gate_exps: upload_expert_slab(&self.device, upload.layer.moe.gate_exps)?,
                up_exps: upload_expert_slab(&self.device, upload.layer.moe.up_exps)?,
                down_exps: upload_expert_slab(&self.device, upload.layer.moe.down_exps)?,
                shexp_gate: upload_matrix(&self.device, upload.layer.moe.shexp_gate)?,
                shexp_up: upload_matrix(&self.device, upload.layer.moe.shexp_up)?,
                shexp_down: upload_matrix(&self.device, upload.layer.moe.shexp_down)?,
            };

            let f32_sz = core::mem::size_of::<f32>();
            let hc_dim = c.hc_count * c.hidden_size;
            let head = GpuMtpHead {
                enorm: upload_f32_vec(&self.device, upload.enorm)?,
                hnorm: upload_f32_vec(&self.device, upload.hnorm)?,
                eh_proj: upload_matrix(&self.device, upload.eh_proj)?,
                hc_attn: upload_hc(&self.device, upload.layer.hc_attn)?,
                full_attn,
                hc_ffn: upload_hc(&self.device, upload.layer.hc_ffn)?,
                moe,
                hc_head: upload_hc(&self.device, upload.hc_head)?,
                mtp_tok_embd: alloc_zeroed_buf(&self.device, c.hidden_size * f32_sz)?,
                eh_in: alloc_zeroed_buf(&self.device, 2 * hc_dim * f32_sz)?,
                mtp_res_hc: alloc_zeroed_buf(&self.device, hc_dim * f32_sz)?,
            };

            if let Some(mtp) = &mut self.mtp {
                mtp.head = Some(head);
            }
            Ok(())
        }

        /// Uploads a GPU-resident `token_embd` table (`Q5K`, `Q8_0`, or `F32`) for single-CB
        /// fused `M=2` verify + conditional MTP next-token drafting.
        pub fn attach_token_embd(&mut self, embd: Qwen4QuantMatrixSpec) -> Result<(), String> {
            if !matches!(
                embd.kind,
                Qwen4QuantKind::Q5K | Qwen4QuantKind::Q8_0 | Qwen4QuantKind::F32
            ) {
                return Err(format!(
                    "attach_token_embd only supports Q5K, Q8_0, or F32, got {:?}",
                    embd.kind
                ));
            }
            validate_mtp_matrix(
                "token_embd",
                &embd,
                self.config.vocab_size,
                self.config.hidden_size,
            )?;
            if self.mtp.is_none() {
                self.mtp = Some(MtpResidentGpuState::new_lazy(&self.device)?);
            }
            let gpu_embd = upload_matrix(&self.device, embd)?;
            if let Some(mtp) = &mut self.mtp {
                mtp.token_embd = Some(gpu_embd);
            }
            Ok(())
        }

        /// Returns `true` when both the MTP head and GPU-resident `token_embd` are attached,
        /// enabling single-command-buffer `step_verify_2_and_draft_next_argmax`.
        pub fn has_fused_verify_draft(&self) -> bool {
            self.mtp
                .as_ref()
                .is_some_and(|m| m.head.is_some() && m.token_embd.is_some())
        }

        fn encode_mtp_body_and_head(
            &self,
            encoder: &AnyObject,
            mtp: &MtpResidentGpuState,
            head: &GpuMtpHead,
            pos: usize,
            prefill_only: bool,
        ) {
            self.encode_mtp_body_and_head_to(
                encoder,
                mtp,
                head,
                pos,
                prefill_only,
                &self.scratch.argmax_out,
                0,
            );
        }

        #[allow(clippy::too_many_arguments)]
        fn encode_mtp_body_and_head_to(
            &self,
            encoder: &AnyObject,
            mtp: &MtpResidentGpuState,
            head: &GpuMtpHead,
            pos: usize,
            prefill_only: bool,
            argmax_out_buf: &ProtocolObject<dyn MTLBuffer>,
            argmax_out_off: usize,
        ) {
            let c = &self.config;
            // b) Apply eh_proj (rows = hidden_size, cols = 2 * hidden_size) to all hc_count streams.
            let eh_blocks = head.eh_proj.cols / head.eh_proj.kind.block_elems();
            let f32_sz = core::mem::size_of::<f32>();
            if matches!(
                head.eh_proj.kind,
                Qwen4QuantKind::Q8_0 | Qwen4QuantKind::Q4_0
            ) && c.hc_count >= 1
                && c.hc_count <= 4
            {
                let eh_m_pso = if head.eh_proj.kind == Qwen4QuantKind::Q4_0 {
                    &mtp.psos.gemm_m_q4_0
                } else {
                    &mtp.psos.gemm_m_q8_0
                };
                let eh_m_params = Q4mGemmMParams {
                    in_dim: head.eh_proj.cols as u32,
                    out_dim: head.eh_proj.rows as u32,
                    blocks_per_row: eh_blocks as u32,
                    m_tokens: c.hc_count as u32,
                };
                encode_dispatch(
                    encoder,
                    eh_m_pso,
                    &[&head.eh_in, &head.eh_proj.buf, &head.mtp_res_hc],
                    Some((
                        core::ptr::from_ref(&eh_m_params).cast::<c_void>(),
                        core::mem::size_of::<Q4mGemmMParams>(),
                        3,
                    )),
                    mtl_sz(head.eh_proj.rows.div_ceil(4), 1),
                    mtl_sz(32, 2),
                );
            } else {
                let eh_params = Q4rGemvParams {
                    in_dim: head.eh_proj.cols as u32,
                    out_dim: head.eh_proj.rows as u32,
                    blocks_per_row: eh_blocks as u32,
                    _pad: 0,
                };
                let eh_tg_h = match head.eh_proj.kind {
                    Qwen4QuantKind::Q8_0 | Qwen4QuantKind::Q4_0 | Qwen4QuantKind::Q5K => 2,
                    _ => 4,
                };
                let eh_pso = if head.eh_proj.kind == Qwen4QuantKind::Q4_0 {
                    &self.psos.gemv_q4_0
                } else {
                    self.psos.gemv.get(head.eh_proj.kind)
                };
                for s in 0..c.hc_count {
                    let in_off = s * 2 * c.hidden_size * f32_sz;
                    let out_off = s * c.hidden_size * f32_sz;
                    encode_dispatch_offsets(
                        encoder,
                        eh_pso,
                        &[
                            (&head.eh_in, in_off),
                            (&head.eh_proj.buf, 0),
                            (&head.mtp_res_hc, out_off),
                        ],
                        Some((
                            core::ptr::from_ref(&eh_params).cast::<c_void>(),
                            core::mem::size_of::<Q4rGemvParams>(),
                            3,
                        )),
                        mtl_sz(head.eh_proj.rows.div_ceil(4), 1),
                        mtl_sz(32, eh_tg_h),
                    );
                }
            }
            memory_barrier(encoder);

            // c) Run MTP FullAttn + HC + Top-K MoE layer on mtp_res_hc (trunk res_hc untouched).
            self.encode_hc_mix(encoder, &head.hc_attn, c.hc_count, &head.mtp_res_hc);
            self.encode_full_attn(encoder, &head.full_attn, pos, &head.mtp_res_hc);
            self.encode_hc_mix(encoder, &head.hc_ffn, c.hc_count, &head.mtp_res_hc);
            self.encode_moe(encoder, &head.moe, &head.mtp_res_hc);

            // d) Run nextn hc_head -> output.weight GEMV -> 2-stage GPU Argmax.
            if !prefill_only {
                self.encode_hc_mix(encoder, &head.hc_head, 0, &head.mtp_res_hc);
                self.encode_quant_gemv(
                    encoder,
                    &self.scratch.cur,
                    &self.output_weight,
                    &self.scratch.logits,
                );
                memory_barrier(encoder);
                let vocab_p = Q4aVecParams {
                    count: c.vocab_size as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                encode_dispatch(
                    encoder,
                    &self.psos.argmax_stage1,
                    &[
                        &self.scratch.logits,
                        &self.scratch.argmax_s1_vals,
                        &self.scratch.argmax_s1_idxs,
                    ],
                    Some((
                        core::ptr::from_ref(&vocab_p).cast::<c_void>(),
                        core::mem::size_of::<Q4aVecParams>(),
                        3,
                    )),
                    mtl_sz(256, 1),
                    mtl_sz(256, 1),
                );
                memory_barrier(encoder);
                encode_dispatch_offsets(
                    encoder,
                    &self.psos.argmax_stage2,
                    &[
                        (&self.scratch.argmax_s1_vals, 0),
                        (&self.scratch.argmax_s1_idxs, 0),
                        (argmax_out_buf, argmax_out_off),
                    ],
                    None,
                    mtl_sz(1, 1),
                    mtl_sz(256, 1),
                );
            }
        }

        fn run_mtp_step(
            &mut self,
            token_embd: &[f32],
            pos: usize,
            prefill_only: bool,
            use_prev_mtp_res_hc: bool,
        ) -> Result<(), String> {
            let c = &self.config;
            if token_embd.len() != c.hidden_size {
                return Err(format!(
                    "mtp token_embd len ({}) does not match hidden_size ({})",
                    token_embd.len(),
                    c.hidden_size
                ));
            }
            if pos >= c.max_seq_len {
                return Err(format!(
                    "mtp pos ({pos}) exceeds max_seq_len ({})",
                    c.max_seq_len
                ));
            }
            let mtp = self
                .mtp
                .as_ref()
                .ok_or_else(|| "MTP head not attached; call attach_mtp first".to_string())?;
            let head = mtp
                .head
                .as_ref()
                .ok_or_else(|| "MTP head not attached; call attach_mtp first".to_string())?;

            write_shared_f32(&head.mtp_tok_embd, token_embd);

            let (cmd_buf, encoder) = begin_concurrent_encoder(&self.queue)?;

            // a) enorm(tok_embd) + global hnorm(h_in) + per-stream concat into eh_in.
            // Reading head.mtp_res_hc into head.eh_in completes before the memory barrier
            // that precedes eh_proj writing head.mtp_res_hc, so chained drafting has zero aliasing.
            let h_in_buf: &ProtocolObject<dyn MTLBuffer> = if use_prev_mtp_res_hc {
                &head.mtp_res_hc
            } else {
                &self.scratch.res_hc
            };
            let norm_p = Q4mNextnNormParams {
                hidden_size: c.hidden_size as u32,
                hc_count: c.hc_count as u32,
                eps: c.rms_eps,
                _pad: 0,
            };
            encode_dispatch(
                &encoder,
                &mtp.psos.nextn_enorm_hnorm_concat,
                &[
                    &head.mtp_tok_embd,
                    h_in_buf,
                    &head.enorm,
                    &head.hnorm,
                    &head.eh_in,
                ],
                Some((
                    core::ptr::from_ref(&norm_p).cast::<c_void>(),
                    core::mem::size_of::<Q4mNextnNormParams>(),
                    5,
                )),
                mtl_sz(1, 1),
                mtl_sz(256, 1),
            );
            memory_barrier(&encoder);

            self.encode_mtp_body_and_head(&encoder, mtp, head, pos, prefill_only);

            finish_and_wait(&cmd_buf, &encoder, "MTP draft")
        }

        /// Executes the GPU-resident MTP (`nextn`) head and returns the drafted next token ID.
        ///
        /// When `use_prev_mtp_res_hc` is `false`, feeds the trunk residual (`self.scratch.res_hc`).
        /// When `use_prev_mtp_res_hc` is `true`, feeds the previous MTP step's 4-stream hidden
        /// state (`mtp.head.mtp_res_hc`) to chain K=2 / K=3 multi-step drafts.
        pub fn step_mtp_draft_chain_argmax(
            &mut self,
            token_embd: &[f32],
            pos: usize,
            use_prev_mtp_res_hc: bool,
        ) -> Result<u32, String> {
            self.run_mtp_step(token_embd, pos, false, use_prev_mtp_res_hc)?;
            read_shared_u32_scalar(&self.scratch.argmax_out)
                .map_err(|e| format!("read MTP argmax scalar: {e}"))
        }

        /// Executes the GPU-resident MTP (`nextn`) head using the trunk residual currently
        /// in GPU scratch (`self.scratch.res_hc`) and returns the drafted next token ID.
        pub fn step_mtp_draft_argmax(
            &mut self,
            token_embd: &[f32],
            pos: usize,
        ) -> Result<u32, String> {
            self.step_mtp_draft_chain_argmax(token_embd, pos, false)
        }

        /// Populates the MTP (`nextn`) FullAttn KV cache at `pos` using the current trunk
        /// residual (`self.scratch.res_hc`), skipping `hc_head`, LM head, and argmax.
        pub fn step_mtp_prefill_only(
            &mut self,
            token_embd: &[f32],
            pos: usize,
        ) -> Result<(), String> {
            self.run_mtp_step(token_embd, pos, true, false)
        }
        /// Executes M-token (`2 <= M <= 4`) speculative verification + GPU verified-tail
        /// selection + ALL `next_draft_k` (`1 <= K <= 3`) chained `blk.40` MTP drafts (with GPU
        /// `token_embd` lookup between drafts) inside **ONE SINGLE `MTLCommandBuffer`**.
        ///
        /// Returns `(verified_tokens, accepted_drafts, next_drafts)` where `verified_tokens` has
        /// length `accepted_drafts + 1` and `next_drafts` has length `next_draft_k` (already
        /// computed on GPU from `(res_hc[accepted_drafts], verified_tokens[accepted_drafts])`).
        #[allow(clippy::too_many_arguments)]
        pub fn step_verify_m_and_draft_k_argmax(
            &mut self,
            embs: &[&[f32]],
            ples: &[Option<&[f32]>],
            pos0: usize,
            draft_tokens: &[u32],
            next_draft_k: usize,
            mtp_pos_start: usize,
        ) -> Result<(Vec<u32>, usize, Vec<u32>), String> {
            let m = embs.len();
            if !(2..=4).contains(&m) {
                return Err(format!(
                    "step_verify_m_and_draft_k_argmax requires 2 <= M <= 4, got {m}"
                ));
            }
            if ples.len() != m || draft_tokens.len() != m - 1 || !(1..=3).contains(&next_draft_k) {
                return Err(format!(
                    "invalid args: ples={}, draft_tokens={} (expected {}), next_draft_k={next_draft_k} (expected 1..=3)",
                    ples.len(),
                    draft_tokens.len(),
                    m - 1
                ));
            }
            let hidden = self.config.hidden_size;
            if pos0.saturating_add(m) > self.config.max_seq_len
                || mtp_pos_start.saturating_add(next_draft_k) > self.config.max_seq_len
            {
                return Err(format!(
                    "pos0+M ({}) or mtp_pos_start+K ({}) exceeds max_seq_len ({})",
                    pos0.saturating_add(m),
                    mtp_pos_start.saturating_add(next_draft_k),
                    self.config.max_seq_len
                ));
            }
            for i in 0..m {
                if embs[i].len() != hidden {
                    return Err(format!(
                        "embs[{i}] len ({}) != hidden_size ({hidden})",
                        embs[i].len()
                    ));
                }
                if self.ple_in_dim > 0 {
                    if let Some(p) = ples[i] {
                        if p.len() != self.ple_in_dim {
                            return Err(format!(
                                "ples[{i}] len ({}) != PLE dim ({})",
                                p.len(),
                                self.ple_in_dim
                            ));
                        }
                    }
                }
            }

            self.ensure_verify_m_state(m - 1)?;
            let mtp = self
                .mtp
                .as_ref()
                .ok_or_else(|| "missing MtpResidentGpuState".to_string())?;
            let head = mtp
                .head
                .as_ref()
                .ok_or_else(|| "MTP head not attached; call attach_mtp first".to_string())?;
            let tok_embd_mat = mtp.token_embd.as_ref().ok_or_else(|| {
                "GPU token_embd not attached; call attach_token_embd first".to_string()
            })?;
            let vm = mtp
                .vm
                .as_ref()
                .ok_or_else(|| "missing VerifyMScratch".to_string())?;
            let tail_lookup_pso = match tok_embd_mat.kind {
                Qwen4QuantKind::Q5K => &mtp.psos.select_tail_lookup_q5_k,
                Qwen4QuantKind::Q8_0 => &mtp.psos.select_tail_lookup_q8_0,
                Qwen4QuantKind::F32 => &mtp.psos.select_tail_lookup_f32,
                other => {
                    return Err(format!(
                        "unsupported token_embd quant kind {:?} for fused verify+draft",
                        other
                    ));
                }
            };

            for i in 0..m {
                write_shared_f32_at(&vm.token_embd, i * hidden, embs[i]);
                if self.ple_in_dim > 0 {
                    if let Some(p) = ples[i] {
                        write_shared_f32_at(&vm.ple_emb, i * self.ple_in_dim, p);
                    } else {
                        zero_shared_f32_at(&vm.ple_emb, i * self.ple_in_dim, self.ple_in_dim);
                    }
                }
            }

            let c = &self.config;
            let u32_sz = core::mem::size_of::<u32>();
            let blocks_per_row = tok_embd_mat.cols / tok_embd_mat.kind.block_elems();
            let (cmd_buf, encoder) = begin_concurrent_encoder(&self.queue)?;

            // 1) All trunk layers M-token verify + output_hc + output.weight + M-way GPU argmax.
            self.encode_verify_m_forward(&encoder, mtp, vm, ples, pos0, m);
            memory_barrier(&encoder);

            // 2) Chain K in 1..=3 blk.40 MTP drafts inside the exact same MTLCommandBuffer.
            for d in 0..next_draft_k {
                let (argmax_buf, argmax_off, res_hc_buf, lookup_p) = if d == 0 {
                    (
                        &*vm.argmax_out,
                        0usize,
                        &*vm.res_hc,
                        Q4mTailLookupParams {
                            hidden_size: hidden as u32,
                            hc_count: c.hc_count as u32,
                            vocab_size: c.vocab_size as u32,
                            blocks_per_row: blocks_per_row as u32,
                            m_tokens: m as u32,
                            draft0: draft_tokens[0],
                            draft1: draft_tokens.get(1).copied().unwrap_or(0),
                            draft2: draft_tokens.get(2).copied().unwrap_or(0),
                            eps: c.rms_eps,
                            _pad0: 0,
                            _pad1: 0,
                            _pad2: 0,
                        },
                    )
                } else {
                    (
                        &*vm.mtp_draft_out,
                        (d - 1) * u32_sz,
                        &*head.mtp_res_hc,
                        Q4mTailLookupParams {
                            hidden_size: hidden as u32,
                            hc_count: c.hc_count as u32,
                            vocab_size: c.vocab_size as u32,
                            blocks_per_row: blocks_per_row as u32,
                            m_tokens: 1,
                            draft0: 0,
                            draft1: 0,
                            draft2: 0,
                            eps: c.rms_eps,
                            _pad0: 0,
                            _pad1: 0,
                            _pad2: 0,
                        },
                    )
                };
                encode_dispatch_offsets(
                    &encoder,
                    tail_lookup_pso,
                    &[
                        (&tok_embd_mat.buf, 0),
                        (argmax_buf, argmax_off),
                        (res_hc_buf, 0),
                        (&head.enorm, 0),
                        (&head.hnorm, 0),
                        (&head.mtp_tok_embd, 0),
                        (&head.eh_in, 0),
                    ],
                    Some((
                        core::ptr::from_ref(&lookup_p).cast::<c_void>(),
                        core::mem::size_of::<Q4mTailLookupParams>(),
                        7,
                    )),
                    mtl_sz(1, 1),
                    mtl_sz(256, 1),
                );
                memory_barrier(&encoder);
                self.encode_mtp_body_and_head_to(
                    &encoder,
                    mtp,
                    head,
                    mtp_pos_start + d,
                    false,
                    &vm.mtp_draft_out,
                    d * u32_sz,
                );
                if d + 1 < next_draft_k {
                    memory_barrier(&encoder);
                }
            }

            // 3) ONE SINGLE commit + wait for M-token verify and all K chained MTP drafts!
            finish_and_wait(&cmd_buf, &encoder, "fused verifyM + draftK")?;

            let y = read_shared_u32_slice(&vm.argmax_out, m)
                .map_err(|e| format!("read fused verifyM argmax outputs: {e}"))?;
            let next_drafts = read_shared_u32_slice(&vm.mtp_draft_out, next_draft_k)
                .map_err(|e| format!("read fused draftK outputs: {e}"))?;
            let mut accepted_drafts = 0usize;
            while accepted_drafts < m - 1 && y[accepted_drafts] == draft_tokens[accepted_drafts] {
                accepted_drafts += 1;
            }
            let verified = y[..=accepted_drafts].to_vec();
            if accepted_drafts == m - 1 {
                self.conv_step = self.conv_step.saturating_add(m);
            } else {
                self.restore_post_token_m_state(mtp, vm, accepted_drafts)?;
                self.conv_step = self.conv_step.saturating_add(accepted_drafts + 1);
            }
            Ok((verified, accepted_drafts, next_drafts))
        }

        #[allow(clippy::too_many_arguments)]
        fn encode_gqa_splitkv_m(
            &self,
            encoder: &AnyObject,
            psos: &MtpPipelines,
            vm: &VerifyMScratch,
            fa: &GpuFullAttnLayer,
            q_rot: &ProtocolObject<dyn MTLBuffer>,
            q_gate: &ProtocolObject<dyn MTLBuffer>,
            gqa_m_p: &Q4mGqaMTokParams,
            ctx_off: usize,
        ) {
            let p_ptr = core::ptr::from_ref(gqa_m_p).cast::<c_void>();
            let p_sz = core::mem::size_of::<Q4mGqaMTokParams>();
            encode_dispatch_offsets(
                encoder,
                &psos.gqa_splitkv_stage1,
                &[
                    (q_rot, 0),
                    (&fa.k_cache, 0),
                    (&fa.v_cache, 0),
                    (&vm.gqa_split_m, 0),
                    (&vm.gqa_split_l, 0),
                    (&vm.gqa_split_o, 0),
                ],
                Some((p_ptr, p_sz, 6)),
                MtlSize {
                    width: gqa_m_p.num_q_heads as usize,
                    height: 16,
                    depth: gqa_m_p.m_tokens as usize,
                },
                mtl_sz(128, 1),
            );
            memory_barrier(encoder);
            encode_dispatch_offsets(
                encoder,
                &psos.gqa_splitkv_reduce,
                &[
                    (&vm.gqa_split_m, 0),
                    (&vm.gqa_split_l, 0),
                    (&vm.gqa_split_o, 0),
                    (q_gate, 0),
                    (&vm.gqa_ctx, ctx_off),
                ],
                Some((p_ptr, p_sz, 5)),
                mtl_sz(gqa_m_p.num_q_heads as usize, gqa_m_p.m_tokens as usize),
                mtl_sz(128, 1),
            );
        }
    }

    include!("metal_qwen4_mtp_verify.rs");
    include!("metal_qwen4_multislot.rs");
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(crate) use metal_imp::MtpResidentGpuState;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub use metal_imp::Qwen4GpuSlotState;

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
pub struct Qwen4GpuSlotState {
    pub pos: usize,
    pub conv_step: usize,
    pub slot_epoch: u64,
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
impl Qwen4GpuSlotState {
    pub fn zeroize_all(&mut self) {
        self.pos = 0;
        self.conv_step = 0;
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
impl crate::metal_qwen4_resident::MetalResidentQwen4Session {
    /// Stub for non-macOS or non-`metal`-feature builds.
    pub fn attach_mtp(&mut self, _upload: Qwen4MtpUpload) -> Result<(), String> {
        Err("Metal resident Qwen4 MTP requires macOS with metal feature".to_string())
    }

    /// Stub for non-macOS or non-`metal`-feature builds.
    pub fn attach_token_embd(&mut self, _embd: Qwen4QuantMatrixSpec) -> Result<(), String> {
        Err("Metal resident Qwen4 MTP requires macOS with metal feature".to_string())
    }

    /// Stub for non-macOS or non-`metal`-feature builds.
    pub fn has_fused_verify_draft(&self) -> bool {
        false
    }

    /// Stub for non-macOS or non-`metal`-feature builds.
    pub fn alloc_gpu_slot(&self, _slot_epoch: u64) -> Result<Qwen4GpuSlotState, String> {
        Err("Metal resident Qwen4 multi-slot requires macOS with metal feature".to_string())
    }

    /// Stub for non-macOS or non-`metal`-feature builds.
    pub fn save_active_to_slot(
        &self,
        _slot: &mut Qwen4GpuSlotState,
        _pos: usize,
    ) -> Result<(), String> {
        Err("Metal resident Qwen4 multi-slot requires macOS with metal feature".to_string())
    }

    /// Stub for non-macOS or non-`metal`-feature builds.
    pub fn restore_slot_to_active(&mut self, _slot: &Qwen4GpuSlotState) -> Result<(), String> {
        Err("Metal resident Qwen4 multi-slot requires macOS with metal feature".to_string())
    }

    /// Stub for non-macOS or non-`metal`-feature builds.
    pub fn step_multi_slot_decode_argmax(
        &mut self,
        _slots: &mut [&mut Qwen4GpuSlotState],
        _embs: &[&[f32]],
        _ples: &[Option<&[f32]>],
    ) -> Result<Vec<u32>, String> {
        Err("Metal resident Qwen4 multi-slot requires macOS with metal feature".to_string())
    }

    /// Stub for non-macOS or non-`metal`-feature builds.
    pub fn step_mtp_draft_chain_argmax(
        &mut self,
        _token_embd: &[f32],
        _pos: usize,
        _use_prev_mtp_res_hc: bool,
    ) -> Result<u32, String> {
        Err("Metal resident Qwen4 MTP requires macOS with metal feature".to_string())
    }

    /// Stub for non-macOS or non-`metal`-feature builds.
    pub fn step_mtp_draft_argmax(
        &mut self,
        _token_embd: &[f32],
        _pos: usize,
    ) -> Result<u32, String> {
        Err("Metal resident Qwen4 MTP requires macOS with metal feature".to_string())
    }

    /// Stub for non-macOS or non-`metal`-feature builds.
    pub fn step_mtp_prefill_only(
        &mut self,
        _token_embd: &[f32],
        _pos: usize,
    ) -> Result<(), String> {
        Err("Metal resident Qwen4 MTP requires macOS with metal feature".to_string())
    }

    /// Stub for non-macOS or non-`metal`-feature builds.
    pub fn step_verify_m_tokens_argmax(
        &mut self,
        _embs: &[&[f32]],
        _ples: &[Option<&[f32]>],
        _pos0: usize,
        _draft_tokens: &[u32],
    ) -> Result<(Vec<u32>, usize), String> {
        Err("Metal resident Qwen4 MTP requires macOS with metal feature".to_string())
    }

    /// Stub for non-macOS or non-`metal`-feature builds.
    pub fn step_verify_2_tokens_argmax(
        &mut self,
        _emb0: &[f32],
        _ple0: Option<&[f32]>,
        _emb1: &[f32],
        _ple1: Option<&[f32]>,
        _pos0: usize,
        _draft_tok: u32,
    ) -> Result<(u32, Option<u32>, bool), String> {
        Err("Metal resident Qwen4 MTP requires macOS with metal feature".to_string())
    }

    /// Stub for non-macOS or non-`metal`-feature builds.
    #[allow(clippy::too_many_arguments)]
    pub fn step_verify_2_and_draft_next_argmax(
        &mut self,
        _emb0: &[f32],
        _ple0: Option<&[f32]>,
        _emb1: &[f32],
        _ple1: Option<&[f32]>,
        _pos0: usize,
        _draft_tok: u32,
        _mtp_pos: usize,
    ) -> Result<(u32, Option<u32>, bool, u32), String> {
        Err("Metal resident Qwen4 MTP requires macOS with metal feature".to_string())
    }

    /// Stub for non-macOS or non-`metal`-feature builds.
    #[allow(clippy::too_many_arguments)]
    pub fn step_verify_m_and_draft_k_argmax(
        &mut self,
        _embs: &[&[f32]],
        _ples: &[Option<&[f32]>],
        _pos0: usize,
        _draft_tokens: &[u32],
        _next_draft_k: usize,
        _mtp_pos_start: usize,
    ) -> Result<(Vec<u32>, usize, Vec<u32>), String> {
        Err("Metal resident Qwen4 MTP requires macOS with metal feature".to_string())
    }
}

#[cfg(test)]
include!("metal_qwen4_mtp_tests.rs");

#[cfg(all(test, any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
mod splitkv_tests {
    use crate::metal_gpu_exec::imp::{
        MtlSize, check_command_buffer_status, compile_library, create_shared_f32_buffer,
        create_shared_u8_buffer, pipeline_from_library, read_shared_output_buffer,
    };
    use crate::metal_qwen4_2tok_msl::MSL_QWEN4_2TOK_KERNELS;
    use crate::metal_qwen4_mtp::metal_imp::Q4mGqaMTokParams;
    use crate::metal_qwen4_resident::imp::{
        alloc_zeroed_buf, encode_dispatch, memory_barrier, mtl_sz,
    };
    use crate::metal_qwen4_resident_msl::MSL_QWEN4_ARCH_KERNELS;
    use crate::metal_qwen4_resident_types::gpu_params::Q4aGqaParams;
    use core::ffi::c_void;
    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::AnyObject;
    use objc2_metal::{MTLCommandBuffer, MTLCommandQueue, MTLCreateSystemDefaultDevice, MTLDevice};

    fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let mant = (bits & 0x007f_ffff) >> 13;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7c00
        } else {
            sign | ((exp as u16) << 10) | (mant as u16)
        }
    }

    fn f16_bits_to_f32(h: u16) -> f32 {
        let sign = u32::from(h & 0x8000) << 16;
        let exp = (h >> 10) & 0x1f;
        let mant = u32::from(h & 0x03ff);
        if exp == 0 {
            f32::from_bits(sign)
        } else {
            f32::from_bits(sign | ((u32::from(exp) + 112) << 23) | (mant << 13))
        }
    }

    #[test]
    fn splitkv_half4_matches_exact_online_softmax_at_pos_300() -> Result<(), String> {
        let device = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
        let queue = device.newCommandQueue().ok_or("no Metal queue")?;
        let lib2 = compile_library(&device, MSL_QWEN4_2TOK_KERNELS).map_err(|e| format!("{e}"))?;
        let liba = compile_library(&device, MSL_QWEN4_ARCH_KERNELS).map_err(|e| format!("{e}"))?;
        let p_s1 = pipeline_from_library(&device, &lib2, "tv_q4m_gqa_splitkv_stage1")
            .map_err(|e| format!("{e}"))?;
        let p_rd = pipeline_from_library(&device, &lib2, "tv_q4m_gqa_splitkv_reduce")
            .map_err(|e| format!("{e}"))?;
        let p_mtok = pipeline_from_library(&device, &lib2, "tv_q4m_gqa_decode_attn_mtok")
            .map_err(|e| format!("{e}"))?;
        let p_m1 = pipeline_from_library(&device, &liba, "tv_q4r_gqa_decode_attn_gated")
            .map_err(|e| format!("{e}"))?;

        let (nq, nkv, hd, max_seq, pos0, m_tok) =
            (4usize, 2usize, 256usize, 320usize, 300usize, 3usize);
        let q_stride = nq * hd;
        let mut q_rot = vec![0.0f32; m_tok * q_stride];
        let mut q_gate = vec![0.0f32; m_tok * q_stride];
        for (i, v) in q_rot.iter_mut().enumerate() {
            *v = (((i * 17 + 3) % 97) as f32 - 48.0) * 0.025;
        }
        for (i, v) in q_gate.iter_mut().enumerate() {
            *v = (((i * 13 + 7) % 89) as f32 - 44.0) * 0.03;
        }
        let kv_elems = nkv * max_seq * hd;
        let (mut k_bytes, mut v_bytes) = (vec![0u8; kv_elems * 2], vec![0u8; kv_elems * 2]);
        let (mut k_ref, mut v_ref) = (vec![0.0f32; kv_elems], vec![0.0f32; kv_elems]);
        for i in 0..kv_elems {
            let kf = f32_to_f16_bits((((i * 29 + 5) % 101) as f32 - 50.0) * 0.02);
            let vf = f32_to_f16_bits((((i * 31 + 11) % 103) as f32 - 51.0) * 0.02);
            k_bytes[2 * i..2 * i + 2].copy_from_slice(&kf.to_le_bytes());
            v_bytes[2 * i..2 * i + 2].copy_from_slice(&vf.to_le_bytes());
            k_ref[i] = f16_bits_to_f32(kf);
            v_ref[i] = f16_bits_to_f32(vf);
        }

        let b_q = create_shared_f32_buffer(&device, &q_rot).map_err(|e| format!("{e}"))?;
        let b_g = create_shared_f32_buffer(&device, &q_gate).map_err(|e| format!("{e}"))?;
        let b_k = create_shared_u8_buffer(&device, &k_bytes).map_err(|e| format!("{e}"))?;
        let b_v = create_shared_u8_buffer(&device, &v_bytes).map_err(|e| format!("{e}"))?;
        let b_sm = alloc_zeroed_buf(&device, m_tok * nq * 16 * 4)?;
        let b_sl = alloc_zeroed_buf(&device, m_tok * nq * 16 * 4)?;
        let b_so = alloc_zeroed_buf(&device, m_tok * q_stride * 16 * 4)?;
        let b_out_sp = alloc_zeroed_buf(&device, m_tok * q_stride * 4)?;
        let b_out_mt = alloc_zeroed_buf(&device, m_tok * q_stride * 4)?;
        let b_out_m1 = alloc_zeroed_buf(&device, q_stride * 4)?;

        let p3 = Q4mGqaMTokParams {
            num_q_heads: nq as u32,
            num_kv_heads: nkv as u32,
            head_dim: hd as u32,
            rotary_dim: 64,
            pos0: pos0 as u32,
            max_seq_len: max_seq as u32,
            fused_q_gate: 1,
            eps: 1e-6,
            rope_theta: 1e6,
            q_full_stride_elems: (2 * q_stride) as u32,
            kv_stride_elems: (nkv * hd) as u32,
            q_stride_elems: q_stride as u32,
            m_tokens: m_tok as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let p1 = Q4aGqaParams {
            num_q_heads: nq as u32,
            num_kv_heads: nkv as u32,
            head_dim: hd as u32,
            rotary_dim: 64,
            pos: pos0 as u32,
            max_seq_len: max_seq as u32,
            fused_q_gate: 1,
            eps: 1e-6,
            rope_theta: 1e6,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };

        let cb = queue.commandBuffer().ok_or("no cmd buf")?;
        // SAFETY: valid Metal command buffer creating a compute encoder.
        let enc: Retained<AnyObject> = unsafe { msg_send![&*cb, computeCommandEncoder] };
        let p3_ptr = core::ptr::from_ref(&p3).cast::<c_void>();
        let p3_sz = core::mem::size_of::<Q4mGqaMTokParams>();
        encode_dispatch(
            &enc,
            &p_s1,
            &[&b_q, &b_k, &b_v, &b_sm, &b_sl, &b_so],
            Some((p3_ptr, p3_sz, 6)),
            MtlSize {
                width: nq,
                height: 16,
                depth: m_tok,
            },
            mtl_sz(128, 1),
        );
        memory_barrier(&enc);
        encode_dispatch(
            &enc,
            &p_rd,
            &[&b_sm, &b_sl, &b_so, &b_g, &b_out_sp],
            Some((p3_ptr, p3_sz, 5)),
            mtl_sz(nq, m_tok),
            mtl_sz(128, 1),
        );
        encode_dispatch(
            &enc,
            &p_mtok,
            &[&b_q, &b_g, &b_k, &b_v, &b_out_mt],
            Some((p3_ptr, p3_sz, 5)),
            mtl_sz(nq, 1),
            mtl_sz(128, 1),
        );
        encode_dispatch(
            &enc,
            &p_m1,
            &[&b_q, &b_g, &b_k, &b_v, &b_out_m1],
            Some((
                core::ptr::from_ref(&p1).cast::<c_void>(),
                core::mem::size_of::<Q4aGqaParams>(),
                5,
            )),
            mtl_sz(nq, 1),
            mtl_sz(128, 1),
        );
        // SAFETY: valid compute encoder ending encoding.
        let _: () = unsafe { msg_send![&*enc, endEncoding] };
        cb.commit();
        cb.waitUntilCompleted();
        check_command_buffer_status(&cb).map_err(|e| format!("{e}"))?;

        let out_sp =
            read_shared_output_buffer(&b_out_sp, m_tok * q_stride).map_err(|e| format!("{e}"))?;
        let out_mt =
            read_shared_output_buffer(&b_out_mt, m_tok * q_stride).map_err(|e| format!("{e}"))?;
        let out_m1 = read_shared_output_buffer(&b_out_m1, q_stride).map_err(|e| format!("{e}"))?;
        let scale = 1.0f32 / (hd as f32).sqrt();
        for m in 0..m_tok {
            let seq_len = pos0 + m + 1;
            for qh in 0..nq {
                let kvh = qh / (nq / nkv);
                let qb = m * q_stride + qh * hd;
                let mut scores = vec![0.0f32; seq_len];
                let mut mx = f32::NEG_INFINITY;
                for (t, sc) in scores.iter_mut().enumerate().take(seq_len) {
                    let kb = (kvh * max_seq + t) * hd;
                    let s: f32 =
                        (0..hd).map(|d| q_rot[qb + d] * k_ref[kb + d]).sum::<f32>() * scale;
                    *sc = s;
                    if s > mx {
                        mx = s;
                    }
                }
                let denom: f32 = scores.iter().map(|&s| (s - mx).exp()).sum();
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for t in 0..seq_len {
                        acc += (scores[t] - mx).exp() * v_ref[(kvh * max_seq + t) * hd + d];
                    }
                    let gate = 1.0f32 / (1.0f32 + (-q_gate[qb + d]).exp());
                    let cpu_val = (acc / denom) * gate;
                    assert!(
                        (out_sp[qb + d] - cpu_val).abs() <= 1e-4,
                        "splitkv vs cpu mismatch"
                    );
                    assert!(
                        (out_sp[qb + d] - out_mt[qb + d]).abs() <= 1e-4,
                        "splitkv vs mtok mismatch"
                    );
                    if m == 0 {
                        assert!(
                            (out_m1[qh * hd + d] - cpu_val).abs() <= 1e-4,
                            "m1 half4 vs cpu mismatch"
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
