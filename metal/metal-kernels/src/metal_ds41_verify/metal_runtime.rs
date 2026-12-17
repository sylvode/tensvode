#![allow(unsafe_code)]

use std::sync::{Mutex, OnceLock};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLCommandQueue, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice,
};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

use crate::metal_ds41_gemv::MSL_DS41_REAL_GEMV_SOURCE;
use crate::metal_ds41_verify_msl::MSL_DS41_VERIFY_KERNELS;
use crate::metal_gpu_exec::imp::{
    alloc_shared_buffer,
    compile_with_optional_metal4_nax, pipeline_from_library,
};


#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41BatchFp8Params {
    pub(super) rows: u32,
    pub(super) cols: u32,
    pub(super) scale_cols: u32,
    pub(super) m_tokens: u32,
    pub(super) x_stride: u32,
    pub(super) y_stride: u32,
    pub(super) token_mask: u32,
    pub(super) round_bf16: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41BatchMxfp4Params {
    pub(super) rows: u32,
    pub(super) cols: u32,
    pub(super) packed_cols: u32,
    pub(super) scale_cols: u32,
    pub(super) x_stride: u32,
    pub(super) y_stride: u32,
    pub(super) token_mask: u32,
    pub(super) round_bf16: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41BatchBf16Params {
    pub(super) rows: u32,
    pub(super) cols: u32,
    pub(super) m_tokens: u32,
    pub(super) x_stride: u32,
    pub(super) y_stride: u32,
    pub(super) token_mask: u32,
    pub(super) round_bf16: u32,
    pub(super) _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41BatchIh4Params {
    pub(super) rows: u32,
    pub(super) cols: u32,
    pub(super) group_size: u32,
    pub(super) bits_per_4: u32,
    pub(super) words_per_row: u32,
    pub(super) groups_per_row: u32,
    pub(super) x_stride: u32,
    pub(super) y_stride: u32,
    pub(super) token_mask: u32,
    pub(super) round_bf16: u32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41BatchWoAFp8Params {
    pub(super) o_groups: u32,
    pub(super) o_rank: u32,
    pub(super) group_in: u32,
    pub(super) scale_cols: u32,
    pub(super) m_tokens: u32,
    pub(super) x_stride: u32,
    pub(super) y_stride: u32,
    pub(super) _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41BatchWoABf16Params {
    pub(super) o_groups: u32,
    pub(super) o_rank: u32,
    pub(super) group_in: u32,
    pub(super) m_tokens: u32,
    pub(super) x_stride: u32,
    pub(super) y_stride: u32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41BatchWoAIh4Params {
    pub(super) o_groups: u32,
    pub(super) o_rank: u32,
    pub(super) group_in: u32,
    pub(super) group_size: u32,
    pub(super) bits_per_4: u32,
    pub(super) words_per_row: u32,
    pub(super) groups_per_row: u32,
    pub(super) m_tokens: u32,
    pub(super) x_stride: u32,
    pub(super) y_stride: u32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41BatchActQuantParams {
    pub(super) len: u32,
    pub(super) stride: u32,
    pub(super) m_tokens: u32,
    pub(super) _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41BatchRmsNormParams {
    pub(super) len: u32,
    pub(super) stride: u32,
    pub(super) eps: f32,
    pub(super) m_tokens: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41BatchHcDotParams {
    pub(super) flat_len: u32,
    pub(super) m_tokens: u32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41BatchHcSinkhornParams {
    pub(super) base: [f32; 24],
    pub(super) scale: [f32; 3],
    pub(super) _pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41BatchHcPreNormParams {
    pub(super) dim: u32,
    pub(super) eps: f32,
    pub(super) pre_stride: u32,
    pub(super) m_tokens: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41BatchHcPostParams {
    pub(super) dim: u32,
    pub(super) m_tokens: u32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41BatchRopeParams {
    pub(super) n_heads: u32,
    pub(super) head_dim: u32,
    pub(super) half_rd: u32,
    pub(super) q_stride: u32,
    pub(super) m_tokens: u32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
    pub(super) _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41BatchKvWriteParams {
    pub(super) head_dim: u32,
    pub(super) half_rd: u32,
    pub(super) m_tokens: u32,
    pub(super) eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41BatchKvCommitParams {
    pub(super) head_dim: u32,
    pub(super) win_size: u32,
    pub(super) start_pos: u32,
    pub(super) m_tokens: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41BatchSparseAttnParams {
    pub(super) n_heads: u32,
    pub(super) head_dim: u32,
    pub(super) win_size: u32,
    pub(super) start_pos: u32,
    pub(super) m_tokens: u32,
    pub(super) n_comp: u32,
    pub(super) comp_stride: u32,
    pub(super) comp_offset: i32,
    pub(super) comp_len: u32,
    pub(super) half_rd: u32,
    pub(super) scale: f32,
    pub(super) bidir_mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41BatchGateDedupParams {
    pub(super) n_experts: u32,
    pub(super) top_k: u32,
    pub(super) m_tokens: u32,
    pub(super) inv_temp: f32,
    pub(super) routed_scaling: f32,
    pub(super) scoring_mode: u32,
    pub(super) norm_topk_prob: u32,
    pub(super) _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41BatchSwiGluParams {
    pub(super) len: u32,
    pub(super) stride: u32,
    pub(super) token_mask: u32,
    pub(super) limit: f32,
    pub(super) do_act_quant: u32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
    pub(super) _pad2: u32,
    pub(super) route_weights: [f32; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41BatchMoeAccumParams {
    pub(super) dim: u32,
    pub(super) n_unique: u32,
    pub(super) m_tokens: u32,
    pub(super) _pad: u32,
}

pub(super) struct ScratchSlot {
    pub(super) buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) cap: usize,
}

impl ScratchSlot {
    pub(super) fn ensure(
        slot: &mut Option<Self>,
        device: &ProtocolObject<dyn MTLDevice>,
        bytes: usize,
    ) -> CoreResult<()> {
        let need = bytes.max(64);
        if slot.as_ref().is_some_and(|s| s.cap >= need) {
            return Ok(());
        }
        let alloc = need.next_power_of_two().max(4096);
        let buf = alloc_shared_buffer(device, alloc)?;
        *slot = Some(Self { buf, cap: alloc });
        Ok(())
    }
}

pub(super) struct Ds41VerifyScratch {
    pub(super) h4_a: Option<ScratchSlot>,
    pub(super) h4_b: Option<ScratchSlot>,
    pub(super) m_buf: Option<ScratchSlot>,
    pub(super) attn_c: Option<ScratchSlot>,
    pub(super) ffn_c: Option<ScratchSlot>,
    pub(super) x: Option<ScratchSlot>,
    pub(super) x_q: Option<ScratchSlot>,
    pub(super) y: Option<ScratchSlot>,
    pub(super) kv_raw: Option<ScratchSlot>,
    pub(super) new_kv: Option<ScratchSlot>,
    pub(super) mid: Option<ScratchSlot>,
    pub(super) mid_q: Option<ScratchSlot>,
    pub(super) q_out: Option<ScratchSlot>,
    pub(super) o_flat: Option<ScratchSlot>,
    pub(super) o_flat_q: Option<ScratchSlot>,
    pub(super) sincos: Option<ScratchSlot>,
    pub(super) comp_idxs: Option<ScratchSlot>,
    pub(super) gate_raw: Option<ScratchSlot>,
    pub(super) u_count: Option<ScratchSlot>,
    pub(super) u_eid: Option<ScratchSlot>,
    pub(super) u_mask: Option<ScratchSlot>,
    pub(super) u_weight: Option<ScratchSlot>,
    pub(super) moe_gate: Option<ScratchSlot>,
    pub(super) moe_up: Option<ScratchSlot>,
    pub(super) moe_act: Option<ScratchSlot>,
    pub(super) moe_outs: Option<ScratchSlot>,
    pub(super) dummy: Option<ScratchSlot>,
}

impl Ds41VerifyScratch {
    const fn new() -> Self {
        Self {
            h4_a: None,
            h4_b: None,
            m_buf: None,
            attn_c: None,
            ffn_c: None,
            x: None,
            x_q: None,
            y: None,
            kv_raw: None,
            new_kv: None,
            mid: None,
            mid_q: None,
            q_out: None,
            o_flat: None,
            o_flat_q: None,
            sincos: None,
            comp_idxs: None,
            gate_raw: None,
            u_count: None,
            u_eid: None,
            u_mask: None,
            u_weight: None,
            moe_gate: None,
            moe_up: None,
            moe_act: None,
            moe_outs: None,
            dummy: None,
        }
    }
}

pub(super) type CntPsos = [Retained<ProtocolObject<dyn MTLComputePipelineState>>; 8];

pub(super) fn load_cnt_psos(
    device: &ProtocolObject<dyn MTLDevice>,
    lib: &ProtocolObject<dyn objc2_metal::MTLLibrary>,
    prefix: &str,
) -> Result<CntPsos, String> {
    let mut v = Vec::with_capacity(8);
    for c in 1..=8 {
        let name = format!("{prefix}{c}");
        v.push(pipeline_from_library(device, lib, &name).map_err(|e| e.to_string())?);
    }
    v.try_into()
        .map_err(|_| format!("failed building 8 PSOs for {prefix}"))
}

pub(super) struct Ds41VerifyRuntime {
    pub(super) device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub(super) queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pub(super) force_nax: bool,
    pub(super) pso_fp8_c: CntPsos,
    pub(super) pso_fp8_nax: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    pub(super) pso_mxfp4_c: CntPsos,
    pub(super) pso_mxfp4_nax: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    pub(super) pso_bf16_c: CntPsos,
    pub(super) pso_bf16_nax: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    pub(super) pso_ih4_b4_c: CntPsos,
    pub(super) pso_ih4_b6_c: CntPsos,
    pub(super) pso_ih4_b16_c: CntPsos,
    pub(super) pso_ih4_b18_c: CntPsos,
    pub(super) pso_ih4_c: CntPsos,
    pub(super) pso_ih4_nax: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    pub(super) pso_ih4_b18_nax: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    pub(super) pso_wo_a_fp8_c: CntPsos,
    pub(super) pso_wo_a_bf16_c: CntPsos,
    pub(super) pso_wo_a_ih4_c: CntPsos,
    pub(super) pso_act_quant: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_rmsnorm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_hc_dot: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_hc_sinkhorn: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_hc_pre_norm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_hc_post: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_rope_heads: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_kv_write: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_kv_commit: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_sparse_attn: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_gate_dedup: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_swiglu_masked: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_moe_accum_dedup: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) scratch: Mutex<Ds41VerifyScratch>,
}

unsafe impl Send for Ds41VerifyRuntime {}
unsafe impl Sync for Ds41VerifyRuntime {}

pub(super) static DS41_VERIFY_RT: OnceLock<Result<Ds41VerifyRuntime, String>> = OnceLock::new();

pub(super) fn verify_runtime() -> CoreResult<&'static Ds41VerifyRuntime> {
    let res = DS41_VERIFY_RT.get_or_init(|| {
        let device = MTLCreateSystemDefaultDevice()
            .ok_or_else(|| "no Metal GPU device available".to_string())?;
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| "failed creating Metal command queue".to_string())?;
        let force_nax = std::env::var("TV_DS41_FORCE_NAX")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let full_src = format!("{MSL_DS41_REAL_GEMV_SOURCE}\n{MSL_DS41_VERIFY_KERNELS}");
        let lib =
            compile_with_optional_metal4_nax(&device, &full_src).map_err(|e| e.to_string())?;
        let pso_fp8_c = load_cnt_psos(&device, &lib, "tv_ds41_v_fp8_32x32_c")?;
        let pso_fp8_nax =
            pipeline_from_library(&device, &lib, "tv_ds41_v_fp8_32x32_nax_gemm").ok();
        let pso_mxfp4_c = load_cnt_psos(&device, &lib, "tv_ds41_v_mxfp4_c")?;
        let pso_mxfp4_nax =
            pipeline_from_library(&device, &lib, "tv_ds41_v_mxfp4_nax_gemm").ok();
        let pso_bf16_c = load_cnt_psos(&device, &lib, "tv_ds41_v_bf16_c")?;
        let pso_bf16_nax = pipeline_from_library(&device, &lib, "tv_ds41_v_bf16_nax_gemm").ok();
        let pso_ih4_b4_c = load_cnt_psos(&device, &lib, "tv_ds41_v_ih4_b4_c")?;
        let pso_ih4_b6_c = load_cnt_psos(&device, &lib, "tv_ds41_v_ih4_b6_c")?;
        let pso_ih4_b16_c = load_cnt_psos(&device, &lib, "tv_ds41_v_ih4_b16_c")?;
        let pso_ih4_b18_c = load_cnt_psos(&device, &lib, "tv_ds41_v_ih4_b18_c")?;
        let pso_ih4_c = load_cnt_psos(&device, &lib, "tv_ds41_v_ih4_swar_c")?;
        let pso_ih4_nax =
            pipeline_from_library(&device, &lib, "tv_ds41_v_ih4_swar_nax_gemm").ok();
        let pso_ih4_b18_nax =
            pipeline_from_library(&device, &lib, "tv_ds41_v_ih4_b18_nax_gemm").ok();
        let pso_wo_a_fp8_c = load_cnt_psos(&device, &lib, "tv_ds41_v_wo_a_grouped_fp8_c")?;
        let pso_wo_a_bf16_c = load_cnt_psos(&device, &lib, "tv_ds41_v_wo_a_grouped_bf16_c")?;
        let pso_wo_a_ih4_c = load_cnt_psos(&device, &lib, "tv_ds41_v_wo_a_grouped_ih4_c")?;
        let pso_act_quant =
            pipeline_from_library(&device, &lib, "tv_ds41_v_act_quant_fp8_ue8m0")
                .map_err(|e| e.to_string())?;
        let pso_rmsnorm = pipeline_from_library(&device, &lib, "tv_ds41_v_rmsnorm_bf16")
            .map_err(|e| e.to_string())?;
        let pso_hc_dot = pipeline_from_library(&device, &lib, "tv_ds41_v_hc_dot24_and_rms")
            .map_err(|e| e.to_string())?;
        let pso_hc_sinkhorn = pipeline_from_library(&device, &lib, "tv_ds41_v_hc_sinkhorn")
            .map_err(|e| e.to_string())?;
        let pso_hc_pre_norm =
            pipeline_from_library(&device, &lib, "tv_ds41_v_hc_pre_and_rmsnorm")
                .map_err(|e| e.to_string())?;
        let pso_hc_post = pipeline_from_library(&device, &lib, "tv_ds41_v_hc_post_comb_bf16")
            .map_err(|e| e.to_string())?;
        let pso_rope_heads =
            pipeline_from_library(&device, &lib, "tv_ds41_v_rope_heads_inplace")
                .map_err(|e| e.to_string())?;
        let pso_kv_write =
            pipeline_from_library(&device, &lib, "tv_ds41_v_kv_norm_rope_aq_batch")
                .map_err(|e| e.to_string())?;
        let pso_kv_commit = pipeline_from_library(&device, &lib, "tv_ds41_v_kv_commit_ring")
            .map_err(|e| e.to_string())?;
        let pso_sparse_attn = pipeline_from_library(&device, &lib, "tv_ds41_v_sparse_attn_64h")
            .map_err(|e| e.to_string())?;
        let pso_gate_dedup = pipeline_from_library(&device, &lib, "tv_ds41_v_gate_topk_dedup")
            .map_err(|e| e.to_string())?;
        let pso_swiglu_masked =
            pipeline_from_library(&device, &lib, "tv_ds41_v_swiglu_actquant_masked")
                .map_err(|e| e.to_string())?;
        let pso_moe_accum_dedup =
            pipeline_from_library(&device, &lib, "tv_ds41_v_moe_accum_dedup_bf16")
                .map_err(|e| e.to_string())?;

        Ok(Ds41VerifyRuntime {
            device,
            queue,
            force_nax,
            pso_fp8_c,
            pso_fp8_nax,
            pso_mxfp4_c,
            pso_mxfp4_nax,
            pso_bf16_c,
            pso_bf16_nax,
            pso_ih4_b4_c,
            pso_ih4_b6_c,
            pso_ih4_b16_c,
            pso_ih4_b18_c,
            pso_ih4_c,
            pso_ih4_nax,
            pso_ih4_b18_nax,
            pso_wo_a_fp8_c,
            pso_wo_a_bf16_c,
            pso_wo_a_ih4_c,
            pso_act_quant,
            pso_rmsnorm,
            pso_hc_dot,
            pso_hc_sinkhorn,
            pso_hc_pre_norm,
            pso_hc_post,
            pso_rope_heads,
            pso_kv_write,
            pso_kv_commit,
            pso_sparse_attn,
            pso_gate_dedup,
            pso_swiglu_masked,
            pso_moe_accum_dedup,
            scratch: Mutex::new(Ds41VerifyScratch::new()),
        })
    });
    res.as_ref().map_err(|msg| {
        CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "ds41_verify_runtime",
            msg.clone(),
        )
    })
}

/// Returns `true` when Apple M5 / Metal 4 NAX `matmul2d(8, 32, 32)` PSOs compiled and are active.
#[must_use]
pub fn gpu_ds41_metal4_nax_active() -> bool {
    verify_runtime().is_ok_and(|rt| {
        rt.pso_fp8_nax.is_some()
            && rt.pso_mxfp4_nax.is_some()
            && rt.pso_bf16_nax.is_some()
            && rt.pso_ih4_nax.is_some()
    })
}

