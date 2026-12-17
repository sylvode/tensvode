//! Phase 2C Batched `M = 1..8` Metal 4 NAX + Multi-Token Expert-Deduplicated Verification
//! Executor ([`Ds41MetalVerifyPipe`]) for DeepSeek-V4.1-Flash-1214.
//!
//! Compiles `MSL_DS41_VERIFY_KERNELS` in a dedicated `MTLLibrary` via
//! `compile_with_optional_metal4_nax` so Apple M5 Max (`Apple10` / Metal 4) accelerates dense
//! `M = 3..8` projections on hardware NAX Tensor Cores while all deduplicated MoE routed
//! experts and `IH-4 SWAR` projections read weights ONCE across all active tokens in `token_mask`.

use crate::metal_ds41_gemv::{Ds41ResidentExpertRef, Ds41ResidentLinearRef, Ds41SharedBuffer};

/// Maximum batch size supported by [`Ds41MetalVerifyPipe`] (DSpark `M = 6` + `M = 8` chunked prefill).
pub const DS41_VERIFY_MAX_BATCH: usize = 8;

/// GPU-deduplicated MoE routing plan for `M = 1..8` tokens in one layer.
#[derive(Clone, Debug)]
pub struct Ds41DedupRoutingBatch {
    pub unique_expert_ids: Vec<usize>,
    pub unique_masks: Vec<u32>,
    pub unique_weights: Vec<[f32; DS41_VERIFY_MAX_BATCH]>,
}

/// Resident GPU arguments for one layer's batched `M = 1..8`
/// `HC_attn -> QKV -> RoPE -> Causal SparseAttn64H -> KV Commit -> wo_ab -> HC_post -> HC_ffn -> Gate+TopK+Dedup`.
pub struct Ds41VerifyLayerAttnArgs<'a> {
    pub hc_attn_fn_w: &'a Ds41SharedBuffer,
    pub hc_attn_base: [f32; 24],
    pub hc_attn_scale: [f32; 3],
    pub attn_norm: &'a Ds41SharedBuffer,
    pub wq_a: Ds41ResidentLinearRef<'a>,
    pub q_norm: &'a Ds41SharedBuffer,
    pub wq_b: Ds41ResidentLinearRef<'a>,
    pub wkv: Ds41ResidentLinearRef<'a>,
    pub kv_norm: &'a Ds41SharedBuffer,
    pub window_kv: &'a Ds41SharedBuffer,
    pub win_size: usize,
    pub start_pos: usize,
    pub comp_packed: Option<&'a Ds41SharedBuffer>,
    pub comp_scales: Option<&'a Ds41SharedBuffer>,
    /// Flat `[m_tokens * comp_stride]` selected compressed KV indices (`-1` for unused).
    pub comp_idxs_flat: &'a [i32],
    pub comp_stride: usize,
    pub n_comp: usize,
    pub comp_offset: i32,
    pub comp_len: usize,
    pub attn_sink: &'a Ds41SharedBuffer,
    /// Flat `[m_tokens * half_rd]` precomputed FP64 `(sin, cos)` pairs cast to `f32`.
    pub rope_sincos_flat: &'a [(f32, f32)],
    pub half_rd: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub wo_a: Ds41ResidentLinearRef<'a>,
    pub o_groups: usize,
    pub o_rank: usize,
    pub group_in: usize,
    pub wo_b: Ds41ResidentLinearRef<'a>,
    pub hc_ffn_fn_w: &'a Ds41SharedBuffer,
    pub hc_ffn_base: [f32; 24],
    pub hc_ffn_scale: [f32; 3],
    pub ffn_norm: &'a Ds41SharedBuffer,
    pub gate_weight: Ds41ResidentLinearRef<'a>,
    pub gate_bias: &'a Ds41SharedBuffer,
    pub n_experts: usize,
    pub top_k: usize,
    pub gate_inv_temp: f32,
    pub routed_scaling: f32,
    pub scoring_mode: u32,
    pub norm_topk_prob: bool,
    pub rms_eps: f64,
}

/// One deduplicated routed expert entry passed to [`Ds41MetalVerifyPipe::encode_layer_moe_dedup_and_hc_post`].
#[derive(Clone, Copy)]
pub struct Ds41DedupExpertDispatch<'a> {
    pub w1: Ds41ResidentLinearRef<'a>,
    pub w2: Ds41ResidentLinearRef<'a>,
    pub w3: Ds41ResidentLinearRef<'a>,
    pub token_mask: u32,
    pub route_weights: [f32; DS41_VERIFY_MAX_BATCH],
}

/// Optional compressor & sparse indexer linear projections fused into Stage 1 of a `kv_source`
/// or `index_source` layer (`L2, L8, L14, L20, L24, L28, L32, L36`) while keeping `Ds41MetalVerifyPipe`
/// resident and overlapped with Layer `L-1`'s MoE!
pub struct Ds41VerifySourcePrecompArgs<'a> {
    pub comp_wkv: Option<(Ds41ResidentLinearRef<'a>, bool)>,
    pub comp_wgate: Option<(Ds41ResidentLinearRef<'a>, bool)>,
    pub idx_weights_proj: Option<(Ds41ResidentLinearRef<'a>, bool)>,
    pub idx_wq_b: Option<(Ds41ResidentLinearRef<'a>, bool)>,
}

/// Readback of the tiny host-needed tensors from Stage 1 of a `kv_source`/`index_source` layer
/// (`q_out`, `new_kv`, `h4`, and `attn_c` remain 100% resident on GPU for Stage 2!).
pub struct Ds41VerifySourcePrecompOut {
    pub xs: Vec<Vec<f32>>,
    pub qrs: Vec<Vec<f32>>,
    pub comp_kvs: Option<Vec<Vec<f32>>>,
    pub comp_gates: Option<Vec<Vec<f32>>>,
    pub idx_w_proj: Option<Vec<Vec<f32>>>,
    pub idx_q: Option<Vec<Vec<f32>>>,
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
mod imp {
    use core::ffi::c_void;
    use std::sync::{Mutex, MutexGuard, OnceLock};

    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, ProtocolObject};
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLComputePipelineState,
        MTLCreateSystemDefaultDevice, MTLDevice,
    };
    use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

    use super::{
        DS41_VERIFY_MAX_BATCH, Ds41DedupExpertDispatch, Ds41DedupRoutingBatch,
        Ds41ResidentExpertRef, Ds41ResidentLinearRef, Ds41SharedBuffer, Ds41VerifyLayerAttnArgs,
        Ds41VerifySourcePrecompArgs, Ds41VerifySourcePrecompOut,
    };
    use crate::metal_ds41_gemv::MSL_DS41_REAL_GEMV_SOURCE;
    use crate::metal_ds41_verify_msl::MSL_DS41_VERIFY_KERNELS;
    use crate::metal_gpu_exec::imp::{
        MtlSize, alloc_shared_buffer, check_command_buffer_status,
        compile_with_optional_metal4_nax, pipeline_from_library,
    };

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41BatchFp8Params {
        rows: u32,
        cols: u32,
        scale_cols: u32,
        m_tokens: u32,
        x_stride: u32,
        y_stride: u32,
        token_mask: u32,
        round_bf16: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41BatchMxfp4Params {
        rows: u32,
        cols: u32,
        packed_cols: u32,
        scale_cols: u32,
        x_stride: u32,
        y_stride: u32,
        token_mask: u32,
        round_bf16: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41BatchBf16Params {
        rows: u32,
        cols: u32,
        m_tokens: u32,
        x_stride: u32,
        y_stride: u32,
        token_mask: u32,
        round_bf16: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41BatchIh4Params {
        rows: u32,
        cols: u32,
        group_size: u32,
        bits_per_4: u32,
        words_per_row: u32,
        groups_per_row: u32,
        x_stride: u32,
        y_stride: u32,
        token_mask: u32,
        round_bf16: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41BatchWoAFp8Params {
        o_groups: u32,
        o_rank: u32,
        group_in: u32,
        scale_cols: u32,
        m_tokens: u32,
        x_stride: u32,
        y_stride: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41BatchWoABf16Params {
        o_groups: u32,
        o_rank: u32,
        group_in: u32,
        m_tokens: u32,
        x_stride: u32,
        y_stride: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41BatchWoAIh4Params {
        o_groups: u32,
        o_rank: u32,
        group_in: u32,
        group_size: u32,
        bits_per_4: u32,
        words_per_row: u32,
        groups_per_row: u32,
        m_tokens: u32,
        x_stride: u32,
        y_stride: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41BatchActQuantParams {
        len: u32,
        stride: u32,
        m_tokens: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41BatchRmsNormParams {
        len: u32,
        stride: u32,
        eps: f32,
        m_tokens: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41BatchHcDotParams {
        flat_len: u32,
        m_tokens: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41BatchHcSinkhornParams {
        base: [f32; 24],
        scale: [f32; 3],
        _pad: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41BatchHcPreNormParams {
        dim: u32,
        eps: f32,
        pre_stride: u32,
        m_tokens: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41BatchHcPostParams {
        dim: u32,
        m_tokens: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41BatchRopeParams {
        n_heads: u32,
        head_dim: u32,
        half_rd: u32,
        q_stride: u32,
        m_tokens: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41BatchKvWriteParams {
        head_dim: u32,
        half_rd: u32,
        m_tokens: u32,
        eps: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41BatchKvCommitParams {
        head_dim: u32,
        win_size: u32,
        start_pos: u32,
        m_tokens: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41BatchSparseAttnParams {
        n_heads: u32,
        head_dim: u32,
        win_size: u32,
        start_pos: u32,
        m_tokens: u32,
        n_comp: u32,
        comp_stride: u32,
        comp_offset: i32,
        comp_len: u32,
        half_rd: u32,
        scale: f32,
        bidir_mode: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41BatchGateDedupParams {
        n_experts: u32,
        top_k: u32,
        m_tokens: u32,
        inv_temp: f32,
        routed_scaling: f32,
        scoring_mode: u32,
        norm_topk_prob: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41BatchSwiGluParams {
        len: u32,
        stride: u32,
        token_mask: u32,
        limit: f32,
        do_act_quant: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
        route_weights: [f32; 8],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41BatchMoeAccumParams {
        dim: u32,
        n_unique: u32,
        m_tokens: u32,
        _pad: u32,
    }

    struct ScratchSlot {
        buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        cap: usize,
    }

    impl ScratchSlot {
        fn ensure(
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

    struct Ds41VerifyScratch {
        h4_a: Option<ScratchSlot>,
        h4_b: Option<ScratchSlot>,
        m_buf: Option<ScratchSlot>,
        attn_c: Option<ScratchSlot>,
        ffn_c: Option<ScratchSlot>,
        x: Option<ScratchSlot>,
        x_q: Option<ScratchSlot>,
        y: Option<ScratchSlot>,
        kv_raw: Option<ScratchSlot>,
        new_kv: Option<ScratchSlot>,
        mid: Option<ScratchSlot>,
        mid_q: Option<ScratchSlot>,
        q_out: Option<ScratchSlot>,
        o_flat: Option<ScratchSlot>,
        o_flat_q: Option<ScratchSlot>,
        sincos: Option<ScratchSlot>,
        comp_idxs: Option<ScratchSlot>,
        gate_raw: Option<ScratchSlot>,
        u_count: Option<ScratchSlot>,
        u_eid: Option<ScratchSlot>,
        u_mask: Option<ScratchSlot>,
        u_weight: Option<ScratchSlot>,
        moe_gate: Option<ScratchSlot>,
        moe_up: Option<ScratchSlot>,
        moe_act: Option<ScratchSlot>,
        moe_outs: Option<ScratchSlot>,
        dummy: Option<ScratchSlot>,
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

    type CntPsos = [Retained<ProtocolObject<dyn MTLComputePipelineState>>; 8];

    fn load_cnt_psos(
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

    struct Ds41VerifyRuntime {
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        force_nax: bool,
        pso_fp8_c: CntPsos,
        pso_fp8_nax: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
        pso_mxfp4_c: CntPsos,
        pso_mxfp4_nax: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
        pso_bf16_c: CntPsos,
        pso_bf16_nax: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
        pso_ih4_b4_c: CntPsos,
        pso_ih4_b6_c: CntPsos,
        pso_ih4_b16_c: CntPsos,
        pso_ih4_b18_c: CntPsos,
        pso_ih4_c: CntPsos,
        pso_ih4_nax: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
        pso_ih4_b18_nax: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
        pso_wo_a_fp8_c: CntPsos,
        pso_wo_a_bf16_c: CntPsos,
        pso_wo_a_ih4_c: CntPsos,
        pso_act_quant: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_rmsnorm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_hc_dot: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_hc_sinkhorn: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_hc_pre_norm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_hc_post: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_rope_heads: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_kv_write: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_kv_commit: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_sparse_attn: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_gate_dedup: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_swiglu_masked: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_moe_accum_dedup: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        scratch: Mutex<Ds41VerifyScratch>,
    }

    unsafe impl Send for Ds41VerifyRuntime {}
    unsafe impl Sync for Ds41VerifyRuntime {}

    static DS41_VERIFY_RT: OnceLock<Result<Ds41VerifyRuntime, String>> = OnceLock::new();

    fn verify_runtime() -> CoreResult<&'static Ds41VerifyRuntime> {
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

    #[inline]
    unsafe fn write_f32(buf: &ProtocolObject<dyn MTLBuffer>, src: &[f32]) {
        if !src.is_empty() {
            unsafe {
                core::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    buf.contents().as_ptr().cast::<f32>(),
                    src.len(),
                );
            }
        }
    }

    #[inline]
    unsafe fn read_f32(buf: &ProtocolObject<dyn MTLBuffer>, len: usize) -> Vec<f32> {
        let mut out = vec![0.0_f32; len];
        if len > 0 {
            unsafe {
                core::ptr::copy_nonoverlapping(
                    buf.contents().as_ptr().cast::<f32>(),
                    out.as_mut_ptr(),
                    len,
                );
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_batch_act_quant(
        enc: &AnyObject,
        rt: &Ds41VerifyRuntime,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        x_off: usize,
        xq_buf: &ProtocolObject<dyn MTLBuffer>,
        xq_off: usize,
        len: usize,
        stride: usize,
        m_tokens: usize,
    ) {
        let pso: &AnyObject =
            unsafe { &*(core::ptr::from_ref(&*rt.pso_act_quant).cast::<AnyObject>()) };
        let x_o: &AnyObject = unsafe { &*(core::ptr::from_ref(x_buf).cast::<AnyObject>()) };
        let xq_o: &AnyObject = unsafe { &*(core::ptr::from_ref(xq_buf).cast::<AnyObject>()) };
        let params = Ds41BatchActQuantParams {
            len: len as u32,
            stride: stride as u32,
            m_tokens: m_tokens as u32,
            _pad: 0,
        };
        let grid = MtlSize {
            width: len.div_ceil(32),
            height: m_tokens,
            depth: 1,
        };
        let tg = MtlSize {
            width: 32,
            height: 1,
            depth: 1,
        };
        unsafe {
            let _: () = msg_send![enc, setComputePipelineState: pso];
            let _: () = msg_send![enc, setBuffer: x_o, offset: x_off, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: xq_o, offset: xq_off, atIndex: 1usize];
            let _: () = msg_send![
                enc,
                setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                length: core::mem::size_of::<Ds41BatchActQuantParams>(),
                atIndex: 2usize
            ];
            let _: () = msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
        }
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    unsafe fn encode_batch_linear(
        enc: &AnyObject,
        rt: &Ds41VerifyRuntime,
        w: Ds41ResidentLinearRef<'_>,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        x_off: usize,
        x_stride: usize,
        y_buf: &ProtocolObject<dyn MTLBuffer>,
        y_off: usize,
        y_stride: usize,
        m_tokens: usize,
        token_mask: u32,
        round_bf16: bool,
    ) {
        let rb = u32::from(round_bf16);
        let active_cnt = token_mask.count_ones() as usize;
        if active_cnt == 0 {
            return;
        }
        let cnt_idx = active_cnt.clamp(1, 8) - 1;
        let use_nax = rt.force_nax && active_cnt >= 2;
        let x_obj: &AnyObject = unsafe { &*(core::ptr::from_ref(x_buf).cast::<AnyObject>()) };
        let y_obj: &AnyObject = unsafe { &*(core::ptr::from_ref(y_buf).cast::<AnyObject>()) };

        match w {
            Ds41ResidentLinearRef::Fp8Block32 {
                weights,
                scales,
                rows,
                cols,
            } => {
                let w_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(weights.mtl_buf()).cast::<AnyObject>()) };
                let s_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(scales.mtl_buf()).cast::<AnyObject>()) };
                let params = Ds41BatchFp8Params {
                    rows: rows as u32,
                    cols: cols as u32,
                    scale_cols: cols.div_ceil(32) as u32,
                    m_tokens: m_tokens as u32,
                    x_stride: x_stride as u32,
                    y_stride: y_stride as u32,
                    token_mask,
                    round_bf16: rb,
                };
                if use_nax
                    && (cols & 31) == 0
                    && let Some(ref pso_nax) = rt.pso_fp8_nax
                {
                    let pso_obj: &AnyObject =
                        unsafe { &*(core::ptr::from_ref(&**pso_nax).cast::<AnyObject>()) };
                    let grid = MtlSize {
                        width: rows.div_ceil(32),
                        height: 1,
                        depth: 1,
                    };
                    let tg = MtlSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    };
                    unsafe {
                        let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                        let _: () =
                            msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                        let _: () =
                            msg_send![enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                        let _: () =
                            msg_send![enc, setBuffer: x_obj, offset: x_off, atIndex: 2usize];
                        let _: () =
                            msg_send![enc, setBuffer: y_obj, offset: y_off, atIndex: 3usize];
                        let _: () = msg_send![
                            enc,
                            setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                            length: core::mem::size_of::<Ds41BatchFp8Params>(),
                            atIndex: 4usize
                        ];
                        let _: () =
                            msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
                    }
                    return;
                }
                let pso_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(&*rt.pso_fp8_c[cnt_idx]).cast::<AnyObject>()) };
                let grid = MtlSize {
                    width: rows.div_ceil(4),
                    height: 1,
                    depth: 1,
                };
                let tg = MtlSize {
                    width: 32,
                    height: 4,
                    depth: 1,
                };
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                    let _: () = msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                    let _: () = msg_send![enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                    let _: () = msg_send![enc, setBuffer: x_obj, offset: x_off, atIndex: 2usize];
                    let _: () = msg_send![enc, setBuffer: y_obj, offset: y_off, atIndex: 3usize];
                    let _: () = msg_send![
                        enc,
                        setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                        length: core::mem::size_of::<Ds41BatchFp8Params>(),
                        atIndex: 4usize
                    ];
                    let _: () =
                        msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
                }
            }
            Ds41ResidentLinearRef::Mxfp4 {
                packed,
                scales,
                rows,
                cols,
            } => {
                let w_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(packed.mtl_buf()).cast::<AnyObject>()) };
                let s_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(scales.mtl_buf()).cast::<AnyObject>()) };
                let params = Ds41BatchMxfp4Params {
                    rows: rows as u32,
                    cols: cols as u32,
                    packed_cols: (cols / 2) as u32,
                    scale_cols: cols.div_ceil(32) as u32,
                    x_stride: x_stride as u32,
                    y_stride: y_stride as u32,
                    token_mask,
                    round_bf16: rb,
                };
                if use_nax
                    && (cols & 31) == 0
                    && let Some(ref pso_nax) = rt.pso_mxfp4_nax
                {
                    let pso_obj: &AnyObject =
                        unsafe { &*(core::ptr::from_ref(&**pso_nax).cast::<AnyObject>()) };
                    let grid = MtlSize {
                        width: rows.div_ceil(32),
                        height: 1,
                        depth: 1,
                    };
                    let tg = MtlSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    };
                    unsafe {
                        let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                        let _: () =
                            msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                        let _: () =
                            msg_send![enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                        let _: () =
                            msg_send![enc, setBuffer: x_obj, offset: x_off, atIndex: 2usize];
                        let _: () =
                            msg_send![enc, setBuffer: y_obj, offset: y_off, atIndex: 3usize];
                        let _: () = msg_send![
                            enc,
                            setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                            length: core::mem::size_of::<Ds41BatchMxfp4Params>(),
                            atIndex: 4usize
                        ];
                        let _: () =
                            msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
                    }
                    return;
                }
                let pso_obj: &AnyObject = unsafe {
                    &*(core::ptr::from_ref(&*rt.pso_mxfp4_c[cnt_idx]).cast::<AnyObject>())
                };
                let rows_per_tg = if active_cnt >= 2 && (cols & 31) == 0 && (x_stride & 3) == 0 {
                    8
                } else {
                    4
                };
                let grid = MtlSize {
                    width: rows.div_ceil(rows_per_tg),
                    height: 1,
                    depth: 1,
                };
                let tg = MtlSize {
                    width: 32,
                    height: 4,
                    depth: 1,
                };
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                    let _: () = msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                    let _: () = msg_send![enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                    let _: () = msg_send![enc, setBuffer: x_obj, offset: x_off, atIndex: 2usize];
                    let _: () = msg_send![enc, setBuffer: y_obj, offset: y_off, atIndex: 3usize];
                    let _: () = msg_send![
                        enc,
                        setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                        length: core::mem::size_of::<Ds41BatchMxfp4Params>(),
                        atIndex: 4usize
                    ];
                    let _: () =
                        msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
                }
            }
            Ds41ResidentLinearRef::Bf16 { data, rows, cols } => {
                let w_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(data.mtl_buf()).cast::<AnyObject>()) };
                let params = Ds41BatchBf16Params {
                    rows: rows as u32,
                    cols: cols as u32,
                    m_tokens: m_tokens as u32,
                    x_stride: x_stride as u32,
                    y_stride: y_stride as u32,
                    token_mask,
                    round_bf16: rb,
                    _pad: 0,
                };
                if use_nax
                    && (cols & 31) == 0
                    && let Some(ref pso_nax) = rt.pso_bf16_nax
                {
                    let pso_obj: &AnyObject =
                        unsafe { &*(core::ptr::from_ref(&**pso_nax).cast::<AnyObject>()) };
                    let grid = MtlSize {
                        width: rows.div_ceil(32),
                        height: 1,
                        depth: 1,
                    };
                    let tg = MtlSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    };
                    unsafe {
                        let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                        let _: () =
                            msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                        let _: () =
                            msg_send![enc, setBuffer: x_obj, offset: x_off, atIndex: 1usize];
                        let _: () =
                            msg_send![enc, setBuffer: y_obj, offset: y_off, atIndex: 2usize];
                        let _: () = msg_send![
                            enc,
                            setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                            length: core::mem::size_of::<Ds41BatchBf16Params>(),
                            atIndex: 3usize
                        ];
                        let _: () =
                            msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
                    }
                    return;
                }
                let pso_obj: &AnyObject = unsafe {
                    &*(core::ptr::from_ref(&*rt.pso_bf16_c[cnt_idx]).cast::<AnyObject>())
                };
                let grid = MtlSize {
                    width: rows.div_ceil(4),
                    height: 1,
                    depth: 1,
                };
                let tg = MtlSize {
                    width: 32,
                    height: 4,
                    depth: 1,
                };
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                    let _: () = msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                    let _: () = msg_send![enc, setBuffer: x_obj, offset: x_off, atIndex: 1usize];
                    let _: () = msg_send![enc, setBuffer: y_obj, offset: y_off, atIndex: 2usize];
                    let _: () = msg_send![
                        enc,
                        setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                        length: core::mem::size_of::<Ds41BatchBf16Params>(),
                        atIndex: 3usize
                    ];
                    let _: () =
                        msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
                }
            }
            Ds41ResidentLinearRef::Ih4Swar {
                swar_words,
                scales,
                rows,
                cols,
                group_size,
                bits_per_4,
            } => {
                let w_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(swar_words.mtl_buf()).cast::<AnyObject>()) };
                let s_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(scales.mtl_buf()).cast::<AnyObject>()) };
                let quads = cols / 4;
                let params = Ds41BatchIh4Params {
                    rows: rows as u32,
                    cols: cols as u32,
                    group_size: group_size as u32,
                    bits_per_4: u32::from(bits_per_4),
                    words_per_row: (quads * usize::from(bits_per_4)).div_ceil(32) as u32,
                    groups_per_row: cols.div_ceil(group_size.max(4)) as u32,
                    x_stride: x_stride as u32,
                    y_stride: y_stride as u32,
                    token_mask,
                    round_bf16: rb,
                    _pad0: 0,
                    _pad1: 0,
                };
                let pow2_grp = group_size >= 8 && group_size.is_power_of_two();
                // Large 4.5 bpw `lm_head` (`rows >= 32768`, `cnt >= 2`): Apple M5 Metal 4 NAX
                // `matmul2d(8, 32, 64)` shares `tg_x` across 32 rows (32x less L1/L2 X traffic)
                // and cuts barriers in half (`K = 64`), beating scalar SIMD with zero routing drift!
                if active_cnt >= 2
                    && bits_per_4 == 18
                    && (rows >= 32_768 || use_nax)
                    && (cols & 63) == 0
                    && pow2_grp
                    && group_size >= 32
                    && let Some(ref pso_b18_nax) = rt.pso_ih4_b18_nax
                {
                    let pso_obj: &AnyObject =
                        unsafe { &*(core::ptr::from_ref(&**pso_b18_nax).cast::<AnyObject>()) };
                    let grid = MtlSize {
                        width: rows.div_ceil(32),
                        height: 1,
                        depth: 1,
                    };
                    let tg = MtlSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    };
                    unsafe {
                        let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                        let _: () =
                            msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                        let _: () =
                            msg_send![enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                        let _: () =
                            msg_send![enc, setBuffer: x_obj, offset: x_off, atIndex: 2usize];
                        let _: () =
                            msg_send![enc, setBuffer: y_obj, offset: y_off, atIndex: 3usize];
                        let _: () = msg_send![
                            enc,
                            setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                            length: core::mem::size_of::<Ds41BatchIh4Params>(),
                            atIndex: 4usize
                        ];
                        let _: () =
                            msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
                    }
                    return;
                }
                if use_nax
                    && (cols & 31) == 0
                    && pow2_grp
                    && bits_per_4 >= 4
                    && let Some(ref pso_nax) = rt.pso_ih4_nax
                {
                    let pso_obj: &AnyObject =
                        unsafe { &*(core::ptr::from_ref(&**pso_nax).cast::<AnyObject>()) };
                    let grid = MtlSize {
                        width: rows.div_ceil(32),
                        height: 1,
                        depth: 1,
                    };
                    let tg = MtlSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    };
                    unsafe {
                        let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                        let _: () =
                            msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                        let _: () =
                            msg_send![enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                        let _: () =
                            msg_send![enc, setBuffer: x_obj, offset: x_off, atIndex: 2usize];
                        let _: () =
                            msg_send![enc, setBuffer: y_obj, offset: y_off, atIndex: 3usize];
                        let _: () = msg_send![
                            enc,
                            setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                            length: core::mem::size_of::<Ds41BatchIh4Params>(),
                            atIndex: 4usize
                        ];
                        let _: () =
                            msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
                    }
                    return;
                }
                let (pso_ref, rows_per_tg) = if bits_per_4 == 4
                    && (cols & 31) == 0
                    && pow2_grp
                    && group_size >= 32
                    && (x_stride & 3) == 0
                {
                    (
                        &*rt.pso_ih4_b4_c[cnt_idx],
                        if active_cnt >= 2 { 8 } else { 4 },
                    )
                } else if bits_per_4 == 6
                    && (cols & 63) == 0
                    && pow2_grp
                    && group_size >= 32
                    && (x_stride & 3) == 0
                {
                    (
                        &*rt.pso_ih4_b6_c[cnt_idx],
                        if active_cnt >= 2 { 8 } else { 4 },
                    )
                } else if bits_per_4 == 16
                    && (cols & 15) == 0
                    && pow2_grp
                    && group_size >= 16
                    && (x_stride & 3) == 0
                {
                    (
                        &*rt.pso_ih4_b16_c[cnt_idx],
                        if active_cnt >= 2 { 8 } else { 4 },
                    )
                } else if bits_per_4 == 18
                    && (cols & 63) == 0
                    && pow2_grp
                    && group_size >= 32
                    && (x_stride & 3) == 0
                {
                    (&*rt.pso_ih4_b18_c[cnt_idx], 4)
                } else {
                    (&*rt.pso_ih4_c[cnt_idx], 4)
                };
                let pso_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(pso_ref).cast::<AnyObject>()) };
                let grid = MtlSize {
                    width: rows.div_ceil(rows_per_tg),
                    height: 1,
                    depth: 1,
                };
                let tg = MtlSize {
                    width: 32,
                    height: 4,
                    depth: 1,
                };
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                    let _: () = msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                    let _: () = msg_send![enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                    let _: () = msg_send![enc, setBuffer: x_obj, offset: x_off, atIndex: 2usize];
                    let _: () = msg_send![enc, setBuffer: y_obj, offset: y_off, atIndex: 3usize];
                    let _: () = msg_send![
                        enc,
                        setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                        length: core::mem::size_of::<Ds41BatchIh4Params>(),
                        atIndex: 4usize
                    ];
                    let _: () =
                        msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_batch_wo_a(
        enc: &AnyObject,
        rt: &Ds41VerifyRuntime,
        wo_a: Ds41ResidentLinearRef<'_>,
        o_groups: usize,
        o_rank: usize,
        group_in: usize,
        m_tokens: usize,
        x_stride: usize,
        y_stride: usize,
        x_q_buf: &ProtocolObject<dyn MTLBuffer>,
        mid_buf: &ProtocolObject<dyn MTLBuffer>,
    ) -> CoreResult<()> {
        let mid_len = o_groups * o_rank;
        let cnt_idx = m_tokens.clamp(1, 8) - 1;
        let x_q_obj: &AnyObject = unsafe { &*(core::ptr::from_ref(x_q_buf).cast::<AnyObject>()) };
        let mid_obj: &AnyObject = unsafe { &*(core::ptr::from_ref(mid_buf).cast::<AnyObject>()) };
        let grid_a = MtlSize {
            width: mid_len.div_ceil(4),
            height: 1,
            depth: 1,
        };
        let tg_a = MtlSize {
            width: 32,
            height: 4,
            depth: 1,
        };
        match wo_a {
            Ds41ResidentLinearRef::Fp8Block32 {
                weights, scales, ..
            } => {
                let w_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(weights.mtl_buf()).cast::<AnyObject>()) };
                let s_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(scales.mtl_buf()).cast::<AnyObject>()) };
                let params = Ds41BatchWoAFp8Params {
                    o_groups: o_groups as u32,
                    o_rank: o_rank as u32,
                    group_in: group_in as u32,
                    scale_cols: group_in.div_ceil(32) as u32,
                    m_tokens: m_tokens as u32,
                    x_stride: x_stride as u32,
                    y_stride: y_stride as u32,
                    _pad: 0,
                };
                let pso_obj: &AnyObject = unsafe {
                    &*(core::ptr::from_ref(&*rt.pso_wo_a_fp8_c[cnt_idx]).cast::<AnyObject>())
                };
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                    let _: () = msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                    let _: () = msg_send![enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                    let _: () = msg_send![enc, setBuffer: x_q_obj, offset: 0usize, atIndex: 2usize];
                    let _: () = msg_send![enc, setBuffer: mid_obj, offset: 0usize, atIndex: 3usize];
                    let _: () = msg_send![
                        enc,
                        setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                        length: core::mem::size_of::<Ds41BatchWoAFp8Params>(),
                        atIndex: 4usize
                    ];
                    let _: () =
                        msg_send![enc, dispatchThreadgroups: grid_a, threadsPerThreadgroup: tg_a];
                }
                Ok(())
            }
            Ds41ResidentLinearRef::Bf16 { data, .. } => {
                let pso_obj: &AnyObject = unsafe {
                    &*(core::ptr::from_ref(&*rt.pso_wo_a_bf16_c[cnt_idx]).cast::<AnyObject>())
                };
                let w_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(data.mtl_buf()).cast::<AnyObject>()) };
                let params = Ds41BatchWoABf16Params {
                    o_groups: o_groups as u32,
                    o_rank: o_rank as u32,
                    group_in: group_in as u32,
                    m_tokens: m_tokens as u32,
                    x_stride: x_stride as u32,
                    y_stride: y_stride as u32,
                    _pad0: 0,
                    _pad1: 0,
                };
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                    let _: () = msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                    let _: () = msg_send![enc, setBuffer: x_q_obj, offset: 0usize, atIndex: 1usize];
                    let _: () = msg_send![enc, setBuffer: mid_obj, offset: 0usize, atIndex: 2usize];
                    let _: () = msg_send![
                        enc,
                        setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                        length: core::mem::size_of::<Ds41BatchWoABf16Params>(),
                        atIndex: 3usize
                    ];
                    let _: () =
                        msg_send![enc, dispatchThreadgroups: grid_a, threadsPerThreadgroup: tg_a];
                }
                Ok(())
            }
            Ds41ResidentLinearRef::Ih4Swar {
                swar_words,
                scales,
                group_size,
                bits_per_4,
                ..
            } => {
                let w_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(swar_words.mtl_buf()).cast::<AnyObject>()) };
                let s_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(scales.mtl_buf()).cast::<AnyObject>()) };
                let quads = group_in / 4;
                let params = Ds41BatchWoAIh4Params {
                    o_groups: o_groups as u32,
                    o_rank: o_rank as u32,
                    group_in: group_in as u32,
                    group_size: group_size as u32,
                    bits_per_4: u32::from(bits_per_4),
                    words_per_row: (quads * usize::from(bits_per_4)).div_ceil(32) as u32,
                    groups_per_row: group_in.div_ceil(group_size.max(4)) as u32,
                    m_tokens: m_tokens as u32,
                    x_stride: x_stride as u32,
                    y_stride: y_stride as u32,
                    _pad0: 0,
                    _pad1: 0,
                };
                let pso_obj: &AnyObject = unsafe {
                    &*(core::ptr::from_ref(&*rt.pso_wo_a_ih4_c[cnt_idx]).cast::<AnyObject>())
                };
                let pow2_grp = group_size >= 16 && group_size.is_power_of_two();
                let use_2row = m_tokens >= 2
                    && bits_per_4 == 16
                    && (group_in & 15) == 0
                    && pow2_grp
                    && (o_rank & 1) == 0;
                let grid_ih4 = MtlSize {
                    width: if use_2row {
                        mid_len.div_ceil(8)
                    } else {
                        mid_len.div_ceil(4)
                    },
                    height: 1,
                    depth: 1,
                };
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                    let _: () = msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                    let _: () = msg_send![enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                    let _: () = msg_send![enc, setBuffer: x_q_obj, offset: 0usize, atIndex: 2usize];
                    let _: () = msg_send![enc, setBuffer: mid_obj, offset: 0usize, atIndex: 3usize];
                    let _: () = msg_send![
                        enc,
                        setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                        length: core::mem::size_of::<Ds41BatchWoAIh4Params>(),
                        atIndex: 4usize
                    ];
                    let _: () =
                        msg_send![enc, dispatchThreadgroups: grid_ih4, threadsPerThreadgroup: tg_a];
                }
                Ok(())
            }
            Ds41ResidentLinearRef::Mxfp4 { .. } => Err(CoreError::quant(
                QuantErrorCode::UnknownFormat,
                "encode_batch_wo_a",
                "MXFP4 wo_a unsupported",
            )),
        }
    }

    /// Standalone batched `M = 1..8` resident Metal 4 NAX / IH-4 SWAR GEMM (`X[M, K] -> Y[M, N]`).
    pub fn gpu_ds41_batch_gemm(
        w: Ds41ResidentLinearRef<'_>,
        x_flat: &[f32],
        m_tokens: usize,
        round_bf16: bool,
    ) -> CoreResult<Vec<f32>> {
        let rows = w.rows();
        let cols = w.cols();
        if m_tokens == 0 || m_tokens > DS41_VERIFY_MAX_BATCH || x_flat.len() != m_tokens * cols {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "gpu_ds41_batch_gemm",
                "batched GEMM shape mismatch",
            ));
        }
        let rt = verify_runtime()?;
        let mut sc = rt.scratch.lock().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "gpu_ds41_batch_gemm",
                "verify scratch mutex poisoned",
            )
        })?;
        ScratchSlot::ensure(&mut sc.x, &rt.device, m_tokens * cols * 4)?;
        ScratchSlot::ensure(&mut sc.x_q, &rt.device, m_tokens * cols * 4)?;
        ScratchSlot::ensure(&mut sc.y, &rt.device, m_tokens * rows * 4)?;
        let x_buf = &*sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
        let x_q_buf = &*sc.x_q.as_ref().ok_or(CoreError::InvalidLayout("x_q"))?.buf;
        let y_buf = &*sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
        unsafe { write_f32(x_buf, x_flat) };

        let cmd_buf = rt.queue.commandBuffer().ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "gpu_ds41_batch_gemm",
                "failed allocating MTLCommandBuffer",
            )
        })?;
        let full_mask = if m_tokens >= 8 {
            0xFF_u32
        } else {
            (1_u32 << m_tokens) - 1
        };
        unsafe {
            let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
            let enc: Retained<AnyObject> = msg_send![cmd_obj, computeCommandEncoder];
            let active_x = if w.needs_fp8_act_quant() {
                encode_batch_act_quant(&enc, rt, x_buf, 0, x_q_buf, 0, cols, cols, m_tokens);
                x_q_buf
            } else {
                x_buf
            };
            encode_batch_linear(
                &enc, rt, w, active_x, 0, cols, y_buf, 0, rows, m_tokens, full_mask, round_bf16,
            );
            let _: () = msg_send![&*enc, endEncoding];
        }
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf)?;
        Ok(unsafe { read_f32(y_buf, m_tokens * rows) })
    }

    /// Executes multiple batched `M = 1..8` linear projections sharing the SAME input `x_flat`
    /// concurrently in ONE single Metal command buffer (`1` upload, `1` optional `act_quant`,
    /// `MTLDispatchTypeConcurrent`, `1` sync — eliminates 4–5 GPU roundtrips on `L2/L8/...`!).
    pub fn gpu_ds41_batch_gemm_group(
        ws: &[(Ds41ResidentLinearRef<'_>, bool)],
        x_flat: &[f32],
        m_tokens: usize,
    ) -> CoreResult<Vec<Vec<f32>>> {
        if ws.is_empty() {
            return Ok(Vec::new());
        }
        let cols = ws[0].0.cols();
        if m_tokens == 0
            || m_tokens > DS41_VERIFY_MAX_BATCH
            || x_flat.len() != m_tokens * cols
            || ws.iter().any(|(w, _)| w.cols() != cols)
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "gpu_ds41_batch_gemm_group",
                "batched GEMM group shape mismatch",
            ));
        }
        let mut offsets_floats = Vec::with_capacity(ws.len());
        let mut total_floats = 0_usize;
        for (w, _) in ws {
            let aligned = total_floats.next_multiple_of(64);
            offsets_floats.push(aligned);
            total_floats = aligned + m_tokens * w.rows();
        }
        let rt = verify_runtime()?;
        let mut sc = rt.scratch.lock().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "gpu_ds41_batch_gemm_group",
                "verify scratch mutex poisoned",
            )
        })?;
        ScratchSlot::ensure(&mut sc.x, &rt.device, m_tokens * cols * 4)?;
        ScratchSlot::ensure(&mut sc.x_q, &rt.device, m_tokens * cols * 4)?;
        ScratchSlot::ensure(&mut sc.y, &rt.device, total_floats.max(64) * 4)?;
        let x_buf = &*sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
        let x_q_buf = &*sc.x_q.as_ref().ok_or(CoreError::InvalidLayout("x_q"))?.buf;
        let y_buf = &*sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
        unsafe { write_f32(x_buf, x_flat) };

        let cmd_buf = rt.queue.commandBuffer().ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "gpu_ds41_batch_gemm_group",
                "failed allocating MTLCommandBuffer",
            )
        })?;
        let full_mask = if m_tokens >= 8 {
            0xFF_u32
        } else {
            (1_u32 << m_tokens) - 1
        };
        unsafe {
            let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
            let enc: Retained<AnyObject> =
                msg_send![cmd_obj, computeCommandEncoderWithDispatchType: 1_usize];
            let enc_ref: &AnyObject = &enc;
            let any_aq = ws.iter().any(|(w, _)| w.needs_fp8_act_quant());
            if any_aq {
                encode_batch_act_quant(enc_ref, rt, x_buf, 0, x_q_buf, 0, cols, cols, m_tokens);
                let _: () = msg_send![enc_ref, memoryBarrierWithScope: 1_usize];
            }
            for (&(w, round_bf16), &off_f) in ws.iter().zip(offsets_floats.iter()) {
                let active_x = if w.needs_fp8_act_quant() {
                    x_q_buf
                } else {
                    x_buf
                };
                encode_batch_linear(
                    enc_ref,
                    rt,
                    w,
                    active_x,
                    0,
                    cols,
                    y_buf,
                    off_f * 4,
                    w.rows(),
                    m_tokens,
                    full_mask,
                    round_bf16,
                );
            }
            let _: () = msg_send![enc_ref, endEncoding];
        }
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf)?;

        let all_y = unsafe { read_f32(y_buf, total_floats) };
        let mut outs = Vec::with_capacity(ws.len());
        for (&(w, _), &off_f) in ws.iter().zip(offsets_floats.iter()) {
            outs.push(all_y[off_f..off_f + m_tokens * w.rows()].to_vec());
        }
        Ok(outs)
    }

    /// Standalone batched `M = 1..8` bidirectional DSpark draft block attention + grouped `wo_a` +
    /// `wo_b` fused in ONE Metal 4 command buffer (`bidir_mode = 1`, zero CPU 64-head attention).
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_ds41_batch_bidir_attn_wo_ab(
        q_flat: &[f32],
        draft_kv_flat: &[f32],
        window_kv: &Ds41SharedBuffer,
        win_size: usize,
        main_valid_len: usize,
        m_tokens: usize,
        attn_sink: &Ds41SharedBuffer,
        rope_sincos_flat: &[(f32, f32)],
        half_rd: usize,
        n_heads: usize,
        head_dim: usize,
        wo_a: Ds41ResidentLinearRef<'_>,
        o_groups: usize,
        o_rank: usize,
        group_in: usize,
        wo_b: Ds41ResidentLinearRef<'_>,
    ) -> CoreResult<Vec<f32>> {
        gpu_ds41_batch_sparse_attn_wo_ab_impl(
            q_flat,
            draft_kv_flat,
            window_kv,
            win_size,
            main_valid_len,
            m_tokens,
            false,
            true,
            None,
            None,
            &[],
            0,
            0,
            0,
            0,
            attn_sink,
            rope_sincos_flat,
            half_rd,
            n_heads,
            head_dim,
            wo_a,
            o_groups,
            o_rank,
            group_in,
            wo_b,
        )
    }

    /// Standalone batched `M = 1..8` causal 64-head sparse attention + optional `WindowKv` ring
    /// commit + grouped `wo_a` + `wo_b` (used by `index_source` / `kv_source` layers `L2/L8/...`).
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_ds41_batch_sparse_attn_wo_ab(
        q_flat: &[f32],
        new_kv_flat: &[f32],
        window_kv: &Ds41SharedBuffer,
        win_size: usize,
        start_pos: usize,
        m_tokens: usize,
        commit_new_kv: bool,
        comp_packed: Option<&Ds41SharedBuffer>,
        comp_scales: Option<&Ds41SharedBuffer>,
        comp_idxs_flat: &[i32],
        comp_stride: usize,
        n_comp: usize,
        comp_offset: i32,
        comp_len: usize,
        attn_sink: &Ds41SharedBuffer,
        rope_sincos_flat: &[(f32, f32)],
        half_rd: usize,
        n_heads: usize,
        head_dim: usize,
        wo_a: Ds41ResidentLinearRef<'_>,
        o_groups: usize,
        o_rank: usize,
        group_in: usize,
        wo_b: Ds41ResidentLinearRef<'_>,
    ) -> CoreResult<Vec<f32>> {
        gpu_ds41_batch_sparse_attn_wo_ab_impl(
            q_flat,
            new_kv_flat,
            window_kv,
            win_size,
            start_pos,
            m_tokens,
            commit_new_kv,
            false,
            comp_packed,
            comp_scales,
            comp_idxs_flat,
            comp_stride,
            n_comp,
            comp_offset,
            comp_len,
            attn_sink,
            rope_sincos_flat,
            half_rd,
            n_heads,
            head_dim,
            wo_a,
            o_groups,
            o_rank,
            group_in,
            wo_b,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gpu_ds41_batch_sparse_attn_wo_ab_impl(
        q_flat: &[f32],
        new_kv_flat: &[f32],
        window_kv: &Ds41SharedBuffer,
        win_size: usize,
        start_pos: usize,
        m_tokens: usize,
        commit_new_kv: bool,
        bidir_mode: bool,
        comp_packed: Option<&Ds41SharedBuffer>,
        comp_scales: Option<&Ds41SharedBuffer>,
        comp_idxs_flat: &[i32],
        comp_stride: usize,
        n_comp: usize,
        comp_offset: i32,
        comp_len: usize,
        attn_sink: &Ds41SharedBuffer,
        rope_sincos_flat: &[(f32, f32)],
        half_rd: usize,
        n_heads: usize,
        head_dim: usize,
        wo_a: Ds41ResidentLinearRef<'_>,
        o_groups: usize,
        o_rank: usize,
        group_in: usize,
        wo_b: Ds41ResidentLinearRef<'_>,
    ) -> CoreResult<Vec<f32>> {
        let o_flat_len = n_heads * head_dim;
        let o_mid_len = o_groups * o_rank;
        let dim = wo_b.rows();
        if m_tokens == 0
            || m_tokens > DS41_VERIFY_MAX_BATCH
            || q_flat.len() != m_tokens * o_flat_len
            || new_kv_flat.len() != m_tokens * head_dim
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "gpu_ds41_batch_sparse_attn_wo_ab",
                "batched sparse attention shape mismatch",
            ));
        }
        let rt = verify_runtime()?;
        let mut sc = rt.scratch.lock().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "gpu_ds41_batch_sparse_attn_wo_ab",
                "verify scratch mutex poisoned",
            )
        })?;
        ScratchSlot::ensure(&mut sc.q_out, &rt.device, m_tokens * o_flat_len * 4)?;
        ScratchSlot::ensure(&mut sc.new_kv, &rt.device, m_tokens * head_dim * 4)?;
        ScratchSlot::ensure(&mut sc.sincos, &rt.device, m_tokens * half_rd.max(32) * 8)?;
        ScratchSlot::ensure(
            &mut sc.comp_idxs,
            &rt.device,
            m_tokens * comp_stride.max(16) * 4,
        )?;
        ScratchSlot::ensure(&mut sc.o_flat, &rt.device, m_tokens * o_flat_len * 4)?;
        ScratchSlot::ensure(&mut sc.o_flat_q, &rt.device, m_tokens * o_flat_len * 4)?;
        ScratchSlot::ensure(&mut sc.mid, &rt.device, m_tokens * o_mid_len * 4)?;
        ScratchSlot::ensure(&mut sc.mid_q, &rt.device, m_tokens * o_mid_len * 4)?;
        ScratchSlot::ensure(&mut sc.y, &rt.device, m_tokens * dim * 4)?;
        ScratchSlot::ensure(&mut sc.dummy, &rt.device, 64)?;

        let q_out_buf = &*sc
            .q_out
            .as_ref()
            .ok_or(CoreError::InvalidLayout("q_out"))?
            .buf;
        let new_kv_buf = &*sc
            .new_kv
            .as_ref()
            .ok_or(CoreError::InvalidLayout("new_kv"))?
            .buf;
        let sincos_buf = &*sc
            .sincos
            .as_ref()
            .ok_or(CoreError::InvalidLayout("sincos"))?
            .buf;
        let comp_idxs_buf = &*sc
            .comp_idxs
            .as_ref()
            .ok_or(CoreError::InvalidLayout("comp_idxs"))?
            .buf;
        let o_flat_buf = &*sc
            .o_flat
            .as_ref()
            .ok_or(CoreError::InvalidLayout("o_flat"))?
            .buf;
        let o_flat_q_buf = &*sc
            .o_flat_q
            .as_ref()
            .ok_or(CoreError::InvalidLayout("o_flat_q"))?
            .buf;
        let mid_buf = &*sc.mid.as_ref().ok_or(CoreError::InvalidLayout("mid"))?.buf;
        let mid_q_buf = &*sc
            .mid_q
            .as_ref()
            .ok_or(CoreError::InvalidLayout("mid_q"))?
            .buf;
        let y_buf = &*sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
        let dummy_buf = &*sc
            .dummy
            .as_ref()
            .ok_or(CoreError::InvalidLayout("dummy"))?
            .buf;

        unsafe {
            write_f32(q_out_buf, q_flat);
            write_f32(new_kv_buf, new_kv_flat);
            if !rope_sincos_flat.is_empty() {
                let dst = sincos_buf.contents().as_ptr().cast::<f32>();
                for (i, &(s, c)) in rope_sincos_flat.iter().enumerate() {
                    *dst.add(i * 2) = s;
                    *dst.add(i * 2 + 1) = c;
                }
            }
            if !comp_idxs_flat.is_empty() {
                core::ptr::copy_nonoverlapping(
                    comp_idxs_flat.as_ptr(),
                    comp_idxs_buf.contents().as_ptr().cast::<i32>(),
                    comp_idxs_flat.len(),
                );
            }
        }

        let cmd_buf = rt.queue.commandBuffer().ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "gpu_ds41_batch_sparse_attn_wo_ab",
                "failed allocating MTLCommandBuffer",
            )
        })?;
        let full_mask = if m_tokens >= 8 {
            0xFF_u32
        } else {
            (1_u32 << m_tokens) - 1
        };
        unsafe {
            let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
            let enc: Retained<AnyObject> = msg_send![cmd_obj, computeCommandEncoder];
            let enc_ref: &AnyObject = &enc;

            let q_out_obj: &AnyObject = &*(core::ptr::from_ref(q_out_buf).cast::<AnyObject>());
            let wkv_obj: &AnyObject =
                &*(core::ptr::from_ref(window_kv.mtl_buf()).cast::<AnyObject>());
            let new_kv_obj: &AnyObject = &*(core::ptr::from_ref(new_kv_buf).cast::<AnyObject>());
            let cp_obj: &AnyObject = match comp_packed {
                Some(b) => &*(core::ptr::from_ref(b.mtl_buf()).cast::<AnyObject>()),
                None => &*(core::ptr::from_ref(dummy_buf).cast::<AnyObject>()),
            };
            let cs_obj: &AnyObject = match comp_scales {
                Some(b) => &*(core::ptr::from_ref(b.mtl_buf()).cast::<AnyObject>()),
                None => &*(core::ptr::from_ref(dummy_buf).cast::<AnyObject>()),
            };
            let ci_obj: &AnyObject = &*(core::ptr::from_ref(comp_idxs_buf).cast::<AnyObject>());
            let sink_obj: &AnyObject =
                &*(core::ptr::from_ref(attn_sink.mtl_buf()).cast::<AnyObject>());
            let sc_obj: &AnyObject = &*(core::ptr::from_ref(sincos_buf).cast::<AnyObject>());
            let oflat_obj: &AnyObject = &*(core::ptr::from_ref(o_flat_buf).cast::<AnyObject>());

            let sa_p = Ds41BatchSparseAttnParams {
                n_heads: n_heads as u32,
                head_dim: head_dim as u32,
                win_size: win_size as u32,
                start_pos: start_pos as u32,
                m_tokens: m_tokens as u32,
                n_comp: n_comp as u32,
                comp_stride: comp_stride as u32,
                comp_offset,
                comp_len: comp_len as u32,
                half_rd: half_rd as u32,
                scale: (head_dim as f32).sqrt().recip(),
                bidir_mode: u32::from(bidir_mode),
            };
            let pso_sa: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_sparse_attn).cast::<AnyObject>());
            let _: () = msg_send![enc_ref, setComputePipelineState: pso_sa];
            let _: () = msg_send![enc_ref, setBuffer: q_out_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc_ref, setBuffer: wkv_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![enc_ref, setBuffer: new_kv_obj, offset: 0usize, atIndex: 2usize];
            let _: () = msg_send![enc_ref, setBuffer: cp_obj, offset: 0usize, atIndex: 3usize];
            let _: () = msg_send![enc_ref, setBuffer: cs_obj, offset: 0usize, atIndex: 4usize];
            let _: () = msg_send![enc_ref, setBuffer: ci_obj, offset: 0usize, atIndex: 5usize];
            let _: () = msg_send![enc_ref, setBuffer: sink_obj, offset: 0usize, atIndex: 6usize];
            let _: () = msg_send![enc_ref, setBuffer: sc_obj, offset: 0usize, atIndex: 7usize];
            let _: () = msg_send![enc_ref, setBuffer: oflat_obj, offset: 0usize, atIndex: 8usize];
            let _: () = msg_send![
                enc_ref,
                setBytes: core::ptr::from_ref(&sa_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41BatchSparseAttnParams>(),
                atIndex: 9usize
            ];
            let _: () = msg_send![
                enc_ref,
                dispatchThreadgroups: MtlSize { width: n_heads, height: m_tokens, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
            ];

            if commit_new_kv {
                let kvc_p = Ds41BatchKvCommitParams {
                    head_dim: head_dim as u32,
                    win_size: win_size as u32,
                    start_pos: start_pos as u32,
                    m_tokens: m_tokens as u32,
                };
                let pso_kvc: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_kv_commit).cast::<AnyObject>());
                let _: () = msg_send![enc_ref, setComputePipelineState: pso_kvc];
                let _: () =
                    msg_send![enc_ref, setBuffer: new_kv_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc_ref, setBuffer: wkv_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![
                    enc_ref,
                    setBytes: core::ptr::from_ref(&kvc_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41BatchKvCommitParams>(),
                    atIndex: 2usize
                ];
                let _: () = msg_send![
                    enc_ref,
                    dispatchThreadgroups: MtlSize { width: m_tokens, height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                ];
            }

            encode_batch_act_quant(
                enc_ref,
                rt,
                o_flat_buf,
                0,
                o_flat_q_buf,
                0,
                o_flat_len,
                o_flat_len,
                m_tokens,
            );
            encode_batch_wo_a(
                enc_ref,
                rt,
                wo_a,
                o_groups,
                o_rank,
                group_in,
                m_tokens,
                o_flat_len,
                o_mid_len,
                o_flat_q_buf,
                mid_buf,
            )?;
            let active_mid = if wo_b.needs_fp8_act_quant() {
                encode_batch_act_quant(
                    enc_ref, rt, mid_buf, 0, mid_q_buf, 0, o_mid_len, o_mid_len, m_tokens,
                );
                mid_q_buf
            } else {
                mid_buf
            };
            encode_batch_linear(
                enc_ref, rt, wo_b, active_mid, 0, o_mid_len, y_buf, 0, dim, m_tokens, full_mask,
                true,
            );
            let _: () = msg_send![enc_ref, endEncoding];
        }
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf)?;
        Ok(unsafe { read_f32(y_buf, m_tokens * dim) })
    }

    /// Standalone batched `M = 1..8` expert-deduplicated GPU MoE (`unique_routed` + `shared`),
    /// reading each unique expert ONCE across all active tokens in `token_mask` (used by non-pipe
    /// `index_source` layers `L2/L8/...` AND the 3-layer DSpark `mtp.0..2` drafter).
    pub fn gpu_ds41_batch_moe_dedup(
        x_flat: &[f32],
        m_tokens: usize,
        unique_routed: &[Ds41DedupExpertDispatch<'_>],
        shared: Ds41ResidentExpertRef<'_>,
        swiglu_limit: f32,
    ) -> CoreResult<Vec<f32>> {
        let dim = shared.w1.cols();
        if m_tokens == 0 || m_tokens > DS41_VERIFY_MAX_BATCH || x_flat.len() != m_tokens * dim {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "gpu_ds41_batch_moe_dedup",
                "batched MoE shape mismatch",
            ));
        }
        let max_inter = unique_routed
            .iter()
            .map(|e| e.w1.rows())
            .fold(shared.w1.rows(), usize::max);
        let inter_stride = max_inter.next_multiple_of(64);
        let n_unique = unique_routed.len();
        let slots = n_unique + 1;
        let inter_slot_bytes = 8 * inter_stride * 4;
        let out_slot_bytes = 8 * dim * 4;

        let rt = verify_runtime()?;
        let mut sc = rt.scratch.lock().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "gpu_ds41_batch_moe_dedup",
                "verify scratch mutex poisoned",
            )
        })?;
        ScratchSlot::ensure(&mut sc.x, &rt.device, m_tokens * dim * 4)?;
        ScratchSlot::ensure(&mut sc.x_q, &rt.device, m_tokens * dim * 4)?;
        ScratchSlot::ensure(&mut sc.u_mask, &rt.device, slots * 4)?;
        ScratchSlot::ensure(&mut sc.moe_gate, &rt.device, slots * inter_slot_bytes)?;
        ScratchSlot::ensure(&mut sc.moe_up, &rt.device, slots * inter_slot_bytes)?;
        ScratchSlot::ensure(&mut sc.moe_act, &rt.device, slots * inter_slot_bytes)?;
        ScratchSlot::ensure(&mut sc.moe_outs, &rt.device, slots * out_slot_bytes)?;
        ScratchSlot::ensure(&mut sc.y, &rt.device, m_tokens * dim * 4)?;

        let x_buf = &*sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
        let x_q_buf = &*sc.x_q.as_ref().ok_or(CoreError::InvalidLayout("x_q"))?.buf;
        let u_mask_buf = &*sc
            .u_mask
            .as_ref()
            .ok_or(CoreError::InvalidLayout("u_mask"))?
            .buf;
        let gate_buf = &*sc
            .moe_gate
            .as_ref()
            .ok_or(CoreError::InvalidLayout("moe_gate"))?
            .buf;
        let up_buf = &*sc
            .moe_up
            .as_ref()
            .ok_or(CoreError::InvalidLayout("moe_up"))?
            .buf;
        let act_buf = &*sc
            .moe_act
            .as_ref()
            .ok_or(CoreError::InvalidLayout("moe_act"))?
            .buf;
        let outs_buf = &*sc
            .moe_outs
            .as_ref()
            .ok_or(CoreError::InvalidLayout("moe_outs"))?
            .buf;
        let y_buf = &*sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;

        unsafe {
            write_f32(x_buf, x_flat);
            let dst_m = u_mask_buf.contents().as_ptr().cast::<u32>();
            for (u, exp) in unique_routed.iter().enumerate() {
                *dst_m.add(u) = exp.token_mask;
            }
        }

        let cmd_buf = rt.queue.commandBuffer().ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "gpu_ds41_batch_moe_dedup",
                "failed allocating MTLCommandBuffer",
            )
        })?;
        let full_mask = if m_tokens >= 8 {
            0xFF_u32
        } else {
            (1_u32 << m_tokens) - 1
        };
        unsafe {
            let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
            // MTLDispatchTypeConcurrent (1): run all 20+1 unique experts concurrently across all GPU cores!
            let enc: Retained<AnyObject> =
                msg_send![cmd_obj, computeCommandEncoderWithDispatchType: 1_usize];
            let enc_ref: &AnyObject = &enc;

            let any_needs_aq = shared.w1.needs_fp8_act_quant()
                || shared.w3.needs_fp8_act_quant()
                || unique_routed
                    .iter()
                    .any(|e| e.w1.needs_fp8_act_quant() || e.w3.needs_fp8_act_quant());
            if any_needs_aq {
                encode_batch_act_quant(enc_ref, rt, x_buf, 0, x_q_buf, 0, dim, dim, m_tokens);
                let _: () = msg_send![enc_ref, memoryBarrierWithScope: 1_usize];
            }

            for (slot, exp) in unique_routed.iter().enumerate() {
                let off = slot * inter_slot_bytes;
                let x1 = if exp.w1.needs_fp8_act_quant() {
                    x_q_buf
                } else {
                    x_buf
                };
                let x3 = if exp.w3.needs_fp8_act_quant() {
                    x_q_buf
                } else {
                    x_buf
                };
                encode_batch_linear(
                    enc_ref,
                    rt,
                    exp.w1,
                    x1,
                    0,
                    dim,
                    gate_buf,
                    off,
                    inter_stride,
                    m_tokens,
                    exp.token_mask,
                    true,
                );
                encode_batch_linear(
                    enc_ref,
                    rt,
                    exp.w3,
                    x3,
                    0,
                    dim,
                    up_buf,
                    off,
                    inter_stride,
                    m_tokens,
                    exp.token_mask,
                    true,
                );
            }
            {
                let off = n_unique * inter_slot_bytes;
                let x1 = if shared.w1.needs_fp8_act_quant() {
                    x_q_buf
                } else {
                    x_buf
                };
                let x3 = if shared.w3.needs_fp8_act_quant() {
                    x_q_buf
                } else {
                    x_buf
                };
                encode_batch_linear(
                    enc_ref,
                    rt,
                    shared.w1,
                    x1,
                    0,
                    dim,
                    gate_buf,
                    off,
                    inter_stride,
                    m_tokens,
                    full_mask,
                    true,
                );
                encode_batch_linear(
                    enc_ref,
                    rt,
                    shared.w3,
                    x3,
                    0,
                    dim,
                    up_buf,
                    off,
                    inter_stride,
                    m_tokens,
                    full_mask,
                    true,
                );
            }
            let _: () = msg_send![enc_ref, memoryBarrierWithScope: 1_usize];

            let gate_obj: &AnyObject = &*(core::ptr::from_ref(gate_buf).cast::<AnyObject>());
            let up_obj: &AnyObject = &*(core::ptr::from_ref(up_buf).cast::<AnyObject>());
            let act_obj: &AnyObject = &*(core::ptr::from_ref(act_buf).cast::<AnyObject>());
            let pso_sg: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_swiglu_masked).cast::<AnyObject>());
            let _: () = msg_send![enc_ref, setComputePipelineState: pso_sg];
            for (slot, exp) in unique_routed.iter().enumerate() {
                let off = slot * inter_slot_bytes;
                let ilen = exp.w1.rows();
                let sg_p = Ds41BatchSwiGluParams {
                    len: ilen as u32,
                    stride: inter_stride as u32,
                    token_mask: exp.token_mask,
                    limit: swiglu_limit,
                    do_act_quant: u32::from(exp.w2.needs_fp8_act_quant()),
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                    route_weights: exp.route_weights,
                };
                let _: () = msg_send![enc_ref, setBuffer: gate_obj, offset: off, atIndex: 0usize];
                let _: () = msg_send![enc_ref, setBuffer: up_obj, offset: off, atIndex: 1usize];
                let _: () = msg_send![enc_ref, setBuffer: act_obj, offset: off, atIndex: 2usize];
                let _: () = msg_send![
                    enc_ref,
                    setBytes: core::ptr::from_ref(&sg_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41BatchSwiGluParams>(),
                    atIndex: 3usize
                ];
                let _: () = msg_send![
                    enc_ref,
                    dispatchThreadgroups: MtlSize { width: ilen.div_ceil(32), height: m_tokens, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
                ];
            }
            {
                let off = n_unique * inter_slot_bytes;
                let ilen = shared.w1.rows();
                let sg_p = Ds41BatchSwiGluParams {
                    len: ilen as u32,
                    stride: inter_stride as u32,
                    token_mask: full_mask,
                    limit: swiglu_limit,
                    do_act_quant: u32::from(shared.w2.needs_fp8_act_quant()),
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                    route_weights: [1.0; 8],
                };
                let _: () = msg_send![enc_ref, setBuffer: gate_obj, offset: off, atIndex: 0usize];
                let _: () = msg_send![enc_ref, setBuffer: up_obj, offset: off, atIndex: 1usize];
                let _: () = msg_send![enc_ref, setBuffer: act_obj, offset: off, atIndex: 2usize];
                let _: () = msg_send![
                    enc_ref,
                    setBytes: core::ptr::from_ref(&sg_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41BatchSwiGluParams>(),
                    atIndex: 3usize
                ];
                let _: () = msg_send![
                    enc_ref,
                    dispatchThreadgroups: MtlSize { width: ilen.div_ceil(32), height: m_tokens, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
                ];
            }
            let _: () = msg_send![enc_ref, memoryBarrierWithScope: 1_usize];

            for (slot, exp) in unique_routed.iter().enumerate() {
                let act_off = slot * inter_slot_bytes;
                let out_off = slot * out_slot_bytes;
                encode_batch_linear(
                    enc_ref,
                    rt,
                    exp.w2,
                    act_buf,
                    act_off,
                    inter_stride,
                    outs_buf,
                    out_off,
                    dim,
                    m_tokens,
                    exp.token_mask,
                    true,
                );
            }
            {
                let act_off = n_unique * inter_slot_bytes;
                let out_off = n_unique * out_slot_bytes;
                encode_batch_linear(
                    enc_ref,
                    rt,
                    shared.w2,
                    act_buf,
                    act_off,
                    inter_stride,
                    outs_buf,
                    out_off,
                    dim,
                    m_tokens,
                    full_mask,
                    true,
                );
            }
            let _: () = msg_send![enc_ref, memoryBarrierWithScope: 1_usize];

            let outs_obj: &AnyObject = &*(core::ptr::from_ref(outs_buf).cast::<AnyObject>());
            let um_obj: &AnyObject = &*(core::ptr::from_ref(u_mask_buf).cast::<AnyObject>());
            let y_obj: &AnyObject = &*(core::ptr::from_ref(y_buf).cast::<AnyObject>());
            let acc_p = Ds41BatchMoeAccumParams {
                dim: dim as u32,
                n_unique: n_unique as u32,
                m_tokens: m_tokens as u32,
                _pad: 0,
            };
            let pso_acc: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_moe_accum_dedup).cast::<AnyObject>());
            let _: () = msg_send![enc_ref, setComputePipelineState: pso_acc];
            let _: () = msg_send![enc_ref, setBuffer: outs_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc_ref, setBuffer: um_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![enc_ref, setBuffer: y_obj, offset: 0usize, atIndex: 2usize];
            let _: () = msg_send![
                enc_ref,
                setBytes: core::ptr::from_ref(&acc_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41BatchMoeAccumParams>(),
                atIndex: 3usize
            ];
            let _: () = msg_send![
                enc_ref,
                dispatchThreadgroups: MtlSize { width: dim.div_ceil(256), height: m_tokens, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
            ];
            let _: () = msg_send![enc_ref, endEncoding];
        }
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf)?;
        Ok(unsafe { read_f32(y_buf, m_tokens * dim) })
    }

    /// Pipelined batched `M = 1..8` Metal 4 NAX + Expert-Deduplicated verification executor.
    pub struct Ds41MetalVerifyPipe {
        rt: &'static Ds41VerifyRuntime,
        sc: MutexGuard<'static, Ds41VerifyScratch>,
        active_cmd: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
        active_enc: Option<Retained<AnyObject>>,
        h4_flip: bool,
        m_tokens: usize,
        dim: usize,
        inter_stride: usize,
        max_comp_slots: usize,
    }

    impl Drop for Ds41MetalVerifyPipe {
        fn drop(&mut self) {
            if let Some(enc) = self.active_enc.take() {
                unsafe {
                    let _: () = msg_send![&*enc, endEncoding];
                }
            }
            self.active_cmd = None;
        }
    }

    impl Ds41MetalVerifyPipe {
        #[allow(clippy::too_many_arguments)]
        pub fn begin(
            h4_init_flat: &[f32],
            pre_mix_init: &[[f32; 4]],
            m_tokens: usize,
            dim: usize,
            max_q_out: usize,
            max_mid: usize,
            max_inter: usize,
            max_experts: usize,
            max_comp_slots: usize,
            max_vocab: usize,
        ) -> CoreResult<Self> {
            if m_tokens == 0
                || m_tokens > DS41_VERIFY_MAX_BATCH
                || h4_init_flat.len() != m_tokens * 4 * dim
                || pre_mix_init.len() != m_tokens
            {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "Ds41MetalVerifyPipe::begin",
                    "verify pipe input shape mismatch",
                ));
            }
            let rt = verify_runtime()?;
            let mut sc = rt.scratch.lock().map_err(|_| {
                CoreError::quant(
                    QuantErrorCode::SnapshotLeaseConflict,
                    "Ds41MetalVerifyPipe::begin",
                    "verify scratch mutex poisoned",
                )
            })?;
            let flat_len = dim * 4;
            let inter_stride = max_inter.next_multiple_of(64);
            let max_slots = (m_tokens * 8).max(48) + 1;
            let max_y = dim.max(max_vocab).max(max_q_out);

            ScratchSlot::ensure(&mut sc.h4_a, &rt.device, m_tokens * flat_len * 4)?;
            ScratchSlot::ensure(&mut sc.h4_b, &rt.device, m_tokens * flat_len * 4)?;
            ScratchSlot::ensure(&mut sc.m_buf, &rt.device, m_tokens * 32 * 4)?;
            ScratchSlot::ensure(&mut sc.attn_c, &rt.device, m_tokens * 32 * 4)?;
            ScratchSlot::ensure(&mut sc.ffn_c, &rt.device, m_tokens * 32 * 4)?;
            ScratchSlot::ensure(&mut sc.x, &rt.device, m_tokens * dim.max(max_q_out) * 4)?;
            ScratchSlot::ensure(&mut sc.x_q, &rt.device, m_tokens * dim.max(max_q_out) * 4)?;
            ScratchSlot::ensure(&mut sc.y, &rt.device, m_tokens * max_y * 4)?;
            ScratchSlot::ensure(&mut sc.kv_raw, &rt.device, m_tokens * 512 * 4)?;
            ScratchSlot::ensure(&mut sc.new_kv, &rt.device, m_tokens * 512 * 4)?;
            ScratchSlot::ensure(&mut sc.mid, &rt.device, m_tokens * max_mid.max(dim) * 4)?;
            ScratchSlot::ensure(&mut sc.mid_q, &rt.device, m_tokens * max_mid.max(dim) * 4)?;
            ScratchSlot::ensure(&mut sc.q_out, &rt.device, m_tokens * max_q_out * 4)?;
            ScratchSlot::ensure(&mut sc.o_flat, &rt.device, m_tokens * max_q_out * 4)?;
            ScratchSlot::ensure(&mut sc.o_flat_q, &rt.device, m_tokens * max_q_out * 4)?;
            ScratchSlot::ensure(&mut sc.sincos, &rt.device, m_tokens * 128 * 8)?;
            ScratchSlot::ensure(
                &mut sc.comp_idxs,
                &rt.device,
                m_tokens * max_comp_slots.max(16) * 4,
            )?;
            ScratchSlot::ensure(
                &mut sc.gate_raw,
                &rt.device,
                m_tokens * max_experts.max(16) * 4,
            )?;
            ScratchSlot::ensure(&mut sc.u_count, &rt.device, 16)?;
            ScratchSlot::ensure(&mut sc.u_eid, &rt.device, max_slots * 4)?;
            ScratchSlot::ensure(&mut sc.u_mask, &rt.device, max_slots * 4)?;
            ScratchSlot::ensure(&mut sc.u_weight, &rt.device, max_slots * 8 * 4)?;
            ScratchSlot::ensure(
                &mut sc.moe_gate,
                &rt.device,
                max_slots * 8 * inter_stride * 4,
            )?;
            ScratchSlot::ensure(&mut sc.moe_up, &rt.device, max_slots * 8 * inter_stride * 4)?;
            ScratchSlot::ensure(
                &mut sc.moe_act,
                &rt.device,
                max_slots * 8 * inter_stride * 4,
            )?;
            ScratchSlot::ensure(&mut sc.moe_outs, &rt.device, max_slots * 8 * dim * 4)?;
            ScratchSlot::ensure(&mut sc.dummy, &rt.device, 64)?;

            let h4_a = &*sc
                .h4_a
                .as_ref()
                .ok_or(CoreError::InvalidLayout("h4_a"))?
                .buf;
            let ffn_c = &*sc
                .ffn_c
                .as_ref()
                .ok_or(CoreError::InvalidLayout("ffn_c"))?
                .buf;
            let mut pre_padded = vec![0.0_f32; m_tokens * 32];
            for (m, pm) in pre_mix_init.iter().enumerate() {
                pre_padded[m * 32..m * 32 + 4].copy_from_slice(pm);
            }
            unsafe {
                write_f32(h4_a, h4_init_flat);
                write_f32(ffn_c, &pre_padded);
            }

            Ok(Self {
                rt,
                sc,
                active_cmd: None,
                active_enc: None,
                h4_flip: false,
                m_tokens,
                dim,
                inter_stride,
                max_comp_slots: max_comp_slots.max(16),
            })
        }

        fn ensure_open_cmd(&mut self) -> CoreResult<()> {
            if self.active_cmd.is_none() {
                let cmd_buf = self.rt.queue.commandBuffer().ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::KernelUnsupported,
                        "Ds41MetalVerifyPipe",
                        "failed allocating MTLCommandBuffer",
                    )
                })?;
                self.active_cmd = Some(cmd_buf);
            }
            Ok(())
        }

        fn ensure_open_encoder(&mut self) -> CoreResult<()> {
            if self.active_enc.is_some() {
                return Ok(());
            }
            self.ensure_open_cmd()?;
            let cmd_buf = self
                .active_cmd
                .as_ref()
                .ok_or(CoreError::InvalidLayout("active_cmd"))?;
            let enc: Retained<AnyObject> = unsafe {
                let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&**cmd_buf).cast::<AnyObject>());
                msg_send![cmd_obj, computeCommandEncoder]
            };
            self.active_enc = Some(enc);
            Ok(())
        }

        fn open_concurrent_encoder(&mut self) -> CoreResult<Retained<AnyObject>> {
            if let Some(prev) = self.active_enc.take() {
                unsafe {
                    let _: () = msg_send![&*prev, endEncoding];
                }
            }
            self.ensure_open_cmd()?;
            let cmd_buf = self
                .active_cmd
                .as_ref()
                .ok_or(CoreError::InvalidLayout("active_cmd"))?;
            let enc: Retained<AnyObject> = unsafe {
                let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&**cmd_buf).cast::<AnyObject>());
                msg_send![cmd_obj, computeCommandEncoderWithDispatchType: 1_usize]
            };
            Ok(enc)
        }

        fn commit_and_wait(&mut self) -> CoreResult<()> {
            if let Some(enc) = self.active_enc.take() {
                unsafe {
                    let _: () = msg_send![&*enc, endEncoding];
                }
            }
            if let Some(cmd) = self.active_cmd.take() {
                cmd.commit();
                cmd.waitUntilCompleted();
                check_command_buffer_status(&cmd)?;
            }
            Ok(())
        }

        /// Executes one full batched `M`-token layer from `HC_attn` through `Gate + TopK + Dedup`
        /// (overlapping the previous layer's deduplicated MoE), commits ONCE, and returns the
        /// GPU-deduplicated expert routing plan!
        #[allow(clippy::too_many_lines)]
        pub fn run_layer_attn_through_gate_dedup(
            &mut self,
            args: &Ds41VerifyLayerAttnArgs<'_>,
        ) -> CoreResult<Ds41DedupRoutingBatch> {
            let m_tok = self.m_tokens;
            let dim = self.dim;
            let flat_len = dim * 4;
            let q_rank = args.wq_a.rows();
            let o_mid_len = args.o_groups * args.o_rank;
            let o_flat_len = args.n_heads * args.head_dim;
            let full_mask = if m_tok >= 8 {
                0xFF_u32
            } else {
                (1_u32 << m_tok) - 1
            };

            if args.comp_stride > self.max_comp_slots {
                self.commit_and_wait()?;
                ScratchSlot::ensure(
                    &mut self.sc.comp_idxs,
                    &self.rt.device,
                    m_tok * args.comp_stride * 4,
                )?;
                self.max_comp_slots = args.comp_stride;
            }

            {
                let sc_buf = &*self
                    .sc
                    .sincos
                    .as_ref()
                    .ok_or(CoreError::InvalidLayout("sincos"))?
                    .buf;
                if !args.rope_sincos_flat.is_empty() {
                    unsafe {
                        let dst = sc_buf.contents().as_ptr().cast::<f32>();
                        for (i, &(s, c)) in args.rope_sincos_flat.iter().enumerate() {
                            *dst.add(i * 2) = s;
                            *dst.add(i * 2 + 1) = c;
                        }
                    }
                }
                if !args.comp_idxs_flat.is_empty() {
                    let ci_buf = &*self
                        .sc
                        .comp_idxs
                        .as_ref()
                        .ok_or(CoreError::InvalidLayout("comp_idxs"))?
                        .buf;
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            args.comp_idxs_flat.as_ptr(),
                            ci_buf.contents().as_ptr().cast::<i32>(),
                            args.comp_idxs_flat.len(),
                        );
                    }
                }
            }

            self.ensure_open_encoder()?;
            let rt = self.rt;
            let h4_a = &*self
                .sc
                .h4_a
                .as_ref()
                .ok_or(CoreError::InvalidLayout("h4_a"))?
                .buf;
            let h4_b = &*self
                .sc
                .h4_b
                .as_ref()
                .ok_or(CoreError::InvalidLayout("h4_b"))?
                .buf;
            let (h4_cur, h4_next) = if self.h4_flip {
                (h4_b, h4_a)
            } else {
                (h4_a, h4_b)
            };
            let m_buf = &*self
                .sc
                .m_buf
                .as_ref()
                .ok_or(CoreError::InvalidLayout("m_buf"))?
                .buf;
            let attn_c = &*self
                .sc
                .attn_c
                .as_ref()
                .ok_or(CoreError::InvalidLayout("attn_c"))?
                .buf;
            let ffn_c = &*self
                .sc
                .ffn_c
                .as_ref()
                .ok_or(CoreError::InvalidLayout("ffn_c"))?
                .buf;
            let x_buf = &*self.sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
            let x_q_buf = &*self
                .sc
                .x_q
                .as_ref()
                .ok_or(CoreError::InvalidLayout("x_q"))?
                .buf;
            let y_buf = &*self.sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
            let kv_raw_buf = &*self
                .sc
                .kv_raw
                .as_ref()
                .ok_or(CoreError::InvalidLayout("kv_raw"))?
                .buf;
            let new_kv_buf = &*self
                .sc
                .new_kv
                .as_ref()
                .ok_or(CoreError::InvalidLayout("new_kv"))?
                .buf;
            let mid_buf = &*self
                .sc
                .mid
                .as_ref()
                .ok_or(CoreError::InvalidLayout("mid"))?
                .buf;
            let mid_q_buf = &*self
                .sc
                .mid_q
                .as_ref()
                .ok_or(CoreError::InvalidLayout("mid_q"))?
                .buf;
            let q_out_buf = &*self
                .sc
                .q_out
                .as_ref()
                .ok_or(CoreError::InvalidLayout("q_out"))?
                .buf;
            let o_flat_buf = &*self
                .sc
                .o_flat
                .as_ref()
                .ok_or(CoreError::InvalidLayout("o_flat"))?
                .buf;
            let o_flat_q_buf = &*self
                .sc
                .o_flat_q
                .as_ref()
                .ok_or(CoreError::InvalidLayout("o_flat_q"))?
                .buf;
            let sincos_buf = &*self
                .sc
                .sincos
                .as_ref()
                .ok_or(CoreError::InvalidLayout("sincos"))?
                .buf;
            let comp_idxs_buf = &*self
                .sc
                .comp_idxs
                .as_ref()
                .ok_or(CoreError::InvalidLayout("comp_idxs"))?
                .buf;
            let gate_raw_buf = &*self
                .sc
                .gate_raw
                .as_ref()
                .ok_or(CoreError::InvalidLayout("gate_raw"))?
                .buf;
            let u_cnt_buf = &*self
                .sc
                .u_count
                .as_ref()
                .ok_or(CoreError::InvalidLayout("u_count"))?
                .buf;
            let u_eid_buf = &*self
                .sc
                .u_eid
                .as_ref()
                .ok_or(CoreError::InvalidLayout("u_eid"))?
                .buf;
            let u_mask_buf = &*self
                .sc
                .u_mask
                .as_ref()
                .ok_or(CoreError::InvalidLayout("u_mask"))?
                .buf;
            let u_w_buf = &*self
                .sc
                .u_weight
                .as_ref()
                .ok_or(CoreError::InvalidLayout("u_weight"))?
                .buf;
            let dummy_buf = &*self
                .sc
                .dummy
                .as_ref()
                .ok_or(CoreError::InvalidLayout("dummy"))?
                .buf;
            let enc: &AnyObject = self
                .active_enc
                .as_deref()
                .ok_or(CoreError::InvalidLayout("active_enc"))?;

            unsafe {
                let h4_cur_obj: &AnyObject = &*(core::ptr::from_ref(h4_cur).cast::<AnyObject>());
                let h4_next_obj: &AnyObject = &*(core::ptr::from_ref(h4_next).cast::<AnyObject>());
                let m_obj: &AnyObject = &*(core::ptr::from_ref(m_buf).cast::<AnyObject>());
                let attn_c_obj: &AnyObject = &*(core::ptr::from_ref(attn_c).cast::<AnyObject>());
                let ffn_c_obj: &AnyObject = &*(core::ptr::from_ref(ffn_c).cast::<AnyObject>());
                let x_obj: &AnyObject = &*(core::ptr::from_ref(x_buf).cast::<AnyObject>());
                let y_obj: &AnyObject = &*(core::ptr::from_ref(y_buf).cast::<AnyObject>());

                // 1. Attention HC (`dot24 + sinkhorn` -> `attn_c`) + collapse & `attn_norm` -> `x_buf`.
                let hc_dot_p = Ds41BatchHcDotParams {
                    flat_len: flat_len as u32,
                    m_tokens: m_tok as u32,
                    _pad0: 0,
                    _pad1: 0,
                };
                let pso_hc_dot: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_hc_dot).cast::<AnyObject>());
                let fn_attn_obj: &AnyObject =
                    &*(core::ptr::from_ref(args.hc_attn_fn_w.mtl_buf()).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_hc_dot];
                let _: () = msg_send![enc, setBuffer: h4_cur_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: fn_attn_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: m_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&hc_dot_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41BatchHcDotParams>(),
                    atIndex: 3usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: 25, height: m_tok, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                ];

                let sk_attn_p = Ds41BatchHcSinkhornParams {
                    base: args.hc_attn_base,
                    scale: args.hc_attn_scale,
                    _pad: 0.0,
                };
                let pso_sk: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_hc_sinkhorn).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_sk];
                let _: () = msg_send![enc, setBuffer: m_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: attn_c_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&sk_attn_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41BatchHcSinkhornParams>(),
                    atIndex: 2usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
                ];

                let pre_p = Ds41BatchHcPreNormParams {
                    dim: dim as u32,
                    eps: args.rms_eps as f32,
                    pre_stride: 32,
                    m_tokens: m_tok as u32,
                };
                let pso_pre: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_hc_pre_norm).cast::<AnyObject>());
                let anorm_obj: &AnyObject =
                    &*(core::ptr::from_ref(args.attn_norm.mtl_buf()).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_pre];
                let _: () = msg_send![enc, setBuffer: h4_cur_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: ffn_c_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: anorm_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: x_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&pre_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41BatchHcPreNormParams>(),
                    atIndex: 4usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                ];

                // 2. Batched QKV projections (`wq_a`, `wkv`, `q_norm`, `wq_b` — Metal 4 NAX accelerated!).
                if args.wq_a.needs_fp8_act_quant() || args.wkv.needs_fp8_act_quant() {
                    encode_batch_act_quant(enc, rt, x_buf, 0, x_q_buf, 0, dim, dim, m_tok);
                }
                let x_a = if args.wq_a.needs_fp8_act_quant() {
                    x_q_buf
                } else {
                    x_buf
                };
                let x_kv = if args.wkv.needs_fp8_act_quant() {
                    x_q_buf
                } else {
                    x_buf
                };
                encode_batch_linear(
                    enc, rt, args.wq_a, x_a, 0, dim, y_buf, 0, q_rank, m_tok, full_mask, true,
                );
                encode_batch_linear(
                    enc,
                    rt,
                    args.wkv,
                    x_kv,
                    0,
                    dim,
                    kv_raw_buf,
                    0,
                    args.head_dim,
                    m_tok,
                    full_mask,
                    true,
                );

                let pso_rms: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_rmsnorm).cast::<AnyObject>());
                let qn_obj: &AnyObject =
                    &*(core::ptr::from_ref(args.q_norm.mtl_buf()).cast::<AnyObject>());
                let mid_obj: &AnyObject = &*(core::ptr::from_ref(mid_buf).cast::<AnyObject>());
                let rms_p = Ds41BatchRmsNormParams {
                    len: q_rank as u32,
                    stride: q_rank as u32,
                    eps: args.rms_eps as f32,
                    m_tokens: m_tok as u32,
                };
                let _: () = msg_send![enc, setComputePipelineState: pso_rms];
                let _: () = msg_send![enc, setBuffer: y_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: qn_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: mid_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&rms_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41BatchRmsNormParams>(),
                    atIndex: 3usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                ];

                let x_b = if args.wq_b.needs_fp8_act_quant() {
                    encode_batch_act_quant(
                        enc, rt, mid_buf, 0, mid_q_buf, 0, q_rank, q_rank, m_tok,
                    );
                    mid_q_buf
                } else {
                    mid_buf
                };
                encode_batch_linear(
                    enc, rt, args.wq_b, x_b, 0, q_rank, q_out_buf, 0, o_flat_len, m_tok, full_mask,
                    true,
                );

                // 3. Batched RoPE on `q_out` + `kv_norm -> RoPE -> act_quant -> new_kv[M, hd]`.
                let q_out_obj: &AnyObject = &*(core::ptr::from_ref(q_out_buf).cast::<AnyObject>());
                let sc_obj: &AnyObject = &*(core::ptr::from_ref(sincos_buf).cast::<AnyObject>());
                let rope_p = Ds41BatchRopeParams {
                    n_heads: args.n_heads as u32,
                    head_dim: args.head_dim as u32,
                    half_rd: args.half_rd as u32,
                    q_stride: o_flat_len as u32,
                    m_tokens: m_tok as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let pso_rope: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_rope_heads).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_rope];
                let _: () = msg_send![enc, setBuffer: q_out_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: sc_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&rope_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41BatchRopeParams>(),
                    atIndex: 2usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: args.n_heads, height: m_tok, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
                ];

                let kv_raw_obj: &AnyObject =
                    &*(core::ptr::from_ref(kv_raw_buf).cast::<AnyObject>());
                let kvn_obj: &AnyObject =
                    &*(core::ptr::from_ref(args.kv_norm.mtl_buf()).cast::<AnyObject>());
                let new_kv_obj: &AnyObject =
                    &*(core::ptr::from_ref(new_kv_buf).cast::<AnyObject>());
                let kvw_p = Ds41BatchKvWriteParams {
                    head_dim: args.head_dim as u32,
                    half_rd: args.half_rd as u32,
                    m_tokens: m_tok as u32,
                    eps: args.rms_eps as f32,
                };
                let pso_kvw: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_kv_write).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_kvw];
                let _: () = msg_send![enc, setBuffer: kv_raw_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: kvn_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: sc_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: new_kv_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&kvw_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41BatchKvWriteParams>(),
                    atIndex: 4usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                ];

                // 4. Zero-barrier causal batched 64-head Sparse Attention over `WindowKv` + `NewKv` + 1M FP4 `CompKv`!
                let wkv_obj: &AnyObject =
                    &*(core::ptr::from_ref(args.window_kv.mtl_buf()).cast::<AnyObject>());
                let cp_obj: &AnyObject = match args.comp_packed {
                    Some(b) => &*(core::ptr::from_ref(b.mtl_buf()).cast::<AnyObject>()),
                    None => &*(core::ptr::from_ref(dummy_buf).cast::<AnyObject>()),
                };
                let cs_obj: &AnyObject = match args.comp_scales {
                    Some(b) => &*(core::ptr::from_ref(b.mtl_buf()).cast::<AnyObject>()),
                    None => &*(core::ptr::from_ref(dummy_buf).cast::<AnyObject>()),
                };
                let ci_obj: &AnyObject = &*(core::ptr::from_ref(comp_idxs_buf).cast::<AnyObject>());
                let sink_obj: &AnyObject =
                    &*(core::ptr::from_ref(args.attn_sink.mtl_buf()).cast::<AnyObject>());
                let oflat_obj: &AnyObject = &*(core::ptr::from_ref(o_flat_buf).cast::<AnyObject>());
                let sa_p = Ds41BatchSparseAttnParams {
                    n_heads: args.n_heads as u32,
                    head_dim: args.head_dim as u32,
                    win_size: args.win_size as u32,
                    start_pos: args.start_pos as u32,
                    m_tokens: m_tok as u32,
                    n_comp: args.n_comp as u32,
                    comp_stride: args.comp_stride as u32,
                    comp_offset: args.comp_offset,
                    comp_len: args.comp_len as u32,
                    half_rd: args.half_rd as u32,
                    scale: (args.head_dim as f32).sqrt().recip(),
                    bidir_mode: 0,
                };
                let pso_sa: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_sparse_attn).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_sa];
                let _: () = msg_send![enc, setBuffer: q_out_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: wkv_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: new_kv_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: cp_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![enc, setBuffer: cs_obj, offset: 0usize, atIndex: 4usize];
                let _: () = msg_send![enc, setBuffer: ci_obj, offset: 0usize, atIndex: 5usize];
                let _: () = msg_send![enc, setBuffer: sink_obj, offset: 0usize, atIndex: 6usize];
                let _: () = msg_send![enc, setBuffer: sc_obj, offset: 0usize, atIndex: 7usize];
                let _: () = msg_send![enc, setBuffer: oflat_obj, offset: 0usize, atIndex: 8usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&sa_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41BatchSparseAttnParams>(),
                    atIndex: 9usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: args.n_heads, height: m_tok, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
                ];

                // 5. Commit `NewKv[0..M]` into `WindowKv[(start_pos + m) % win]` AFTER causal attention!
                let kvc_p = Ds41BatchKvCommitParams {
                    head_dim: args.head_dim as u32,
                    win_size: args.win_size as u32,
                    start_pos: args.start_pos as u32,
                    m_tokens: m_tok as u32,
                };
                let pso_kvc: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_kv_commit).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_kvc];
                let _: () = msg_send![enc, setBuffer: new_kv_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: wkv_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&kvc_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41BatchKvCommitParams>(),
                    atIndex: 2usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                ];

                // 6. `act_quant(o_flat) -> grouped wo_a -> [act_quant] -> wo_b -> y_buf`.
                encode_batch_act_quant(
                    enc,
                    rt,
                    o_flat_buf,
                    0,
                    o_flat_q_buf,
                    0,
                    o_flat_len,
                    o_flat_len,
                    m_tok,
                );
                encode_batch_wo_a(
                    enc,
                    rt,
                    args.wo_a,
                    args.o_groups,
                    args.o_rank,
                    args.group_in,
                    m_tok,
                    o_flat_len,
                    o_mid_len,
                    o_flat_q_buf,
                    mid_buf,
                )?;
                let active_mid = if args.wo_b.needs_fp8_act_quant() {
                    encode_batch_act_quant(
                        enc, rt, mid_buf, 0, mid_q_buf, 0, o_mid_len, o_mid_len, m_tok,
                    );
                    mid_q_buf
                } else {
                    mid_buf
                };
                encode_batch_linear(
                    enc, rt, args.wo_b, active_mid, 0, o_mid_len, y_buf, 0, dim, m_tok, full_mask,
                    true,
                );

                // 7. `hc_post_comb_bf16(h4_cur, y_buf, attn_c -> h4_next)`.
                let hc_post_p = Ds41BatchHcPostParams {
                    dim: dim as u32,
                    m_tokens: m_tok as u32,
                    _pad0: 0,
                    _pad1: 0,
                };
                let pso_post: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_hc_post).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_post];
                let _: () = msg_send![enc, setBuffer: h4_cur_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: y_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: attn_c_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: h4_next_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&hc_post_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41BatchHcPostParams>(),
                    atIndex: 4usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: dim.div_ceil(256), height: m_tok, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                ];

                // 8. FFN HC (`h4_next` -> `ffn_c`) + collapse (`attn_c`) & `ffn_norm` -> `x_buf`.
                let fn_ffn_obj: &AnyObject =
                    &*(core::ptr::from_ref(args.hc_ffn_fn_w.mtl_buf()).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_hc_dot];
                let _: () = msg_send![enc, setBuffer: h4_next_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: fn_ffn_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: m_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&hc_dot_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41BatchHcDotParams>(),
                    atIndex: 3usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: 25, height: m_tok, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                ];

                let sk_ffn_p = Ds41BatchHcSinkhornParams {
                    base: args.hc_ffn_base,
                    scale: args.hc_ffn_scale,
                    _pad: 0.0,
                };
                let _: () = msg_send![enc, setComputePipelineState: pso_sk];
                let _: () = msg_send![enc, setBuffer: m_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: ffn_c_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&sk_ffn_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41BatchHcSinkhornParams>(),
                    atIndex: 2usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
                ];

                let fnorm_obj: &AnyObject =
                    &*(core::ptr::from_ref(args.ffn_norm.mtl_buf()).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_pre];
                let _: () = msg_send![enc, setBuffer: h4_next_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: attn_c_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: fnorm_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: x_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&pre_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41BatchHcPreNormParams>(),
                    atIndex: 4usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                ];

                // 9. Batched router gate GEMM + GPU Multi-Token Top-K Expert Deduplication!
                let x_g = if args.gate_weight.needs_fp8_act_quant() {
                    encode_batch_act_quant(enc, rt, x_buf, 0, x_q_buf, 0, dim, dim, m_tok);
                    x_q_buf
                } else {
                    x_buf
                };
                encode_batch_linear(
                    enc,
                    rt,
                    args.gate_weight,
                    x_g,
                    0,
                    dim,
                    gate_raw_buf,
                    0,
                    args.n_experts,
                    m_tok,
                    full_mask,
                    false,
                );

                let gate_raw_obj: &AnyObject =
                    &*(core::ptr::from_ref(gate_raw_buf).cast::<AnyObject>());
                let gbias_obj: &AnyObject =
                    &*(core::ptr::from_ref(args.gate_bias.mtl_buf()).cast::<AnyObject>());
                let u_cnt_obj: &AnyObject = &*(core::ptr::from_ref(u_cnt_buf).cast::<AnyObject>());
                let u_eid_obj: &AnyObject = &*(core::ptr::from_ref(u_eid_buf).cast::<AnyObject>());
                let u_mask_obj: &AnyObject =
                    &*(core::ptr::from_ref(u_mask_buf).cast::<AnyObject>());
                let u_w_obj: &AnyObject = &*(core::ptr::from_ref(u_w_buf).cast::<AnyObject>());
                let gd_p = Ds41BatchGateDedupParams {
                    n_experts: args.n_experts as u32,
                    top_k: args.top_k as u32,
                    m_tokens: m_tok as u32,
                    inv_temp: args.gate_inv_temp,
                    routed_scaling: args.routed_scaling,
                    scoring_mode: args.scoring_mode,
                    norm_topk_prob: u32::from(args.norm_topk_prob),
                    _pad: 0,
                };
                let pso_gd: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_gate_dedup).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_gd];
                let _: () =
                    msg_send![enc, setBuffer: gate_raw_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: gbias_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: u_cnt_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: u_eid_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![enc, setBuffer: u_mask_obj, offset: 0usize, atIndex: 4usize];
                let _: () = msg_send![enc, setBuffer: u_w_obj, offset: 0usize, atIndex: 5usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&gd_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41BatchGateDedupParams>(),
                    atIndex: 6usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: 1, height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 32, height: 8, depth: 1 }
                ];
            }

            self.h4_flip = !self.h4_flip;
            self.commit_and_wait()?;

            let u_cnt_buf = &*self
                .sc
                .u_count
                .as_ref()
                .ok_or(CoreError::InvalidLayout("u_count"))?
                .buf;
            let u_eid_buf = &*self
                .sc
                .u_eid
                .as_ref()
                .ok_or(CoreError::InvalidLayout("u_eid"))?
                .buf;
            let u_mask_buf = &*self
                .sc
                .u_mask
                .as_ref()
                .ok_or(CoreError::InvalidLayout("u_mask"))?
                .buf;
            let u_w_buf = &*self
                .sc
                .u_weight
                .as_ref()
                .ok_or(CoreError::InvalidLayout("u_weight"))?
                .buf;
            let u_cnt = unsafe { *u_cnt_buf.contents().as_ptr().cast::<u32>() } as usize;
            let mut unique_expert_ids = Vec::with_capacity(u_cnt);
            let mut unique_masks = Vec::with_capacity(u_cnt);
            let mut unique_weights = Vec::with_capacity(u_cnt);
            unsafe {
                let eid_p = u_eid_buf.contents().as_ptr().cast::<u32>();
                let mask_p = u_mask_buf.contents().as_ptr().cast::<u32>();
                let w_p = u_w_buf.contents().as_ptr().cast::<f32>();
                for u in 0..u_cnt {
                    unique_expert_ids.push(*eid_p.add(u) as usize);
                    unique_masks.push(*mask_p.add(u));
                    let mut w8 = [0.0_f32; 8];
                    core::ptr::copy_nonoverlapping(w_p.add(u * 8), w8.as_mut_ptr(), 8);
                    unique_weights.push(w8);
                }
            }
            Ok(Ds41DedupRoutingBatch {
                unique_expert_ids,
                unique_masks,
                unique_weights,
            })
        }

        /// Phase 2E Stage 1 for `kv_source`/`index_source` layers (`L2, L8, L14, L20, L24, L28, L32, L36`):
        /// Runs `HC_attn -> QKV -> RoPE -> kv_norm_rope_aq` PLUS optional compressor & indexer linear
        /// projections inside the ALREADY-OPEN command buffer overlapped with Layer `L-1`'s MoE!
        /// Keeps `h4`, `attn_c`, `q_out`, `new_kv`, and `sincos` 100% resident on GPU for Stage 2.
        #[allow(clippy::too_many_lines)]
        pub fn run_layer_source_qkv_and_precomp(
            &mut self,
            args: &Ds41VerifyLayerAttnArgs<'_>,
            pre: &Ds41VerifySourcePrecompArgs<'_>,
        ) -> CoreResult<Ds41VerifySourcePrecompOut> {
            let m_tok = self.m_tokens;
            let dim = self.dim;
            let flat_len = dim * 4;
            let q_rank = args.wq_a.rows();
            let o_flat_len = args.n_heads * args.head_dim;
            let full_mask = if m_tok >= 8 {
                0xFF_u32
            } else {
                (1_u32 << m_tok) - 1
            };

            // Compute non-overlapping float offsets inside `y_buf` for optional compressor/indexer projections.
            let mut total_y = (m_tok * q_rank).max(64);
            let mut cursor = 0_usize;
            let off_comp_kv = pre.comp_wkv.map(|(w, _)| {
                let off = cursor;
                cursor = (cursor + m_tok * w.rows()).next_multiple_of(64);
                (off, w.rows())
            });
            let off_comp_gate = pre.comp_wgate.map(|(w, _)| {
                let off = cursor;
                cursor = (cursor + m_tok * w.rows()).next_multiple_of(64);
                (off, w.rows())
            });
            let off_idx_w = pre.idx_weights_proj.map(|(w, _)| {
                let off = cursor;
                cursor = (cursor + m_tok * w.rows()).next_multiple_of(64);
                (off, w.rows())
            });
            let off_idx_q = pre.idx_wq_b.map(|(w, _)| {
                let off = cursor;
                cursor = (cursor + m_tok * w.rows()).next_multiple_of(64);
                (off, w.rows())
            });
            total_y = total_y.max(cursor.max(64));

            ScratchSlot::ensure(&mut self.sc.sincos, &self.rt.device, args.rope_sincos_flat.len().max(1) * 8)?;
            ScratchSlot::ensure(&mut self.sc.y, &self.rt.device, total_y * 4)?;
            {
                let sc_buf = &*self
                    .sc
                    .sincos
                    .as_ref()
                    .ok_or(CoreError::InvalidLayout("sincos"))?
                    .buf;
                if !args.rope_sincos_flat.is_empty() {
                    unsafe {
                        let dst = sc_buf.contents().as_ptr().cast::<f32>();
                        for (i, &(s, c)) in args.rope_sincos_flat.iter().enumerate() {
                            *dst.add(i * 2) = s;
                            *dst.add(i * 2 + 1) = c;
                        }
                    }
                }
            }

            self.ensure_open_encoder()?;
            let rt = self.rt;
            let h4_a = &*self.sc.h4_a.as_ref().ok_or(CoreError::InvalidLayout("h4_a"))?.buf;
            let h4_b = &*self.sc.h4_b.as_ref().ok_or(CoreError::InvalidLayout("h4_b"))?.buf;
            let h4_cur = if self.h4_flip { h4_b } else { h4_a };
            let m_buf = &*self.sc.m_buf.as_ref().ok_or(CoreError::InvalidLayout("m_buf"))?.buf;
            let attn_c = &*self.sc.attn_c.as_ref().ok_or(CoreError::InvalidLayout("attn_c"))?.buf;
            let ffn_c = &*self.sc.ffn_c.as_ref().ok_or(CoreError::InvalidLayout("ffn_c"))?.buf;
            let x_buf = &*self.sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
            let x_q_buf = &*self.sc.x_q.as_ref().ok_or(CoreError::InvalidLayout("x_q"))?.buf;
            let y_buf = &*self.sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
            let mid_buf = &*self.sc.mid.as_ref().ok_or(CoreError::InvalidLayout("mid"))?.buf;
            let mid_q_buf = &*self.sc.mid_q.as_ref().ok_or(CoreError::InvalidLayout("mid_q"))?.buf;
            let q_out_buf = &*self.sc.q_out.as_ref().ok_or(CoreError::InvalidLayout("q_out"))?.buf;
            let kv_raw_buf = &*self.sc.kv_raw.as_ref().ok_or(CoreError::InvalidLayout("kv_raw"))?.buf;
            let new_kv_buf = &*self.sc.new_kv.as_ref().ok_or(CoreError::InvalidLayout("new_kv"))?.buf;
            let sincos_buf = &*self.sc.sincos.as_ref().ok_or(CoreError::InvalidLayout("sincos"))?.buf;
            let enc: &AnyObject = self.active_enc.as_deref().ok_or(CoreError::InvalidLayout("active_enc"))?;

            unsafe {
                let h4_cur_obj: &AnyObject = &*(core::ptr::from_ref(h4_cur).cast::<AnyObject>());
                let m_obj: &AnyObject = &*(core::ptr::from_ref(m_buf).cast::<AnyObject>());
                let attn_c_obj: &AnyObject = &*(core::ptr::from_ref(attn_c).cast::<AnyObject>());
                let ffn_c_obj: &AnyObject = &*(core::ptr::from_ref(ffn_c).cast::<AnyObject>());
                let x_obj: &AnyObject = &*(core::ptr::from_ref(x_buf).cast::<AnyObject>());
                let y_obj: &AnyObject = &*(core::ptr::from_ref(y_buf).cast::<AnyObject>());

                // 1. Attention HC + collapse & attn_norm -> x_buf.
                let hc_dot_p = Ds41BatchHcDotParams {
                    flat_len: flat_len as u32,
                    m_tokens: m_tok as u32,
                    _pad0: 0,
                    _pad1: 0,
                };
                let pso_hc_dot: &AnyObject = &*(core::ptr::from_ref(&*rt.pso_hc_dot).cast::<AnyObject>());
                let fn_attn_obj: &AnyObject = &*(core::ptr::from_ref(args.hc_attn_fn_w.mtl_buf()).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_hc_dot];
                let _: () = msg_send![enc, setBuffer: h4_cur_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: fn_attn_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: m_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&hc_dot_p).cast::<c_void>(), length: core::mem::size_of::<Ds41BatchHcDotParams>(), atIndex: 3usize];
                let _: () = msg_send![enc, dispatchThreadgroups: MtlSize { width: 25, height: m_tok, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }];

                let sk_attn_p = Ds41BatchHcSinkhornParams {
                    base: args.hc_attn_base,
                    scale: args.hc_attn_scale,
                    _pad: 0.0,
                };
                let pso_sk: &AnyObject = &*(core::ptr::from_ref(&*rt.pso_hc_sinkhorn).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_sk];
                let _: () = msg_send![enc, setBuffer: m_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: attn_c_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&sk_attn_p).cast::<c_void>(), length: core::mem::size_of::<Ds41BatchHcSinkhornParams>(), atIndex: 2usize];
                let _: () = msg_send![enc, dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }];

                let pre_p = Ds41BatchHcPreNormParams {
                    dim: dim as u32,
                    eps: args.rms_eps as f32,
                    pre_stride: 32,
                    m_tokens: m_tok as u32,
                };
                let pso_pre: &AnyObject = &*(core::ptr::from_ref(&*rt.pso_hc_pre_norm).cast::<AnyObject>());
                let anorm_obj: &AnyObject = &*(core::ptr::from_ref(args.attn_norm.mtl_buf()).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_pre];
                let _: () = msg_send![enc, setBuffer: h4_cur_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: ffn_c_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: anorm_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: x_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&pre_p).cast::<c_void>(), length: core::mem::size_of::<Ds41BatchHcPreNormParams>(), atIndex: 4usize];
                let _: () = msg_send![enc, dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }];

                // 2. QKV projections (`wq_a`, `wkv`, `q_norm`, `wq_b`) + RoPE + `kv_norm_rope_aq`.
                let need_x_aq = args.wq_a.needs_fp8_act_quant()
                    || args.wkv.needs_fp8_act_quant()
                    || pre.comp_wkv.is_some_and(|(w, _)| w.needs_fp8_act_quant())
                    || pre.comp_wgate.is_some_and(|(w, _)| w.needs_fp8_act_quant())
                    || pre.idx_weights_proj.is_some_and(|(w, _)| w.needs_fp8_act_quant());
                if need_x_aq {
                    encode_batch_act_quant(enc, rt, x_buf, 0, x_q_buf, 0, dim, dim, m_tok);
                }
                let x_a = if args.wq_a.needs_fp8_act_quant() { x_q_buf } else { x_buf };
                let x_kv = if args.wkv.needs_fp8_act_quant() { x_q_buf } else { x_buf };
                encode_batch_linear(enc, rt, args.wq_a, x_a, 0, dim, y_buf, 0, q_rank, m_tok, full_mask, true);
                encode_batch_linear(enc, rt, args.wkv, x_kv, 0, dim, kv_raw_buf, 0, args.head_dim, m_tok, full_mask, true);

                let pso_rms: &AnyObject = &*(core::ptr::from_ref(&*rt.pso_rmsnorm).cast::<AnyObject>());
                let qn_obj: &AnyObject = &*(core::ptr::from_ref(args.q_norm.mtl_buf()).cast::<AnyObject>());
                let mid_obj: &AnyObject = &*(core::ptr::from_ref(mid_buf).cast::<AnyObject>());
                let rms_p = Ds41BatchRmsNormParams {
                    len: q_rank as u32,
                    stride: q_rank as u32,
                    eps: args.rms_eps as f32,
                    m_tokens: m_tok as u32,
                };
                let _: () = msg_send![enc, setComputePipelineState: pso_rms];
                let _: () = msg_send![enc, setBuffer: y_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: qn_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: mid_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&rms_p).cast::<c_void>(), length: core::mem::size_of::<Ds41BatchRmsNormParams>(), atIndex: 3usize];
                let _: () = msg_send![enc, dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }];

                let need_mid_aq = args.wq_b.needs_fp8_act_quant()
                    || pre.idx_wq_b.is_some_and(|(w, _)| w.needs_fp8_act_quant());
                if need_mid_aq {
                    encode_batch_act_quant(enc, rt, mid_buf, 0, mid_q_buf, 0, q_rank, q_rank, m_tok);
                }
                let x_b = if args.wq_b.needs_fp8_act_quant() { mid_q_buf } else { mid_buf };
                encode_batch_linear(enc, rt, args.wq_b, x_b, 0, q_rank, q_out_buf, 0, o_flat_len, m_tok, full_mask, true);

                let q_out_obj: &AnyObject = &*(core::ptr::from_ref(q_out_buf).cast::<AnyObject>());
                let sc_obj: &AnyObject = &*(core::ptr::from_ref(sincos_buf).cast::<AnyObject>());
                let rope_p = Ds41BatchRopeParams {
                    n_heads: args.n_heads as u32,
                    head_dim: args.head_dim as u32,
                    half_rd: args.half_rd as u32,
                    q_stride: o_flat_len as u32,
                    m_tokens: m_tok as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let pso_rope: &AnyObject = &*(core::ptr::from_ref(&*rt.pso_rope_heads).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_rope];
                let _: () = msg_send![enc, setBuffer: q_out_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: sc_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&rope_p).cast::<c_void>(), length: core::mem::size_of::<Ds41BatchRopeParams>(), atIndex: 2usize];
                let _: () = msg_send![enc, dispatchThreadgroups: MtlSize { width: args.n_heads, height: m_tok, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }];

                let kv_raw_obj: &AnyObject = &*(core::ptr::from_ref(kv_raw_buf).cast::<AnyObject>());
                let kvn_obj: &AnyObject = &*(core::ptr::from_ref(args.kv_norm.mtl_buf()).cast::<AnyObject>());
                let new_kv_obj: &AnyObject = &*(core::ptr::from_ref(new_kv_buf).cast::<AnyObject>());
                let kvw_p = Ds41BatchKvWriteParams {
                    head_dim: args.head_dim as u32,
                    half_rd: args.half_rd as u32,
                    m_tokens: m_tok as u32,
                    eps: args.rms_eps as f32,
                };
                let pso_kvw: &AnyObject = &*(core::ptr::from_ref(&*rt.pso_kv_write).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_kvw];
                let _: () = msg_send![enc, setBuffer: kv_raw_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: kvn_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: sc_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: new_kv_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&kvw_p).cast::<c_void>(), length: core::mem::size_of::<Ds41BatchKvWriteParams>(), atIndex: 4usize];
                let _: () = msg_send![enc, dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }];

                // 3. Fused optional compressor & indexer linear projections into `y_buf` (after `q_norm`!).
                if let (Some((w, rb)), Some((off, rows))) = (pre.comp_wkv, off_comp_kv) {
                    let src = if w.needs_fp8_act_quant() { x_q_buf } else { x_buf };
                    encode_batch_linear(enc, rt, w, src, 0, dim, y_buf, off * 4, rows, m_tok, full_mask, rb);
                }
                if let (Some((w, rb)), Some((off, rows))) = (pre.comp_wgate, off_comp_gate) {
                    let src = if w.needs_fp8_act_quant() { x_q_buf } else { x_buf };
                    encode_batch_linear(enc, rt, w, src, 0, dim, y_buf, off * 4, rows, m_tok, full_mask, rb);
                }
                if let (Some((w, rb)), Some((off, rows))) = (pre.idx_weights_proj, off_idx_w) {
                    let src = if w.needs_fp8_act_quant() { x_q_buf } else { x_buf };
                    encode_batch_linear(enc, rt, w, src, 0, dim, y_buf, off * 4, rows, m_tok, full_mask, rb);
                }
                if let (Some((w, rb)), Some((off, rows))) = (pre.idx_wq_b, off_idx_q) {
                    let src = if w.needs_fp8_act_quant() { mid_q_buf } else { mid_buf };
                    encode_batch_linear(enc, rt, w, src, 0, q_rank, y_buf, off * 4, rows, m_tok, full_mask, rb);
                }
            }

            self.commit_and_wait()?;
            let x_buf = &*self.sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
            let mid_buf = &*self.sc.mid.as_ref().ok_or(CoreError::InvalidLayout("mid"))?.buf;
            let y_buf = &*self.sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
            let raw_x = unsafe { read_f32(x_buf, m_tok * dim) };
            let raw_qr = unsafe { read_f32(mid_buf, m_tok * q_rank) };
            let raw_y = if cursor > 0 {
                unsafe { read_f32(y_buf, cursor) }
            } else {
                Vec::new()
            };
            let split_rows = |src: &[f32], stride: usize| -> Vec<Vec<f32>> {
                (0..m_tok)
                    .map(|m| src[m * stride..(m + 1) * stride].to_vec())
                    .collect()
            };
            Ok(Ds41VerifySourcePrecompOut {
                xs: split_rows(&raw_x, dim),
                qrs: split_rows(&raw_qr, q_rank),
                comp_kvs: off_comp_kv.map(|(off, rows)| split_rows(&raw_y[off..off + m_tok * rows], rows)),
                comp_gates: off_comp_gate.map(|(off, rows)| split_rows(&raw_y[off..off + m_tok * rows], rows)),
                idx_w_proj: off_idx_w.map(|(off, rows)| split_rows(&raw_y[off..off + m_tok * rows], rows)),
                idx_q: off_idx_q.map(|(off, rows)| split_rows(&raw_y[off..off + m_tok * rows], rows)),
            })
        }

        /// Phase 2E Stage 2 for `kv_source`/`index_source` layers: resumes directly from GPU-resident
        /// `q_out`, `new_kv`, `h4_cur`, `attn_c` -> runs `SparseAttn64H -> KV Commit -> wo_ab ->
        /// HC_post -> HC_ffn -> Gate+TopK+Dedup`, ready for overlapped `encode_layer_moe_dedup_and_hc_post`!
        #[allow(clippy::too_many_lines)]
        pub fn run_layer_post_qkv_through_gate_dedup(
            &mut self,
            args: &Ds41VerifyLayerAttnArgs<'_>,
        ) -> CoreResult<Ds41DedupRoutingBatch> {
            let m_tok = self.m_tokens;
            let dim = self.dim;
            let flat_len = dim * 4;
            let o_flat_len = args.n_heads * args.head_dim;
            let o_mid_len = args.o_groups * args.o_rank;
            let full_mask = if m_tok >= 8 {
                0xFF_u32
            } else {
                (1_u32 << m_tok) - 1
            };

            ScratchSlot::ensure(&mut self.sc.comp_idxs, &self.rt.device, args.comp_idxs_flat.len().max(16) * 4)?;
            {
                let ci_buf = &*self
                    .sc
                    .comp_idxs
                    .as_ref()
                    .ok_or(CoreError::InvalidLayout("comp_idxs"))?
                    .buf;
                if !args.comp_idxs_flat.is_empty() {
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            args.comp_idxs_flat.as_ptr(),
                            ci_buf.contents().as_ptr().cast::<i32>(),
                            args.comp_idxs_flat.len(),
                        );
                    }
                }
            }

            self.ensure_open_encoder()?;
            let rt = self.rt;
            let h4_a = &*self.sc.h4_a.as_ref().ok_or(CoreError::InvalidLayout("h4_a"))?.buf;
            let h4_b = &*self.sc.h4_b.as_ref().ok_or(CoreError::InvalidLayout("h4_b"))?.buf;
            let (h4_cur, h4_next) = if self.h4_flip { (h4_b, h4_a) } else { (h4_a, h4_b) };
            let m_buf = &*self.sc.m_buf.as_ref().ok_or(CoreError::InvalidLayout("m_buf"))?.buf;
            let attn_c = &*self.sc.attn_c.as_ref().ok_or(CoreError::InvalidLayout("attn_c"))?.buf;
            let ffn_c = &*self.sc.ffn_c.as_ref().ok_or(CoreError::InvalidLayout("ffn_c"))?.buf;
            let x_buf = &*self.sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
            let x_q_buf = &*self.sc.x_q.as_ref().ok_or(CoreError::InvalidLayout("x_q"))?.buf;
            let y_buf = &*self.sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
            let mid_buf = &*self.sc.mid.as_ref().ok_or(CoreError::InvalidLayout("mid"))?.buf;
            let mid_q_buf = &*self.sc.mid_q.as_ref().ok_or(CoreError::InvalidLayout("mid_q"))?.buf;
            let q_out_buf = &*self.sc.q_out.as_ref().ok_or(CoreError::InvalidLayout("q_out"))?.buf;
            let new_kv_buf = &*self.sc.new_kv.as_ref().ok_or(CoreError::InvalidLayout("new_kv"))?.buf;
            let o_flat_buf = &*self.sc.o_flat.as_ref().ok_or(CoreError::InvalidLayout("o_flat"))?.buf;
            let o_flat_q_buf = &*self.sc.o_flat_q.as_ref().ok_or(CoreError::InvalidLayout("o_flat_q"))?.buf;
            let sincos_buf = &*self.sc.sincos.as_ref().ok_or(CoreError::InvalidLayout("sincos"))?.buf;
            let comp_idxs_buf = &*self.sc.comp_idxs.as_ref().ok_or(CoreError::InvalidLayout("comp_idxs"))?.buf;
            let gate_raw_buf = &*self.sc.gate_raw.as_ref().ok_or(CoreError::InvalidLayout("gate_raw"))?.buf;
            let u_cnt_buf = &*self.sc.u_count.as_ref().ok_or(CoreError::InvalidLayout("u_count"))?.buf;
            let u_eid_buf = &*self.sc.u_eid.as_ref().ok_or(CoreError::InvalidLayout("u_eid"))?.buf;
            let u_mask_buf = &*self.sc.u_mask.as_ref().ok_or(CoreError::InvalidLayout("u_mask"))?.buf;
            let u_w_buf = &*self.sc.u_weight.as_ref().ok_or(CoreError::InvalidLayout("u_weight"))?.buf;
            let dummy_buf = &*self.sc.dummy.as_ref().ok_or(CoreError::InvalidLayout("dummy"))?.buf;
            let enc: &AnyObject = self.active_enc.as_deref().ok_or(CoreError::InvalidLayout("active_enc"))?;

            unsafe {
                let h4_cur_obj: &AnyObject = &*(core::ptr::from_ref(h4_cur).cast::<AnyObject>());
                let h4_next_obj: &AnyObject = &*(core::ptr::from_ref(h4_next).cast::<AnyObject>());
                let m_obj: &AnyObject = &*(core::ptr::from_ref(m_buf).cast::<AnyObject>());
                let attn_c_obj: &AnyObject = &*(core::ptr::from_ref(attn_c).cast::<AnyObject>());
                let ffn_c_obj: &AnyObject = &*(core::ptr::from_ref(ffn_c).cast::<AnyObject>());
                let x_obj: &AnyObject = &*(core::ptr::from_ref(x_buf).cast::<AnyObject>());
                let y_obj: &AnyObject = &*(core::ptr::from_ref(y_buf).cast::<AnyObject>());
                let q_out_obj: &AnyObject = &*(core::ptr::from_ref(q_out_buf).cast::<AnyObject>());
                let new_kv_obj: &AnyObject = &*(core::ptr::from_ref(new_kv_buf).cast::<AnyObject>());
                let sc_obj: &AnyObject = &*(core::ptr::from_ref(sincos_buf).cast::<AnyObject>());
                let wkv_obj: &AnyObject = &*(core::ptr::from_ref(args.window_kv.mtl_buf()).cast::<AnyObject>());
                let cp_obj: &AnyObject = match args.comp_packed {
                    Some(b) => &*(core::ptr::from_ref(b.mtl_buf()).cast::<AnyObject>()),
                    None => &*(core::ptr::from_ref(dummy_buf).cast::<AnyObject>()),
                };
                let cs_obj: &AnyObject = match args.comp_scales {
                    Some(b) => &*(core::ptr::from_ref(b.mtl_buf()).cast::<AnyObject>()),
                    None => &*(core::ptr::from_ref(dummy_buf).cast::<AnyObject>()),
                };
                let ci_obj: &AnyObject = &*(core::ptr::from_ref(comp_idxs_buf).cast::<AnyObject>());
                let sink_obj: &AnyObject = &*(core::ptr::from_ref(args.attn_sink.mtl_buf()).cast::<AnyObject>());
                let oflat_obj: &AnyObject = &*(core::ptr::from_ref(o_flat_buf).cast::<AnyObject>());

                // 4. Causal 64-head Sparse Attention over WindowKv + NewKv + 1M FP4 CompKv.
                let sa_p = Ds41BatchSparseAttnParams {
                    n_heads: args.n_heads as u32,
                    head_dim: args.head_dim as u32,
                    win_size: args.win_size as u32,
                    start_pos: args.start_pos as u32,
                    m_tokens: m_tok as u32,
                    n_comp: args.n_comp as u32,
                    comp_stride: args.comp_stride as u32,
                    comp_offset: args.comp_offset,
                    comp_len: args.comp_len as u32,
                    half_rd: args.half_rd as u32,
                    scale: (args.head_dim as f32).sqrt().recip(),
                    bidir_mode: 0,
                };
                let pso_sa: &AnyObject = &*(core::ptr::from_ref(&*rt.pso_sparse_attn).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_sa];
                let _: () = msg_send![enc, setBuffer: q_out_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: wkv_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: new_kv_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: cp_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![enc, setBuffer: cs_obj, offset: 0usize, atIndex: 4usize];
                let _: () = msg_send![enc, setBuffer: ci_obj, offset: 0usize, atIndex: 5usize];
                let _: () = msg_send![enc, setBuffer: sink_obj, offset: 0usize, atIndex: 6usize];
                let _: () = msg_send![enc, setBuffer: sc_obj, offset: 0usize, atIndex: 7usize];
                let _: () = msg_send![enc, setBuffer: oflat_obj, offset: 0usize, atIndex: 8usize];
                let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&sa_p).cast::<c_void>(), length: core::mem::size_of::<Ds41BatchSparseAttnParams>(), atIndex: 9usize];
                let _: () = msg_send![enc, dispatchThreadgroups: MtlSize { width: args.n_heads, height: m_tok, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }];

                // 5. Commit NewKv into WindowKv ring.
                let kvc_p = Ds41BatchKvCommitParams {
                    head_dim: args.head_dim as u32,
                    win_size: args.win_size as u32,
                    start_pos: args.start_pos as u32,
                    m_tokens: m_tok as u32,
                };
                let pso_kvc: &AnyObject = &*(core::ptr::from_ref(&*rt.pso_kv_commit).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_kvc];
                let _: () = msg_send![enc, setBuffer: new_kv_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: wkv_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&kvc_p).cast::<c_void>(), length: core::mem::size_of::<Ds41BatchKvCommitParams>(), atIndex: 2usize];
                let _: () = msg_send![enc, dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }];

                // 6. act_quant(o_flat) -> wo_a -> wo_b -> y_buf.
                encode_batch_act_quant(enc, rt, o_flat_buf, 0, o_flat_q_buf, 0, o_flat_len, o_flat_len, m_tok);
                encode_batch_wo_a(enc, rt, args.wo_a, args.o_groups, args.o_rank, args.group_in, m_tok, o_flat_len, o_mid_len, o_flat_q_buf, mid_buf)?;
                let active_mid = if args.wo_b.needs_fp8_act_quant() {
                    encode_batch_act_quant(enc, rt, mid_buf, 0, mid_q_buf, 0, o_mid_len, o_mid_len, m_tok);
                    mid_q_buf
                } else {
                    mid_buf
                };
                encode_batch_linear(enc, rt, args.wo_b, active_mid, 0, o_mid_len, y_buf, 0, dim, m_tok, full_mask, true);

                // 7. hc_post_comb_bf16(h4_cur, y_buf, attn_c -> h4_next).
                let hc_post_p = Ds41BatchHcPostParams {
                    dim: dim as u32,
                    m_tokens: m_tok as u32,
                    _pad0: 0,
                    _pad1: 0,
                };
                let pso_post: &AnyObject = &*(core::ptr::from_ref(&*rt.pso_hc_post).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_post];
                let _: () = msg_send![enc, setBuffer: h4_cur_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: y_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: attn_c_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: h4_next_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&hc_post_p).cast::<c_void>(), length: core::mem::size_of::<Ds41BatchHcPostParams>(), atIndex: 4usize];
                let _: () = msg_send![enc, dispatchThreadgroups: MtlSize { width: dim.div_ceil(256), height: m_tok, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }];

                // 8. FFN HC + collapse & ffn_norm -> x_buf.
                let hc_dot_p = Ds41BatchHcDotParams {
                    flat_len: flat_len as u32,
                    m_tokens: m_tok as u32,
                    _pad0: 0,
                    _pad1: 0,
                };
                let pso_hc_dot: &AnyObject = &*(core::ptr::from_ref(&*rt.pso_hc_dot).cast::<AnyObject>());
                let fn_ffn_obj: &AnyObject = &*(core::ptr::from_ref(args.hc_ffn_fn_w.mtl_buf()).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_hc_dot];
                let _: () = msg_send![enc, setBuffer: h4_next_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: fn_ffn_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: m_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&hc_dot_p).cast::<c_void>(), length: core::mem::size_of::<Ds41BatchHcDotParams>(), atIndex: 3usize];
                let _: () = msg_send![enc, dispatchThreadgroups: MtlSize { width: 25, height: m_tok, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }];

                let sk_ffn_p = Ds41BatchHcSinkhornParams {
                    base: args.hc_ffn_base,
                    scale: args.hc_ffn_scale,
                    _pad: 0.0,
                };
                let pso_sk: &AnyObject = &*(core::ptr::from_ref(&*rt.pso_hc_sinkhorn).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_sk];
                let _: () = msg_send![enc, setBuffer: m_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: ffn_c_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&sk_ffn_p).cast::<c_void>(), length: core::mem::size_of::<Ds41BatchHcSinkhornParams>(), atIndex: 2usize];
                let _: () = msg_send![enc, dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }];

                let pre_p = Ds41BatchHcPreNormParams {
                    dim: dim as u32,
                    eps: args.rms_eps as f32,
                    pre_stride: 32,
                    m_tokens: m_tok as u32,
                };
                let pso_pre: &AnyObject = &*(core::ptr::from_ref(&*rt.pso_hc_pre_norm).cast::<AnyObject>());
                let fnorm_obj: &AnyObject = &*(core::ptr::from_ref(args.ffn_norm.mtl_buf()).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_pre];
                let _: () = msg_send![enc, setBuffer: h4_next_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: attn_c_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: fnorm_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: x_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&pre_p).cast::<c_void>(), length: core::mem::size_of::<Ds41BatchHcPreNormParams>(), atIndex: 4usize];
                let _: () = msg_send![enc, dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }];

                // 9. Gate GEMM + GPU Multi-Token Top-K Expert Deduplication!
                let x_g = if args.gate_weight.needs_fp8_act_quant() {
                    encode_batch_act_quant(enc, rt, x_buf, 0, x_q_buf, 0, dim, dim, m_tok);
                    x_q_buf
                } else {
                    x_buf
                };
                encode_batch_linear(enc, rt, args.gate_weight, x_g, 0, dim, gate_raw_buf, 0, args.n_experts, m_tok, full_mask, false);

                let gate_raw_obj: &AnyObject = &*(core::ptr::from_ref(gate_raw_buf).cast::<AnyObject>());
                let gbias_obj: &AnyObject = &*(core::ptr::from_ref(args.gate_bias.mtl_buf()).cast::<AnyObject>());
                let u_cnt_obj: &AnyObject = &*(core::ptr::from_ref(u_cnt_buf).cast::<AnyObject>());
                let u_eid_obj: &AnyObject = &*(core::ptr::from_ref(u_eid_buf).cast::<AnyObject>());
                let u_mask_obj: &AnyObject = &*(core::ptr::from_ref(u_mask_buf).cast::<AnyObject>());
                let u_w_obj: &AnyObject = &*(core::ptr::from_ref(u_w_buf).cast::<AnyObject>());
                let gd_p = Ds41BatchGateDedupParams {
                    n_experts: args.n_experts as u32,
                    top_k: args.top_k as u32,
                    m_tokens: m_tok as u32,
                    inv_temp: args.gate_inv_temp,
                    routed_scaling: args.routed_scaling,
                    scoring_mode: args.scoring_mode,
                    norm_topk_prob: u32::from(args.norm_topk_prob),
                    _pad: 0,
                };
                let pso_gd: &AnyObject = &*(core::ptr::from_ref(&*rt.pso_gate_dedup).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_gd];
                let _: () = msg_send![enc, setBuffer: gate_raw_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: gbias_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: u_cnt_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: u_eid_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![enc, setBuffer: u_mask_obj, offset: 0usize, atIndex: 4usize];
                let _: () = msg_send![enc, setBuffer: u_w_obj, offset: 0usize, atIndex: 5usize];
                let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&gd_p).cast::<c_void>(), length: core::mem::size_of::<Ds41BatchGateDedupParams>(), atIndex: 6usize];
                let _: () = msg_send![enc, dispatchThreadgroups: MtlSize { width: 1, height: 1, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 32, height: 8, depth: 1 }];
            }

            self.h4_flip = !self.h4_flip;
            self.commit_and_wait()?;

            let u_cnt_buf = &*self.sc.u_count.as_ref().ok_or(CoreError::InvalidLayout("u_count"))?.buf;
            let u_eid_buf = &*self.sc.u_eid.as_ref().ok_or(CoreError::InvalidLayout("u_eid"))?.buf;
            let u_mask_buf = &*self.sc.u_mask.as_ref().ok_or(CoreError::InvalidLayout("u_mask"))?.buf;
            let u_w_buf = &*self.sc.u_weight.as_ref().ok_or(CoreError::InvalidLayout("u_weight"))?.buf;
            let u_cnt = unsafe { *u_cnt_buf.contents().as_ptr().cast::<u32>() } as usize;
            let mut unique_expert_ids = Vec::with_capacity(u_cnt);
            let mut unique_masks = Vec::with_capacity(u_cnt);
            let mut unique_weights = Vec::with_capacity(u_cnt);
            unsafe {
                let eid_p = u_eid_buf.contents().as_ptr().cast::<u32>();
                let mask_p = u_mask_buf.contents().as_ptr().cast::<u32>();
                let w_p = u_w_buf.contents().as_ptr().cast::<f32>();
                for u in 0..u_cnt {
                    unique_expert_ids.push(*eid_p.add(u) as usize);
                    unique_masks.push(*mask_p.add(u));
                    let mut w8 = [0.0_f32; 8];
                    core::ptr::copy_nonoverlapping(w_p.add(u * 8), w8.as_mut_ptr(), 8);
                    unique_weights.push(w8);
                }
            }
            Ok(Ds41DedupRoutingBatch {
                unique_expert_ids,
                unique_masks,
                unique_weights,
            })
        }

        /// Encodes deduplicated multi-token MoE (`unique_routed` + `shared`) + `hc_post_comb_bf16`
        /// onto an open command buffer **WITHOUT waiting**, overlapping with Layer `L+1`!
        pub fn encode_layer_moe_dedup_and_hc_post(
            &mut self,
            unique_routed: &[Ds41DedupExpertDispatch<'_>],
            shared: Ds41ResidentExpertRef<'_>,
            swiglu_limit: f32,
        ) -> CoreResult<()> {
            let conc_enc = self.open_concurrent_encoder()?;
            let rt = self.rt;
            let m_tok = self.m_tokens;
            let dim = self.dim;
            let inter_stride = self.inter_stride;
            let n_unique = unique_routed.len();
            let full_mask = if m_tok >= 8 {
                0xFF_u32
            } else {
                (1_u32 << m_tok) - 1
            };
            let inter_slot_bytes = 8 * inter_stride * 4;
            let out_slot_bytes = 8 * dim * 4;

            let x_buf = &*self.sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
            let x_q_buf = &*self
                .sc
                .x_q
                .as_ref()
                .ok_or(CoreError::InvalidLayout("x_q"))?
                .buf;
            let gate_buf = &*self
                .sc
                .moe_gate
                .as_ref()
                .ok_or(CoreError::InvalidLayout("moe_gate"))?
                .buf;
            let up_buf = &*self
                .sc
                .moe_up
                .as_ref()
                .ok_or(CoreError::InvalidLayout("moe_up"))?
                .buf;
            let act_buf = &*self
                .sc
                .moe_act
                .as_ref()
                .ok_or(CoreError::InvalidLayout("moe_act"))?
                .buf;
            let outs_buf = &*self
                .sc
                .moe_outs
                .as_ref()
                .ok_or(CoreError::InvalidLayout("moe_outs"))?
                .buf;
            let u_mask_buf = &*self
                .sc
                .u_mask
                .as_ref()
                .ok_or(CoreError::InvalidLayout("u_mask"))?
                .buf;
            let moe_y_buf = &*self.sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
            let ffn_c = &*self
                .sc
                .ffn_c
                .as_ref()
                .ok_or(CoreError::InvalidLayout("ffn_c"))?
                .buf;
            let h4_a = &*self
                .sc
                .h4_a
                .as_ref()
                .ok_or(CoreError::InvalidLayout("h4_a"))?
                .buf;
            let h4_b = &*self
                .sc
                .h4_b
                .as_ref()
                .ok_or(CoreError::InvalidLayout("h4_b"))?
                .buf;
            let (h4_cur, h4_next) = if self.h4_flip {
                (h4_b, h4_a)
            } else {
                (h4_a, h4_b)
            };
            let enc: &AnyObject = &conc_enc;

            unsafe {
                let any_needs_aq = shared.w1.needs_fp8_act_quant()
                    || shared.w3.needs_fp8_act_quant()
                    || unique_routed
                        .iter()
                        .any(|e| e.w1.needs_fp8_act_quant() || e.w3.needs_fp8_act_quant());
                if any_needs_aq {
                    encode_batch_act_quant(enc, rt, x_buf, 0, x_q_buf, 0, dim, dim, m_tok);
                    let _: () = msg_send![enc, memoryBarrierWithScope: 1_usize];
                }

                // Phase 1: ALL 20+1 unique `w1` + `w3` GEMMs execute CONCURRENTLY across all 40 GPU cores!
                for (slot, exp) in unique_routed.iter().enumerate() {
                    let off = slot * inter_slot_bytes;
                    let x1 = if exp.w1.needs_fp8_act_quant() {
                        x_q_buf
                    } else {
                        x_buf
                    };
                    let x3 = if exp.w3.needs_fp8_act_quant() {
                        x_q_buf
                    } else {
                        x_buf
                    };
                    encode_batch_linear(
                        enc,
                        rt,
                        exp.w1,
                        x1,
                        0,
                        dim,
                        gate_buf,
                        off,
                        inter_stride,
                        m_tok,
                        exp.token_mask,
                        true,
                    );
                    encode_batch_linear(
                        enc,
                        rt,
                        exp.w3,
                        x3,
                        0,
                        dim,
                        up_buf,
                        off,
                        inter_stride,
                        m_tok,
                        exp.token_mask,
                        true,
                    );
                }
                {
                    let off = n_unique * inter_slot_bytes;
                    let x1 = if shared.w1.needs_fp8_act_quant() {
                        x_q_buf
                    } else {
                        x_buf
                    };
                    let x3 = if shared.w3.needs_fp8_act_quant() {
                        x_q_buf
                    } else {
                        x_buf
                    };
                    encode_batch_linear(
                        enc,
                        rt,
                        shared.w1,
                        x1,
                        0,
                        dim,
                        gate_buf,
                        off,
                        inter_stride,
                        m_tok,
                        full_mask,
                        true,
                    );
                    encode_batch_linear(
                        enc,
                        rt,
                        shared.w3,
                        x3,
                        0,
                        dim,
                        up_buf,
                        off,
                        inter_stride,
                        m_tok,
                        full_mask,
                        true,
                    );
                }
                let _: () = msg_send![enc, memoryBarrierWithScope: 1_usize];

                // Phase 2: ALL 20+1 masked SwiGLU + optional FP8 act_quant execute CONCURRENTLY!
                let gate_obj: &AnyObject = &*(core::ptr::from_ref(gate_buf).cast::<AnyObject>());
                let up_obj: &AnyObject = &*(core::ptr::from_ref(up_buf).cast::<AnyObject>());
                let act_obj: &AnyObject = &*(core::ptr::from_ref(act_buf).cast::<AnyObject>());
                let pso_sg: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_swiglu_masked).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_sg];
                for (slot, exp) in unique_routed.iter().enumerate() {
                    let off = slot * inter_slot_bytes;
                    let ilen = exp.w1.rows();
                    let sg_p = Ds41BatchSwiGluParams {
                        len: ilen as u32,
                        stride: inter_stride as u32,
                        token_mask: exp.token_mask,
                        limit: swiglu_limit,
                        do_act_quant: u32::from(exp.w2.needs_fp8_act_quant()),
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                        route_weights: exp.route_weights,
                    };
                    let _: () = msg_send![enc, setBuffer: gate_obj, offset: off, atIndex: 0usize];
                    let _: () = msg_send![enc, setBuffer: up_obj, offset: off, atIndex: 1usize];
                    let _: () = msg_send![enc, setBuffer: act_obj, offset: off, atIndex: 2usize];
                    let _: () = msg_send![
                        enc,
                        setBytes: core::ptr::from_ref(&sg_p).cast::<c_void>(),
                        length: core::mem::size_of::<Ds41BatchSwiGluParams>(),
                        atIndex: 3usize
                    ];
                    let _: () = msg_send![
                        enc,
                        dispatchThreadgroups: MtlSize { width: ilen.div_ceil(32), height: m_tok, depth: 1 },
                        threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
                    ];
                }
                {
                    let off = n_unique * inter_slot_bytes;
                    let ilen = shared.w1.rows();
                    let sg_p = Ds41BatchSwiGluParams {
                        len: ilen as u32,
                        stride: inter_stride as u32,
                        token_mask: full_mask,
                        limit: swiglu_limit,
                        do_act_quant: u32::from(shared.w2.needs_fp8_act_quant()),
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                        route_weights: [1.0; 8],
                    };
                    let _: () = msg_send![enc, setBuffer: gate_obj, offset: off, atIndex: 0usize];
                    let _: () = msg_send![enc, setBuffer: up_obj, offset: off, atIndex: 1usize];
                    let _: () = msg_send![enc, setBuffer: act_obj, offset: off, atIndex: 2usize];
                    let _: () = msg_send![
                        enc,
                        setBytes: core::ptr::from_ref(&sg_p).cast::<c_void>(),
                        length: core::mem::size_of::<Ds41BatchSwiGluParams>(),
                        atIndex: 3usize
                    ];
                    let _: () = msg_send![
                        enc,
                        dispatchThreadgroups: MtlSize { width: ilen.div_ceil(32), height: m_tok, depth: 1 },
                        threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
                    ];
                }
                let _: () = msg_send![enc, memoryBarrierWithScope: 1_usize];

                // Phase 3: ALL 20+1 unique `w2` GEMMs execute CONCURRENTLY!
                for (slot, exp) in unique_routed.iter().enumerate() {
                    let act_off = slot * inter_slot_bytes;
                    let out_off = slot * out_slot_bytes;
                    encode_batch_linear(
                        enc,
                        rt,
                        exp.w2,
                        act_buf,
                        act_off,
                        inter_stride,
                        outs_buf,
                        out_off,
                        dim,
                        m_tok,
                        exp.token_mask,
                        true,
                    );
                }
                {
                    let act_off = n_unique * inter_slot_bytes;
                    let out_off = n_unique * out_slot_bytes;
                    encode_batch_linear(
                        enc,
                        rt,
                        shared.w2,
                        act_buf,
                        act_off,
                        inter_stride,
                        outs_buf,
                        out_off,
                        dim,
                        m_tok,
                        full_mask,
                        true,
                    );
                }
                let _: () = msg_send![enc, memoryBarrierWithScope: 1_usize];

                // Phase 4: Deduplicated MoE accumulate -> `moe_y_buf[M, dim]`.
                let outs_obj: &AnyObject = &*(core::ptr::from_ref(outs_buf).cast::<AnyObject>());
                let um_obj: &AnyObject = &*(core::ptr::from_ref(u_mask_buf).cast::<AnyObject>());
                let y_obj: &AnyObject = &*(core::ptr::from_ref(moe_y_buf).cast::<AnyObject>());
                let acc_p = Ds41BatchMoeAccumParams {
                    dim: dim as u32,
                    n_unique: n_unique as u32,
                    m_tokens: m_tok as u32,
                    _pad: 0,
                };
                let pso_acc: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_moe_accum_dedup).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_acc];
                let _: () = msg_send![enc, setBuffer: outs_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: um_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: y_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&acc_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41BatchMoeAccumParams>(),
                    atIndex: 3usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: dim.div_ceil(256), height: m_tok, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                ];
                let _: () = msg_send![enc, memoryBarrierWithScope: 1_usize];

                // Phase 5: `hc_post_comb_bf16(h4_cur, moe_y_buf, ffn_c -> h4_next)`.
                let hc_post_p = Ds41BatchHcPostParams {
                    dim: dim as u32,
                    m_tokens: m_tok as u32,
                    _pad0: 0,
                    _pad1: 0,
                };
                let pso_post: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_hc_post).cast::<AnyObject>());
                let h4_cur_obj: &AnyObject = &*(core::ptr::from_ref(h4_cur).cast::<AnyObject>());
                let h4_next_obj: &AnyObject = &*(core::ptr::from_ref(h4_next).cast::<AnyObject>());
                let ffn_c_obj: &AnyObject = &*(core::ptr::from_ref(ffn_c).cast::<AnyObject>());
                let _: () = msg_send![enc, setComputePipelineState: pso_post];
                let _: () = msg_send![enc, setBuffer: h4_cur_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: y_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: ffn_c_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: h4_next_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&hc_post_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41BatchHcPostParams>(),
                    atIndex: 4usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: dim.div_ceil(256), height: m_tok, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                ];
                // End the concurrent encoder while keeping `active_cmd` open so Layer L+1 appends cleanly!
                let _: () = msg_send![enc, endEncoding];
            }

            self.h4_flip = !self.h4_flip;
            Ok(())
        }

        /// Commits pending GPU work and reads back `(h_streams[M][4*D], pre_mixes[M])`.
        #[allow(clippy::type_complexity)]
        pub fn sync_read_state(&mut self) -> CoreResult<(Vec<Vec<f32>>, Vec<[f32; 4]>)> {
            self.commit_and_wait()?;
            let h4_cur = if self.h4_flip {
                &*self
                    .sc
                    .h4_b
                    .as_ref()
                    .ok_or(CoreError::InvalidLayout("h4_b"))?
                    .buf
            } else {
                &*self
                    .sc
                    .h4_a
                    .as_ref()
                    .ok_or(CoreError::InvalidLayout("h4_a"))?
                    .buf
            };
            let ffn_c = &*self
                .sc
                .ffn_c
                .as_ref()
                .ok_or(CoreError::InvalidLayout("ffn_c"))?
                .buf;
            let flat_len = self.dim * 4;
            let raw_h4 = unsafe { read_f32(h4_cur, self.m_tokens * flat_len) };
            let raw_pm = unsafe { read_f32(ffn_c, self.m_tokens * 32) };
            let mut h_out = Vec::with_capacity(self.m_tokens);
            let mut pm_out = Vec::with_capacity(self.m_tokens);
            for m in 0..self.m_tokens {
                h_out.push(raw_h4[m * flat_len..(m + 1) * flat_len].to_vec());
                let mut pm = [0.0_f32; 4];
                pm.copy_from_slice(&raw_pm[m * 32..m * 32 + 4]);
                pm_out.push(pm);
            }
            Ok((h_out, pm_out))
        }

        /// Fuses final 4-stream collapse + `final_norm` + batched `M`-token `lm_head` directly
        /// onto the last layer's open command buffer (ZERO extra GPU sync, reading `lm_head` ONCE!).
        pub fn finish_with_final_norm_and_lm_head(
            mut self,
            final_norm: &Ds41SharedBuffer,
            rms_eps: f64,
            lm_head: Ds41ResidentLinearRef<'_>,
        ) -> CoreResult<Vec<Vec<f32>>> {
            let vocab = lm_head.rows();
            let m_tok = self.m_tokens;
            let dim = self.dim;
            let full_mask = if m_tok >= 8 {
                0xFF_u32
            } else {
                (1_u32 << m_tok) - 1
            };
            self.ensure_open_encoder()?;
            let rt = self.rt;
            let h4_cur = if self.h4_flip {
                &*self
                    .sc
                    .h4_b
                    .as_ref()
                    .ok_or(CoreError::InvalidLayout("h4_b"))?
                    .buf
            } else {
                &*self
                    .sc
                    .h4_a
                    .as_ref()
                    .ok_or(CoreError::InvalidLayout("h4_a"))?
                    .buf
            };
            let ffn_c = &*self
                .sc
                .ffn_c
                .as_ref()
                .ok_or(CoreError::InvalidLayout("ffn_c"))?
                .buf;
            let x_buf = &*self.sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
            let x_q_buf = &*self
                .sc
                .x_q
                .as_ref()
                .ok_or(CoreError::InvalidLayout("x_q"))?
                .buf;
            let y_buf = &*self.sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
            let enc: &AnyObject = self
                .active_enc
                .as_deref()
                .ok_or(CoreError::InvalidLayout("active_enc"))?;

            unsafe {
                let pso_pre: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_hc_pre_norm).cast::<AnyObject>());
                let h4_obj: &AnyObject = &*(core::ptr::from_ref(h4_cur).cast::<AnyObject>());
                let pre_obj: &AnyObject = &*(core::ptr::from_ref(ffn_c).cast::<AnyObject>());
                let fn_obj: &AnyObject =
                    &*(core::ptr::from_ref(final_norm.mtl_buf()).cast::<AnyObject>());
                let x_obj: &AnyObject = &*(core::ptr::from_ref(x_buf).cast::<AnyObject>());
                let pre_p = Ds41BatchHcPreNormParams {
                    dim: dim as u32,
                    eps: rms_eps as f32,
                    pre_stride: 32,
                    m_tokens: m_tok as u32,
                };
                let _: () = msg_send![enc, setComputePipelineState: pso_pre];
                let _: () = msg_send![enc, setBuffer: h4_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: pre_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: fn_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: x_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&pre_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41BatchHcPreNormParams>(),
                    atIndex: 4usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                ];

                let active_x = if lm_head.needs_fp8_act_quant() {
                    encode_batch_act_quant(enc, rt, x_buf, 0, x_q_buf, 0, dim, dim, m_tok);
                    x_q_buf
                } else {
                    x_buf
                };
                encode_batch_linear(
                    enc, rt, lm_head, active_x, 0, dim, y_buf, 0, vocab, m_tok, full_mask, false,
                );
            }

            self.commit_and_wait()?;
            let y_buf = &*self.sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
            let raw = unsafe { read_f32(y_buf, m_tok * vocab) };
            let mut out = Vec::with_capacity(m_tok);
            for m in 0..m_tok {
                out.push(raw[m * vocab..(m + 1) * vocab].to_vec());
            }
            Ok(out)
        }
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
mod imp {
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
}

pub use imp::{
    Ds41MetalVerifyPipe, gpu_ds41_batch_gemm, gpu_ds41_batch_gemm_group, gpu_ds41_batch_moe_dedup,
    gpu_ds41_batch_bidir_attn_wo_ab, gpu_ds41_batch_sparse_attn_wo_ab, gpu_ds41_metal4_nax_active,
};

#[cfg(all(test, any(target_os = "macos", target_os = "ios"), feature = "metal"))]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use crate::metal_ds41_gemv::gpu_ds41_resident_gemv;
    use tensvode_quant_codec::{Ih4Rate, decode_ih4_swar, encode_ih4_swar};

    #[test]
    fn metal_ds41_batch_gemm_nax_and_ih4_match_single_token_reference() {
        let nax = gpu_ds41_metal4_nax_active();
        eprintln!("DS41_METAL4_NAX_ACTIVE={nax}");
        let m_tokens = 6_usize;
        let rows = 96_usize;
        let cols = 256_usize;

        let x_flat: Vec<f32> = (0..m_tokens * cols)
            .map(|i| (((i * 29 + 7) % 101) as f32 - 50.0) * 0.02)
            .collect();

        // 1. BF16 (`tv_ds41_v_bf16_nax_gemm` on M5 Max!) vs M=1 `gpu_ds41_resident_gemv`.
        let w_bf16: Vec<u16> = (0..rows * cols)
            .map(|i| {
                let v = (((i * 17 + 3) % 61) as f32 - 30.0) * 0.015;
                (v.to_bits() >> 16) as u16
            })
            .collect();
        let w_buf = Ds41SharedBuffer::from_u16_slice(&w_bf16).unwrap();
        let w_ref = Ds41ResidentLinearRef::Bf16 {
            data: &w_buf,
            rows,
            cols,
        };
        let batch_y = gpu_ds41_batch_gemm(w_ref, &x_flat, m_tokens, false).unwrap();
        for m in 0..m_tokens {
            let ref_y =
                gpu_ds41_resident_gemv(w_ref, &x_flat[m * cols..(m + 1) * cols], false).unwrap();
            let max_d = batch_y[m * rows..(m + 1) * rows]
                .iter()
                .zip(ref_y.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_d < 5e-3,
                "BF16 batch GEMM (NAX={nax}) tok={m} max_d={max_d}"
            );
        }

        // 2. FP8 32x32 (`tv_ds41_v_fp8_32x32_nax_gemm` on M5 Max!) vs M=1 `gpu_ds41_resident_gemv`.
        let w_fp8: Vec<u8> = (0..rows * cols)
            .map(|i| match (i * 13 + 5) % 8 {
                0 => 0x38, // 1.0
                1 => 0xB8, // -1.0
                2 => 0x30, // 0.5
                3 => 0xB0, // -0.5
                4 => 0x40, // 2.0
                5 => 0xC0, // -2.0
                6 => 0x28, // 0.25
                _ => 0xA8, // -0.25
            })
            .collect();
        let s_fp8: Vec<u8> = vec![125_u8; rows.div_ceil(32) * cols.div_ceil(32)];
        let wf_buf = Ds41SharedBuffer::from_bytes(&w_fp8).unwrap();
        let sf_buf = Ds41SharedBuffer::from_bytes(&s_fp8).unwrap();
        let wf_ref = Ds41ResidentLinearRef::Fp8Block32 {
            weights: &wf_buf,
            scales: &sf_buf,
            rows,
            cols,
        };
        let batch_fp8 = gpu_ds41_batch_gemm(wf_ref, &x_flat, m_tokens, true).unwrap();
        for m in 0..m_tokens {
            let ref_y =
                gpu_ds41_resident_gemv(wf_ref, &x_flat[m * cols..(m + 1) * cols], true).unwrap();
            let max_d = batch_fp8[m * rows..(m + 1) * rows]
                .iter()
                .zip(ref_y.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_d < 5e-3,
                "FP8 batch GEMM (NAX={nax}) tok={m} max_d={max_d}"
            );
        }

        // 3. IH-4 SWAR across key production rates (`1.0`, `1.5`, `2.0`, `4.0`, `4.5 bpw`, `G=128` & `G=64`).
        let w_f32: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 23 + 11) % 73) as f32 - 36.0) * 0.01)
            .collect();
        for (rate, gs) in [
            (Ih4Rate::Bpw10, 128),
            (Ih4Rate::Bpw15, 128),
            (Ih4Rate::Bpw20, 64),
            (Ih4Rate::Bpw40, 64),
            (Ih4Rate::Bpw45, 64),
        ] {
            let mut all_words = Vec::new();
            let mut all_scales = Vec::new();
            let mut w_dec = vec![0.0_f32; rows * cols];
            for r in 0..rows {
                let enc = encode_ih4_swar(&w_f32[r * cols..(r + 1) * cols], rate, gs).unwrap();
                let dec = decode_ih4_swar(&enc).unwrap();
                w_dec[r * cols..(r + 1) * cols].copy_from_slice(&dec);
                all_words.extend_from_slice(&enc.swar_words);
                all_scales.extend_from_slice(&enc.scales_f16_le);
            }
            let sw_buf = Ds41SharedBuffer::from_u32_slice(&all_words).unwrap();
            let sc_buf = Ds41SharedBuffer::from_bytes(&all_scales).unwrap();
            let wi_ref = Ds41ResidentLinearRef::Ih4Swar {
                swar_words: &sw_buf,
                scales: &sc_buf,
                rows,
                cols,
                group_size: gs,
                bits_per_4: rate.bits_per_4(),
            };
            let batch_ih4 = gpu_ds41_batch_gemm(wi_ref, &x_flat, m_tokens, false).unwrap();
            let single_ih4 = gpu_ds41_batch_gemm(wi_ref, &x_flat[..cols], 1, false).unwrap();
            for m in 0..m_tokens {
                let xm = &x_flat[m * cols..(m + 1) * cols];
                let mut max_d = 0.0_f32;
                let mut max_d_1tok = 0.0_f32;
                for r in 0..rows {
                    let mut ref_v = 0.0_f64;
                    for c in 0..cols {
                        ref_v += f64::from(w_dec[r * cols + c]) * f64::from(xm[c]);
                    }
                    max_d = max_d.max((batch_ih4[m * rows + r] - ref_v as f32).abs());
                    if m == 0 {
                        max_d_1tok = max_d_1tok.max((single_ih4[r] - ref_v as f32).abs());
                    }
                }
                assert!(
                    max_d < 5e-3,
                    "IH-4 NAX batch GEMM (NAX={nax}) rate={rate:?} gs={gs} tok={m} max_d={max_d}"
                );
                if m == 0 {
                    assert!(
                        max_d_1tok < 1e-3,
                        "IH-4 1tok fast GEMV rate={rate:?} gs={gs} max_d={max_d_1tok}"
                    );
                }
            }
        }
    }
}
