//! `B = 256` full-FP32 hardware `simdgroup_float8x8` batched prompt prefill and GPU
//! expert-grouped MoE engine for `MetalResidentQwen4Session`.
//!
//! Processes tiles of up to 256 prompt tokens in one `MTLCommandBuffer` per tile, executing
//! 2D `(N/32, M/64)` dense `Q8_0`/`Q4_0`/`F32` GEMMs, grouping routed MoE tokens by expert on GPU
//! with 8-token micro-batches, running register-resident Conv1d and DeltaNet recurrence in one
//! dispatch, and parallelizing `half4` causal GQA attention across `(num_q_heads, M)` threadgroups.

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
pub(crate) mod imp {
    use core::ffi::c_void;

    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, ProtocolObject};
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLComputePipelineState, MTLDevice,
    };

    use crate::metal_gpu_exec::imp::{
        MtlSize, check_command_buffer_status, compile_library, compile_with_optional_metal4_nax,
        pipeline_from_library,
    };
    use crate::metal_qwen4_deltanet_chunk_msl::MSL_QWEN4_DELTANET_CHUNK_KERNELS;
    use crate::metal_qwen4_prefill_fa2_msl::MSL_QWEN4_PREFILL_FA2_KERNELS;
    use crate::metal_qwen4_prefill16_msl::msl_qwen4_prefill16_kernels;
    use crate::metal_qwen4_resident::imp::{
        GpuAttnLayer, GpuDeltaNetLayer, GpuFullAttnLayer, GpuHcWeights, GpuMoeLayer, GpuPleLayer,
        GpuQuantMatrix, MetalResidentQwen4Session, MtlBuf, MtlPso, alloc_zeroed_buf,
        memory_barrier, mtl_sz, write_shared_f32_at, zero_shared_f32_at,
    };
    use crate::metal_qwen4_resident_types::Qwen4QuantKind;
    use crate::metal_qwen4_resident_types::Qwen4ResidentConfig;
    use crate::metal_qwen4_resident_types::gpu_params::{
        Q4aHcParams, Q4aPleConvParams, Q4rGemvParams, Q4rMoeDownParams, Q4rMoeGateUpParams,
    };

    pub(crate) const PREFILL16_TILE_M: usize = 256;
    pub(crate) const PREFILL16_CHUNK_TOKENS: usize = 256;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4pGemm16Params {
        in_dim: u32,
        out_dim: u32,
        blocks_per_row: u32,
        m_tokens: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4pLoad16Params {
        hidden_size: u32,
        hc_count: u32,
        ple_dim: u32,
        tok_base: u32,
        m_tokens: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
        has_ple: [u32; 8],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4pHc16Params {
        hidden_size: u32,
        hc_count: u32,
        eps: f32,
        inv_hc: f32,
        m_tokens: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4pHcScale16Params {
        n_lo: u32,
        n_inj: u32,
        inv_hc: f32,
        m_tokens: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4pConv16Params {
        channels: u32,
        kernel_size: u32,
        hist_steps: u32,
        step_idx0: u32,
        m_tokens: u32,
        qkv_z_stride_elems: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4pDeltaNet16Params {
        num_k_heads: u32,
        num_v_heads: u32,
        k_dim: u32,
        v_dim: u32,
        conv_channels: u32,
        eps: f32,
        m_tokens: u32,
        qkv_z_stride_elems: u32,
        ba_stride_elems: u32,
        out_stride_elems: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4pGqa16Params {
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        pos0: u32,
        max_seq_len: u32,
        fused_q_gate: u32,
        eps: f32,
        rope_theta: f32,
        q_full_stride_elems: u32,
        kv_stride_elems: u32,
        q_stride_elems: u32,
        m_tokens: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4pRouter16Params {
        hidden_size: u32,
        num_experts: u32,
        top_k: u32,
        m_tokens: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4pVec16Params {
        count: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4pMoeGroupParams {
        m_tokens: u32,
        top_k: u32,
        num_experts: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4pMoeGateUpGroupParams {
        in_dim: u32,
        ffn_dim: u32,
        blocks_per_row: u32,
        top_k: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4pMoeDownGroupParams {
        in_dim: u32,
        out_dim: u32,
        blocks_per_row: u32,
        top_k: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4pMoeReduceParams {
        hidden_size: u32,
        top_k: u32,
        hc_count: u32,
        m_tokens: u32,
    }

    struct Prefill16Pipelines {
        gemm64_q8_0: MtlPso,
        gemm64_q4_0: MtlPso,
        gemm64_f32: MtlPso,
        load_batch16_tokens: MtlPso,
        hc_grouped_rmsnorm_16: MtlPso,
        hc_scale_silu_16: MtlPso,
        hc_mix_reduce_16: MtlPso,
        hc_combine_16: MtlPso,
        swiglu_16: MtlPso,
        copy_f32: MtlPso,
        conv1d_silu_16tok: MtlPso,
        deltanet_fused_16tok: MtlPso,
        deltanet_chunk32: MtlPso,
        deltanet_rmsnorm_gate: MtlPso,
        gqa_qknorm_rope_kv_16tok: MtlPso,
        gqa_prefill_attn_16tok: MtlPso,
        gqa_flash_prefill_b8: MtlPso,
        router_topk_16: MtlPso,
        moe_group_64: MtlPso,
        moe_gate_up_grouped_iq4_xs: MtlPso,
        moe_gate_up_grouped_q4_k: MtlPso,
        moe_gate_up_grouped_q5_k: MtlPso,
        moe_gate_up_grouped_q6_k: MtlPso,
        moe_gate_up_grouped_f32: MtlPso,
        moe_gate_up_sgmm_iq4_xs: MtlPso,
        moe_gate_up_sgmm_q4_k: MtlPso,
        moe_gate_up_sgmm_q5_k: MtlPso,
        moe_gate_up_sgmm_q6_k: MtlPso,
        moe_down_grouped_iq4_xs: MtlPso,
        moe_down_grouped_q4_k: MtlPso,
        moe_down_grouped_q5_k: MtlPso,
        moe_down_grouped_q6_k: MtlPso,
        moe_down_grouped_f32: MtlPso,
        moe_down_sgmm_iq4_xs: MtlPso,
        moe_down_sgmm_q4_k: MtlPso,
        moe_down_sgmm_q5_k: MtlPso,
        moe_down_sgmm_q6_k: MtlPso,
        moe_reduce_shexp_hc_64: MtlPso,
    }

    impl Prefill16Pipelines {
        fn moe_gate_up_grouped(&self, kind: Qwen4QuantKind) -> Option<&MtlPso> {
            match kind {
                Qwen4QuantKind::Iq4Xs => Some(&self.moe_gate_up_grouped_iq4_xs),
                Qwen4QuantKind::Q4K => Some(&self.moe_gate_up_grouped_q4_k),
                Qwen4QuantKind::Q5K => Some(&self.moe_gate_up_grouped_q5_k),
                Qwen4QuantKind::Q6K => Some(&self.moe_gate_up_grouped_q6_k),
                Qwen4QuantKind::F32 => Some(&self.moe_gate_up_grouped_f32),
                _ => None,
            }
        }

        fn moe_gate_up_sgmm(&self, kind: Qwen4QuantKind) -> Option<&MtlPso> {
            match kind {
                Qwen4QuantKind::Iq4Xs => Some(&self.moe_gate_up_sgmm_iq4_xs),
                Qwen4QuantKind::Q4K => Some(&self.moe_gate_up_sgmm_q4_k),
                Qwen4QuantKind::Q5K => Some(&self.moe_gate_up_sgmm_q5_k),
                Qwen4QuantKind::Q6K => Some(&self.moe_gate_up_sgmm_q6_k),
                _ => None,
            }
        }

        fn moe_down_grouped(&self, kind: Qwen4QuantKind) -> Option<&MtlPso> {
            match kind {
                Qwen4QuantKind::Iq4Xs => Some(&self.moe_down_grouped_iq4_xs),
                Qwen4QuantKind::Q4K => Some(&self.moe_down_grouped_q4_k),
                Qwen4QuantKind::Q5K => Some(&self.moe_down_grouped_q5_k),
                Qwen4QuantKind::Q6K => Some(&self.moe_down_grouped_q6_k),
                Qwen4QuantKind::F32 => Some(&self.moe_down_grouped_f32),
                _ => None,
            }
        }

        fn moe_down_sgmm(&self, kind: Qwen4QuantKind) -> Option<&MtlPso> {
            match kind {
                Qwen4QuantKind::Iq4Xs => Some(&self.moe_down_sgmm_iq4_xs),
                Qwen4QuantKind::Q4K => Some(&self.moe_down_sgmm_q4_k),
                Qwen4QuantKind::Q5K => Some(&self.moe_down_sgmm_q5_k),
                Qwen4QuantKind::Q6K => Some(&self.moe_down_sgmm_q6_k),
                _ => None,
            }
        }
    }

    struct Prefill16Scratch {
        res_hc: MtlBuf,
        ple_emb: MtlBuf,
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
        gqa_k_cur: MtlBuf,
        gqa_v_cur: MtlBuf,
        gqa_q_rot: MtlBuf,
        gqa_q_gate: MtlBuf,
        gqa_ctx: MtlBuf,
        moe_router_logits: MtlBuf,
        moe_top_ids: MtlBuf,
        moe_top_weights: MtlBuf,
        moe_exp_counts: MtlBuf,
        moe_exp_offsets: MtlBuf,
        moe_assign_tok: MtlBuf,
        moe_assign_slot: MtlBuf,
        moe_hidden: MtlBuf,
        moe_up_tmp: MtlBuf,
        moe_slot_out: MtlBuf,
        shexp_gate_out: MtlBuf,
        shexp_up_out: MtlBuf,
        shexp_hidden: MtlBuf,
        shexp_out: MtlBuf,
    }

    /// Compiled PSOs and 256-token GPU scratch buffers for hardware `simdgroup_float8x8` prefill.
    pub(crate) struct Prefill16State {
        psos: Prefill16Pipelines,
        scratch: Prefill16Scratch,
        use_fa2_prefill: bool,
        use_dn_chunk: bool,
        moe_sgmm_override: Option<bool>,
        profile_prefill: bool,
    }

    impl Prefill16State {
        #[inline]
        pub(crate) fn use_moe_sgmm_for_tile(&self, tile_m: usize) -> bool {
            self.moe_sgmm_override.unwrap_or(tile_m >= 192)
        }
        pub(crate) fn new(
            device: &ProtocolObject<dyn MTLDevice>,
            config: &Qwen4ResidentConfig,
            ple_in_dim: usize,
        ) -> Result<Self, String> {
            let lib = compile_with_optional_metal4_nax(device, msl_qwen4_prefill16_kernels())
                .map_err(|e| format!("compile Qwen4 prefill16 MSL: {e}"))?;
            let lib_fa2 = compile_with_optional_metal4_nax(device, MSL_QWEN4_PREFILL_FA2_KERNELS)
                .map_err(|e| format!("compile Qwen4 prefill FA2 MSL: {e}"))?;
            let lib_dn = compile_library(device, MSL_QWEN4_DELTANET_CHUNK_KERNELS)
                .map_err(|e| format!("compile Qwen4 DeltaNet chunk MSL: {e}"))?;
            let load = |name: &str| {
                pipeline_from_library(device, &lib, name)
                    .map_err(|e| format!("compile prefill16 PSO {name}: {e}"))
            };
            let load_fa2 = |name: &str| {
                pipeline_from_library(device, &lib_fa2, name)
                    .map_err(|e| format!("compile prefill FA2 PSO {name}: {e}"))
            };
            let load_dn = |name: &str| {
                pipeline_from_library(device, &lib_dn, name)
                    .map_err(|e| format!("compile DeltaNet chunk PSO {name}: {e}"))
            };
            let psos = Prefill16Pipelines {
                gemm64_q8_0: load("tv_q4p_gemm64_q8_0")?,
                gemm64_q4_0: load("tv_q4p_gemm64_q4_0")?,
                gemm64_f32: load("tv_q4p_gemm64_f32")?,
                load_batch16_tokens: load("tv_q4p_load_batch16_tokens")?,
                hc_grouped_rmsnorm_16: load("tv_q4p_hc_grouped_rmsnorm_16")?,
                hc_scale_silu_16: load("tv_q4p_hc_scale_silu_16")?,
                hc_mix_reduce_16: load("tv_q4p_hc_mix_reduce_16")?,
                hc_combine_16: load("tv_q4p_hc_combine_16")?,
                swiglu_16: load("tv_q4p_swiglu_16")?,
                copy_f32: load("tv_q4p_copy_f32")?,
                conv1d_silu_16tok: load("tv_q4p_conv1d_silu_16tok")?,
                deltanet_fused_16tok: load("tv_q4p_deltanet_fused_16tok")?,
                deltanet_chunk32: load_dn("tv_q4p_deltanet_chunk32")?,
                deltanet_rmsnorm_gate: load_dn("tv_q4p_deltanet_rmsnorm_gate")?,
                gqa_qknorm_rope_kv_16tok: load("tv_q4p_gqa_qknorm_rope_kv_16tok")?,
                gqa_prefill_attn_16tok: load("tv_q4p_gqa_prefill_attn_16tok")?,
                gqa_flash_prefill_b8: load_fa2("tv_q4p_gqa_flash_prefill_b8")?,
                router_topk_16: load("tv_q4p_router_topk_16")?,
                moe_group_64: load("tv_q4p_moe_group_64")?,
                moe_gate_up_grouped_iq4_xs: load("tv_q4p_moe_gate_up_grouped_iq4_xs")?,
                moe_gate_up_grouped_q4_k: load("tv_q4p_moe_gate_up_grouped_q4_k")?,
                moe_gate_up_grouped_q5_k: load("tv_q4p_moe_gate_up_grouped_q5_k")?,
                moe_gate_up_grouped_q6_k: load("tv_q4p_moe_gate_up_grouped_q6_k")?,
                moe_gate_up_grouped_f32: load("tv_q4p_moe_gate_up_grouped_f32")?,
                moe_gate_up_sgmm_iq4_xs: load_fa2("tv_q4p_moe_gate_up_sgmm_iq4_xs")?,
                moe_gate_up_sgmm_q4_k: load_fa2("tv_q4p_moe_gate_up_sgmm_q4_k")?,
                moe_gate_up_sgmm_q5_k: load_fa2("tv_q4p_moe_gate_up_sgmm_q5_k")?,
                moe_gate_up_sgmm_q6_k: load_fa2("tv_q4p_moe_gate_up_sgmm_q6_k")?,
                moe_down_grouped_iq4_xs: load("tv_q4p_moe_down_grouped_iq4_xs")?,
                moe_down_grouped_q4_k: load("tv_q4p_moe_down_grouped_q4_k")?,
                moe_down_grouped_q5_k: load("tv_q4p_moe_down_grouped_q5_k")?,
                moe_down_grouped_q6_k: load("tv_q4p_moe_down_grouped_q6_k")?,
                moe_down_grouped_f32: load("tv_q4p_moe_down_grouped_f32")?,
                moe_down_sgmm_iq4_xs: load_fa2("tv_q4p_moe_down_sgmm_iq4_xs")?,
                moe_down_sgmm_q4_k: load_fa2("tv_q4p_moe_down_sgmm_q4_k")?,
                moe_down_sgmm_q5_k: load_fa2("tv_q4p_moe_down_sgmm_q5_k")?,
                moe_down_sgmm_q6_k: load_fa2("tv_q4p_moe_down_sgmm_q6_k")?,
                moe_reduce_shexp_hc_64: load("tv_q4p_moe_reduce_shexp_hc_64")?,
            };
            let use_fa2_prefill = std::env::var("TV_QWEN4_FA2_PREFILL").as_deref() != Ok("0");
            let use_dn_chunk = std::env::var("TV_QWEN4_DN_CHUNK").as_deref() != Ok("0");
            let moe_sgmm_override = match std::env::var("TV_QWEN4_MOE_SGMM").as_deref() {
                Ok("1") => Some(true),
                Ok("0") => Some(false),
                _ => None,
            };
            let profile_prefill = std::env::var("TV_QWEN4_PREFILL_PROFILE").as_deref() == Ok("1");

            let m = PREFILL16_TILE_M;
            let f32_sz = core::mem::size_of::<f32>();
            let u32_sz = core::mem::size_of::<u32>();
            let hc_dim = config.hc_count * config.hidden_size;
            let k_total = config.deltanet_num_k_heads * config.deltanet_k_dim;
            let v_total = config.deltanet_num_v_heads * config.deltanet_v_dim;
            let conv_ch = 2 * k_total + v_total;
            let q_total = config.full_attn_heads * config.full_attn_head_dim;
            let kv_total = config.full_attn_kv_heads * config.full_attn_head_dim;

            let scratch = Prefill16Scratch {
                res_hc: alloc_zeroed_buf(device, m * hc_dim * f32_sz)?,
                ple_emb: alloc_zeroed_buf(device, m * ple_in_dim.max(1) * f32_sz)?,
                hc_xn: alloc_zeroed_buf(device, m * hc_dim * f32_sz)?,
                hc_lo_inject: alloc_zeroed_buf(
                    device,
                    m * (config.hc_low_rank + config.hc_count) * f32_sz,
                )?,
                hc_lo_silu: alloc_zeroed_buf(device, m * config.hc_low_rank * f32_sz)?,
                hc_inject: alloc_zeroed_buf(device, m * config.hc_count * f32_sz)?,
                hc_gate: alloc_zeroed_buf(device, m * hc_dim * f32_sz)?,
                cur: alloc_zeroed_buf(device, m * config.hidden_size * f32_sz)?,
                block_out: alloc_zeroed_buf(device, m * config.hidden_size * f32_sz)?,
                dn_qkv_z: alloc_zeroed_buf(device, m * (conv_ch + v_total).max(1) * f32_sz)?,
                dn_qkv_conv: alloc_zeroed_buf(device, m * conv_ch.max(1) * f32_sz)?,
                dn_ba: alloc_zeroed_buf(
                    device,
                    m * (2 * config.deltanet_num_v_heads).max(1) * f32_sz,
                )?,
                dn_out: alloc_zeroed_buf(device, m * v_total.max(1) * f32_sz)?,
                gqa_q_full: alloc_zeroed_buf(device, m * (2 * q_total).max(1) * f32_sz)?,
                gqa_k_cur: alloc_zeroed_buf(device, m * kv_total.max(1) * f32_sz)?,
                gqa_v_cur: alloc_zeroed_buf(device, m * kv_total.max(1) * f32_sz)?,
                gqa_q_rot: alloc_zeroed_buf(device, m * q_total.max(1) * f32_sz)?,
                gqa_q_gate: alloc_zeroed_buf(device, m * q_total.max(1) * f32_sz)?,
                gqa_ctx: alloc_zeroed_buf(device, m * q_total.max(1) * f32_sz)?,
                moe_router_logits: alloc_zeroed_buf(
                    device,
                    m * config.num_experts.max(1) * f32_sz,
                )?,
                moe_top_ids: alloc_zeroed_buf(device, m * config.expert_top_k.max(1) * u32_sz)?,
                moe_top_weights: alloc_zeroed_buf(device, m * (config.expert_top_k + 1) * f32_sz)?,
                moe_exp_counts: alloc_zeroed_buf(device, config.num_experts.max(1) * u32_sz)?,
                moe_exp_offsets: alloc_zeroed_buf(device, config.num_experts.max(1) * u32_sz)?,
                moe_assign_tok: alloc_zeroed_buf(device, m * config.expert_top_k.max(1) * u32_sz)?,
                moe_assign_slot: alloc_zeroed_buf(device, m * config.expert_top_k.max(1) * u32_sz)?,
                moe_hidden: alloc_zeroed_buf(
                    device,
                    m * config.expert_top_k * config.expert_ffn_dim * f32_sz,
                )?,
                moe_up_tmp: alloc_zeroed_buf(
                    device,
                    m * config.expert_top_k * config.expert_ffn_dim * f32_sz,
                )?,
                moe_slot_out: alloc_zeroed_buf(
                    device,
                    m * config.expert_top_k.max(1) * config.hidden_size * f32_sz,
                )?,
                shexp_gate_out: alloc_zeroed_buf(device, m * config.shared_ffn_dim * f32_sz)?,
                shexp_up_out: alloc_zeroed_buf(device, m * config.shared_ffn_dim * f32_sz)?,
                shexp_hidden: alloc_zeroed_buf(device, m * config.shared_ffn_dim * f32_sz)?,
                shexp_out: alloc_zeroed_buf(device, m * config.hidden_size * f32_sz)?,
            };

            Ok(Self {
                psos,
                scratch,
                use_fa2_prefill,
                use_dn_chunk,
                moe_sgmm_override,
                profile_prefill,
            })
        }
    }

    fn encode_dispatch_offsets(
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

    impl MetalResidentQwen4Session {
        #[allow(clippy::too_many_arguments)]
        fn encode_gemm16_f32(
            encoder: &AnyObject,
            psos: &Prefill16Pipelines,
            x: &ProtocolObject<dyn MTLBuffer>,
            w: &ProtocolObject<dyn MTLBuffer>,
            out: &ProtocolObject<dyn MTLBuffer>,
            rows: usize,
            cols: usize,
            m: usize,
        ) {
            let params = Q4pGemm16Params {
                in_dim: cols as u32,
                out_dim: rows as u32,
                blocks_per_row: cols.div_ceil(32) as u32,
                m_tokens: m as u32,
            };
            encode_dispatch_offsets(
                encoder,
                &psos.gemm64_f32,
                &[(x, 0), (w, 0), (out, 0)],
                Some((
                    core::ptr::from_ref(&params).cast::<c_void>(),
                    core::mem::size_of::<Q4pGemm16Params>(),
                    3,
                )),
                mtl_sz(rows.div_ceil(64), m.div_ceil(64)),
                mtl_sz(128, 1),
            );
        }

        fn encode_quant_gemm16(
            &self,
            encoder: &AnyObject,
            psos: &Prefill16Pipelines,
            x: &ProtocolObject<dyn MTLBuffer>,
            w: &GpuQuantMatrix,
            out: &ProtocolObject<dyn MTLBuffer>,
            m: usize,
        ) {
            match w.kind {
                Qwen4QuantKind::Q8_0 | Qwen4QuantKind::Q4_0 => {
                    let pso = if w.kind == Qwen4QuantKind::Q4_0 {
                        &psos.gemm64_q4_0
                    } else {
                        &psos.gemm64_q8_0
                    };
                    let params = Q4pGemm16Params {
                        in_dim: w.cols as u32,
                        out_dim: w.rows as u32,
                        blocks_per_row: (w.cols / 32) as u32,
                        m_tokens: m as u32,
                    };
                    encode_dispatch_offsets(
                        encoder,
                        pso,
                        &[(x, 0), (&w.buf, 0), (out, 0)],
                        Some((
                            core::ptr::from_ref(&params).cast::<c_void>(),
                            core::mem::size_of::<Q4pGemm16Params>(),
                            3,
                        )),
                        mtl_sz(w.rows.div_ceil(64), m.div_ceil(64)),
                        mtl_sz(128, 1),
                    );
                }
                Qwen4QuantKind::F32 => {
                    Self::encode_gemm16_f32(encoder, psos, x, &w.buf, out, w.rows, w.cols, m);
                }
                _ => {
                    let f32_sz = core::mem::size_of::<f32>();
                    let in_stride = w.cols * f32_sz;
                    let out_stride = w.rows * f32_sz;
                    let params = Q4rGemvParams {
                        in_dim: w.cols as u32,
                        out_dim: w.rows as u32,
                        blocks_per_row: (w.cols / w.kind.block_elems()) as u32,
                        _pad: 0,
                    };
                    let tg_h = match w.kind {
                        Qwen4QuantKind::Q5K => 2,
                        _ => 4,
                    };
                    let pso = self.psos.gemv.get(w.kind);
                    for i in 0..m {
                        encode_dispatch_offsets(
                            encoder,
                            pso,
                            &[(x, i * in_stride), (&w.buf, 0), (out, i * out_stride)],
                            Some((
                                core::ptr::from_ref(&params).cast::<c_void>(),
                                core::mem::size_of::<Q4rGemvParams>(),
                                3,
                            )),
                            mtl_sz(w.rows.div_ceil(4), 1),
                            mtl_sz(32, tg_h),
                        );
                    }
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn encode_ple16_tok(
            &self,
            encoder: &AnyObject,
            ple: &GpuPleLayer,
            conv_step: usize,
            ple_emb: &ProtocolObject<dyn MTLBuffer>,
            ple_off: usize,
            res_hc: &ProtocolObject<dyn MTLBuffer>,
            res_off: usize,
        ) {
            let c = &self.config;
            let hc_dim = c.hc_count * c.hidden_size;
            let key_params = Q4rGemvParams {
                in_dim: ple.in_dim as u32,
                out_dim: hc_dim as u32,
                blocks_per_row: ple.in_dim as u32,
                _pad: 0,
            };
            let val_params = Q4rGemvParams {
                in_dim: ple.in_dim as u32,
                out_dim: c.hidden_size as u32,
                blocks_per_row: ple.in_dim as u32,
                _pad: 0,
            };
            let f32_pso = self.psos.gemv.get(Qwen4QuantKind::F32);
            encode_dispatch_offsets(
                encoder,
                f32_pso,
                &[
                    (ple_emb, ple_off),
                    (&ple.key, 0),
                    (&self.scratch.ple_key_out, 0),
                ],
                Some((
                    core::ptr::from_ref(&key_params).cast::<c_void>(),
                    core::mem::size_of::<Q4rGemvParams>(),
                    3,
                )),
                mtl_sz(hc_dim.div_ceil(4), 1),
                mtl_sz(32, 4),
            );
            encode_dispatch_offsets(
                encoder,
                f32_pso,
                &[
                    (ple_emb, ple_off),
                    (&ple.value, 0),
                    (&self.scratch.ple_val_out, 0),
                ],
                Some((
                    core::ptr::from_ref(&val_params).cast::<c_void>(),
                    core::mem::size_of::<Q4rGemvParams>(),
                    3,
                )),
                mtl_sz(c.hidden_size.div_ceil(4), 1),
                mtl_sz(32, 4),
            );
            memory_barrier(encoder);

            let hc_params = Q4aHcParams {
                hidden_size: c.hidden_size as u32,
                hc_count: c.hc_count as u32,
                eps: c.rms_eps,
                inv_hc: 1.0_f32 / (c.hc_count as f32),
            };
            encode_dispatch_offsets(
                encoder,
                &self.psos.ple_gate_and_norm,
                &[
                    (res_hc, res_off),
                    (&self.scratch.ple_key_out, 0),
                    (&self.scratch.ple_val_out, 0),
                    (&ple.norm_key, 0),
                    (&ple.norm_query, 0),
                    (&ple.norm_conv, 0),
                    (&self.scratch.ple_gated, 0),
                    (&self.scratch.ple_normed, 0),
                ],
                Some((
                    core::ptr::from_ref(&hc_params).cast::<c_void>(),
                    core::mem::size_of::<Q4aHcParams>(),
                    8,
                )),
                mtl_sz(c.hc_count, 1),
                mtl_sz(256, 1),
            );
            memory_barrier(encoder);

            let hist_steps = c.ple_conv_kernel.saturating_sub(1) * c.ple_conv_dilation.max(1);
            let conv_params = Q4aPleConvParams {
                channels: hc_dim as u32,
                kernel_size: c.ple_conv_kernel as u32,
                dilation: c.ple_conv_dilation.max(1) as u32,
                hist_steps: hist_steps as u32,
                step_idx: conv_step as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            encode_dispatch_offsets(
                encoder,
                &self.psos.ple_dilated_conv_add,
                &[
                    (res_hc, res_off),
                    (&self.scratch.ple_gated, 0),
                    (&self.scratch.ple_normed, 0),
                    (&ple.conv1d, 0),
                    (&ple.conv_hist, 0),
                ],
                Some((
                    core::ptr::from_ref(&conv_params).cast::<c_void>(),
                    core::mem::size_of::<Q4aPleConvParams>(),
                    5,
                )),
                mtl_sz(hc_dim.div_ceil(256), 1),
                mtl_sz(256, 1),
            );
            memory_barrier(encoder);
        }

        fn encode_hc_mix_16(
            &self,
            encoder: &AnyObject,
            p16: &Prefill16State,
            hc: &GpuHcWeights,
            m: usize,
        ) {
            let c = &self.config;
            let sc = &p16.scratch;
            let hc_params = Q4pHc16Params {
                hidden_size: c.hidden_size as u32,
                hc_count: c.hc_count as u32,
                eps: c.rms_eps,
                inv_hc: 1.0_f32 / (c.hc_count as f32),
                m_tokens: m as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            encode_dispatch_offsets(
                encoder,
                &p16.psos.hc_grouped_rmsnorm_16,
                &[(&sc.res_hc, 0), (&hc.norm, 0), (&sc.hc_xn, 0)],
                Some((
                    core::ptr::from_ref(&hc_params).cast::<c_void>(),
                    core::mem::size_of::<Q4pHc16Params>(),
                    3,
                )),
                mtl_sz(c.hc_count, m),
                mtl_sz(256, 1),
            );
            memory_barrier(encoder);

            self.encode_quant_gemm16(
                encoder,
                &p16.psos,
                &sc.hc_xn,
                &hc.down_inject,
                &sc.hc_lo_inject,
                m,
            );
            memory_barrier(encoder);

            let scale_params = Q4pHcScale16Params {
                n_lo: c.hc_low_rank as u32,
                n_inj: c.hc_count as u32,
                inv_hc: 1.0_f32 / (c.hc_count as f32),
                m_tokens: m as u32,
            };
            let scale_total = m * (c.hc_low_rank + c.hc_count);
            encode_dispatch_offsets(
                encoder,
                &p16.psos.hc_scale_silu_16,
                &[
                    (&sc.hc_lo_inject, 0),
                    (&sc.hc_lo_silu, 0),
                    (&sc.hc_inject, 0),
                ],
                Some((
                    core::ptr::from_ref(&scale_params).cast::<c_void>(),
                    core::mem::size_of::<Q4pHcScale16Params>(),
                    3,
                )),
                mtl_sz(scale_total.div_ceil(256), 1),
                mtl_sz(256, 1),
            );
            memory_barrier(encoder);

            self.encode_quant_gemm16(encoder, &p16.psos, &sc.hc_lo_silu, &hc.up, &sc.hc_gate, m);
            memory_barrier(encoder);

            encode_dispatch_offsets(
                encoder,
                &p16.psos.hc_mix_reduce_16,
                &[(&sc.hc_xn, 0), (&sc.hc_gate, 0), (&sc.cur, 0)],
                Some((
                    core::ptr::from_ref(&hc_params).cast::<c_void>(),
                    core::mem::size_of::<Q4pHc16Params>(),
                    3,
                )),
                mtl_sz((m * c.hidden_size).div_ceil(256), 1),
                mtl_sz(256, 1),
            );
            memory_barrier(encoder);
        }

        fn encode_hc_combine_16(&self, encoder: &AnyObject, p16: &Prefill16State, m: usize) {
            let c = &self.config;
            let sc = &p16.scratch;
            let hc_dim = c.hc_count * c.hidden_size;
            let hc_params = Q4pHc16Params {
                hidden_size: c.hidden_size as u32,
                hc_count: c.hc_count as u32,
                eps: c.rms_eps,
                inv_hc: 1.0_f32 / (c.hc_count as f32),
                m_tokens: m as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            encode_dispatch_offsets(
                encoder,
                &p16.psos.hc_combine_16,
                &[(&sc.res_hc, 0), (&sc.block_out, 0), (&sc.hc_inject, 0)],
                Some((
                    core::ptr::from_ref(&hc_params).cast::<c_void>(),
                    core::mem::size_of::<Q4pHc16Params>(),
                    3,
                )),
                mtl_sz((m * hc_dim).div_ceil(256), 1),
                mtl_sz(256, 1),
            );
            memory_barrier(encoder);
        }

        fn encode_deltanet_16(
            &self,
            encoder: &AnyObject,
            p16: &Prefill16State,
            dn: &GpuDeltaNetLayer,
            conv_step0: usize,
            m: usize,
        ) {
            let c = &self.config;
            let sc = &p16.scratch;
            let k_total = c.deltanet_num_k_heads * c.deltanet_k_dim;
            let v_total = c.deltanet_num_v_heads * c.deltanet_v_dim;
            let conv_ch = 2 * k_total + v_total;

            self.encode_quant_gemm16(encoder, &p16.psos, &sc.cur, &dn.qkv_gate, &sc.dn_qkv_z, m);
            self.encode_quant_gemm16(encoder, &p16.psos, &sc.cur, &dn.beta_alpha, &sc.dn_ba, m);
            memory_barrier(encoder);

            let conv_params = Q4pConv16Params {
                channels: conv_ch as u32,
                kernel_size: c.deltanet_conv_kernel as u32,
                hist_steps: c.deltanet_conv_kernel.saturating_sub(1) as u32,
                step_idx0: conv_step0 as u32,
                m_tokens: m as u32,
                qkv_z_stride_elems: (conv_ch + v_total) as u32,
                _pad0: 0,
                _pad1: 0,
            };
            encode_dispatch_offsets(
                encoder,
                &p16.psos.conv1d_silu_16tok,
                &[
                    (&sc.dn_qkv_z, 0),
                    (&dn.conv1d, 0),
                    (&dn.conv_hist, 0),
                    (&sc.dn_qkv_conv, 0),
                ],
                Some((
                    core::ptr::from_ref(&conv_params).cast::<c_void>(),
                    core::mem::size_of::<Q4pConv16Params>(),
                    4,
                )),
                mtl_sz(conv_ch.div_ceil(256), 1),
                mtl_sz(256, 1),
            );
            memory_barrier(encoder);

            let dn_params = Q4pDeltaNet16Params {
                num_k_heads: c.deltanet_num_k_heads as u32,
                num_v_heads: c.deltanet_num_v_heads as u32,
                k_dim: c.deltanet_k_dim as u32,
                v_dim: c.deltanet_v_dim as u32,
                conv_channels: conv_ch as u32,
                eps: c.rms_eps,
                m_tokens: m as u32,
                qkv_z_stride_elems: (conv_ch + v_total) as u32,
                ba_stride_elems: (2 * c.deltanet_num_v_heads) as u32,
                out_stride_elems: v_total as u32,
                _pad0: 0,
                _pad1: 0,
            };
            let dn_arg = (
                core::ptr::from_ref(&dn_params).cast::<c_void>(),
                core::mem::size_of::<Q4pDeltaNet16Params>(),
            );
            if p16.use_dn_chunk && m >= 32 && c.deltanet_k_dim == 128 && c.deltanet_v_dim == 128 {
                encode_dispatch_offsets(
                    encoder,
                    &p16.psos.deltanet_chunk32,
                    &[
                        (&sc.dn_qkv_conv, 0),
                        (&sc.dn_ba, 0),
                        (&dn.ssm_a, 0),
                        (&dn.dt_bias, 0),
                        (&dn.state, 0),
                        (&sc.dn_out, 0),
                    ],
                    Some((dn_arg.0, dn_arg.1, 6)),
                    mtl_sz(32, c.deltanet_num_v_heads),
                    mtl_sz(32, 1),
                );
                memory_barrier(encoder);
                encode_dispatch_offsets(
                    encoder,
                    &p16.psos.deltanet_rmsnorm_gate,
                    &[(&sc.dn_qkv_z, 0), (&dn.ssm_norm, 0), (&sc.dn_out, 0)],
                    Some((dn_arg.0, dn_arg.1, 3)),
                    mtl_sz(c.deltanet_num_v_heads, m),
                    mtl_sz(32, 1),
                );
            } else {
                let tg_width = if (c.deltanet_k_dim == 128 && c.deltanet_v_dim == 128)
                    || c.deltanet_v_dim > 128
                    || c.deltanet_k_dim > 128
                {
                    256
                } else {
                    128
                };
                encode_dispatch_offsets(
                    encoder,
                    &p16.psos.deltanet_fused_16tok,
                    &[
                        (&sc.dn_qkv_conv, 0),
                        (&sc.dn_qkv_z, 0),
                        (&sc.dn_ba, 0),
                        (&dn.ssm_a, 0),
                        (&dn.dt_bias, 0),
                        (&dn.ssm_norm, 0),
                        (&dn.state, 0),
                        (&sc.dn_out, 0),
                    ],
                    Some((dn_arg.0, dn_arg.1, 8)),
                    mtl_sz(c.deltanet_num_v_heads, 1),
                    mtl_sz(tg_width, 1),
                );
            }
            memory_barrier(encoder);

            self.encode_quant_gemm16(
                encoder,
                &p16.psos,
                &sc.dn_out,
                &dn.ssm_out,
                &sc.block_out,
                m,
            );
            memory_barrier(encoder);
            self.encode_hc_combine_16(encoder, p16, m);
        }

        fn encode_full_attn_16(
            &self,
            encoder: &AnyObject,
            p16: &Prefill16State,
            fa: &GpuFullAttnLayer,
            pos0: usize,
            m: usize,
        ) {
            let c = &self.config;
            let sc = &p16.scratch;
            let q_total = c.full_attn_heads * c.full_attn_head_dim;
            let kv_total = c.full_attn_kv_heads * c.full_attn_head_dim;

            self.encode_quant_gemm16(encoder, &p16.psos, &sc.cur, &fa.wq, &sc.gqa_q_full, m);
            self.encode_quant_gemm16(encoder, &p16.psos, &sc.cur, &fa.wk, &sc.gqa_k_cur, m);
            self.encode_quant_gemm16(encoder, &p16.psos, &sc.cur, &fa.wv, &sc.gqa_v_cur, m);
            memory_barrier(encoder);

            let gqa_params = Q4pGqa16Params {
                num_q_heads: c.full_attn_heads as u32,
                num_kv_heads: c.full_attn_kv_heads as u32,
                head_dim: c.full_attn_head_dim as u32,
                rotary_dim: c.partial_rotary_dim as u32,
                pos0: pos0 as u32,
                max_seq_len: c.max_seq_len as u32,
                fused_q_gate: u32::from(fa.fused_q_gate),
                eps: c.rms_eps,
                rope_theta: c.rope_theta,
                q_full_stride_elems: fa.wq.rows as u32,
                kv_stride_elems: kv_total as u32,
                q_stride_elems: q_total as u32,
                m_tokens: m as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let qk_tg = c.full_attn_head_dim.next_power_of_two().clamp(32, 256);
            encode_dispatch_offsets(
                encoder,
                &p16.psos.gqa_qknorm_rope_kv_16tok,
                &[
                    (&sc.gqa_q_full, 0),
                    (&sc.gqa_k_cur, 0),
                    (&sc.gqa_v_cur, 0),
                    (&fa.q_norm, 0),
                    (&fa.k_norm, 0),
                    (&sc.gqa_q_rot, 0),
                    (&sc.gqa_q_gate, 0),
                    (&fa.k_cache, 0),
                    (&fa.v_cache, 0),
                ],
                Some((
                    core::ptr::from_ref(&gqa_params).cast::<c_void>(),
                    core::mem::size_of::<Q4pGqa16Params>(),
                    9,
                )),
                mtl_sz(c.full_attn_heads + c.full_attn_kv_heads, m),
                mtl_sz(qk_tg, 1),
            );
            memory_barrier(encoder);

            if p16.use_fa2_prefill && c.full_attn_head_dim <= 256 && c.full_attn_head_dim % 4 == 0 {
                let group_size = (c.full_attn_heads / c.full_attn_kv_heads.max(1)).max(1);
                let groups_per_kv = group_size.div_ceil(8);
                encode_dispatch_offsets(
                    encoder,
                    &p16.psos.gqa_flash_prefill_b8,
                    &[
                        (&sc.gqa_q_rot, 0),
                        (&sc.gqa_q_gate, 0),
                        (&fa.k_cache, 0),
                        (&fa.v_cache, 0),
                        (&sc.gqa_ctx, 0),
                    ],
                    Some((
                        core::ptr::from_ref(&gqa_params).cast::<c_void>(),
                        core::mem::size_of::<Q4pGqa16Params>(),
                        5,
                    )),
                    mtl_sz(c.full_attn_kv_heads * groups_per_kv, m.div_ceil(4)),
                    mtl_sz(256, 1),
                );
            } else {
                encode_dispatch_offsets(
                    encoder,
                    &p16.psos.gqa_prefill_attn_16tok,
                    &[
                        (&sc.gqa_q_rot, 0),
                        (&sc.gqa_q_gate, 0),
                        (&fa.k_cache, 0),
                        (&fa.v_cache, 0),
                        (&sc.gqa_ctx, 0),
                    ],
                    Some((
                        core::ptr::from_ref(&gqa_params).cast::<c_void>(),
                        core::mem::size_of::<Q4pGqa16Params>(),
                        5,
                    )),
                    mtl_sz(c.full_attn_heads, m),
                    mtl_sz(128, 1),
                );
            }
            memory_barrier(encoder);

            self.encode_quant_gemm16(encoder, &p16.psos, &sc.gqa_ctx, &fa.wo, &sc.block_out, m);
            memory_barrier(encoder);
            self.encode_hc_combine_16(encoder, p16, m);
        }

        fn encode_moe_16(
            &self,
            encoder: &AnyObject,
            p16: &Prefill16State,
            moe: &GpuMoeLayer,
            m: usize,
        ) {
            let c = &self.config;
            let sc = &p16.scratch;
            let f32_sz = core::mem::size_of::<f32>();
            let u32_sz = core::mem::size_of::<u32>();
            let cur_stride = c.hidden_size * f32_sz;
            let hc_stride = c.hc_count * c.hidden_size * f32_sz;
            let inj_stride = c.hc_count * f32_sz;
            let ids_stride = c.expert_top_k * u32_sz;
            let tw_stride = (c.expert_top_k + 1) * f32_sz;
            let moe_hid_stride = c.expert_top_k * c.expert_ffn_dim * f32_sz;

            // Concurrent router GEMM16 + shared-expert gate/up GEMM16.
            Self::encode_gemm16_f32(
                encoder,
                &p16.psos,
                &sc.cur,
                &moe.router_w,
                &sc.moe_router_logits,
                c.num_experts,
                c.hidden_size,
                m,
            );
            self.encode_quant_gemm16(
                encoder,
                &p16.psos,
                &sc.cur,
                &moe.shexp_gate,
                &sc.shexp_gate_out,
                m,
            );
            self.encode_quant_gemm16(
                encoder,
                &p16.psos,
                &sc.cur,
                &moe.shexp_up,
                &sc.shexp_up_out,
                m,
            );
            memory_barrier(encoder);

            // Concurrent 16-token parallel router softmax+top-k + shared-expert SwiGLU.
            let router_params = Q4pRouter16Params {
                hidden_size: c.hidden_size as u32,
                num_experts: c.num_experts as u32,
                top_k: c.expert_top_k as u32,
                m_tokens: m as u32,
            };
            encode_dispatch_offsets(
                encoder,
                &p16.psos.router_topk_16,
                &[
                    (&sc.moe_router_logits, 0),
                    (&sc.cur, 0),
                    (&moe.shexp_gate_inp, 0),
                    (&sc.moe_top_ids, 0),
                    (&sc.moe_top_weights, 0),
                ],
                Some((
                    core::ptr::from_ref(&router_params).cast::<c_void>(),
                    core::mem::size_of::<Q4pRouter16Params>(),
                    5,
                )),
                mtl_sz(m, 1),
                mtl_sz(256, 1),
            );
            let swiglu_p = Q4pVec16Params {
                count: (m * c.shared_ffn_dim) as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            encode_dispatch_offsets(
                encoder,
                &p16.psos.swiglu_16,
                &[
                    (&sc.shexp_gate_out, 0),
                    (&sc.shexp_up_out, 0),
                    (&sc.shexp_hidden, 0),
                ],
                Some((
                    core::ptr::from_ref(&swiglu_p).cast::<c_void>(),
                    core::mem::size_of::<Q4pVec16Params>(),
                    3,
                )),
                mtl_sz((m * c.shared_ffn_dim).div_ceil(256), 1),
                mtl_sz(256, 1),
            );
            memory_barrier(encoder);

            // Concurrent shared-expert down GEMM64 + routed-expert execution across all M tokens.
            self.encode_quant_gemm16(
                encoder,
                &p16.psos,
                &sc.shexp_hidden,
                &moe.shexp_down,
                &sc.shexp_out,
                m,
            );
            let grouped_psos = if moe.gate_exps.kind == moe.up_exps.kind
                && c.num_experts <= 512
                && m * c.expert_top_k <= 2048
            {
                p16.psos
                    .moe_gate_up_grouped(moe.gate_exps.kind)
                    .zip(p16.psos.moe_down_grouped(moe.down_exps.kind))
            } else {
                None
            };
            if let Some((gu_pso, down_pso)) = grouped_psos {
                let grp_p = Q4pMoeGroupParams {
                    m_tokens: m as u32,
                    top_k: c.expert_top_k as u32,
                    num_experts: c.num_experts as u32,
                    _pad: 0,
                };
                encode_dispatch_offsets(
                    encoder,
                    &p16.psos.moe_group_64,
                    &[
                        (&sc.moe_top_ids, 0),
                        (&sc.moe_exp_counts, 0),
                        (&sc.moe_exp_offsets, 0),
                        (&sc.moe_assign_tok, 0),
                        (&sc.moe_assign_slot, 0),
                    ],
                    Some((
                        core::ptr::from_ref(&grp_p).cast::<c_void>(),
                        core::mem::size_of::<Q4pMoeGroupParams>(),
                        5,
                    )),
                    mtl_sz(1, 1),
                    mtl_sz(256, 1),
                );
                memory_barrier(encoder);

                let gu_kind = moe.gate_exps.kind;
                let gu_p = Q4pMoeGateUpGroupParams {
                    in_dim: moe.gate_exps.cols as u32,
                    ffn_dim: moe.gate_exps.rows as u32,
                    blocks_per_row: (moe.gate_exps.cols / gu_kind.block_elems()) as u32,
                    top_k: c.expert_top_k as u32,
                };
                let use_sgmm = p16.use_moe_sgmm_for_tile(m);
                let (gu_dispatch_pso, gu_grid, gu_tg) = if use_sgmm {
                    if let Some(sgmm_pso) = p16.psos.moe_gate_up_sgmm(gu_kind) {
                        (
                            sgmm_pso,
                            mtl_sz(c.expert_ffn_dim.div_ceil(32), c.num_experts),
                            mtl_sz(128, 1),
                        )
                    } else {
                        (
                            gu_pso,
                            mtl_sz(c.expert_ffn_dim.div_ceil(2), c.num_experts),
                            mtl_sz(32, 2),
                        )
                    }
                } else {
                    (
                        gu_pso,
                        mtl_sz(c.expert_ffn_dim.div_ceil(2), c.num_experts),
                        mtl_sz(32, 2),
                    )
                };
                encode_dispatch_offsets(
                    encoder,
                    gu_dispatch_pso,
                    &[
                        (&sc.cur, 0),
                        (&moe.gate_exps.buf, 0),
                        (&moe.up_exps.buf, 0),
                        (&sc.moe_exp_counts, 0),
                        (&sc.moe_exp_offsets, 0),
                        (&sc.moe_assign_tok, 0),
                        (&sc.moe_assign_slot, 0),
                        (&sc.moe_hidden, 0),
                    ],
                    Some((
                        core::ptr::from_ref(&gu_p).cast::<c_void>(),
                        core::mem::size_of::<Q4pMoeGateUpGroupParams>(),
                        8,
                    )),
                    gu_grid,
                    gu_tg,
                );
                memory_barrier(encoder);

                let d_kind = moe.down_exps.kind;
                let down_p = Q4pMoeDownGroupParams {
                    in_dim: moe.down_exps.cols as u32,
                    out_dim: moe.down_exps.rows as u32,
                    blocks_per_row: (moe.down_exps.cols / d_kind.block_elems()) as u32,
                    top_k: c.expert_top_k as u32,
                };
                let (down_dispatch_pso, down_grid, down_tg) = if use_sgmm {
                    if let Some(sgmm_pso) = p16.psos.moe_down_sgmm(d_kind) {
                        (
                            sgmm_pso,
                            mtl_sz(c.hidden_size.div_ceil(32), c.num_experts),
                            mtl_sz(128, 1),
                        )
                    } else {
                        (
                            down_pso,
                            mtl_sz(c.hidden_size.div_ceil(2), c.num_experts),
                            mtl_sz(32, 2),
                        )
                    }
                } else {
                    (
                        down_pso,
                        mtl_sz(c.hidden_size.div_ceil(2), c.num_experts),
                        mtl_sz(32, 2),
                    )
                };
                encode_dispatch_offsets(
                    encoder,
                    down_dispatch_pso,
                    &[
                        (&sc.moe_hidden, 0),
                        (&moe.down_exps.buf, 0),
                        (&sc.moe_exp_counts, 0),
                        (&sc.moe_exp_offsets, 0),
                        (&sc.moe_assign_tok, 0),
                        (&sc.moe_assign_slot, 0),
                        (&sc.moe_slot_out, 0),
                    ],
                    Some((
                        core::ptr::from_ref(&down_p).cast::<c_void>(),
                        core::mem::size_of::<Q4pMoeDownGroupParams>(),
                        7,
                    )),
                    down_grid,
                    down_tg,
                );
                memory_barrier(encoder);

                let red_p = Q4pMoeReduceParams {
                    hidden_size: c.hidden_size as u32,
                    top_k: c.expert_top_k as u32,
                    hc_count: c.hc_count as u32,
                    m_tokens: m as u32,
                };
                encode_dispatch_offsets(
                    encoder,
                    &p16.psos.moe_reduce_shexp_hc_64,
                    &[
                        (&sc.moe_slot_out, 0),
                        (&sc.moe_top_weights, 0),
                        (&sc.shexp_out, 0),
                        (&sc.hc_inject, 0),
                        (&sc.res_hc, 0),
                    ],
                    Some((
                        core::ptr::from_ref(&red_p).cast::<c_void>(),
                        core::mem::size_of::<Q4pMoeReduceParams>(),
                        5,
                    )),
                    mtl_sz(c.hidden_size.div_ceil(256), m),
                    mtl_sz(256, 1),
                );
                memory_barrier(encoder);
                return;
            }

            if moe.gate_exps.kind == moe.up_exps.kind {
                let kind = moe.gate_exps.kind;
                let gu_params = Q4rMoeGateUpParams {
                    in_dim: moe.gate_exps.cols as u32,
                    ffn_dim: moe.gate_exps.rows as u32,
                    blocks_per_row: (moe.gate_exps.cols / kind.block_elems()) as u32,
                    top_k: c.expert_top_k as u32,
                };
                let pso = self.psos.moe_gate_up.get(kind);
                for i in 0..m {
                    encode_dispatch_offsets(
                        encoder,
                        pso,
                        &[
                            (&sc.cur, i * cur_stride),
                            (&moe.gate_exps.buf, 0),
                            (&moe.up_exps.buf, 0),
                            (&sc.moe_top_ids, i * ids_stride),
                            (&sc.moe_hidden, i * moe_hid_stride),
                        ],
                        Some((
                            core::ptr::from_ref(&gu_params).cast::<c_void>(),
                            core::mem::size_of::<Q4rMoeGateUpParams>(),
                            5,
                        )),
                        mtl_sz(c.expert_ffn_dim.div_ceil(2), c.expert_top_k),
                        mtl_sz(32, 2),
                    );
                }
                memory_barrier(encoder);
            } else {
                let g_kind = moe.gate_exps.kind;
                let u_kind = moe.up_exps.kind;
                let g_params = Q4rMoeGateUpParams {
                    in_dim: moe.gate_exps.cols as u32,
                    ffn_dim: moe.gate_exps.rows as u32,
                    blocks_per_row: (moe.gate_exps.cols / g_kind.block_elems()) as u32,
                    top_k: c.expert_top_k as u32,
                };
                let u_params = Q4rMoeGateUpParams {
                    in_dim: moe.up_exps.cols as u32,
                    ffn_dim: moe.up_exps.rows as u32,
                    blocks_per_row: (moe.up_exps.cols / u_kind.block_elems()) as u32,
                    top_k: c.expert_top_k as u32,
                };
                for i in 0..m {
                    encode_dispatch_offsets(
                        encoder,
                        self.psos.moe_proj.get(g_kind),
                        &[
                            (&sc.cur, i * cur_stride),
                            (&moe.gate_exps.buf, 0),
                            (&sc.moe_top_ids, i * ids_stride),
                            (&sc.moe_hidden, i * moe_hid_stride),
                        ],
                        Some((
                            core::ptr::from_ref(&g_params).cast::<c_void>(),
                            core::mem::size_of::<Q4rMoeGateUpParams>(),
                            4,
                        )),
                        mtl_sz(c.expert_ffn_dim.div_ceil(4), c.expert_top_k),
                        mtl_sz(32, 4),
                    );
                    encode_dispatch_offsets(
                        encoder,
                        self.psos.moe_proj.get(u_kind),
                        &[
                            (&sc.cur, i * cur_stride),
                            (&moe.up_exps.buf, 0),
                            (&sc.moe_top_ids, i * ids_stride),
                            (&sc.moe_up_tmp, i * moe_hid_stride),
                        ],
                        Some((
                            core::ptr::from_ref(&u_params).cast::<c_void>(),
                            core::mem::size_of::<Q4rMoeGateUpParams>(),
                            4,
                        )),
                        mtl_sz(c.expert_ffn_dim.div_ceil(4), c.expert_top_k),
                        mtl_sz(32, 4),
                    );
                }
                memory_barrier(encoder);
                let total_act = m * c.expert_top_k * c.expert_ffn_dim;
                let act_p = Q4pVec16Params {
                    count: total_act as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                encode_dispatch_offsets(
                    encoder,
                    &p16.psos.swiglu_16,
                    &[
                        (&sc.moe_hidden, 0),
                        (&sc.moe_up_tmp, 0),
                        (&sc.moe_hidden, 0),
                    ],
                    Some((
                        core::ptr::from_ref(&act_p).cast::<c_void>(),
                        core::mem::size_of::<Q4pVec16Params>(),
                        3,
                    )),
                    mtl_sz(total_act.div_ceil(256), 1),
                    mtl_sz(256, 1),
                );
                memory_barrier(encoder);
            }

            // Concurrent routed-expert down + shared-expert gated add + HC combine across all M tokens.
            let d_kind = moe.down_exps.kind;
            let down_params = Q4rMoeDownParams {
                in_dim: moe.down_exps.cols as u32,
                out_dim: moe.down_exps.rows as u32,
                blocks_per_row: (moe.down_exps.cols / d_kind.block_elems()) as u32,
                top_k: (c.expert_top_k as u32) | ((c.hc_count as u32) << 16),
            };
            let down_tg_h = match d_kind {
                Qwen4QuantKind::Q4K
                | Qwen4QuantKind::Q5K
                | Qwen4QuantKind::Q6K
                | Qwen4QuantKind::Iq4Xs => 2,
                _ => 4,
            };
            let down_pso = self.psos.moe_down.get(d_kind);
            for i in 0..m {
                encode_dispatch_offsets(
                    encoder,
                    down_pso,
                    &[
                        (&sc.moe_hidden, i * moe_hid_stride),
                        (&moe.down_exps.buf, 0),
                        (&sc.moe_top_ids, i * ids_stride),
                        (&sc.moe_top_weights, i * tw_stride),
                        (&sc.block_out, i * cur_stride),
                        (&sc.shexp_out, i * cur_stride),
                        (&sc.hc_inject, i * inj_stride),
                        (&sc.res_hc, i * hc_stride),
                    ],
                    Some((
                        core::ptr::from_ref(&down_params).cast::<c_void>(),
                        core::mem::size_of::<Q4rMoeDownParams>(),
                        8,
                    )),
                    mtl_sz(c.hidden_size.div_ceil(4), 1),
                    mtl_sz(32, down_tg_h),
                );
            }
            memory_barrier(encoder);
        }

        /// Executes all decoder layers for a batch of prompt tokens using `B = 256` full-FP32
        /// `simdgroup_float8x8` tiles, submitting one `MTLCommandBuffer` per `<= 256`-token tile.
        pub(crate) fn prefill_tokens_tile16(
            &mut self,
            token_embds: &[&[f32]],
            ple_embs: &[Option<&[f32]>],
            start_pos: usize,
        ) -> Result<(), String> {
            let n_tokens = token_embds.len();
            if n_tokens == 0 {
                return Ok(());
            }
            if self.prefill16.is_none() {
                let state = Prefill16State::new(&self.device, &self.config, self.ple_in_dim)?;
                self.prefill16 = Some(state);
            }

            let hidden = self.config.hidden_size;
            let hc_count = self.config.hc_count;
            let hc_dim = hc_count * hidden;
            let f32_sz = core::mem::size_of::<f32>();
            let hc_bytes = hc_dim * f32_sz;
            let req_cap = n_tokens.min(PREFILL16_CHUNK_TOKENS);

            if self
                .batch_token_staging
                .as_ref()
                .is_none_or(|(_, cap)| *cap < req_cap)
            {
                let buf = alloc_zeroed_buf(&self.device, req_cap * hidden * f32_sz)?;
                self.batch_token_staging = Some((buf, req_cap));
            }
            let ple_dim = self.ple_in_dim.max(1);
            if self
                .batch_ple_staging
                .as_ref()
                .is_none_or(|(_, cap)| *cap < req_cap)
            {
                let buf = alloc_zeroed_buf(&self.device, req_cap * ple_dim * f32_sz)?;
                self.batch_ple_staging = Some((buf, req_cap));
            }

            let p16 = self
                .prefill16
                .take()
                .ok_or_else(|| "missing prefill16 state".to_string())?;
            let result =
                self.run_prefill_tile16_chunks(&p16, token_embds, ple_embs, start_pos, hc_bytes);
            self.prefill16 = Some(p16);
            result
        }

        fn run_prefill_tile16_chunks(
            &mut self,
            p16: &Prefill16State,
            token_embds: &[&[f32]],
            ple_embs: &[Option<&[f32]>],
            start_pos: usize,
            hc_bytes: usize,
        ) -> Result<(), String> {
            let n_tokens = token_embds.len();
            let hidden = self.config.hidden_size;
            let hc_count = self.config.hc_count;
            let hc_dim = hc_count * hidden;
            let f32_sz = core::mem::size_of::<f32>();
            let load_stride = hc_dim.max(self.ple_in_dim);

            let mut offset = 0usize;
            while offset < n_tokens {
                let t_stage0 = p16.profile_prefill.then(std::time::Instant::now);
                let chunk_len = (n_tokens - offset).min(PREFILL16_CHUNK_TOKENS);
                let tok_buf = self
                    .batch_token_staging
                    .as_ref()
                    .ok_or_else(|| "missing batch_token_staging".to_string())?
                    .0
                    .clone();
                let ple_buf = self
                    .batch_ple_staging
                    .as_ref()
                    .ok_or_else(|| "missing batch_ple_staging".to_string())?
                    .0
                    .clone();

                for t in 0..chunk_len {
                    write_shared_f32_at(&tok_buf, t * hidden, token_embds[offset + t]);
                    if self.ple_in_dim > 0 {
                        if let Some(pe) = ple_embs[offset + t] {
                            write_shared_f32_at(&ple_buf, t * self.ple_in_dim, pe);
                        } else {
                            zero_shared_f32_at(&ple_buf, t * self.ple_in_dim, self.ple_in_dim);
                        }
                    }
                }

                let t_enc0 = p16.profile_prefill.then(std::time::Instant::now);
                let cmd_buf = self
                    .queue
                    .commandBuffer()
                    .ok_or_else(|| "MTLCommandQueue::commandBuffer returned nil".to_string())?;
                // SAFETY: `cmd_buf` is a valid `MTLCommandBuffer`;
                // `computeCommandEncoderWithDispatchType:` with `MTLDispatchTypeConcurrent` (1)
                // returns an autoreleased `id<MTLComputeCommandEncoder>` or nil.
                let encoder: Option<Retained<AnyObject>> =
                    unsafe { msg_send![&*cmd_buf, computeCommandEncoderWithDispatchType: 1usize] };
                let encoder = encoder.ok_or_else(|| {
                    "MTLCommandBuffer::computeCommandEncoderWithDispatchType returned nil"
                        .to_string()
                })?;

                let mut has_ple = [0u32; 8];
                if self.ple_in_dim > 0 {
                    for i in 0..chunk_len {
                        if ple_embs[offset + i].is_some() {
                            has_ple[i >> 5] |= 1u32 << (i & 31);
                        }
                    }
                }
                let load_p = Q4pLoad16Params {
                    hidden_size: hidden as u32,
                    hc_count: hc_count as u32,
                    ple_dim: self.ple_in_dim as u32,
                    tok_base: 0,
                    m_tokens: chunk_len as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                    has_ple,
                };
                encode_dispatch_offsets(
                    &encoder,
                    &p16.psos.load_batch16_tokens,
                    &[
                        (&tok_buf, 0),
                        (&ple_buf, 0),
                        (&p16.scratch.res_hc, 0),
                        (&p16.scratch.ple_emb, 0),
                    ],
                    Some((
                        core::ptr::from_ref(&load_p).cast::<c_void>(),
                        core::mem::size_of::<Q4pLoad16Params>(),
                        4,
                    )),
                    mtl_sz((chunk_len * load_stride).div_ceil(256), 1),
                    mtl_sz(256, 1),
                );
                memory_barrier(&encoder);

                let pos0 = start_pos + offset;
                let conv_step0 = self.conv_step;
                for layer in &self.layers {
                    if let Some(ple) = &layer.ple {
                        for i in 0..chunk_len {
                            if ple_embs[offset + i].is_some() {
                                self.encode_ple16_tok(
                                    &encoder,
                                    ple,
                                    conv_step0 + i,
                                    &p16.scratch.ple_emb,
                                    i * self.ple_in_dim * f32_sz,
                                    &p16.scratch.res_hc,
                                    i * hc_bytes,
                                );
                            }
                        }
                    }

                    self.encode_hc_mix_16(&encoder, p16, &layer.hc_attn, chunk_len);
                    match &layer.attn {
                        GpuAttnLayer::DeltaNet(dn) => {
                            self.encode_deltanet_16(&encoder, p16, dn, conv_step0, chunk_len);
                        }
                        GpuAttnLayer::FullAttn(fa) => {
                            self.encode_full_attn_16(&encoder, p16, fa, pos0, chunk_len);
                        }
                    }

                    self.encode_hc_mix_16(&encoder, p16, &layer.hc_ffn, chunk_len);
                    self.encode_moe_16(&encoder, p16, &layer.moe, chunk_len);
                }

                // Preserve the last processed token's trunk residual in `self.scratch.res_hc`.
                let copy_p = Q4pVec16Params {
                    count: hc_dim as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                encode_dispatch_offsets(
                    &encoder,
                    &p16.psos.copy_f32,
                    &[
                        (&p16.scratch.res_hc, (chunk_len - 1) * hc_bytes),
                        (&self.scratch.res_hc, 0),
                    ],
                    Some((
                        core::ptr::from_ref(&copy_p).cast::<c_void>(),
                        core::mem::size_of::<Q4pVec16Params>(),
                        2,
                    )),
                    mtl_sz(hc_dim.div_ceil(256), 1),
                    mtl_sz(256, 1),
                );

                // SAFETY: Ends the single compute command encoder for this tile command buffer.
                unsafe {
                    let _: () = msg_send![&*encoder, endEncoding];
                }
                let t_gpu0 = p16.profile_prefill.then(std::time::Instant::now);
                cmd_buf.commit();
                cmd_buf.waitUntilCompleted();
                check_command_buffer_status(&cmd_buf)
                    .map_err(|e| format!("Metal B=256 prefill command buffer failed: {e}"))?;
                if let (Some(ts), Some(te), Some(tg)) = (t_stage0, t_enc0, t_gpu0) {
                    let now = std::time::Instant::now();
                    let stage_ms = te.duration_since(ts).as_secs_f64() * 1e3;
                    let enc_ms = tg.duration_since(te).as_secs_f64() * 1e3;
                    let gpu_ms = now.duration_since(tg).as_secs_f64() * 1e3;
                    let total_s = now.duration_since(ts).as_secs_f64().max(1e-9);
                    eprintln!(
                        "[qwen4-prefill] pos={pos0}..{} chunk={chunk_len} fa2={} sgmm={} stage={stage_ms:.2}ms encode={enc_ms:.2}ms gpu={gpu_ms:.2}ms ({:.1} tok/s)",
                        pos0 + chunk_len,
                        p16.use_fa2_prefill,
                        p16.use_moe_sgmm_for_tile(chunk_len),
                        (chunk_len as f64) / total_s
                    );
                }
                self.conv_step = self.conv_step.saturating_add(chunk_len);
                offset += chunk_len;
            }
            Ok(())
        }
    }
}

#[cfg(all(test, any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[path = "metal_qwen4_prefill16_tests.rs"]
mod tests;
