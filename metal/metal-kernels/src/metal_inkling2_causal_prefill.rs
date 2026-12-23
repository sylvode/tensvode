//! Full-layer batched (`M = 1..=256`) and single-step (`M = 1`) Apple Silicon Metal GPU causal
//! graph executor for fused `Inkling-2` `TVQPACK` v5 models.
//!
//! Eliminates per-layer/per-token host-GPU synchronization by encoding entire layer ranges
//! (`Prelude + Loop Pass 1` in 1 `MTLCommandBuffer`; `Loop Pass 2..N + Postlude + LM Head` in
//! 1 `MTLCommandBuffer`) using full-FP32 `simdgroup_float8x8` BF16 GEMMs, parallel causal
//! short-convolutions, SWA/1M-Global online-softmax GQA attention, and expert-grouped
//! `simdgroup_float8x8` `Group32Q4`/`Group32Q2` SITU MoE.

#![allow(unsafe_code)]

use std::sync::Arc;

use crate::metal_ds41_gemv::Ds41SharedBuffer;

/// Embedded Metal Shading Language source for batched `Inkling-2` causal prefill & decode.
pub const MSL_INKLING2_CAUSAL_PREFILL_SOURCE: &str =
    include_str!("metal_inkling2_causal_prefill.metal");

/// Default Metal prefill chunk size (`128` tokens balances MoE expert grouping with low UMA scratch
/// footprint on 32 GB Apple Silicon hosts; tunable via `TV_INKLING2_METAL_PREFILL_TILE` in `8..=256`).
pub const DEFAULT_INK2_CAUSAL_PREFILL_TILE: usize = 128;

/// Maximum batch size per single prefill tile dispatch.
pub const MAX_INK2_CAUSAL_PREFILL_TILE: usize = 256;

/// Architecture & hyperparameter configuration for [`MetalInk2BatchedCausalGraph`].
#[derive(Clone, Debug)]
pub struct MetalInk2CausalGraphConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub loop_start: usize,
    pub loop_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub intermediate_size: usize,
    pub route_scale: f32,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub rms_norm_eps: f32,
    pub sliding_window_size: usize,
    pub attn_res_block_size: usize,
    pub sconv_kernel_size: usize,
    pub d_rel: usize,
    pub qk_clip: f32,
    pub relative_clip: f32,
    pub log_scale_floor: usize,
    pub log_scale_alpha: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub final_logit_softcapping: f32,
    pub context_limit: usize,
}

/// Borrowed per-physical-layer weights & shared BF16/MoE buffers uploaded into
/// [`MetalInk2BatchedCausalGraph`].
#[derive(Clone)]
pub struct MetalInk2LayerInit<'a> {
    pub is_swa: bool,
    pub rel_extent: usize,
    pub attn_res_query: Option<&'a [f32]>,
    pub ffn_res_query: &'a [f32],
    pub attn_q_norm: &'a [f32],
    pub attn_k_norm: &'a [f32],
    pub attn_v_norm: &'a [f32],
    pub mlp_norm: &'a [f32],
    pub attn_k_conv: &'a [f32],
    pub attn_v_conv: &'a [f32],
    pub attn_k_conv_proj: Option<&'a [f32]>,
    pub attn_v_conv_proj: Option<&'a [f32]>,
    pub attn_post_conv: &'a [f32],
    pub ffn_post_conv: &'a [f32],
    pub attn_q_clip: &'a [f32],
    pub attn_rel_clip: &'a [f32],
    pub attn_rel_bias: &'a [f32],
    pub router_bias: &'a [f32],
    pub wq_bf16: Arc<Ds41SharedBuffer>,
    pub wk_bf16: Arc<Ds41SharedBuffer>,
    pub wv_bf16: Arc<Ds41SharedBuffer>,
    pub wo_bf16: Arc<Ds41SharedBuffer>,
    pub sink_bf16: Arc<Ds41SharedBuffer>,
    pub rel_bf16: Option<Arc<Ds41SharedBuffer>>,
    pub gate_bf16: Option<Arc<Ds41SharedBuffer>>,
    pub router_bf16: Arc<Ds41SharedBuffer>,
    pub w13_packed: Arc<Ds41SharedBuffer>,
    pub w13_scales: Arc<Ds41SharedBuffer>,
    pub w13_exp_bytes: u64,
    pub w13_exp_groups: u64,
    pub w2_packed: Arc<Ds41SharedBuffer>,
    pub w2_scales: Arc<Ds41SharedBuffer>,
    pub w2_exp_bytes: u64,
    pub w2_exp_groups: u64,
    pub expert_bits: u32,
}

/// Borrowed per-looped-core-layer `VarLoop` message query and 4 `(down, gain, forget)` BF16 controllers.
#[derive(Clone)]
pub struct MetalInk2LoopLayerInit<'a> {
    pub msg_query: &'a [f32],
    pub ctrls: [(
        Arc<Ds41SharedBuffer>,
        Arc<Ds41SharedBuffer>,
        Arc<Ds41SharedBuffer>,
    ); 4],
}

/// Read-only view of one host `Inkling2CausalKvConvSlot` for importing a restored prefix snapshot.
pub struct MetalInk2HostSlotRef<'a> {
    pub k_flat: &'a [f32],
    pub v_flat: &'a [f32],
    pub pos_cache: &'a [usize],
    pub k_conv_hist: &'a [f32],
    pub v_conv_hist: &'a [f32],
    pub attn_post_hist: &'a [f32],
    pub ffn_post_hist: &'a [f32],
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(crate) mod imp {
    use std::sync::Arc;

    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use objc2_metal::{
        MTLBuffer, MTLCommandQueue, MTLComputePipelineState, MTLCreateSystemDefaultDevice,
        MTLDevice, MTLResourceOptions,
    };
    use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

    use super::{
        DEFAULT_INK2_CAUSAL_PREFILL_TILE, MAX_INK2_CAUSAL_PREFILL_TILE,
        MSL_INKLING2_CAUSAL_PREFILL_SOURCE, MetalInk2CausalGraphConfig, MetalInk2HostSlotRef,
        MetalInk2LayerInit, MetalInk2LoopLayerInit,
    };
    use crate::metal_ds41_gemv::Ds41SharedBuffer;
    use crate::metal_gpu_exec::imp::{compile_library, pipeline_from_library};
    use crate::metal_inkling2_causal::MSL_INKLING2_CAUSAL_SOURCE;

    pub(crate) type MtlBuf = Retained<ProtocolObject<dyn MTLBuffer>>;
    pub(crate) type MtlPso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

    const INITIAL_GLOBAL_KV_CAP: usize = 4096;
    pub(crate) const MOE_WORK_TILE_M: usize = 16;

    pub(crate) fn alloc_buf(
        device: &ProtocolObject<dyn MTLDevice>,
        bytes: usize,
        label: &str,
    ) -> CoreResult<MtlBuf> {
        let len = bytes.max(16);
        let buf = device
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::KernelUnsupported,
                    "MetalInk2BatchedCausalGraph",
                    format!("failed allocating Metal buffer {label} ({len} B)"),
                )
            })?;
        unsafe {
            core::ptr::write_bytes(buf.contents().as_ptr().cast::<u8>(), 0, len);
        }
        Ok(buf)
    }

    fn alloc_f32_buf(
        device: &ProtocolObject<dyn MTLDevice>,
        vals: &[f32],
        label: &str,
    ) -> CoreResult<MtlBuf> {
        let buf = alloc_buf(device, vals.len().max(4) * 4, label)?;
        if !vals.is_empty() {
            unsafe {
                core::ptr::copy_nonoverlapping(
                    vals.as_ptr(),
                    buf.contents().as_ptr().cast::<f32>(),
                    vals.len(),
                );
            }
        }
        Ok(buf)
    }

    pub(crate) struct GpuLayerStatic {
        pub(crate) is_swa: bool,
        pub(crate) rel_extent: usize,
        pub(crate) attn_res_query: Option<(MtlBuf, usize)>,
        pub(crate) ffn_res_query: MtlBuf,
        pub(crate) q_norm: MtlBuf,
        pub(crate) k_norm: MtlBuf,
        pub(crate) v_norm: MtlBuf,
        pub(crate) mlp_norm: MtlBuf,
        pub(crate) k_conv_w: MtlBuf,
        pub(crate) v_conv_w: MtlBuf,
        pub(crate) k_conv_proj: Option<MtlBuf>,
        pub(crate) v_conv_proj: Option<MtlBuf>,
        pub(crate) attn_post_conv_w: MtlBuf,
        pub(crate) ffn_post_conv_w: MtlBuf,
        pub(crate) q_clip: MtlBuf,
        pub(crate) rel_clip: MtlBuf,
        pub(crate) rel_bias: MtlBuf,
        pub(crate) router_bias: MtlBuf,
        pub(crate) wq: Arc<Ds41SharedBuffer>,
        pub(crate) wk: Arc<Ds41SharedBuffer>,
        pub(crate) wv: Arc<Ds41SharedBuffer>,
        pub(crate) wo: Arc<Ds41SharedBuffer>,
        pub(crate) sink: Arc<Ds41SharedBuffer>,
        pub(crate) rel: Option<Arc<Ds41SharedBuffer>>,
        pub(crate) gate: Option<Arc<Ds41SharedBuffer>>,
        pub(crate) router: Arc<Ds41SharedBuffer>,
        pub(crate) w13_packed: Arc<Ds41SharedBuffer>,
        pub(crate) w13_scales: Arc<Ds41SharedBuffer>,
        pub(crate) w13_exp_bytes: u64,
        pub(crate) w13_exp_groups: u64,
        pub(crate) w2_packed: Arc<Ds41SharedBuffer>,
        pub(crate) w2_scales: Arc<Ds41SharedBuffer>,
        pub(crate) w2_exp_bytes: u64,
        pub(crate) w2_exp_groups: u64,
        pub(crate) expert_bits: u32,
    }

    pub(crate) struct GpuLoopLayerStatic {
        pub(crate) msg_query: MtlBuf,
        pub(crate) ctrls: [(
            Arc<Ds41SharedBuffer>,
            Arc<Ds41SharedBuffer>,
            Arc<Ds41SharedBuffer>,
        ); 4],
    }

    pub(crate) struct GpuKvConvSlot {
        pub(crate) is_swa: bool,
        pub(crate) window_size: usize,
        pub(crate) kv_dim: usize,
        pub(crate) hidden_size: usize,
        pub(crate) hist_len: usize,
        pub(crate) capacity: usize,
        pub(crate) cached_len: usize,
        pub(crate) k_cache: MtlBuf,
        pub(crate) v_cache: MtlBuf,
        pub(crate) pos_cache: MtlBuf,
        pub(crate) k_conv_hist: MtlBuf,
        pub(crate) v_conv_hist: MtlBuf,
        pub(crate) attn_post_hist: MtlBuf,
        pub(crate) ffn_post_hist: MtlBuf,
    }

    impl GpuKvConvSlot {
        #[allow(clippy::too_many_arguments)]
        fn new(
            device: &ProtocolObject<dyn MTLDevice>,
            is_swa: bool,
            window_size: usize,
            kv_dim: usize,
            hidden_size: usize,
            n_conv: usize,
            max_tile: usize,
            context_limit: usize,
        ) -> CoreResult<Self> {
            let hist_len = n_conv.saturating_sub(1);
            let win = window_size.max(1);
            let cap = if is_swa {
                win + max_tile + 4
            } else {
                INITIAL_GLOBAL_KV_CAP
                    .min(context_limit.max(64))
                    .max(max_tile + 4)
            };
            Ok(Self {
                is_swa,
                window_size: win,
                kv_dim,
                hidden_size,
                hist_len,
                capacity: cap,
                cached_len: 0,
                k_cache: alloc_buf(device, cap * kv_dim.max(1) * 4, "ink2_k_cache")?,
                v_cache: alloc_buf(device, cap * kv_dim.max(1) * 4, "ink2_v_cache")?,
                pos_cache: alloc_buf(device, cap * 4, "ink2_pos_cache")?,
                k_conv_hist: alloc_buf(device, kv_dim.max(1) * hist_len.max(1) * 4, "k_hist")?,
                v_conv_hist: alloc_buf(device, kv_dim.max(1) * hist_len.max(1) * 4, "v_hist")?,
                attn_post_hist: alloc_buf(
                    device,
                    hidden_size.max(1) * hist_len.max(1) * 4,
                    "attn_hist",
                )?,
                ffn_post_hist: alloc_buf(
                    device,
                    hidden_size.max(1) * hist_len.max(1) * 4,
                    "ffn_hist",
                )?,
            })
        }

        pub(crate) fn reset(&mut self) {
            self.cached_len = 0;
            if self.hist_len > 0 {
                unsafe {
                    core::ptr::write_bytes(
                        self.k_conv_hist.contents().as_ptr().cast::<u8>(),
                        0,
                        self.kv_dim * self.hist_len * 4,
                    );
                    core::ptr::write_bytes(
                        self.v_conv_hist.contents().as_ptr().cast::<u8>(),
                        0,
                        self.kv_dim * self.hist_len * 4,
                    );
                    core::ptr::write_bytes(
                        self.attn_post_hist.contents().as_ptr().cast::<u8>(),
                        0,
                        self.hidden_size * self.hist_len * 4,
                    );
                    core::ptr::write_bytes(
                        self.ffn_post_hist.contents().as_ptr().cast::<u8>(),
                        0,
                        self.hidden_size * self.hist_len * 4,
                    );
                }
            }
        }

        pub(crate) fn ensure_capacity(
            &mut self,
            device: &ProtocolObject<dyn MTLDevice>,
            needed: usize,
            context_limit: usize,
        ) -> CoreResult<()> {
            if needed <= self.capacity {
                return Ok(());
            }
            if !self.is_swa && needed > context_limit {
                return Err(CoreError::ResourceExhausted(
                    "Metal Inkling2 global KV slot exceeded 1M context_limit",
                ));
            }
            let mut new_cap = self.capacity.max(64);
            while new_cap < needed {
                new_cap = new_cap.saturating_mul(2);
            }
            if !self.is_swa {
                new_cap = new_cap.min(context_limit.max(needed));
            }
            let new_k = alloc_buf(device, new_cap * self.kv_dim.max(1) * 4, "ink2_k_grow")?;
            let new_v = alloc_buf(device, new_cap * self.kv_dim.max(1) * 4, "ink2_v_grow")?;
            let new_p = alloc_buf(device, new_cap * 4, "ink2_p_grow")?;
            if self.cached_len > 0 {
                let kv_elems = self.cached_len * self.kv_dim;
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        self.k_cache.contents().as_ptr().cast::<f32>(),
                        new_k.contents().as_ptr().cast::<f32>(),
                        kv_elems,
                    );
                    core::ptr::copy_nonoverlapping(
                        self.v_cache.contents().as_ptr().cast::<f32>(),
                        new_v.contents().as_ptr().cast::<f32>(),
                        kv_elems,
                    );
                    core::ptr::copy_nonoverlapping(
                        self.pos_cache.contents().as_ptr().cast::<u32>(),
                        new_p.contents().as_ptr().cast::<u32>(),
                        self.cached_len,
                    );
                }
            }
            self.k_cache = new_k;
            self.v_cache = new_v;
            self.pos_cache = new_p;
            self.capacity = new_cap;
            Ok(())
        }
    }

    pub(crate) struct Psos {
        pub(crate) bf16_gemv4: MtlPso,
        pub(crate) bf16_gemm32: MtlPso,
        pub(crate) f32_gemm_small: MtlPso,
        pub(crate) rmsnorm: MtlPso,
        pub(crate) copy_strided: MtlPso,
        pub(crate) add_inplace: MtlPso,
        pub(crate) mix_depth: MtlPso,
        pub(crate) loop_prep: MtlPso,
        pub(crate) loop_apply: MtlPso,
        pub(crate) shortconv: MtlPso,
        pub(crate) shortconv_commit: MtlPso,
        pub(crate) qr_clip_tau: MtlPso,
        pub(crate) kv_clip_norm_store: MtlPso,
        pub(crate) causal_attn: MtlPso,
        pub(crate) swa_compact: MtlPso,
        pub(crate) router_topk: MtlPso,
        pub(crate) router_pack: MtlPso,
        pub(crate) moe_w13_grouped: MtlPso,
        pub(crate) moe_w2_grouped: MtlPso,
        pub(crate) moe_reduce: MtlPso,
        pub(crate) moe_w13_single: MtlPso,
        pub(crate) moe_w2_single: MtlPso,
    }

    pub(crate) struct Scratch {
        pub(crate) max_m: usize,
        pub(crate) max_blocks: usize,
        pub(crate) dummy: MtlBuf,
        pub(crate) tau: MtlBuf,
        pub(crate) cur: MtlBuf,
        pub(crate) blocks_norm: MtlBuf,
        pub(crate) prelude: MtlBuf,
        pub(crate) prelude_blocks: MtlBuf,
        pub(crate) bank_out: MtlBuf,
        pub(crate) bank_norm: MtlBuf,
        pub(crate) loop_msgs: MtlBuf,
        pub(crate) attn_inputs: MtlBuf,
        pub(crate) gate_in: MtlBuf,
        pub(crate) ctrl_mid: MtlBuf,
        pub(crate) ctrl_gain: MtlBuf,
        pub(crate) ctrl_forget: MtlBuf,
        pub(crate) q_in: MtlBuf,
        pub(crate) k_in: MtlBuf,
        pub(crate) v_in: MtlBuf,
        pub(crate) q_buf: MtlBuf,
        pub(crate) k_raw: MtlBuf,
        pub(crate) v_raw: MtlBuf,
        pub(crate) sinks: MtlBuf,
        pub(crate) r_buf: MtlBuf,
        pub(crate) gate_buf: MtlBuf,
        pub(crate) k_dyn: MtlBuf,
        pub(crate) v_dyn: MtlBuf,
        pub(crate) k_conv_out: MtlBuf,
        pub(crate) v_conv_out: MtlBuf,
        pub(crate) attn_out: MtlBuf,
        pub(crate) wo_out: MtlBuf,
        pub(crate) ffn_inp: MtlBuf,
        pub(crate) ffn_in: MtlBuf,
        pub(crate) ffn_normed: MtlBuf,
        pub(crate) router_logits: MtlBuf,
        pub(crate) exp_counts: MtlBuf,
        pub(crate) tile_count: MtlBuf,
        pub(crate) tiles: MtlBuf,
        pub(crate) exp_tok: MtlBuf,
        pub(crate) exp_slot: MtlBuf,
        pub(crate) exp_weight: MtlBuf,
        pub(crate) direct_ids: MtlBuf,
        pub(crate) direct_weights: MtlBuf,
        pub(crate) moe_mid: MtlBuf,
        pub(crate) moe_slot_out: MtlBuf,
        pub(crate) moe_out: MtlBuf,
        pub(crate) wb_delta: MtlBuf,
        pub(crate) last_cur: MtlBuf,
        pub(crate) last_blocks: MtlBuf,
        pub(crate) last_mixed: MtlBuf,
        pub(crate) last_final: MtlBuf,
        pub(crate) last_logits: MtlBuf,
    }

    /// Full-layer batched Metal causal graph executor for `Inkling-2` `TVQPACK` v5.
    pub struct MetalInk2BatchedCausalGraph {
        pub(crate) device: Retained<ProtocolObject<dyn MTLDevice>>,
        pub(crate) queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        pub(crate) cfg: MetalInk2CausalGraphConfig,
        pub(crate) psos: Psos,
        pub(crate) layers: Vec<GpuLayerStatic>,
        pub(crate) loop_layers: Vec<GpuLoopLayerStatic>,
        pub(crate) output_res_query: MtlBuf,
        pub(crate) final_norm: MtlBuf,
        pub(crate) lm_head: Arc<Ds41SharedBuffer>,
        pub(crate) slots: Vec<GpuKvConvSlot>,
        pub(crate) sc: Scratch,
        pub(crate) tile_m: usize,
        pub(crate) saved_prelude_blocks: usize,
        pub(crate) saved_n_blocks: usize,
    }

    unsafe impl Send for MetalInk2BatchedCausalGraph {}

    impl MetalInk2BatchedCausalGraph {
        /// Compiles all batched prefill & decode Metal pipelines and uploads static norm/conv/query
        /// vectors while sharing resident BF16 matrices and per-group-32 MoE `MTLBuffer`s zero-copy.
        pub fn try_new(
            cfg: MetalInk2CausalGraphConfig,
            layer_inits: &[MetalInk2LayerInit<'_>],
            loop_inits: &[MetalInk2LoopLayerInit<'_>],
            output_res_query: &[f32],
            final_norm: &[f32],
            lm_head: Arc<Ds41SharedBuffer>,
        ) -> CoreResult<Self> {
            if cfg.n_routed_experts > 256 || cfg.num_experts_per_tok > 16 {
                return Err(CoreError::quant(
                    QuantErrorCode::KernelUnsupported,
                    "MetalInk2BatchedCausalGraph::try_new",
                    "n_routed_experts > 256 or num_experts_per_tok > 16 unsupported",
                ));
            }
            let block_est = cfg.num_hidden_layers / cfg.attn_res_block_size.max(1) + 4;
            if block_est > 34 {
                return Err(CoreError::quant(
                    QuantErrorCode::KernelUnsupported,
                    "MetalInk2BatchedCausalGraph::try_new",
                    "AttnRes block count exceeds 34-slot threadgroup scratch limit",
                ));
            }
            let device = MTLCreateSystemDefaultDevice().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::KernelUnsupported,
                    "MetalInk2BatchedCausalGraph::try_new",
                    "no Apple Metal GPU device available",
                )
            })?;
            let queue = device.newCommandQueue().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::KernelUnsupported,
                    "MetalInk2BatchedCausalGraph::try_new",
                    "failed creating MTLCommandQueue",
                )
            })?;

            let lib_p = compile_library(&device, MSL_INKLING2_CAUSAL_PREFILL_SOURCE)?;
            let lib_s = compile_library(&device, MSL_INKLING2_CAUSAL_SOURCE)?;
            let psos = Psos {
                bf16_gemv4: pipeline_from_library(&device, &lib_p, "tv_ink2_bf16_gemv_batch4")?,
                bf16_gemm32: pipeline_from_library(&device, &lib_p, "tv_ink2_bf16_gemm32")?,
                f32_gemm_small: pipeline_from_library(&device, &lib_p, "tv_ink2_f32_gemm_small")?,
                rmsnorm: pipeline_from_library(&device, &lib_p, "tv_ink2_rmsnorm_batch")?,
                copy_strided: pipeline_from_library(&device, &lib_p, "tv_ink2_copy_strided")?,
                add_inplace: pipeline_from_library(&device, &lib_p, "tv_ink2_add_inplace")?,
                mix_depth: pipeline_from_library(&device, &lib_p, "tv_ink2_mix_depth_batch")?,
                loop_prep: pipeline_from_library(&device, &lib_p, "tv_ink2_loop_ctrl_prep")?,
                loop_apply: pipeline_from_library(&device, &lib_p, "tv_ink2_loop_ctrl_apply")?,
                shortconv: pipeline_from_library(&device, &lib_p, "tv_ink2_shortconv_batch")?,
                shortconv_commit: pipeline_from_library(
                    &device,
                    &lib_p,
                    "tv_ink2_shortconv_commit_hist",
                )?,
                qr_clip_tau: pipeline_from_library(&device, &lib_p, "tv_ink2_qr_clip_tau")?,
                kv_clip_norm_store: pipeline_from_library(
                    &device,
                    &lib_p,
                    "tv_ink2_kv_clip_norm_store",
                )?,
                causal_attn: pipeline_from_library(&device, &lib_p, "tv_ink2_causal_gqa_attn")?,
                swa_compact: pipeline_from_library(&device, &lib_p, "tv_ink2_swa_compact_kv")?,
                router_topk: pipeline_from_library(&device, &lib_p, "tv_ink2_router_topk_bin")?,
                router_pack: pipeline_from_library(&device, &lib_p, "tv_ink2_router_pack_tiles")?,
                moe_w13_grouped: pipeline_from_library(
                    &device,
                    &lib_p,
                    "tv_ink2_moe_g32_w13_grouped",
                )?,
                moe_w2_grouped: pipeline_from_library(
                    &device,
                    &lib_p,
                    "tv_ink2_moe_g32_w2_grouped",
                )?,
                moe_reduce: pipeline_from_library(&device, &lib_p, "tv_ink2_moe_reduce_slots")?,
                moe_w13_single: pipeline_from_library(
                    &device,
                    &lib_s,
                    "tv_ink2_metal_moe_g32_situ_w13",
                )?,
                moe_w2_single: pipeline_from_library(
                    &device,
                    &lib_s,
                    "tv_ink2_metal_moe_g32_w2_accum",
                )?,
            };

            let h = cfg.hidden_size.max(1);
            let q_dim = cfg.num_attention_heads * cfg.head_dim;
            let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
            let n_head = cfg.num_attention_heads.max(1);
            let n_head_kv = cfg.num_key_value_heads.max(1);
            let d_rel = cfg.d_rel.max(1);
            let n_conv = cfg.sconv_kernel_size.max(1);
            let n_exp = cfg.n_routed_experts.max(1);
            let top_k = cfg.num_experts_per_tok.min(n_exp).max(1);
            let inter = cfg.intermediate_size.max(1);
            let rank = cfg.gate_rank.max(1);

            let tile_m = std::env::var("TV_INKLING2_METAL_PREFILL_TILE")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .map_or(DEFAULT_INK2_CAUSAL_PREFILL_TILE, |v| {
                    v.clamp(8, MAX_INK2_CAUSAL_PREFILL_TILE)
                });
            let max_m = tile_m.max(DEFAULT_INK2_CAUSAL_PREFILL_TILE);
            let max_blocks = block_est.clamp(4, 34);

            let mut layers = Vec::with_capacity(layer_inits.len());
            for li in layer_inits {
                let arq = match li.attn_res_query {
                    Some(rq) if !rq.is_empty() => {
                        let n_q = (rq.len() / h).max(1);
                        Some((alloc_f32_buf(&device, rq, "arq")?, n_q))
                    }
                    _ => None,
                };
                let kcp = match li.attn_k_conv_proj {
                    Some(p) => Some(alloc_f32_buf(&device, p, "k_cproj")?),
                    None => None,
                };
                let vcp = match li.attn_v_conv_proj {
                    Some(p) => Some(alloc_f32_buf(&device, p, "v_cproj")?),
                    None => None,
                };
                layers.push(GpuLayerStatic {
                    is_swa: li.is_swa,
                    rel_extent: li.rel_extent,
                    attn_res_query: arq,
                    ffn_res_query: alloc_f32_buf(&device, li.ffn_res_query, "frq")?,
                    q_norm: alloc_f32_buf(&device, li.attn_q_norm, "qn")?,
                    k_norm: alloc_f32_buf(&device, li.attn_k_norm, "kn")?,
                    v_norm: alloc_f32_buf(&device, li.attn_v_norm, "vn")?,
                    mlp_norm: alloc_f32_buf(&device, li.mlp_norm, "mn")?,
                    k_conv_w: alloc_f32_buf(&device, li.attn_k_conv, "kcw")?,
                    v_conv_w: alloc_f32_buf(&device, li.attn_v_conv, "vcw")?,
                    k_conv_proj: kcp,
                    v_conv_proj: vcp,
                    attn_post_conv_w: alloc_f32_buf(&device, li.attn_post_conv, "apcw")?,
                    ffn_post_conv_w: alloc_f32_buf(&device, li.ffn_post_conv, "fpcw")?,
                    q_clip: alloc_f32_buf(&device, li.attn_q_clip, "qclip")?,
                    rel_clip: alloc_f32_buf(&device, li.attn_rel_clip, "rclip")?,
                    rel_bias: alloc_f32_buf(&device, li.attn_rel_bias, "rbias")?,
                    router_bias: alloc_f32_buf(&device, li.router_bias, "rtbias")?,
                    wq: Arc::clone(&li.wq_bf16),
                    wk: Arc::clone(&li.wk_bf16),
                    wv: Arc::clone(&li.wv_bf16),
                    wo: Arc::clone(&li.wo_bf16),
                    sink: Arc::clone(&li.sink_bf16),
                    rel: li.rel_bf16.as_ref().map(Arc::clone),
                    gate: li.gate_bf16.as_ref().map(Arc::clone),
                    router: Arc::clone(&li.router_bf16),
                    w13_packed: Arc::clone(&li.w13_packed),
                    w13_scales: Arc::clone(&li.w13_scales),
                    w13_exp_bytes: li.w13_exp_bytes,
                    w13_exp_groups: li.w13_exp_groups,
                    w2_packed: Arc::clone(&li.w2_packed),
                    w2_scales: Arc::clone(&li.w2_scales),
                    w2_exp_bytes: li.w2_exp_bytes,
                    w2_exp_groups: li.w2_exp_groups,
                    expert_bits: li.expert_bits,
                });
            }

            let mut loop_layers = Vec::with_capacity(loop_inits.len());
            for ll in loop_inits {
                loop_layers.push(GpuLoopLayerStatic {
                    msg_query: alloc_f32_buf(&device, ll.msg_query, "msg_q")?,
                    ctrls: ll.ctrls.clone(),
                });
            }

            let n_phys = layers.len();
            let start = cfg.loop_start.min(n_phys);
            let end = cfg.loop_end.min(n_phys);
            let core_len = end.saturating_sub(start);
            let passes = cfg.num_passes.max(1);
            let n_slots = n_phys + passes.saturating_sub(1) * core_len;
            let mut slots = Vec::with_capacity(n_slots);
            for s_idx in 0..n_slots {
                let ip = if s_idx < n_phys {
                    s_idx
                } else {
                    start + (s_idx - n_phys) % core_len.max(1)
                };
                let is_swa = layers[ip].is_swa;
                let win = if is_swa {
                    cfg.sliding_window_size.max(1)
                } else {
                    cfg.context_limit.max(1)
                };
                slots.push(GpuKvConvSlot::new(
                    &device,
                    is_swa,
                    win,
                    kv_dim,
                    h,
                    n_conv,
                    max_m,
                    cfg.context_limit.max(1),
                )?);
            }

            let max_tiles = max_m * top_k + n_exp + 4;
            let sc = Scratch {
                max_m,
                max_blocks,
                dummy: alloc_buf(&device, 64, "dummy")?,
                tau: alloc_buf(&device, max_m * 4, "tau")?,
                cur: alloc_buf(&device, max_m * h * 4, "cur")?,
                blocks_norm: alloc_buf(&device, max_m * max_blocks * h * 4, "blocks_norm")?,
                prelude: alloc_buf(&device, max_m * h * 4, "prelude")?,
                prelude_blocks: alloc_buf(&device, max_m * max_blocks * h * 4, "prelude_blocks")?,
                bank_out: alloc_buf(&device, max_m * h * 4, "bank_out")?,
                bank_norm: alloc_buf(&device, max_m * max_blocks * h * 4, "bank_norm")?,
                loop_msgs: alloc_buf(&device, max_m * 4 * h * 4, "loop_msgs")?,
                attn_inputs: alloc_buf(&device, max_m * 3 * h * 4, "attn_inputs")?,
                gate_in: alloc_buf(&device, max_m * 3 * 2 * h * 4, "gate_in")?,
                ctrl_mid: alloc_buf(&device, max_m * rank * 4, "ctrl_mid")?,
                ctrl_gain: alloc_buf(&device, max_m * h * 4, "ctrl_gain")?,
                ctrl_forget: alloc_buf(&device, max_m * h * 4, "ctrl_forget")?,
                q_in: alloc_buf(&device, max_m * h * 4, "q_in")?,
                k_in: alloc_buf(&device, max_m * h * 4, "k_in")?,
                v_in: alloc_buf(&device, max_m * h * 4, "v_in")?,
                q_buf: alloc_buf(&device, max_m * q_dim.max(1) * 4, "q_buf")?,
                k_raw: alloc_buf(&device, max_m * kv_dim.max(1) * 4, "k_raw")?,
                v_raw: alloc_buf(&device, max_m * kv_dim.max(1) * 4, "v_raw")?,
                sinks: alloc_buf(&device, max_m * n_head * 4, "sinks")?,
                r_buf: alloc_buf(&device, max_m * n_head * d_rel * 4, "r_buf")?,
                gate_buf: alloc_buf(&device, max_m * q_dim.max(1) * 4, "gate_buf")?,
                k_dyn: alloc_buf(&device, max_m * n_head_kv * n_conv * 4, "k_dyn")?,
                v_dyn: alloc_buf(&device, max_m * n_head_kv * n_conv * 4, "v_dyn")?,
                k_conv_out: alloc_buf(&device, max_m * kv_dim.max(1) * 4, "k_conv_out")?,
                v_conv_out: alloc_buf(&device, max_m * kv_dim.max(1) * 4, "v_conv_out")?,
                attn_out: alloc_buf(&device, max_m * q_dim.max(1) * 4, "attn_out")?,
                wo_out: alloc_buf(&device, max_m * h * 4, "wo_out")?,
                ffn_inp: alloc_buf(&device, max_m * h * 4, "ffn_inp")?,
                ffn_in: alloc_buf(&device, max_m * h * 4, "ffn_in")?,
                ffn_normed: alloc_buf(&device, max_m * h * 4, "ffn_normed")?,
                router_logits: alloc_buf(&device, max_m * n_exp * 4, "router_logits")?,
                exp_counts: alloc_buf(&device, 256 * 4, "exp_counts")?,
                tile_count: alloc_buf(&device, 16, "tile_count")?,
                tiles: alloc_buf(&device, max_tiles * 16, "tiles")?,
                exp_tok: alloc_buf(&device, n_exp * max_m * 4, "exp_tok")?,
                exp_slot: alloc_buf(&device, n_exp * max_m * 4, "exp_slot")?,
                exp_weight: alloc_buf(&device, n_exp * max_m * 4, "exp_weight")?,
                direct_ids: alloc_buf(&device, max_m * top_k * 4, "direct_ids")?,
                direct_weights: alloc_buf(&device, max_m * top_k * 4, "direct_weights")?,
                moe_mid: alloc_buf(&device, max_m * top_k * inter * 4, "moe_mid")?,
                moe_slot_out: alloc_buf(&device, max_m * top_k * h * 4, "moe_slot_out")?,
                moe_out: alloc_buf(&device, max_m * h * 4, "moe_out")?,
                wb_delta: alloc_buf(&device, max_m * h * 4, "wb_delta")?,
                last_cur: alloc_buf(&device, h * 4, "last_cur")?,
                last_blocks: alloc_buf(&device, max_blocks * h * 4, "last_blocks")?,
                last_mixed: alloc_buf(&device, h * 4, "last_mixed")?,
                last_final: alloc_buf(&device, h * 4, "last_final")?,
                last_logits: alloc_buf(&device, cfg.vocab_size.max(1) * 4, "last_logits")?,
            };

            Ok(Self {
                output_res_query: alloc_f32_buf(&device, output_res_query, "out_rq")?,
                final_norm: alloc_f32_buf(&device, final_norm, "final_norm")?,
                lm_head,
                device,
                queue,
                cfg,
                psos,
                layers,
                loop_layers,
                slots,
                sc,
                tile_m,
                saved_prelude_blocks: 0,
                saved_n_blocks: 0,
            })
        }

        /// Active prefill tile size (`8..=256`).
        #[must_use]
        pub const fn tile_size(&self) -> usize {
            self.tile_m
        }

        /// Resets all 48 GPU KV + ShortConv slots in `O(1)`.
        pub fn reset_slots(&mut self) {
            for s in &mut self.slots {
                s.reset();
            }
        }

        /// Imports full KV + ShortConv state from a host `Inkling2CausalDecodeSession` snapshot.
        pub fn import_host_slots(
            &mut self,
            host_slots: &[MetalInk2HostSlotRef<'_>],
        ) -> CoreResult<()> {
            if host_slots.len() != self.slots.len() {
                return Err(CoreError::InvalidLayout(
                    "MetalInk2BatchedCausalGraph import_host_slots slot count mismatch",
                ));
            }
            for (gpu_s, host_s) in self.slots.iter_mut().zip(host_slots.iter()) {
                let len = host_s.pos_cache.len();
                let kv_elems = len * gpu_s.kv_dim;
                if host_s.k_flat.len() != kv_elems || host_s.v_flat.len() != kv_elems {
                    return Err(CoreError::InvalidLayout(
                        "MetalInk2BatchedCausalGraph import_host_slots flat KV length mismatch",
                    ));
                }
                let needed = if gpu_s.is_swa {
                    len + self.sc.max_m + 4
                } else {
                    len + self.sc.max_m
                };
                gpu_s.ensure_capacity(&self.device, needed, self.cfg.context_limit)?;
                gpu_s.cached_len = len;
                unsafe {
                    if kv_elems > 0 {
                        core::ptr::copy_nonoverlapping(
                            host_s.k_flat.as_ptr(),
                            gpu_s.k_cache.contents().as_ptr().cast::<f32>(),
                            kv_elems,
                        );
                        core::ptr::copy_nonoverlapping(
                            host_s.v_flat.as_ptr(),
                            gpu_s.v_cache.contents().as_ptr().cast::<f32>(),
                            kv_elems,
                        );
                        let pos_dst = gpu_s.pos_cache.contents().as_ptr().cast::<u32>();
                        for (i, &p) in host_s.pos_cache.iter().enumerate() {
                            *pos_dst.add(i) = p as u32;
                        }
                    }
                    if gpu_s.hist_len > 0 {
                        core::ptr::copy_nonoverlapping(
                            host_s.k_conv_hist.as_ptr(),
                            gpu_s.k_conv_hist.contents().as_ptr().cast::<f32>(),
                            host_s.k_conv_hist.len(),
                        );
                        core::ptr::copy_nonoverlapping(
                            host_s.v_conv_hist.as_ptr(),
                            gpu_s.v_conv_hist.contents().as_ptr().cast::<f32>(),
                            host_s.v_conv_hist.len(),
                        );
                        core::ptr::copy_nonoverlapping(
                            host_s.attn_post_hist.as_ptr(),
                            gpu_s.attn_post_hist.contents().as_ptr().cast::<f32>(),
                            host_s.attn_post_hist.len(),
                        );
                        core::ptr::copy_nonoverlapping(
                            host_s.ffn_post_hist.as_ptr(),
                            gpu_s.ffn_post_hist.contents().as_ptr().cast::<f32>(),
                            host_s.ffn_post_hist.len(),
                        );
                    }
                }
            }
            Ok(())
        }

        /// Mirrors the newly updated KV tail + ShortConv history of `slot_idx` back into host buffers.
        #[allow(clippy::too_many_arguments)]
        pub fn sync_slot_tail_to_host(
            &self,
            slot_idx: usize,
            prev_host_len: usize,
            batch_m: usize,
            k_flat: &mut Vec<f32>,
            v_flat: &mut Vec<f32>,
            pos_cache: &mut Vec<usize>,
            k_hist: &mut [f32],
            v_hist: &mut [f32],
            attn_hist: &mut [f32],
            ffn_hist: &mut [f32],
        ) {
            let s = &self.slots[slot_idx];
            let kvd = s.kv_dim;
            unsafe {
                let kp = s.k_cache.contents().as_ptr().cast::<f32>();
                let vp = s.v_cache.contents().as_ptr().cast::<f32>();
                let pp = s.pos_cache.contents().as_ptr().cast::<u32>();
                if !s.is_swa || prev_host_len + batch_m <= s.window_size {
                    let add_elems = batch_m * kvd;
                    k_flat.extend_from_slice(core::slice::from_raw_parts(
                        kp.add(prev_host_len * kvd),
                        add_elems,
                    ));
                    v_flat.extend_from_slice(core::slice::from_raw_parts(
                        vp.add(prev_host_len * kvd),
                        add_elems,
                    ));
                    let p_slice = core::slice::from_raw_parts(pp.add(prev_host_len), batch_m);
                    pos_cache.extend(p_slice.iter().map(|&x| x as usize));
                } else {
                    let tot = s.cached_len * kvd;
                    k_flat.clear();
                    v_flat.clear();
                    pos_cache.clear();
                    k_flat.extend_from_slice(core::slice::from_raw_parts(kp, tot));
                    v_flat.extend_from_slice(core::slice::from_raw_parts(vp, tot));
                    let p_slice = core::slice::from_raw_parts(pp, s.cached_len);
                    pos_cache.extend(p_slice.iter().map(|&x| x as usize));
                }
                if s.hist_len > 0 {
                    k_hist.copy_from_slice(core::slice::from_raw_parts(
                        s.k_conv_hist.contents().as_ptr().cast::<f32>(),
                        k_hist.len(),
                    ));
                    v_hist.copy_from_slice(core::slice::from_raw_parts(
                        s.v_conv_hist.contents().as_ptr().cast::<f32>(),
                        v_hist.len(),
                    ));
                    attn_hist.copy_from_slice(core::slice::from_raw_parts(
                        s.attn_post_hist.contents().as_ptr().cast::<f32>(),
                        attn_hist.len(),
                    ));
                    ffn_hist.copy_from_slice(core::slice::from_raw_parts(
                        s.ffn_post_hist.contents().as_ptr().cast::<f32>(),
                        ffn_hist.len(),
                    ));
                }
            }
        }
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
mod imp {
    use std::sync::Arc;

    use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

    use super::{
        MetalInk2CausalGraphConfig, MetalInk2HostSlotRef, MetalInk2LayerInit,
        MetalInk2LoopLayerInit,
    };
    use crate::metal_ds41_gemv::Ds41SharedBuffer;

    /// Non-Metal compile stub for [`MetalInk2BatchedCausalGraph`].
    pub struct MetalInk2BatchedCausalGraph;

    impl MetalInk2BatchedCausalGraph {
        pub fn try_new(
            _cfg: MetalInk2CausalGraphConfig,
            _layer_inits: &[MetalInk2LayerInit<'_>],
            _loop_inits: &[MetalInk2LoopLayerInit<'_>],
            _output_res_query: &[f32],
            _final_norm: &[f32],
            _lm_head: Arc<Ds41SharedBuffer>,
        ) -> CoreResult<Self> {
            Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "MetalInk2BatchedCausalGraph::try_new",
                "MetalInk2BatchedCausalGraph requires macOS/iOS with feature `metal`",
            ))
        }

        #[must_use]
        pub const fn tile_size(&self) -> usize {
            1
        }

        pub fn reset_slots(&mut self) {}

        pub fn import_host_slots(
            &mut self,
            _host_slots: &[MetalInk2HostSlotRef<'_>],
        ) -> CoreResult<()> {
            Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "import_host_slots",
                "MetalInk2BatchedCausalGraph requires macOS/iOS with feature `metal`",
            ))
        }

        #[allow(clippy::too_many_arguments)]
        pub fn sync_slot_tail_to_host(
            &self,
            _slot_idx: usize,
            _prev_host_len: usize,
            _batch_m: usize,
            _k_flat: &mut Vec<f32>,
            _v_flat: &mut Vec<f32>,
            _pos_cache: &mut Vec<usize>,
            _k_hist: &mut [f32],
            _v_hist: &mut [f32],
            _attn_hist: &mut [f32],
            _ffn_hist: &mut [f32],
        ) {
        }

        pub fn run_chunk_pass0(
            &mut self,
            _start_pos: usize,
            _norm_emb_batch: &[f32],
            _batch_m: usize,
            _loop1_only: bool,
        ) -> CoreResult<Vec<f32>> {
            Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "run_chunk_pass0",
                "MetalInk2BatchedCausalGraph requires macOS/iOS with feature `metal`",
            ))
        }

        pub fn run_chunk_remaining_passes(
            &mut self,
            _start_pos: usize,
            _batch_m: usize,
            _writeback_site: Option<(usize, usize)>,
            _writeback_deltas: Option<&[f32]>,
            _compute_last_logits: bool,
        ) -> CoreResult<(Vec<f32>, Vec<f32>)> {
            Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "run_chunk_remaining_passes",
                "MetalInk2BatchedCausalGraph requires macOS/iOS with feature `metal`",
            ))
        }
    }
}

pub use imp::MetalInk2BatchedCausalGraph;
