//! GPU-resident `dspark` (Block-8 DFlash + Markov RNN head) speculative drafter
//! attached to `MetalResidentInkling2Session`.
//!
//! Shares the target model's `token_embd` and `output.weight` directly on GPU with
//! zero duplicate VRAM and reads target feature taps (`[5, 23, 41, 48]`) straight from
//! the target's GPU buffer without host roundtrips.

#![allow(dead_code)]

use crate::metal_inkling2_dspark_msl::MAX_DSPARK_BLOCK_SIZE;

/// Hyperparameters for a `dspark` Block-8 speculative drafter.
#[derive(Clone, Debug)]
pub struct DsparkConfig {
    pub block_count: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub block_size: usize,
    pub markov_rank: usize,
    pub n_target: usize,
    pub sliding_window: usize,
    pub is_swa_layer: Vec<bool>,
    pub rms_norm_eps: f32,
    pub rope_freq_base: f32,
    pub max_seq_len: usize,
}

/// Per-layer weights for one `dspark` transformer block.
pub struct DsparkLayerUpload {
    pub ctx_mix: Vec<f32>,
    pub ctx_norm: Vec<f32>,
    pub attn_k_ctx_q8: Vec<u8>,
    pub attn_v_ctx_q8: Vec<u8>,
    pub attn_k_ctx_norm: Vec<f32>,
    pub attn_norm: Vec<f32>,
    pub wq_q8: Vec<u8>,
    pub wk_q8: Vec<u8>,
    pub wv_q8: Vec<u8>,
    pub attn_q_norm: Vec<f32>,
    pub attn_k_norm: Vec<f32>,
    pub wo_q8: Vec<u8>,
    pub ffn_norm: Vec<f32>,
    pub ffn_gate_q8: Vec<u8>,
    pub ffn_up_q8: Vec<u8>,
    pub ffn_down_q8: Vec<u8>,
}

/// Full GPU upload payload for `dspark-Inkling-2-Mini-Q8_0.gguf`.
pub struct DsparkModelUpload {
    pub config: DsparkConfig,
    pub token_embd_norm: Vec<f32>,
    pub mask_embd: Vec<f32>,
    pub output_norm: Vec<f32>,
    pub markov_ctx_mix: Vec<f32>,
    pub markov_ctx_norm: Vec<f32>,
    /// FP16 little-endian bytes for `joint_proj.weight` (`[3 * rank, 2 * rank + 2 * n_embd]`).
    pub joint_proj_f16: Vec<u8>,
    pub joint_proj_bias: Vec<f32>,
    /// FP16 little-endian bytes for `markov_w1.weight` (`[vocab_size, rank]`).
    pub markov_w1_f16: Vec<u8>,
    /// Q8_0 bytes for `markov_w2.weight` (`[vocab_size, rank]`).
    pub markov_w2_q8: Vec<u8>,
    pub markov_w2_bias: Vec<f32>,
    pub layers: Vec<DsparkLayerUpload>,
}

pub(crate) fn validate_dspark_upload(u: &DsparkModelUpload) -> Result<(), String> {
    let c = &u.config;
    if c.block_count == 0 || u.layers.len() != c.block_count {
        return Err(format!(
            "dspark layer count mismatch: {} vs {}",
            u.layers.len(),
            c.block_count
        ));
    }
    if c.block_size < 2 || c.block_size > MAX_DSPARK_BLOCK_SIZE {
        return Err(format!(
            "dspark block_size {} outside 2..={MAX_DSPARK_BLOCK_SIZE}",
            c.block_size
        ));
    }
    if c.is_swa_layer.len() != c.block_count {
        return Err("dspark is_swa_layer length mismatch".to_string());
    }
    Ok(())
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
mod imp {
    use core::ffi::c_void;
    use std::time::Instant;

    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, ProtocolObject};
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLComputePipelineState, MTLDevice,
    };

    use crate::metal_gpu_exec::imp::{
        MtlSize, alloc_shared_buffer, check_command_buffer_status, compile_library,
        create_shared_f32_buffer, create_shared_u8_buffer, pipeline_from_library,
    };
    use crate::metal_inkling2_dspark_msl::{
        MAX_DSPARK_BLOCK_SIZE, build_inkling2_dspark_msl_source,
    };
    use crate::metal_inkling2_resident::MetalResidentInkling2Session;
    use crate::metal_inkling2_verify_msl::MAX_INK2_VERIFY_BATCH;

    use super::{DsparkConfig, DsparkModelUpload, validate_dspark_upload};

    type MtlBuf = Retained<ProtocolObject<dyn MTLBuffer>>;
    type MtlPso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DspCtxMixParams {
        n_embd: u32,
        n_target: u32,
        batch_m: u32,
        eps: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DspGemmQ8Params {
        in_dim: u32,
        out_dim: u32,
        blocks: u32,
        batch_m: u32,
        x_tok_stride: u32,
        out_tok_stride: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DspKvInjectParams {
        n_head_kv: u32,
        head_dim: u32,
        start_pos: u32,
        batch_m: u32,
        eps: f32,
        rope_theta: f32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DspBlockBuildParams {
        n_embd: u32,
        blocks: u32,
        block_size: u32,
        eps: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DspRmsNormParams {
        n_embd: u32,
        batch_m: u32,
        eps: f32,
        _pad0: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DspQkNormRopeParams {
        n_head: u32,
        n_head_kv: u32,
        head_dim: u32,
        block_size: u32,
        anchor_pos: u32,
        eps: f32,
        rope_theta: f32,
        _pad0: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DspAttnParams {
        n_head: u32,
        n_head_kv: u32,
        head_dim: u32,
        block_size: u32,
        ctx_start: u32,
        ctx_end: u32,
        qk_scale: f32,
        _pad0: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DspSwiGluParams {
        in_dim: u32,
        n_ff: u32,
        blocks: u32,
        block_size: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DspLmHeadF16Params {
        in_dim: u32,
        vocab_size: u32,
        blocks: u32,
        n_draft: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DspMarkovPackParams {
        n_embd: u32,
        rank: u32,
        draft_idx: u32,
        _pad0: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DspJointProjParams {
        in_dim: u32,
        out_dim: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DspW2ArgmaxParams {
        rank: u32,
        vocab_size: u32,
        blocks: u32,
        draft_idx: u32,
        n_groups: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DspArgmax2Params {
        n_groups: u32,
        out_slot: u32,
        _pad0: u32,
        _pad1: u32,
    }

    struct DsparkPipelines {
        ctx_mix_norm: MtlPso,
        gemm_q8_0: MtlPso,
        gemm_q8_0_res: MtlPso,
        kv_ctx_norm_rope_store: MtlPso,
        build_block_inp: MtlPso,
        rmsnorm: MtlPso,
        qk_norm_rope: MtlPso,
        gqa_block_noncausal: MtlPso,
        ffn_swiglu_q8_0: MtlPso,
        lmhead_q8_to_f16: MtlPso,
        markov_pack: MtlPso,
        joint_proj_f16: MtlPso,
        markov_rnn_update: MtlPso,
        w2_q8_add_base_argmax1: MtlPso,
        argmax_stage2: MtlPso,
    }

    struct GpuDsparkLayer {
        is_swa: bool,
        ctx_mix: MtlBuf,
        ctx_norm: MtlBuf,
        attn_k_ctx: MtlBuf,
        attn_v_ctx: MtlBuf,
        attn_k_ctx_norm: MtlBuf,
        attn_norm: MtlBuf,
        wq: MtlBuf,
        wk: MtlBuf,
        wv: MtlBuf,
        attn_q_norm: MtlBuf,
        attn_k_norm: MtlBuf,
        wo: MtlBuf,
        ffn_norm: MtlBuf,
        ffn_gate: MtlBuf,
        ffn_up: MtlBuf,
        ffn_down: MtlBuf,
        ctx_k_cache: MtlBuf, // [max_seq_len, kv_dim] FP16
        ctx_v_cache: MtlBuf, // [max_seq_len, kv_dim] FP16
    }

    struct GpuDsparkScratch {
        ctx_mixed: MtlBuf,       // [M, n_embd]
        ctx_k_raw: MtlBuf,       // [M, kv_dim]
        ctx_v_raw: MtlBuf,       // [M, kv_dim]
        f_rnn_batch: MtlBuf,     // [M, n_embd]
        f_rnn_last: MtlBuf,      // [n_embd] (committed last token's f_rnn)
        draft_toks: MtlBuf,      // [block_size] u32 (slot 0 = anchor, 1.. = drafts)
        inp_l: MtlBuf,           // [block_size, n_embd]
        normed: MtlBuf,          // [block_size, n_embd]
        q_buf: MtlBuf,           // [block_size, q_dim]
        k_buf: MtlBuf,           // [block_size, kv_dim]
        v_buf: MtlBuf,           // [block_size, kv_dim]
        attn_out: MtlBuf,        // [block_size, q_dim]
        ffn_inp: MtlBuf,         // [block_size, n_embd]
        ffn_mid: MtlBuf,         // [block_size, n_ff]
        hidden: MtlBuf,          // [block_size, n_embd]
        base_logits_f16: MtlBuf, // [(block_size - 1) * vocab_size] FP16
        joint_in: MtlBuf,        // [2 * rank + 2 * n_embd]
        joint_out: MtlBuf,       // [3 * rank]
        rnn_state: MtlBuf,       // [rank]
        markov_vec: MtlBuf,      // [rank]
        partial_vals: MtlBuf,    // [w2_groups]
        partial_idx: MtlBuf,     // [w2_groups] u32
        w2_groups: usize,
    }

    fn memory_barrier(encoder: &AnyObject) {
        // SAFETY: active concurrent MTLComputeCommandEncoder; scope 1 = Buffers.
        unsafe {
            let _: () = msg_send![encoder, memoryBarrierWithScope: 1_usize];
        }
    }

    fn upload_f32(device: &ProtocolObject<dyn MTLDevice>, data: &[f32]) -> Result<MtlBuf, String> {
        create_shared_f32_buffer(device, data).map_err(|e| format!("{e:?}"))
    }

    fn upload_u8(device: &ProtocolObject<dyn MTLDevice>, data: &[u8]) -> Result<MtlBuf, String> {
        create_shared_u8_buffer(device, data).map_err(|e| format!("{e:?}"))
    }

    fn alloc_zeroed(
        device: &ProtocolObject<dyn MTLDevice>,
        bytes: usize,
    ) -> Result<MtlBuf, String> {
        let buf = alloc_shared_buffer(device, bytes.max(4)).map_err(|e| format!("{e:?}"))?;
        let len = buf.length();
        // SAFETY: shared buffer is writable for `len` bytes.
        unsafe {
            core::ptr::write_bytes(buf.contents().as_ptr().cast::<u8>(), 0, len);
        }
        Ok(buf)
    }

    /// Single-`MTLCommandBuffer` GPU-resident `dspark` Block-8 speculative drafter.
    pub struct MetalInkling2DsparkDrafter {
        cfg: DsparkConfig,
        psos: DsparkPipelines,
        token_embd_norm: MtlBuf,
        mask_embd: MtlBuf,
        output_norm: MtlBuf,
        markov_ctx_mix: MtlBuf,
        markov_ctx_norm: MtlBuf,
        joint_proj_f16: MtlBuf,
        joint_proj_bias: MtlBuf,
        markov_w1_f16: MtlBuf,
        markov_w2_q8: MtlBuf,
        markov_w2_bias: MtlBuf,
        layers: Vec<GpuDsparkLayer>,
        scratch: GpuDsparkScratch,
        kv_cap: usize,
        ctx_len: usize,
        profile: bool,
    }

    // SAFETY: Metal objects are thread-safe; mutable methods require `&mut self`.
    unsafe impl Send for MetalInkling2DsparkDrafter {}

    impl MetalInkling2DsparkDrafter {
        /// Uploads the 3-layer DSpark drafter weights onto the target session's Metal device.
        pub fn new(
            target: &MetalResidentInkling2Session,
            upload: DsparkModelUpload,
        ) -> Result<Self, String> {
            validate_dspark_upload(&upload)?;
            let cfg = upload.config;
            let device = target.shared_device_mtl();
            let msl_src = build_inkling2_dspark_msl_source();
            let lib = compile_library(device, &msl_src)
                .map_err(|e| format!("DSpark MSL compile failed: {e:?}"))?;
            let pso = |name: &str| {
                pipeline_from_library(device, &lib, name)
                    .map_err(|e| format!("DSpark PSO `{name}` failed: {e:?}"))
            };
            let psos = DsparkPipelines {
                ctx_mix_norm: pso("tv_dsp_ctx_mix_norm")?,
                gemm_q8_0: pso("tv_dsp_gemm_q8_0")?,
                gemm_q8_0_res: pso("tv_dsp_gemm_q8_0_res")?,
                kv_ctx_norm_rope_store: pso("tv_dsp_kv_ctx_norm_rope_store")?,
                build_block_inp: pso("tv_dsp_build_block_inp")?,
                rmsnorm: pso("tv_dsp_rmsnorm")?,
                qk_norm_rope: pso("tv_dsp_qk_norm_rope")?,
                gqa_block_noncausal: pso("tv_dsp_gqa_block_noncausal")?,
                ffn_swiglu_q8_0: pso("tv_dsp_ffn_swiglu_q8_0")?,
                lmhead_q8_to_f16: pso("tv_dsp_lmhead_q8_to_f16")?,
                markov_pack: pso("tv_dsp_markov_pack")?,
                joint_proj_f16: pso("tv_dsp_joint_proj_f16")?,
                markov_rnn_update: pso("tv_dsp_markov_rnn_update")?,
                w2_q8_add_base_argmax1: pso("tv_dsp_w2_q8_add_base_argmax1")?,
                argmax_stage2: pso("tv_dsp_argmax_stage2")?,
            };

            let kv_dim = cfg.n_head_kv * cfg.head_dim;
            let q_dim = cfg.n_head * cfg.head_dim;
            let initial_kv_cap = cfg.max_seq_len.clamp(64, 16_384);
            let kv_cache_bytes = initial_kv_cap * kv_dim * 2;
            let mut layers = Vec::with_capacity(cfg.block_count);
            for (il, l) in upload.layers.into_iter().enumerate() {
                layers.push(GpuDsparkLayer {
                    is_swa: cfg.is_swa_layer[il],
                    ctx_mix: upload_f32(device, &l.ctx_mix)?,
                    ctx_norm: upload_f32(device, &l.ctx_norm)?,
                    attn_k_ctx: upload_u8(device, &l.attn_k_ctx_q8)?,
                    attn_v_ctx: upload_u8(device, &l.attn_v_ctx_q8)?,
                    attn_k_ctx_norm: upload_f32(device, &l.attn_k_ctx_norm)?,
                    attn_norm: upload_f32(device, &l.attn_norm)?,
                    wq: upload_u8(device, &l.wq_q8)?,
                    wk: upload_u8(device, &l.wk_q8)?,
                    wv: upload_u8(device, &l.wv_q8)?,
                    attn_q_norm: upload_f32(device, &l.attn_q_norm)?,
                    attn_k_norm: upload_f32(device, &l.attn_k_norm)?,
                    wo: upload_u8(device, &l.wo_q8)?,
                    ffn_norm: upload_f32(device, &l.ffn_norm)?,
                    ffn_gate: upload_u8(device, &l.ffn_gate_q8)?,
                    ffn_up: upload_u8(device, &l.ffn_up_q8)?,
                    ffn_down: upload_u8(device, &l.ffn_down_q8)?,
                    ctx_k_cache: alloc_zeroed(device, kv_cache_bytes)?,
                    ctx_v_cache: alloc_zeroed(device, kv_cache_bytes)?,
                });
            }

            let m = MAX_INK2_VERIFY_BATCH;
            let b = MAX_DSPARK_BLOCK_SIZE;
            let n_draft_max = b - 1;
            let w2_groups = cfg.vocab_size.div_ceil(16);
            let scratch = GpuDsparkScratch {
                ctx_mixed: alloc_zeroed(device, m * cfg.n_embd * 4)?,
                ctx_k_raw: alloc_zeroed(device, m * kv_dim * 4)?,
                ctx_v_raw: alloc_zeroed(device, m * kv_dim * 4)?,
                f_rnn_batch: alloc_zeroed(device, m * cfg.n_embd * 4)?,
                f_rnn_last: alloc_zeroed(device, cfg.n_embd * 4)?,
                draft_toks: alloc_zeroed(device, b * 4)?,
                inp_l: alloc_zeroed(device, b * cfg.n_embd * 4)?,
                normed: alloc_zeroed(device, b * cfg.n_embd * 4)?,
                q_buf: alloc_zeroed(device, b * q_dim * 4)?,
                k_buf: alloc_zeroed(device, b * kv_dim * 4)?,
                v_buf: alloc_zeroed(device, b * kv_dim * 4)?,
                attn_out: alloc_zeroed(device, b * q_dim * 4)?,
                ffn_inp: alloc_zeroed(device, b * cfg.n_embd * 4)?,
                ffn_mid: alloc_zeroed(device, b * cfg.n_ff * 4)?,
                hidden: alloc_zeroed(device, b * cfg.n_embd * 4)?,
                base_logits_f16: alloc_zeroed(device, n_draft_max * cfg.vocab_size * 2)?,
                joint_in: alloc_zeroed(device, (2 * cfg.markov_rank + 2 * cfg.n_embd) * 4)?,
                joint_out: alloc_zeroed(device, 3 * cfg.markov_rank * 4)?,
                rnn_state: alloc_zeroed(device, cfg.markov_rank * 4)?,
                markov_vec: alloc_zeroed(device, cfg.markov_rank * 4)?,
                partial_vals: alloc_zeroed(device, w2_groups * 4)?,
                partial_idx: alloc_zeroed(device, w2_groups * 4)?,
                w2_groups,
            };

            let profile = std::env::var("TV_INKLING2_PROFILE")
                .map(|v| v != "0" && !v.is_empty())
                .unwrap_or(false);

            Ok(Self {
                cfg,
                psos,
                token_embd_norm: upload_f32(device, &upload.token_embd_norm)?,
                mask_embd: upload_f32(device, &upload.mask_embd)?,
                output_norm: upload_f32(device, &upload.output_norm)?,
                markov_ctx_mix: upload_f32(device, &upload.markov_ctx_mix)?,
                markov_ctx_norm: upload_f32(device, &upload.markov_ctx_norm)?,
                joint_proj_f16: upload_u8(device, &upload.joint_proj_f16)?,
                joint_proj_bias: upload_f32(device, &upload.joint_proj_bias)?,
                markov_w1_f16: upload_u8(device, &upload.markov_w1_f16)?,
                markov_w2_q8: upload_u8(device, &upload.markov_w2_q8)?,
                markov_w2_bias: upload_f32(device, &upload.markov_w2_bias)?,
                layers,
                scratch,
                kv_cap: initial_kv_cap,
                ctx_len: 0,
                profile,
            })
        }

        /// Resets the drafter's injected context length to 0.
        pub fn reset_state(&mut self) {
            self.ctx_len = 0;
        }

        /// Returns the number of target context positions currently injected in DSpark's KV cache.
        #[must_use]
        pub fn ctx_len(&self) -> usize {
            self.ctx_len
        }

        pub(crate) fn set_ctx_len(&mut self, len: usize) {
            self.ctx_len = len;
        }

        pub(crate) fn f_rnn_last_mtl(&self) -> &MtlBuf {
            &self.scratch.f_rnn_last
        }

        fn ensure_ctx_kv_capacity(
            &mut self,
            target: &MetalResidentInkling2Session,
            required: usize,
        ) -> Result<(), String> {
            if required > self.cfg.max_seq_len {
                return Err("DSpark context cache exceeded max_seq_len".to_string());
            }
            if required <= self.kv_cap {
                return Ok(());
            }
            let old_cap = self.kv_cap;
            let mut new_cap = old_cap.max(64);
            while new_cap < required {
                new_cap = new_cap.saturating_mul(2);
            }
            new_cap = new_cap.min(self.cfg.max_seq_len).max(required);
            let device = target.shared_device_mtl();
            let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
            let new_bytes = new_cap * kv_dim * 2;
            let mut replacements: Vec<(MtlBuf, MtlBuf)> = Vec::with_capacity(self.layers.len());
            for _ in 0..self.layers.len() {
                replacements.push((
                    alloc_zeroed(device, new_bytes)?,
                    alloc_zeroed(device, new_bytes)?,
                ));
            }
            let live = self.ctx_len;
            if live > 0 {
                let queue = target.shared_queue_mtl();
                let cmd_buf = queue
                    .commandBuffer()
                    .ok_or_else(|| "commandBuffer returned nil".to_string())?;
                // SAFETY: `cmd_buf` is valid; `blitCommandEncoder` returns an active blit encoder.
                let blit: Option<Retained<AnyObject>> =
                    unsafe { msg_send![&*cmd_buf, blitCommandEncoder] };
                let blit = blit.ok_or_else(|| "blitCommandEncoder returned nil".to_string())?;
                let copy_bytes = live * kv_dim * 2;
                // SAFETY: active blit encoder; copy sizes are within old and new buffers.
                unsafe {
                    for (layer, (k_new, v_new)) in self.layers.iter().zip(replacements.iter()) {
                        let len = copy_bytes.min(layer.ctx_k_cache.length());
                        let _: () = msg_send![
                            &*blit,
                            copyFromBuffer: &*layer.ctx_k_cache,
                            sourceOffset: 0_usize,
                            toBuffer: &**k_new,
                            destinationOffset: 0_usize,
                            size: len
                        ];
                        let _: () = msg_send![
                            &*blit,
                            copyFromBuffer: &*layer.ctx_v_cache,
                            sourceOffset: 0_usize,
                            toBuffer: &**v_new,
                            destinationOffset: 0_usize,
                            size: len
                        ];
                    }
                    let _: () = msg_send![&*blit, endEncoding];
                }
                cmd_buf.commit();
                cmd_buf.waitUntilCompleted();
                check_command_buffer_status(&cmd_buf).map_err(|e| format!("{e:?}"))?;
            }
            for (layer, (k_new, v_new)) in self.layers.iter_mut().zip(replacements) {
                layer.ctx_k_cache = k_new;
                layer.ctx_v_cache = v_new;
            }
            self.kv_cap = new_cap;
            if self.profile {
                eprintln!(
                    "[dspark-kv] dynamically grew ctx KV capacity {old_cap} -> {new_cap} (max_seq_len={})",
                    self.cfg.max_seq_len
                );
            }
            Ok(())
        }

        /// Injects `count` (`1..=128`) prefilled target tokens' tapped features (`[5, 23, 41, 48]`)
        /// directly from `target.prefill_taps_mtl_buffer()` into DSpark's 3-layer context KV cache
        /// in chunks of 8 inside ONE single concurrent `MTLCommandBuffer`, updating `f_rnn_last`
        /// from the final token (`count - 1`).
        pub fn inject_from_prefill_taps(
            &mut self,
            target: &MetalResidentInkling2Session,
            start_pos: usize,
            count: usize,
        ) -> Result<(), String> {
            if count == 0 {
                return Ok(());
            }
            if start_pos + count > self.cfg.max_seq_len {
                return Err("DSpark context cache exceeded max_seq_len".to_string());
            }
            self.ensure_ctx_kv_capacity(target, start_pos + count)?;
            let Some(taps) = target.prefill_taps_mtl_buffer() else {
                return self.inject_from_target(target, start_pos, count);
            };
            let queue = target.shared_queue_mtl();
            let cmd_buf = queue
                .commandBuffer()
                .ok_or_else(|| "commandBuffer returned nil".to_string())?;
            // SAFETY: `cmd_buf` is valid; dispatch type 1 = MTLDispatchTypeConcurrent.
            let encoder: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd_buf, computeCommandEncoderWithDispatchType: 1_usize] };
            let encoder = encoder
                .ok_or_else(|| "computeCommandEncoderWithDispatchType returned nil".to_string())?;

            let n_embd = self.cfg.n_embd;
            let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
            let tap_tok_bytes = self.cfg.n_target * n_embd * core::mem::size_of::<f32>();
            let tptg256 = MtlSize {
                width: 256,
                height: 1,
                depth: 1,
            };
            let tptg128 = MtlSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            let tg1 = MtlSize {
                width: 1,
                height: 1,
                depth: 1,
            };

            // Compute f_rnn for the final prefilled token (`count - 1`) into `f_rnn_last`.
            let last_tap_byte_off = (count - 1) * tap_tok_bytes;
            let mix_last_p = DspCtxMixParams {
                n_embd: n_embd as u32,
                n_target: self.cfg.n_target as u32,
                batch_m: 1,
                eps: self.cfg.rms_norm_eps,
            };
            // SAFETY: active encoder; buffers remain alive past completion.
            unsafe {
                let _: () = msg_send![&*encoder, setComputePipelineState: &*self.psos.ctx_mix_norm];
                let _: () = msg_send![&*encoder, setBuffer: &**taps, offset: last_tap_byte_off, atIndex: 0_usize];
                let _: () = msg_send![&*encoder, setBuffer: &*self.markov_ctx_mix, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![&*encoder, setBuffer: &*self.markov_ctx_norm, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.f_rnn_last, offset: 0_usize, atIndex: 3_usize];
                let _: () = msg_send![
                    &*encoder,
                    setBytes: core::ptr::from_ref(&mix_last_p).cast::<c_void>(),
                    length: core::mem::size_of::<DspCtxMixParams>(),
                    atIndex: 4_usize
                ];
                let _: () =
                    msg_send![&*encoder, dispatchThreadgroups: tg1, threadsPerThreadgroup: tptg256];
            }

            let mut off = 0_usize;
            while off < count {
                let c = (count - off).min(MAX_INK2_VERIFY_BATCH);
                let tap_off_bytes = off * tap_tok_bytes;
                let mix_p = DspCtxMixParams {
                    n_embd: n_embd as u32,
                    n_target: self.cfg.n_target as u32,
                    batch_m: c as u32,
                    eps: self.cfg.rms_norm_eps,
                };
                let tg_m = MtlSize {
                    width: c,
                    height: 1,
                    depth: 1,
                };
                let kv_inj_p = DspKvInjectParams {
                    n_head_kv: self.cfg.n_head_kv as u32,
                    head_dim: self.cfg.head_dim as u32,
                    start_pos: (start_pos + off) as u32,
                    batch_m: c as u32,
                    eps: self.cfg.rms_norm_eps,
                    rope_theta: self.cfg.rope_freq_base,
                    _pad0: 0,
                    _pad1: 0,
                };
                let tg_kv = MtlSize {
                    width: self.cfg.n_head_kv,
                    height: c,
                    depth: 1,
                };
                for layer in &self.layers {
                    // SAFETY: active encoder; buffers remain alive past completion.
                    unsafe {
                        let _: () =
                            msg_send![&*encoder, setComputePipelineState: &*self.psos.ctx_mix_norm];
                        let _: () = msg_send![&*encoder, setBuffer: &**taps, offset: tap_off_bytes, atIndex: 0_usize];
                        let _: () = msg_send![&*encoder, setBuffer: &*layer.ctx_mix, offset: 0_usize, atIndex: 1_usize];
                        let _: () = msg_send![&*encoder, setBuffer: &*layer.ctx_norm, offset: 0_usize, atIndex: 2_usize];
                        let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.ctx_mixed, offset: 0_usize, atIndex: 3_usize];
                        let _: () = msg_send![
                            &*encoder,
                            setBytes: core::ptr::from_ref(&mix_p).cast::<c_void>(),
                            length: core::mem::size_of::<DspCtxMixParams>(),
                            atIndex: 4_usize
                        ];
                        let _: () = msg_send![&*encoder, dispatchThreadgroups: tg_m, threadsPerThreadgroup: tptg256];
                    }
                    memory_barrier(&encoder);
                    self.encode_gemm_q8(
                        &encoder,
                        &self.scratch.ctx_mixed,
                        &layer.attn_k_ctx,
                        &self.scratch.ctx_k_raw,
                        n_embd,
                        kv_dim,
                        c,
                    );
                    self.encode_gemm_q8(
                        &encoder,
                        &self.scratch.ctx_mixed,
                        &layer.attn_v_ctx,
                        &self.scratch.ctx_v_raw,
                        n_embd,
                        kv_dim,
                        c,
                    );
                    memory_barrier(&encoder);
                    // SAFETY: active encoder; buffers remain alive past completion.
                    unsafe {
                        let _: () = msg_send![
                            &*encoder,
                            setComputePipelineState: &*self.psos.kv_ctx_norm_rope_store
                        ];
                        let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.ctx_k_raw, offset: 0_usize, atIndex: 0_usize];
                        let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.ctx_v_raw, offset: 0_usize, atIndex: 1_usize];
                        let _: () = msg_send![&*encoder, setBuffer: &*layer.attn_k_ctx_norm, offset: 0_usize, atIndex: 2_usize];
                        let _: () = msg_send![&*encoder, setBuffer: &*layer.ctx_k_cache, offset: 0_usize, atIndex: 3_usize];
                        let _: () = msg_send![&*encoder, setBuffer: &*layer.ctx_v_cache, offset: 0_usize, atIndex: 4_usize];
                        let _: () = msg_send![
                            &*encoder,
                            setBytes: core::ptr::from_ref(&kv_inj_p).cast::<c_void>(),
                            length: core::mem::size_of::<DspKvInjectParams>(),
                            atIndex: 5_usize
                        ];
                        let _: () = msg_send![&*encoder, dispatchThreadgroups: tg_kv, threadsPerThreadgroup: tptg128];
                    }
                    memory_barrier(&encoder);
                }
                off += c;
            }

            // SAFETY: active encoder.
            unsafe {
                let _: () = msg_send![&*encoder, endEncoding];
            }
            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf).map_err(|e| format!("{e:?}"))?;
            self.ctx_len = start_pos + count;
            Ok(())
        }

        /// Returns the configured maximum draft tokens per block (`block_size - 1 = 7`).
        #[must_use]
        pub fn max_draft_tokens(&self) -> usize {
            self.cfg.block_size.saturating_sub(1)
        }

        /// Fuses `target.commit_verified_batch(count)` and DSpark `inject_from_target`
        /// into ONE concurrent `MTLCommandBuffer` (disjoint GPU buffers execute in parallel,
        /// eliminating one full CPU-GPU synchronization roundtrip every speculative step).
        pub fn commit_and_inject(
            &mut self,
            target: &mut MetalResidentInkling2Session,
            start_pos: usize,
            count: usize,
        ) -> Result<(), String> {
            self.inject_impl(target, start_pos, count, true)?;
            target.advance_seq_pos(count);
            Ok(())
        }

        /// Injects `count` (`1..=8`) accepted target tokens' tapped features (`[5, 23, 41, 48]`)
        /// directly from `target.taps_mtl_buffer()` into DSpark's 3-layer context KV cache and
        /// updates `f_rnn_last` from the final accepted token (`count - 1`).
        pub fn inject_from_target(
            &mut self,
            target: &MetalResidentInkling2Session,
            start_pos: usize,
            count: usize,
        ) -> Result<(), String> {
            self.inject_impl(target, start_pos, count, false)
        }

        fn inject_impl(
            &mut self,
            target: &MetalResidentInkling2Session,
            start_pos: usize,
            count: usize,
            also_commit_target: bool,
        ) -> Result<(), String> {
            if count == 0 {
                return Ok(());
            }
            if count > MAX_INK2_VERIFY_BATCH {
                return Err(format!(
                    "inject_from_target count={count} exceeds max batch"
                ));
            }
            if start_pos + count > self.cfg.max_seq_len {
                return Err("DSpark context cache exceeded max_seq_len".to_string());
            }
            self.ensure_ctx_kv_capacity(target, start_pos + count)?;

            let queue = target.shared_queue_mtl();
            let taps = target.taps_mtl_buffer();
            let cmd_buf = queue
                .commandBuffer()
                .ok_or_else(|| "commandBuffer returned nil".to_string())?;
            // SAFETY: `cmd_buf` is valid; dispatch type 1 = MTLDispatchTypeConcurrent.
            let encoder: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd_buf, computeCommandEncoderWithDispatchType: 1_usize] };
            let encoder = encoder
                .ok_or_else(|| "computeCommandEncoderWithDispatchType returned nil".to_string())?;

            // Target short-conv ring shifts touch disjoint buffers and run concurrently with DSpark!
            if also_commit_target {
                target.encode_commit_verified_batch(&encoder, count);
            }

            let n_embd = self.cfg.n_embd;
            let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
            let mix_p = DspCtxMixParams {
                n_embd: n_embd as u32,
                n_target: self.cfg.n_target as u32,
                batch_m: count as u32,
                eps: self.cfg.rms_norm_eps,
            };
            let tg_m = MtlSize {
                width: count,
                height: 1,
                depth: 1,
            };
            let tptg256 = MtlSize {
                width: 256,
                height: 1,
                depth: 1,
            };
            // Compute f_rnn for the last accepted token (`count - 1`) directly into `f_rnn_last`.
            let last_tap_byte_off =
                (count - 1) * self.cfg.n_target * n_embd * core::mem::size_of::<f32>();
            let mix_last_p = DspCtxMixParams {
                n_embd: n_embd as u32,
                n_target: self.cfg.n_target as u32,
                batch_m: 1,
                eps: self.cfg.rms_norm_eps,
            };
            let tg1 = MtlSize {
                width: 1,
                height: 1,
                depth: 1,
            };
            // SAFETY: active encoder; buffers remain alive past completion.
            unsafe {
                let _: () = msg_send![&*encoder, setComputePipelineState: &*self.psos.ctx_mix_norm];
                let _: () = msg_send![&*encoder, setBuffer: &**taps, offset: last_tap_byte_off, atIndex: 0_usize];
                let _: () = msg_send![&*encoder, setBuffer: &*self.markov_ctx_mix, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![&*encoder, setBuffer: &*self.markov_ctx_norm, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.f_rnn_last, offset: 0_usize, atIndex: 3_usize];
                let _: () = msg_send![
                    &*encoder,
                    setBytes: core::ptr::from_ref(&mix_last_p).cast::<c_void>(),
                    length: core::mem::size_of::<DspCtxMixParams>(),
                    atIndex: 4_usize
                ];
                let _: () =
                    msg_send![&*encoder, dispatchThreadgroups: tg1, threadsPerThreadgroup: tptg256];
            }

            // Inject K_ctx / V_ctx for each of the 3 DSpark layers.
            let kv_inj_p = DspKvInjectParams {
                n_head_kv: self.cfg.n_head_kv as u32,
                head_dim: self.cfg.head_dim as u32,
                start_pos: start_pos as u32,
                batch_m: count as u32,
                eps: self.cfg.rms_norm_eps,
                rope_theta: self.cfg.rope_freq_base,
                _pad0: 0,
                _pad1: 0,
            };
            let tg_kv = MtlSize {
                width: self.cfg.n_head_kv,
                height: count,
                depth: 1,
            };
            let tptg128 = MtlSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            for layer in &self.layers {
                // SAFETY: active encoder; buffers remain alive past completion.
                unsafe {
                    let _: () =
                        msg_send![&*encoder, setComputePipelineState: &*self.psos.ctx_mix_norm];
                    let _: () =
                        msg_send![&*encoder, setBuffer: &**taps, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*layer.ctx_mix, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*layer.ctx_norm, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.ctx_mixed, offset: 0_usize, atIndex: 3_usize];
                    let _: () = msg_send![
                        &*encoder,
                        setBytes: core::ptr::from_ref(&mix_p).cast::<c_void>(),
                        length: core::mem::size_of::<DspCtxMixParams>(),
                        atIndex: 4_usize
                    ];
                    let _: () = msg_send![&*encoder, dispatchThreadgroups: tg_m, threadsPerThreadgroup: tptg256];
                }
                memory_barrier(&encoder);

                self.encode_gemm_q8(
                    &encoder,
                    &self.scratch.ctx_mixed,
                    &layer.attn_k_ctx,
                    &self.scratch.ctx_k_raw,
                    n_embd,
                    kv_dim,
                    count,
                );
                self.encode_gemm_q8(
                    &encoder,
                    &self.scratch.ctx_mixed,
                    &layer.attn_v_ctx,
                    &self.scratch.ctx_v_raw,
                    n_embd,
                    kv_dim,
                    count,
                );
                memory_barrier(&encoder);

                // SAFETY: active encoder; buffers remain alive past completion.
                unsafe {
                    let _: () = msg_send![
                        &*encoder,
                        setComputePipelineState: &*self.psos.kv_ctx_norm_rope_store
                    ];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.ctx_k_raw, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.ctx_v_raw, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*layer.attn_k_ctx_norm, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*layer.ctx_k_cache, offset: 0_usize, atIndex: 3_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*layer.ctx_v_cache, offset: 0_usize, atIndex: 4_usize];
                    let _: () = msg_send![
                        &*encoder,
                        setBytes: core::ptr::from_ref(&kv_inj_p).cast::<c_void>(),
                        length: core::mem::size_of::<DspKvInjectParams>(),
                        atIndex: 5_usize
                    ];
                    let _: () = msg_send![&*encoder, dispatchThreadgroups: tg_kv, threadsPerThreadgroup: tptg128];
                }
                memory_barrier(&encoder);
            }

            // SAFETY: active encoder.
            unsafe {
                let _: () = msg_send![&*encoder, endEncoding];
            }
            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf).map_err(|e| format!("{e:?}"))?;
            self.ctx_len = start_pos + count;
            Ok(())
        }

        /// Drafts `n_draft` (`1..=block_size - 1`) speculative tokens starting after `anchor_tok`
        /// at sequence position `anchor_pos` in ONE single concurrent `MTLCommandBuffer`.
        pub fn draft_block(
            &mut self,
            target: &MetalResidentInkling2Session,
            anchor_tok: u32,
            anchor_pos: usize,
            n_draft: usize,
        ) -> Result<Vec<u32>, String> {
            let max_d = self.max_draft_tokens();
            let n_draft = n_draft.min(max_d);
            if n_draft == 0 {
                return Ok(Vec::new());
            }
            let block_size = n_draft + 1;
            let t0 = if self.profile {
                Some(Instant::now())
            } else {
                None
            };

            // Seed DraftToks[0] = anchor_tok directly on GPU shared memory.
            // SAFETY: `draft_toks` holds at least `MAX_DSPARK_BLOCK_SIZE` u32s.
            unsafe {
                *self.scratch.draft_toks.contents().as_ptr().cast::<u32>() = anchor_tok;
            }

            let queue = target.shared_queue_mtl();
            let token_embd = target.shared_token_embd_mtl();
            let output_weight = target.shared_output_weight_mtl();
            let cmd_buf = queue
                .commandBuffer()
                .ok_or_else(|| "commandBuffer returned nil".to_string())?;
            // SAFETY: `cmd_buf` is valid; dispatch type 1 = MTLDispatchTypeConcurrent.
            let encoder: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd_buf, computeCommandEncoderWithDispatchType: 1_usize] };
            let encoder = encoder
                .ok_or_else(|| "computeCommandEncoderWithDispatchType returned nil".to_string())?;

            let n_embd = self.cfg.n_embd;
            let q_dim = self.cfg.n_head * self.cfg.head_dim;
            let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
            let n_ff = self.cfg.n_ff;
            let rank = self.cfg.markov_rank;

            // 1. Build block input [norm(token_embd[anchor]), mask_embd[0..n_draft-1]].
            let bld_p = DspBlockBuildParams {
                n_embd: n_embd as u32,
                blocks: n_embd.div_ceil(32) as u32,
                block_size: block_size as u32,
                eps: self.cfg.rms_norm_eps,
            };
            let tg_blk = MtlSize {
                width: block_size,
                height: 1,
                depth: 1,
            };
            let tptg256 = MtlSize {
                width: 256,
                height: 1,
                depth: 1,
            };
            // SAFETY: active encoder; buffers remain alive past completion.
            unsafe {
                let _: () =
                    msg_send![&*encoder, setComputePipelineState: &*self.psos.build_block_inp];
                let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.draft_toks, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![&*encoder, setBuffer: &**token_embd, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![&*encoder, setBuffer: &*self.token_embd_norm, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![&*encoder, setBuffer: &*self.mask_embd, offset: 0_usize, atIndex: 3_usize];
                let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.inp_l, offset: 0_usize, atIndex: 4_usize];
                let _: () = msg_send![
                    &*encoder,
                    setBytes: core::ptr::from_ref(&bld_p).cast::<c_void>(),
                    length: core::mem::size_of::<DspBlockBuildParams>(),
                    atIndex: 5_usize
                ];
                let _: () = msg_send![&*encoder, dispatchThreadgroups: tg_blk, threadsPerThreadgroup: tptg256];
            }
            memory_barrier(&encoder);

            // 2. Run 3 non-causal Block-8 DSpark transformer layers.
            let norm_p = DspRmsNormParams {
                n_embd: n_embd as u32,
                batch_m: block_size as u32,
                eps: self.cfg.rms_norm_eps,
                _pad0: 0,
            };
            let qkr_p = DspQkNormRopeParams {
                n_head: self.cfg.n_head as u32,
                n_head_kv: self.cfg.n_head_kv as u32,
                head_dim: self.cfg.head_dim as u32,
                block_size: block_size as u32,
                anchor_pos: anchor_pos as u32,
                eps: self.cfg.rms_norm_eps,
                rope_theta: self.cfg.rope_freq_base,
                _pad0: 0,
            };
            let tg_qkr = MtlSize {
                width: self.cfg.n_head + self.cfg.n_head_kv,
                height: block_size,
                depth: 1,
            };
            let tptg128 = MtlSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            let tg_attn = MtlSize {
                width: self.cfg.n_head,
                height: block_size,
                depth: 1,
            };
            let swiglu_p = DspSwiGluParams {
                in_dim: n_embd as u32,
                n_ff: n_ff as u32,
                blocks: n_embd.div_ceil(32) as u32,
                block_size: block_size as u32,
            };
            let tg_ff = MtlSize {
                width: n_ff.div_ceil(4),
                height: 1,
                depth: 1,
            };
            let tptg32x4 = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };

            let ctx_end = self.ctx_len.min(anchor_pos);
            for layer in &self.layers {
                // Attention RMSNorm.
                // SAFETY: active encoder.
                unsafe {
                    let _: () = msg_send![&*encoder, setComputePipelineState: &*self.psos.rmsnorm];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.inp_l, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*layer.attn_norm, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.normed, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![
                        &*encoder,
                        setBytes: core::ptr::from_ref(&norm_p).cast::<c_void>(),
                        length: core::mem::size_of::<DspRmsNormParams>(),
                        atIndex: 3_usize
                    ];
                    let _: () = msg_send![&*encoder, dispatchThreadgroups: tg_blk, threadsPerThreadgroup: tptg256];
                }
                memory_barrier(&encoder);

                // Concurrent Q, K, V GEMMs.
                self.encode_gemm_q8(
                    &encoder,
                    &self.scratch.normed,
                    &layer.wq,
                    &self.scratch.q_buf,
                    n_embd,
                    q_dim,
                    block_size,
                );
                self.encode_gemm_q8(
                    &encoder,
                    &self.scratch.normed,
                    &layer.wk,
                    &self.scratch.k_buf,
                    n_embd,
                    kv_dim,
                    block_size,
                );
                self.encode_gemm_q8(
                    &encoder,
                    &self.scratch.normed,
                    &layer.wv,
                    &self.scratch.v_buf,
                    n_embd,
                    kv_dim,
                    block_size,
                );
                memory_barrier(&encoder);

                // Per-head Q/K RMSNorm + NeoX RoPE.
                // SAFETY: active encoder.
                unsafe {
                    let _: () =
                        msg_send![&*encoder, setComputePipelineState: &*self.psos.qk_norm_rope];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.q_buf, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.k_buf, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*layer.attn_q_norm, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*layer.attn_k_norm, offset: 0_usize, atIndex: 3_usize];
                    let _: () = msg_send![
                        &*encoder,
                        setBytes: core::ptr::from_ref(&qkr_p).cast::<c_void>(),
                        length: core::mem::size_of::<DspQkNormRopeParams>(),
                        atIndex: 4_usize
                    ];
                    let _: () = msg_send![&*encoder, dispatchThreadgroups: tg_qkr, threadsPerThreadgroup: tptg128];
                }
                memory_barrier(&encoder);

                // Non-causal Block-8 GQA over [ctx_start..ctx_end] ++ block [0..block_size].
                let ctx_start = if layer.is_swa && self.cfg.sliding_window > 0 {
                    anchor_pos.saturating_sub(self.cfg.sliding_window - 1)
                } else {
                    0
                };
                let attn_p = DspAttnParams {
                    n_head: self.cfg.n_head as u32,
                    n_head_kv: self.cfg.n_head_kv as u32,
                    head_dim: self.cfg.head_dim as u32,
                    block_size: block_size as u32,
                    ctx_start: ctx_start as u32,
                    ctx_end: ctx_end as u32,
                    qk_scale: 1.0_f32 / (self.cfg.head_dim as f32).sqrt(),
                    _pad0: 0,
                };
                // SAFETY: active encoder.
                unsafe {
                    let _: () = msg_send![
                        &*encoder,
                        setComputePipelineState: &*self.psos.gqa_block_noncausal
                    ];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.q_buf, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*layer.ctx_k_cache, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*layer.ctx_v_cache, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.k_buf, offset: 0_usize, atIndex: 3_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.v_buf, offset: 0_usize, atIndex: 4_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.attn_out, offset: 0_usize, atIndex: 5_usize];
                    let _: () = msg_send![
                        &*encoder,
                        setBytes: core::ptr::from_ref(&attn_p).cast::<c_void>(),
                        length: core::mem::size_of::<DspAttnParams>(),
                        atIndex: 6_usize
                    ];
                    let _: () = msg_send![&*encoder, dispatchThreadgroups: tg_attn, threadsPerThreadgroup: tptg256];
                }
                memory_barrier(&encoder);

                // W_o + inp_l residual -> ffn_inp.
                self.encode_gemm_q8_res(
                    &encoder,
                    &self.scratch.attn_out,
                    &layer.wo,
                    &self.scratch.inp_l,
                    &self.scratch.ffn_inp,
                    q_dim,
                    n_embd,
                    block_size,
                );
                memory_barrier(&encoder);

                // FFN RMSNorm.
                // SAFETY: active encoder.
                unsafe {
                    let _: () = msg_send![&*encoder, setComputePipelineState: &*self.psos.rmsnorm];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.ffn_inp, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*layer.ffn_norm, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.normed, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![
                        &*encoder,
                        setBytes: core::ptr::from_ref(&norm_p).cast::<c_void>(),
                        length: core::mem::size_of::<DspRmsNormParams>(),
                        atIndex: 3_usize
                    ];
                    let _: () = msg_send![&*encoder, dispatchThreadgroups: tg_blk, threadsPerThreadgroup: tptg256];
                }
                memory_barrier(&encoder);

                // Fused SwiGLU Gate+Up -> ffn_mid.
                // SAFETY: active encoder.
                unsafe {
                    let _: () =
                        msg_send![&*encoder, setComputePipelineState: &*self.psos.ffn_swiglu_q8_0];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.normed, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*layer.ffn_gate, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*layer.ffn_up, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.ffn_mid, offset: 0_usize, atIndex: 3_usize];
                    let _: () = msg_send![
                        &*encoder,
                        setBytes: core::ptr::from_ref(&swiglu_p).cast::<c_void>(),
                        length: core::mem::size_of::<DspSwiGluParams>(),
                        atIndex: 4_usize
                    ];
                    let _: () = msg_send![&*encoder, dispatchThreadgroups: tg_ff, threadsPerThreadgroup: tptg32x4];
                }
                memory_barrier(&encoder);

                // FFN Down + ffn_inp residual -> inp_l.
                self.encode_gemm_q8_res(
                    &encoder,
                    &self.scratch.ffn_mid,
                    &layer.ffn_down,
                    &self.scratch.ffn_inp,
                    &self.scratch.inp_l,
                    n_ff,
                    n_embd,
                    block_size,
                );
                memory_barrier(&encoder);
            }

            // 3. Final output_norm -> scratch.hidden.
            // SAFETY: active encoder.
            unsafe {
                let _: () = msg_send![&*encoder, setComputePipelineState: &*self.psos.rmsnorm];
                let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.inp_l, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![&*encoder, setBuffer: &*self.output_norm, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.hidden, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![
                    &*encoder,
                    setBytes: core::ptr::from_ref(&norm_p).cast::<c_void>(),
                    length: core::mem::size_of::<DspRmsNormParams>(),
                    atIndex: 3_usize
                ];
                let _: () = msg_send![&*encoder, dispatchThreadgroups: tg_blk, threadsPerThreadgroup: tptg256];
            }
            memory_barrier(&encoder);

            // 4. Shared Q8_0 LM head for draft positions 1..block_size-1 -> FP16 base_logits!
            let lm_p = DspLmHeadF16Params {
                in_dim: n_embd as u32,
                vocab_size: self.cfg.vocab_size as u32,
                blocks: n_embd.div_ceil(32) as u32,
                n_draft: n_draft as u32,
            };
            let tg_lm = MtlSize {
                width: self.cfg.vocab_size.div_ceil(4),
                height: 1,
                depth: 1,
            };
            // SAFETY: active encoder.
            unsafe {
                let _: () =
                    msg_send![&*encoder, setComputePipelineState: &*self.psos.lmhead_q8_to_f16];
                let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.hidden, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![&*encoder, setBuffer: &**output_weight, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.base_logits_f16, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![
                    &*encoder,
                    setBytes: core::ptr::from_ref(&lm_p).cast::<c_void>(),
                    length: core::mem::size_of::<DspLmHeadF16Params>(),
                    atIndex: 3_usize
                ];
                let _: () = msg_send![&*encoder, dispatchThreadgroups: tg_lm, threadsPerThreadgroup: tptg32x4];
            }
            memory_barrier(&encoder);

            // 5. 7-step GPU Markov RNN head (zero CPU sync between steps!).
            let joint_in_dim = 2 * rank + 2 * n_embd;
            let joint_out_dim = 3 * rank;
            let tg_pack = MtlSize {
                width: joint_in_dim.div_ceil(256),
                height: 1,
                depth: 1,
            };
            let jp_p = DspJointProjParams {
                in_dim: joint_in_dim as u32,
                out_dim: joint_out_dim as u32,
                _pad0: 0,
                _pad1: 0,
            };
            let tg_jp = MtlSize {
                width: joint_out_dim.div_ceil(4),
                height: 1,
                depth: 1,
            };
            let tg_upd = MtlSize {
                width: rank.div_ceil(256),
                height: 1,
                depth: 1,
            };
            let tg_w2 = MtlSize {
                width: self.scratch.w2_groups,
                height: 1,
                depth: 1,
            };
            let tg1 = MtlSize {
                width: 1,
                height: 1,
                depth: 1,
            };
            for d in 0..n_draft {
                let mp = DspMarkovPackParams {
                    n_embd: n_embd as u32,
                    rank: rank as u32,
                    draft_idx: d as u32,
                    _pad0: 0,
                };
                // SAFETY: active encoder.
                unsafe {
                    let _: () =
                        msg_send![&*encoder, setComputePipelineState: &*self.psos.markov_pack];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.draft_toks, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.markov_w1_f16, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.rnn_state, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.hidden, offset: 0_usize, atIndex: 3_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.f_rnn_last, offset: 0_usize, atIndex: 4_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.joint_in, offset: 0_usize, atIndex: 5_usize];
                    let _: () = msg_send![
                        &*encoder,
                        setBytes: core::ptr::from_ref(&mp).cast::<c_void>(),
                        length: core::mem::size_of::<DspMarkovPackParams>(),
                        atIndex: 6_usize
                    ];
                    let _: () = msg_send![&*encoder, dispatchThreadgroups: tg_pack, threadsPerThreadgroup: tptg256];
                }
                memory_barrier(&encoder);

                // SAFETY: active encoder.
                unsafe {
                    let _: () =
                        msg_send![&*encoder, setComputePipelineState: &*self.psos.joint_proj_f16];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.joint_in, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.joint_proj_f16, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.joint_proj_bias, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.joint_out, offset: 0_usize, atIndex: 3_usize];
                    let _: () = msg_send![
                        &*encoder,
                        setBytes: core::ptr::from_ref(&jp_p).cast::<c_void>(),
                        length: core::mem::size_of::<DspJointProjParams>(),
                        atIndex: 4_usize
                    ];
                    let _: () = msg_send![&*encoder, dispatchThreadgroups: tg_jp, threadsPerThreadgroup: tptg32x4];
                }
                memory_barrier(&encoder);

                // SAFETY: active encoder.
                unsafe {
                    let _: () = msg_send![
                        &*encoder,
                        setComputePipelineState: &*self.psos.markov_rnn_update
                    ];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.joint_out, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.rnn_state, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.markov_vec, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![
                        &*encoder,
                        setBytes: core::ptr::from_ref(&mp).cast::<c_void>(),
                        length: core::mem::size_of::<DspMarkovPackParams>(),
                        atIndex: 3_usize
                    ];
                    let _: () = msg_send![&*encoder, dispatchThreadgroups: tg_upd, threadsPerThreadgroup: tptg256];
                }
                memory_barrier(&encoder);

                let w2_p = DspW2ArgmaxParams {
                    rank: rank as u32,
                    vocab_size: self.cfg.vocab_size as u32,
                    blocks: rank.div_ceil(32) as u32,
                    draft_idx: d as u32,
                    n_groups: self.scratch.w2_groups as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                // SAFETY: active encoder.
                unsafe {
                    let _: () = msg_send![
                        &*encoder,
                        setComputePipelineState: &*self.psos.w2_q8_add_base_argmax1
                    ];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.markov_vec, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.markov_w2_q8, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.markov_w2_bias, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.base_logits_f16, offset: 0_usize, atIndex: 3_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.partial_vals, offset: 0_usize, atIndex: 4_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.partial_idx, offset: 0_usize, atIndex: 5_usize];
                    let _: () = msg_send![
                        &*encoder,
                        setBytes: core::ptr::from_ref(&w2_p).cast::<c_void>(),
                        length: core::mem::size_of::<DspW2ArgmaxParams>(),
                        atIndex: 6_usize
                    ];
                    let _: () = msg_send![&*encoder, dispatchThreadgroups: tg_w2, threadsPerThreadgroup: tptg32x4];
                }
                memory_barrier(&encoder);

                let a2_p = DspArgmax2Params {
                    n_groups: self.scratch.w2_groups as u32,
                    out_slot: (d + 1) as u32,
                    _pad0: 0,
                    _pad1: 0,
                };
                // SAFETY: active encoder.
                unsafe {
                    let _: () =
                        msg_send![&*encoder, setComputePipelineState: &*self.psos.argmax_stage2];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.partial_vals, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.partial_idx, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &*self.scratch.draft_toks, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![
                        &*encoder,
                        setBytes: core::ptr::from_ref(&a2_p).cast::<c_void>(),
                        length: core::mem::size_of::<DspArgmax2Params>(),
                        atIndex: 3_usize
                    ];
                    let _: () = msg_send![&*encoder, dispatchThreadgroups: tg1, threadsPerThreadgroup: tptg256];
                }
                if d + 1 < n_draft {
                    memory_barrier(&encoder);
                }
            }

            // SAFETY: active encoder.
            unsafe {
                let _: () = msg_send![&*encoder, endEncoding];
            }
            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf).map_err(|e| format!("{e:?}"))?;

            if let Some(t_start) = t0 {
                let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                // SAFETY: completed command buffer timestamps.
                let (gs, ge): (f64, f64) = unsafe {
                    (
                        msg_send![&*cmd_buf, GPUStartTime],
                        msg_send![&*cmd_buf, GPUEndTime],
                    )
                };
                eprintln!(
                    "[dspark-draft] pos={anchor_pos} n_draft={n_draft} total={total_ms:.2}ms gpu_hw={:.2}ms",
                    (ge - gs) * 1000.0
                );
            }

            let mut out = Vec::with_capacity(n_draft);
            // SAFETY: `draft_toks` holds `n_draft + 1` u32s written prior to completion.
            unsafe {
                let ptr = self.scratch.draft_toks.contents().as_ptr().cast::<u32>();
                for d in 0..n_draft {
                    out.push(*ptr.add(d + 1));
                }
            }
            Ok(out)
        }

        #[allow(clippy::too_many_arguments)]
        fn encode_gemm_q8(
            &self,
            encoder: &AnyObject,
            x: &MtlBuf,
            w: &MtlBuf,
            out: &MtlBuf,
            in_dim: usize,
            out_dim: usize,
            batch_m: usize,
        ) {
            let p = DspGemmQ8Params {
                in_dim: in_dim as u32,
                out_dim: out_dim as u32,
                blocks: in_dim.div_ceil(32) as u32,
                batch_m: batch_m as u32,
                x_tok_stride: in_dim as u32,
                out_tok_stride: out_dim as u32,
                _pad0: 0,
                _pad1: 0,
            };
            let tg = MtlSize {
                width: out_dim.div_ceil(4),
                height: 1,
                depth: 1,
            };
            let tptg = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            // SAFETY: active encoder.
            unsafe {
                let _: () = msg_send![encoder, setComputePipelineState: &*self.psos.gemm_q8_0];
                let _: () = msg_send![encoder, setBuffer: &**x, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![encoder, setBuffer: &**w, offset: 0_usize, atIndex: 1_usize];
                let _: () =
                    msg_send![encoder, setBuffer: &**out, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                    length: core::mem::size_of::<DspGemmQ8Params>(),
                    atIndex: 3_usize
                ];
                let _: () =
                    msg_send![encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn encode_gemm_q8_res(
            &self,
            encoder: &AnyObject,
            x: &MtlBuf,
            w: &MtlBuf,
            res: &MtlBuf,
            out: &MtlBuf,
            in_dim: usize,
            out_dim: usize,
            batch_m: usize,
        ) {
            let p = DspGemmQ8Params {
                in_dim: in_dim as u32,
                out_dim: out_dim as u32,
                blocks: in_dim.div_ceil(32) as u32,
                batch_m: batch_m as u32,
                x_tok_stride: in_dim as u32,
                out_tok_stride: out_dim as u32,
                _pad0: 0,
                _pad1: 0,
            };
            let tg = MtlSize {
                width: out_dim.div_ceil(4),
                height: 1,
                depth: 1,
            };
            let tptg = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            // SAFETY: active encoder.
            unsafe {
                let _: () = msg_send![encoder, setComputePipelineState: &*self.psos.gemm_q8_0_res];
                let _: () = msg_send![encoder, setBuffer: &**x, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![encoder, setBuffer: &**w, offset: 0_usize, atIndex: 1_usize];
                let _: () =
                    msg_send![encoder, setBuffer: &**res, offset: 0_usize, atIndex: 2_usize];
                let _: () =
                    msg_send![encoder, setBuffer: &**out, offset: 0_usize, atIndex: 3_usize];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                    length: core::mem::size_of::<DspGemmQ8Params>(),
                    atIndex: 4_usize
                ];
                let _: () =
                    msg_send![encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
            }
        }
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
mod imp {
    use crate::metal_inkling2_resident::MetalResidentInkling2Session;

    use super::{DsparkModelUpload, validate_dspark_upload};

    /// Stub for non-macOS or non-`metal`-feature builds.
    pub struct MetalInkling2DsparkDrafter;

    impl MetalInkling2DsparkDrafter {
        pub fn new(
            _target: &MetalResidentInkling2Session,
            upload: DsparkModelUpload,
        ) -> Result<Self, String> {
            validate_dspark_upload(&upload)?;
            Err(
                "MetalInkling2DsparkDrafter requires macOS/iOS with feature = \"metal\""
                    .to_string(),
            )
        }
        pub fn reset_state(&mut self) {}
        #[must_use]
        pub fn ctx_len(&self) -> usize {
            0
        }
        #[must_use]
        pub fn max_draft_tokens(&self) -> usize {
            0
        }
        pub fn inject_from_target(
            &mut self,
            _target: &MetalResidentInkling2Session,
            _start_pos: usize,
            _count: usize,
        ) -> Result<(), String> {
            Err("MetalInkling2DsparkDrafter requires feature = \"metal\"".to_string())
        }
        pub fn inject_from_prefill_taps(
            &mut self,
            _target: &MetalResidentInkling2Session,
            _start_pos: usize,
            _count: usize,
        ) -> Result<(), String> {
            Err("MetalInkling2DsparkDrafter requires feature = \"metal\"".to_string())
        }
        pub fn draft_block(
            &mut self,
            _target: &MetalResidentInkling2Session,
            _anchor_tok: u32,
            _anchor_pos: usize,
            _n_draft: usize,
        ) -> Result<Vec<u32>, String> {
            Err("MetalInkling2DsparkDrafter requires feature = \"metal\"".to_string())
        }
    }
}

pub use imp::MetalInkling2DsparkDrafter;
