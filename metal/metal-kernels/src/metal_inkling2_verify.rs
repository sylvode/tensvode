//! Batched `M=1..8` verification, GPU expert-deduplicated MoE, lossless short-conv
//! ring rollback, target feature tap capture (`[5, 23, 41, 48]`), and fast batched prefill
//! for `MetalResidentInkling2Session`.

use core::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandQueue};

use crate::metal_gpu_exec::imp::{MtlSize, check_command_buffer_status};
use crate::metal_inkling2_resident_types::{Ink2MoeQuantKind, MAX_INK2_RES_BLOCKS};
use crate::metal_inkling2_verify_msl::MAX_INK2_VERIFY_BATCH;

use super::imp::{GpuInk2LoopLayer, MetalResidentInkling2Session, MtlBuf, memory_barrier};

#[path = "metal_inkling2_verify_profile.rs"]
mod verify_profile;
#[path = "metal_inkling2_verify_types.rs"]
mod verify_types;

use verify_types::*;
pub(super) use verify_types::{Ink2VerifyPipelines, Ink2VerifyScratch, init_verify_state};

/// Target layer visit indices tapped for DSpark context injection (`[5, 23, 41, 48]`).
pub(crate) const INK2_DSPARK_TARGET_TAPS: [usize; 4] = [5, 23, 41, 48];

impl MetalResidentInkling2Session {
    /// Executes a batched `M=1..8` target forward pass in a single concurrent `MTLCommandBuffer`
    /// without advancing `seq_pos` or mutating committed short-conv history `[0..hlen]`.
    /// Call `commit_verified_batch(accepted)` afterwards to commit `1..=M` accepted tokens.
    pub fn verify_tokens_batch(
        &mut self,
        token_ids: &[u32],
        compute_argmax: bool,
        capture_taps: bool,
    ) -> Result<Vec<u32>, String> {
        let m = token_ids.len();
        if m == 0 {
            return Ok(Vec::new());
        }
        if m > MAX_INK2_VERIFY_BATCH {
            return Err(format!(
                "verify_tokens_batch supports at most {MAX_INK2_VERIFY_BATCH} tokens, got {m}"
            ));
        }
        if self.seq_pos + m > self.cfg.max_seq_len {
            return Err("Inkling2 session exceeded max_seq_len".to_string());
        }
        self.ensure_global_kv_capacity(self.seq_pos + m)?;
        let t0 = if self.profile > 0 {
            Some(Instant::now())
        } else {
            None
        };

        // Write token_ids directly into shared GPU buffer.
        // SAFETY: `v_scratch.token_ids` holds at least `MAX_INK2_VERIFY_BATCH` u32s.
        unsafe {
            let dst = self.v_scratch.token_ids.contents().as_ptr().cast::<u32>();
            for (i, &tok) in token_ids.iter().enumerate() {
                *dst.add(i) = tok;
            }
        }

        let cmd_buf = self
            .queue
            .commandBuffer()
            .ok_or_else(|| "commandBuffer returned nil".to_string())?;
        // SAFETY: `cmd_buf` is valid; dispatch type 1 = MTLDispatchTypeConcurrent.
        let encoder: Option<Retained<AnyObject>> =
            unsafe { msg_send![&*cmd_buf, computeCommandEncoderWithDispatchType: 1_usize] };
        let encoder = encoder
            .ok_or_else(|| "computeCommandEncoderWithDispatchType returned nil".to_string())?;

        self.encode_verify_batch(&encoder, m, self.seq_pos, compute_argmax, capture_taps);

        // SAFETY: `encoder` is active.
        unsafe {
            let _: () = msg_send![&*encoder, endEncoding];
        }
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf).map_err(|e| format!("{e:?}"))?;

        // SAFETY: completed command buffer timestamps.
        let (gs, ge): (f64, f64) = unsafe {
            (
                msg_send![&*cmd_buf, GPUStartTime],
                msg_send![&*cmd_buf, GPUEndTime],
            )
        };
        let gpu_ms = (ge - gs) * 1000.0;
        if gpu_ms > 0.0 && gpu_ms.is_finite() {
            self.last_verify_gpu_ms = gpu_ms;
        }
        if let Some(t_start) = t0 {
            if compute_argmax {
                let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                eprintln!(
                    "[ink2-verify] M={m} pos={} total={total_ms:.2}ms gpu_hw={gpu_ms:.2}ms",
                    self.seq_pos
                );
            }
        }
        if m >= 4
            && compute_argmax
            && std::env::var("TV_INKLING2_STAGE_PROFILE").ok().as_deref() == Some("1")
        {
            static ONCE: AtomicBool = AtomicBool::new(false);
            if !ONCE.swap(true, Ordering::Relaxed) {
                self.print_cold_stage_profile(m);
            }
        }

        if !compute_argmax {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(m);
        // SAFETY: `out_tokens` holds at least `m` u32s written prior to completion.
        unsafe {
            let ptr = self.v_scratch.out_tokens.contents().as_ptr().cast::<u32>();
            for i in 0..m {
                out.push(*ptr.add(i));
            }
        }
        Ok(out)
    }

    /// Executes a batched `M=1..8` forward pass from precomputed float32 hidden embeddings
    /// (`[M, n_embd]`, e.g., projected vision tokens) without advancing `seq_pos`.
    /// Call `commit_verified_batch(accepted)` afterwards to commit short-conv rings and `seq_pos`.
    pub fn verify_embeddings_batch(
        &mut self,
        embeds: &[f32],
        apply_embd_norm: bool,
        compute_argmax: bool,
        capture_taps: bool,
    ) -> Result<Vec<u32>, String> {
        let n_embd = self.cfg.n_embd;
        if n_embd == 0 || embeds.len() % n_embd != 0 {
            return Err("verify_embeddings_batch length must be a multiple of n_embd".to_string());
        }
        let m = embeds.len() / n_embd;
        if m == 0 {
            return Ok(Vec::new());
        }
        if m > MAX_INK2_VERIFY_BATCH {
            return Err(format!(
                "verify_embeddings_batch supports at most {MAX_INK2_VERIFY_BATCH} tokens, got {m}"
            ));
        }
        if self.seq_pos + m > self.cfg.max_seq_len {
            return Err("Inkling2 session exceeded max_seq_len".to_string());
        }
        self.ensure_global_kv_capacity(self.seq_pos + m)?;
        let target_buf = if apply_embd_norm {
            &self.v_scratch.ffn_inp
        } else {
            &self.v_scratch.cur
        };
        // SAFETY: `target_buf` holds at least `MAX_INK2_VERIFY_BATCH * n_embd` f32s.
        unsafe {
            let dst = target_buf.contents().as_ptr().cast::<f32>();
            core::ptr::copy_nonoverlapping(embeds.as_ptr(), dst, embeds.len());
        }
        let cmd_buf = self
            .queue
            .commandBuffer()
            .ok_or_else(|| "commandBuffer returned nil".to_string())?;
        // SAFETY: `cmd_buf` is valid; dispatch type 1 = MTLDispatchTypeConcurrent.
        let encoder: Option<Retained<AnyObject>> =
            unsafe { msg_send![&*cmd_buf, computeCommandEncoderWithDispatchType: 1_usize] };
        let encoder = encoder
            .ok_or_else(|| "computeCommandEncoderWithDispatchType returned nil".to_string())?;
        if apply_embd_norm {
            self.encode_v_rmsnorm(
                &encoder,
                &self.v_scratch.ffn_inp,
                n_embd,
                0,
                Some((&self.token_embd_norm, 0)),
                &self.v_scratch.cur,
                n_embd,
                0,
                m,
                self.cfg.rms_norm_eps,
            );
            memory_barrier(&encoder);
        }
        self.encode_verify_batch_from_cur(&encoder, m, self.seq_pos, compute_argmax, capture_taps);
        // SAFETY: `encoder` is active.
        unsafe {
            let _: () = msg_send![&*encoder, endEncoding];
        }
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf).map_err(|e| format!("{e:?}"))?;
        if !compute_argmax {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(m);
        // SAFETY: `out_tokens` holds at least `m` u32s written prior to completion.
        unsafe {
            let ptr = self.v_scratch.out_tokens.contents().as_ptr().cast::<u32>();
            for i in 0..m {
                out.push(*ptr.add(i));
            }
        }
        Ok(out)
    }

    /// Encodes all 48 effective slots' short-conv ring shifts into an existing concurrent encoder.
    pub(crate) fn encode_commit_verified_batch(&self, encoder: &AnyObject, accepted: usize) {
        if accepted == 0 {
            return;
        }
        let hlen = self.cfg.shortconv_l_cache.saturating_sub(1);
        let hist_stride = hlen + MAX_INK2_VERIFY_BATCH;
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        let n_embd = self.cfg.n_embd;
        let p_kv = Ink2VCommitConvParams {
            n_channels: kv_dim as u32,
            hlen: hlen as u32,
            hist_stride: hist_stride as u32,
            accepted: accepted as u32,
        };
        let p_emb = Ink2VCommitConvParams {
            n_channels: n_embd as u32,
            hlen: hlen as u32,
            hist_stride: hist_stride as u32,
            accepted: accepted as u32,
        };
        let tg_kv = MtlSize {
            width: kv_dim.div_ceil(256),
            height: 1,
            depth: 1,
        };
        let tg_emb = MtlSize {
            width: n_embd.div_ceil(256),
            height: 1,
            depth: 1,
        };
        let tptg = MtlSize {
            width: 256,
            height: 1,
            depth: 1,
        };
        // SAFETY: active concurrent encoder; all 48 slots' buffers are disjoint and alive.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &*self.v_psos.commit_conv_ring];
            for slot in &self.slots {
                for buf in [&slot.k_conv_hist, &slot.v_conv_hist] {
                    let _: () =
                        msg_send![encoder, setBuffer: &**buf, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![
                        encoder,
                        setBytes: core::ptr::from_ref(&p_kv).cast::<c_void>(),
                        length: core::mem::size_of::<Ink2VCommitConvParams>(),
                        atIndex: 1_usize
                    ];
                    let _: () = msg_send![
                        encoder,
                        dispatchThreadgroups: tg_kv,
                        threadsPerThreadgroup: tptg
                    ];
                }
                for buf in [&slot.attn_post_hist, &slot.ffn_post_hist] {
                    let _: () =
                        msg_send![encoder, setBuffer: &**buf, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![
                        encoder,
                        setBytes: core::ptr::from_ref(&p_emb).cast::<c_void>(),
                        length: core::mem::size_of::<Ink2VCommitConvParams>(),
                        atIndex: 1_usize
                    ];
                    let _: () = msg_send![
                        encoder,
                        dispatchThreadgroups: tg_emb,
                        threadsPerThreadgroup: tptg
                    ];
                }
            }
        }
    }

    /// Advances `seq_pos` after `encode_commit_verified_batch` has completed on GPU.
    pub(crate) fn advance_seq_pos(&mut self, accepted: usize) {
        self.seq_pos += accepted;
    }

    /// Commits `accepted` (`0..=M`) tokens from the most recent `verify_tokens_batch` call,
    /// shifting all 48 effective slots' short-conv rings on GPU and advancing `seq_pos`.
    pub fn commit_verified_batch(&mut self, accepted: usize) -> Result<(), String> {
        if accepted == 0 {
            return Ok(());
        }
        if accepted > MAX_INK2_VERIFY_BATCH {
            return Err(format!(
                "commit_verified_batch accepted={accepted} exceeds {MAX_INK2_VERIFY_BATCH}"
            ));
        }
        let cmd_buf = self
            .queue
            .commandBuffer()
            .ok_or_else(|| "commandBuffer returned nil".to_string())?;
        // SAFETY: `cmd_buf` is valid; dispatch type 1 = MTLDispatchTypeConcurrent.
        let encoder: Option<Retained<AnyObject>> =
            unsafe { msg_send![&*cmd_buf, computeCommandEncoderWithDispatchType: 1_usize] };
        let encoder = encoder
            .ok_or_else(|| "computeCommandEncoderWithDispatchType returned nil".to_string())?;
        self.encode_commit_verified_batch(&encoder, accepted);
        // SAFETY: active encoder.
        unsafe {
            let _: () = msg_send![&*encoder, endEncoding];
        }
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf).map_err(|e| format!("{e:?}"))?;
        self.seq_pos += accepted;
        Ok(())
    }

    /// Returns the shared GPU buffer holding the `[M, 4, n_embd]` captured target feature taps
    /// from the most recent `verify_tokens_batch(..., capture_taps = true)` call.
    pub(crate) fn taps_mtl_buffer(&self) -> &MtlBuf {
        &self.v_scratch.taps_out
    }

    /// Reads the `[n_tokens * 4 * n_embd]` captured target feature taps as an `f32` slice.
    #[must_use]
    pub fn captured_taps_f32(&self, n_tokens: usize) -> &[f32] {
        let len = n_tokens.min(MAX_INK2_VERIFY_BATCH) * 4 * self.cfg.n_embd;
        // SAFETY: `taps_out` is a shared GPU buffer of `MAX_INK2_VERIFY_BATCH * 4 * n_embd` f32s.
        unsafe {
            core::slice::from_raw_parts(self.v_scratch.taps_out.contents().as_ptr().cast(), len)
        }
    }

    pub(crate) fn shared_token_embd_mtl(&self) -> &MtlBuf {
        &self.token_embd
    }

    pub(crate) fn shared_output_weight_mtl(&self) -> &MtlBuf {
        &self.output_weight
    }

    pub(crate) fn shared_queue_mtl(
        &self,
    ) -> &Retained<ProtocolObject<dyn objc2_metal::MTLCommandQueue>> {
        &self.queue
    }

    pub(crate) fn config(&self) -> &super::Inkling2ResidentConfig {
        &self.cfg
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_v_copy(
        &self,
        encoder: &AnyObject,
        src: &MtlBuf,
        src_stride: usize,
        src_off: usize,
        dst: &MtlBuf,
        dst_stride: usize,
        dst_off: usize,
        count: usize,
        batch_m: usize,
    ) {
        if count == 0 {
            return;
        }
        let p = Ink2VCopyParams {
            src_stride: src_stride as u32,
            dst_stride: dst_stride as u32,
            src_off: src_off as u32,
            dst_off: dst_off as u32,
            count: count as u32,
            batch_m: batch_m as u32,
            _pad0: 0,
            _pad1: 0,
        };
        let tg = MtlSize {
            width: count.div_ceil(256),
            height: batch_m,
            depth: 1,
        };
        let tptg = MtlSize {
            width: 256,
            height: 1,
            depth: 1,
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &*self.v_psos.copy_strided];
            let _: () = msg_send![encoder, setBuffer: &**src, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &**dst, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VCopyParams>(),
                atIndex: 2_usize
            ];
            let _: () = msg_send![encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_v_rmsnorm(
        &self,
        encoder: &AnyObject,
        src: &MtlBuf,
        src_stride: usize,
        src_off: usize,
        gamma: Option<(&MtlBuf, usize)>,
        dst: &MtlBuf,
        dst_stride: usize,
        dst_off: usize,
        batch_m: usize,
        eps: f32,
    ) {
        let p = Ink2VRmsNormParams {
            n_embd: self.cfg.n_embd as u32,
            src_stride: src_stride as u32,
            src_off: src_off as u32,
            dst_stride: dst_stride as u32,
            dst_off: dst_off as u32,
            batch_m: batch_m as u32,
            eps,
            has_gamma: u32::from(gamma.is_some()),
        };
        let (g_buf, g_off) = gamma.unwrap_or((&self.scratch.dummy_f32, 0));
        let tg = MtlSize {
            width: 1,
            height: batch_m,
            depth: 1,
        };
        let tptg = MtlSize {
            width: 256,
            height: 1,
            depth: 1,
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &*self.v_psos.rmsnorm];
            let _: () = msg_send![encoder, setBuffer: &**src, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &**g_buf, offset: g_off, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &**dst, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VRmsNormParams>(),
                atIndex: 3_usize
            ];
            let _: () = msg_send![encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_v_mix_depth(
        &self,
        encoder: &AnyObject,
        blocks_norm: &MtlBuf,
        n_blocks: usize,
        cur: &MtlBuf,
        query: &MtlBuf,
        n_queries: usize,
        out: &MtlBuf,
        out_tok_stride: usize,
        batch_m: usize,
    ) {
        let p = Ink2VMixDepthParams {
            n_embd: self.cfg.n_embd as u32,
            n_blocks: n_blocks as u32,
            n_queries: n_queries as u32,
            batch_m: batch_m as u32,
            blocks_tok_stride: (MAX_INK2_RES_BLOCKS * self.cfg.n_embd) as u32,
            out_tok_stride: out_tok_stride as u32,
            gamma_stride: 0,
            eps: self.cfg.rms_norm_eps,
        };
        let tg = MtlSize {
            width: n_queries,
            height: batch_m,
            depth: 1,
        };
        let tptg = MtlSize {
            width: 256,
            height: 1,
            depth: 1,
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &*self.v_psos.mix_depth];
            let _: () =
                msg_send![encoder, setBuffer: &**blocks_norm, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &**cur, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &**query, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &**out, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VMixDepthParams>(),
                atIndex: 4_usize
            ];
            let _: () = msg_send![encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_v_mix_depth_rmsnorm(
        &self,
        encoder: &AnyObject,
        blocks_norm: &MtlBuf,
        n_blocks: usize,
        cur: &MtlBuf,
        query: &MtlBuf,
        gamma: &MtlBuf,
        n_queries: usize,
        gamma_stride: usize,
        out: &MtlBuf,
        out_tok_stride: usize,
        batch_m: usize,
    ) {
        let p = Ink2VMixDepthParams {
            n_embd: self.cfg.n_embd as u32,
            n_blocks: n_blocks as u32,
            n_queries: n_queries as u32,
            batch_m: batch_m as u32,
            blocks_tok_stride: (MAX_INK2_RES_BLOCKS * self.cfg.n_embd) as u32,
            out_tok_stride: out_tok_stride as u32,
            gamma_stride: gamma_stride as u32,
            eps: self.cfg.rms_norm_eps,
        };
        let tg = MtlSize {
            width: n_queries,
            height: batch_m,
            depth: 1,
        };
        let tptg = MtlSize {
            width: 256,
            height: 1,
            depth: 1,
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () =
                msg_send![encoder, setComputePipelineState: &*self.v_psos.mix_depth_rmsnorm];
            let _: () =
                msg_send![encoder, setBuffer: &**blocks_norm, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &**cur, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &**query, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &**gamma, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![encoder, setBuffer: &**out, offset: 0_usize, atIndex: 4_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VMixDepthParams>(),
                atIndex: 5_usize
            ];
            let _: () = msg_send![encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_v_gemm_q8(
        &self,
        encoder: &AnyObject,
        x: &MtlBuf,
        x_tok_stride: usize,
        x_off: usize,
        w: &MtlBuf,
        out: &MtlBuf,
        out_tok_stride: usize,
        out_off: usize,
        in_dim: usize,
        out_dim: usize,
        batch_m: usize,
    ) {
        let p = Ink2VGemmParams {
            in_dim: in_dim as u32,
            out_dim: out_dim as u32,
            blocks: in_dim.div_ceil(32) as u32,
            batch_m: batch_m as u32,
            x_tok_stride: x_tok_stride as u32,
            x_off: x_off as u32,
            out_tok_stride: out_tok_stride as u32,
            out_off: out_off as u32,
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
        let gemm_pso = if batch_m <= 4 {
            &self.v_psos.gemm_q8_0_m4
        } else {
            &self.v_psos.gemm_q8_0
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &**gemm_pso];
            let _: () = msg_send![encoder, setBuffer: &**x, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &**w, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &**out, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VGemmParams>(),
                atIndex: 3_usize
            ];
            let _: () = msg_send![encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_v_gemm_f16(
        &self,
        encoder: &AnyObject,
        x: &MtlBuf,
        x_tok_stride: usize,
        x_off: usize,
        w_f16: &MtlBuf,
        out: &MtlBuf,
        out_tok_stride: usize,
        out_off: usize,
        in_dim: usize,
        out_dim: usize,
        batch_m: usize,
    ) {
        let p = Ink2VGemmParams {
            in_dim: in_dim as u32,
            out_dim: out_dim as u32,
            blocks: 0,
            batch_m: batch_m as u32,
            x_tok_stride: x_tok_stride as u32,
            x_off: x_off as u32,
            out_tok_stride: out_tok_stride as u32,
            out_off: out_off as u32,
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
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &*self.v_psos.gemm_f16];
            let _: () = msg_send![encoder, setBuffer: &**x, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &**w_f16, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &**out, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VGemmParams>(),
                atIndex: 3_usize
            ];
            let _: () = msg_send![encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_v_loop_ctrl_batch(
        &self,
        encoder: &AnyObject,
        cur_buf: &MtlBuf,
        cur_tok_stride: usize,
        cur_base: usize,
        msg_base: usize,
        ll: &GpuInk2LoopLayer,
        ctrl_start: usize,
        n_branches: usize,
        batch_m: usize,
    ) {
        let n_embd = self.cfg.n_embd;
        let rank = self.cfg.loop_gate_rank;
        let pair_p = Ink2VLoopPairParams {
            n_embd: n_embd as u32,
            n_branches: n_branches as u32,
            cur_tok_stride: cur_tok_stride as u32,
            cur_base: cur_base as u32,
            msg_tok_stride: (4 * n_embd) as u32,
            msg_base: msg_base as u32,
            batch_m: batch_m as u32,
            _pad0: 0,
        };
        let tg_pair = MtlSize {
            width: 2,
            height: n_branches * batch_m,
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
                msg_send![encoder, setComputePipelineState: &*self.v_psos.rmsnorm_pair_batch];
            let _: () =
                msg_send![encoder, setBuffer: &**cur_buf, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.loop_msgs, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.ctrl_pair, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&pair_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VLoopPairParams>(),
                atIndex: 3_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_pair, threadsPerThreadgroup: tptg256];
        }
        memory_barrier(encoder);

        // Concurrent ctrl_down across branches; each GEMM reads W ONCE across all M tokens!
        let pair_tok_stride = n_branches * 2 * n_embd;
        let h_tok_stride = n_branches * rank;
        for b in 0..n_branches {
            self.encode_v_gemm_f16(
                encoder,
                &self.v_scratch.ctrl_pair,
                pair_tok_stride,
                b * 2 * n_embd,
                &ll.ctrl_down_f16[ctrl_start + b],
                &self.v_scratch.ctrl_h,
                h_tok_stride,
                b * rank,
                2 * n_embd,
                rank,
                batch_m,
            );
        }
        memory_barrier(encoder);

        let tg_app = MtlSize {
            width: n_embd.div_ceil(4),
            height: 1,
            depth: 1,
        };
        let tptg_app = MtlSize {
            width: 32,
            height: 4,
            depth: 1,
        };
        for b in 0..n_branches {
            let app_p = Ink2VLoopApplyParams {
                n_embd: n_embd as u32,
                rank: rank as u32,
                cur_tok_stride: cur_tok_stride as u32,
                cur_off: (cur_base + b * n_embd) as u32,
                msg_tok_stride: (4 * n_embd) as u32,
                msg_off: (msg_base + b * n_embd) as u32,
                h_tok_stride: h_tok_stride as u32,
                batch_m: batch_m as u32,
            };
            let h_byte_off = b * rank * core::mem::size_of::<f32>();
            // SAFETY: active encoder; buffers remain alive past completion.
            unsafe {
                let _: () =
                    msg_send![encoder, setComputePipelineState: &*self.v_psos.loop_ctrl_apply_f16];
                let _: () =
                    msg_send![encoder, setBuffer: &**cur_buf, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.loop_msgs, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.ctrl_h, offset: h_byte_off, atIndex: 2_usize];
                let _: () = msg_send![encoder, setBuffer: &*ll.ctrl_gain_f16[ctrl_start + b], offset: 0_usize, atIndex: 3_usize];
                let _: () = msg_send![encoder, setBuffer: &*ll.ctrl_forget_f16[ctrl_start + b], offset: 0_usize, atIndex: 4_usize];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&app_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ink2VLoopApplyParams>(),
                    atIndex: 5_usize
                ];
                let _: () = msg_send![encoder, dispatchThreadgroups: tg_app, threadsPerThreadgroup: tptg_app];
            }
        }
        memory_barrier(encoder);
    }

    fn maybe_capture_tap(
        &self,
        encoder: &AnyObject,
        visit: usize,
        src: &MtlBuf,
        batch_m: usize,
        capture_taps: bool,
    ) {
        if !capture_taps {
            return;
        }
        if let Some(tap_idx) = INK2_DSPARK_TARGET_TAPS.iter().position(|&v| v == visit) {
            let n_embd = self.cfg.n_embd;
            self.encode_v_copy(
                encoder,
                src,
                n_embd,
                0,
                &self.v_scratch.taps_out,
                4 * n_embd,
                tap_idx * n_embd,
                n_embd,
                batch_m,
            );
        }
    }

    fn encode_verify_batch(
        &self,
        encoder: &AnyObject,
        batch_m: usize,
        start_pos: usize,
        compute_argmax: bool,
        capture_taps: bool,
    ) {
        let n_embd = self.cfg.n_embd;

        // 1. Batched Q8_0 token embedding + RMSNorm -> v_scratch.cur.
        let emb_p = Ink2VEmbdParams {
            n_embd: n_embd as u32,
            blocks: n_embd.div_ceil(32) as u32,
            batch_m: batch_m as u32,
            eps: self.cfg.rms_norm_eps,
        };
        let tg_m = MtlSize {
            width: batch_m,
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
            let _: () = msg_send![encoder, setComputePipelineState: &*self.v_psos.embd_q8_norm];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.token_ids, offset: 0_usize, atIndex: 0_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*self.token_embd, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.token_embd_norm, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.cur, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&emb_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VEmbdParams>(),
                atIndex: 4_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_m, threadsPerThreadgroup: tptg256];
        }
        memory_barrier(encoder);
        self.encode_verify_batch_from_cur(
            encoder,
            batch_m,
            start_pos,
            compute_argmax,
            capture_taps,
        );
    }

    fn encode_verify_batch_from_cur(
        &self,
        encoder: &AnyObject,
        batch_m: usize,
        start_pos: usize,
        compute_argmax: bool,
        capture_taps: bool,
    ) {
        let n_embd = self.cfg.n_embd;
        let start = self.cfg.loop_start;
        let end = self.cfg.loop_end;
        let n_phys = self.cfg.block_count;
        let blocks_tok_stride = MAX_INK2_RES_BLOCKS * n_embd;
        let tg_m = MtlSize {
            width: batch_m,
            height: 1,
            depth: 1,
        };
        let tptg256 = MtlSize {
            width: 256,
            height: 1,
            depth: 1,
        };

        let mut visit = 0_usize;
        let mut n_blocks = 0_usize;
        for ip in 0..start {
            self.maybe_capture_tap(encoder, visit, &self.v_scratch.cur, batch_m, capture_taps);
            visit += 1;
            self.encode_verify_layer(encoder, ip, ip, start_pos, batch_m, &mut n_blocks, None, 0);
        }

        // Save prelude state & blocks.
        let prelude_blocks_len = n_blocks;
        self.encode_v_copy(
            encoder,
            &self.v_scratch.cur,
            n_embd,
            0,
            &self.v_scratch.prelude,
            n_embd,
            0,
            n_embd,
            batch_m,
        );
        if prelude_blocks_len > 0 {
            self.encode_v_copy(
                encoder,
                &self.v_scratch.blocks_norm,
                blocks_tok_stride,
                0,
                &self.v_scratch.prelude_blocks,
                blocks_tok_stride,
                0,
                prelude_blocks_len * n_embd,
                batch_m,
            );
        }
        memory_barrier(encoder);

        for pass in 0..self.cfg.loop_count {
            let mut n_bank = 0_usize;
            if pass > 0 {
                let split_at = (prelude_blocks_len + 1).min(n_blocks);
                n_bank = n_blocks.saturating_sub(split_at);
                self.encode_v_copy(
                    encoder,
                    &self.v_scratch.cur,
                    n_embd,
                    0,
                    &self.v_scratch.bank_out,
                    n_embd,
                    0,
                    n_embd,
                    batch_m,
                );
                if n_bank > 0 {
                    self.encode_v_copy(
                        encoder,
                        &self.v_scratch.blocks_norm,
                        blocks_tok_stride,
                        split_at * n_embd,
                        &self.v_scratch.bank_norm,
                        blocks_tok_stride,
                        0,
                        n_bank * n_embd,
                        batch_m,
                    );
                }
                memory_barrier(encoder);
                self.encode_v_copy(
                    encoder,
                    &self.v_scratch.prelude,
                    n_embd,
                    0,
                    &self.v_scratch.cur,
                    n_embd,
                    0,
                    n_embd,
                    batch_m,
                );
                if prelude_blocks_len > 0 {
                    self.encode_v_copy(
                        encoder,
                        &self.v_scratch.prelude_blocks,
                        blocks_tok_stride,
                        0,
                        &self.v_scratch.blocks_norm,
                        blocks_tok_stride,
                        0,
                        prelude_blocks_len * n_embd,
                        batch_m,
                    );
                }
                n_blocks = prelude_blocks_len;
                memory_barrier(encoder);
            }
            for ip in start..end {
                let slot = if pass == 0 {
                    ip
                } else {
                    n_phys + (pass - 1) * (end - start) + (ip - start)
                };
                let ll = if pass == 0 {
                    None
                } else {
                    Some(&self.loop_layers[ip - start])
                };
                self.maybe_capture_tap(encoder, visit, &self.v_scratch.cur, batch_m, capture_taps);
                visit += 1;
                self.encode_verify_layer(
                    encoder,
                    slot,
                    ip,
                    start_pos,
                    batch_m,
                    &mut n_blocks,
                    ll,
                    n_bank,
                );
            }
        }

        for ip in end..n_phys {
            self.maybe_capture_tap(encoder, visit, &self.v_scratch.cur, batch_m, capture_taps);
            visit += 1;
            self.encode_verify_layer(encoder, ip, ip, start_pos, batch_m, &mut n_blocks, None, 0);
        }

        if !compute_argmax && !capture_taps {
            return;
        }

        // Final output_res_query depth mix + output_norm -> v_scratch.ffn_normed.
        self.encode_v_mix_depth_rmsnorm(
            encoder,
            &self.v_scratch.blocks_norm,
            n_blocks,
            &self.v_scratch.cur,
            &self.output_res_query,
            &self.output_norm,
            1,
            0,
            &self.v_scratch.ffn_normed,
            n_embd,
            batch_m,
        );
        memory_barrier(encoder);

        // Tap 3 (`visit == 48`): final `result_norm`!
        self.maybe_capture_tap(
            encoder,
            visit,
            &self.v_scratch.ffn_normed,
            batch_m,
            capture_taps,
        );
        if !compute_argmax {
            return;
        }

        // Batched Q8_0 LM head (reads output.weight ONCE across all M tokens!) + Stage-2 Argmax.
        let lm_p = Ink2VLmHeadParams {
            in_dim: n_embd as u32,
            vocab_size: self.cfg.vocab_size_unpadded as u32,
            blocks: n_embd.div_ceil(32) as u32,
            batch_m: batch_m as u32,
            n_groups: self.v_scratch.lm_v_groups as u32,
            softcap: self.cfg.final_logit_softcapping,
            _pad0: 0,
            _pad1: 0,
        };
        let tg_lm = MtlSize {
            width: self.v_scratch.lm_v_groups,
            height: 1,
            depth: 1,
        };
        let tptg32x4 = MtlSize {
            width: 32,
            height: 4,
            depth: 1,
        };
        let lm_pso = if batch_m <= 4 {
            &self.v_psos.lmhead_q8_argmax1_m4
        } else {
            &self.v_psos.lmhead_q8_argmax1
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &**lm_pso];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.ffn_normed, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.output_weight, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.partial_vals, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.partial_idx, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&lm_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VLmHeadParams>(),
                atIndex: 4_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_lm, threadsPerThreadgroup: tptg32x4];
        }
        memory_barrier(encoder);

        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &*self.v_psos.argmax_stage2];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.partial_vals, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.partial_idx, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.out_tokens, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&lm_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VLmHeadParams>(),
                atIndex: 3_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_m, threadsPerThreadgroup: tptg256];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_verify_layer(
        &self,
        encoder: &AnyObject,
        slot_idx: usize,
        ip: usize,
        start_pos: usize,
        batch_m: usize,
        n_blocks: &mut usize,
        loop_layer: Option<&GpuInk2LoopLayer>,
        n_bank: usize,
    ) {
        let layer = &self.layers[ip];
        let slot = &self.slots[slot_idx];
        let n_embd = self.cfg.n_embd;
        let n_embd_bytes = n_embd * core::mem::size_of::<f32>();
        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;
        let hlen = self.cfg.shortconv_l_cache.saturating_sub(1);
        let hist_stride = hlen + MAX_INK2_VERIFY_BATCH;
        let blocks_tok_stride = MAX_INK2_RES_BLOCKS * n_embd;

        // Save inp_sa = cur concurrently with attention input mix/norm (and loop_msgs in pass > 0).
        self.encode_v_copy(
            encoder,
            &self.v_scratch.cur,
            n_embd,
            0,
            &self.v_scratch.inp_sa,
            n_embd,
            0,
            n_embd,
            batch_m,
        );
        let (k_in_off, v_in_off) = if let Some(ll) = loop_layer {
            self.encode_v_mix_depth(
                encoder,
                &self.v_scratch.bank_norm,
                n_bank,
                &self.v_scratch.bank_out,
                &ll.msg_query,
                4,
                &self.v_scratch.loop_msgs,
                4 * n_embd,
                batch_m,
            );
            if let Some(ref rq) = layer.attn_res_query {
                let nq = if layer.is_swa { 1 } else { 3 };
                self.encode_v_mix_depth(
                    encoder,
                    &self.v_scratch.blocks_norm,
                    *n_blocks,
                    &self.v_scratch.cur,
                    rq,
                    nq,
                    &self.v_scratch.attn_in,
                    3 * n_embd,
                    batch_m,
                );
            } else {
                self.encode_v_copy(
                    encoder,
                    &self.v_scratch.cur,
                    n_embd,
                    0,
                    &self.v_scratch.attn_in,
                    3 * n_embd,
                    0,
                    n_embd,
                    batch_m,
                );
            }
            memory_barrier(encoder);

            if layer.is_swa {
                self.encode_v_copy(
                    encoder,
                    &self.v_scratch.attn_in,
                    3 * n_embd,
                    0,
                    &self.v_scratch.attn_in,
                    3 * n_embd,
                    n_embd,
                    n_embd,
                    batch_m,
                );
                self.encode_v_copy(
                    encoder,
                    &self.v_scratch.attn_in,
                    3 * n_embd,
                    0,
                    &self.v_scratch.attn_in,
                    3 * n_embd,
                    2 * n_embd,
                    n_embd,
                    batch_m,
                );
                memory_barrier(encoder);
            }

            self.encode_v_loop_ctrl_batch(
                encoder,
                &self.v_scratch.attn_in,
                3 * n_embd,
                0,
                0,
                ll,
                0,
                3,
                batch_m,
            );

            if layer.is_swa {
                let g = layer.attn_norm_swa.as_ref().map(|b| (b, 0));
                for j in 0..3 {
                    self.encode_v_rmsnorm(
                        encoder,
                        &self.v_scratch.attn_in,
                        3 * n_embd,
                        j * n_embd,
                        g,
                        &self.v_scratch.attn_normed,
                        3 * n_embd,
                        j * n_embd,
                        batch_m,
                        eps,
                    );
                }
            } else {
                for j in 0..3 {
                    let g = layer
                        .attn_qkv_inp_norm
                        .as_ref()
                        .map(|b| (b, j * n_embd_bytes));
                    self.encode_v_rmsnorm(
                        encoder,
                        &self.v_scratch.attn_in,
                        3 * n_embd,
                        j * n_embd,
                        g,
                        &self.v_scratch.attn_normed,
                        3 * n_embd,
                        j * n_embd,
                        batch_m,
                        eps,
                    );
                }
            }
            memory_barrier(encoder);
            (n_embd, 2 * n_embd)
        } else if let Some(ref rq) = layer.attn_res_query {
            if layer.is_swa {
                if let Some(ref g) = layer.attn_norm_swa {
                    self.encode_v_mix_depth_rmsnorm(
                        encoder,
                        &self.v_scratch.blocks_norm,
                        *n_blocks,
                        &self.v_scratch.cur,
                        rq,
                        g,
                        1,
                        0,
                        &self.v_scratch.attn_normed,
                        3 * n_embd,
                        batch_m,
                    );
                } else {
                    self.encode_v_mix_depth(
                        encoder,
                        &self.v_scratch.blocks_norm,
                        *n_blocks,
                        &self.v_scratch.cur,
                        rq,
                        1,
                        &self.v_scratch.attn_in,
                        3 * n_embd,
                        batch_m,
                    );
                    memory_barrier(encoder);
                    self.encode_v_rmsnorm(
                        encoder,
                        &self.v_scratch.attn_in,
                        3 * n_embd,
                        0,
                        None,
                        &self.v_scratch.attn_normed,
                        3 * n_embd,
                        0,
                        batch_m,
                        eps,
                    );
                }
                memory_barrier(encoder);
                (0, 0)
            } else if let Some(ref g_cat) = layer.attn_qkv_inp_norm {
                self.encode_v_mix_depth_rmsnorm(
                    encoder,
                    &self.v_scratch.blocks_norm,
                    *n_blocks,
                    &self.v_scratch.cur,
                    rq,
                    g_cat,
                    3,
                    n_embd,
                    &self.v_scratch.attn_normed,
                    3 * n_embd,
                    batch_m,
                );
                memory_barrier(encoder);
                (n_embd, 2 * n_embd)
            } else {
                self.encode_v_mix_depth(
                    encoder,
                    &self.v_scratch.blocks_norm,
                    *n_blocks,
                    &self.v_scratch.cur,
                    rq,
                    3,
                    &self.v_scratch.attn_in,
                    3 * n_embd,
                    batch_m,
                );
                memory_barrier(encoder);
                for j in 0..3 {
                    self.encode_v_rmsnorm(
                        encoder,
                        &self.v_scratch.attn_in,
                        3 * n_embd,
                        j * n_embd,
                        None,
                        &self.v_scratch.attn_normed,
                        3 * n_embd,
                        j * n_embd,
                        batch_m,
                        eps,
                    );
                }
                memory_barrier(encoder);
                (n_embd, 2 * n_embd)
            }
        } else {
            let g = layer.attn_norm_swa.as_ref().map(|b| (b, 0));
            self.encode_v_rmsnorm(
                encoder,
                &self.v_scratch.cur,
                n_embd,
                0,
                g,
                &self.v_scratch.attn_normed,
                3 * n_embd,
                0,
                batch_m,
                eps,
            );
            memory_barrier(encoder);
            (0, 0)
        };

        // Concurrent Q, K, V, R, Gate, Sink (+ K/V dynamic conv proj on global layers).
        // Each GEMM reads weights ONCE for all M tokens!
        self.encode_v_gemm_q8(
            encoder,
            &self.v_scratch.attn_normed,
            3 * n_embd,
            0,
            &layer.wq,
            &self.v_scratch.q_buf,
            q_dim,
            0,
            n_embd,
            q_dim,
            batch_m,
        );
        self.encode_v_gemm_q8(
            encoder,
            &self.v_scratch.attn_normed,
            3 * n_embd,
            k_in_off,
            &layer.wk,
            &self.v_scratch.k_raw,
            kv_dim,
            0,
            n_embd,
            kv_dim,
            batch_m,
        );
        self.encode_v_gemm_q8(
            encoder,
            &self.v_scratch.attn_normed,
            3 * n_embd,
            v_in_off,
            &layer.wv,
            &self.v_scratch.v_raw,
            kv_dim,
            0,
            n_embd,
            kv_dim,
            batch_m,
        );
        let r_dim = self.cfg.n_head * self.cfg.d_rel;
        self.encode_v_gemm_q8(
            encoder,
            &self.v_scratch.attn_normed,
            3 * n_embd,
            0,
            &layer.attn_rel,
            &self.v_scratch.r_buf,
            r_dim,
            0,
            n_embd,
            r_dim,
            batch_m,
        );
        self.encode_v_gemm_q8(
            encoder,
            &self.v_scratch.attn_normed,
            3 * n_embd,
            0,
            &layer.wqkv_gate,
            &self.v_scratch.gate_logits,
            q_dim,
            0,
            n_embd,
            q_dim,
            batch_m,
        );
        self.encode_v_gemm_f16(
            encoder,
            &self.v_scratch.attn_normed,
            3 * n_embd,
            0,
            &layer.attn_sink_proj_f16,
            &self.v_scratch.sinks,
            self.cfg.n_head,
            0,
            n_embd,
            self.cfg.n_head,
            batch_m,
        );
        let dyn_dim = self.cfg.shortconv_l_cache * self.cfg.n_head_kv;
        if let Some(ref kp) = layer.attn_k_conv_proj_f16 {
            self.encode_v_gemm_f16(
                encoder,
                &self.v_scratch.attn_normed,
                3 * n_embd,
                k_in_off,
                kp,
                &self.v_scratch.k_dyn,
                dyn_dim,
                0,
                n_embd,
                dyn_dim,
                batch_m,
            );
        }
        if let Some(ref vp) = layer.attn_v_conv_proj_f16 {
            self.encode_v_gemm_f16(
                encoder,
                &self.v_scratch.attn_normed,
                3 * n_embd,
                v_in_off,
                vp,
                &self.v_scratch.v_dyn,
                dyn_dim,
                0,
                n_embd,
                dyn_dim,
                batch_m,
            );
        }
        memory_barrier(encoder);

        // Concurrent: causal K shortconv+clip+store, V shortconv+norm+store, batched Q/R clip+tau.
        let has_dyn = u32::from(!layer.is_swa);
        let sc_k_p = Ink2VShortConvKParams {
            kv_dim: kv_dim as u32,
            head_dim: self.cfg.head_dim as u32,
            n_head_kv: self.cfg.n_head_kv as u32,
            n_conv: self.cfg.shortconv_l_cache as u32,
            hist_stride: hist_stride as u32,
            has_dyn,
            start_pos: start_pos as u32,
            capacity: slot.capacity as u32,
            is_swa: u32::from(slot.is_swa),
            batch_m: batch_m as u32,
            qk_clip: self.cfg.qk_clip,
            _pad0: 0,
        };
        let sc_v_p = Ink2VShortConvVParams {
            kv_dim: kv_dim as u32,
            head_dim: self.cfg.head_dim as u32,
            n_head_kv: self.cfg.n_head_kv as u32,
            n_conv: self.cfg.shortconv_l_cache as u32,
            hist_stride: hist_stride as u32,
            has_dyn,
            start_pos: start_pos as u32,
            capacity: slot.capacity as u32,
            is_swa: u32::from(slot.is_swa),
            batch_m: batch_m as u32,
            eps,
            _pad0: 0,
        };
        let qr_p = Ink2VQRClipParams {
            n_head: self.cfg.n_head as u32,
            head_dim: self.cfg.head_dim as u32,
            d_rel: self.cfg.d_rel as u32,
            batch_m: batch_m as u32,
            start_pos: start_pos as u32,
            is_swa: u32::from(layer.is_swa),
            qk_clip: self.cfg.qk_clip,
            rel_clip: self.cfg.rel_clip,
            log_scale_alpha: self.cfg.log_scale_alpha,
            log_scale_floor: self.cfg.log_scale_floor as f32,
            _pad0: 0,
            _pad1: 0,
        };
        let tg_kv = MtlSize {
            width: self.cfg.n_head_kv,
            height: 1,
            depth: 1,
        };
        let tg_qm = MtlSize {
            width: self.cfg.n_head,
            height: batch_m,
            depth: 1,
        };
        let tptg128 = MtlSize {
            width: 128,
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
                msg_send![encoder, setComputePipelineState: &*self.v_psos.shortconv_k_clip_store];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.k_raw, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.attn_k_conv, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.k_dyn, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*slot.k_conv_hist, offset: 0_usize, atIndex: 3_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*slot.k_cache, offset: 0_usize, atIndex: 4_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*slot.pos_cache, offset: 0_usize, atIndex: 5_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&sc_k_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VShortConvKParams>(),
                atIndex: 6_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_kv, threadsPerThreadgroup: tptg128];

            let _: () =
                msg_send![encoder, setComputePipelineState: &*self.v_psos.shortconv_v_norm_store];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.v_raw, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.attn_v_conv, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.v_dyn, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*slot.v_conv_hist, offset: 0_usize, atIndex: 3_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*slot.v_cache, offset: 0_usize, atIndex: 4_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&sc_v_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VShortConvVParams>(),
                atIndex: 5_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_kv, threadsPerThreadgroup: tptg128];

            let _: () = msg_send![encoder, setComputePipelineState: &*self.v_psos.q_r_clip_tau];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.q_buf, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.attn_q_clip, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.r_buf, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.attn_rel_clip, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&qr_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VQRClipParams>(),
                atIndex: 4_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_qm, threadsPerThreadgroup: tptg128];
        }
        memory_barrier(encoder);

        // Batched causal GQA + relative bias + zero sink + sigmoid gate.
        let cache_len = (start_pos + batch_m).min(slot.capacity);
        let window_limit = if layer.is_swa {
            self.cfg.sliding_window as u32
        } else {
            u32::MAX
        };
        if self.should_use_splitkv(layer, cache_len) {
            self.encode_gqa_splitkv(
                encoder,
                layer,
                slot,
                &self.v_scratch.q_buf,
                &self.v_scratch.r_buf,
                &self.v_scratch.sinks,
                &self.v_scratch.gate_logits,
                &self.v_scratch.attn_out,
                cache_len,
                start_pos,
                window_limit,
                batch_m,
            );
        } else {
            let attn_p = Ink2VAttnParams {
                n_head: self.cfg.n_head as u32,
                n_head_kv: self.cfg.n_head_kv as u32,
                head_dim: self.cfg.head_dim as u32,
                d_rel: self.cfg.d_rel as u32,
                rel_extent: (if layer.is_swa {
                    self.cfg.sliding_window
                } else {
                    self.cfg.rel_extent
                }) as u32,
                cache_len: cache_len as u32,
                start_pos: start_pos as u32,
                window_limit,
                batch_m: batch_m as u32,
                qk_scale: 1.0_f32 / (self.cfg.head_dim as f32).sqrt(),
                _pad0: 0,
                _pad1: 0,
            };
            // SAFETY: active encoder; buffers remain alive past completion.
            unsafe {
                let _: () =
                    msg_send![encoder, setComputePipelineState: &*self.v_psos.gqa_rel_sink_gate];
                let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.q_buf, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.r_buf, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.sinks, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![encoder, setBuffer: &*layer.attn_rel_bias, offset: 0_usize, atIndex: 3_usize];
                let _: () = msg_send![encoder, setBuffer: &*slot.k_cache, offset: 0_usize, atIndex: 4_usize];
                let _: () = msg_send![encoder, setBuffer: &*slot.v_cache, offset: 0_usize, atIndex: 5_usize];
                let _: () = msg_send![encoder, setBuffer: &*slot.pos_cache, offset: 0_usize, atIndex: 6_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.gate_logits, offset: 0_usize, atIndex: 7_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.attn_out, offset: 0_usize, atIndex: 8_usize];
                let _: () = msg_send![encoder, setBytes: core::ptr::from_ref(&attn_p).cast::<c_void>(), length: core::mem::size_of::<Ink2VAttnParams>(), atIndex: 9_usize];
                let _: () =
                    msg_send![encoder, dispatchThreadgroups: tg_qm, threadsPerThreadgroup: tptg256];
            }
        }
        memory_barrier(encoder);

        // Fused W_o Q8_0 GEMM + causal post-attn short-conv + conditional inp_sa residual (concurrent with block_norm!).
        let is_block_start = ip % self.cfg.attn_res_block_size == 0;
        if is_block_start {
            self.encode_v_rmsnorm(
                encoder,
                &self.v_scratch.inp_sa,
                n_embd,
                0,
                None,
                &self.v_scratch.blocks_norm,
                blocks_tok_stride,
                *n_blocks * n_embd,
                batch_m,
                1e-6_f32,
            );
            *n_blocks += 1;
        }
        let wo_p = Ink2VWoPostParams {
            in_dim: q_dim as u32,
            out_dim: n_embd as u32,
            blocks: q_dim.div_ceil(32) as u32,
            batch_m: batch_m as u32,
            n_conv: self.cfg.shortconv_l_cache as u32,
            hist_stride: hist_stride as u32,
            add_res: u32::from(!is_block_start),
            _pad0: 0,
        };
        let tg_wo = MtlSize {
            width: n_embd.div_ceil(4),
            height: 1,
            depth: 1,
        };
        let tptg32x4 = MtlSize {
            width: 32,
            height: 4,
            depth: 1,
        };
        let wo_pso = if batch_m <= 4 {
            &self.v_psos.wo_q8_postconv_res_m4
        } else {
            &self.v_psos.wo_q8_postconv_res
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &**wo_pso];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.attn_out, offset: 0_usize, atIndex: 0_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*layer.wo, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.attn_post_conv, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*slot.attn_post_hist, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.inp_sa, offset: 0_usize, atIndex: 4_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.ffn_inp, offset: 0_usize, atIndex: 5_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&wo_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VWoPostParams>(),
                atIndex: 6_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_wo, threadsPerThreadgroup: tptg32x4];
        }
        memory_barrier(encoder);

        // MoE FFN depth mix (+ optional loop ctrl[3]) + ffn_norm.
        if let Some(ll) = loop_layer {
            self.encode_v_mix_depth(
                encoder,
                &self.v_scratch.blocks_norm,
                *n_blocks,
                &self.v_scratch.ffn_inp,
                &layer.ffn_res_query,
                1,
                &self.v_scratch.ffn_in,
                n_embd,
                batch_m,
            );
            memory_barrier(encoder);
            self.encode_v_loop_ctrl_batch(
                encoder,
                &self.v_scratch.ffn_in,
                n_embd,
                0,
                3 * n_embd,
                ll,
                3,
                1,
                batch_m,
            );
            self.encode_v_rmsnorm(
                encoder,
                &self.v_scratch.ffn_in,
                n_embd,
                0,
                Some((&layer.ffn_norm, 0)),
                &self.v_scratch.ffn_normed,
                n_embd,
                0,
                batch_m,
                eps,
            );
        } else {
            self.encode_v_mix_depth_rmsnorm(
                encoder,
                &self.v_scratch.blocks_norm,
                *n_blocks,
                &self.v_scratch.ffn_inp,
                &layer.ffn_res_query,
                &layer.ffn_norm,
                1,
                0,
                &self.v_scratch.ffn_normed,
                n_embd,
                batch_m,
            );
        }
        memory_barrier(encoder);

        // Batched FP16 Router GEMM -> Top-K selection -> GPU Expert Deduplication Planner.
        self.encode_v_gemm_f16(
            encoder,
            &self.v_scratch.ffn_normed,
            n_embd,
            0,
            &layer.ffn_gate_inp_f16,
            &self.v_scratch.router_logits,
            self.cfg.n_expert,
            0,
            n_embd,
            self.cfg.n_expert,
            batch_m,
        );
        memory_barrier(encoder);

        let rt_p = Ink2VRouterSelectParams {
            n_expert: self.cfg.n_expert as u32,
            top_k: self.cfg.n_expert_used as u32,
            has_bias: u32::from(layer.exp_probs_b.is_some()),
            batch_m: batch_m as u32,
            weight_scale: self.cfg.expert_weights_scale,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let bias_buf = layer
            .exp_probs_b
            .as_ref()
            .unwrap_or(&self.scratch.dummy_f32);
        let tg1 = MtlSize {
            width: 1,
            height: 1,
            depth: 1,
        };
        let tptg32x8 = MtlSize {
            width: 32,
            height: 8,
            depth: 1,
        };
        // Fused Router Top-K + GPU Expert Deduplication Planner (eliminates 48 barriers!).
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () =
                msg_send![encoder, setComputePipelineState: &*self.v_psos.router_topk_dedup_plan];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.router_logits, offset: 0_usize, atIndex: 0_usize];
            let _: () =
                msg_send![encoder, setBuffer: &**bias_buf, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.unique_count, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.unique_exp_id, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.unique_mask, offset: 0_usize, atIndex: 4_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.unique_slot, offset: 0_usize, atIndex: 5_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.unique_weight, offset: 0_usize, atIndex: 6_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&rt_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VRouterSelectParams>(),
                atIndex: 7_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg1, threadsPerThreadgroup: tptg32x8];
        }
        memory_barrier(encoder);

        // Expert-deduplicated Gate+Up + SITU (reads each unique expert slab ONCE!).
        let (gu_pso, gu_blocks) = match layer.ffn_gate_up_kind {
            Ink2MoeQuantKind::Nvfp4 | Ink2MoeQuantKind::Q80 => (
                if batch_m <= 4 {
                    &self.v_psos.moe_gate_up_dedup_nvfp4_m4
                } else {
                    &self.v_psos.moe_gate_up_dedup_nvfp4
                },
                n_embd.div_ceil(64),
            ),
            Ink2MoeQuantKind::Q5K => (&self.v_psos.moe_gate_up_dedup_q5_k, n_embd.div_ceil(256)),
        };
        let gu_p = Ink2VMoeGateUpParams {
            in_dim: n_embd as u32,
            n_ff: self.cfg.n_ff_exp as u32,
            blocks: gu_blocks as u32,
            top_k: self.cfg.n_expert_used as u32,
            batch_m: batch_m as u32,
            situ_beta: self.cfg.situ_beta,
            situ_linear_beta: self.cfg.situ_linear_beta,
            _pad0: 0,
        };
        let max_unique = (batch_m * self.cfg.n_expert_used).min(self.cfg.n_expert);
        let tg_gu = MtlSize {
            width: self.cfg.n_ff_exp.div_ceil(4),
            height: max_unique,
            depth: 1,
        };
        let tptg32x4_moe = MtlSize {
            width: 32,
            height: 4,
            depth: 1,
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &**gu_pso];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.ffn_normed, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.ffn_gate_up, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.ffn_gate_up_scales, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.unique_count, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.unique_exp_id, offset: 0_usize, atIndex: 4_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.unique_mask, offset: 0_usize, atIndex: 5_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.unique_slot, offset: 0_usize, atIndex: 6_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.moe_hidden, offset: 0_usize, atIndex: 7_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&gu_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VMoeGateUpParams>(),
                atIndex: 8_usize
            ];
            let _: () = msg_send![
                encoder,
                dispatchThreadgroups: tg_gu,
                threadsPerThreadgroup: tptg32x4_moe
            ];
        }
        memory_barrier(encoder);

        // 2-Stage Parallel Expert-deduplicated MoE Down + causal post-FFN short-conv + residual add -> v_scratch.cur.
        let (dn_pso, dn_blocks, dn_rows_per_tg) = match layer.ffn_down_kind {
            Ink2MoeQuantKind::Nvfp4 | Ink2MoeQuantKind::Q5K => (
                if batch_m <= 4 {
                    &self.v_psos.moe_down_stage1_nvfp4_m4
                } else {
                    &self.v_psos.moe_down_stage1_nvfp4
                },
                self.cfg.n_ff_exp.div_ceil(64),
                8_usize,
            ),
            Ink2MoeQuantKind::Q80 => (
                &self.v_psos.moe_down_stage1_q8_0,
                self.cfg.n_ff_exp.div_ceil(32),
                4_usize,
            ),
        };
        let dn_p = Ink2VMoeDownParams {
            in_dim: self.cfg.n_ff_exp as u32,
            out_dim: n_embd as u32,
            blocks: dn_blocks as u32,
            top_k: self.cfg.n_expert_used as u32,
            batch_m: batch_m as u32,
            n_conv: self.cfg.shortconv_l_cache as u32,
            hist_stride: hist_stride as u32,
            _pad0: 0,
        };
        let tg_dn1 = MtlSize {
            width: n_embd.div_ceil(dn_rows_per_tg),
            height: max_unique,
            depth: 1,
        };
        let tg_dn2 = MtlSize {
            width: n_embd.div_ceil(64),
            height: 1,
            depth: 1,
        };
        let tptg64 = MtlSize {
            width: 64,
            height: 1,
            depth: 1,
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &**dn_pso];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.moe_hidden, offset: 0_usize, atIndex: 0_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*layer.ffn_down, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.ffn_down_scales, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.unique_count, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.unique_exp_id, offset: 0_usize, atIndex: 4_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.unique_mask, offset: 0_usize, atIndex: 5_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.unique_slot, offset: 0_usize, atIndex: 6_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.unique_weight, offset: 0_usize, atIndex: 7_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.moe_down_parts, offset: 0_usize, atIndex: 8_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&dn_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VMoeDownParams>(),
                atIndex: 9_usize
            ];
            let _: () = msg_send![
                encoder,
                dispatchThreadgroups: tg_dn1,
                threadsPerThreadgroup: tptg32x4_moe
            ];
        }
        memory_barrier(encoder);
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![
                encoder,
                setComputePipelineState: &*self.v_psos.moe_down_reduce_postconv_res
            ];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.moe_down_parts, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.ffn_post_conv, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*slot.ffn_post_hist, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.ffn_inp, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.cur, offset: 0_usize, atIndex: 4_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&dn_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VMoeDownParams>(),
                atIndex: 5_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_dn2, threadsPerThreadgroup: tptg64];
        }
        memory_barrier(encoder);
    }
}
