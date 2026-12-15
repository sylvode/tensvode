//! Per-layer tiled Metal prefill encoding for `MetalResidentInkling2Session`.

use core::ffi::c_void;
use objc2::msg_send;
use objc2::runtime::AnyObject;
use crate::metal_gpu_exec::imp::MtlSize;
use crate::metal_inkling2_resident_types::{Ink2MoeQuantKind, MAX_INK2_RES_BLOCKS};
use crate::metal_inkling2_verify_msl::MAX_INK2_VERIFY_BATCH;
use super::super::imp::{GpuInk2LoopLayer, MetalResidentInkling2Session, memory_barrier};
use super::prefill_state::*;

impl MetalResidentInkling2Session {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_prefill_layer(
        &self,
        p_state: &Ink2PrefillState,
        encoder: &AnyObject,
        slot_idx: usize,
        ip: usize,
        start_pos: usize,
        batch_m: usize,
        n_blocks: &mut usize,
        loop_layer: Option<&GpuInk2LoopLayer>,
        n_bank: usize,
    ) {
        let sc = &p_state.scratch;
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

        self.encode_p_copy(
            encoder, &sc.cur, n_embd, 0, &sc.inp_sa, n_embd, 0, n_embd, batch_m,
        );
        let (k_in_off, v_in_off) = if let Some(ll) = loop_layer {
            self.encode_p_mix_depth(
                encoder,
                &sc.bank_norm,
                n_bank,
                &sc.bank_out,
                &ll.msg_query,
                4,
                &sc.loop_msgs,
                4 * n_embd,
                batch_m,
            );
            if let Some(ref rq) = layer.attn_res_query {
                let nq = if layer.is_swa { 1 } else { 3 };
                self.encode_p_mix_depth(
                    encoder,
                    &sc.blocks_norm,
                    *n_blocks,
                    &sc.cur,
                    rq,
                    nq,
                    &sc.attn_in,
                    3 * n_embd,
                    batch_m,
                );
            } else {
                self.encode_p_copy(
                    encoder,
                    &sc.cur,
                    n_embd,
                    0,
                    &sc.attn_in,
                    3 * n_embd,
                    0,
                    n_embd,
                    batch_m,
                );
            }
            memory_barrier(encoder);

            if layer.is_swa {
                self.encode_p_copy(
                    encoder,
                    &sc.attn_in,
                    3 * n_embd,
                    0,
                    &sc.attn_in,
                    3 * n_embd,
                    n_embd,
                    n_embd,
                    batch_m,
                );
                self.encode_p_copy(
                    encoder,
                    &sc.attn_in,
                    3 * n_embd,
                    0,
                    &sc.attn_in,
                    3 * n_embd,
                    2 * n_embd,
                    n_embd,
                    batch_m,
                );
                memory_barrier(encoder);
            }

            self.encode_p_loop_ctrl_batch(
                p_state,
                encoder,
                &sc.attn_in,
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
                    self.encode_p_rmsnorm(
                        encoder,
                        &sc.attn_in,
                        3 * n_embd,
                        j * n_embd,
                        g,
                        &sc.attn_normed,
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
                    self.encode_p_rmsnorm(
                        encoder,
                        &sc.attn_in,
                        3 * n_embd,
                        j * n_embd,
                        g,
                        &sc.attn_normed,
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
                    self.encode_p_mix_depth_rmsnorm(
                        encoder,
                        &sc.blocks_norm,
                        *n_blocks,
                        &sc.cur,
                        rq,
                        g,
                        1,
                        0,
                        &sc.attn_normed,
                        3 * n_embd,
                        batch_m,
                    );
                } else {
                    self.encode_p_mix_depth(
                        encoder,
                        &sc.blocks_norm,
                        *n_blocks,
                        &sc.cur,
                        rq,
                        1,
                        &sc.attn_in,
                        3 * n_embd,
                        batch_m,
                    );
                    memory_barrier(encoder);
                    self.encode_p_rmsnorm(
                        encoder,
                        &sc.attn_in,
                        3 * n_embd,
                        0,
                        None,
                        &sc.attn_normed,
                        3 * n_embd,
                        0,
                        batch_m,
                        eps,
                    );
                }
                memory_barrier(encoder);
                (0, 0)
            } else if let Some(ref g_cat) = layer.attn_qkv_inp_norm {
                self.encode_p_mix_depth_rmsnorm(
                    encoder,
                    &sc.blocks_norm,
                    *n_blocks,
                    &sc.cur,
                    rq,
                    g_cat,
                    3,
                    n_embd,
                    &sc.attn_normed,
                    3 * n_embd,
                    batch_m,
                );
                memory_barrier(encoder);
                (n_embd, 2 * n_embd)
            } else {
                self.encode_p_mix_depth(
                    encoder,
                    &sc.blocks_norm,
                    *n_blocks,
                    &sc.cur,
                    rq,
                    3,
                    &sc.attn_in,
                    3 * n_embd,
                    batch_m,
                );
                memory_barrier(encoder);
                for j in 0..3 {
                    self.encode_p_rmsnorm(
                        encoder,
                        &sc.attn_in,
                        3 * n_embd,
                        j * n_embd,
                        None,
                        &sc.attn_normed,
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
            self.encode_p_rmsnorm(
                encoder,
                &sc.cur,
                n_embd,
                0,
                g,
                &sc.attn_normed,
                3 * n_embd,
                0,
                batch_m,
                eps,
            );
            memory_barrier(encoder);
            (0, 0)
        };

        // Concurrent fused Q+Gate, K+V (paired on SWA), R, Sink (+ K/V dyn conv on global layers).
        self.encode_p_gemm_q8_pair(
            p_state,
            encoder,
            &sc.attn_normed,
            3 * n_embd,
            0,
            &layer.wq,
            &layer.wqkv_gate,
            &sc.q_buf,
            &sc.gate_logits,
            q_dim,
            n_embd,
            q_dim,
            batch_m,
        );
        if k_in_off == v_in_off {
            self.encode_p_gemm_q8_pair(
                p_state,
                encoder,
                &sc.attn_normed,
                3 * n_embd,
                k_in_off,
                &layer.wk,
                &layer.wv,
                &sc.k_raw,
                &sc.v_raw,
                kv_dim,
                n_embd,
                kv_dim,
                batch_m,
            );
        } else {
            self.encode_p_gemm_q8(
                p_state,
                encoder,
                &sc.attn_normed,
                3 * n_embd,
                k_in_off,
                &layer.wk,
                &sc.k_raw,
                kv_dim,
                0,
                n_embd,
                kv_dim,
                batch_m,
            );
            self.encode_p_gemm_q8(
                p_state,
                encoder,
                &sc.attn_normed,
                3 * n_embd,
                v_in_off,
                &layer.wv,
                &sc.v_raw,
                kv_dim,
                0,
                n_embd,
                kv_dim,
                batch_m,
            );
        }
        let r_dim = self.cfg.n_head * self.cfg.d_rel;
        self.encode_p_gemm_q8(
            p_state,
            encoder,
            &sc.attn_normed,
            3 * n_embd,
            0,
            &layer.attn_rel,
            &sc.r_buf,
            r_dim,
            0,
            n_embd,
            r_dim,
            batch_m,
        );
        self.encode_p_gemm_f16(
            p_state,
            encoder,
            &sc.attn_normed,
            3 * n_embd,
            0,
            &layer.attn_sink_proj_f16,
            &sc.sinks,
            self.cfg.n_head,
            0,
            n_embd,
            self.cfg.n_head,
            batch_m,
        );
        let dyn_dim = self.cfg.shortconv_l_cache * self.cfg.n_head_kv;
        if let Some(ref kp) = layer.attn_k_conv_proj_f16 {
            self.encode_p_gemm_f16(
                p_state,
                encoder,
                &sc.attn_normed,
                3 * n_embd,
                k_in_off,
                kp,
                &sc.k_dyn,
                dyn_dim,
                0,
                n_embd,
                dyn_dim,
                batch_m,
            );
        }
        if let Some(ref vp) = layer.attn_v_conv_proj_f16 {
            self.encode_p_gemm_f16(
                p_state,
                encoder,
                &sc.attn_normed,
                3 * n_embd,
                v_in_off,
                vp,
                &sc.v_dyn,
                dyn_dim,
                0,
                n_embd,
                dyn_dim,
                batch_m,
            );
        }
        memory_barrier(encoder);

        // Concurrent: register-resident causal K/V short-conv + store + Q/R clip+tau.
        let has_dyn = u32::from(!layer.is_swa);
        let sc_k_p = Ink2PShortConvKParams {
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
        let sc_v_p = Ink2PShortConvVParams {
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
        let qr_p = Ink2PQRClipParams {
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
            height: batch_m,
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
            let _: () = msg_send![
                encoder,
                setComputePipelineState: &*p_state.psos.shortconv_k_clip_store
            ];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.k_raw, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.attn_k_conv, offset: 0_usize, atIndex: 1_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.k_dyn, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*slot.k_conv_hist, offset: 0_usize, atIndex: 3_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*slot.k_cache, offset: 0_usize, atIndex: 4_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*slot.pos_cache, offset: 0_usize, atIndex: 5_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&sc_k_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PShortConvKParams>(),
                atIndex: 6_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_kv, threadsPerThreadgroup: tptg128];

            let _: () = msg_send![
                encoder,
                setComputePipelineState: &*p_state.psos.shortconv_v_norm_store
            ];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.v_raw, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.attn_v_conv, offset: 0_usize, atIndex: 1_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.v_dyn, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*slot.v_conv_hist, offset: 0_usize, atIndex: 3_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*slot.v_cache, offset: 0_usize, atIndex: 4_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&sc_v_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PShortConvVParams>(),
                atIndex: 5_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_kv, threadsPerThreadgroup: tptg128];

            let _: () = msg_send![encoder, setComputePipelineState: &*self.v_psos.q_r_clip_tau];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.q_buf, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.attn_q_clip, offset: 0_usize, atIndex: 1_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.r_buf, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.attn_rel_clip, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&qr_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PQRClipParams>(),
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
        let attn_p = Ink2PAttnParams {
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
        let use_flash_gqa = batch_m >= 8 && self.cfg.head_dim <= 128 && self.cfg.d_rel <= 32;
        let (attn_pso, tg_attn, tptg_attn) = if use_flash_gqa {
            let group_size = self.cfg.n_head / self.cfg.n_head_kv;
            let total_q_per_kv = group_size * batch_m;
            (
                &p_state.psos.flash_gqa_rel_sink_gate,
                MtlSize {
                    width: self.cfg.n_head_kv,
                    height: total_q_per_kv.div_ceil(32),
                    depth: 1,
                },
                tptg128,
            )
        } else {
            (&self.v_psos.gqa_rel_sink_gate, tg_qm, tptg256)
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &**attn_pso];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.q_buf, offset: 0_usize, atIndex: 0_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.r_buf, offset: 0_usize, atIndex: 1_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.sinks, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.attn_rel_bias, offset: 0_usize, atIndex: 3_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*slot.k_cache, offset: 0_usize, atIndex: 4_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*slot.v_cache, offset: 0_usize, atIndex: 5_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*slot.pos_cache, offset: 0_usize, atIndex: 6_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.gate_logits, offset: 0_usize, atIndex: 7_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.attn_out, offset: 0_usize, atIndex: 8_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&attn_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PAttnParams>(),
                atIndex: 9_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_attn, threadsPerThreadgroup: tptg_attn];
        }
        // Commit K/V short-conv ring tails concurrently alongside FlashGQA (zero extra barriers).
        self.encode_p_commit_conv_ring(
            p_state,
            encoder,
            &sc.k_raw,
            &slot.k_conv_hist,
            kv_dim,
            batch_m,
            hist_stride,
        );
        self.encode_p_commit_conv_ring(
            p_state,
            encoder,
            &sc.v_raw,
            &slot.v_conv_hist,
            kv_dim,
            batch_m,
            hist_stride,
        );
        memory_barrier(encoder);

        // Concurrent: optional block_norm + tiled Wo Q8_0 GEMM -> register-resident post-attn short-conv + residual.
        let is_block_start = ip % self.cfg.attn_res_block_size == 0;
        if is_block_start {
            self.encode_p_rmsnorm(
                encoder,
                &sc.inp_sa,
                n_embd,
                0,
                None,
                &sc.blocks_norm,
                blocks_tok_stride,
                *n_blocks * n_embd,
                batch_m,
                1e-6_f32,
            );
            *n_blocks += 1;
        }
        self.encode_p_gemm_q8(
            p_state,
            encoder,
            &sc.attn_out,
            q_dim,
            0,
            &layer.wo,
            &sc.wo_out,
            n_embd,
            0,
            q_dim,
            n_embd,
            batch_m,
        );
        memory_barrier(encoder);

        let post_wo_p = Ink2PPostConvParams {
            out_dim: n_embd as u32,
            batch_m: batch_m as u32,
            n_conv: self.cfg.shortconv_l_cache as u32,
            hist_stride: hist_stride as u32,
            add_res: u32::from(!is_block_start),
            top_k: 0,
            _pad0: 0,
            _pad1: 0,
        };
        let tg_emb = MtlSize {
            width: n_embd.div_ceil(256),
            height: batch_m,
            depth: 1,
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &*p_state.psos.postconv_res];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.wo_out, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.attn_post_conv, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*slot.attn_post_hist, offset: 0_usize, atIndex: 2_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.inp_sa, offset: 0_usize, atIndex: 3_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.ffn_inp, offset: 0_usize, atIndex: 4_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&post_wo_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PPostConvParams>(),
                atIndex: 5_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_emb, threadsPerThreadgroup: tptg256];
        }
        memory_barrier(encoder);
        // Commit post-attn conv ring tail concurrently alongside FFN depth-mix/norm (zero extra barriers).
        self.encode_p_commit_conv_ring(
            p_state,
            encoder,
            &sc.wo_out,
            &slot.attn_post_hist,
            n_embd,
            batch_m,
            hist_stride,
        );

        // MoE FFN depth mix (+ optional loop ctrl[3]) + ffn_norm.
        if let Some(ll) = loop_layer {
            self.encode_p_mix_depth(
                encoder,
                &sc.blocks_norm,
                *n_blocks,
                &sc.ffn_inp,
                &layer.ffn_res_query,
                1,
                &sc.ffn_in,
                n_embd,
                batch_m,
            );
            memory_barrier(encoder);
            self.encode_p_loop_ctrl_batch(
                p_state,
                encoder,
                &sc.ffn_in,
                n_embd,
                0,
                3 * n_embd,
                ll,
                3,
                1,
                batch_m,
            );
            self.encode_p_rmsnorm(
                encoder,
                &sc.ffn_in,
                n_embd,
                0,
                Some((&layer.ffn_norm, 0)),
                &sc.ffn_normed,
                n_embd,
                0,
                batch_m,
                eps,
            );
        } else {
            self.encode_p_mix_depth_rmsnorm(
                encoder,
                &sc.blocks_norm,
                *n_blocks,
                &sc.ffn_inp,
                &layer.ffn_res_query,
                &layer.ffn_norm,
                1,
                0,
                &sc.ffn_normed,
                n_embd,
                batch_m,
            );
        }
        memory_barrier(encoder);

        // Tiled FP16 Router GEMM -> 8-SIMD Parallel Top-K + Compact Per-Expert Grouping.
        self.encode_p_gemm_f16(
            p_state,
            encoder,
            &sc.ffn_normed,
            n_embd,
            0,
            &layer.ffn_gate_inp_f16,
            &sc.router_logits,
            self.cfg.n_expert,
            0,
            n_embd,
            self.cfg.n_expert,
            batch_m,
        );
        memory_barrier(encoder);

        let use_moe_mm = batch_m >= 16;
        let moe_tile_size = if use_moe_mm { 64_usize } else { 4_usize };
        let rt_p = Ink2PRouterGroupParams {
            n_expert: self.cfg.n_expert as u32,
            top_k: self.cfg.n_expert_used as u32,
            has_bias: u32::from(layer.exp_probs_b.is_some()),
            batch_m: batch_m as u32,
            max_batch: sc.max_m as u32,
            weight_scale: self.cfg.expert_weights_scale,
            tile_size: moe_tile_size as u32,
            _pad1: 0,
        };
        let bias_buf = layer
            .exp_probs_b
            .as_ref()
            .unwrap_or(&self.scratch.dummy_f32);
        let tg_rt = MtlSize {
            width: batch_m.div_ceil(8),
            height: 1,
            depth: 1,
        };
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
        // Stage 1: Multi-TG parallel top-K + atomic per-expert binning (64 TGs at B=512).
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () =
                msg_send![encoder, setComputePipelineState: &*p_state.psos.router_topk_assign];
            let _: () = msg_send![encoder, setBuffer: &*sc.router_logits, offset: 0_usize, atIndex: 0_usize];
            let _: () =
                msg_send![encoder, setBuffer: &**bias_buf, offset: 0_usize, atIndex: 1_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.exp_counts, offset: 0_usize, atIndex: 2_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.exp_tok, offset: 0_usize, atIndex: 3_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.exp_slot, offset: 0_usize, atIndex: 4_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.exp_weight, offset: 0_usize, atIndex: 5_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&rt_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PRouterGroupParams>(),
                atIndex: 6_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_rt, threadsPerThreadgroup: tptg32x8];
        }
        memory_barrier(encoder);
        // Stage 2: Compact work-tile packing + atomic zero-reset of `exp_counts`.
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () =
                msg_send![encoder, setComputePipelineState: &*p_state.psos.router_pack_tiles];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.exp_counts, offset: 0_usize, atIndex: 0_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.tile_count, offset: 0_usize, atIndex: 1_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.tile_meta, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&rt_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PRouterGroupParams>(),
                atIndex: 3_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg1, threadsPerThreadgroup: tptg256];
        }
        memory_barrier(encoder);

        // Tight upper bound on compact work tiles: at most min(S, n_expert + S / moe_tile_size).
        let total_assign = batch_m * self.cfg.n_expert_used;
        let max_tiles = total_assign
            .min(self.cfg.n_expert + total_assign / moe_tile_size)
            .max(1);

        // Compact Work-Tile Gate+Up + SITU (simdgroup_float8x8 for batch_m >= 16, scalar fallback for tiny tails).
        let (gu_pso, gu_blocks) = match (use_moe_mm, layer.ffn_gate_up_kind) {
            (true, Ink2MoeQuantKind::Nvfp4 | Ink2MoeQuantKind::Q80) => {
                (&p_state.psos.moe_gate_up_nvfp4_mm, n_embd.div_ceil(64))
            }
            (true, Ink2MoeQuantKind::Q5K) => {
                (&p_state.psos.moe_gate_up_q5_k_mm, n_embd.div_ceil(256))
            }
            (false, Ink2MoeQuantKind::Nvfp4 | Ink2MoeQuantKind::Q80) => {
                (&p_state.psos.moe_gate_up_nvfp4, n_embd.div_ceil(64))
            }
            (false, Ink2MoeQuantKind::Q5K) => {
                (&p_state.psos.moe_gate_up_q5_k, n_embd.div_ceil(256))
            }
        };
        let gu_p = Ink2PMoeGateUpParams {
            in_dim: n_embd as u32,
            n_ff: self.cfg.n_ff_exp as u32,
            blocks: gu_blocks as u32,
            top_k: self.cfg.n_expert_used as u32,
            max_batch: sc.max_m as u32,
            situ_beta: self.cfg.situ_beta,
            situ_linear_beta: self.cfg.situ_linear_beta,
            _pad0: 0,
        };
        let (tg_gu, tptg_moe) = if use_moe_mm {
            (
                MtlSize {
                    width: self.cfg.n_ff_exp.div_ceil(32),
                    height: max_tiles,
                    depth: 1,
                },
                tptg128,
            )
        } else {
            (
                MtlSize {
                    width: self.cfg.n_ff_exp.div_ceil(4),
                    height: max_tiles,
                    depth: 1,
                },
                MtlSize {
                    width: 32,
                    height: 4,
                    depth: 1,
                },
            )
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &**gu_pso];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.ffn_normed, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.ffn_gate_up, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.ffn_gate_up_scales, offset: 0_usize, atIndex: 2_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.tile_count, offset: 0_usize, atIndex: 3_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.tile_meta, offset: 0_usize, atIndex: 4_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.exp_tok, offset: 0_usize, atIndex: 5_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.exp_slot, offset: 0_usize, atIndex: 6_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.moe_hidden, offset: 0_usize, atIndex: 7_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&gu_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PMoeGateUpParams>(),
                atIndex: 8_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_gu, threadsPerThreadgroup: tptg_moe];
        }
        memory_barrier(encoder);

        // Compact Work-Tile Down Stage-1 (zero atomics!) -> Deterministic Reduce + Post-FFN Short-Conv.
        let (dn_pso, dn_blocks) = match (use_moe_mm, layer.ffn_down_kind) {
            (true, Ink2MoeQuantKind::Nvfp4 | Ink2MoeQuantKind::Q5K) => (
                &p_state.psos.moe_down_nvfp4_mm,
                self.cfg.n_ff_exp.div_ceil(64),
            ),
            (true, Ink2MoeQuantKind::Q80) => (
                &p_state.psos.moe_down_q8_0_mm,
                self.cfg.n_ff_exp.div_ceil(32),
            ),
            (false, Ink2MoeQuantKind::Nvfp4 | Ink2MoeQuantKind::Q5K) => {
                (&p_state.psos.moe_down_nvfp4, self.cfg.n_ff_exp.div_ceil(64))
            }
            (false, Ink2MoeQuantKind::Q80) => {
                (&p_state.psos.moe_down_q8_0, self.cfg.n_ff_exp.div_ceil(32))
            }
        };
        let dn_p = Ink2PMoeDownParams {
            in_dim: self.cfg.n_ff_exp as u32,
            out_dim: n_embd as u32,
            blocks: dn_blocks as u32,
            top_k: self.cfg.n_expert_used as u32,
            max_batch: sc.max_m as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let tg_dn = MtlSize {
            width: if use_moe_mm {
                n_embd.div_ceil(64)
            } else {
                n_embd.div_ceil(4)
            },
            height: max_tiles,
            depth: 1,
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &**dn_pso];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.moe_hidden, offset: 0_usize, atIndex: 0_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*layer.ffn_down, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.ffn_down_scales, offset: 0_usize, atIndex: 2_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.tile_count, offset: 0_usize, atIndex: 3_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.tile_meta, offset: 0_usize, atIndex: 4_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.exp_tok, offset: 0_usize, atIndex: 5_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.exp_slot, offset: 0_usize, atIndex: 6_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.exp_weight, offset: 0_usize, atIndex: 7_usize];
            let _: () = msg_send![encoder, setBuffer: &*sc.moe_down_parts, offset: 0_usize, atIndex: 8_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&dn_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PMoeDownParams>(),
                atIndex: 9_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_dn, threadsPerThreadgroup: tptg_moe];
        }
        memory_barrier(encoder);

        let red_p = Ink2PPostConvParams {
            out_dim: n_embd as u32,
            batch_m: batch_m as u32,
            n_conv: self.cfg.shortconv_l_cache as u32,
            hist_stride: hist_stride as u32,
            add_res: 1,
            top_k: self.cfg.n_expert_used as u32,
            _pad0: 0,
            _pad1: 0,
        };
        // 2D-parallel MoE Down sum -> sc.wo_out, then 2D-parallel post-FFN short-conv + residual -> sc.cur.
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &*p_state.psos.moe_reduce_sum];
            let _: () = msg_send![encoder, setBuffer: &*sc.moe_down_parts, offset: 0_usize, atIndex: 0_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.wo_out, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&red_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PPostConvParams>(),
                atIndex: 2_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_emb, threadsPerThreadgroup: tptg256];
        }
        memory_barrier(encoder);
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &*p_state.psos.postconv_res];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.wo_out, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.ffn_post_conv, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*slot.ffn_post_hist, offset: 0_usize, atIndex: 2_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.ffn_inp, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![encoder, setBuffer: &*sc.cur, offset: 0_usize, atIndex: 4_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&red_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PPostConvParams>(),
                atIndex: 5_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_emb, threadsPerThreadgroup: tptg256];
        }
        memory_barrier(encoder);
        self.encode_p_commit_conv_ring(
            p_state,
            encoder,
            &sc.wo_out,
            &slot.ffn_post_hist,
            n_embd,
            batch_m,
            hist_stride,
        );
        memory_barrier(encoder);
    }
}
