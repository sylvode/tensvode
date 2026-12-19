//! Per-layer CUDA dispatch encoding for `CudaResidentInkling2Session`.

#![allow(unsafe_code)]

use super::{CudaInk2MoeQuantKind, CudaResidentInkling2Session, GpuInk2LoopLayer};
use core::ffi::c_void;
use tensvode_core_error::{CoreError, CoreResult};

impl CudaResidentInkling2Session {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn enqueue_layer(
        &self,
        slot_idx: usize,
        ip: usize,
        pos: usize,
        tau: f32,
        n_blocks: &mut usize,
        loop_layer: Option<&GpuInk2LoopLayer>,
        n_bank: usize,
    ) -> CoreResult<()> {
        let layer = &self.layers[ip];
        let slot = &self.slots[slot_idx];
        let n_embd = self.cfg.n_embd;
        let n_embd_bytes = (n_embd * 4) as u64;
        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;

        self.enqueue_copy(self.scratch.cur, 0, self.scratch.inp_sa, 0, n_embd)?;

        let (k_in_off, v_in_off) = if let Some(ll) = loop_layer {
            self.enqueue_mix_depth(
                self.scratch.bank_norm,
                n_bank,
                self.scratch.bank_out,
                ll.msg_query,
                4,
                self.scratch.loop_msgs,
            )?;
            if layer.attn_res_query != 0 {
                let nq = if layer.is_swa { 1 } else { 3 };
                self.enqueue_mix_depth(
                    self.scratch.blocks_norm,
                    *n_blocks,
                    self.scratch.cur,
                    layer.attn_res_query,
                    nq,
                    self.scratch.attn_in,
                )?;
            } else {
                self.enqueue_copy(self.scratch.cur, 0, self.scratch.attn_in, 0, n_embd)?;
            }
            if layer.is_swa {
                self.enqueue_copy(
                    self.scratch.attn_in,
                    0,
                    self.scratch.attn_in,
                    n_embd,
                    n_embd,
                )?;
                self.enqueue_copy(
                    self.scratch.attn_in,
                    0,
                    self.scratch.attn_in,
                    2 * n_embd,
                    n_embd,
                )?;
            }
            self.enqueue_loop_control_batch(self.scratch.attn_in, 0, 0, ll, 0, 3)?;
            for j in 0..3 {
                let g = if layer.is_swa {
                    layer.attn_norm_swa
                } else if layer.attn_qkv_inp_norm != 0 {
                    layer.attn_qkv_inp_norm + (j as u64) * n_embd_bytes
                } else {
                    0
                };
                self.enqueue_rmsnorm(
                    self.scratch.attn_in + (j as u64) * n_embd_bytes,
                    g,
                    self.scratch.attn_normed,
                    j * n_embd,
                    eps,
                )?;
            }
            (n_embd_bytes, 2 * n_embd_bytes)
        } else if layer.attn_res_query != 0 {
            if layer.is_swa {
                if layer.attn_norm_swa != 0 {
                    self.enqueue_mix_depth_rmsnorm(
                        self.scratch.blocks_norm,
                        *n_blocks,
                        self.scratch.cur,
                        layer.attn_res_query,
                        layer.attn_norm_swa,
                        1,
                        0,
                        eps,
                        self.scratch.attn_normed,
                    )?;
                } else {
                    self.enqueue_mix_depth(
                        self.scratch.blocks_norm,
                        *n_blocks,
                        self.scratch.cur,
                        layer.attn_res_query,
                        1,
                        self.scratch.attn_in,
                    )?;
                    self.enqueue_rmsnorm(
                        self.scratch.attn_in,
                        0,
                        self.scratch.attn_normed,
                        0,
                        eps,
                    )?;
                }
                (0, 0)
            } else if layer.attn_qkv_inp_norm != 0 {
                self.enqueue_mix_depth_rmsnorm(
                    self.scratch.blocks_norm,
                    *n_blocks,
                    self.scratch.cur,
                    layer.attn_res_query,
                    layer.attn_qkv_inp_norm,
                    3,
                    n_embd,
                    eps,
                    self.scratch.attn_normed,
                )?;
                (n_embd_bytes, 2 * n_embd_bytes)
            } else {
                self.enqueue_mix_depth(
                    self.scratch.blocks_norm,
                    *n_blocks,
                    self.scratch.cur,
                    layer.attn_res_query,
                    3,
                    self.scratch.attn_in,
                )?;
                for j in 0..3 {
                    self.enqueue_rmsnorm(
                        self.scratch.attn_in + (j as u64) * n_embd_bytes,
                        0,
                        self.scratch.attn_normed,
                        j * n_embd,
                        eps,
                    )?;
                }
                (n_embd_bytes, 2 * n_embd_bytes)
            }
        } else {
            self.enqueue_rmsnorm(
                self.scratch.cur,
                layer.attn_norm_swa,
                self.scratch.attn_normed,
                0,
                eps,
            )?;
            (0, 0)
        };

        // Q, K, V, R, Gate, Sink (+ K/V dynamic conv proj on global layers).
        self.enqueue_gemv_q8(
            self.scratch.attn_normed,
            layer.wq,
            self.scratch.q_buf,
            n_embd,
            q_dim,
        )?;
        self.enqueue_gemv_q8(
            self.scratch.attn_normed + k_in_off,
            layer.wk,
            self.scratch.k_raw,
            n_embd,
            kv_dim,
        )?;
        self.enqueue_gemv_q8(
            self.scratch.attn_normed + v_in_off,
            layer.wv,
            self.scratch.v_raw,
            n_embd,
            kv_dim,
        )?;
        self.enqueue_gemv_q8(
            self.scratch.attn_normed,
            layer.attn_rel,
            self.scratch.r_buf,
            n_embd,
            self.cfg.n_head * self.cfg.d_rel,
        )?;
        self.enqueue_gemv_q8(
            self.scratch.attn_normed,
            layer.wqkv_gate,
            self.scratch.gate_logits,
            n_embd,
            q_dim,
        )?;
        self.enqueue_gemv_f16(
            self.scratch.attn_normed,
            layer.attn_sink_proj_f16,
            self.scratch.sinks,
            n_embd,
            self.cfg.n_head,
        )?;
        let dyn_dim = self.cfg.shortconv_l_cache * self.cfg.n_head_kv;
        if layer.attn_k_conv_proj_f16 != 0 {
            self.enqueue_gemv_f16(
                self.scratch.attn_normed + k_in_off,
                layer.attn_k_conv_proj_f16,
                self.scratch.k_dyn,
                n_embd,
                dyn_dim,
            )?;
        }
        if layer.attn_v_conv_proj_f16 != 0 {
            self.enqueue_gemv_f16(
                self.scratch.attn_normed + v_in_off,
                layer.attn_v_conv_proj_f16,
                self.scratch.v_dyn,
                n_embd,
                dyn_dim,
            )?;
        }

        // K shortconv+clip+store, V shortconv+norm+store, Q/R clip+tau.
        let kv_slot = pos % slot.capacity;
        let cache_len = (pos + 1).min(slot.capacity);
        let has_dyn = u32::from(!layer.is_swa);
        {
            let mut kr = self.scratch.k_raw;
            let mut cw = layer.attn_k_conv;
            let mut dt = self.scratch.k_dyn;
            let mut ch = slot.k_conv_hist;
            let mut kc = slot.k_cache;
            let mut pc = slot.pos_cache;
            let mut kvd = kv_dim as u32;
            let mut hd = self.cfg.head_dim as u32;
            let mut nkv = self.cfg.n_head_kv as u32;
            let mut nc = self.cfg.shortconv_l_cache as u32;
            let mut hdyn = has_dyn;
            let mut kvs = kv_slot as u32;
            let mut pos_u = pos as u32;
            let mut qkc = self.cfg.qk_clip;
            let mut p: [*mut c_void; 14] = [
                (&raw mut kr).cast(),
                (&raw mut cw).cast(),
                (&raw mut dt).cast(),
                (&raw mut ch).cast(),
                (&raw mut kc).cast(),
                (&raw mut pc).cast(),
                (&raw mut kvd).cast(),
                (&raw mut hd).cast(),
                (&raw mut nkv).cast(),
                (&raw mut nc).cast(),
                (&raw mut hdyn).cast(),
                (&raw mut kvs).cast(),
                (&raw mut pos_u).cast(),
                (&raw mut qkc).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.shortconv_k_clip_store,
                    [nkv, 1, 1],
                    [128, 1, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut vr = self.scratch.v_raw;
            let mut cw = layer.attn_v_conv;
            let mut dt = self.scratch.v_dyn;
            let mut ch = slot.v_conv_hist;
            let mut vc = slot.v_cache;
            let mut kvd = kv_dim as u32;
            let mut hd = self.cfg.head_dim as u32;
            let mut nkv = self.cfg.n_head_kv as u32;
            let mut nc = self.cfg.shortconv_l_cache as u32;
            let mut hdyn = has_dyn;
            let mut kvs = kv_slot as u32;
            let mut e = eps;
            let mut p: [*mut c_void; 12] = [
                (&raw mut vr).cast(),
                (&raw mut cw).cast(),
                (&raw mut dt).cast(),
                (&raw mut ch).cast(),
                (&raw mut vc).cast(),
                (&raw mut kvd).cast(),
                (&raw mut hd).cast(),
                (&raw mut nkv).cast(),
                (&raw mut nc).cast(),
                (&raw mut hdyn).cast(),
                (&raw mut kvs).cast(),
                (&raw mut e).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.shortconv_v_norm_store,
                    [nkv, 1, 1],
                    [128, 1, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut qb = self.scratch.q_buf;
            let mut qcw = layer.attn_q_clip;
            let mut rb = self.scratch.r_buf;
            let mut rcw = layer.attn_rel_clip;
            let mut nh = self.cfg.n_head as u32;
            let mut hd = self.cfg.head_dim as u32;
            let mut dr = self.cfg.d_rel as u32;
            let mut qkc = self.cfg.qk_clip;
            let mut rlc = self.cfg.rel_clip;
            let mut t_eff = if layer.is_swa { 1.0_f32 } else { tau };
            let mut p: [*mut c_void; 10] = [
                (&raw mut qb).cast(),
                (&raw mut qcw).cast(),
                (&raw mut rb).cast(),
                (&raw mut rcw).cast(),
                (&raw mut nh).cast(),
                (&raw mut hd).cast(),
                (&raw mut dr).cast(),
                (&raw mut qkc).cast(),
                (&raw mut rlc).cast(),
                (&raw mut t_eff).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.q_r_clip_tau,
                    [nh, 1, 1],
                    [128, 1, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }

        // 8-warp SWA/Global GQA + relative bias + zero sink + sigmoid output gate.
        {
            let mut qb = self.scratch.q_buf;
            let mut rb = self.scratch.r_buf;
            let mut sk = self.scratch.sinks;
            let mut rlb = layer.attn_rel_bias;
            let mut kc = slot.k_cache;
            let mut vc = slot.v_cache;
            let mut pc = slot.pos_cache;
            let mut gl = self.scratch.gate_logits;
            let mut ao = self.scratch.attn_out;
            let mut nh = self.cfg.n_head as u32;
            let mut nkv = self.cfg.n_head_kv as u32;
            let mut hd = self.cfg.head_dim as u32;
            let mut dr = self.cfg.d_rel as u32;
            let mut re = (if layer.is_swa {
                self.cfg.sliding_window
            } else {
                self.cfg.rel_extent
            }) as u32;
            let mut cl = cache_len as u32;
            let mut pos_u = pos as u32;
            let mut wl = if layer.is_swa {
                self.cfg.sliding_window as u32
            } else {
                u32::MAX
            };
            let mut qks = 1.0_f32 / (self.cfg.head_dim as f32).sqrt();
            let mut p: [*mut c_void; 18] = [
                (&raw mut qb).cast(),
                (&raw mut rb).cast(),
                (&raw mut sk).cast(),
                (&raw mut rlb).cast(),
                (&raw mut kc).cast(),
                (&raw mut vc).cast(),
                (&raw mut pc).cast(),
                (&raw mut gl).cast(),
                (&raw mut ao).cast(),
                (&raw mut nh).cast(),
                (&raw mut nkv).cast(),
                (&raw mut hd).cast(),
                (&raw mut dr).cast(),
                (&raw mut re).cast(),
                (&raw mut cl).cast(),
                (&raw mut pos_u).cast(),
                (&raw mut wl).cast(),
                (&raw mut qks).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.gqa_rel_sink_gate,
                    [nh, 1, 1],
                    [256, 1, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }

        // Block attention residual checkpoint + fused W_o post-conv/residual.
        let is_block_start = ip % self.cfg.attn_res_block_size == 0;
        if is_block_start {
            self.enqueue_rmsnorm(
                self.scratch.inp_sa,
                0,
                self.scratch.blocks_norm,
                *n_blocks * n_embd,
                1e-6_f32,
            )?;
            *n_blocks += 1;
        }
        {
            let mut ao = self.scratch.attn_out;
            let mut wo = layer.wo;
            let mut cw = layer.attn_post_conv;
            let mut ch = slot.attn_post_hist;
            let mut res = self.scratch.inp_sa;
            let mut out = self.scratch.ffn_inp;
            let mut in_u = q_dim as u32;
            let mut out_u = n_embd as u32;
            let mut blks = q_dim.div_ceil(32) as u32;
            let mut nc = self.cfg.shortconv_l_cache as u32;
            let mut ar = u32::from(!is_block_start);
            let mut p: [*mut c_void; 11] = [
                (&raw mut ao).cast(),
                (&raw mut wo).cast(),
                (&raw mut cw).cast(),
                (&raw mut ch).cast(),
                (&raw mut res).cast(),
                (&raw mut out).cast(),
                (&raw mut in_u).cast(),
                (&raw mut out_u).cast(),
                (&raw mut blks).cast(),
                (&raw mut nc).cast(),
                (&raw mut ar).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.wo_q8_postconv_res,
                    [out_u.div_ceil(8), 1, 1],
                    [32, 4, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }

        // MoE FFN depth mix (+ optional loop ctrl[3]) + ffn_norm.
        if let Some(ll) = loop_layer {
            self.enqueue_mix_depth(
                self.scratch.blocks_norm,
                *n_blocks,
                self.scratch.ffn_inp,
                layer.ffn_res_query,
                1,
                self.scratch.ffn_in,
            )?;
            self.enqueue_loop_control_batch(self.scratch.ffn_in, 0, 3 * n_embd, ll, 3, 1)?;
            self.enqueue_rmsnorm(
                self.scratch.ffn_in,
                layer.ffn_norm,
                self.scratch.ffn_normed,
                0,
                eps,
            )?;
        } else {
            self.enqueue_mix_depth_rmsnorm(
                self.scratch.blocks_norm,
                *n_blocks,
                self.scratch.ffn_inp,
                layer.ffn_res_query,
                layer.ffn_norm,
                1,
                0,
                eps,
                self.scratch.ffn_normed,
            )?;
        }

        // Router GEMV + Top-K selection.
        self.enqueue_gemv_f16(
            self.scratch.ffn_normed,
            layer.ffn_gate_inp_f16,
            self.scratch.router_logits,
            n_embd,
            self.cfg.n_expert,
        )?;
        {
            let mut rl = self.scratch.router_logits;
            let mut bias = if layer.exp_probs_b != 0 {
                layer.exp_probs_b
            } else {
                self.scratch.dummy_f32
            };
            let mut ids = self.scratch.exp_ids;
            let mut wts = self.scratch.exp_weights;
            let mut ne = self.cfg.n_expert as u32;
            let mut tk = self.cfg.n_expert_used as u32;
            let mut hb = u32::from(layer.exp_probs_b != 0);
            let mut ws = self.cfg.expert_weights_scale;
            let mut p: [*mut c_void; 8] = [
                (&raw mut rl).cast(),
                (&raw mut bias).cast(),
                (&raw mut ids).cast(),
                (&raw mut wts).cast(),
                (&raw mut ne).cast(),
                (&raw mut tk).cast(),
                (&raw mut hb).cast(),
                (&raw mut ws).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.router_select_topk,
                    [1, 1, 1],
                    [128, 1, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }

        // Fused Gate+Up + SITU activation.
        {
            let (gu_fn, gu_blks) = match layer.ffn_gate_up_kind {
                CudaInk2MoeQuantKind::Nvfp4 => {
                    (self.funcs.moe_gate_up_nvfp4, n_embd.div_ceil(64) as u32)
                }
                CudaInk2MoeQuantKind::Q5K => {
                    (self.funcs.moe_gate_up_q5_k, n_embd.div_ceil(256) as u32)
                }
                CudaInk2MoeQuantKind::Q80 => {
                    (self.funcs.moe_gate_up_q8_0, n_embd.div_ceil(32) as u32)
                }
            };
            let mut x = self.scratch.ffn_normed;
            let mut sl = layer.ffn_gate_up;
            let mut sc = layer.ffn_gate_up_scales;
            let mut ids = self.scratch.exp_ids;
            let mut ho = self.scratch.moe_hidden;
            let mut in_u = n_embd as u32;
            let mut nff = self.cfg.n_ff_exp as u32;
            let mut blks = gu_blks;
            let mut tk = self.cfg.n_expert_used as u32;
            let mut sb = self.cfg.situ_beta;
            let mut slb = self.cfg.situ_linear_beta;
            let mut p: [*mut c_void; 11] = [
                (&raw mut x).cast(),
                (&raw mut sl).cast(),
                (&raw mut sc).cast(),
                (&raw mut ids).cast(),
                (&raw mut ho).cast(),
                (&raw mut in_u).cast(),
                (&raw mut nff).cast(),
                (&raw mut blks).cast(),
                (&raw mut tk).cast(),
                (&raw mut sb).cast(),
                (&raw mut slb).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    gu_fn,
                    [nff.div_ceil(2), tk, 1],
                    [32, 2, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }

        // Fused MoE Down + post-FFN short-conv + residual -> scratch.cur.
        {
            let (dn_fn, dn_blks) = match layer.ffn_down_kind {
                CudaInk2MoeQuantKind::Nvfp4 => (
                    self.funcs.moe_down_post_nvfp4,
                    self.cfg.n_ff_exp.div_ceil(64) as u32,
                ),
                CudaInk2MoeQuantKind::Q80 => (
                    self.funcs.moe_down_post_q8_0,
                    self.cfg.n_ff_exp.div_ceil(32) as u32,
                ),
                CudaInk2MoeQuantKind::Q5K => {
                    return Err(CoreError::Unsupported(
                        "Q5_K ffn_down_exps is unsupported on CUDA Inkling2 resident engine",
                    ));
                }
            };
            let mut mh = self.scratch.moe_hidden;
            let mut sl = layer.ffn_down;
            let mut sc = layer.ffn_down_scales;
            let mut ids = self.scratch.exp_ids;
            let mut wts = self.scratch.exp_weights;
            let mut cw = layer.ffn_post_conv;
            let mut ch = slot.ffn_post_hist;
            let mut res = self.scratch.ffn_inp;
            let mut out = self.scratch.cur;
            let mut in_u = self.cfg.n_ff_exp as u32;
            let mut out_u = n_embd as u32;
            let mut blks = dn_blks;
            let mut tk = self.cfg.n_expert_used as u32;
            let mut nc = self.cfg.shortconv_l_cache as u32;
            let mut p: [*mut c_void; 14] = [
                (&raw mut mh).cast(),
                (&raw mut sl).cast(),
                (&raw mut sc).cast(),
                (&raw mut ids).cast(),
                (&raw mut wts).cast(),
                (&raw mut cw).cast(),
                (&raw mut ch).cast(),
                (&raw mut res).cast(),
                (&raw mut out).cast(),
                (&raw mut in_u).cast(),
                (&raw mut out_u).cast(),
                (&raw mut blks).cast(),
                (&raw mut tk).cast(),
                (&raw mut nc).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    dn_fn,
                    [out_u.div_ceil(2), 1, 1],
                    [32, 2, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }
        Ok(())
    }
}
