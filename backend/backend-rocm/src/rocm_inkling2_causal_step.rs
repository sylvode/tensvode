//! Full GPU-resident and double-buffered GPU-streamed causal execution methods for
//! [`RocmInkling2CausalResident`] (`step_token_loop1_device`, `prefill_loop1_sequence_device`,
//! `step_token_full_causal_device`, and [`ExecutionContractAudit`] provenance construction).

#![allow(unsafe_code)]

use core::ffi::c_void;
use tensvode_backend_device::{
    BackendKind, DeviceExecutionMode, ExecutionContractAudit, HardwareGateStatus,
    RequestedExecutionConfig, StageDeviceProvenance,
};
use tensvode_core_error::{CoreError, CoreResult};

#[cfg(unix)]
use crate::hip_memory::HipDeviceBuffer;
#[cfg(unix)]
use crate::hip_module::HipKernelLaunchConfig;
use crate::rocm_inkling2_kernels::RocmInkling2CausalStepResult;
#[cfg(unix)]
use crate::rocm_inkling2_kv::RocmInkling2DeviceKvState;
#[cfg(unix)]
use crate::rocm_inkling2_resident::RocmInkling2CausalResident;

#[cfg(unix)]
impl RocmInkling2CausalResident {
    pub(crate) fn enqueue_embed_token(&self, token_id: u32) -> CoreResult<()> {
        let g = self.globals.as_ref().ok_or(CoreError::Config(
            "RocmInkling2CausalResident was constructed without global backbone weights",
        ))?;
        let mut p_emb = g.d_embed_bf16.device_ptr_u64()?;
        let mut p_norm = g.d_embed_norm.device_ptr_u64()?;
        let mut p_out = self.d_cur.device_ptr_u64();
        let mut tid = token_id;
        let mut v_rows = self.spec.vocab_size as u32;
        let mut h_u = self.spec.hidden_size as u32;
        let mut eps = self.spec.rms_norm_eps;
        let mut params: [*mut c_void; 7] = [
            (&raw mut p_emb).cast(),
            (&raw mut p_norm).cast(),
            (&raw mut p_out).cast(),
            (&raw mut tid).cast(),
            (&raw mut v_rows).cast(),
            (&raw mut h_u).cast(),
            (&raw mut eps).cast(),
        ];
        let cfg = HipKernelLaunchConfig::new_1d(1, 256, 0)?;
        // SAFETY: `params` matches `tv_ink2_embed_rmsnorm_f32`.
        unsafe {
            self.module.launch_on_stream(
                "tv_ink2_embed_rmsnorm_f32",
                cfg,
                &self.compute_stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn run_single_layer_on_device(
        &mut self,
        ip: usize,
        slot_idx: usize,
        pos: usize,
        tau: f32,
        n_blocks: &mut usize,
        loop_core_idx: Option<usize>,
        kv_state: &mut RocmInkling2DeviceKvState,
    ) -> CoreResult<()> {
        let (base, offs) = self.acquire_layer_base_ptr(ip)?;
        let h = self.spec.hidden_size;
        let q_dim = self.spec.q_dim();
        let kv_dim = self.spec.kv_dim();
        let n_head = self.spec.num_attention_heads;
        let n_head_kv = self.spec.num_key_value_heads;
        let hd = self.spec.head_dim;
        let d_rel = self.spec.relative_length.max(1);
        let n_conv = self.spec.sconv_kernel_size.max(1);
        let n_exp = self.spec.n_routed_experts;
        let top_k = self.spec.num_experts_per_tok.min(n_exp).max(1);
        let eps = self.spec.rms_norm_eps;

        // Save `inp_sa = d_cur`.
        self.enqueue_copy_or_add(
            self.d_cur.device_ptr_u64(),
            0,
            self.d_inp_sa.device_ptr_u64(),
            h,
            false,
        )?;

        // 1. AttnRes depth mix for Q, K, V inputs.
        if let Some(rq_off) = offs.attn_res_q {
            self.enqueue_mix_depth(
                self.d_blocks_norm.device_ptr_u64(),
                self.d_inp_sa.device_ptr_u64(),
                base + rq_off as u64,
                self.d_mix_out.device_ptr_u64(),
                *n_blocks,
                offs.attn_res_queries,
                h,
            )?;
            let mix_base = self.d_mix_out.device_ptr_u64();
            let (q_src, k_src, v_src) = if offs.attn_res_queries >= 3 {
                (
                    mix_base,
                    mix_base + (h * 4) as u64,
                    mix_base + (2 * h * 4) as u64,
                )
            } else {
                (mix_base, mix_base, mix_base)
            };
            self.enqueue_copy_or_add(q_src, 0, self.d_q_inp.device_ptr_u64(), h, false)?;
            self.enqueue_copy_or_add(k_src, 0, self.d_k_inp.device_ptr_u64(), h, false)?;
            self.enqueue_copy_or_add(v_src, 0, self.d_v_inp.device_ptr_u64(), h, false)?;
        } else {
            let sa = self.d_inp_sa.device_ptr_u64();
            self.enqueue_copy_or_add(sa, 0, self.d_q_inp.device_ptr_u64(), h, false)?;
            self.enqueue_copy_or_add(sa, 0, self.d_k_inp.device_ptr_u64(), h, false)?;
            self.enqueue_copy_or_add(sa, 0, self.d_v_inp.device_ptr_u64(), h, false)?;
        }

        // 2. Optional VarLoop controller on Q/K/V inputs (`d_msgs_4h` already computed for layer).
        if let Some(core_idx) = loop_core_idx {
            let msg_base = self.d_msgs_4h.device_ptr_u64();
            self.enqueue_loop_control_slot(
                core_idx,
                0,
                self.d_q_inp.device_ptr_u64(),
                msg_base,
                self.d_q_inp.device_ptr_u64(),
            )?;
            self.enqueue_loop_control_slot(
                core_idx,
                1,
                self.d_k_inp.device_ptr_u64(),
                msg_base + (h * 4) as u64,
                self.d_k_inp.device_ptr_u64(),
            )?;
            self.enqueue_loop_control_slot(
                core_idx,
                2,
                self.d_v_inp.device_ptr_u64(),
                msg_base + (2 * h * 4) as u64,
                self.d_v_inp.device_ptr_u64(),
            )?;
        }

        // 3. Attention input RMSNorm.
        self.enqueue_rmsnorm(
            self.d_q_inp.device_ptr_u64(),
            base + offs.q_norm as u64,
            self.d_q_norm.device_ptr_u64(),
            h,
            eps,
        )?;
        self.enqueue_rmsnorm(
            self.d_k_inp.device_ptr_u64(),
            base + offs.k_norm as u64,
            self.d_k_norm.device_ptr_u64(),
            h,
            eps,
        )?;
        self.enqueue_rmsnorm(
            self.d_v_inp.device_ptr_u64(),
            base + offs.v_norm as u64,
            self.d_v_norm.device_ptr_u64(),
            h,
            eps,
        )?;

        // 4. Q, K, V, Sink, Rel, Gate projections + causal short convolutions on K & V.
        self.enqueue_gemv_bf16(
            base + offs.wq as u64,
            self.d_q_norm.device_ptr_u64(),
            self.d_q.device_ptr_u64(),
            q_dim,
            h,
        )?;
        self.enqueue_gemv_bf16(
            base + offs.wk as u64,
            self.d_k_norm.device_ptr_u64(),
            self.d_k.device_ptr_u64(),
            kv_dim,
            h,
        )?;
        self.enqueue_gemv_bf16(
            base + offs.wv as u64,
            self.d_v_norm.device_ptr_u64(),
            self.d_v.device_ptr_u64(),
            kv_dim,
            h,
        )?;
        self.enqueue_gemv_bf16(
            base + offs.sink as u64,
            self.d_q_norm.device_ptr_u64(),
            self.d_sink.device_ptr_u64(),
            n_head,
            h,
        )?;
        if let Some(rel_off) = offs.rel_proj {
            self.enqueue_gemv_bf16(
                base + rel_off as u64,
                self.d_q_norm.device_ptr_u64(),
                self.d_rel.device_ptr_u64(),
                n_head * d_rel,
                h,
            )?;
        }
        if let Some(gate_off) = offs.gate {
            self.enqueue_gemv_bf16(
                base + gate_off as u64,
                self.d_q_norm.device_ptr_u64(),
                self.d_gate.device_ptr_u64(),
                q_dim,
                h,
            )?;
        }
        let k_dyn_ptr = match offs.k_conv_proj {
            Some(off) => {
                self.enqueue_gemv_bf16(
                    base + off as u64,
                    self.d_k_norm.device_ptr_u64(),
                    self.d_k_dyn.device_ptr_u64(),
                    n_head_kv * n_conv,
                    h,
                )?;
                Some(self.d_k_dyn.device_ptr_u64())
            }
            None => None,
        };
        let v_dyn_ptr = match offs.v_conv_proj {
            Some(off) => {
                self.enqueue_gemv_bf16(
                    base + off as u64,
                    self.d_v_norm.device_ptr_u64(),
                    self.d_v_dyn.device_ptr_u64(),
                    n_head_kv * n_conv,
                    h,
                )?;
                Some(self.d_v_dyn.device_ptr_u64())
            }
            None => None,
        };

        let (write_slot, cache_len) = kv_state.prepare_slot_write(slot_idx)?;
        let (
            k_hist_ptr,
            v_hist_ptr,
            attn_post_hist_ptr,
            ffn_post_hist_ptr,
            k_cache_ptr,
            v_cache_ptr,
            pos_cache_ptr,
        ) = {
            let slot = &kv_state.slots[slot_idx];
            (
                slot.d_k_conv_hist
                    .as_ref()
                    .map_or(0, HipDeviceBuffer::device_ptr_u64),
                slot.d_v_conv_hist
                    .as_ref()
                    .map_or(0, HipDeviceBuffer::device_ptr_u64),
                slot.d_attn_post_hist
                    .as_ref()
                    .map_or(0, HipDeviceBuffer::device_ptr_u64),
                slot.d_ffn_post_hist
                    .as_ref()
                    .map_or(0, HipDeviceBuffer::device_ptr_u64),
                slot.d_k_cache.device_ptr_u64(),
                slot.d_v_cache.device_ptr_u64(),
                slot.d_pos_cache.device_ptr_u64(),
            )
        };

        self.enqueue_short_conv(
            self.d_k.device_ptr_u64(),
            base + offs.k_conv as u64,
            k_dyn_ptr,
            k_hist_ptr,
            self.d_k_conv_out.device_ptr_u64(),
            kv_dim,
            n_conv,
            hd,
        )?;
        self.enqueue_short_conv(
            self.d_v.device_ptr_u64(),
            base + offs.v_conv as u64,
            v_dyn_ptr,
            v_hist_ptr,
            self.d_v_conv_out.device_ptr_u64(),
            kv_dim,
            n_conv,
            hd,
        )?;

        // 5. Q/K/Rel L2 clipping + V no-gamma RMSNorm + global tau log-scale.
        {
            let mut pq = self.d_q.device_ptr_u64();
            let mut pk = self.d_k_conv_out.device_ptr_u64();
            let mut pv = self.d_v_conv_out.device_ptr_u64();
            let mut pr = if offs.rel_proj.is_some() {
                self.d_rel.device_ptr_u64()
            } else {
                0
            };
            let mut pq_sc = base + offs.q_clip as u64;
            let mut pr_sc = base + offs.rel_clip as u64;
            let (mut nh, mut nkv, mut hdu, mut dr) =
                (n_head as u32, n_head_kv as u32, hd as u32, d_rel as u32);
            let mut has_r = u32::from(offs.rel_proj.is_some());
            let mut swa_u = u32::from(offs.is_swa);
            let (mut qkc, mut rc, mut tf, mut ep) =
                (self.spec.qk_clip, self.spec.relative_clip, tau, eps);
            let mut p_clip: [*mut c_void; 16] = [
                (&raw mut pq).cast(),
                (&raw mut pk).cast(),
                (&raw mut pv).cast(),
                (&raw mut pr).cast(),
                (&raw mut pq_sc).cast(),
                (&raw mut pr_sc).cast(),
                (&raw mut nh).cast(),
                (&raw mut nkv).cast(),
                (&raw mut hdu).cast(),
                (&raw mut dr).cast(),
                (&raw mut has_r).cast(),
                (&raw mut swa_u).cast(),
                (&raw mut qkc).cast(),
                (&raw mut rc).cast(),
                (&raw mut tf).cast(),
                (&raw mut ep).cast(),
            ];
            let cfg_clip = HipKernelLaunchConfig::new_1d(nh + nkv, 256, 0)?;
            // SAFETY: `p_clip` matches `tv_ink2_qk_clip_vnorm_f32`.
            unsafe {
                self.module.launch_on_stream(
                    "tv_ink2_qk_clip_vnorm_f32",
                    cfg_clip,
                    &self.compute_stream,
                    &mut p_clip,
                )?;
            }
        }

        // 6. Append KV + Causal GQA with virtual zero-logit sink + relative bias + sigmoid gate.
        {
            let mut pk_v = self.d_k_conv_out.device_ptr_u64();
            let mut pv_v = self.d_v_conv_out.device_ptr_u64();
            let (mut pk_c, mut pv_c, mut pp_c) = (k_cache_ptr, v_cache_ptr, pos_cache_ptr);
            let (mut ws_u, mut pos_u, mut kvd_u) = (write_slot as u32, pos as u32, kv_dim as u32);
            let mut p_app: [*mut c_void; 8] = [
                (&raw mut pk_v).cast(),
                (&raw mut pv_v).cast(),
                (&raw mut pk_c).cast(),
                (&raw mut pv_c).cast(),
                (&raw mut pp_c).cast(),
                (&raw mut ws_u).cast(),
                (&raw mut pos_u).cast(),
                (&raw mut kvd_u).cast(),
            ];
            let cfg_app = HipKernelLaunchConfig::new_1d(kvd_u.div_ceil(256), 256, 0)?;
            // SAFETY: `p_app` matches `tv_ink2_append_kv_f32`.
            unsafe {
                self.module.launch_on_stream(
                    "tv_ink2_append_kv_f32",
                    cfg_app,
                    &self.compute_stream,
                    &mut p_app,
                )?;
            }

            let mut pq = self.d_q.device_ptr_u64();
            let mut ps = self.d_sink.device_ptr_u64();
            let mut prq = if offs.rel_proj.is_some() {
                self.d_rel.device_ptr_u64()
            } else {
                0
            };
            let mut prb = base + offs.rel_bias as u64;
            let mut pg = if offs.gate.is_some() {
                self.d_gate.device_ptr_u64()
            } else {
                0
            };
            let mut po = self.d_attn_out.device_ptr_u64();
            let (mut cl_u, mut cp_u, mut nh_u, mut nkv_u, mut hd_u, mut dr_u, mut re_u) = (
                cache_len as u32,
                pos as u32,
                n_head as u32,
                n_head_kv as u32,
                hd as u32,
                d_rel as u32,
                offs.rel_extent as u32,
            );
            let mut has_r = u32::from(offs.rel_proj.is_some());
            let mut has_g = u32::from(offs.gate.is_some());
            let mut qks = 1.0_f32 / (hd as f32).sqrt();
            let mut p_gqa: [*mut c_void; 19] = [
                (&raw mut pq).cast(),
                (&raw mut pk_c).cast(),
                (&raw mut pv_c).cast(),
                (&raw mut pp_c).cast(),
                (&raw mut ps).cast(),
                (&raw mut prq).cast(),
                (&raw mut prb).cast(),
                (&raw mut pg).cast(),
                (&raw mut po).cast(),
                (&raw mut cl_u).cast(),
                (&raw mut cp_u).cast(),
                (&raw mut nh_u).cast(),
                (&raw mut nkv_u).cast(),
                (&raw mut hd_u).cast(),
                (&raw mut dr_u).cast(),
                (&raw mut re_u).cast(),
                (&raw mut has_r).cast(),
                (&raw mut has_g).cast(),
                (&raw mut qks).cast(),
            ];
            let cfg_gqa = HipKernelLaunchConfig::new_1d(nh_u, 256, 0)?;
            // SAFETY: `p_gqa` matches `tv_ink2_causal_gqa_f32`.
            unsafe {
                self.module.launch_on_stream(
                    "tv_ink2_causal_gqa_f32",
                    cfg_gqa,
                    &self.compute_stream,
                    &mut p_gqa,
                )?;
            }
        }

        // 7. W_o + post-attention causal short convolution + block AttnRes boundary.
        self.enqueue_gemv_bf16(
            base + offs.wo as u64,
            self.d_attn_out.device_ptr_u64(),
            self.d_wo_out.device_ptr_u64(),
            h,
            q_dim,
        )?;
        self.enqueue_short_conv(
            self.d_wo_out.device_ptr_u64(),
            base + offs.attn_post_conv as u64,
            None,
            attn_post_hist_ptr,
            self.d_cur_after_attn.device_ptr_u64(),
            h,
            n_conv,
            0,
        )?;

        let push_block = ip.is_multiple_of(self.attn_res_block_size);
        {
            let mut p_sa = self.d_inp_sa.device_ptr_u64();
            let mut p_ca = self.d_cur_after_attn.device_ptr_u64();
            let mut p_bn = self.d_blocks_norm.device_ptr_u64();
            let mut slot_u = *n_blocks as u32;
            let mut push_u = u32::from(push_block);
            let mut hu = h as u32;
            let mut p_res: [*mut c_void; 6] = [
                (&raw mut p_sa).cast(),
                (&raw mut p_ca).cast(),
                (&raw mut p_bn).cast(),
                (&raw mut slot_u).cast(),
                (&raw mut push_u).cast(),
                (&raw mut hu).cast(),
            ];
            let cfg_res = HipKernelLaunchConfig::new_1d(1, 256, 0)?;
            // SAFETY: `p_res` matches `tv_ink2_block_res_boundary_f32`.
            unsafe {
                self.module.launch_on_stream(
                    "tv_ink2_block_res_boundary_f32",
                    cfg_res,
                    &self.compute_stream,
                    &mut p_res,
                )?;
            }
            if push_block {
                *n_blocks += 1;
            }
        }

        // 8. FFN AttnRes depth mix + optional VarLoop slot 3 + mlp_norm + router + SITU MoE + ffn_post_conv.
        self.enqueue_mix_depth(
            self.d_blocks_norm.device_ptr_u64(),
            self.d_cur_after_attn.device_ptr_u64(),
            base + offs.ffn_res_q as u64,
            self.d_ffn_in.device_ptr_u64(),
            *n_blocks,
            1,
            h,
        )?;
        if let Some(core_idx) = loop_core_idx {
            let msg3 = self.d_msgs_4h.device_ptr_u64() + (3 * h * 4) as u64;
            self.enqueue_loop_control_slot(
                core_idx,
                3,
                self.d_ffn_in.device_ptr_u64(),
                msg3,
                self.d_ffn_in.device_ptr_u64(),
            )?;
        }
        self.enqueue_rmsnorm(
            self.d_ffn_in.device_ptr_u64(),
            base + offs.mlp_norm as u64,
            self.d_ffn_norm.device_ptr_u64(),
            h,
            eps,
        )?;
        self.enqueue_gemv_bf16(
            base + offs.router_w as u64,
            self.d_ffn_norm.device_ptr_u64(),
            self.d_router_logits.device_ptr_u64(),
            n_exp,
            h,
        )?;

        {
            let mut prl = self.d_router_logits.device_ptr_u64();
            let mut prb = base + offs.router_b as u64;
            let mut pids = self.d_exp_ids.device_ptr_u64();
            let mut pwts = self.d_exp_weights.device_ptr_u64();
            let (mut ne_u, mut tk_u, mut rs_f, mut sm_u) = (
                n_exp as u32,
                top_k as u32,
                self.spec.route_scale,
                u32::from(self.router_use_softmax),
            );
            let mut p_rt: [*mut c_void; 8] = [
                (&raw mut prl).cast(),
                (&raw mut prb).cast(),
                (&raw mut pids).cast(),
                (&raw mut pwts).cast(),
                (&raw mut ne_u).cast(),
                (&raw mut tk_u).cast(),
                (&raw mut rs_f).cast(),
                (&raw mut sm_u).cast(),
            ];
            let cfg_rt = HipKernelLaunchConfig::new_1d(1, 1, 0)?;
            // SAFETY: `p_rt` matches `tv_ink2_router_topk_sigmoid_f32`.
            unsafe {
                self.module.launch_on_stream(
                    "tv_ink2_router_topk_sigmoid_f32",
                    cfg_rt,
                    &self.compute_stream,
                    &mut p_rt,
                )?;
            }
        }

        self.enqueue_moe_situ_from_base(
            base,
            &offs,
            self.d_ffn_norm.device_ptr_u64(),
            self.d_exp_ids.device_ptr_u64(),
            self.d_exp_weights.device_ptr_u64(),
            self.d_moe_out.device_ptr_u64(),
            top_k,
            self.spec.situ_beta,
            self.spec.situ_linear_beta,
        )?;
        self.enqueue_short_conv(
            self.d_moe_out.device_ptr_u64(),
            base + offs.ffn_post_conv as u64,
            None,
            ffn_post_hist_ptr,
            self.d_ffn_out.device_ptr_u64(),
            h,
            n_conv,
            0,
        )?;
        self.enqueue_copy_or_add(
            self.d_ffn_out.device_ptr_u64(),
            self.d_cur_after_attn.device_ptr_u64(),
            self.d_cur.device_ptr_u64(),
            h,
            true,
        )
    }

    pub(crate) fn compute_tau(&self, pos: usize) -> f32 {
        1.0_f32
            + self.spec.log_scale_alpha
                * (((pos + 1) as f32) / (self.spec.log_scale_floor.max(1) as f32))
                    .max(1.0_f32)
                    .ln()
    }

    /// Executes ONLY causal prelude (`0..loop_start`) + first core pass (`loop_start..loop_end`)
    /// for `token_id` on GPU (`lm_head_calls == 0`), advancing `kv_state.pos` by 1 and returning
    /// `loop1_hidden[hidden_size]`.
    pub fn step_token_loop1_device(
        &mut self,
        kv_state: &mut RocmInkling2DeviceKvState,
        token_id: u32,
    ) -> CoreResult<Vec<f32>> {
        if kv_state.pos() >= kv_state.context_limit() {
            return Err(CoreError::InputLengthExceeded {
                actual_tokens: kv_state.pos() + 1,
                max_window: kv_state.context_limit(),
            });
        }
        let pos = kv_state.pos();
        let tau = self.compute_tau(pos);
        let end = self.spec.loop_end.min(self.spec.num_hidden_layers);
        let mut n_blocks = 0_usize;

        self.enqueue_embed_token(token_id)?;
        for ip in 0..end {
            self.run_single_layer_on_device(ip, ip, pos, tau, &mut n_blocks, None, kv_state)?;
        }
        self.sync_compute_with_event("ink2.step_token_loop1_device")?;
        kv_state.advance_pos();
        self.d_cur.read_f32_vec(self.spec.hidden_size)
    }

    /// Executes causal Loop-1 across an entire sequence `token_ids` on GPU, returning `[T, hidden_size]`
    /// Loop-1 hidden vectors (zero Pass 2/3/Postlude/LM-head calls).
    pub fn prefill_loop1_sequence_device(
        &mut self,
        kv_state: &mut RocmInkling2DeviceKvState,
        token_ids: &[u32],
    ) -> CoreResult<Vec<f32>> {
        if token_ids.is_empty() {
            return Err(CoreError::InvalidLayout(
                "prefill_loop1_sequence_device requires non-empty token_ids",
            ));
        }
        if kv_state.pos().saturating_add(token_ids.len()) > kv_state.context_limit() {
            return Err(CoreError::InputLengthExceeded {
                actual_tokens: kv_state.pos().saturating_add(token_ids.len()),
                max_window: kv_state.context_limit(),
            });
        }
        let mut all_hidden = Vec::with_capacity(token_ids.len() * self.spec.hidden_size);
        for &tok in token_ids {
            let h_vec = self.step_token_loop1_device(kv_state, tok)?;
            all_hidden.extend_from_slice(&h_vec);
        }
        Ok(all_hidden)
    }

    /// Executes a complete multi-pass causal token step on GPU (`prelude -> num_passes core` with
    /// optional in-loop writeback delta at `(wb_layer, wb_pass_1based)` `-> postlude -> output
    /// AttnRes -> final RMSNorm -> BF16 LM-head -> softcapping + unpadded_vocab_size -inf mask`).
    #[allow(clippy::too_many_lines)]
    pub fn step_token_full_causal_device(
        &mut self,
        kv_state: &mut RocmInkling2DeviceKvState,
        token_id: u32,
        writeback: Option<(usize, usize, &[f32])>,
        compute_logits: bool,
    ) -> CoreResult<RocmInkling2CausalStepResult> {
        if kv_state.pos() >= kv_state.context_limit() {
            return Err(CoreError::InputLengthExceeded {
                actual_tokens: kv_state.pos() + 1,
                max_window: kv_state.context_limit(),
            });
        }
        let h = self.spec.hidden_size;
        if let Some((_, _, delta)) = writeback
            && delta.len() != h
        {
            return Err(CoreError::InvalidLayout(
                "writeback delta slice length must equal hidden_size",
            ));
        }

        let pos = kv_state.pos();
        let tau = self.compute_tau(pos);
        let n_phys = self.spec.num_hidden_layers;
        let start = self.spec.loop_start.min(n_phys);
        let end = self.spec.loop_end.min(n_phys);
        let core_len = end.saturating_sub(start);
        let passes = self.spec.num_passes.max(1);
        let mut n_blocks = 0_usize;

        self.enqueue_embed_token(token_id)?;

        // 1. Prelude (`0..loop_start`)
        for ip in 0..start {
            self.run_single_layer_on_device(ip, ip, pos, tau, &mut n_blocks, None, kv_state)?;
        }
        let prelude_blocks_len = n_blocks;
        self.enqueue_copy_or_add(
            self.d_cur.device_ptr_u64(),
            0,
            self.d_prelude_cur.device_ptr_u64(),
            h,
            false,
        )?;
        if prelude_blocks_len > 0 {
            self.enqueue_copy_or_add(
                self.d_blocks_norm.device_ptr_u64(),
                0,
                self.d_prelude_blocks.device_ptr_u64(),
                prelude_blocks_len * h,
                false,
            )?;
        }

        // 2. Looped core (`0..num_passes`)
        let mut loop1_hidden = Vec::new();
        let mut writeback_applied = false;
        if let Some((_, _, delta)) = writeback {
            self.d_wb_delta.copy_f32_from_host(delta)?;
        }

        for pass_0based in 0..passes {
            let pass_1based = pass_0based + 1;
            let mut bank_blocks_len = 0_usize;
            if pass_0based > 0 {
                let split_at = (prelude_blocks_len + 1).min(n_blocks);
                bank_blocks_len = n_blocks.saturating_sub(split_at);
                if bank_blocks_len > 0 {
                    self.enqueue_copy_or_add(
                        self.d_blocks_norm.device_ptr_u64() + (split_at * h * 4) as u64,
                        0,
                        self.d_bank_norm.device_ptr_u64(),
                        bank_blocks_len * h,
                        false,
                    )?;
                }
                self.enqueue_copy_or_add(
                    self.d_cur.device_ptr_u64(),
                    0,
                    self.d_bank_out.device_ptr_u64(),
                    h,
                    false,
                )?;
                self.enqueue_copy_or_add(
                    self.d_prelude_cur.device_ptr_u64(),
                    0,
                    self.d_cur.device_ptr_u64(),
                    h,
                    false,
                )?;
                if prelude_blocks_len > 0 {
                    self.enqueue_copy_or_add(
                        self.d_prelude_blocks.device_ptr_u64(),
                        0,
                        self.d_blocks_norm.device_ptr_u64(),
                        prelude_blocks_len * h,
                        false,
                    )?;
                }
                n_blocks = prelude_blocks_len;
            }

            for ip in start..end {
                let slot = if pass_0based == 0 {
                    ip
                } else {
                    n_phys + (pass_0based - 1) * core_len + (ip - start)
                };
                let core_idx = ip - start;
                let loop_opt = if pass_0based > 0 && core_idx < self.loop_layers.len() {
                    let msg_q_ptr = self.loop_layers[core_idx].d_msg_query.device_ptr_u64()?;
                    self.enqueue_mix_depth(
                        self.d_bank_norm.device_ptr_u64(),
                        self.d_bank_out.device_ptr_u64(),
                        msg_q_ptr,
                        self.d_msgs_4h.device_ptr_u64(),
                        bank_blocks_len,
                        4,
                        h,
                    )?;
                    Some(core_idx)
                } else {
                    None
                };

                self.run_single_layer_on_device(
                    ip,
                    slot,
                    pos,
                    tau,
                    &mut n_blocks,
                    loop_opt,
                    kv_state,
                )?;

                if let Some((wb_layer, wb_pass, _)) = writeback
                    && ip == wb_layer
                    && pass_1based == wb_pass
                {
                    self.enqueue_copy_or_add(
                        self.d_cur.device_ptr_u64(),
                        self.d_wb_delta.device_ptr_u64(),
                        self.d_cur.device_ptr_u64(),
                        h,
                        true,
                    )?;
                    writeback_applied = true;
                }
            }

            if pass_0based == 0 {
                self.sync_compute_with_event("ink2.pass1_loop1_readout")?;
                loop1_hidden = self.d_cur.read_f32_vec(h)?;
            }
        }

        // 3. Postlude (`loop_end..num_hidden_layers`)
        for ip in end..n_phys {
            self.run_single_layer_on_device(ip, ip, pos, tau, &mut n_blocks, None, kv_state)?;
        }

        if !compute_logits {
            self.sync_compute_with_event("ink2.step_token_no_logits")?;
            kv_state.advance_pos();
            return Ok(RocmInkling2CausalStepResult {
                loop1_hidden,
                final_hidden: Vec::new(),
                logits: Vec::new(),
                writeback_applied,
            });
        }

        // 4. Output AttnRes depth mix + final RMSNorm + BF16 LM-head + softcapping + unpadded mask.
        let (out_res_ptr, final_norm_ptr) = {
            let g = self.globals.as_ref().ok_or(CoreError::Config(
                "RocmInkling2CausalResident lacks global output_res_query / final_norm weights",
            ))?;
            (
                g.d_output_res_query.device_ptr_u64()?,
                g.d_final_norm.device_ptr_u64()?,
            )
        };
        self.enqueue_mix_depth(
            self.d_blocks_norm.device_ptr_u64(),
            self.d_cur.device_ptr_u64(),
            out_res_ptr,
            self.d_mix_out.device_ptr_u64(),
            n_blocks,
            1,
            h,
        )?;
        self.enqueue_rmsnorm(
            self.d_mix_out.device_ptr_u64(),
            final_norm_ptr,
            self.d_final_hidden.device_ptr_u64(),
            h,
            self.spec.rms_norm_eps,
        )?;
        self.enqueue_gemv_bf16(
            self.d_lm_head_bf16.device_ptr_u64()?,
            self.d_final_hidden.device_ptr_u64(),
            self.d_logits.device_ptr_u64(),
            self.spec.vocab_size,
            h,
        )?;
        {
            let mut pl = self.d_logits.device_ptr_u64();
            let mut vs = self.spec.vocab_size as u32;
            let mut uvs = self.spec.effective_unpadded_vocab() as u32;
            let mut sc = self.spec.final_logit_softcapping;
            let mut p_ep: [*mut c_void; 4] = [
                (&raw mut pl).cast(),
                (&raw mut vs).cast(),
                (&raw mut uvs).cast(),
                (&raw mut sc).cast(),
            ];
            let cfg_ep = HipKernelLaunchConfig::new_1d(vs.div_ceil(256), 256, 0)?;
            // SAFETY: `p_ep` matches `tv_ink2_logits_epilogue_f32`.
            unsafe {
                self.module.launch_on_stream(
                    "tv_ink2_logits_epilogue_f32",
                    cfg_ep,
                    &self.compute_stream,
                    &mut p_ep,
                )?;
            }
        }
        self.sync_compute_with_event("ink2.step_token_full_causal_device")?;
        kv_state.advance_pos();

        Ok(RocmInkling2CausalStepResult {
            loop1_hidden,
            final_hidden: self.d_final_hidden.read_f32_vec(h)?,
            logits: self.d_logits.read_f32_vec(self.spec.vocab_size)?,
            writeback_applied,
        })
    }

    /// Emits a truthful [`ExecutionContractAudit`] reflecting actual per-stage device placement,
    /// event completions, and streamed H2D DMA telemetry.
    #[must_use]
    pub fn build_execution_audit(
        &self,
        requested: RequestedExecutionConfig,
        windows_total: usize,
        decision_head_on_cpu: bool,
    ) -> ExecutionContractAudit {
        let mode = self.execution_mode;
        let ord = self.ordinal;
        let gate_status = if self.backend.is_simulated() {
            HardwareGateStatus::Simulated
        } else if self.backend.verified_hardware_token().is_ok() {
            HardwareGateStatus::Pass
        } else {
            HardwareGateStatus::Blocked
        };

        let kv_backend = if mode == DeviceExecutionMode::Hybrid {
            BackendKind::Cpu
        } else {
            BackendKind::Rocm
        };
        let mut stages = vec![
            StageDeviceProvenance {
                stage_name: "backbone",
                actual_backend: BackendKind::Rocm,
                device_ordinal: ord,
                execution_mode: mode,
            },
            StageDeviceProvenance {
                stage_name: "kv_cache",
                actual_backend: kv_backend,
                device_ordinal: ord,
                execution_mode: mode,
            },
            StageDeviceProvenance {
                stage_name: "moe_experts",
                actual_backend: BackendKind::Rocm,
                device_ordinal: ord,
                execution_mode: mode,
            },
            StageDeviceProvenance {
                stage_name: "lm_head",
                actual_backend: BackendKind::Rocm,
                device_ordinal: ord,
                execution_mode: mode,
            },
        ];
        if decision_head_on_cpu {
            stages.push(StageDeviceProvenance {
                stage_name: "decision_head",
                actual_backend: BackendKind::Cpu,
                device_ordinal: ord,
                execution_mode: DeviceExecutionMode::Hybrid,
            });
        }

        ExecutionContractAudit {
            requested,
            readiness_stage: self.backend.readiness_stage(),
            gate_status,
            is_simulated: self.backend.is_simulated(),
            actual_primary_backend: BackendKind::Rocm,
            actual_device_ordinal: ord,
            actual_execution_mode: mode,
            stages,
            windows_total,
            windows_on_accelerator: windows_total,
            windows_on_cpu: 0,
            queue_event_completions: self.local_queue_events,
            streamed_h2d_bytes: self.streamed_h2d_bytes,
            dma_event_completions: self.dma_event_completions,
            fallback_occurred: false,
            error_summary: None,
        }
    }
}
