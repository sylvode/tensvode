//! Apple Silicon resident Metal GPU adapter + unified zero-copy [`Ds41WeightBuf`] storage +
//! pipelined 1-sync-per-layer [`Ds41DecodePipe`] & batched `M = 1..8` Metal 4 NAX
//! [`Ds41VerifyPipe`] adapters for [`crate::ds41_real_weights`] and [`crate::ds41_real_forward`].

/// Maximum speculative verification batch size supported by [`Ds41VerifyPipe`].
pub const DS41_VERIFY_MAX_BATCH: usize = 8;

/// Multi-token GPU-deduplicated MoE routing plan for `M = 1..8` tokens in one layer.
#[derive(Clone, Debug)]
pub(crate) struct Ds41DedupRouting {
    pub unique_expert_ids: Vec<usize>,
    pub unique_masks: Vec<u32>,
    pub unique_weights: Vec<[f32; DS41_VERIFY_MAX_BATCH]>,
}

/// Phase 2E Stage 1 readback from a `kv_source`/`index_source` layer executed inside [`Ds41VerifyPipe`].
#[derive(Clone, Debug)]
pub(crate) struct Ds41VerifySourcePrecomp {
    pub xs: Vec<Vec<f32>>,
    pub qrs: Vec<Vec<f32>>,
    pub comp_kvs: Option<Vec<Vec<f32>>>,
    pub comp_gates: Option<Vec<Vec<f32>>>,
    pub idx_w_proj: Option<Vec<Vec<f32>>>,
    pub idx_q: Option<Vec<Vec<f32>>>,
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
mod imp {
    use tensvode_core_error::CoreResult;
    use tensvode_metal_core::{
        Ds41DedupExpertDispatch, Ds41MetalDecodePipe, Ds41MetalVerifyPipe, Ds41PipeLayerAttnArgs,
        Ds41ResidentExpertRef, Ds41ResidentLinearRef, Ds41SharedBuffer, Ds41VerifyLayerAttnArgs,
        Ds41VerifySourcePrecompArgs, gpu_ds41_batch_bidir_attn_wo_ab, gpu_ds41_batch_gemm,
        gpu_ds41_batch_gemm_group, gpu_ds41_batch_moe_dedup, gpu_ds41_batch_sparse_attn_wo_ab,
        gpu_ds41_indexer_score_fp4, gpu_ds41_metal4_nax_active,
        gpu_ds41_recommended_working_set_bytes, gpu_ds41_resident_gemv,
        gpu_ds41_resident_gemv_pair, gpu_ds41_resident_moe_fused, gpu_ds41_resident_qkv_fused,
        gpu_ds41_resident_sparse_attn_wo_ab, gpu_ds41_resident_wo_ab,
    };

    use super::{DS41_VERIFY_MAX_BATCH, Ds41DedupRouting, Ds41VerifySourcePrecomp};
    use crate::ds41_real_weights::{Ds41ExpertWeights, Ds41LayerFixedWeights, Ds41LinearWeight};

    /// Zero-copy UMA `MTLBuffer` (`StorageModeShared`) backing weight tensors on Apple Silicon.
    pub type Ds41WeightBuf = Ds41SharedBuffer;

    /// Pipelined 1-sync-per-layer Metal GPU decode session (`M = 1`).
    pub(crate) struct Ds41DecodePipe(Ds41MetalDecodePipe);

    /// Pipelined batched `M = 1..8` Metal 4 NAX + Expert-Deduplicated verification session.
    pub(crate) struct Ds41VerifyPipe(Ds41MetalVerifyPipe);

    /// Returns an ABA-safe cache identifier for resident GPU weight tables.
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn weight_buf_cache_id(buf: &Ds41WeightBuf) -> u64 {
        buf.as_bytes().as_ptr() as u64
    }

    /// Returns `true` when Apple M5 / Metal 4 NAX Tensor Core kernels are active.
    #[must_use]
    pub fn metal4_nax_active() -> bool {
        gpu_ds41_metal4_nax_active()
    }

    #[must_use]
    pub fn recommended_expert_cache_bytes() -> Option<usize> {
        let ws = gpu_ds41_recommended_working_set_bytes()?;
        let reserve = 28_usize * 1024 * 1024 * 1024;
        if ws > reserve + 32 * 1024 * 1024 * 1024 {
            let budget = (ws - reserve).min(80_usize * 1024 * 1024 * 1024);
            Some(budget)
        } else {
            None
        }
    }

    pub(crate) fn as_resident_ref(w: &Ds41LinearWeight) -> Option<Ds41ResidentLinearRef<'_>> {
        match w {
            Ds41LinearWeight::Fp8Block32 {
                rows,
                cols,
                weights,
                scales,
            } => Some(Ds41ResidentLinearRef::Fp8Block32 {
                weights,
                scales,
                rows: *rows,
                cols: *cols,
            }),
            Ds41LinearWeight::Mxfp4 {
                rows,
                cols,
                i8_packed,
                scales,
            } => Some(Ds41ResidentLinearRef::Mxfp4 {
                packed: i8_packed,
                scales,
                rows: *rows,
                cols: *cols,
            }),
            Ds41LinearWeight::Bf16 { rows, cols, data } => Some(Ds41ResidentLinearRef::Bf16 {
                data,
                rows: *rows,
                cols: *cols,
            }),
            Ds41LinearWeight::Ih4Swar {
                rows,
                cols,
                group_size,
                bits_per_4,
                swar_words,
                scales,
            } => Some(Ds41ResidentLinearRef::Ih4Swar {
                swar_words,
                scales,
                rows: *rows,
                cols: *cols,
                group_size: *group_size,
                bits_per_4: *bits_per_4,
            }),
            Ds41LinearWeight::F32 { .. } | Ds41LinearWeight::QuantMatrix(_) => None,
        }
    }

    impl Ds41DecodePipe {
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn try_begin(
            h4_init: &[f32],
            pre_mix_init: &[f32; 4],
            dim: usize,
            max_q_out: usize,
            max_o_flat: usize,
            max_mid: usize,
            max_inter: usize,
            max_routed_plus_shared: usize,
            max_experts: usize,
            max_comp_idxs: usize,
            max_vocab: usize,
        ) -> Option<CoreResult<Self>> {
            if dim < 256 {
                return None;
            }
            Some(
                Ds41MetalDecodePipe::begin(
                    h4_init,
                    pre_mix_init,
                    dim,
                    max_q_out,
                    max_o_flat,
                    max_mid,
                    max_inter,
                    max_routed_plus_shared,
                    max_experts,
                    max_comp_idxs,
                    max_vocab,
                )
                .map(Self),
            )
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn try_run_layer_attn_through_gate(
            &mut self,
            lw: &Ds41LayerFixedWeights,
            window_kv: &Ds41WeightBuf,
            window_slot: usize,
            win_valid: usize,
            comp_packed: Option<&Ds41WeightBuf>,
            comp_scales: Option<&Ds41WeightBuf>,
            comp_idxs: &[i32],
            comp_offset: i32,
            comp_len: usize,
            rope_sincos: &[(f32, f32)],
            n_heads: usize,
            head_dim: usize,
            o_groups: usize,
            o_rank: usize,
            is_image: bool,
            n_experts: usize,
            top_k: usize,
            gate_inv_temp: f32,
            routed_scaling: f32,
            scoring_mode: u32,
            norm_topk_prob: bool,
            rms_eps: f64,
        ) -> Option<CoreResult<(Vec<usize>, Vec<f32>)>> {
            if head_dim > 512 || n_experts > 512 {
                return None;
            }
            let wq_a = as_resident_ref(&lw.wq_a)?;
            let wq_b = as_resident_ref(&lw.wq_b)?;
            let wkv = as_resident_ref(&lw.wkv)?;
            let wo_a = as_resident_ref(&lw.wo_a)?;
            if matches!(wo_a, Ds41ResidentLinearRef::Mxfp4 { .. }) {
                return None;
            }
            let wo_b = as_resident_ref(&lw.wo_b)?;
            let gate_weight = as_resident_ref(&lw.gate_weight)?;
            let gate_bias = if is_image {
                lw.gate_bias_vl_buf.as_ref().unwrap_or(&lw.gate_bias_buf)
            } else {
                &lw.gate_bias_buf
            };
            let args = Ds41PipeLayerAttnArgs {
                hc_attn_fn_w: &lw.hc_attn_fn_buf,
                hc_attn_base: lw.hc_attn.base,
                hc_attn_scale: lw.hc_attn.scale,
                attn_norm: &lw.attn_norm_buf,
                wq_a,
                q_norm: &lw.q_norm_buf,
                wq_b,
                wkv,
                kv_norm: &lw.kv_norm_buf,
                window_kv,
                window_slot,
                win_valid,
                comp_packed,
                comp_scales,
                comp_idxs,
                comp_offset,
                comp_len,
                attn_sink: &lw.attn_sink_buf,
                rope_sincos,
                n_heads,
                head_dim,
                wo_a,
                o_groups,
                o_rank,
                group_in: lw.wo_a_group_in,
                wo_b,
                hc_ffn_fn_w: &lw.hc_ffn_fn_buf,
                hc_ffn_base: lw.hc_ffn.base,
                hc_ffn_scale: lw.hc_ffn.scale,
                ffn_norm: &lw.ffn_norm_buf,
                gate_weight,
                gate_bias,
                n_experts,
                top_k,
                gate_inv_temp,
                routed_scaling,
                scoring_mode,
                norm_topk_prob,
                rms_eps,
            };
            Some(self.0.run_layer_attn_through_gate(&args))
        }

        pub(crate) fn try_encode_layer_moe_and_hc_post(
            &mut self,
            routed: &[(&Ds41ExpertWeights, f32)],
            shared_w1: &Ds41LinearWeight,
            shared_w2: &Ds41LinearWeight,
            shared_w3: &Ds41LinearWeight,
            swiglu_limit: f32,
        ) -> Option<CoreResult<()>> {
            let sh = Ds41ResidentExpertRef {
                w1: as_resident_ref(shared_w1)?,
                w2: as_resident_ref(shared_w2)?,
                w3: as_resident_ref(shared_w3)?,
                route_weight: 1.0,
            };
            let mut r_refs = Vec::with_capacity(routed.len());
            for &(exp, rw) in routed {
                r_refs.push(Ds41ResidentExpertRef {
                    w1: as_resident_ref(&exp.w1)?,
                    w2: as_resident_ref(&exp.w2)?,
                    w3: as_resident_ref(&exp.w3)?,
                    route_weight: rw,
                });
            }
            Some(
                self.0
                    .encode_layer_moe_and_hc_post(&r_refs, sh, swiglu_limit),
            )
        }

        pub(crate) fn read_normed_x(&mut self) -> CoreResult<Vec<f32>> {
            self.0.read_normed_x()
        }

        pub(crate) fn sync_read_state(&mut self) -> CoreResult<(Vec<f32>, [f32; 4])> {
            self.0.sync_read_state()
        }

        #[allow(dead_code)]
        pub(crate) fn upload_state(&mut self, h4: &[f32], pre_mix: &[f32; 4]) -> CoreResult<()> {
            self.0.upload_state(h4, pre_mix)
        }

        pub(crate) fn try_finish_with_lm_head(
            self,
            final_norm: &Ds41WeightBuf,
            rms_eps: f64,
            lm_head: &Ds41LinearWeight,
        ) -> Result<CoreResult<Vec<f32>>, Self> {
            let Some(lm_ref) = as_resident_ref(lm_head) else {
                return Err(self);
            };
            Ok(self
                .0
                .finish_with_final_norm_and_lm_head(final_norm, rms_eps, lm_ref))
        }
    }

    impl Ds41VerifyPipe {
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn try_begin(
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
        ) -> Option<CoreResult<Self>> {
            if dim < 256 || m_tokens == 0 || m_tokens > DS41_VERIFY_MAX_BATCH {
                return None;
            }
            Some(
                Ds41MetalVerifyPipe::begin(
                    h4_init_flat,
                    pre_mix_init,
                    m_tokens,
                    dim,
                    max_q_out,
                    max_mid,
                    max_inter,
                    max_experts,
                    max_comp_slots,
                    max_vocab,
                )
                .map(Self),
            )
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn try_run_layer_attn_through_gate_dedup(
            &mut self,
            lw: &Ds41LayerFixedWeights,
            window_kv: &Ds41WeightBuf,
            win_size: usize,
            start_pos: usize,
            comp_packed: Option<&Ds41WeightBuf>,
            comp_scales: Option<&Ds41WeightBuf>,
            comp_idxs_flat: &[i32],
            comp_stride: usize,
            n_comp: usize,
            comp_offset: i32,
            comp_len: usize,
            rope_sincos_flat: &[(f32, f32)],
            half_rd: usize,
            n_heads: usize,
            head_dim: usize,
            o_groups: usize,
            o_rank: usize,
            n_experts: usize,
            top_k: usize,
            gate_inv_temp: f32,
            routed_scaling: f32,
            scoring_mode: u32,
            norm_topk_prob: bool,
            rms_eps: f64,
        ) -> Option<CoreResult<Ds41DedupRouting>> {
            if head_dim > 512 || n_experts > 512 {
                return None;
            }
            let wq_a = as_resident_ref(&lw.wq_a)?;
            let wq_b = as_resident_ref(&lw.wq_b)?;
            let wkv = as_resident_ref(&lw.wkv)?;
            let wo_a = as_resident_ref(&lw.wo_a)?;
            if matches!(wo_a, Ds41ResidentLinearRef::Mxfp4 { .. }) {
                return None;
            }
            let wo_b = as_resident_ref(&lw.wo_b)?;
            let gate_weight = as_resident_ref(&lw.gate_weight)?;
            let args = Ds41VerifyLayerAttnArgs {
                hc_attn_fn_w: &lw.hc_attn_fn_buf,
                hc_attn_base: lw.hc_attn.base,
                hc_attn_scale: lw.hc_attn.scale,
                attn_norm: &lw.attn_norm_buf,
                wq_a,
                q_norm: &lw.q_norm_buf,
                wq_b,
                wkv,
                kv_norm: &lw.kv_norm_buf,
                window_kv,
                win_size,
                start_pos,
                comp_packed,
                comp_scales,
                comp_idxs_flat,
                comp_stride,
                n_comp,
                comp_offset,
                comp_len,
                attn_sink: &lw.attn_sink_buf,
                rope_sincos_flat,
                half_rd,
                n_heads,
                head_dim,
                wo_a,
                o_groups,
                o_rank,
                group_in: lw.wo_a_group_in,
                wo_b,
                hc_ffn_fn_w: &lw.hc_ffn_fn_buf,
                hc_ffn_base: lw.hc_ffn.base,
                hc_ffn_scale: lw.hc_ffn.scale,
                ffn_norm: &lw.ffn_norm_buf,
                gate_weight,
                gate_bias: &lw.gate_bias_buf,
                n_experts,
                top_k,
                gate_inv_temp,
                routed_scaling,
                scoring_mode,
                norm_topk_prob,
                rms_eps,
            };
            Some(
                self.0
                    .run_layer_attn_through_gate_dedup(&args)
                    .map(|b| Ds41DedupRouting {
                        unique_expert_ids: b.unique_expert_ids,
                        unique_masks: b.unique_masks,
                        unique_weights: b.unique_weights,
                    }),
            )
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn try_run_layer_source_qkv_and_precomp(
            &mut self,
            lw: &Ds41LayerFixedWeights,
            window_kv: &Ds41WeightBuf,
            win_size: usize,
            start_pos: usize,
            rope_sincos_flat: &[(f32, f32)],
            half_rd: usize,
            n_heads: usize,
            head_dim: usize,
            o_groups: usize,
            o_rank: usize,
            n_experts: usize,
            top_k: usize,
            gate_inv_temp: f32,
            routed_scaling: f32,
            scoring_mode: u32,
            norm_topk_prob: bool,
            rms_eps: f64,
            need_comp: bool,
            ratio: usize,
            need_idx: bool,
        ) -> Option<CoreResult<Ds41VerifySourcePrecomp>> {
            if head_dim > 512 || n_experts > 512 {
                return None;
            }
            let wq_a = as_resident_ref(&lw.wq_a)?;
            let wq_b = as_resident_ref(&lw.wq_b)?;
            let wkv = as_resident_ref(&lw.wkv)?;
            let wo_a = as_resident_ref(&lw.wo_a)?;
            if matches!(wo_a, Ds41ResidentLinearRef::Mxfp4 { .. }) {
                return None;
            }
            let wo_b = as_resident_ref(&lw.wo_b)?;
            let gate_weight = as_resident_ref(&lw.gate_weight)?;

            let comp_wkv = if need_comp {
                let cw = lw.compressor.as_ref()?;
                Some((as_resident_ref(&cw.wkv)?, ratio == 1))
            } else {
                None
            };
            let comp_wgate = if need_comp && ratio > 1 {
                let cw = lw.compressor.as_ref()?;
                match cw.wgate.as_ref() {
                    Some(wg) => Some((as_resident_ref(wg)?, false)),
                    None => None,
                }
            } else {
                None
            };
            let (idx_weights_proj, idx_wq_b) = if need_idx {
                let iw = lw.indexer.as_ref()?;
                (
                    Some((as_resident_ref(&iw.weights_proj)?, true)),
                    Some((as_resident_ref(&iw.wq_b)?, true)),
                )
            } else {
                (None, None)
            };

            let args = Ds41VerifyLayerAttnArgs {
                hc_attn_fn_w: &lw.hc_attn_fn_buf,
                hc_attn_base: lw.hc_attn.base,
                hc_attn_scale: lw.hc_attn.scale,
                attn_norm: &lw.attn_norm_buf,
                wq_a,
                q_norm: &lw.q_norm_buf,
                wq_b,
                wkv,
                kv_norm: &lw.kv_norm_buf,
                window_kv,
                win_size,
                start_pos,
                comp_packed: None,
                comp_scales: None,
                comp_idxs_flat: &[],
                comp_stride: 1,
                n_comp: 0,
                comp_offset: 0,
                comp_len: 0,
                attn_sink: &lw.attn_sink_buf,
                rope_sincos_flat,
                half_rd,
                n_heads,
                head_dim,
                wo_a,
                o_groups,
                o_rank,
                group_in: lw.wo_a_group_in,
                wo_b,
                hc_ffn_fn_w: &lw.hc_ffn_fn_buf,
                hc_ffn_base: lw.hc_ffn.base,
                hc_ffn_scale: lw.hc_ffn.scale,
                ffn_norm: &lw.ffn_norm_buf,
                gate_weight,
                gate_bias: &lw.gate_bias_buf,
                n_experts,
                top_k,
                gate_inv_temp,
                routed_scaling,
                scoring_mode,
                norm_topk_prob,
                rms_eps,
            };
            let pre = Ds41VerifySourcePrecompArgs {
                comp_wkv,
                comp_wgate,
                idx_weights_proj,
                idx_wq_b,
            };
            Some(
                self.0
                    .run_layer_source_qkv_and_precomp(&args, &pre)
                    .map(|o| Ds41VerifySourcePrecomp {
                        xs: o.xs,
                        qrs: o.qrs,
                        comp_kvs: o.comp_kvs,
                        comp_gates: o.comp_gates,
                        idx_w_proj: o.idx_w_proj,
                        idx_q: o.idx_q,
                    }),
            )
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn try_run_layer_post_qkv_through_gate_dedup(
            &mut self,
            lw: &Ds41LayerFixedWeights,
            window_kv: &Ds41WeightBuf,
            win_size: usize,
            start_pos: usize,
            comp_packed: Option<&Ds41WeightBuf>,
            comp_scales: Option<&Ds41WeightBuf>,
            comp_idxs_flat: &[i32],
            comp_stride: usize,
            n_comp: usize,
            comp_offset: i32,
            comp_len: usize,
            rope_sincos_flat: &[(f32, f32)],
            half_rd: usize,
            n_heads: usize,
            head_dim: usize,
            o_groups: usize,
            o_rank: usize,
            n_experts: usize,
            top_k: usize,
            gate_inv_temp: f32,
            routed_scaling: f32,
            scoring_mode: u32,
            norm_topk_prob: bool,
            rms_eps: f64,
        ) -> Option<CoreResult<Ds41DedupRouting>> {
            if head_dim > 512 || n_experts > 512 {
                return None;
            }
            let wq_a = as_resident_ref(&lw.wq_a)?;
            let wq_b = as_resident_ref(&lw.wq_b)?;
            let wkv = as_resident_ref(&lw.wkv)?;
            let wo_a = as_resident_ref(&lw.wo_a)?;
            if matches!(wo_a, Ds41ResidentLinearRef::Mxfp4 { .. }) {
                return None;
            }
            let wo_b = as_resident_ref(&lw.wo_b)?;
            let gate_weight = as_resident_ref(&lw.gate_weight)?;
            let args = Ds41VerifyLayerAttnArgs {
                hc_attn_fn_w: &lw.hc_attn_fn_buf,
                hc_attn_base: lw.hc_attn.base,
                hc_attn_scale: lw.hc_attn.scale,
                attn_norm: &lw.attn_norm_buf,
                wq_a,
                q_norm: &lw.q_norm_buf,
                wq_b,
                wkv,
                kv_norm: &lw.kv_norm_buf,
                window_kv,
                win_size,
                start_pos,
                comp_packed,
                comp_scales,
                comp_idxs_flat,
                comp_stride,
                n_comp,
                comp_offset,
                comp_len,
                attn_sink: &lw.attn_sink_buf,
                rope_sincos_flat,
                half_rd,
                n_heads,
                head_dim,
                wo_a,
                o_groups,
                o_rank,
                group_in: lw.wo_a_group_in,
                wo_b,
                hc_ffn_fn_w: &lw.hc_ffn_fn_buf,
                hc_ffn_base: lw.hc_ffn.base,
                hc_ffn_scale: lw.hc_ffn.scale,
                ffn_norm: &lw.ffn_norm_buf,
                gate_weight,
                gate_bias: &lw.gate_bias_buf,
                n_experts,
                top_k,
                gate_inv_temp,
                routed_scaling,
                scoring_mode,
                norm_topk_prob,
                rms_eps,
            };
            Some(
                self.0
                    .run_layer_post_qkv_through_gate_dedup(&args)
                    .map(|b| Ds41DedupRouting {
                        unique_expert_ids: b.unique_expert_ids,
                        unique_masks: b.unique_masks,
                        unique_weights: b.unique_weights,
                    }),
            )
        }

        pub(crate) fn try_encode_layer_moe_dedup_and_hc_post(
            &mut self,
            unique_routed: &[(&Ds41ExpertWeights, u32, [f32; DS41_VERIFY_MAX_BATCH])],
            shared_w1: &Ds41LinearWeight,
            shared_w2: &Ds41LinearWeight,
            shared_w3: &Ds41LinearWeight,
            swiglu_limit: f32,
        ) -> Option<CoreResult<()>> {
            let sh = Ds41ResidentExpertRef {
                w1: as_resident_ref(shared_w1)?,
                w2: as_resident_ref(shared_w2)?,
                w3: as_resident_ref(shared_w3)?,
                route_weight: 1.0,
            };
            let mut r_refs = Vec::with_capacity(unique_routed.len());
            for &(exp, mask, weights) in unique_routed {
                r_refs.push(Ds41DedupExpertDispatch {
                    w1: as_resident_ref(&exp.w1)?,
                    w2: as_resident_ref(&exp.w2)?,
                    w3: as_resident_ref(&exp.w3)?,
                    token_mask: mask,
                    route_weights: weights,
                });
            }
            Some(
                self.0
                    .encode_layer_moe_dedup_and_hc_post(&r_refs, sh, swiglu_limit),
            )
        }

        #[allow(clippy::type_complexity)]
        pub(crate) fn sync_read_state(&mut self) -> CoreResult<(Vec<Vec<f32>>, Vec<[f32; 4]>)> {
            self.0.sync_read_state()
        }

        pub(crate) fn try_finish_with_lm_head(
            self,
            final_norm: &Ds41WeightBuf,
            rms_eps: f64,
            lm_head: &Ds41LinearWeight,
        ) -> Result<CoreResult<Vec<Vec<f32>>>, Self> {
            let Some(lm_ref) = as_resident_ref(lm_head) else {
                return Err(self);
            };
            Ok(self
                .0
                .finish_with_final_norm_and_lm_head(final_norm, rms_eps, lm_ref))
        }
    }

    pub(crate) fn try_metal_batch_gemm(
        w: &Ds41LinearWeight,
        x_flat: &[f32],
        m_tokens: usize,
        round_bf16: bool,
    ) -> Option<CoreResult<Vec<f32>>> {
        if m_tokens == 0 || m_tokens > DS41_VERIFY_MAX_BATCH {
            return None;
        }
        let r = as_resident_ref(w)?;
        if r.rows().saturating_mul(r.cols()) < 16_384 {
            return None;
        }
        Some(gpu_ds41_batch_gemm(r, x_flat, m_tokens, round_bf16))
    }

    pub(crate) fn try_metal_batch_gemm_group(
        ws: &[(&Ds41LinearWeight, bool)],
        x_flat: &[f32],
        m_tokens: usize,
    ) -> Option<CoreResult<Vec<Vec<f32>>>> {
        if ws.is_empty() || m_tokens == 0 || m_tokens > DS41_VERIFY_MAX_BATCH {
            return None;
        }
        let mut refs = Vec::with_capacity(ws.len());
        let mut total_elems = 0_usize;
        for &(w, round_bf16) in ws {
            let r = as_resident_ref(w)?;
            total_elems = total_elems.saturating_add(r.rows().saturating_mul(r.cols()));
            refs.push((r, round_bf16));
        }
        if total_elems < 16_384 {
            return None;
        }
        Some(gpu_ds41_batch_gemm_group(&refs, x_flat, m_tokens))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_metal_batch_bidir_attn_wo_ab(
        q_flat: &[f32],
        draft_kv_flat: &[f32],
        window_kv: &Ds41WeightBuf,
        win_size: usize,
        main_valid_len: usize,
        m_tokens: usize,
        attn_sink: &Ds41WeightBuf,
        rope_sincos_flat: &[(f32, f32)],
        half_rd: usize,
        n_heads: usize,
        head_dim: usize,
        wo_a: &Ds41LinearWeight,
        o_groups: usize,
        o_rank: usize,
        group_in: usize,
        wo_b: &Ds41LinearWeight,
    ) -> Option<CoreResult<Vec<f32>>> {
        if m_tokens == 0
            || m_tokens > DS41_VERIFY_MAX_BATCH
            || head_dim > 512
            || o_groups.saturating_mul(o_rank).saturating_mul(group_in) < 16_384
        {
            return None;
        }
        let ra = as_resident_ref(wo_a)?;
        let rb = as_resident_ref(wo_b)?;
        if matches!(ra, Ds41ResidentLinearRef::Mxfp4 { .. }) {
            return None;
        }
        Some(gpu_ds41_batch_bidir_attn_wo_ab(
            q_flat,
            draft_kv_flat,
            window_kv,
            win_size,
            main_valid_len,
            m_tokens,
            attn_sink,
            rope_sincos_flat,
            half_rd,
            n_heads,
            head_dim,
            ra,
            o_groups,
            o_rank,
            group_in,
            rb,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_metal_batch_sparse_attn_wo_ab(
        q_flat: &[f32],
        new_kv_flat: &[f32],
        window_kv: &Ds41WeightBuf,
        win_size: usize,
        start_pos: usize,
        m_tokens: usize,
        commit_new_kv: bool,
        comp_packed: Option<&Ds41WeightBuf>,
        comp_scales: Option<&Ds41WeightBuf>,
        comp_idxs_flat: &[i32],
        comp_stride: usize,
        n_comp: usize,
        comp_offset: i32,
        comp_len: usize,
        attn_sink: &Ds41WeightBuf,
        rope_sincos_flat: &[(f32, f32)],
        half_rd: usize,
        n_heads: usize,
        head_dim: usize,
        wo_a: &Ds41LinearWeight,
        o_groups: usize,
        o_rank: usize,
        group_in: usize,
        wo_b: &Ds41LinearWeight,
    ) -> Option<CoreResult<Vec<f32>>> {
        if m_tokens == 0
            || m_tokens > DS41_VERIFY_MAX_BATCH
            || head_dim > 512
            || o_groups.saturating_mul(o_rank).saturating_mul(group_in) < 16_384
        {
            return None;
        }
        let ra = as_resident_ref(wo_a)?;
        let rb = as_resident_ref(wo_b)?;
        if matches!(ra, Ds41ResidentLinearRef::Mxfp4 { .. }) {
            return None;
        }
        Some(gpu_ds41_batch_sparse_attn_wo_ab(
            q_flat,
            new_kv_flat,
            window_kv,
            win_size,
            start_pos,
            m_tokens,
            commit_new_kv,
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
            ra,
            o_groups,
            o_rank,
            group_in,
            rb,
        ))
    }

    pub(crate) fn try_metal_batch_moe_dedup(
        x_flat: &[f32],
        m_tokens: usize,
        unique_routed: &[(&Ds41ExpertWeights, u32, [f32; DS41_VERIFY_MAX_BATCH])],
        shared_w1: &Ds41LinearWeight,
        shared_w2: &Ds41LinearWeight,
        shared_w3: &Ds41LinearWeight,
        swiglu_limit: f32,
    ) -> Option<CoreResult<Vec<f32>>> {
        if m_tokens == 0 || m_tokens > DS41_VERIFY_MAX_BATCH {
            return None;
        }
        let sh = Ds41ResidentExpertRef {
            w1: as_resident_ref(shared_w1)?,
            w2: as_resident_ref(shared_w2)?,
            w3: as_resident_ref(shared_w3)?,
            route_weight: 1.0,
        };
        if sh.w1.rows().saturating_mul(sh.w1.cols()) < 16_384 {
            return None;
        }
        let mut r_refs = Vec::with_capacity(unique_routed.len());
        for &(exp, mask, weights) in unique_routed {
            r_refs.push(Ds41DedupExpertDispatch {
                w1: as_resident_ref(&exp.w1)?,
                w2: as_resident_ref(&exp.w2)?,
                w3: as_resident_ref(&exp.w3)?,
                token_mask: mask,
                route_weights: weights,
            });
        }
        Some(gpu_ds41_batch_moe_dedup(
            x_flat,
            m_tokens,
            &r_refs,
            sh,
            swiglu_limit,
        ))
    }

    pub(crate) fn try_metal_resident_gemv(
        w: &Ds41LinearWeight,
        x: &[f32],
        round_bf16: bool,
    ) -> Option<CoreResult<Vec<f32>>> {
        let r = as_resident_ref(w)?;
        if r.rows().saturating_mul(r.cols()) < 16_384 {
            return None;
        }
        Some(gpu_ds41_resident_gemv(r, x, round_bf16))
    }

    pub(crate) fn try_metal_resident_gemv_pair(
        w1: &Ds41LinearWeight,
        w2: &Ds41LinearWeight,
        x: &[f32],
        round_bf16: bool,
    ) -> Option<CoreResult<(Vec<f32>, Vec<f32>)>> {
        let r1 = as_resident_ref(w1)?;
        let r2 = as_resident_ref(w2)?;
        if r1.rows().saturating_mul(r1.cols()) < 16_384
            && r2.rows().saturating_mul(r2.cols()) < 16_384
        {
            return None;
        }
        Some(gpu_ds41_resident_gemv_pair(r1, r2, x, round_bf16))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn try_metal_resident_qkv_fused(
        wq_a: &Ds41LinearWeight,
        q_norm: &[f32],
        rms_eps: f64,
        wq_b: &Ds41LinearWeight,
        wkv: &Ds41LinearWeight,
        x: &[f32],
    ) -> Option<CoreResult<(Vec<f32>, Vec<f32>, Vec<f32>)>> {
        let ra = as_resident_ref(wq_a)?;
        let rb = as_resident_ref(wq_b)?;
        let rkv = as_resident_ref(wkv)?;
        if rb.rows().saturating_mul(rb.cols()) < 16_384 {
            return None;
        }
        Some(gpu_ds41_resident_qkv_fused(ra, q_norm, rms_eps, rb, rkv, x))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_metal_resident_sparse_attn_wo_ab(
        q_flat: &[f32],
        window_kv: &Ds41WeightBuf,
        win_valid: usize,
        comp_packed: Option<&Ds41WeightBuf>,
        comp_scales: Option<&Ds41WeightBuf>,
        comp_idxs: &[i32],
        comp_offset: i32,
        comp_len: usize,
        attn_sink: &Ds41WeightBuf,
        rope_sincos: &[(f32, f32)],
        n_heads: usize,
        head_dim: usize,
        wo_a: &Ds41LinearWeight,
        o_groups: usize,
        o_rank: usize,
        group_in: usize,
        wo_b: &Ds41LinearWeight,
    ) -> Option<CoreResult<Vec<f32>>> {
        if head_dim > 512 || o_groups.saturating_mul(o_rank).saturating_mul(group_in) < 16_384 {
            return None;
        }
        let ra = as_resident_ref(wo_a)?;
        let rb = as_resident_ref(wo_b)?;
        if matches!(ra, Ds41ResidentLinearRef::Mxfp4 { .. }) {
            return None;
        }
        Some(gpu_ds41_resident_sparse_attn_wo_ab(
            q_flat,
            window_kv,
            win_valid,
            comp_packed,
            comp_scales,
            comp_idxs,
            comp_offset,
            comp_len,
            attn_sink,
            rope_sincos,
            n_heads,
            head_dim,
            ra,
            o_groups,
            o_rank,
            group_in,
            rb,
        ))
    }

    pub(crate) fn try_metal_resident_wo_ab(
        wo_a: &Ds41LinearWeight,
        o_groups: usize,
        o_rank: usize,
        group_in: usize,
        wo_b: &Ds41LinearWeight,
        o_flat_raw: &[f32],
    ) -> Option<CoreResult<Vec<f32>>> {
        let ra = as_resident_ref(wo_a)?;
        let rb = as_resident_ref(wo_b)?;
        if matches!(ra, Ds41ResidentLinearRef::Mxfp4 { .. }) {
            return None;
        }
        if o_groups.saturating_mul(o_rank).saturating_mul(group_in) < 16_384 {
            return None;
        }
        Some(gpu_ds41_resident_wo_ab(
            ra, o_groups, o_rank, group_in, rb, o_flat_raw,
        ))
    }

    pub(crate) fn try_metal_resident_moe_fused(
        x_raw: &[f32],
        routed: &[(&Ds41ExpertWeights, f32)],
        shared_w1: &Ds41LinearWeight,
        shared_w2: &Ds41LinearWeight,
        shared_w3: &Ds41LinearWeight,
        swiglu_limit: f32,
    ) -> Option<CoreResult<Vec<f32>>> {
        let sh = Ds41ResidentExpertRef {
            w1: as_resident_ref(shared_w1)?,
            w2: as_resident_ref(shared_w2)?,
            w3: as_resident_ref(shared_w3)?,
            route_weight: 1.0,
        };
        if sh.w1.rows().saturating_mul(sh.w1.cols()) < 16_384 {
            return None;
        }
        let mut r_refs = Vec::with_capacity(routed.len());
        for &(exp, rw) in routed {
            r_refs.push(Ds41ResidentExpertRef {
                w1: as_resident_ref(&exp.w1)?,
                w2: as_resident_ref(&exp.w2)?,
                w3: as_resident_ref(&exp.w3)?,
                route_weight: rw,
            });
        }
        Some(gpu_ds41_resident_moe_fused(
            x_raw,
            &r_refs,
            sh,
            swiglu_limit,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_metal_indexer_score_fp4(
        k_packed: &Ds41WeightBuf,
        k_scales: &Ds41WeightBuf,
        q: &[f32],
        w_proj: &[f32],
        avail_k: usize,
        q_comp_len: usize,
        n_ih: usize,
        ihd: usize,
    ) -> Option<CoreResult<Vec<f32>>> {
        if avail_k < 1024 {
            return None;
        }
        Some(gpu_ds41_indexer_score_fp4(
            k_packed, k_scales, q, w_proj, avail_k, q_comp_len, n_ih, ihd,
        ))
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
#[allow(unsafe_code)]
mod imp {
    use std::sync::atomic::{AtomicU64, Ordering};

    use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

    use super::{DS41_VERIFY_MAX_BATCH, Ds41DedupRouting, Ds41VerifySourcePrecomp};
    use crate::ds41_real_weights::{Ds41ExpertWeights, Ds41LayerFixedWeights, Ds41LinearWeight};

    static NEXT_WEIGHT_BUF_ID: AtomicU64 = AtomicU64::new(1);

    /// Returns an ABA-free monotonic buffer ID for resident CUDA VRAM caching.
    #[allow(dead_code)]
    #[must_use]
    pub(crate) const fn weight_buf_cache_id(buf: &Ds41WeightBuf) -> u64 {
        buf.id
    }

    /// Returns `true` when Apple M5 / Metal 4 NAX Tensor Core kernels are active.
    #[must_use]
    pub const fn metal4_nax_active() -> bool {
        false
    }

    /// 4-byte-aligned host weight buffer (non-Metal fallback matching `Ds41SharedBuffer`).
    #[derive(Clone)]
    pub struct Ds41WeightBuf {
        id: u64,
        words: Vec<u32>,
        byte_len: usize,
    }

    impl core::fmt::Debug for Ds41WeightBuf {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("Ds41WeightBuf")
                .field("byte_len", &self.byte_len)
                .field("metal", &false)
                .finish()
        }
    }

    impl Ds41WeightBuf {
        pub fn alloc_zeroed(byte_len: usize) -> CoreResult<Self> {
            Ok(Self {
                id: NEXT_WEIGHT_BUF_ID.fetch_add(1, Ordering::Relaxed),
                words: vec![0_u32; byte_len.div_ceil(4)],
                byte_len,
            })
        }

        pub fn from_bytes(bytes: &[u8]) -> CoreResult<Self> {
            let mut sb = Self::alloc_zeroed(bytes.len())?;
            if !bytes.is_empty() {
                sb.as_bytes_mut().copy_from_slice(bytes);
            }
            Ok(sb)
        }

        pub fn from_u16_slice(data: &[u16]) -> CoreResult<Self> {
            let mut sb = Self::alloc_zeroed(data.len().saturating_mul(2))?;
            if !data.is_empty() {
                let dst = sb.as_bytes_mut();
                for (i, &w) in data.iter().enumerate() {
                    let le = w.to_le_bytes();
                    dst[i * 2] = le[0];
                    dst[i * 2 + 1] = le[1];
                }
            }
            Ok(sb)
        }

        pub fn from_u32_slice(data: &[u32]) -> CoreResult<Self> {
            Ok(Self {
                id: NEXT_WEIGHT_BUF_ID.fetch_add(1, Ordering::Relaxed),
                words: data.to_vec(),
                byte_len: data.len().saturating_mul(4),
            })
        }

        pub fn from_f32_slice(data: &[f32]) -> CoreResult<Self> {
            Ok(Self {
                id: NEXT_WEIGHT_BUF_ID.fetch_add(1, Ordering::Relaxed),
                words: data.iter().map(|&v| v.to_bits()).collect(),
                byte_len: data.len().saturating_mul(4),
            })
        }

        #[must_use]
        pub const fn len(&self) -> usize {
            self.byte_len
        }

        #[must_use]
        pub const fn is_empty(&self) -> bool {
            self.byte_len == 0
        }

        #[must_use]
        pub fn as_bytes(&self) -> &[u8] {
            if self.byte_len == 0 {
                return &[];
            }
            unsafe { core::slice::from_raw_parts(self.words.as_ptr().cast::<u8>(), self.byte_len) }
        }

        #[must_use]
        pub fn as_bytes_mut(&mut self) -> &mut [u8] {
            if self.byte_len == 0 {
                return &mut [];
            }
            unsafe {
                core::slice::from_raw_parts_mut(self.words.as_mut_ptr().cast::<u8>(), self.byte_len)
            }
        }

        #[must_use]
        pub fn as_u16_slice(&self) -> &[u16] {
            let n = self.byte_len / 2;
            if n == 0 {
                return &[];
            }
            unsafe { core::slice::from_raw_parts(self.words.as_ptr().cast::<u16>(), n) }
        }

        #[must_use]
        pub fn as_f32_slice(&self) -> &[f32] {
            let n = self.byte_len / 4;
            if n == 0 {
                return &[];
            }
            unsafe { core::slice::from_raw_parts(self.words.as_ptr().cast::<f32>(), n) }
        }

        #[must_use]
        pub fn as_f32_slice_mut(&mut self) -> &mut [f32] {
            let n = self.byte_len / 4;
            if n == 0 {
                return &mut [];
            }
            unsafe { core::slice::from_raw_parts_mut(self.words.as_mut_ptr().cast::<f32>(), n) }
        }

        #[must_use]
        pub fn as_u32_slice(&self) -> &[u32] {
            let n = self.byte_len / 4;
            &self.words[..n]
        }
    }

    /// Non-Metal stub for [`Ds41DecodePipe`].
    pub(crate) struct Ds41DecodePipe;

    impl Ds41DecodePipe {
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn try_begin(
            _h4_init: &[f32],
            _pre_mix_init: &[f32; 4],
            _dim: usize,
            _max_q_out: usize,
            _max_o_flat: usize,
            _max_mid: usize,
            _max_inter: usize,
            _max_routed_plus_shared: usize,
            _max_experts: usize,
            _max_comp_idxs: usize,
            _max_vocab: usize,
        ) -> Option<CoreResult<Self>> {
            None
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn try_run_layer_attn_through_gate(
            &mut self,
            _lw: &Ds41LayerFixedWeights,
            _window_kv: &Ds41WeightBuf,
            _window_slot: usize,
            _win_valid: usize,
            _comp_packed: Option<&Ds41WeightBuf>,
            _comp_scales: Option<&Ds41WeightBuf>,
            _comp_idxs: &[i32],
            _comp_offset: i32,
            _comp_len: usize,
            _rope_sincos: &[(f32, f32)],
            _n_heads: usize,
            _head_dim: usize,
            _o_groups: usize,
            _o_rank: usize,
            _is_image: bool,
            _n_experts: usize,
            _top_k: usize,
            _gate_inv_temp: f32,
            _routed_scaling: f32,
            _scoring_mode: u32,
            _norm_topk_prob: bool,
            _rms_eps: f64,
        ) -> Option<CoreResult<(Vec<usize>, Vec<f32>)>> {
            None
        }

        pub(crate) fn try_encode_layer_moe_and_hc_post(
            &mut self,
            _routed: &[(&Ds41ExpertWeights, f32)],
            _shared_w1: &Ds41LinearWeight,
            _shared_w2: &Ds41LinearWeight,
            _shared_w3: &Ds41LinearWeight,
            _swiglu_limit: f32,
        ) -> Option<CoreResult<()>> {
            None
        }

        pub(crate) fn read_normed_x(&mut self) -> CoreResult<Vec<f32>> {
            Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "Ds41DecodePipe::read_normed_x",
                "requires Metal",
            ))
        }

        pub(crate) fn sync_read_state(&mut self) -> CoreResult<(Vec<f32>, [f32; 4])> {
            Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "Ds41DecodePipe::sync_read_state",
                "requires Metal",
            ))
        }

        #[allow(dead_code)]
        pub(crate) fn upload_state(&mut self, _h4: &[f32], _pre_mix: &[f32; 4]) -> CoreResult<()> {
            Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "Ds41DecodePipe::upload_state",
                "requires Metal",
            ))
        }

        pub(crate) fn try_finish_with_lm_head(
            self,
            _final_norm: &Ds41WeightBuf,
            _rms_eps: f64,
            _lm_head: &Ds41LinearWeight,
        ) -> Result<CoreResult<Vec<f32>>, Self> {
            Err(self)
        }
    }

    /// Non-Metal stub for [`Ds41VerifyPipe`].
    pub(crate) struct Ds41VerifyPipe;

    impl Ds41VerifyPipe {
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn try_begin(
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
        ) -> Option<CoreResult<Self>> {
            None
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn try_run_layer_attn_through_gate_dedup(
            &mut self,
            _lw: &Ds41LayerFixedWeights,
            _window_kv: &Ds41WeightBuf,
            _win_size: usize,
            _start_pos: usize,
            _comp_packed: Option<&Ds41WeightBuf>,
            _comp_scales: Option<&Ds41WeightBuf>,
            _comp_idxs_flat: &[i32],
            _comp_stride: usize,
            _n_comp: usize,
            _comp_offset: i32,
            _comp_len: usize,
            _rope_sincos_flat: &[(f32, f32)],
            _half_rd: usize,
            _n_heads: usize,
            _head_dim: usize,
            _o_groups: usize,
            _o_rank: usize,
            _n_experts: usize,
            _top_k: usize,
            _gate_inv_temp: f32,
            _routed_scaling: f32,
            _scoring_mode: u32,
            _norm_topk_prob: bool,
            _rms_eps: f64,
        ) -> Option<CoreResult<Ds41DedupRouting>> {
            None
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn try_run_layer_source_qkv_and_precomp(
            &mut self,
            _lw: &Ds41LayerFixedWeights,
            _window_kv: &Ds41WeightBuf,
            _win_size: usize,
            _start_pos: usize,
            _rope_sincos_flat: &[(f32, f32)],
            _half_rd: usize,
            _n_heads: usize,
            _head_dim: usize,
            _o_groups: usize,
            _o_rank: usize,
            _n_experts: usize,
            _top_k: usize,
            _gate_inv_temp: f32,
            _routed_scaling: f32,
            _scoring_mode: u32,
            _norm_topk_prob: bool,
            _rms_eps: f64,
            _need_comp: bool,
            _ratio: usize,
            _need_idx: bool,
        ) -> Option<CoreResult<Ds41VerifySourcePrecomp>> {
            None
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn try_run_layer_post_qkv_through_gate_dedup(
            &mut self,
            _lw: &Ds41LayerFixedWeights,
            _window_kv: &Ds41WeightBuf,
            _win_size: usize,
            _start_pos: usize,
            _comp_packed: Option<&Ds41WeightBuf>,
            _comp_scales: Option<&Ds41WeightBuf>,
            _comp_idxs_flat: &[i32],
            _comp_stride: usize,
            _n_comp: usize,
            _comp_offset: i32,
            _comp_len: usize,
            _rope_sincos_flat: &[(f32, f32)],
            _half_rd: usize,
            _n_heads: usize,
            _head_dim: usize,
            _o_groups: usize,
            _o_rank: usize,
            _n_experts: usize,
            _top_k: usize,
            _gate_inv_temp: f32,
            _routed_scaling: f32,
            _scoring_mode: u32,
            _norm_topk_prob: bool,
            _rms_eps: f64,
        ) -> Option<CoreResult<Ds41DedupRouting>> {
            None
        }

        pub(crate) fn try_encode_layer_moe_dedup_and_hc_post(
            &mut self,
            _unique_routed: &[(&Ds41ExpertWeights, u32, [f32; DS41_VERIFY_MAX_BATCH])],
            _shared_w1: &Ds41LinearWeight,
            _shared_w2: &Ds41LinearWeight,
            _shared_w3: &Ds41LinearWeight,
            _swiglu_limit: f32,
        ) -> Option<CoreResult<()>> {
            None
        }

        #[allow(clippy::type_complexity)]
        pub(crate) fn sync_read_state(&mut self) -> CoreResult<(Vec<Vec<f32>>, Vec<[f32; 4]>)> {
            Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "Ds41VerifyPipe::sync_read_state",
                "requires Metal",
            ))
        }

        pub(crate) fn try_finish_with_lm_head(
            self,
            _final_norm: &Ds41WeightBuf,
            _rms_eps: f64,
            _lm_head: &Ds41LinearWeight,
        ) -> Result<CoreResult<Vec<Vec<f32>>>, Self> {
            Err(self)
        }
    }

    pub(crate) fn try_metal_batch_gemm(
        _w: &Ds41LinearWeight,
        _x_flat: &[f32],
        _m_tokens: usize,
        _round_bf16: bool,
    ) -> Option<CoreResult<Vec<f32>>> {
        None
    }

    pub(crate) fn try_metal_batch_gemm_group(
        _ws: &[(&Ds41LinearWeight, bool)],
        _x_flat: &[f32],
        _m_tokens: usize,
    ) -> Option<CoreResult<Vec<Vec<f32>>>> {
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_metal_batch_bidir_attn_wo_ab(
        _q_flat: &[f32],
        _draft_kv_flat: &[f32],
        _window_kv: &Ds41WeightBuf,
        _win_size: usize,
        _main_valid_len: usize,
        _m_tokens: usize,
        _attn_sink: &Ds41WeightBuf,
        _rope_sincos_flat: &[(f32, f32)],
        _half_rd: usize,
        _n_heads: usize,
        _head_dim: usize,
        _wo_a: &Ds41LinearWeight,
        _o_groups: usize,
        _o_rank: usize,
        _group_in: usize,
        _wo_b: &Ds41LinearWeight,
    ) -> Option<CoreResult<Vec<f32>>> {
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_metal_batch_sparse_attn_wo_ab(
        _q_flat: &[f32],
        _new_kv_flat: &[f32],
        _window_kv: &Ds41WeightBuf,
        _win_size: usize,
        _start_pos: usize,
        _m_tokens: usize,
        _commit_new_kv: bool,
        _comp_packed: Option<&Ds41WeightBuf>,
        _comp_scales: Option<&Ds41WeightBuf>,
        _comp_idxs_flat: &[i32],
        _comp_stride: usize,
        _n_comp: usize,
        _comp_offset: i32,
        _comp_len: usize,
        _attn_sink: &Ds41WeightBuf,
        _rope_sincos_flat: &[(f32, f32)],
        _half_rd: usize,
        _n_heads: usize,
        _head_dim: usize,
        _wo_a: &Ds41LinearWeight,
        _o_groups: usize,
        _o_rank: usize,
        _group_in: usize,
        _wo_b: &Ds41LinearWeight,
    ) -> Option<CoreResult<Vec<f32>>> {
        None
    }

    pub(crate) fn try_metal_batch_moe_dedup(
        _x_flat: &[f32],
        _m_tokens: usize,
        _unique_routed: &[(&Ds41ExpertWeights, u32, [f32; DS41_VERIFY_MAX_BATCH])],
        _shared_w1: &Ds41LinearWeight,
        _shared_w2: &Ds41LinearWeight,
        _shared_w3: &Ds41LinearWeight,
        _swiglu_limit: f32,
    ) -> Option<CoreResult<Vec<f32>>> {
        None
    }

    #[must_use]
    pub const fn recommended_expert_cache_bytes() -> Option<usize> {
        None
    }

    pub(crate) fn try_metal_resident_gemv(
        _w: &Ds41LinearWeight,
        _x: &[f32],
        _round_bf16: bool,
    ) -> Option<CoreResult<Vec<f32>>> {
        None
    }

    pub(crate) fn try_metal_resident_gemv_pair(
        _w1: &Ds41LinearWeight,
        _w2: &Ds41LinearWeight,
        _x: &[f32],
        _round_bf16: bool,
    ) -> Option<CoreResult<(Vec<f32>, Vec<f32>)>> {
        None
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn try_metal_resident_qkv_fused(
        _wq_a: &Ds41LinearWeight,
        _q_norm: &[f32],
        _rms_eps: f64,
        _wq_b: &Ds41LinearWeight,
        _wkv: &Ds41LinearWeight,
        _x: &[f32],
    ) -> Option<CoreResult<(Vec<f32>, Vec<f32>, Vec<f32>)>> {
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_metal_resident_sparse_attn_wo_ab(
        _q_flat: &[f32],
        _window_kv: &Ds41WeightBuf,
        _win_valid: usize,
        _comp_packed: Option<&Ds41WeightBuf>,
        _comp_scales: Option<&Ds41WeightBuf>,
        _comp_idxs: &[i32],
        _comp_offset: i32,
        _comp_len: usize,
        _attn_sink: &Ds41WeightBuf,
        _rope_sincos: &[(f32, f32)],
        _n_heads: usize,
        _head_dim: usize,
        _wo_a: &Ds41LinearWeight,
        _o_groups: usize,
        _o_rank: usize,
        _group_in: usize,
        _wo_b: &Ds41LinearWeight,
    ) -> Option<CoreResult<Vec<f32>>> {
        None
    }

    pub(crate) fn try_metal_resident_wo_ab(
        _wo_a: &Ds41LinearWeight,
        _o_groups: usize,
        _o_rank: usize,
        _group_in: usize,
        _wo_b: &Ds41LinearWeight,
        _o_flat_raw: &[f32],
    ) -> Option<CoreResult<Vec<f32>>> {
        None
    }

    pub(crate) fn try_metal_resident_moe_fused(
        _x_raw: &[f32],
        _routed: &[(&Ds41ExpertWeights, f32)],
        _shared_w1: &Ds41LinearWeight,
        _shared_w2: &Ds41LinearWeight,
        _shared_w3: &Ds41LinearWeight,
        _swiglu_limit: f32,
    ) -> Option<CoreResult<Vec<f32>>> {
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_metal_indexer_score_fp4(
        _k_packed: &Ds41WeightBuf,
        _k_scales: &Ds41WeightBuf,
        _q: &[f32],
        _w_proj: &[f32],
        _avail_k: usize,
        _q_comp_len: usize,
        _n_ih: usize,
        _ihd: usize,
    ) -> Option<CoreResult<Vec<f32>>> {
        None
    }
}

pub(crate) use imp::{
    Ds41DecodePipe, Ds41VerifyPipe, recommended_expert_cache_bytes,
    try_metal_batch_bidir_attn_wo_ab, try_metal_batch_gemm, try_metal_batch_gemm_group,
    try_metal_batch_moe_dedup, try_metal_batch_sparse_attn_wo_ab, try_metal_indexer_score_fp4,
    try_metal_resident_gemv, try_metal_resident_gemv_pair, try_metal_resident_moe_fused,
    try_metal_resident_qkv_fused, try_metal_resident_sparse_attn_wo_ab, try_metal_resident_wo_ab,
};
#[cfg(feature = "cuda")]
pub(crate) use imp::weight_buf_cache_id;
pub use imp::{Ds41WeightBuf, metal4_nax_active};
