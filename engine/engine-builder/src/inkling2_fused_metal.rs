//! Apple Silicon Metal GPU-resident accelerator bridge for `Inkling2CausalDecodeSession`.
//!
//! Keeps all physical layers' BF16 attention/router/controller weights, zero-copy UMA per-group-32
//! (`Group32Q4` / `Group32Q2`) MoE expert slabs, and BF16 LM-head resident in `MTLBuffer`
//! (`StorageModeShared`) allocations via `tensvode-metal-core`, dispatching batched attention
//! projections, batched loop controllers, and fused GPU MoE (`w13 + SITU -> w2_accum`) with
//! fail-closed error propagation and zero silent CPU fallback.

#[cfg(all(feature = "metal", target_os = "macos"))]
mod imp {
    use std::sync::Arc;

    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_metal_core::{
        Ds41SharedBuffer, MetalInkling2CausalExec, gpu_ds41_recommended_working_set_bytes,
    };

    use crate::inkling2_fused_decode::Inkling2CausalComputeAccel;
    use crate::inkling2_group_quant::{Inkling2ExpertQuantFormat, Inkling2PackedExpertSlab};
    use crate::inkling2_native_bridge::Inkling2WorkingWeights;

    #[inline]
    fn f32_to_bf16_rne(v: f32) -> u16 {
        let bits = v.to_bits();
        if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            return ((bits >> 16) as u16) | 0x0040;
        }
        let lsb = (bits >> 16) & 1;
        let rounding_bias = 0x7FFF_u32 + lsb;
        (bits.wrapping_add(rounding_bias) >> 16) as u16
    }

    struct Bf16ResidentMat {
        buf: Ds41SharedBuffer,
        rows: usize,
        cols: usize,
    }

    impl Bf16ResidentMat {
        fn upload_f32(w: &[f32], rows: usize, cols: usize) -> CoreResult<Self> {
            let expected = rows
                .checked_mul(cols)
                .ok_or(CoreError::InvalidLayout("Metal BF16 matrix size overflow"))?;
            if w.len() != expected {
                return Err(CoreError::InvalidLayout(
                    "Metal BF16 matrix length mismatch",
                ));
            }
            let bf16: Vec<u16> = w.iter().copied().map(f32_to_bf16_rne).collect();
            let buf = Ds41SharedBuffer::from_u16_slice(&bf16)?;
            Ok(Self { buf, rows, cols })
        }

        #[inline]
        fn as_tuple(&self) -> (&Ds41SharedBuffer, usize, usize) {
            (&self.buf, self.rows, self.cols)
        }
    }

    struct MetalLayerResident {
        wq: Bf16ResidentMat,
        wk: Bf16ResidentMat,
        wv: Bf16ResidentMat,
        wo: Bf16ResidentMat,
        sink: Bf16ResidentMat,
        rel: Option<Bf16ResidentMat>,
        gate: Option<Bf16ResidentMat>,
        router: Bf16ResidentMat,
        w13_packed: Arc<Ds41SharedBuffer>,
        w13_scales: Arc<Ds41SharedBuffer>,
        w13_exp_bytes: u64,
        w13_exp_groups: u64,
        w2_packed: Arc<Ds41SharedBuffer>,
        w2_scales: Arc<Ds41SharedBuffer>,
        w2_exp_bytes: u64,
        w2_exp_groups: u64,
        expert_bits: u32,
    }

    struct MetalLoopCtrlResident {
        down: Bf16ResidentMat,
        gain: Bf16ResidentMat,
        forget: Bf16ResidentMat,
    }

    /// Apple Silicon Metal GPU-resident causal & Loop-1 accelerator for `Inkling2FusedRuntime`.
    pub struct MetalInkling2CausalResident {
        exec: MetalInkling2CausalExec,
        layers: Vec<MetalLayerResident>,
        loop_ctrls: Vec<[MetalLoopCtrlResident; 4]>,
        lm_head: Bf16ResidentMat,
        hidden_size: usize,
        intermediate_size: usize,
    }

    impl MetalInkling2CausalResident {
        /// Uploads dense layer projections, cross-pass controllers, and LM-head into UMA Metal
        /// `MTLBuffer`s and promotes packed per-group-32 MoE slabs into zero-copy shared UMA
        /// `MTLBuffer`s in place (dropping duplicate CPU `Vec`s layer-by-layer so RAM stays flat).
        pub(crate) fn try_build_in_place(
            weights: &mut Inkling2WorkingWeights,
        ) -> CoreResult<Option<Self>> {
            if std::env::var("TV_INKLING2_CAUSAL_FORCE_CPU")
                .ok()
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            {
                return Ok(None);
            }
            if gpu_ds41_recommended_working_set_bytes().is_none() {
                return Ok(None);
            }

            let spec = &weights.spec;
            let h = spec.hidden_size;
            let q_dim = spec.q_dim();
            let kv_dim = spec.kv_dim();
            let n_head = spec.num_attention_heads;
            let d_rel = weights.causal_global.relative_length.max(1);
            let n_exp = spec.n_routed_experts;
            let max_top_k = spec.num_experts_per_tok.min(n_exp).max(1);
            let inter = spec.intermediate_size;
            let vocab = spec.vocab_size;

            let exec = MetalInkling2CausalExec::try_new(
                h, q_dim, kv_dim, n_head, d_rel, inter, max_top_k, vocab,
            )?;

            let n_threads = std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(4);
            let fallback_fmt = Inkling2ExpertQuantFormat::default_from_env();

            let mut layers = Vec::with_capacity(weights.layers.len());
            for l in &mut weights.layers {
                let rel = match l.causal.attn_rel_proj.as_deref() {
                    Some(r) => Some(Bf16ResidentMat::upload_f32(r, n_head * d_rel, h)?),
                    None => None,
                };
                let gate = match l.causal.attn_gate_proj.as_deref() {
                    Some(g) => Some(Bf16ResidentMat::upload_f32(g, q_dim, h)?),
                    None => None,
                };
                if l.packed_w13.is_none() {
                    let s13 = Inkling2PackedExpertSlab::pack_from_f32_experts(
                        &l.experts_w13,
                        2 * inter,
                        h,
                        fallback_fmt,
                        n_threads,
                    )?;
                    l.packed_w13 = Some(s13);
                }
                if l.packed_w2.is_none() {
                    let s2 = Inkling2PackedExpertSlab::pack_from_f32_experts(
                        &l.experts_w2,
                        h,
                        inter,
                        fallback_fmt,
                        n_threads,
                    )?;
                    l.packed_w2 = Some(s2);
                }
                let s13 = l
                    .packed_w13
                    .as_mut()
                    .ok_or(CoreError::InvalidLayout("missing packed_w13 slab"))?;
                let expert_bits = u32::from(s13.format.bits());
                let w13_exp_bytes = s13.expert_packed_bytes as u64;
                let w13_exp_groups = s13.expert_groups as u64;
                let (w13_packed, w13_scales) = s13.promote_to_metal_shared()?;

                let s2 = l
                    .packed_w2
                    .as_mut()
                    .ok_or(CoreError::InvalidLayout("missing packed_w2 slab"))?;
                if u32::from(s2.format.bits()) != expert_bits {
                    return Err(CoreError::InvalidLayout(
                        "Metal MoE w13/w2 expert_bits mismatch",
                    ));
                }
                let w2_exp_bytes = s2.expert_packed_bytes as u64;
                let w2_exp_groups = s2.expert_groups as u64;
                let (w2_packed, w2_scales) = s2.promote_to_metal_shared()?;

                layers.push(MetalLayerResident {
                    wq: Bf16ResidentMat::upload_f32(&l.wq_du, q_dim, h)?,
                    wk: Bf16ResidentMat::upload_f32(&l.wk_dv, kv_dim, h)?,
                    wv: Bf16ResidentMat::upload_f32(&l.wv_dv, kv_dim, h)?,
                    wo: Bf16ResidentMat::upload_f32(&l.wo_ud, h, q_dim)?,
                    sink: Bf16ResidentMat::upload_f32(&l.causal.attn_sink_proj, n_head, h)?,
                    rel,
                    gate,
                    router: Bf16ResidentMat::upload_f32(&l.router_weight, n_exp, h)?,
                    w13_packed,
                    w13_scales,
                    w13_exp_bytes,
                    w13_exp_groups,
                    w2_packed,
                    w2_scales,
                    w2_exp_bytes,
                    w2_exp_groups,
                    expert_bits,
                });
            }

            let mut loop_ctrls = Vec::with_capacity(weights.causal_global.loop_layers.len());
            for lw in &weights.causal_global.loop_layers {
                let mut arr = Vec::with_capacity(4);
                for c in &lw.ctrls {
                    arr.push(MetalLoopCtrlResident {
                        down: Bf16ResidentMat::upload_f32(&c.ctrl_down, c.rank, 2 * h)?,
                        gain: Bf16ResidentMat::upload_f32(&c.ctrl_gain, h, c.rank)?,
                        forget: Bf16ResidentMat::upload_f32(&c.ctrl_forget, h, c.rank)?,
                    });
                }
                let [c0, c1, c2, c3]: [MetalLoopCtrlResident; 4] = arr
                    .try_into()
                    .map_err(|_| CoreError::InvalidLayout("loop controller slot count != 4"))?;
                loop_ctrls.push([c0, c1, c2, c3]);
            }

            let lm_head = Bf16ResidentMat::upload_f32(&weights.lm_head, vocab, h)?;
            Ok(Some(Self {
                exec,
                layers,
                loop_ctrls,
                lm_head,
                hidden_size: h,
                intermediate_size: inter,
            }))
        }
    }

    impl Inkling2CausalComputeAccel for MetalInkling2CausalResident {
        fn device_label(&self) -> &'static str {
            "metal-resident"
        }

        fn project_attn_inputs(
            &mut self,
            layer_idx: usize,
            q_in: &[f32],
            k_in: &[f32],
            v_in: &[f32],
        ) -> CoreResult<(
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            Option<Vec<f32>>,
            Option<Vec<f32>>,
        )> {
            let l = self
                .layers
                .get(layer_idx)
                .ok_or(CoreError::InvalidLayout("Metal layer_idx out of bounds"))?;
            let out = self.exec.batch_project_attn_inputs(
                l.wq.as_tuple(),
                l.wk.as_tuple(),
                l.wv.as_tuple(),
                l.sink.as_tuple(),
                l.rel.as_ref().map(Bf16ResidentMat::as_tuple),
                l.gate.as_ref().map(Bf16ResidentMat::as_tuple),
                q_in,
                k_in,
                v_in,
            )?;
            Ok((out.q, out.k, out.v, out.sink, out.rel, out.gate))
        }

        fn project_wo(&mut self, layer_idx: usize, attn_out: &[f32]) -> CoreResult<Vec<f32>> {
            let l = self
                .layers
                .get(layer_idx)
                .ok_or(CoreError::InvalidLayout("Metal layer_idx out of bounds"))?;
            self.exec
                .gemv_bf16(&l.wo.buf, l.wo.rows, l.wo.cols, attn_out)
        }

        fn project_router(&mut self, layer_idx: usize, ffn_normed: &[f32]) -> CoreResult<Vec<f32>> {
            let l = self
                .layers
                .get(layer_idx)
                .ok_or(CoreError::InvalidLayout("Metal layer_idx out of bounds"))?;
            self.exec
                .gemv_bf16(&l.router.buf, l.router.rows, l.router.cols, ffn_normed)
        }

        fn run_moe_2bit_situ(
            &mut self,
            layer_idx: usize,
            x: &[f32],
            exp_ids: &[usize],
            exp_weights: &[f32],
            situ_beta: f32,
            situ_linear_beta: f32,
        ) -> CoreResult<Vec<f32>> {
            let l = self.layers.get(layer_idx).ok_or(CoreError::InvalidLayout(
                "Metal MoE layer_idx out of bounds",
            ))?;
            let ids_u32: Vec<u32> = exp_ids.iter().map(|&id| id as u32).collect();
            self.exec.batch_run_moe_g32_situ(
                &l.w13_packed,
                &l.w13_scales,
                l.w13_exp_bytes,
                l.w13_exp_groups,
                &l.w2_packed,
                &l.w2_scales,
                l.w2_exp_bytes,
                l.w2_exp_groups,
                l.expert_bits,
                self.hidden_size,
                self.intermediate_size,
                x,
                &ids_u32,
                exp_weights,
                situ_beta,
                situ_linear_beta,
            )
        }

        fn run_loop_controller(
            &mut self,
            core_idx: usize,
            slot: usize,
            gate_in_2h: &[f32],
        ) -> CoreResult<(Vec<f32>, Vec<f32>)> {
            let ctrls = self
                .loop_ctrls
                .get(core_idx)
                .ok_or(CoreError::InvalidLayout(
                    "Metal loop controller core_idx out of bounds",
                ))?;
            let c = ctrls
                .get(slot)
                .ok_or(CoreError::InvalidLayout("Metal loop controller slot >= 4"))?;
            self.exec.batch_run_loop_controller(
                c.down.as_tuple(),
                c.gain.as_tuple(),
                c.forget.as_tuple(),
                gate_in_2h,
            )
        }

        fn project_lm_head(&mut self, final_hidden: &[f32]) -> CoreResult<Vec<f32>> {
            self.exec.gemv_bf16(
                &self.lm_head.buf,
                self.lm_head.rows,
                self.lm_head.cols,
                final_hidden,
            )
        }
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub use imp::MetalInkling2CausalResident;
