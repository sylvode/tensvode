//! Apple Silicon Metal GPU-resident accelerator bridge for `Inkling2CausalDecodeSession`.
//!
//! Keeps all physical layers' BF16 attention/router/controller weights and BF16 LM-head resident
//! in zero-copy UMA `MTLBuffer` (`StorageModeShared`) allocations via `tensvode-metal-core`,
//! dispatching Loop-1 hidden extraction and full 48-effective-layer causal decode on Apple GPU
//! with fail-closed error propagation and zero silent CPU fallback.

#[cfg(all(feature = "metal", target_os = "macos"))]
mod imp {
    use std::sync::Arc;

    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_metal_core::{
        Ds41ResidentLinearRef, Ds41SharedBuffer, gpu_ds41_recommended_working_set_bytes,
        gpu_ds41_resident_gemv,
    };

    use crate::inkling2_fused_decode::{Inkling2CausalComputeAccel, run_situ_moe_experts};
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
            let mut bytes = Vec::with_capacity(expected * 2);
            for &v in w {
                bytes.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
            }
            let buf = Ds41SharedBuffer::from_bytes(&bytes)?;
            Ok(Self { buf, rows, cols })
        }

        fn gemv(&self, x: &[f32]) -> CoreResult<Vec<f32>> {
            gpu_ds41_resident_gemv(
                Ds41ResidentLinearRef::Bf16 {
                    data: &self.buf,
                    rows: self.rows,
                    cols: self.cols,
                },
                x,
                false,
            )
        }
    }

    struct MetalLayerResident {
        wq: Bf16ResidentMat,
        wk: Bf16ResidentMat,
        wv: Bf16ResidentMat,
        wo: Bf16ResidentMat,
        sink: Bf16ResidentMat,
        gate: Option<Bf16ResidentMat>,
        rel: Option<Bf16ResidentMat>,
        router: Bf16ResidentMat,
    }

    struct MetalLoopCtrlResident {
        down: Bf16ResidentMat,
        gain: Bf16ResidentMat,
        forget: Bf16ResidentMat,
    }

    /// Apple Silicon Metal GPU-resident causal & Loop-1 accelerator for `Inkling2FusedRuntime`.
    pub struct MetalInkling2CausalResident {
        weights: Arc<Inkling2WorkingWeights>,
        layers: Vec<MetalLayerResident>,
        loop_ctrls: Vec<[MetalLoopCtrlResident; 4]>,
        lm_head: Bf16ResidentMat,
        hidden_size: usize,
        intermediate_size: usize,
    }

    impl MetalInkling2CausalResident {
        /// Uploads dense layer projections, cross-pass controllers, and LM-head into UMA Metal
        /// `MTLBuffer`s when a live Apple Silicon Metal GPU is available.
        pub(crate) fn try_build(weights: Arc<Inkling2WorkingWeights>) -> CoreResult<Option<Self>> {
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
            let inter = spec.intermediate_size;
            let vocab = spec.vocab_size;

            let mut layers = Vec::with_capacity(weights.layers.len());
            for l in &weights.layers {
                let gate = match l.causal.attn_gate_proj.as_deref() {
                    Some(g) => Some(Bf16ResidentMat::upload_f32(g, q_dim, h)?),
                    None => None,
                };
                let rel = match l.causal.attn_rel_proj.as_deref() {
                    Some(r) => Some(Bf16ResidentMat::upload_f32(r, n_head * d_rel, h)?),
                    None => None,
                };
                layers.push(MetalLayerResident {
                    wq: Bf16ResidentMat::upload_f32(&l.wq_du, q_dim, h)?,
                    wk: Bf16ResidentMat::upload_f32(&l.wk_dv, kv_dim, h)?,
                    wv: Bf16ResidentMat::upload_f32(&l.wv_dv, kv_dim, h)?,
                    wo: Bf16ResidentMat::upload_f32(&l.wo_ud, h, q_dim)?,
                    sink: Bf16ResidentMat::upload_f32(&l.causal.attn_sink_proj, n_head, h)?,
                    gate,
                    rel,
                    router: Bf16ResidentMat::upload_f32(&l.router_weight, n_exp, h)?,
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
                weights,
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
            let q = l.wq.gemv(q_in)?;
            let k = l.wk.gemv(k_in)?;
            let v = l.wv.gemv(v_in)?;
            let sink = l.sink.gemv(q_in)?;
            let gate = match l.gate.as_ref() {
                Some(g) => Some(g.gemv(q_in)?),
                None => None,
            };
            let rel = match l.rel.as_ref() {
                Some(r) => Some(r.gemv(q_in)?),
                None => None,
            };
            Ok((q, k, v, sink, gate, rel))
        }

        fn project_wo(&mut self, layer_idx: usize, attn_out: &[f32]) -> CoreResult<Vec<f32>> {
            let l = self
                .layers
                .get(layer_idx)
                .ok_or(CoreError::InvalidLayout("Metal layer_idx out of bounds"))?;
            l.wo.gemv(attn_out)
        }

        fn project_router(&mut self, layer_idx: usize, ffn_normed: &[f32]) -> CoreResult<Vec<f32>> {
            let l = self
                .layers
                .get(layer_idx)
                .ok_or(CoreError::InvalidLayout("Metal layer_idx out of bounds"))?;
            l.router.gemv(ffn_normed)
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
            let layer = self
                .weights
                .layers
                .get(layer_idx)
                .ok_or(CoreError::InvalidLayout(
                    "Metal MoE layer_idx out of bounds",
                ))?;
            Ok(run_situ_moe_experts(
                layer,
                x,
                exp_ids,
                exp_weights,
                self.hidden_size,
                self.intermediate_size,
                situ_beta,
                situ_linear_beta,
            ))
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
            let mid = c.down.gemv(gate_in_2h)?;
            let gain = c.gain.gemv(&mid)?;
            let forget = c.forget.gemv(&mid)?;
            Ok((gain, forget))
        }

        fn project_lm_head(&mut self, final_hidden: &[f32]) -> CoreResult<Vec<f32>> {
            self.lm_head.gemv(final_hidden)
        }
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub use imp::MetalInkling2CausalResident;
