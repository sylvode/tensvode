//! Parallel residual bridge `JamResidualPredictor` (`D06`) and transactional atomic
//! `tv-jev-jam-composite/v1` release layout (`D02`, `D09`).
//!
//! Parallel residual equations (`D06` §6.2):
//!   `b_i     = Wz * z_t + Wa * a_i + b`
//!   `x_t     = P_in(z_t)`
//!   `delta_i = JAM_World_delta(x_<=t, past_executed, P_cond(a_i), clock)`
//!   `y_i     = b_i + g * (U * V * delta_i + c)`  (`z_t` is NEVER added a second time!)
//!
//! Serving release directory layout (`D02`):
//! ```text
//! release/<immutable-id>/
//!   composite.json                   # tv-jev-jam-composite/v1
//!   jev/                             # strictly validated complete v3 linear baseline
//!   jam/predictor.json               # tv-jam-predictor/v1
//!   jam/predictor.safetensors
//!   jam/tensor_index.json
//!   adapters/bridge.safetensors      # P_in, P_cond, U, V, c, g
//!   adapters/lora.safetensors        # optional, bound to base predictor SHA-256
//!   calibration.json
//!   provenance.json
//!   checksums.sha256
//! current -> release/<immutable-id>  # switched atomically only after full verification + probe
//! ```

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use safetensors::tensor::{Dtype, TensorView};
use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_safetensors::ParsedSafeTensors;
use tensvode_model_head::{
    CandidateBinding, CausalHistory, ForecastHeadV3, GatedBridgeBackward, GatedLowRankBridgeKernel,
    PredictorExecutionReceipt, Successor, SuccessorPredictor, export_head_bundle_to_readout_dir,
    import_readout_dir_to_head_bundle, load_head_bundle_dir, save_head_bundle_dir,
    validate_candidate_bindings,
};
use tensvode_model_ir::{
    ClockProfileSpec, ObservationSiteContract, TV_JEV_JAM_COMPOSITE_SCHEMA_V1,
    reject_duplicate_json_keys, sha256_hex,
};

pub use crate::full_adjoints::{JamWindowBackwardInput, JamWindowBackwardOutput};
use crate::jam_bundle::{
    JamStandaloneBundle, PREDICTOR_MANIFEST_FILE, PREDICTOR_SAFETENSORS_FILE,
    PREDICTOR_TENSOR_INDEX_FILE, validate_bundle_member_no_symlink, write_sync,
};
use crate::jam_lora_backward::{JamAttentionLora, JamLoraGradients};
use crate::jam_predictor::{JamSharedCausalPredictor, JamWorldCondition, cpu_linear_rows};

/// Adapters connecting JEV latent space (`d`) and candidate action space (`a`) to JAM (`384`).
#[derive(Clone, Debug, PartialEq)]
pub struct JamCompositeAdapterWeights {
    pub jev_latent_dim: usize,
    pub action_dim: usize,
    pub jam_dim: usize,
    pub p_in_weight: Vec<f32>,            // [384, d]
    pub p_in_bias: Vec<f32>,              // [384]
    pub p_cond_weight: Vec<f32>,          // [384, a]
    pub p_cond_bias: Vec<f32>,            // [384]
    pub bridge: GatedLowRankBridgeKernel, // dst = d, src = 384, rank = r (default 16)
}

/// Gradients for [`JamCompositeAdapterWeights`] computed during `S1`/`S2` training.
#[derive(Clone, Debug)]
pub struct JamAdapterGradients {
    pub d_p_in_weight: Vec<f32>,
    pub d_p_in_bias: Vec<f32>,
    pub d_p_cond_weight: Vec<f32>,
    pub d_p_cond_bias: Vec<f32>,
    pub bridge_bwd: GatedBridgeBackward,
    pub lora_grads: JamLoraGradients,
    /// Analytical gradient wrt `z_t` (`b_i` linear branch + `P_in` JAM branch).
    pub d_z_t: Vec<f32>,
}

impl JamCompositeAdapterWeights {
    pub fn try_new_seeded(
        jev_latent_dim: usize,
        action_dim: usize,
        bridge_rank: usize,
        seed: u64,
    ) -> CoreResult<Self> {
        Self::try_new_seeded_with_jam_dim(jev_latent_dim, action_dim, 384, bridge_rank, seed)
    }

    pub fn try_new_seeded_with_jam_dim(
        jev_latent_dim: usize,
        action_dim: usize,
        jam_dim: usize,
        bridge_rank: usize,
        seed: u64,
    ) -> CoreResult<Self> {
        if jev_latent_dim == 0 || action_dim == 0 || jam_dim == 0 || bridge_rank == 0 {
            return Err(CoreError::InvalidLayout(
                "JamCompositeAdapterWeights requires positive dimensions",
            ));
        }
        let mut rng = seed ^ 0x4A41_4D5F_4252_4944;
        let mut draw = |scale: f32| -> f32 {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((rng >> 33) as f32 / (u32::MAX >> 1) as f32) - 1.0;
            u * scale
        };
        let s_in = 1.0_f32 / (jev_latent_dim as f32).sqrt() * 0.25;
        let s_cond = 1.0_f32 / (action_dim as f32).sqrt() * 0.25;
        let p_in_weight = (0..(jam_dim * jev_latent_dim))
            .map(|_| draw(s_in))
            .collect();
        let p_in_bias = vec![0.0_f32; jam_dim];
        let p_cond_weight = (0..(jam_dim * action_dim)).map(|_| draw(s_cond)).collect();
        let p_cond_bias = vec![0.0_f32; jam_dim];
        let bridge = GatedLowRankBridgeKernel::try_new_zero_gate(
            jam_dim,
            jev_latent_dim,
            bridge_rank,
            seed.wrapping_add(97),
        )?;
        Ok(Self {
            jev_latent_dim,
            action_dim,
            jam_dim,
            p_in_weight,
            p_in_bias,
            p_cond_weight,
            p_cond_bias,
            bridge,
        })
    }

    pub fn validate(&self) -> CoreResult<()> {
        if self.jam_dim == 0
            || self.jev_latent_dim == 0
            || self.action_dim == 0
            || self.p_in_weight.len() != self.jam_dim * self.jev_latent_dim
            || self.p_in_bias.len() != self.jam_dim
            || self.p_cond_weight.len() != self.jam_dim * self.action_dim
            || self.p_cond_bias.len() != self.jam_dim
            || self.bridge.src_dim != self.jam_dim
            || self.bridge.dst_dim != self.jev_latent_dim
        {
            return Err(CoreError::InvalidLayout(
                "JamCompositeAdapterWeights shape mismatch",
            ));
        }
        if self
            .p_in_weight
            .iter()
            .chain(&self.p_in_bias)
            .chain(&self.p_cond_weight)
            .chain(&self.p_cond_bias)
            .any(|v| !v.is_finite())
        {
            return Err(CoreError::NumericalFault(
                "JamCompositeAdapterWeights contains non-finite value",
            ));
        }
        self.bridge.validate()
    }

    pub fn project_state(&self, z: &[f32]) -> Vec<f32> {
        cpu_linear_rows(
            z,
            1,
            self.jev_latent_dim,
            &self.p_in_weight,
            Some(&self.p_in_bias),
            self.jam_dim,
        )
    }

    pub fn project_condition(&self, a: &[f32]) -> Vec<f32> {
        cpu_linear_rows(
            a,
            1,
            self.action_dim,
            &self.p_cond_weight,
            Some(&self.p_cond_bias),
            self.jam_dim,
        )
    }

    pub fn save_safetensors(&self, path: &Path) -> CoreResult<String> {
        self.validate()?;
        let items: [(&str, Vec<usize>, &[f32]); 8] = [
            (
                "p_in.weight",
                vec![self.jam_dim, self.jev_latent_dim],
                &self.p_in_weight,
            ),
            ("p_in.bias", vec![self.jam_dim], &self.p_in_bias),
            (
                "p_cond.weight",
                vec![self.jam_dim, self.action_dim],
                &self.p_cond_weight,
            ),
            ("p_cond.bias", vec![self.jam_dim], &self.p_cond_bias),
            (
                "bridge.u",
                vec![self.jev_latent_dim, self.bridge.rank],
                &self.bridge.u_mat,
            ),
            (
                "bridge.v",
                vec![self.bridge.rank, self.jam_dim],
                &self.bridge.v_mat,
            ),
            ("bridge.bias", vec![self.jev_latent_dim], &self.bridge.bias),
            (
                "bridge.gate",
                vec![1],
                std::slice::from_ref(&self.bridge.gate),
            ),
        ];
        let mut bufs: Vec<(&str, Vec<usize>, Vec<u8>)> = Vec::with_capacity(items.len());
        for (name, shape, slice) in items {
            let mut b = Vec::with_capacity(slice.len() * 4);
            for &v in slice {
                b.extend_from_slice(&v.to_le_bytes());
            }
            bufs.push((name, shape, b));
        }
        bufs.sort_by(|a, b| a.0.cmp(b.0));
        let mut views = Vec::with_capacity(bufs.len());
        for (name, shape, b) in &bufs {
            views.push((
                *name,
                TensorView::new(Dtype::F32, shape.clone(), b)
                    .map_err(|_| CoreError::InvalidLayout("bridge TensorView failed"))?,
            ));
        }
        let bytes = safetensors::serialize(views, &None)
            .map_err(|_| CoreError::ArtifactCorrupted("bridge safetensors::serialize failed"))?;
        write_sync(path, &bytes)?;
        Ok(sha256_hex(&bytes))
    }

    pub fn load_safetensors(path: &Path) -> CoreResult<Self> {
        let bytes = fs::read(path)
            .map_err(|e| CoreError::IoError(format!("read {}: {e}", path.display())))?;
        let parsed = ParsedSafeTensors::parse_and_validate(&bytes)?;
        if parsed.entries.len() != 8 {
            return Err(CoreError::ArtifactVerify(
                "adapters/bridge.safetensors must contain exact 8 adapter tensors",
            ));
        }
        let pin_e = parsed
            .entries
            .get("p_in.weight")
            .ok_or(CoreError::ArtifactVerify("missing p_in.weight"))?;
        let pcond_e = parsed
            .entries
            .get("p_cond.weight")
            .ok_or(CoreError::ArtifactVerify("missing p_cond.weight"))?;
        let bu_e = parsed
            .entries
            .get("bridge.u")
            .ok_or(CoreError::ArtifactVerify("missing bridge.u"))?;
        let pin_dims = pin_e.shape.as_slice();
        let pcond_dims = pcond_e.shape.as_slice();
        let bu_dims = bu_e.shape.as_slice();
        if pin_dims.len() != 2 || pcond_dims.len() != 2 || bu_dims.len() != 2 {
            return Err(CoreError::InvalidLayout("invalid bridge matrix rank"));
        }
        let jam_dim = pin_dims[0];
        let jev_latent_dim = pin_dims[1];
        let action_dim = pcond_dims[1];
        let rank = bu_dims[1];
        let gate_vec = parsed.tensor_f32_slice(&bytes, "bridge.gate")?;
        if gate_vec.len() != 1 {
            return Err(CoreError::InvalidLayout("bridge.gate must be [1]"));
        }
        let out = Self {
            jev_latent_dim,
            action_dim,
            jam_dim,
            p_in_weight: parsed.tensor_f32_slice(&bytes, "p_in.weight")?,
            p_in_bias: parsed.tensor_f32_slice(&bytes, "p_in.bias")?,
            p_cond_weight: parsed.tensor_f32_slice(&bytes, "p_cond.weight")?,
            p_cond_bias: parsed.tensor_f32_slice(&bytes, "p_cond.bias")?,
            bridge: GatedLowRankBridgeKernel {
                src_dim: jam_dim,
                dst_dim: jev_latent_dim,
                rank,
                u_mat: parsed.tensor_f32_slice(&bytes, "bridge.u")?,
                v_mat: parsed.tensor_f32_slice(&bytes, "bridge.v")?,
                bias: parsed.tensor_f32_slice(&bytes, "bridge.bias")?,
                gate: gate_vec[0],
            },
        };
        out.validate()?;
        Ok(out)
    }
}

/// Runtime parallel residual predictor combining JEV v3 linear baseline + JAM World delta (`D06`).
#[derive(Clone, Debug)]
pub struct JamResidualPredictor {
    pub jev_head: ForecastHeadV3,
    pub jam: Arc<JamSharedCausalPredictor>,
    pub adapters: JamCompositeAdapterWeights,
    pub lora: Option<JamAttentionLora>,
    pub artifact_digest: String,
    pub feature_contract: ObservationSiteContract,
    pub jam_branch_enabled: bool,
    /// Maximum candidates evaluated per micro-batch (`>= 1`, preserves `17+` order/chunk equivalence!).
    pub candidate_chunk_size: usize,
    invocation_counter: Arc<AtomicUsize>,
}

impl JamResidualPredictor {
    pub fn try_new(
        jev_head: ForecastHeadV3,
        jam: Arc<JamSharedCausalPredictor>,
        adapters: JamCompositeAdapterWeights,
        lora: Option<JamAttentionLora>,
        artifact_digest: impl Into<String>,
        feature_contract: ObservationSiteContract,
    ) -> CoreResult<Self> {
        jev_head.validate()?;
        adapters.validate()?;
        feature_contract.validate()?;
        if jev_head.latent_dim != adapters.jev_latent_dim
            || jev_head.action_dim != adapters.action_dim
            || jev_head.hidden_dim != feature_contract.hidden_dim
            || adapters.jam_dim != jam.config.dim
        {
            return Err(CoreError::InvalidLayout(
                "JamResidualPredictor JEV/adapter/JAM/feature_contract dimension mismatch (cross-profile 384-D vs 768-D mount rejected)",
            ));
        }
        if let Some(ref l) = lora {
            l.validate_against_base(&jam.container_sha256)?;
        }
        Ok(Self {
            jev_head,
            jam,
            adapters,
            lora,
            artifact_digest: artifact_digest.into(),
            feature_contract,
            jam_branch_enabled: true,
            candidate_chunk_size: 8,
            invocation_counter: Arc::new(AtomicUsize::new(0)),
        })
    }

    #[must_use]
    pub fn total_jam_invocations(&self) -> usize {
        self.invocation_counter.load(Ordering::Acquire)
    }

    /// Evaluates one candidate in training mode (NEVER short-circuiting at `g == 0.0` so `dL/dg != 0`!)
    /// and computes exact analytical gradients wrt `P_in`, `P_cond`, `U`, `V`, `c`, `g`, `lora`, and `z_t`.
    pub fn forward_backward_candidate_train(
        &self,
        history: &CausalHistory,
        candidate: &CandidateBinding,
        d_next_jev: &[f32],
    ) -> CoreResult<(Vec<f32>, JamAdapterGradients)> {
        history.validate()?;
        let d = self.jev_head.latent_dim;
        let a = self.jev_head.action_dim;
        let jam_d = self.adapters.jam_dim;
        if history.current_z_t.len() != d
            || candidate.semantic_vector.len() != a
            || d_next_jev.len() != d
        {
            return Err(CoreError::InvalidLayout(
                "forward_backward_candidate_train dimension mismatch",
            ));
        }
        let b_i = self
            .jev_head
            .predictor
            .predict_latent(&history.current_z_t, &candidate.semantic_vector)?;

        let prior_len = history.prior_z_states.len();
        let total_t = prior_len + 1;
        let step_dt = history.clock_profile.step_seconds;

        let mut x_seq = Vec::with_capacity(total_t * jam_d);
        let mut cond_tok = Vec::with_capacity(total_t * jam_d);
        let mut cond_mask = Vec::with_capacity(total_t);
        let mut cond_time = Vec::with_capacity(total_t);

        for idx in 0..prior_len {
            x_seq.extend_from_slice(&self.adapters.project_state(&history.prior_z_states[idx]));
            let pa = &history.past_executed_actions[idx];
            if pa.semantic_vector.len() != a {
                return Err(CoreError::InvalidLayout(
                    "past_executed_action semantic_vector width mismatch",
                ));
            }
            cond_tok.extend_from_slice(&self.adapters.project_condition(&pa.semantic_vector));
            cond_mask.push(true);
            cond_time.push(pa.planned_duration_s);
        }
        x_seq.extend_from_slice(&self.adapters.project_state(&history.current_z_t));
        cond_tok.extend_from_slice(&self.adapters.project_condition(&candidate.semantic_vector));
        cond_mask.push(true);
        cond_time.push(step_dt);

        // Compute forward delta_x_i first so bridge backward gets exact delta_x_i even at g == 0.
        let world_cond = JamWorldCondition::PreProjectedTokens384 {
            tokens: &cond_tok,
            mask: &cond_mask,
            action_time: &cond_time,
            horizon: 1,
        };
        let world_fwd = self.jam.forward_world(
            &x_seq,
            1,
            total_t,
            &history.state_times_s,
            &history.state_valid,
            &history.episode_ids,
            &world_cond,
            self.lora.as_ref(),
        )?;
        let last_off = (total_t - 1) * jam_d;
        let delta_x_i = &world_fwd.delta[last_off..last_off + jam_d];

        let bridge_bwd = self
            .adapters
            .bridge
            .forward_train_and_backward(&b_i, delta_x_i, d_next_jev)?;

        let mut d_jam_delta = vec![0.0_f32; total_t * jam_d];
        d_jam_delta[last_off..last_off + jam_d].copy_from_slice(&bridge_bwd.d_source);

        let jam_bwd = self.jam.forward_backward_world(
            &x_seq,
            1,
            total_t,
            &history.state_times_s,
            &history.state_valid,
            &history.episode_ids,
            &world_cond,
            self.lora.as_ref(),
            &d_jam_delta,
        )?;

        // Accumulate gradients into P_in (`[384, d]`, `[384]`) across all history frames `0..total_t`
        let mut d_p_in_weight = vec![0.0_f32; jam_d * d];
        let mut d_p_in_bias = vec![0.0_f32; jam_d];
        for tau in 0..total_t {
            let z_tau = if tau < prior_len {
                &history.prior_z_states[tau]
            } else {
                &history.current_z_t
            };
            let dx_tau = &jam_bwd.d_seq[tau * jam_d..(tau + 1) * jam_d];
            for o in 0..jam_d {
                let g = f64::from(dx_tau[o]);
                d_p_in_bias[o] = (f64::from(d_p_in_bias[o]) + g) as f32;
                for (j, &zj) in z_tau.iter().enumerate().take(d) {
                    let idx = o * d + j;
                    d_p_in_weight[idx] = (f64::from(d_p_in_weight[idx]) + g * f64::from(zj)) as f32;
                }
            }
        }

        // Accumulate gradients into P_cond (`[384, a]`, `[384]`) across past_executed + current candidate (`detach_actions = false`!)
        let mut d_p_cond_weight = vec![0.0_f32; jam_d * a];
        let mut d_p_cond_bias = vec![0.0_f32; jam_d];
        for tau in 0..total_t {
            let a_tau = if tau < prior_len {
                &history.past_executed_actions[tau].semantic_vector
            } else {
                &candidate.semantic_vector
            };
            let dc_tau = &jam_bwd.d_condition_input[tau * jam_d..(tau + 1) * jam_d];
            for o in 0..jam_d {
                let g = f64::from(dc_tau[o]);
                d_p_cond_bias[o] = (f64::from(d_p_cond_bias[o]) + g) as f32;
                for (j, &aj) in a_tau.iter().enumerate().take(a) {
                    let idx = o * a + j;
                    d_p_cond_weight[idx] =
                        (f64::from(d_p_cond_weight[idx]) + g * f64::from(aj)) as f32;
                }
            }
        }

        // d_z_t from linear branch (`Wz^T * d_base`) + JAM branch (`P_in^T * dx_t`)
        let mut d_z_t = vec![0.0_f32; d];
        let dx_last = &jam_bwd.d_seq[last_off..last_off + jam_d];
        for j in 0..d {
            let mut sum = 0.0_f64;
            for r in 0..d {
                sum += f64::from(self.jev_head.predictor.w_z[r * d + j])
                    * f64::from(bridge_bwd.d_base[r]);
            }
            for o in 0..jam_d {
                sum += f64::from(self.adapters.p_in_weight[o * d + j]) * f64::from(dx_last[o]);
            }
            d_z_t[j] = sum as f32;
        }

        let y_i = bridge_bwd.output.clone();
        Ok((
            y_i,
            JamAdapterGradients {
                d_p_in_weight,
                d_p_in_bias,
                d_p_cond_weight,
                d_p_cond_bias,
                bridge_bwd,
                lora_grads: jam_bwd.lora_grads,
                d_z_t,
            },
        ))
    }
}

impl SuccessorPredictor for JamResidualPredictor {
    fn backend_name(&self) -> &'static str {
        if self.jam_branch_enabled {
            "jev_v3_jam_residual"
        } else {
            "jev_v3_linear"
        }
    }

    fn predict_batch(
        &self,
        history: &CausalHistory,
        options: &[CandidateBinding],
    ) -> CoreResult<Vec<Successor>> {
        history.validate()?;
        let d = self.jev_head.latent_dim;
        let a = self.jev_head.action_dim;
        let jam_d = self.adapters.jam_dim;
        if history.current_z_t.len() != d {
            return Err(CoreError::InvalidLayout(
                "JamResidualPredictor history z_t dimension mismatch",
            ));
        }
        validate_candidate_bindings(options, a)?;

        // When JAM branch is explicitly disabled or inference gate is exact 0.0, return b_i bit-identically (`D06` §6.2).
        if !self.jam_branch_enabled || self.adapters.bridge.gate == 0.0 {
            let mut out = Vec::with_capacity(options.len());
            for cand in options {
                let b_i = self
                    .jev_head
                    .predictor
                    .predict_latent(&history.current_z_t, &cand.semantic_vector)?;
                out.push(Successor {
                    action_id: cand.action_id.clone(),
                    next_jev: b_i,
                    valid: true,
                    receipt: Some(PredictorExecutionReceipt {
                        backend_id: if self.jam_branch_enabled {
                            "jev_v3_jam_residual_zero_gate".to_string()
                        } else {
                            "jev_v3_linear".to_string()
                        },
                        predictor_digest: self.artifact_digest.clone(),
                        device: "cpu".to_string(),
                        invocations: 0,
                    }),
                });
            }
            return Ok(out);
        }

        // Shared read-only causal prefix `x_0..x_t` and past executed conditions `0..t-1`.
        let prior_len = history.prior_z_states.len();
        let total_t = prior_len + 1;
        let step_dt = history.clock_profile.step_seconds;

        let mut prefix_x = Vec::with_capacity(total_t * jam_d);
        let mut prefix_cond_tok = Vec::with_capacity(prior_len * jam_d);
        let mut prefix_cond_time = Vec::with_capacity(prior_len);
        for idx in 0..prior_len {
            prefix_x.extend_from_slice(&self.adapters.project_state(&history.prior_z_states[idx]));
            let pa = &history.past_executed_actions[idx];
            if pa.semantic_vector.len() != a {
                return Err(CoreError::InvalidLayout(
                    "past_executed_action width mismatch in JamResidualPredictor",
                ));
            }
            prefix_cond_tok
                .extend_from_slice(&self.adapters.project_condition(&pa.semantic_vector));
            prefix_cond_time.push(pa.planned_duration_s);
        }
        prefix_x.extend_from_slice(&self.adapters.project_state(&history.current_z_t));

        // Chunked batch execution across 17+ candidates: never drops tail candidates and is
        // strictly invariant to chunk size and candidate permutation (`D06` §6.1).
        let chunk_sz = self.candidate_chunk_size.max(1);
        let mut out = Vec::with_capacity(options.len());
        let dev_label = self
            .jam
            .backend
            .as_ref()
            .map_or("cpu", |b| b.device_name())
            .to_string();

        for chunk in options.chunks(chunk_sz) {
            let cb = chunk.len();
            let mut batch_seq = Vec::with_capacity(cb * total_t * jam_d);
            let mut batch_time = Vec::with_capacity(cb * total_t);
            let mut batch_valid = Vec::with_capacity(cb * total_t);
            let mut batch_ep = Vec::with_capacity(cb * total_t);
            let mut batch_cond_tok = Vec::with_capacity(cb * total_t * jam_d);
            let batch_cond_mask = vec![true; cb * total_t];
            let mut batch_cond_time = Vec::with_capacity(cb * total_t);

            for cand in chunk {
                batch_seq.extend_from_slice(&prefix_x);
                batch_time.extend_from_slice(&history.state_times_s);
                batch_valid.extend_from_slice(&history.state_valid);
                batch_ep.extend_from_slice(&history.episode_ids);

                batch_cond_tok.extend_from_slice(&prefix_cond_tok);
                batch_cond_tok
                    .extend_from_slice(&self.adapters.project_condition(&cand.semantic_vector));
                batch_cond_time.extend_from_slice(&prefix_cond_time);
                batch_cond_time.push(step_dt);
            }

            let world_cond = JamWorldCondition::PreProjectedTokens384 {
                tokens: &batch_cond_tok,
                mask: &batch_cond_mask,
                action_time: &batch_cond_time,
                horizon: 1,
            };
            let world_out = self.jam.forward_world(
                &batch_seq,
                cb,
                total_t,
                &batch_time,
                &batch_valid,
                &batch_ep,
                &world_cond,
                self.lora.as_ref(),
            )?;
            let _ = self.invocation_counter.fetch_add(cb, Ordering::AcqRel);

            for (ci, cand) in chunk.iter().enumerate() {
                let b_i = self
                    .jev_head
                    .predictor
                    .predict_latent(&history.current_z_t, &cand.semantic_vector)?;
                let last_idx = ci * total_t + (total_t - 1);
                let valid = world_out.valid_mask[last_idx];
                let delta_x_i = &world_out.delta[last_idx * jam_d..(last_idx + 1) * jam_d];
                let y_i = self.adapters.bridge.forward_infer(&b_i, delta_x_i)?;
                out.push(Successor {
                    action_id: cand.action_id.clone(),
                    next_jev: y_i,
                    valid,
                    receipt: Some(PredictorExecutionReceipt {
                        backend_id: "jev_v3_jam_residual".to_string(),
                        predictor_digest: self.artifact_digest.clone(),
                        device: dev_label.clone(),
                        invocations: 1,
                    }),
                });
            }
        }
        Ok(out)
    }
}

/// Top-level `composite.json` manifest for `tv-jev-jam-composite/v1` serving bundles (`D02`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompositeReleaseManifest {
    pub schema: String,
    pub release_id: String,
    pub training_stage: String,
    pub jev_dir: String,
    pub jam_predictor_manifest: String,
    pub jam_predictor_safetensors: String,
    pub jam_tensor_index: String,
    pub bridge_safetensors: String,
    pub lora_safetensors: Option<String>,
    pub calibration_file: String,
    pub provenance_file: String,
    pub checksums_file: String,
    pub default_jam_enabled: bool,
    pub allow_degrade_to_linear: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompositeCalibrationDoc {
    pub schema: String,
    pub calibration_temp: Option<f32>,
    pub calibration_split: String,
    pub sample_count: usize,
    pub ece: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompositeProvenanceDoc {
    pub schema: String,
    pub base_model_sha256: String,
    pub jam_source_ckpt_sha256: String,
    pub jam_predictor_container_sha256: String,
    pub feature_contract_json: String,
    pub feature_contract_digest: String,
    pub clock_profile: String,
    pub normalization_version: String,
    pub train_group_digest: String,
    pub val_group_digest: String,
    pub blind_test_group_digest: Option<String>,
}

/// Rejects serving directories containing any training-checkpoint artifacts (`D02`).
fn verify_no_checkpoint_leak_or_external_symlinks(dir: &Path) -> CoreResult<()> {
    fn walk(cur: &Path) -> CoreResult<()> {
        for entry in fs::read_dir(cur)
            .map_err(|e| CoreError::IoError(format!("readdir {}: {e}", cur.display())))?
        {
            let entry = entry.map_err(|e| CoreError::IoError(format!("dirent: {e}")))?;
            let path = entry.path();
            let meta = fs::symlink_metadata(&path)
                .map_err(|e| CoreError::IoError(format!("lstat {}: {e}", path.display())))?;
            if meta.file_type().is_symlink() {
                return Err(CoreError::ArtifactVerify(
                    "symlink inside tv-jev-jam-composite/v1 release bundle rejected",
                ));
            }
            let fname = entry.file_name();
            let name_s = fname.to_string_lossy().to_ascii_lowercase();
            if name_s.contains("optimizer")
                || name_s.contains("train_ckpt")
                || name_s.contains("rng_state")
                || name_s.ends_with(".ckpt")
            {
                return Err(CoreError::ArtifactVerify(
                    "training checkpoint/optimizer state forbidden inside serving composite bundle",
                ));
            }
            if meta.is_dir() {
                walk(&path)?;
            }
        }
        Ok(())
    }
    walk(dir)
}

/// Publishes an immutable `release/<immutable_id>` directory under `release_root` and atomically
/// updates `<release_root>/current` ONLY after `sync_all()`, full `checksums.sha256` verification,
/// strict reload, and fixed candidate fixture execution all succeed (`D02`).
///
/// Any failure cleans up the temporary staging directory and leaves prior `current` 100% intact.
#[allow(clippy::too_many_arguments)]
pub fn publish_composite_release_atomic(
    release_root: &Path,
    immutable_id: &str,
    training_stage: &str,
    predictor: &JamResidualPredictor,
    jam_source_bundle_dir: &Path,
    calibration: &CompositeCalibrationDoc,
    provenance: &CompositeProvenanceDoc,
    allow_degrade_to_linear: bool,
) -> CoreResult<(PathBuf, String)> {
    if immutable_id.trim().is_empty()
        || immutable_id.contains('/')
        || immutable_id.contains('\\')
        || immutable_id.contains("..")
    {
        return Err(CoreError::Config(
            "invalid immutable_id for composite release",
        ));
    }
    let releases_parent = release_root.join("release");
    fs::create_dir_all(&releases_parent)
        .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", releases_parent.display())))?;
    let final_dir = releases_parent.join(immutable_id);
    if final_dir.exists() {
        return Err(CoreError::Config(
            "immutable composite release directory already exists",
        ));
    }

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let staging = releases_parent.join(format!(
        ".staging_{immutable_id}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&staging)
        .map_err(|e| CoreError::IoError(format!("mkdir staging {}: {e}", staging.display())))?;

    let stage_outcome = (|| -> CoreResult<String> {
        let jev_dir = staging.join("jev");
        let jam_dir = staging.join("jam");
        let adapters_dir = staging.join("adapters");
        fs::create_dir_all(&jev_dir)
            .and_then(|()| fs::create_dir_all(&jam_dir))
            .and_then(|()| fs::create_dir_all(&adapters_dir))
            .map_err(|e| CoreError::IoError(format!("mkdir composite subdirs: {e}")))?;

        // 1. Write strictly validated JEV v3 linear baseline (both HeadBundle and readout)
        let jev_bundle = predictor.jev_head.to_head_bundle(
            format!("jev-v3-{immutable_id}"),
            &provenance.base_model_sha256,
            &provenance.feature_contract_digest,
            &provenance.feature_contract_digest,
            format!("composite_{training_stage}"),
        )?;
        jev_bundle.validate_strict(&provenance.base_model_sha256)?;
        let _ = save_head_bundle_dir(&jev_bundle, &jev_dir)?;
        let _ = export_head_bundle_to_readout_dir(&jev_bundle, &jev_dir)?;

        // 2. Copy verified standalone JAM predictor files (zero symlinks to parent!)
        let _ = JamStandaloneBundle::load_verified(jam_source_bundle_dir)?;
        for fname in [
            PREDICTOR_MANIFEST_FILE,
            PREDICTOR_SAFETENSORS_FILE,
            PREDICTOR_TENSOR_INDEX_FILE,
        ] {
            let src = validate_bundle_member_no_symlink(jam_source_bundle_dir, fname)?;
            let bytes = fs::read(&src)
                .map_err(|e| CoreError::IoError(format!("read {}: {e}", src.display())))?;
            write_sync(&jam_dir.join(fname), &bytes)?;
        }

        // 3. Write bridge & optional LoRA SafeTensors
        let _ = predictor
            .adapters
            .save_safetensors(&adapters_dir.join("bridge.safetensors"))?;
        let lora_rel = if let Some(ref lora) = predictor.lora {
            lora.validate_against_base(&predictor.jam.container_sha256)?;
            let _ = lora.save_safetensors(&adapters_dir.join("lora.safetensors"))?;
            Some("adapters/lora.safetensors".to_string())
        } else {
            None
        };

        // 4. Write calibration.json, provenance.json, composite.json
        let cal_json = serde_json::to_string_pretty(calibration)
            .map_err(|e| CoreError::IoError(format!("serialize calibration.json: {e}")))?;
        write_sync(&staging.join("calibration.json"), cal_json.as_bytes())?;

        let prov_json = serde_json::to_string_pretty(provenance)
            .map_err(|e| CoreError::IoError(format!("serialize provenance.json: {e}")))?;
        write_sync(&staging.join("provenance.json"), prov_json.as_bytes())?;

        let manifest = CompositeReleaseManifest {
            schema: TV_JEV_JAM_COMPOSITE_SCHEMA_V1.to_string(),
            release_id: immutable_id.to_string(),
            training_stage: training_stage.to_string(),
            jev_dir: "jev".to_string(),
            jam_predictor_manifest: "jam/predictor.json".to_string(),
            jam_predictor_safetensors: "jam/predictor.safetensors".to_string(),
            jam_tensor_index: "jam/tensor_index.json".to_string(),
            bridge_safetensors: "adapters/bridge.safetensors".to_string(),
            lora_safetensors: lora_rel.clone(),
            calibration_file: "calibration.json".to_string(),
            provenance_file: "provenance.json".to_string(),
            checksums_file: "checksums.sha256".to_string(),
            default_jam_enabled: predictor.jam_branch_enabled,
            allow_degrade_to_linear,
        };
        let comp_json = serde_json::to_string_pretty(&manifest)
            .map_err(|e| CoreError::IoError(format!("serialize composite.json: {e}")))?;
        write_sync(&staging.join("composite.json"), comp_json.as_bytes())?;

        // 5. Compute full `checksums.sha256` over every relative member file
        let mut tracked_rels = vec![
            "composite.json".to_string(),
            "jev/head_bundle.json".to_string(),
            "jev/weights.f32.bin".to_string(),
            "jev/readout.safetensors".to_string(),
            "jev/decision_config.json".to_string(),
            "jam/predictor.json".to_string(),
            "jam/predictor.safetensors".to_string(),
            "jam/tensor_index.json".to_string(),
            "adapters/bridge.safetensors".to_string(),
            "calibration.json".to_string(),
            "provenance.json".to_string(),
        ];
        if let Some(lr) = lora_rel {
            tracked_rels.push(lr);
        }
        tracked_rels.sort();
        let mut checksum_lines = String::new();
        for rel in &tracked_rels {
            let p = validate_bundle_member_no_symlink(&staging, rel)?;
            let bytes = fs::read(&p)
                .map_err(|e| CoreError::IoError(format!("read {}: {e}", p.display())))?;
            let hex = sha256_hex(&bytes);
            checksum_lines.push_str(&format!("{hex}  {rel}\n"));
        }
        let release_digest = sha256_hex(checksum_lines.as_bytes());
        write_sync(&staging.join("checksums.sha256"), checksum_lines.as_bytes())?;

        // 6. Strict reload + fixed candidate probe execution BEFORE switching `current`!
        let (reloaded, _, loaded_digest) = load_composite_release_strict(&staging)?;
        if loaded_digest != release_digest {
            return Err(CoreError::ArtifactVerify(
                "staged composite release digest mismatch on reload",
            ));
        }
        run_fixed_composite_candidate_probe(&reloaded)?;
        Ok(release_digest)
    })();

    let release_digest = match stage_outcome {
        Ok(d) => d,
        Err(err) => {
            let _ = fs::remove_dir_all(&staging);
            return Err(err);
        }
    };

    if let Err(e) = fs::rename(&staging, &final_dir) {
        let _ = fs::remove_dir_all(&staging);
        return Err(CoreError::IoError(format!(
            "commit composite release dir: {e}"
        )));
    }

    switch_current_pointer_atomic(release_root, immutable_id)?;

    Ok((final_dir, release_digest))
}

fn switch_current_pointer_atomic(release_root: &Path, immutable_id: &str) -> CoreResult<()> {
    let rel_target = PathBuf::from("release").join(immutable_id);
    let tmp_link = release_root.join(format!(".current.tmp.{}", std::process::id()));
    let _ = fs::remove_file(&tmp_link);
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&rel_target, &tmp_link)
            .map_err(|e| CoreError::IoError(format!("symlink current: {e}")))?;
    }
    #[cfg(not(unix))]
    {
        write_sync(&tmp_link, rel_target.to_string_lossy().as_bytes())?;
    }
    fs::rename(&tmp_link, release_root.join("current")).map_err(|e| {
        let _ = fs::remove_file(&tmp_link);
        CoreError::IoError(format!("atomic switch current pointer: {e}"))
    })
}

/// Resolves either a direct `release/<id>` directory or `<release_root>` containing `current`.
pub fn resolve_composite_release_dir(path: &Path) -> CoreResult<PathBuf> {
    if path.join("composite.json").is_file() {
        return Ok(path.to_path_buf());
    }
    let current = path.join("current");
    if fs::symlink_metadata(&current).is_ok() {
        let target = fs::read_link(&current)
            .map_err(|e| CoreError::IoError(format!("read_link {}: {e}", current.display())))?;
        if target.is_absolute()
            || target
                .components()
                .any(|c| !matches!(c, std::path::Component::Normal(_)))
        {
            return Err(CoreError::ArtifactVerify(
                "composite `current` symlink must point to a relative release/<id> directory inside release_root",
            ));
        }
        let resolved = path.join(target);
        if resolved.join("composite.json").is_file() {
            return Ok(resolved);
        }
    }
    Err(CoreError::Config(
        "path is neither a tv-jev-jam-composite/v1 release directory nor a release root with `current`",
    ))
}

/// Strictly loads and verifies a `tv-jev-jam-composite/v1` release bundle (`parent_reads == 0`).
pub fn load_composite_release_strict(
    path: &Path,
) -> CoreResult<(JamResidualPredictor, CompositeReleaseManifest, String)> {
    let dir = resolve_composite_release_dir(path)?;
    verify_no_checkpoint_leak_or_external_symlinks(&dir)?;

    let comp_path = validate_bundle_member_no_symlink(&dir, "composite.json")?;
    let comp_raw = fs::read_to_string(&comp_path)
        .map_err(|e| CoreError::IoError(format!("read {}: {e}", comp_path.display())))?;
    reject_duplicate_json_keys(&comp_raw)
        .map_err(|_| CoreError::ArtifactCorrupted("duplicate key in composite.json"))?;
    let manifest: CompositeReleaseManifest = serde_json::from_str(&comp_raw)
        .map_err(|_| CoreError::ArtifactCorrupted("malformed composite.json"))?;
    if manifest.schema != TV_JEV_JAM_COMPOSITE_SCHEMA_V1 {
        return Err(CoreError::ArtifactVerify(
            "unexpected composite.json schema (expected tv-jev-jam-composite/v1)",
        ));
    }

    // Verify every file listed in `checksums.sha256` AND ensure all declared manifest paths are covered!
    let chk_path = validate_bundle_member_no_symlink(&dir, &manifest.checksums_file)?;
    let chk_raw = fs::read_to_string(&chk_path)
        .map_err(|e| CoreError::IoError(format!("read {}: {e}", chk_path.display())))?;
    let mut verified_hashes = BTreeMap::new();
    for line in chk_raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((hex, rel)) = trimmed.split_once("  ") else {
            return Err(CoreError::ArtifactCorrupted(
                "malformed checksums.sha256 line",
            ));
        };
        let member = validate_bundle_member_no_symlink(&dir, rel)?;
        let bytes = fs::read(&member)
            .map_err(|e| CoreError::IoError(format!("read {}: {e}", member.display())))?;
        if sha256_hex(&bytes) != hex {
            return Err(CoreError::ArtifactVerify(
                "file SHA-256 mismatch against checksums.sha256 in composite bundle",
            ));
        }
        if verified_hashes
            .insert(rel.to_string(), hex.to_string())
            .is_some()
        {
            return Err(CoreError::ArtifactCorrupted(
                "duplicate entry in checksums.sha256",
            ));
        }
    }
    for required in [
        "composite.json",
        manifest.jam_predictor_manifest.as_str(),
        manifest.jam_predictor_safetensors.as_str(),
        manifest.jam_tensor_index.as_str(),
        manifest.bridge_safetensors.as_str(),
        manifest.calibration_file.as_str(),
        manifest.provenance_file.as_str(),
    ] {
        if !verified_hashes.contains_key(required) {
            return Err(CoreError::ArtifactVerify(
                "required composite member missing from checksums.sha256",
            ));
        }
    }
    if let Some(ref lr) = manifest.lora_safetensors
        && !verified_hashes.contains_key(lr.as_str())
    {
        return Err(CoreError::ArtifactVerify(
            "optional lora.safetensors declared in composite.json missing from checksums.sha256",
        ));
    }

    let prov_path = validate_bundle_member_no_symlink(&dir, &manifest.provenance_file)?;
    let prov_raw = fs::read_to_string(&prov_path)
        .map_err(|e| CoreError::IoError(format!("read {}: {e}", prov_path.display())))?;
    reject_duplicate_json_keys(&prov_raw)?;
    let prov: CompositeProvenanceDoc = serde_json::from_str(&prov_raw)
        .map_err(|_| CoreError::ArtifactCorrupted("malformed provenance.json"))?;
    let feature_contract = ObservationSiteContract::from_json_strict(&prov.feature_contract_json)?;
    if feature_contract.feature_contract_digest() != prov.feature_contract_digest {
        return Err(CoreError::ArtifactVerify(
            "provenance.json feature_contract_digest mismatch",
        ));
    }

    let cal_path = validate_bundle_member_no_symlink(&dir, &manifest.calibration_file)?;
    let cal_raw = fs::read_to_string(&cal_path)
        .map_err(|e| CoreError::IoError(format!("read {}: {e}", cal_path.display())))?;
    reject_duplicate_json_keys(&cal_raw)?;
    let cal: CompositeCalibrationDoc = serde_json::from_str(&cal_raw)
        .map_err(|_| CoreError::ArtifactCorrupted("malformed calibration.json"))?;

    let jev_dir = validate_bundle_member_no_symlink(&dir, &manifest.jev_dir)?;
    let (jev_ro_bundle, _) = import_readout_dir_to_head_bundle(&jev_dir)?;
    let jev_hb = load_head_bundle_dir(&jev_dir)?;
    jev_hb.validate_strict(&prov.base_model_sha256)?;
    let mut jev_head = ForecastHeadV3::from_head_bundle(&jev_ro_bundle)?;
    if jev_head != ForecastHeadV3::from_head_bundle(&jev_hb)? {
        return Err(CoreError::ArtifactVerify(
            "composite jev/ readout.safetensors disagrees with head_bundle.json",
        ));
    }
    if let Some(t) = cal.calibration_temp {
        if !t.is_finite() || t <= 0.0 {
            return Err(CoreError::NumericalFault(
                "invalid calibration_temp in calibration.json",
            ));
        }
        jev_head.calibration_temp = Some(t);
    }

    let jam_dir = validate_bundle_member_no_symlink(&dir, "jam")?;
    let jam_bundle = JamStandaloneBundle::load_verified(&jam_dir)?;
    if jam_bundle.parent_reads() != 0 {
        return Err(CoreError::ArtifactVerify("non-zero JAM parent_reads"));
    }
    let jam_pred = Arc::new(JamSharedCausalPredictor::from_bundle(&jam_bundle)?);

    let bridge_path = validate_bundle_member_no_symlink(&dir, &manifest.bridge_safetensors)?;
    let adapters = JamCompositeAdapterWeights::load_safetensors(&bridge_path)?;

    let lora = if let Some(ref lr) = manifest.lora_safetensors {
        let lp = validate_bundle_member_no_symlink(&dir, lr)?;
        Some(JamAttentionLora::load_safetensors(
            &lp,
            &jam_pred.container_sha256,
        )?)
    } else {
        None
    };

    let release_digest = sha256_hex(chk_raw.as_bytes());
    let mut runtime = JamResidualPredictor::try_new(
        jev_head,
        jam_pred,
        adapters,
        lora,
        &release_digest,
        feature_contract,
    )?;
    runtime.jam_branch_enabled = manifest.default_jam_enabled;
    let _ = ClockProfileSpec::default();
    Ok((runtime, manifest, release_digest))
}

/// Runs a deterministic multi-candidate verification probe on a loaded [`JamResidualPredictor`].
pub fn run_fixed_composite_candidate_probe(pred: &JamResidualPredictor) -> CoreResult<()> {
    let h_dim = pred.jev_head.hidden_dim;
    let a_dim = pred.jev_head.action_dim;
    let hidden: Vec<f32> = (0..h_dim)
        .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.05)
        .collect();
    let cands: Vec<CandidateBinding> = (0..3)
        .map(|c| {
            let v: Vec<f32> = (0..a_dim)
                .map(|j| if (j + c) % 2 == 0 { 0.4 } else { -0.3 })
                .collect();
            CandidateBinding::try_new(format!("probe_act_{c}"), v, 0.05 * (c as f32))
        })
        .collect::<CoreResult<Vec<_>>>()?;
    let fset = pred
        .jev_head
        .forecast_open_with_predictor(&hidden, None, None, &cands, 0.05, None, pred)?;
    if fset.needs_candidates || fset.candidates.len() != 3 || fset.best_action_id.is_none() {
        return Err(CoreError::ArtifactVerify(
            "composite fixed candidate verification probe failed",
        ));
    }
    Ok(())
}

/// Atomically rolls `<release_root>/current` back to a previously published `target_release_id`,
/// verifying checksums, reloading the entire immutable bundle + calibration, and replaying the
/// fixed candidate probe BEFORE switching `current` (`D02`, `D09`).
pub fn rollback_composite_release_atomic(
    release_root: &Path,
    target_release_id: &str,
) -> CoreResult<(JamResidualPredictor, CompositeReleaseManifest, String)> {
    if target_release_id.trim().is_empty()
        || target_release_id.contains('/')
        || target_release_id.contains("..")
    {
        return Err(CoreError::Config("invalid target_release_id for rollback"));
    }
    let target_dir = release_root.join("release").join(target_release_id);
    if !target_dir.is_dir() {
        return Err(CoreError::IoError(format!(
            "rollback target release does not exist: {}",
            target_dir.display()
        )));
    }
    let (reloaded, manifest, digest) = load_composite_release_strict(&target_dir)?;
    run_fixed_composite_candidate_probe(&reloaded)?;
    switch_current_pointer_atomic(release_root, target_release_id)?;
    Ok((reloaded, manifest, digest))
}
