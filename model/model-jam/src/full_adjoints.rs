//! Full-window JAM causal adjoints (`D07`, `§2.2` row 7, `§3.2–§3.3`, `§6.2` item 2, `C04`).
//!
//! Extends [`JamResidualPredictor`] with [`JamResidualPredictor::forward_backward_window_full`],
//! supporting both **384-D `JAM-LIBERO-Small`** and **768-D `JAM-RoboTwin-Base`** profiles:
//! - Propagates `d_next_jev` simultaneously through [`GatedLowRankBridgeKernel`] (`U, V, c, g`)
//!   AND the v3 linear baseline `b_i = W_z z_t + W_a E_i + b` (`d_w_z, d_w_a, d_b_linear`).
//! - At `gate == 0.0`: `output` is bit-exact `b_i`, `d_gate = <d_next_jev, U(V delta) + c>` is
//!   non-zero when the residual direction is non-zero, while `d_z_jam_window` is exact `0.0`.
//! - Pulls `jam_bwd.d_seq` back through `P_in^T` for every historical & current step
//!   `tau in 0..=prior_len` inside window `W` (`d_z_window[tau]`).
//! - Pulls `jam_bwd.d_condition_input` back through `P_cond^T` for every past executed action
//!   `tau in 0..prior_len` (`d_past_actions_window[tau]`) and candidate action (`W_a^T d_base + P_cond^T d_cond_last`).
//! - Pulls `d_z_window[tau]` back through state projection `z_tau = P_s h_state_tau + b_s`
//!   (`d_p_s`, `d_b_s`, `d_h_state_window[tau]`), with explicit `0.0` truncation outside window `W`
//!   and across episode boundaries (`C04`).

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_head::{CandidateBinding, GatedBridgeBackward, PastExecutedAction};
use tensvode_model_ir::ClockProfileSpec;

use crate::composite_release::JamResidualPredictor;
use crate::jam_lora_backward::JamLoraGradients;
use crate::jam_predictor::JamWorldCondition;

/// Full-history causal inputs for [`JamResidualPredictor::forward_backward_window_full`].
#[derive(Clone, Debug)]
pub struct JamWindowBackwardInput<'a> {
    /// Causal trunk `h_state` sequence `[h_state_0, ..., h_state_t]` (`len == total_steps >= 1`).
    pub h_state_full_history: &'a [Vec<f32>],
    /// Past executed actions `[a_0, ..., a_{t-1}]` (`len == total_steps - 1`).
    pub past_executed_actions_full: &'a [PastExecutedAction],
    pub state_times_full: &'a [f32],
    pub state_valid_full: &'a [bool],
    pub episode_ids_full: &'a [i64],
    pub clock_profile: ClockProfileSpec,
    /// Active BPTT window cap `W >= 1` (number of steps ending at `t`; steps `< total_steps - W` are truncated to `0.0`).
    pub window_max_steps: usize,
    pub candidate: &'a CandidateBinding,
    pub d_next_jev: &'a [f32],
}

/// Complete parameter & multi-step input adjoints returned by
/// [`JamResidualPredictor::forward_backward_window_full`] (`D07`, `§6.2`, `C04`).
#[derive(Clone, Debug)]
pub struct JamWindowBackwardOutput {
    pub next_jev: Vec<f32>,
    pub linear_baseline: Vec<f32>,
    pub window_start_index: usize,
    pub active_window_len: usize,
    // Gated low-rank bridge & JAM LoRA gradients
    pub bridge_bwd: GatedBridgeBackward,
    pub lora_grads: JamLoraGradients,
    // JAM input & condition projection gradients (`[jam_dim, latent_dim]`, `[jam_dim, action_dim]`)
    pub d_p_in_weight: Vec<f32>,
    pub d_p_in_bias: Vec<f32>,
    pub d_p_cond_weight: Vec<f32>,
    pub d_p_cond_bias: Vec<f32>,
    // Linear baseline gradients (`b_i = W_z z_t + W_a E_i + b_linear`)
    pub d_w_z: Vec<f32>,
    pub d_w_a: Vec<f32>,
    pub d_b_linear: Vec<f32>,
    // State projection gradients (`z_tau = P_s h_state_tau + b_s`)
    pub d_p_s: Vec<f32>,
    pub d_b_s: Vec<f32>,
    /// Pure JAM-branch latent adjoints inside window `W` (`0.0` everywhere when `bridge.gate == 0.0`).
    pub d_z_jam_window: Vec<Vec<f32>>,
    /// Combined latent adjoints inside window `W` (`JAM` on `0..prior_len`, `linear + JAM` at `prior_len`).
    pub d_z_window: Vec<Vec<f32>>,
    /// Trunk `h_state` adjoints inside window `W` (`len == active_window_len`, each `[hidden_dim]`).
    pub d_h_state_window: Vec<Vec<f32>>,
    /// Full-history `h_state` adjoints (`len == total_steps`), exact `0.0` outside window `W` and episode boundaries.
    pub d_h_state_full: Vec<Vec<f32>>,
    /// Past executed action adjoints inside window `W` (`len == active_window_len - 1`, each `[action_dim]`).
    pub d_past_actions_window: Vec<Vec<f32>>,
    /// Full-history past action adjoints (`len == total_steps - 1`), exact `0.0` outside window `W` and episode boundaries.
    pub d_past_actions_full: Vec<Vec<f32>>,
    /// Candidate action embedding adjoint `W_a^T d_base + P_cond^T d_cond_last` (`[action_dim]`).
    pub d_candidate_action: Vec<f32>,
}

impl JamResidualPredictor {
    /// Computes full-window forward + analytical backward adjoints across `P_s`, linear baseline
    /// `(W_z, W_a, b)`, `P_in`, `P_cond`, JAM World transformer (`384-D` Small or `768-D` Base +
    /// optional `JamAttentionLora`), and `GatedLowRankBridgeKernel` (`D07`, `§6.2`, `C04`).
    ///
    /// Mutates ZERO parameters in place!
    pub fn forward_backward_window_full(
        &self,
        input: &JamWindowBackwardInput<'_>,
    ) -> CoreResult<JamWindowBackwardOutput> {
        self.jev_head.validate()?;
        self.adapters.validate()?;
        input.clock_profile.validate()?;

        let h_dim = self.jev_head.hidden_dim;
        let d = self.jev_head.latent_dim;
        let a = self.jev_head.action_dim;
        let jam_d = self.adapters.jam_dim;
        if jam_d != self.jam.config.dim {
            return Err(CoreError::InvalidLayout(
                "JamResidualPredictor adapter jam_dim mismatch against JAM predictor config.dim",
            ));
        }
        let total_steps = input.h_state_full_history.len();
        if total_steps == 0
            || input.window_max_steps == 0
            || input.past_executed_actions_full.len() != total_steps - 1
            || input.state_times_full.len() != total_steps
            || input.state_valid_full.len() != total_steps
            || input.episode_ids_full.len() != total_steps
            || input.candidate.semantic_vector.len() != a
            || input.d_next_jev.len() != d
        {
            return Err(CoreError::InvalidLayout(
                "JamWindowBackwardInput sequence, action, or d_next_jev length mismatch",
            ));
        }
        if !input.state_valid_full[total_steps - 1] {
            return Err(CoreError::InvalidLayout(
                "JamWindowBackwardInput current step (total_steps - 1) must have state_valid == true",
            ));
        }
        if input
            .candidate
            .semantic_vector
            .iter()
            .chain(input.d_next_jev.iter())
            .any(|v| !v.is_finite())
            || input
                .state_times_full
                .iter()
                .any(|t| !t.is_finite() || *t < 0.0)
        {
            return Err(CoreError::NumericalFault(
                "non-finite candidate, d_next_jev, or timestamp in JamWindowBackwardInput",
            ));
        }
        for h in input.h_state_full_history {
            if h.len() != h_dim || h.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::InvalidLayout(
                    "h_state_full_history width mismatch or non-finite value",
                ));
            }
        }
        for pa in input.past_executed_actions_full {
            if pa.action_id.trim().is_empty()
                || pa.semantic_vector.len() != a
                || pa.semantic_vector.iter().any(|v| !v.is_finite())
                || !pa.planned_duration_s.is_finite()
                || pa.planned_duration_s <= 0.0
            {
                return Err(CoreError::InvalidLayout(
                    "invalid PastExecutedAction in JamWindowBackwardInput",
                ));
            }
        }

        // 1. Determine active window `[win_start..total_steps)` of length `win_len <= W`
        let win_start = total_steps.saturating_sub(input.window_max_steps);
        let win_len = total_steps - win_start;
        let prior_len = win_len - 1;

        // Determine contiguous valid causal episode segment ending at `curr_tau = prior_len`:
        // steps prior to an episode boundary or `!state_valid` gap are causally disconnected (`C04`).
        let curr_ep = input.episode_ids_full[total_steps - 1];
        let mut active_segment_mask = vec![false; win_len];
        for tau in (0..win_len).rev() {
            let full_idx = win_start + tau;
            if input.state_valid_full[full_idx] && input.episode_ids_full[full_idx] == curr_ep {
                active_segment_mask[tau] = true;
            } else {
                break;
            }
        }

        // 2. Project active window `h_state_tau -> z_tau = P_s h_state_tau + b_s`
        let mut z_window = Vec::with_capacity(win_len);
        for tau in 0..win_len {
            let h_tau = &input.h_state_full_history[win_start + tau];
            z_window.push(self.jev_head.encode_online_state(h_tau)?);
        }
        let z_t = &z_window[prior_len];

        // 3. Linear baseline `b_i = W_z z_t + W_a E_i + b_linear`
        let b_i = self
            .jev_head
            .predictor
            .predict_latent(z_t, &input.candidate.semantic_vector)?;

        // 4. Project window states (`P_in`) & conditions (`P_cond`) into `jam_d` (`384` or `768`)
        let mut x_seq = Vec::with_capacity(win_len * jam_d);
        let mut cond_tok = Vec::with_capacity(win_len * jam_d);
        let cond_mask = vec![true; win_len];
        let mut cond_time = Vec::with_capacity(win_len);

        for tau in 0..prior_len {
            x_seq.extend_from_slice(&self.adapters.project_state(&z_window[tau]));
            let pa = &input.past_executed_actions_full[win_start + tau];
            cond_tok.extend_from_slice(&self.adapters.project_condition(&pa.semantic_vector));
            cond_time.push(pa.planned_duration_s);
        }
        x_seq.extend_from_slice(&self.adapters.project_state(z_t));
        cond_tok.extend_from_slice(
            &self
                .adapters
                .project_condition(&input.candidate.semantic_vector),
        );
        cond_time.push(input.clock_profile.step_seconds);

        let win_times = &input.state_times_full[win_start..total_steps];
        let win_valid = &input.state_valid_full[win_start..total_steps];
        let win_eps = &input.episode_ids_full[win_start..total_steps];

        let world_cond = JamWorldCondition::PreProjectedTokens384 {
            tokens: &cond_tok,
            mask: &cond_mask,
            action_time: &cond_time,
            horizon: 1,
        };
        let world_fwd = self.jam.forward_world(
            &x_seq,
            1,
            win_len,
            win_times,
            win_valid,
            win_eps,
            &world_cond,
            self.lora.as_ref(),
        )?;
        let last_off = prior_len * jam_d;
        let delta_x_i = &world_fwd.delta[last_off..last_off + jam_d];

        // 5. Bridge forward + backward (never short-circuits `d_gate` at `gate == 0.0`!)
        let bridge_bwd =
            self.adapters
                .bridge
                .forward_train_and_backward(&b_i, delta_x_i, input.d_next_jev)?;

        // 6. JAM World backward from `d_jam_delta` injected strictly at final step `prior_len`
        let mut d_jam_delta = vec![0.0_f32; win_len * jam_d];
        d_jam_delta[last_off..last_off + jam_d].copy_from_slice(&bridge_bwd.d_source);

        let jam_bwd = self.jam.forward_backward_world(
            &x_seq,
            1,
            win_len,
            win_times,
            win_valid,
            win_eps,
            &world_cond,
            self.lora.as_ref(),
            &d_jam_delta,
        )?;

        // 7. Linear baseline gradients (`d_w_z`, `d_w_a`, `d_b_linear`)
        let d_b_linear = bridge_bwd.d_base.clone();
        let mut d_w_z = vec![0.0_f32; d * d];
        let mut d_w_a = vec![0.0_f32; d * a];
        for r in 0..d {
            let gb = f64::from(bridge_bwd.d_base[r]);
            for c in 0..d {
                d_w_z[r * d + c] = (gb * f64::from(z_t[c])) as f32;
            }
            for c in 0..a {
                d_w_a[r * a + c] = (gb * f64::from(input.candidate.semantic_vector[c])) as f32;
            }
        }

        // 8. Pull `jam_bwd.d_seq` back through `P_in` across active causal segment steps `tau in 0..=prior_len`
        let mut d_p_in_w64 = vec![0.0_f64; jam_d * d];
        let mut d_p_in_b64 = vec![0.0_f64; jam_d];
        let mut d_z_jam_window = vec![vec![0.0_f32; d]; win_len];

        for tau in 0..win_len {
            if !active_segment_mask[tau] {
                continue;
            }
            let z_tau = &z_window[tau];
            let dx_tau = &jam_bwd.d_seq[tau * jam_d..(tau + 1) * jam_d];
            let mut dz_64 = vec![0.0_f64; d];
            for o in 0..jam_d {
                let g = f64::from(dx_tau[o]);
                if g == 0.0 {
                    continue;
                }
                d_p_in_b64[o] += g;
                let pin_row = &self.adapters.p_in_weight[o * d..(o + 1) * d];
                let dpin_row = &mut d_p_in_w64[o * d..(o + 1) * d];
                for j in 0..d {
                    dpin_row[j] += g * f64::from(z_tau[j]);
                    dz_64[j] += f64::from(pin_row[j]) * g;
                }
            }
            d_z_jam_window[tau] = dz_64.into_iter().map(|v| v as f32).collect();
        }

        // Combine JAM branch `d_z_jam_window` with linear branch `W_z^T d_base` at `tau == prior_len`
        let mut d_z_window = d_z_jam_window.clone();
        for j in 0..d {
            let mut lin_sum = f64::from(d_z_window[prior_len][j]);
            for r in 0..d {
                lin_sum += f64::from(self.jev_head.predictor.w_z[r * d + j])
                    * f64::from(bridge_bwd.d_base[r]);
            }
            d_z_window[prior_len][j] = lin_sum as f32;
        }

        // 9. Pull `jam_bwd.d_condition_input` back through `P_cond` for past actions `0..prior_len` & candidate
        let mut d_p_cond_w64 = vec![0.0_f64; jam_d * a];
        let mut d_p_cond_b64 = vec![0.0_f64; jam_d];
        let mut d_past_actions_window = vec![vec![0.0_f32; a]; prior_len];
        let mut d_cand_jam64 = vec![0.0_f64; a];

        for tau in 0..win_len {
            if !active_segment_mask[tau] {
                continue;
            }
            let a_tau = if tau < prior_len {
                &input.past_executed_actions_full[win_start + tau].semantic_vector
            } else {
                &input.candidate.semantic_vector
            };
            let dc_tau = &jam_bwd.d_condition_input[tau * jam_d..(tau + 1) * jam_d];
            let mut da_64 = vec![0.0_f64; a];
            for o in 0..jam_d {
                let g = f64::from(dc_tau[o]);
                if g == 0.0 {
                    continue;
                }
                d_p_cond_b64[o] += g;
                let pcond_row = &self.adapters.p_cond_weight[o * a..(o + 1) * a];
                let dpcond_row = &mut d_p_cond_w64[o * a..(o + 1) * a];
                for j in 0..a {
                    dpcond_row[j] += g * f64::from(a_tau[j]);
                    da_64[j] += f64::from(pcond_row[j]) * g;
                }
            }
            if tau < prior_len {
                d_past_actions_window[tau] = da_64.into_iter().map(|v| v as f32).collect();
            } else {
                d_cand_jam64 = da_64;
            }
        }

        // Candidate action receives `W_a^T d_base + P_cond^T d_cond_last`
        let mut d_candidate_action = vec![0.0_f32; a];
        for j in 0..a {
            let mut sum = d_cand_jam64[j];
            for r in 0..d {
                sum += f64::from(self.jev_head.predictor.w_a[r * a + j])
                    * f64::from(bridge_bwd.d_base[r]);
            }
            d_candidate_action[j] = sum as f32;
        }

        // 10. Pull `d_z_window[tau]` back through `z_tau = P_s h_state_tau + b_s` (`[d, h_dim]`, `[d]`)
        let mut d_p_s_64 = vec![0.0_f64; d * h_dim];
        let mut d_b_s_64 = vec![0.0_f64; d];
        let mut d_h_state_window = vec![vec![0.0_f32; h_dim]; win_len];

        for tau in 0..win_len {
            if !active_segment_mask[tau] {
                continue;
            }
            let h_tau = &input.h_state_full_history[win_start + tau];
            let dz_tau = &d_z_window[tau];
            let mut dh_64 = vec![0.0_f64; h_dim];
            for r in 0..d {
                let gz = f64::from(dz_tau[r]);
                if gz == 0.0 {
                    continue;
                }
                d_b_s_64[r] += gz;
                let ps_row = &self.jev_head.state_proj[r * h_dim..(r + 1) * h_dim];
                let dps_row = &mut d_p_s_64[r * h_dim..(r + 1) * h_dim];
                for col in 0..h_dim {
                    dps_row[col] += gz * f64::from(h_tau[col]);
                    dh_64[col] += f64::from(ps_row[col]) * gz;
                }
            }
            d_h_state_window[tau] = dh_64.into_iter().map(|v| v as f32).collect();
        }

        // 11. Populate full-history vectors with explicit `0.0` truncation outside `[win_start..total_steps)`
        let mut d_h_state_full = vec![vec![0.0_f32; h_dim]; total_steps];
        for (tau, dh) in d_h_state_window.iter().enumerate() {
            d_h_state_full[win_start + tau].clone_from(dh);
        }
        let mut d_past_actions_full = vec![vec![0.0_f32; a]; total_steps - 1];
        for (tau, da) in d_past_actions_window.iter().enumerate() {
            d_past_actions_full[win_start + tau].clone_from(da);
        }

        Ok(JamWindowBackwardOutput {
            next_jev: bridge_bwd.output.clone(),
            linear_baseline: b_i,
            window_start_index: win_start,
            active_window_len: win_len,
            bridge_bwd,
            lora_grads: jam_bwd.lora_grads,
            d_p_in_weight: d_p_in_w64.into_iter().map(|v| v as f32).collect(),
            d_p_in_bias: d_p_in_b64.into_iter().map(|v| v as f32).collect(),
            d_p_cond_weight: d_p_cond_w64.into_iter().map(|v| v as f32).collect(),
            d_p_cond_bias: d_p_cond_b64.into_iter().map(|v| v as f32).collect(),
            d_w_z,
            d_w_a,
            d_b_linear,
            d_p_s: d_p_s_64.into_iter().map(|v| v as f32).collect(),
            d_b_s: d_b_s_64.into_iter().map(|v| v as f32).collect(),
            d_z_jam_window,
            d_z_window,
            d_h_state_window,
            d_h_state_full,
            d_past_actions_window,
            d_past_actions_full,
            d_candidate_action,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use tensvode_model_head::{ForecastHeadV3, TargetEncoderMode};
    use tensvode_model_ir::{HeadTensorEntry, ObservationSiteContract};

    use crate::{
        JamCompositeAdapterWeights, JamLayerWeights, JamPredictorConfig, JamSharedCausalPredictor,
        expected_predictor_tensor_specs,
    };

    fn build_in_memory_jam_predictor(
        cfg: JamPredictorConfig,
        seed: u64,
    ) -> Arc<JamSharedCausalPredictor> {
        let specs = expected_predictor_tensor_specs(&cfg);
        let mut rng = seed ^ 0xA5A5_5A5A_1234_5678;
        let mut draw = |scale: f32| -> f32 {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((rng >> 33) as f32 / (u32::MAX >> 1) as f32) - 1.0) * scale
        };
        let mut map = std::collections::BTreeMap::new();
        for (name, shape) in specs {
            let n: usize = shape.iter().product();
            let vals: Vec<f32> = if name.ends_with(".weight") && name.contains("norm") {
                (0..n).map(|_| 1.0 + draw(0.05)).collect()
            } else {
                (0..n).map(|_| draw(0.45)).collect()
            };
            map.insert(
                name.clone(),
                HeadTensorEntry {
                    name,
                    shape,
                    values: vals,
                },
            );
        }
        let take = |m: &mut std::collections::BTreeMap<String, HeadTensorEntry>,
                    k: &str|
         -> Vec<f32> { m.remove(k).unwrap().values };
        let mut layers = Vec::with_capacity(cfg.depth);
        for l in 0..cfg.depth {
            let p = format!("layers.{l}");
            layers.push(JamLayerWeights {
                norm_self_w: take(&mut map, &format!("{p}.norm_self.weight")),
                norm_self_b: take(&mut map, &format!("{p}.norm_self.bias")),
                self_qkv_w: take(&mut map, &format!("{p}.self_attn.to_qkv.weight")),
                self_out_w: take(&mut map, &format!("{p}.self_attn.to_out.0.weight")),
                self_out_b: take(&mut map, &format!("{p}.self_attn.to_out.0.bias")),
                norm_cross_w: take(&mut map, &format!("{p}.norm_cross.weight")),
                norm_cross_b: take(&mut map, &format!("{p}.norm_cross.bias")),
                cross_norm_kv_w: take(&mut map, &format!("{p}.cross_attn.norm_kv.weight")),
                cross_norm_kv_b: take(&mut map, &format!("{p}.cross_attn.norm_kv.bias")),
                cross_q_w: take(&mut map, &format!("{p}.cross_attn.to_q.weight")),
                cross_kv_w: take(&mut map, &format!("{p}.cross_attn.to_kv.weight")),
                cross_out_w: take(&mut map, &format!("{p}.cross_attn.to_out.0.weight")),
                cross_out_b: take(&mut map, &format!("{p}.cross_attn.to_out.0.bias")),
                norm_ff_w: take(&mut map, &format!("{p}.norm_ff.weight")),
                norm_ff_b: take(&mut map, &format!("{p}.norm_ff.bias")),
                ffn_0_w: take(&mut map, &format!("{p}.ffn.0.weight")),
                ffn_0_b: take(&mut map, &format!("{p}.ffn.0.bias")),
                ffn_3_w: take(&mut map, &format!("{p}.ffn.3.weight")),
                ffn_3_b: take(&mut map, &format!("{p}.ffn.3.bias")),
            });
        }
        let num_ent = cfg.num_action_entities();
        Arc::new(JamSharedCausalPredictor {
            config: cfg,
            container_sha256: "a".repeat(64),
            action_norm_bounds: None,
            layers,
            final_norm_w: take(&mut map, "final_norm.weight"),
            final_norm_b: take(&mut map, "final_norm.bias"),
            time_net_0_w: take(&mut map, "time_embedding.net.0.weight"),
            time_net_0_b: take(&mut map, "time_embedding.net.0.bias"),
            time_net_2_w: take(&mut map, "time_embedding.net.2.weight"),
            time_net_2_b: take(&mut map, "time_embedding.net.2.bias"),
            rate_0_w: take(&mut map, "latent_rate_head.0.weight"),
            rate_0_b: take(&mut map, "latent_rate_head.0.bias"),
            rate_1_w: take(&mut map, "latent_rate_head.1.weight"),
            rate_1_b: take(&mut map, "latent_rate_head.1.bias"),
            rate_3_w: take(&mut map, "latent_rate_head.3.weight"),
            rate_3_b: take(&mut map, "latent_rate_head.3.bias"),
            action_proj_w: take(&mut map, "action_conditioner.proj.weight"),
            action_proj_b: take(&mut map, "action_conditioner.proj.bias"),
            action_entity_pos: (num_ent > 1)
                .then(|| take(&mut map, "action_conditioner.entity_position")),
            condition_type_w: take(&mut map, "condition_type.weight"),
            backend: None,
        })
    }

    #[test]
    fn c04_full_window_adjoints_verify_zero_gate_nonzero_gate_window_truncation_episode_isolation_and_fd()
     {
        let compact_cfg = JamPredictorConfig {
            dim: 8,
            depth: 2,
            heads: 2,
            dim_head: 4,
            mlp_dim: 16,
            delta_hidden_dim: 16,
            action_dim: 7,
            action_entity_dim: 7,
            action_chunk_size: 4,
            context_length: 6,
            reference_dt: 0.05,
            policy_horizon_seconds: 0.4,
            transition_loss_reference_dt: 0.1,
            qk_rms_norm_self: true,
            qk_rms_norm_cross: true,
            qk_rms_norm_eps: 1e-6,
            layer_norm_eps: 1e-5,
            physical_time: true,
        };
        let jam = build_in_memory_jam_predictor(compact_cfg, 101);
        let jev_head = ForecastHeadV3::try_new(6, 4, 3, TargetEncoderMode::Frozen, 202).unwrap();
        let adapters =
            JamCompositeAdapterWeights::try_new_seeded_with_jam_dim(4, 3, 8, 3, 303).unwrap();
        let contract = ObservationSiteContract::from_runtime_feature_mode(
            "9".repeat(64),
            "causal_h1",
            6,
            18,
            1,
            "cpu",
        )
        .unwrap();
        let mut pred =
            JamResidualPredictor::try_new(jev_head, jam, adapters, None, "dig", contract).unwrap();

        // 5 total steps (`0..5`), active window W = 3 -> step 0 & 1 are outside W (`win_start = 2`)!
        // Inside W (`2, 3, 4`): step 2 is episode 10, steps 3 & 4 are episode 20 -> step 2 is cross-episode!
        let h_hist = vec![
            vec![0.4_f32, -0.2, 0.3, 0.1, -0.5, 0.2], // idx 0 (outside W)
            vec![-0.3_f32, 0.5, -0.1, 0.4, 0.2, -0.4], // idx 1 (outside W)
            vec![0.6_f32, -0.4, 0.2, -0.3, 0.5, 0.1], // idx 2 (in W, episode 10 -> episode boundary!)
            vec![0.2_f32, 0.3, -0.5, 0.6, -0.2, 0.4], // idx 3 (in W, episode 20 -> active historical!)
            vec![-0.4_f32, 0.2, 0.7, -0.1, 0.3, -0.6], // idx 4 (current step t, episode 20)
        ];
        let past_acts = vec![
            PastExecutedAction {
                action_id: "p0".into(),
                semantic_vector: vec![0.2, -0.3, 0.4],
                planned_duration_s: 0.05,
            },
            PastExecutedAction {
                action_id: "p1".into(),
                semantic_vector: vec![-0.4, 0.5, -0.1],
                planned_duration_s: 0.05,
            },
            PastExecutedAction {
                action_id: "p2".into(),
                semantic_vector: vec![0.6, 0.1, -0.5],
                planned_duration_s: 0.05,
            },
            PastExecutedAction {
                action_id: "p3".into(),
                semantic_vector: vec![-0.2, 0.7, 0.3],
                planned_duration_s: 0.05,
            },
        ];
        let times = [0.0_f32, 0.05, 0.10, 0.0, 0.05];
        let valid = [true, true, true, true, true];
        let eps_ids = [10_i64, 10, 10, 20, 20];
        let cand = CandidateBinding::try_new("cand_a", vec![0.5, -0.4, 0.3], 0.05).unwrap();
        let d_out = [0.7_f32, -0.5, 0.4, -0.3];

        // 1. At `gate == 0.0`: output == linear_baseline bit-exact, d_gate != 0, JAM historical d_z == 0 (`C04`)!
        let inp0 = JamWindowBackwardInput {
            h_state_full_history: &h_hist,
            past_executed_actions_full: &past_acts,
            state_times_full: &times,
            state_valid_full: &valid,
            episode_ids_full: &eps_ids,
            clock_profile: ClockProfileSpec::default(),
            window_max_steps: 3,
            candidate: &cand,
            d_next_jev: &d_out,
        };
        let bwd0 = pred.forward_backward_window_full(&inp0).unwrap();
        for (y, b) in bwd0.next_jev.iter().zip(bwd0.linear_baseline.iter()) {
            assert_eq!(
                y.to_bits(),
                b.to_bits(),
                "gate=0 output must match b_i bit-exact"
            );
        }
        assert!(
            bwd0.bridge_bwd.d_gate.abs() > 1e-5,
            "gate=0 must remain learnable"
        );
        assert!(bwd0.d_z_jam_window.iter().flatten().all(|&g| g == 0.0));
        assert!(bwd0.d_h_state_full[3].iter().all(|&g| g == 0.0)); // historical step 3 is 0 at gate=0!
        assert!(bwd0.d_h_state_full[4].iter().any(|&g| g.abs() > 1e-5)); // current step 4 gets linear branch!

        // 2. Open `gate = 0.65`: verify truncation outside W (0, 1), episode isolation (2), non-zero historical (3, 4), and central FD!
        pred.adapters.bridge.gate = 0.65;
        let bwd1 = pred.forward_backward_window_full(&inp0).unwrap();
        assert!(bwd1.d_h_state_full[0].iter().all(|&g| g == 0.0)); // outside W
        assert!(bwd1.d_h_state_full[1].iter().all(|&g| g == 0.0)); // outside W
        assert!(bwd1.d_h_state_full[2].iter().all(|&g| g == 0.0)); // episode 10 != episode 20
        assert!(bwd1.d_past_actions_full[0].iter().all(|&g| g == 0.0));
        assert!(bwd1.d_past_actions_full[1].iter().all(|&g| g == 0.0));
        assert!(bwd1.d_past_actions_full[2].iter().all(|&g| g == 0.0));
        assert!(bwd1.d_h_state_full[3].iter().any(|&g| g.abs() > 1e-6)); // active historical step!
        assert!(bwd1.d_past_actions_full[3].iter().any(|&g| g.abs() > 1e-6)); // active past action!

        let scalar_obj = |p: &JamResidualPredictor,
                          hs: &[Vec<f32>],
                          pas: &[PastExecutedAction],
                          c: &CandidateBinding|
         -> f64 {
            let i = JamWindowBackwardInput {
                h_state_full_history: hs,
                past_executed_actions_full: pas,
                state_times_full: &times,
                state_valid_full: &valid,
                episode_ids_full: &eps_ids,
                clock_profile: ClockProfileSpec::default(),
                window_max_steps: 3,
                candidate: c,
                d_next_jev: &d_out,
            };
            let o = p.forward_backward_window_full(&i).unwrap();
            o.next_jev
                .iter()
                .zip(d_out.iter())
                .map(|(&y, &g)| f64::from(y) * f64::from(g))
                .sum()
        };

        let eps = 5e-4_f32;
        // Central FD wrt historical h_state_full[3] AND current h_state_full[4]
        for step_idx in [3_usize, 4] {
            for col in 0..6 {
                let mut hp = h_hist.clone();
                hp[step_idx][col] += eps;
                let mut hm = h_hist.clone();
                hm[step_idx][col] -= eps;
                let fd = ((scalar_obj(&pred, &hp, &past_acts, &cand)
                    - scalar_obj(&pred, &hm, &past_acts, &cand))
                    / (2.0 * f64::from(eps))) as f32;
                assert!(
                    (bwd1.d_h_state_full[step_idx][col] - fd).abs() < 2e-3,
                    "step {step_idx} col {col}: analytic {} vs fd {}",
                    bwd1.d_h_state_full[step_idx][col],
                    fd
                );
            }
        }
        // Central FD wrt past executed action 3 AND candidate action
        for col in 0..3 {
            let mut pap = past_acts.clone();
            pap[3].semantic_vector[col] += eps;
            let mut pam = past_acts.clone();
            pam[3].semantic_vector[col] -= eps;
            let fd_pa = ((scalar_obj(&pred, &h_hist, &pap, &cand)
                - scalar_obj(&pred, &h_hist, &pam, &cand))
                / (2.0 * f64::from(eps))) as f32;
            assert!((bwd1.d_past_actions_full[3][col] - fd_pa).abs() < 2e-3);

            let mut cp = cand.clone();
            cp.semantic_vector[col] += eps;
            let mut cm = cand.clone();
            cm.semantic_vector[col] -= eps;
            let fd_c = ((scalar_obj(&pred, &h_hist, &past_acts, &cp)
                - scalar_obj(&pred, &h_hist, &past_acts, &cm))
                / (2.0 * f64::from(eps))) as f32;
            assert!((bwd1.d_candidate_action[col] - fd_c).abs() < 2e-3);
        }
    }

    #[test]
    fn full_window_adjoints_supports_both_384d_small_and_768d_robotwin_base_widths() {
        for &jam_dim in &[384_usize, 768_usize] {
            let mut cfg = if jam_dim == 384 {
                JamPredictorConfig::jam_libero_small()
            } else {
                JamPredictorConfig::jam_robotwin_base()
            };
            // Keep exact 384-D / 768-D predictor & multi-entity action geometry with 1 block for fast unit RAM
            cfg.depth = 1;
            cfg.mlp_dim = jam_dim * 2;
            cfg.delta_hidden_dim = jam_dim;

            let jam = build_in_memory_jam_predictor(cfg, jam_dim as u64);
            let jev_head = ForecastHeadV3::try_new(8, 4, 3, TargetEncoderMode::Frozen, 7).unwrap();
            let mut adapters =
                JamCompositeAdapterWeights::try_new_seeded_with_jam_dim(4, 3, jam_dim, 4, 9)
                    .unwrap();
            adapters.bridge.gate = 0.4;
            let contract = ObservationSiteContract::from_runtime_feature_mode(
                "8".repeat(64),
                "causal_h1",
                8,
                18,
                1,
                "cpu",
            )
            .unwrap();
            let pred = JamResidualPredictor::try_new(jev_head, jam, adapters, None, "d", contract)
                .unwrap();

            let h_hist = vec![vec![0.25_f32; 8], vec![-0.15_f32; 8]];
            let past_acts = vec![PastExecutedAction {
                action_id: "pa0".into(),
                semantic_vector: vec![0.3, -0.2, 0.1],
                planned_duration_s: 0.05,
            }];
            let cand = CandidateBinding::try_new("c0", vec![-0.4, 0.5, 0.2], 0.05).unwrap();
            let d_out = [0.5_f32, -0.3, 0.2, 0.4];
            let out = pred
                .forward_backward_window_full(&JamWindowBackwardInput {
                    h_state_full_history: &h_hist,
                    past_executed_actions_full: &past_acts,
                    state_times_full: &[0.0, 0.05],
                    state_valid_full: &[true, true],
                    episode_ids_full: &[1, 1],
                    clock_profile: ClockProfileSpec::default(),
                    window_max_steps: 4,
                    candidate: &cand,
                    d_next_jev: &d_out,
                })
                .unwrap();
            assert_eq!(out.d_p_in_weight.len(), jam_dim * 4);
            assert_eq!(out.d_p_cond_weight.len(), jam_dim * 3);
            assert_eq!(out.d_h_state_full.len(), 2);
            assert!(out.next_jev.iter().all(|v| v.is_finite()));
        }
    }
}
