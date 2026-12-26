//! `D08` §7.3 Controlled Comparison (`A–F`) & Adversarial Negative-Control Suite (`tv-train compose ablate-jam`).
//!
//! Evaluates on identical multi-step branched task families (`group_split_ordered_transitions_v3`:
//! `train`, `val`, `calibrate`, `blind_test` split by `family_id` BEFORE constructing windows),
//! identical frozen state encoder, identical action semantics, and identical step budget across
//! `>= 3` seeds:
//! - `A`: Repaired JEV v3 linear head (`S0`)
//! - `B`: Lightweight temporal MLP consuming the exact same history & condition inputs without JAM
//! - `C`: Same-architecture randomly initialized frozen JAM + trained bridge (`S1` random control)
//! - `D`: Pretrained frozen `JAM-LIBERO-Small` + trained bridge (`S1` pretrained)
//! - `E`: Same-architecture randomly initialized JAM + LoRA (`S2` random control)
//! - `F`: Pretrained `JAM-LIBERO-Small` + LoRA (`S2` pretrained)
//!
//! Plus negative controls: `shuffled_actions`, `shuffled_history`, `gate_closed_g0`,
//! `permuted_candidates_19`, `wrong_dt`, and `cross_episode_isolation`.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_head::{
    CandidateBinding, ForecastHeadV3, ForecastSupervisionTargets, PastExecutedAction,
    SuccessorPredictor, deterministic_action_embedding,
};
use tensvode_model_ir::{ClockProfileSpec, ObservationSiteContract};
use tensvode_model_jam::{
    JamAttentionLora, JamCompositeAdapterWeights, JamLayerWeights, JamPredictorConfig,
    JamResidualPredictor, JamSharedCausalPredictor, JamStandaloneBundle, JamWorldCondition,
};

use crate::compose_train::find_flag_val;
use crate::forecast_data::{
    OrderedTransitionSampleV3, check_repr_collapse_d16, fit_forecast_v3,
    group_split_ordered_transitions_v3,
};
use crate::jam_composite_train::{
    AdamWSlotState, CausalCompositeWindow, CompositeLossWeights, CompositeTrainingStage,
    composite_window_loss_and_grads, make_causal_history_for_window,
};

/// Per-group aggregated metrics across seeds on the blind test split (`D08` §7.3).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AblationGroupSummary {
    pub group_id: String,
    pub description: String,
    pub seeds_evaluated: Vec<u64>,
    pub mean_blind_successor_mse: f64,
    pub mean_blind_branched_top1: f64,
    pub paired_ci95_top1_vs_a: (f64, f64),
    pub p50_eval_latency_ms: f64,
    pub p95_eval_latency_ms: f64,
    pub repr_effective_rank_384: Option<f64>,
}

/// Negative-control verification results holding trained composite weights fixed (`D08` §7.3).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AblationNegativeControls {
    pub base_mse: f64,
    pub shuffled_actions_mse: f64,
    pub shuffled_history_mse: f64,
    pub gate_closed_g0_matches_a_exact: bool,
    pub permuted_19_candidates_max_diff: f32,
    pub wrong_dt_max_delta_shift: f32,
    pub cross_episode_prepend_max_diff: f32,
}

/// Complete machine-readable `A–F` controlled comparison & negative-control report (`D08`, `D10`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JamJevAblationReport {
    pub schema: String,
    pub data_provenance: String,
    pub real_business_prx_data_used: bool,
    pub seeds: Vec<u64>,
    pub steps_per_group: usize,
    pub train_families: usize,
    pub val_families: usize,
    pub calibrate_families: usize,
    pub blind_test_families: usize,
    pub train_group_digest: String,
    pub val_group_digest: String,
    pub calibrate_group_digest: String,
    pub blind_test_group_digest: String,
    pub groups: BTreeMap<String, AblationGroupSummary>,
    pub negative_controls: AblationNegativeControls,
    pub default_enable_jam_recommended: bool,
    pub decision_rationale: String,
}

/// Builds a same-architecture randomly initialized [`JamSharedCausalPredictor`] matching `cfg`
/// so Groups `C` and `E` strictly isolate pretrained weight benefit from architecture/parameter count!
#[must_use]
pub fn build_random_jam_predictor(cfg: &JamPredictorConfig, seed: u64) -> JamSharedCausalPredictor {
    let mut rng = seed ^ 0x4A41_4D5F_5241_4E44;
    let mut vec_init = |len: usize, scale: f32| -> Vec<f32> {
        (0..len)
            .map(|_| {
                rng = rng
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = ((rng >> 33) as f32 / (u32::MAX >> 1) as f32) - 1.0;
                u * scale
            })
            .collect()
    };
    let d = cfg.dim;
    let inner = cfg.inner_dim();
    let mlp = cfg.mlp_dim;
    let d_hid = cfg.delta_hidden_dim;
    let s_d = (1.0_f32 / (d as f32).sqrt()) * 0.5;
    let s_in = (1.0_f32 / (inner as f32).sqrt()) * 0.5;
    let s_mlp = (1.0_f32 / (mlp as f32).sqrt()) * 0.5;

    let mut layers = Vec::with_capacity(cfg.depth);
    for _ in 0..cfg.depth {
        layers.push(JamLayerWeights {
            norm_self_w: vec![1.0; d],
            norm_self_b: vec![0.0; d],
            self_qkv_w: vec_init(inner * 3 * d, s_d),
            self_out_w: vec_init(d * inner, s_in),
            self_out_b: vec![0.0; d],
            norm_cross_w: vec![1.0; d],
            norm_cross_b: vec![0.0; d],
            cross_norm_kv_w: vec![1.0; d],
            cross_norm_kv_b: vec![0.0; d],
            cross_q_w: vec_init(inner * d, s_d),
            cross_kv_w: vec_init(inner * 2 * d, s_d),
            cross_out_w: vec_init(d * inner, s_in),
            cross_out_b: vec![0.0; d],
            norm_ff_w: vec![1.0; d],
            norm_ff_b: vec![0.0; d],
            ffn_0_w: vec_init(mlp * d, s_d),
            ffn_0_b: vec![0.0; mlp],
            ffn_3_w: vec_init(d * mlp, s_mlp),
            ffn_3_b: vec![0.0; d],
        });
    }

    let n_ent = cfg.num_action_entities();
    let action_entity_pos = (n_ent > 1).then(|| vec_init(n_ent * d, 0.05));

    JamSharedCausalPredictor {
        config: *cfg,
        container_sha256: format!("random_jam_seed_{seed:016x}_{:0>40}", 0),
        action_norm_bounds: None,
        layers,
        final_norm_w: vec![1.0; d],
        final_norm_b: vec![0.0; d],
        time_net_0_w: vec_init(64 * 2, 0.25),
        time_net_0_b: vec![0.0; 64],
        time_net_2_w: vec_init(d * 64, 0.125),
        time_net_2_b: vec![0.0; d],
        rate_0_w: vec_init(d_hid * d, s_d),
        rate_0_b: vec![0.0; d_hid],
        rate_1_w: vec![1.0; d_hid],
        rate_1_b: vec![0.0; d_hid],
        rate_3_w: vec_init(d * d_hid, 0.05),
        rate_3_b: vec![0.0; d],
        action_proj_w: vec_init(d * cfg.action_entity_dim, 0.25),
        action_proj_b: vec![0.0; d],
        action_entity_pos,
        condition_type_w: vec_init(2 * d, 0.05),
        backend: None,
    }
}

/// Group B lightweight temporal MLP baseline consuming the exact same causal state history +
/// past executed actions + candidate action without JAM (`D08` §7.3).
struct TemporalHistoryMlpBaseline {
    latent_dim: usize,
    action_dim: usize,
    hidden_dim: usize,
    w1: Vec<f32>, // [hidden_dim, 2 * latent_dim + 2 * action_dim]
    b1: Vec<f32>, // [hidden_dim]
    w2: Vec<f32>, // [latent_dim, hidden_dim]
    b2: Vec<f32>, // [latent_dim]
    gate: f32,
}

impl TemporalHistoryMlpBaseline {
    fn new_seeded(latent_dim: usize, action_dim: usize, hidden_dim: usize, seed: u64) -> Self {
        let in_dim = 2 * latent_dim + 2 * action_dim;
        let mut rng = seed ^ 0x4752_505F_425F_544D;
        let mut draw = |scale: f32| -> f32 {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((rng >> 33) as f32 / (u32::MAX >> 1) as f32) - 1.0) * scale
        };
        let s1 = (1.0_f32 / (in_dim as f32).sqrt()) * 0.35;
        let s2 = (1.0_f32 / (hidden_dim as f32).sqrt()) * 0.35;
        Self {
            latent_dim,
            action_dim,
            hidden_dim,
            w1: (0..(hidden_dim * in_dim)).map(|_| draw(s1)).collect(),
            b1: vec![0.0; hidden_dim],
            w2: (0..(latent_dim * hidden_dim)).map(|_| draw(s2)).collect(),
            b2: vec![0.0; latent_dim],
            gate: 0.0,
        }
    }

    fn build_input_features(
        &self,
        prior_z: &[Vec<f32>],
        z_t: &[f32],
        past_act: &[PastExecutedAction],
        cand_act: &[f32],
    ) -> Vec<f32> {
        let mut mean_prev_z = vec![0.0_f32; self.latent_dim];
        if !prior_z.is_empty() {
            let inv = 1.0_f32 / (prior_z.len() as f32);
            for pz in prior_z {
                for (d, &v) in mean_prev_z.iter_mut().zip(pz.iter()) {
                    *d += v * inv;
                }
            }
        }
        let mut mean_prev_a = vec![0.0_f32; self.action_dim];
        if !past_act.is_empty() {
            let inv = 1.0_f32 / (past_act.len() as f32);
            for pa in past_act {
                for (d, &v) in mean_prev_a.iter_mut().zip(pa.semantic_vector.iter()) {
                    *d += v * inv;
                }
            }
        }
        let mut feat = Vec::with_capacity(2 * self.latent_dim + 2 * self.action_dim);
        feat.extend_from_slice(&mean_prev_z);
        feat.extend_from_slice(z_t);
        feat.extend_from_slice(&mean_prev_a);
        feat.extend_from_slice(cand_act);
        feat
    }

    fn predict_successor(
        &self,
        jev: &ForecastHeadV3,
        prior_z: &[Vec<f32>],
        z_t: &[f32],
        past_act: &[PastExecutedAction],
        cand_act: &[f32],
    ) -> CoreResult<Vec<f32>> {
        let b_i = jev.predictor.predict_latent(z_t, cand_act)?;
        if self.gate == 0.0 {
            return Ok(b_i);
        }
        let x = self.build_input_features(prior_z, z_t, past_act, cand_act);
        let in_dim = x.len();
        let mut h = vec![0.0_f64; self.hidden_dim];
        for r in 0..self.hidden_dim {
            let mut acc = f64::from(self.b1[r]);
            for c in 0..in_dim {
                acc += f64::from(self.w1[r * in_dim + c]) * f64::from(x[c]);
            }
            h[r] = acc.tanh();
        }
        let mut out = Vec::with_capacity(self.latent_dim);
        for d in 0..self.latent_dim {
            let mut acc = f64::from(self.b2[d]);
            for r in 0..self.hidden_dim {
                acc += f64::from(self.w2[d * self.hidden_dim + r]) * h[r];
            }
            out.push((f64::from(b_i[d]) + f64::from(self.gate) * acc) as f32);
        }
        Ok(out)
    }

    fn train_step(
        &mut self,
        jev: &ForecastHeadV3,
        win: &CausalCompositeWindow,
        clock: &ClockProfileSpec,
        lr: f32,
    ) -> CoreResult<()> {
        let Some(ref raw_next) = win.raw_observed_next else {
            return Ok(());
        };
        let hist = make_causal_history_for_window(jev, win, clock)?;
        let z_target = jev.target_encoder.encode_stop_grad(raw_next)?;
        let cand_act = &win.candidates[win.chosen_idx].semantic_vector;
        let b_i = jev.predictor.predict_latent(&hist.current_z_t, cand_act)?;
        let x = self.build_input_features(
            &hist.prior_z_states,
            &hist.current_z_t,
            &hist.past_executed_actions,
            cand_act,
        );
        let in_dim = x.len();
        let mut h = vec![0.0_f64; self.hidden_dim];
        for r in 0..self.hidden_dim {
            let mut acc = f64::from(self.b1[r]);
            for c in 0..in_dim {
                acc += f64::from(self.w1[r * in_dim + c]) * f64::from(x[c]);
            }
            h[r] = acc.tanh();
        }
        let mut delta = vec![0.0_f64; self.latent_dim];
        for d in 0..self.latent_dim {
            let mut acc = f64::from(self.b2[d]);
            for r in 0..self.hidden_dim {
                acc += f64::from(self.w2[d * self.hidden_dim + r]) * h[r];
            }
            delta[d] = acc;
        }
        let inv_d = 1.0_f64 / (self.latent_dim as f64);
        let g = f64::from(self.gate);
        let mut d_gate = 0.0_f64;
        let mut d_delta = vec![0.0_f64; self.latent_dim];
        for d in 0..self.latent_dim {
            let y_d = f64::from(b_i[d]) + g * delta[d];
            let dy = 2.0 * (y_d - f64::from(z_target[d])) * inv_d;
            d_gate += dy * delta[d];
            d_delta[d] = dy * g;
        }
        let lr64 = f64::from(lr);
        let mut d_h = vec![0.0_f64; self.hidden_dim];
        for d in 0..self.latent_dim {
            for r in 0..self.hidden_dim {
                d_h[r] += f64::from(self.w2[d * self.hidden_dim + r]) * d_delta[d];
                self.w2[d * self.hidden_dim + r] =
                    (f64::from(self.w2[d * self.hidden_dim + r]) - lr64 * d_delta[d] * h[r]) as f32;
            }
            self.b2[d] = (f64::from(self.b2[d]) - lr64 * d_delta[d]) as f32;
        }
        for r in 0..self.hidden_dim {
            let dz = d_h[r] * (1.0 - h[r] * h[r]);
            for c in 0..in_dim {
                self.w1[r * in_dim + c] =
                    (f64::from(self.w1[r * in_dim + c]) - lr64 * dz * f64::from(x[c])) as f32;
            }
            self.b1[r] = (f64::from(self.b1[r]) - lr64 * dz) as f32;
        }
        self.gate = (g - lr64 * d_gate) as f32;
        Ok(())
    }
}

/// Generates a deterministic multi-family branched counterfactual synthetic benchmark (`8` families
/// -> `5` train, `1` val, `1` calibrate, `1` blind_test; `3` steps per trajectory; `3` counterfactual
/// tool candidates per step whose transition outcome depends nonlinearly on *both* past history AND
/// the chosen tool action). Explicitly labeled `synthetic_branched_prx_proxy_v1` (`real_business_prx_data_used = false`).
pub fn build_synthetic_branched_benchmark(
    hidden_dim: usize,
    action_dim: usize,
) -> CoreResult<Vec<OrderedTransitionSampleV3>> {
    let tool_specs = [
        ("read_logs", 0.10_f32),
        ("run_targeted_test", 0.35_f32),
        ("request_context", 0.15_f32),
    ];
    let cands: Vec<CandidateBinding> = tool_specs
        .iter()
        .map(|&(name, cost)| CandidateBinding {
            action_id: name.to_string(),
            semantic_vector: deterministic_action_embedding(name, action_dim),
            expected_cost: cost,
            description: Some(name.to_string()),
        })
        .collect();

    let mut out = Vec::new();
    let mut traj_num = 1_u64;
    for fam_idx in 0..8_usize {
        let fam_id = format!("prx_proxy_family_{fam_idx:02}");
        for ep_local in 0..2_usize {
            let traj_id = format!("{fam_id}_ep{ep_local}");
            let mut h_prev = vec![0.0_f32; hidden_dim];
            let mut h_cur: Vec<f32> = (0..hidden_dim)
                .map(|j| {
                    let phase = ((fam_idx * 5 + ep_local * 3 + j) as f32) * 0.37;
                    phase.sin() * 0.6 + ((j as f32) * 0.19).cos() * 0.3
                })
                .collect();

            for step in 0..3_u64 {
                // History-dependent optimal tool choice (`h_cur[0] - h_prev[1]` determines whether
                // reading logs first or running targeted tests yields higher task progress).
                let hist_signal =
                    h_cur[0] - 0.8 * h_prev[1 % hidden_dim] + 0.3 * (step as f32 - 1.0);
                let best_idx = if hist_signal > 0.25 {
                    1 // run_targeted_test
                } else if hist_signal < -0.2 {
                    0 // read_logs
                } else {
                    2 // request_context
                };
                let chosen = &cands[best_idx];
                let next_h: Vec<f32> = (0..hidden_dim)
                    .map(|j| {
                        let a_val = chosen.semantic_vector[j % action_dim];
                        let hist_term = 0.45 * h_cur[j] - 0.30 * h_prev[(j + 1) % hidden_dim];
                        hist_term + 0.75 * a_val + 0.20 * (h_cur[(j + 2) % hidden_dim] * a_val)
                    })
                    .collect();

                let is_last = step == 2;
                out.push(OrderedTransitionSampleV3 {
                    family_id: fam_id.clone(),
                    trajectory_id: traj_id.clone(),
                    trajectory_num_id: traj_num,
                    step_t: step,
                    successor_step: if is_last { None } else { Some(step + 1) },
                    obs_time_s: (step as f32) * 0.05,
                    state_t: h_cur.clone(),
                    candidates: cands.clone(),
                    chosen_action_id: chosen.action_id.clone(),
                    observed_next: if is_last { None } else { Some(next_h.clone()) },
                    targets: ForecastSupervisionTargets {
                        task_value: Some(if best_idx == 1 { 0.95 } else { 0.80 }),
                        completion: if is_last { Some(1.0) } else { None },
                        compute_gain: Some(0.15 * hist_signal.tanh()),
                        ..Default::default()
                    },
                    terminal: is_last,
                });
                h_prev = h_cur;
                h_cur = next_h;
            }
            traj_num += 1;
        }
    }
    Ok(out)
}

fn samples_to_windows(
    samples: &[OrderedTransitionSampleV3],
    step_seconds: f32,
) -> Vec<CausalCompositeWindow> {
    let mut by_traj: BTreeMap<&str, Vec<&OrderedTransitionSampleV3>> = BTreeMap::new();
    for s in samples {
        by_traj.entry(s.trajectory_id.as_str()).or_default().push(s);
    }
    let mut windows = Vec::with_capacity(samples.len());
    for (tid, mut t_samples) in by_traj {
        t_samples.sort_by_key(|s| s.step_t);
        let mut prior_states = Vec::new();
        let mut past_acts = Vec::new();
        for s in t_samples {
            let chosen_idx = s
                .candidates
                .iter()
                .position(|c| c.action_id == s.chosen_action_id)
                .unwrap_or(0);
            windows.push(CausalCompositeWindow {
                episode_id: tid.to_string(),
                step_id: format!("{tid}_s{}", s.step_t),
                step_index: s.step_t,
                raw_prior_states: prior_states.clone(),
                past_actions: past_acts.clone(),
                raw_state_t: s.state_t.clone(),
                candidates: s.candidates.clone(),
                chosen_idx,
                raw_observed_next: s.observed_next.clone(),
                task_value_target: s.targets.task_value,
                compute_gain_target: s.targets.compute_gain,
            });
            prior_states.push(s.state_t.clone());
            past_acts.push(PastExecutedAction {
                action_id: s.candidates[chosen_idx].action_id.clone(),
                semantic_vector: s.candidates[chosen_idx].semantic_vector.clone(),
                planned_duration_s: step_seconds,
            });
        }
    }
    windows
}

#[allow(clippy::too_many_arguments)]
fn train_composite_quick(
    s0_head: &ForecastHeadV3,
    jam: Arc<JamSharedCausalPredictor>,
    stage: CompositeTrainingStage,
    train_windows: &[CausalCompositeWindow],
    steps: usize,
    lr: f32,
    bridge_rank: usize,
    lora_rank: usize,
    seed: u64,
    clock: &ClockProfileSpec,
) -> CoreResult<JamResidualPredictor> {
    let obs = ObservationSiteContract::from_runtime_feature_mode(
        "0".repeat(64),
        "epilogue.post_mix_norm",
        s0_head.hidden_dim,
        6,
        1,
        "cpu",
    )?;
    let adapters = JamCompositeAdapterWeights::try_new_seeded_with_jam_dim(
        s0_head.latent_dim,
        s0_head.action_dim,
        jam.config.dim,
        bridge_rank,
        seed,
    )?;
    let lora = if stage == CompositeTrainingStage::S2 {
        let target_layers: Vec<usize> = if jam.config.depth >= 2 {
            vec![jam.config.depth - 2, jam.config.depth - 1]
        } else {
            vec![0]
        };
        Some(JamAttentionLora::try_new_for_predictor(
            &jam,
            lora_rank,
            (lora_rank * 2) as f32,
            &target_layers,
            seed,
        )?)
    } else {
        None
    };
    let mut pred =
        JamResidualPredictor::try_new(s0_head.clone(), jam, adapters, lora, "ablation", obs)?;

    let sup: Vec<&CausalCompositeWindow> = train_windows
        .iter()
        .filter(|w| w.raw_observed_next.is_some())
        .collect();
    if sup.is_empty() {
        return Ok(pred);
    }

    let mut s_pin_w = AdamWSlotState::zeros(pred.adapters.p_in_weight.len());
    let mut s_pin_b = AdamWSlotState::zeros(pred.adapters.p_in_bias.len());
    let mut s_pc_w = AdamWSlotState::zeros(pred.adapters.p_cond_weight.len());
    let mut s_pc_b = AdamWSlotState::zeros(pred.adapters.p_cond_bias.len());
    let mut s_u = AdamWSlotState::zeros(pred.adapters.bridge.u_mat.len());
    let mut s_v = AdamWSlotState::zeros(pred.adapters.bridge.v_mat.len());
    let mut s_c = AdamWSlotState::zeros(pred.adapters.bridge.bias.len());
    let mut s_g = AdamWSlotState::zeros(1);
    let mut s_wv = AdamWSlotState::zeros(pred.jev_head.latent_dim);
    let mut s_bv = AdamWSlotState::zeros(1);
    let mut lora_slots: BTreeMap<(usize, String), (AdamWSlotState, AdamWSlotState)> =
        BTreeMap::new();
    if let Some(ref l) = pred.lora {
        for (k, site) in &l.sites {
            lora_slots.insert(
                k.clone(),
                (
                    AdamWSlotState::zeros(site.a_weight.len()),
                    AdamWSlotState::zeros(site.b_weight.len()),
                ),
            );
        }
    }

    let weights = CompositeLossWeights::default();
    for step in 0..steps {
        let win = sup[step % sup.len()];
        let (_, grads, dwv, dbv, _, _, act) =
            composite_window_loss_and_grads(&pred, win, stage, &weights, 0.01, clock)?;
        let b_sup = act[0] + act[1] + act[3];
        s_pin_w.step_if_supervised(
            &mut pred.adapters.p_in_weight,
            &grads.d_p_in_weight,
            b_sup,
            lr,
            0.01,
        )?;
        s_pin_b.step_if_supervised(
            &mut pred.adapters.p_in_bias,
            &grads.d_p_in_bias,
            b_sup,
            lr,
            0.0,
        )?;
        s_pc_w.step_if_supervised(
            &mut pred.adapters.p_cond_weight,
            &grads.d_p_cond_weight,
            b_sup,
            lr,
            0.01,
        )?;
        s_pc_b.step_if_supervised(
            &mut pred.adapters.p_cond_bias,
            &grads.d_p_cond_bias,
            b_sup,
            lr,
            0.0,
        )?;
        s_u.step_if_supervised(
            &mut pred.adapters.bridge.u_mat,
            &grads.bridge_bwd.d_u_mat,
            b_sup,
            lr,
            0.01,
        )?;
        s_v.step_if_supervised(
            &mut pred.adapters.bridge.v_mat,
            &grads.bridge_bwd.d_v_mat,
            b_sup,
            lr,
            0.01,
        )?;
        s_c.step_if_supervised(
            &mut pred.adapters.bridge.bias,
            &grads.bridge_bwd.d_bias,
            b_sup,
            lr,
            0.0,
        )?;
        let mut ga = [pred.adapters.bridge.gate];
        s_g.step_if_supervised(&mut ga, &[grads.bridge_bwd.d_gate], b_sup, lr, 0.0)?;
        pred.adapters.bridge.gate = ga[0];

        if stage == CompositeTrainingStage::S2 {
            let v_sup = act[1] + act[3];
            s_wv.step_if_supervised(
                &mut pred.jev_head.compute_value.w_value,
                &dwv,
                v_sup,
                lr,
                0.01,
            )?;
            let mut bva = [pred.jev_head.compute_value.b_value];
            s_bv.step_if_supervised(&mut bva, &[dbv], v_sup, lr, 0.0)?;
            pred.jev_head.compute_value.b_value = bva[0];
            if let Some(ref mut l) = pred.lora {
                for (k, site) in &mut l.sites {
                    if let (Some((da, db)), Some((sa, sb))) =
                        (grads.lora_grads.sites.get(k), lora_slots.get_mut(k))
                    {
                        sa.step_if_supervised(&mut site.a_weight, da, b_sup, lr, 0.01)?;
                        sb.step_if_supervised(&mut site.b_weight, db, b_sup, lr, 0.01)?;
                    }
                }
            }
        }
    }
    Ok(pred)
}

fn percentile_ms(samples_ms: &[f64], q: f64) -> f64 {
    if samples_ms.is_empty() {
        return 0.0;
    }
    let mut sorted = samples_ms.to_vec();
    sorted.sort_by(f64::total_cmp);
    let idx = (((sorted.len() - 1) as f64) * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn paired_bootstrap_ci(cand_hits: &[f64], base_hits: &[f64]) -> (f64, f64) {
    let n = cand_hits.len().min(base_hits.len());
    if n == 0 {
        return (0.0, 0.0);
    }
    let diffs: Vec<f64> = (0..n).map(|i| cand_hits[i] - base_hits[i]).collect();
    let mut boot = Vec::with_capacity(400);
    let mut rng: u64 = 0xAB1A_7104_2026_1225;
    for _ in 0..400 {
        let mut sum = 0.0_f64;
        for _ in 0..n {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            sum += diffs[((rng >> 33) as usize) % n];
        }
        boot.push(sum / (n as f64));
    }
    boot.sort_by(f64::total_cmp);
    (boot[10], boot[389])
}

/// Runs the complete `A–F` controlled comparison + negative-control suite (`D08` §7.3).
pub fn run_jam_jev_ablation_suite(
    pretrained_jam: Arc<JamSharedCausalPredictor>,
    samples: &[OrderedTransitionSampleV3],
    seeds: &[u64],
    steps_per_group: usize,
    real_business_prx_data_used: bool,
) -> CoreResult<JamJevAblationReport> {
    if seeds.len() < 3 {
        return Err(CoreError::Config(
            "D08 §7.3 A–F controlled ablation requires >= 3 random seeds",
        ));
    }
    let splits = group_split_ordered_transitions_v3(samples)?;
    let clock = ClockProfileSpec::default();
    let train_wins = samples_to_windows(&splits.train, clock.step_seconds);
    let blind_wins = samples_to_windows(&splits.blind_test, clock.step_seconds);
    let hidden_dim = splits.train[0].state_t.len();
    let action_dim = splits.train[0].candidates[0].semantic_vector.len();
    let latent_dim = hidden_dim.clamp(4, 16);
    let bridge_rank = 8_usize;
    let lora_rank = 8_usize;

    let mut group_mses: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    let mut group_hits: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    let mut group_lats: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    let mut last_f_pred: Option<JamResidualPredictor> = None;
    let mut last_s0_head: Option<ForecastHeadV3> = None;
    let mut f_384_rank: Option<f64> = None;

    for &seed in seeds {
        // Shared frozen state encoder & S0 linear baseline (Group A)
        let (s0_head, _, _, _) = fit_forecast_v3(
            hidden_dim,
            latent_dim,
            action_dim,
            &splits.train,
            steps_per_group,
            0.04,
            seed,
        )?;

        // Evaluate Group A
        for bw in &blind_wins {
            let t0 = Instant::now();
            let open = s0_head.forecast_open(&bw.raw_state_t, None, &bw.candidates, 0.01, None)?;
            group_lats
                .entry("A")
                .or_default()
                .push(t0.elapsed().as_secs_f64() * 1000.0);
            let chosen = &bw.candidates[bw.chosen_idx];
            group_hits.entry("A").or_default().push(
                if open.candidates[0].action_id == chosen.action_id {
                    1.0
                } else {
                    0.0
                },
            );
            if let Some(ref rn) = bw.raw_observed_next {
                let zn = s0_head.target_encoder.encode_stop_grad(rn)?;
                let zt = s0_head.encode_online_state(&bw.raw_state_t)?;
                let yp = s0_head
                    .predictor
                    .predict_latent(&zt, &chosen.semantic_vector)?;
                let mse = yp
                    .iter()
                    .zip(zn.iter())
                    .map(|(&a, &b)| {
                        let df = f64::from(a) - f64::from(b);
                        df * df
                    })
                    .sum::<f64>()
                    / (latent_dim as f64);
                group_mses.entry("A").or_default().push(mse);
            }
        }

        // Group B: Temporal MLP with identical history/conditions and frozen S0 encoder
        let mut mlp_b = TemporalHistoryMlpBaseline::new_seeded(latent_dim, action_dim, 24, seed);
        for st in 0..steps_per_group {
            mlp_b.train_step(&s0_head, &train_wins[st % train_wins.len()], &clock, 0.03)?;
        }
        for bw in &blind_wins {
            let t0 = Instant::now();
            let hist = make_causal_history_for_window(&s0_head, bw, &clock)?;
            let mut best_id = String::new();
            let mut best_score = f64::NEG_INFINITY;
            let mut chosen_pred = Vec::new();
            for (ci, cand) in bw.candidates.iter().enumerate() {
                let y = mlp_b.predict_successor(
                    &s0_head,
                    &hist.prior_z_states,
                    &hist.current_z_t,
                    &hist.past_executed_actions,
                    &cand.semantic_vector,
                )?;
                let val: f64 = f64::from(s0_head.compute_value.b_value)
                    + s0_head
                        .compute_value
                        .w_value
                        .iter()
                        .zip(y.iter())
                        .map(|(&w, &yv)| f64::from(w) * f64::from(yv))
                        .sum::<f64>()
                    - 0.01 * f64::from(cand.expected_cost);
                if val > best_score {
                    best_score = val;
                    best_id = cand.action_id.clone();
                }
                if ci == bw.chosen_idx {
                    chosen_pred = y;
                }
            }
            group_lats
                .entry("B")
                .or_default()
                .push(t0.elapsed().as_secs_f64() * 1000.0);
            group_hits.entry("B").or_default().push(
                if best_id == bw.candidates[bw.chosen_idx].action_id {
                    1.0
                } else {
                    0.0
                },
            );
            if let Some(ref rn) = bw.raw_observed_next {
                let zn = s0_head.target_encoder.encode_stop_grad(rn)?;
                let mse = chosen_pred
                    .iter()
                    .zip(zn.iter())
                    .map(|(&a, &b)| {
                        let df = f64::from(a) - f64::from(b);
                        df * df
                    })
                    .sum::<f64>()
                    / (latent_dim as f64);
                group_mses.entry("B").or_default().push(mse);
            }
        }

        // Groups C (random frozen JAM + bridge), D (pretrained frozen JAM + bridge),
        // E (random JAM + LoRA), F (pretrained JAM + LoRA)
        let rand_jam = Arc::new(build_random_jam_predictor(&pretrained_jam.config, seed));
        let specs: [(&str, Arc<JamSharedCausalPredictor>, CompositeTrainingStage); 4] = [
            ("C", Arc::clone(&rand_jam), CompositeTrainingStage::S1),
            ("D", Arc::clone(&pretrained_jam), CompositeTrainingStage::S1),
            ("E", Arc::clone(&rand_jam), CompositeTrainingStage::S2),
            ("F", Arc::clone(&pretrained_jam), CompositeTrainingStage::S2),
        ];

        for (gid, jam_inst, stg) in specs {
            let trained = train_composite_quick(
                &s0_head,
                jam_inst,
                stg,
                &train_wins,
                steps_per_group,
                0.008,
                bridge_rank,
                lora_rank,
                seed,
                &clock,
            )?;
            let mut states_384 = Vec::new();
            for bw in &blind_wins {
                let t0 = Instant::now();
                let hist = make_causal_history_for_window(&trained.jev_head, bw, &clock)?;
                if gid == "F" {
                    states_384.push(trained.adapters.project_state(&hist.current_z_t));
                }
                let open = trained.jev_head.forecast_open_with_predictor(
                    &bw.raw_state_t,
                    Some(&hist),
                    None,
                    &bw.candidates,
                    0.01,
                    None,
                    &trained,
                )?;
                group_lats
                    .entry(gid)
                    .or_default()
                    .push(t0.elapsed().as_secs_f64() * 1000.0);
                let chosen = &bw.candidates[bw.chosen_idx];
                group_hits.entry(gid).or_default().push(
                    if open.candidates[0].action_id == chosen.action_id {
                        1.0
                    } else {
                        0.0
                    },
                );
                if let Some(ref rn) = bw.raw_observed_next {
                    let zn = trained.jev_head.target_encoder.encode_stop_grad(rn)?;
                    let pc = open
                        .candidates
                        .iter()
                        .find(|c| c.action_id == chosen.action_id)
                        .ok_or(CoreError::InvalidLayout("missing chosen candidate"))?;
                    let mse = pc
                        .predicted_successor
                        .iter()
                        .zip(zn.iter())
                        .map(|(&a, &b)| {
                            let df = f64::from(a) - f64::from(b);
                            df * df
                        })
                        .sum::<f64>()
                        / (latent_dim as f64);
                    group_mses.entry(gid).or_default().push(mse);
                }
            }
            if gid == "F" {
                if states_384.len() >= 2
                    && let Ok(diag) = check_repr_collapse_d16(&states_384)
                {
                    f_384_rank = Some(diag.effective_rank);
                }
                last_f_pred = Some(trained);
            }
        }
        last_s0_head = Some(s0_head);
    }

    // Run negative controls on the trained Group F model!
    let f_model = last_f_pred.ok_or(CoreError::Config("missing Group F model"))?;
    let a_model = last_s0_head.ok_or(CoreError::Config("missing Group A model"))?;
    let neg_controls = evaluate_negative_controls(&f_model, &a_model, &blind_wins, &clock)?;

    let jam_arch_tag = format!(
        "JAM ({}D/{}L)",
        pretrained_jam.config.dim, pretrained_jam.config.depth
    );
    let desc_d = format!("Pretrained frozen {jam_arch_tag} + trained bridge (S1 pretrained)");
    let desc_f = format!("Pretrained {jam_arch_tag} + LoRA joint update (S2 pretrained)");
    let descriptions: [(&str, &str); 6] = [
        ("A", "Repaired JEV v3 linear head (S0 baseline)"),
        (
            "B",
            "Temporal MLP consuming identical history & conditions without JAM",
        ),
        (
            "C",
            "Same-architecture random frozen JAM + trained bridge (S1 random)",
        ),
        ("D", desc_d.as_str()),
        (
            "E",
            "Same-architecture random JAM + LoRA joint update (S2 random)",
        ),
        ("F", desc_f.as_str()),
    ];
    let a_hits = group_hits.get("A").cloned().unwrap_or_default();
    let mut groups = BTreeMap::new();
    for (gid, desc) in descriptions {
        let mses = group_mses.get(gid).cloned().unwrap_or_default();
        let hits = group_hits.get(gid).cloned().unwrap_or_default();
        let lats = group_lats.get(gid).cloned().unwrap_or_default();
        let mean_mse = mses.iter().sum::<f64>() / (mses.len().max(1) as f64);
        let mean_top1 = hits.iter().sum::<f64>() / (hits.len().max(1) as f64);
        let ci = if gid == "A" {
            (0.0, 0.0)
        } else {
            paired_bootstrap_ci(&hits, &a_hits)
        };
        groups.insert(
            gid.to_string(),
            AblationGroupSummary {
                group_id: gid.to_string(),
                description: desc.to_string(),
                seeds_evaluated: seeds.to_vec(),
                mean_blind_successor_mse: mean_mse,
                mean_blind_branched_top1: mean_top1,
                paired_ci95_top1_vs_a: ci,
                p50_eval_latency_ms: percentile_ms(&lats, 0.50),
                p95_eval_latency_ms: percentile_ms(&lats, 0.95),
                repr_effective_rank_384: if gid == "F" { f_384_rank } else { None },
            },
        );
    }

    // Honest N5 deployment recommendation (`TV-JAM-JEV-Dev-2fad443.md` §1 & §9):
    // Without real production PRX blind-test data (`real_business_prx_data_used == false`) or
    // without meeting all N5 thresholds (+2pp over strongest lightweight baseline, CI lower > 0,
    // beating matched random group, and P95 latency increase <= 20%), deliver JAM as an OPTIONAL
    // backend with default OFF!
    let best_light_top1 = groups["A"]
        .mean_blind_branched_top1
        .max(groups["B"].mean_blind_branched_top1);
    let best_light_p95 = groups["A"]
        .p95_eval_latency_ms
        .max(groups["B"].p95_eval_latency_ms)
        .max(1e-6);
    let f_sum = &groups["F"];
    let e_sum = &groups["E"];
    let latency_ok = f_sum.p95_eval_latency_ms <= best_light_p95 * 1.20;
    let gain_ok = (f_sum.mean_blind_branched_top1 - best_light_top1) >= 0.02
        && f_sum.paired_ci95_top1_vs_a.0 > 0.0
        && f_sum.mean_blind_branched_top1 > e_sum.mean_blind_branched_top1;
    let default_enable = real_business_prx_data_used && gain_ok && latency_ok;
    let rationale = if !real_business_prx_data_used {
        format!(
            "Deliver JAM as verified optional backend (default OFF): real production PRX counterfactual logs have not yet been evaluated in N5, and full {}-layer {}D JAM carries higher CPU latency than linear JEV.",
            pretrained_jam.config.depth, pretrained_jam.config.dim
        )
    } else if default_enable {
        "All N5 blind-test gain, random-control superiority, and P95 latency criteria met."
            .to_string()
    } else {
        "Deliver JAM as verified optional backend (default OFF): N5 +2pp / CI>0 / <=20% P95 latency threshold not simultaneously satisfied against lightweight baseline.".to_string()
    };

    let count_fams = |xs: &[OrderedTransitionSampleV3]| -> usize {
        xs.iter()
            .map(|s| s.family_id.as_str())
            .collect::<std::collections::BTreeSet<_>>()
            .len()
    };

    Ok(JamJevAblationReport {
        schema: "tv-jam-jev-ablation-report/v1".to_string(),
        data_provenance: if real_business_prx_data_used {
            "real_prx_grouped_blind_test".to_string()
        } else {
            "synthetic_branched_prx_proxy_v1".to_string()
        },
        real_business_prx_data_used,
        seeds: seeds.to_vec(),
        steps_per_group,
        train_families: count_fams(&splits.train),
        val_families: count_fams(&splits.val),
        calibrate_families: count_fams(&splits.calibrate),
        blind_test_families: count_fams(&splits.blind_test),
        train_group_digest: splits.train_group_digest,
        val_group_digest: splits.val_group_digest,
        calibrate_group_digest: splits.calibrate_group_digest,
        blind_test_group_digest: splits.blind_test_group_digest,
        groups,
        negative_controls: neg_controls,
        default_enable_jam_recommended: default_enable,
        decision_rationale: rationale,
    })
}

fn evaluate_negative_controls(
    f_model: &JamResidualPredictor,
    _a_model: &ForecastHeadV3,
    blind_wins: &[CausalCompositeWindow],
    clock: &ClockProfileSpec,
) -> CoreResult<AblationNegativeControls> {
    let mut base_mses = Vec::new();
    let mut shuf_act_mses = Vec::new();
    let mut shuf_hist_mses = Vec::new();

    for bw in blind_wins {
        let Some(ref rn) = bw.raw_observed_next else {
            continue;
        };
        let zn = f_model.jev_head.target_encoder.encode_stop_grad(rn)?;
        let hist = make_causal_history_for_window(&f_model.jev_head, bw, clock)?;
        let chosen = &bw.candidates[bw.chosen_idx];
        let wrong_cand = &bw.candidates[(bw.chosen_idx + 1) % bw.candidates.len()];

        let s_base = f_model.predict_batch(&hist, std::slice::from_ref(chosen))?;
        let s_shuf_a = f_model.predict_batch(&hist, std::slice::from_ref(wrong_cand))?;

        let mut hist_rev = hist.clone();
        hist_rev.prior_z_states.reverse();
        hist_rev.past_executed_actions.reverse();
        let s_shuf_h = f_model.predict_batch(&hist_rev, std::slice::from_ref(chosen))?;

        let mse_of = |y: &[f32]| -> f64 {
            y.iter()
                .zip(zn.iter())
                .map(|(&a, &b)| {
                    let df = f64::from(a) - f64::from(b);
                    df * df
                })
                .sum::<f64>()
                / (zn.len().max(1) as f64)
        };
        base_mses.push(mse_of(&s_base[0].next_jev));
        shuf_act_mses.push(mse_of(&s_shuf_a[0].next_jev));
        shuf_hist_mses.push(mse_of(&s_shuf_h[0].next_jev));
    }

    // 1. `gate_closed_g0`: closing `g = 0` matches linear branch `b_i` bit-for-bit!
    let mut closed = f_model.clone();
    closed.adapters.bridge.gate = 0.0;
    let probe_win = &blind_wins[0];
    let probe_hist = make_causal_history_for_window(&closed.jev_head, probe_win, clock)?;
    let closed_succ = closed.predict_batch(&probe_hist, &probe_win.candidates)?;
    let mut g0_exact = true;
    for (s, c) in closed_succ.iter().zip(probe_win.candidates.iter()) {
        let lin = closed
            .jev_head
            .predictor
            .predict_latent(&probe_hist.current_z_t, &c.semantic_vector)?;
        if s.next_jev.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            != lin.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        {
            g0_exact = false;
        }
    }

    // 2. `permuted_19_candidates`: 19 candidates forward vs reversed + chunk=3 vs chunk=19!
    let a_dim = f_model.jev_head.action_dim;
    let cands_19: Vec<CandidateBinding> = (0..19)
        .map(|i| {
            let name = format!("tool_cand_{i:02}");
            CandidateBinding {
                action_id: name.clone(),
                semantic_vector: deterministic_action_embedding(&name, a_dim),
                expected_cost: (i as f32) * 0.02,
                description: Some(name),
            }
        })
        .collect();
    let mut cands_19_rev = cands_19.clone();
    cands_19_rev.reverse();
    let mut f_chunk3 = f_model.clone();
    f_chunk3.candidate_chunk_size = 3;
    let mut f_chunk19 = f_model.clone();
    f_chunk19.candidate_chunk_size = 19;
    let out_fwd = f_chunk3.predict_batch(&probe_hist, &cands_19)?;
    let out_rev = f_chunk19.predict_batch(&probe_hist, &cands_19_rev)?;
    let mut perm_max_diff = 0.0_f32;
    for s in &out_fwd {
        let r = out_rev
            .iter()
            .find(|x| x.action_id == s.action_id)
            .ok_or(CoreError::InvalidLayout("missing 19-cand entry"))?;
        for (&u, &v) in s.next_jev.iter().zip(r.next_jev.iter()) {
            perm_max_diff = perm_max_diff.max((u - v).abs());
        }
    }

    // 3. `wrong_dt`: changing `dt` from `0.05s` to `0.20s` changes JAM World predicted delta!
    let jam_d = f_model.jam.config.dim;
    let act_d = f_model.jam.config.action_dim;
    let z_jam = vec![0.15_f32; jam_d];
    let act_vec = vec![0.25_f32; act_d];
    let m1 = [true];
    let out_dt05 = f_model.jam.forward_world(
        &z_jam,
        1,
        1,
        &[0.0],
        &[true],
        &[0],
        &JamWorldCondition::NormalizedRobotActions {
            actions: &act_vec,
            mask: &m1,
            action_time: &[0.05],
            horizon: 1,
        },
        None,
    )?;
    let out_dt20 = f_model.jam.forward_world(
        &z_jam,
        1,
        1,
        &[0.0],
        &[true],
        &[0],
        &JamWorldCondition::NormalizedRobotActions {
            actions: &act_vec,
            mask: &m1,
            action_time: &[0.20],
            horizon: 1,
        },
        None,
    )?;
    let wrong_dt_shift = out_dt05
        .delta
        .iter()
        .zip(out_dt20.delta.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);

    // 4. `cross_episode_isolation`: prepending an earlier episode (`episode_id = 77` before `episode_id = 0`)
    //    changes post-boundary predictions by `0.0`!
    let single_ep = f_model.jam.forward_world(
        &z_jam,
        1,
        1,
        &[0.05],
        &[true],
        &[0],
        &JamWorldCondition::NormalizedRobotActions {
            actions: &act_vec,
            mask: &m1,
            action_time: &[0.05],
            horizon: 1,
        },
        None,
    )?;
    let mut two_z = vec![0.85_f32; jam_d];
    two_z.extend_from_slice(&z_jam);
    let mut two_act = vec![-0.9_f32; act_d];
    two_act.extend_from_slice(&act_vec);
    let cross_ep = f_model.jam.forward_world(
        &two_z,
        1,
        2,
        &[0.0, 0.05],
        &[true, true],
        &[77, 0],
        &JamWorldCondition::NormalizedRobotActions {
            actions: &two_act,
            mask: &[true, true],
            action_time: &[0.05, 0.05],
            horizon: 1,
        },
        None,
    )?;
    let cross_ep_diff = single_ep
        .delta
        .iter()
        .zip(cross_ep.delta[jam_d..2 * jam_d].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);

    let mean_of = |xs: &[f64]| xs.iter().sum::<f64>() / (xs.len().max(1) as f64);
    Ok(AblationNegativeControls {
        base_mse: mean_of(&base_mses),
        shuffled_actions_mse: mean_of(&shuf_act_mses),
        shuffled_history_mse: mean_of(&shuf_hist_mses),
        gate_closed_g0_matches_a_exact: g0_exact,
        permuted_19_candidates_max_diff: perm_max_diff,
        wrong_dt_max_delta_shift: wrong_dt_shift,
        cross_episode_prepend_max_diff: cross_ep_diff,
    })
}

/// CLI handler for `tv-train compose ablate-jam --predictor-dir "$PRED" --out "$REPORT_JSON" [--steps <N>]`.
pub fn run_compose_ablate_jam_cli(args: &[String]) -> CoreResult<String> {
    let pred_dir = find_flag_val(args, "--predictor-dir").ok_or(CoreError::Config(
        "tv-train compose ablate-jam requires --predictor-dir <jam_predictor_bundle>",
    ))?;
    let out_path = find_flag_val(args, "--out").ok_or(CoreError::Config(
        "tv-train compose ablate-jam requires --out <report.json>",
    ))?;
    let steps = find_flag_val(args, "--steps")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(10)
        .max(2);

    let bundle = JamStandaloneBundle::load_verified(Path::new(pred_dir))?;
    if bundle.parent_reads() != 0 {
        return Err(CoreError::ArtifactVerify(
            "ablate-jam observed non-zero parent_reads on standalone predictor bundle",
        ));
    }
    let jam = Arc::new(JamSharedCausalPredictor::from_bundle(&bundle)?);
    let samples = build_synthetic_branched_benchmark(16, 8)?;
    let report = run_jam_jev_ablation_suite(jam, &samples, &[101, 202, 303], steps, false)?;
    let json = serde_json::to_string_pretty(&report)
        .map_err(|e| CoreError::IoError(format!("serialize ablation report: {e}")))?;
    if let Some(parent) = Path::new(out_path).parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", parent.display())))?;
    }
    fs::write(out_path, &json).map_err(|e| CoreError::IoError(format!("write {out_path}: {e}")))?;
    Ok(json)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use tensvode_core_config::{DocValue, parse_json_doc};
    use tensvode_model_jam::{
        JamPredictorConfig, JamPredictorManifest, JamStandaloneBundle,
        encode_canonical_predictor_safetensors, load_composite_release_strict,
        resolve_composite_release_dir,
    };

    use crate::compose_train::execute_tv_train_compose;

    fn write_compact_test_jam_bundle(out_dir: &Path) {
        let cfg = JamPredictorConfig {
            dim: 384,
            depth: 2,
            heads: 2,
            dim_head: 16,
            mlp_dim: 64,
            delta_hidden_dim: 64,
            action_dim: 7,
            action_entity_dim: 7,
            action_chunk_size: 8,
            context_length: 12,
            reference_dt: 0.05,
            policy_horizon_seconds: 0.4,
            transition_loss_reference_dt: 0.05,
            qk_rms_norm_self: true,
            qk_rms_norm_cross: true,
            qk_rms_norm_eps: 1e-6,
            layer_norm_eps: 1e-5,
            physical_time: true,
        };
        let specs = tensvode_model_jam::expected_predictor_tensor_specs(&cfg);
        let mut rng = 0x5EED_4A41_4D38_u64;
        let mut tensors = Vec::with_capacity(specs.len());
        for (name, shape) in specs {
            let n: usize = shape.iter().product();
            let is_norm_w = name.ends_with("norm_self.weight")
                || name.ends_with("norm_cross.weight")
                || name.ends_with("norm_kv.weight")
                || name.ends_with("norm_ff.weight")
                || name == "final_norm.weight"
                || name == "latent_rate_head.1.weight";
            let is_bias = name.ends_with(".bias");
            let values: Vec<f32> = if is_norm_w {
                vec![1.0; n]
            } else if is_bias {
                vec![0.0; n]
            } else {
                (0..n)
                    .map(|_| {
                        rng = rng
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1_442_695_040_888_963_407);
                        (((rng >> 33) as f32 / (u32::MAX >> 1) as f32) - 1.0) * 0.02
                    })
                    .collect()
            };
            tensors.push(tensvode_model_ir::HeadTensorEntry {
                name,
                shape,
                values,
            });
        }
        let (st_bytes, idx_entries) = encode_canonical_predictor_safetensors(&tensors).unwrap();
        fs::create_dir_all(out_dir).unwrap();
        let idx_json = serde_json::to_string_pretty(&idx_entries).unwrap();
        let total_elems: usize = idx_entries.iter().map(|e| e.elements).sum();
        let manifest = JamPredictorManifest {
            schema: "tv-jam-predictor/v1".to_string(),
            profile: "jam-384-unit".to_string(),
            upstream_code_repo: "Mengmouxu/JAM".to_string(),
            upstream_code_revision: "ac0b960aee6094338eafd2398bc810e922ea742d".to_string(),
            upstream_weights_repo: "unit".to_string(),
            upstream_weights_revision: "unit".to_string(),
            source_format_version: 2,
            source_ckpt_bytes: 1024,
            source_ckpt_sha256: "8".repeat(64),
            safetensors_file: "predictor.safetensors".to_string(),
            safetensors_bytes: st_bytes.len() as u64,
            container_sha256: tensvode_model_ir::sha256_hex(&st_bytes),
            tensor_index_file: "tensor_index.json".to_string(),
            tensor_index_sha256: tensvode_model_ir::sha256_hex(idx_json.as_bytes()),
            tensor_count: idx_entries.len(),
            total_elements: total_elems,
            raw_tensor_bytes: total_elems * 4,
            input_contract: "pre_encoded_state_384".to_string(),
            action_norm_bounds: None,
            model_card_url: "https://huggingface.co/Mengmouxu/JAM-LIBERO-Small".to_string(),
            license_attribution: "unit".to_string(),
            config: cfg,
        };
        fs::write(out_dir.join("predictor.safetensors"), &st_bytes).unwrap();
        fs::write(out_dir.join("tensor_index.json"), idx_json.as_bytes()).unwrap();
        fs::write(
            out_dir.join("predictor.json"),
            serde_json::to_string_pretty(&manifest).unwrap().as_bytes(),
        )
        .unwrap();
    }

    #[test]
    fn d01_d08_exhaustive_head_schema_mor_symmetry_s0_s1_s2_resume_and_af_suite() {
        let root: PathBuf =
            std::env::temp_dir().join(format!("tv_d01_d08_jam_jev_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        // 1. Prepare multi-episode Tier0 decision steps with real transitions (`e1`: s1->s2, `e2`: s3->s4, `e3` val: s5->s6).
        let steps_jsonl = concat!(
            "{\"schema\":\"tv-decision-step-v1\",\"step_id\":\"s1\",\"episode_id\":\"e1\",\"split\":\"train\",\"prompt_text\":\"inspect build failure logs\",\"candidate_actions\":[\"read_logs\",\"run_tests\",\"ask_user\"],\"chosen_index\":0,\"outcome_reward\":0.9,\"next_state_id\":\"s2\"}\n",
            "{\"schema\":\"tv-decision-step-v1\",\"step_id\":\"s2\",\"episode_id\":\"e1\",\"split\":\"train\",\"prompt_text\":\"run targeted unit test\",\"candidate_actions\":[\"read_logs\",\"run_tests\",\"ask_user\"],\"chosen_index\":1,\"outcome_reward\":1.0}\n",
            "{\"schema\":\"tv-decision-step-v1\",\"step_id\":\"s3\",\"episode_id\":\"e2\",\"split\":\"train\",\"prompt_text\":\"check cargo lock conflict\",\"candidate_actions\":[\"read_logs\",\"run_tests\",\"ask_user\"],\"chosen_index\":0,\"outcome_reward\":0.85,\"next_state_id\":\"s4\"}\n",
            "{\"schema\":\"tv-decision-step-v1\",\"step_id\":\"s4\",\"episode_id\":\"e2\",\"split\":\"train\",\"prompt_text\":\"verify clean test output\",\"candidate_actions\":[\"read_logs\",\"run_tests\",\"ask_user\"],\"chosen_index\":1,\"outcome_reward\":0.95}\n",
            "{\"schema\":\"tv-decision-step-v1\",\"step_id\":\"s5\",\"episode_id\":\"e3\",\"split\":\"val\",\"prompt_text\":\"audit unseen error trace\",\"candidate_actions\":[\"read_logs\",\"run_tests\",\"ask_user\"],\"chosen_index\":0,\"outcome_reward\":0.9,\"next_state_id\":\"s6\"}\n",
            "{\"schema\":\"tv-decision-step-v1\",\"step_id\":\"s6\",\"episode_id\":\"e3\",\"split\":\"val\",\"prompt_text\":\"confirm unseen fix green\",\"candidate_actions\":[\"read_logs\",\"run_tests\",\"ask_user\"],\"chosen_index\":1,\"outcome_reward\":1.0}\n"
        );
        let steps_path = root.join("steps.jsonl");
        fs::write(&steps_path, steps_jsonl).unwrap();

        let feat_dir = root.join("features");
        execute_tv_train_compose(&[
            "tv-train".into(),
            "compose".into(),
            "extract".into(),
            "--model".into(),
            "tier0".into(),
            "--steps".into(),
            steps_path.to_string_lossy().into(),
            "--out".into(),
            feat_dir.to_string_lossy().into(),
        ])
        .unwrap();

        // 2. D01 / F03 negative control: unknown `--head-schema` fails closed BEFORE creating output dir!
        let bad_out = root.join("bad_unknown_out");
        let err_unknown = execute_tv_train_compose(&[
            "tv-train".into(),
            "compose".into(),
            "train".into(),
            "--model".into(),
            "tier0".into(),
            "--features".into(),
            feat_dir.to_string_lossy().into(),
            "--head-schema".into(),
            "unknown".into(),
            "--out".into(),
            bad_out.to_string_lossy().into(),
        ]);
        assert!(err_unknown.is_err());
        assert!(
            !bad_out.exists(),
            "unknown --head-schema must fail before writing output"
        );

        // 3. D01 / F03 negative control: `--head-schema v3 --predictor jam-residual` without `--predictor-dir` fails before writing output!
        let bad_v3_out = root.join("bad_v3_missing_pred");
        let err_missing_pred = execute_tv_train_compose(&[
            "tv-train".into(),
            "compose".into(),
            "train".into(),
            "--model".into(),
            "tier0".into(),
            "--features".into(),
            feat_dir.to_string_lossy().into(),
            "--head-schema".into(),
            "v3".into(),
            "--predictor".into(),
            "jam-residual".into(),
            "--out".into(),
            bad_v3_out.to_string_lossy().into(),
        ]);
        assert!(err_missing_pred.is_err());
        assert!(!bad_v3_out.exists());

        // 4. D01 / F06: Fresh `--head-schema v2` has all 8 MoR experts distinct initially AND post-train,
        //    plus `10 + 10` checkpoint resume matches `20` uninterrupted steps bit-for-bit!
        let v2_full_dir = root.join("v2_20");
        let v2_10_dir = root.join("v2_10");
        let v2_res_dir = root.join("v2_10_resumed");
        let v2_ckpt = root.join("v2_10.ckpt.json");
        let spec_10 = root.join("spec_10.json");
        fs::write(&spec_10, r#"{"steps":10,"lr":0.08}"#).unwrap();

        let v2_full_json = execute_tv_train_compose(&[
            "tv-train".into(),
            "compose".into(),
            "train".into(),
            "--model".into(),
            "tier0".into(),
            "--features".into(),
            feat_dir.to_string_lossy().into(),
            "--head-schema".into(),
            "v2".into(),
            "--out".into(),
            v2_full_dir.to_string_lossy().into(),
        ])
        .unwrap();
        let v2_doc = parse_json_doc(&v2_full_json).unwrap();
        assert_eq!(
            v2_doc
                .get("mor_distinct_initial_experts")
                .and_then(DocValue::as_usize),
            Some(8)
        );
        assert_eq!(
            v2_doc
                .get("mor_distinct_post_train_experts")
                .and_then(DocValue::as_usize),
            Some(8)
        );
        assert!(
            v2_doc
                .get("mor_top_expert_ablation_delta")
                .and_then(DocValue::as_f64)
                .unwrap()
                > 1e-6
        );

        let spec_20 = root.join("spec_20.json");
        fs::write(&spec_20, r#"{"steps":20,"lr":0.08}"#).unwrap();
        let v2_20_lr08_dir = root.join("v2_20_lr08");
        let j_20 = parse_json_doc(
            &execute_tv_train_compose(&[
                "tv-train".into(),
                "compose".into(),
                "train".into(),
                "--model".into(),
                "tier0".into(),
                "--features".into(),
                feat_dir.to_string_lossy().into(),
                "--head-schema".into(),
                "v2".into(),
                "--spec".into(),
                spec_20.to_string_lossy().into(),
                "--out".into(),
                v2_20_lr08_dir.to_string_lossy().into(),
            ])
            .unwrap(),
        )
        .unwrap();
        execute_tv_train_compose(&[
            "tv-train".into(),
            "compose".into(),
            "train".into(),
            "--model".into(),
            "tier0".into(),
            "--features".into(),
            feat_dir.to_string_lossy().into(),
            "--head-schema".into(),
            "v2".into(),
            "--spec".into(),
            spec_10.to_string_lossy().into(),
            "--save-ckpt".into(),
            v2_ckpt.to_string_lossy().into(),
            "--out".into(),
            v2_10_dir.to_string_lossy().into(),
        ])
        .unwrap();
        let j_res = parse_json_doc(
            &execute_tv_train_compose(&[
                "tv-train".into(),
                "compose".into(),
                "train".into(),
                "--model".into(),
                "tier0".into(),
                "--features".into(),
                feat_dir.to_string_lossy().into(),
                "--head-schema".into(),
                "v2".into(),
                "--spec".into(),
                spec_10.to_string_lossy().into(),
                "--resume-ckpt".into(),
                v2_ckpt.to_string_lossy().into(),
                "--out".into(),
                v2_res_dir.to_string_lossy().into(),
            ])
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            j_20.get("bundle_sha256").and_then(DocValue::as_str),
            j_res.get("bundle_sha256").and_then(DocValue::as_str),
            "v2 10+10 resumed bundle must match 20 uninterrupted steps bit-for-bit"
        );

        // 5. D01 / D08 S0 (`--head-schema v3 --predictor linear`) emits real `tv-jev-forecast/v3` (NEVER v1!).
        let v1_dir = root.join("v1_out");
        let s0_dir = root.join("v3_s0_out");
        let j_v1 = parse_json_doc(
            &execute_tv_train_compose(&[
                "tv-train".into(),
                "compose".into(),
                "train".into(),
                "--model".into(),
                "tier0".into(),
                "--features".into(),
                feat_dir.to_string_lossy().into(),
                "--head-schema".into(),
                "v1".into(),
                "--out".into(),
                v1_dir.to_string_lossy().into(),
            ])
            .unwrap(),
        )
        .unwrap();
        let j_s0 = parse_json_doc(
            &execute_tv_train_compose(&[
                "tv-train".into(),
                "compose".into(),
                "train".into(),
                "--model".into(),
                "tier0".into(),
                "--features".into(),
                feat_dir.to_string_lossy().into(),
                "--head-schema".into(),
                "v3".into(),
                "--predictor".into(),
                "linear".into(),
                "--out".into(),
                s0_dir.to_string_lossy().into(),
            ])
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            j_v1.get("head_schema").and_then(DocValue::as_str),
            Some("tv-compose-head-v1")
        );
        assert_eq!(
            j_s0.get("head_schema").and_then(DocValue::as_str),
            Some("tv-jev-forecast/v3")
        );
        assert_ne!(
            j_v1.get("bundle_sha256").and_then(DocValue::as_str),
            j_s0.get("bundle_sha256").and_then(DocValue::as_str)
        );
        assert!(s0_dir.join("readout.safetensors").is_file());
        assert!(s0_dir.join("decision_config.json").is_file());

        // 6. D08 S1 & S2 (`--head-schema v3 --predictor jam-residual`) + finite-diff check + S2 save/resume parity!
        let pred_dir = root.join("jam_pred_bundle");
        write_compact_test_jam_bundle(&pred_dir);

        let rec_s1 = root.join("recipe_s1.json");
        fs::write(
            &rec_s1,
            r#"{"stage":"S1","steps":3,"s0_warmup_steps":6,"batch_size":2,"lr":0.008,"bridge_rank":4,"run_grad_check":true}"#,
        )
        .unwrap();
        let s1_out = root.join("s1_release");
        let j_s1 = parse_json_doc(
            &execute_tv_train_compose(&[
                "tv-train".into(),
                "compose".into(),
                "train".into(),
                "--model".into(),
                "tier0".into(),
                "--features".into(),
                feat_dir.to_string_lossy().into(),
                "--head-schema".into(),
                "v3".into(),
                "--predictor".into(),
                "jam-residual".into(),
                "--predictor-dir".into(),
                pred_dir.to_string_lossy().into(),
                "--recipe".into(),
                rec_s1.to_string_lossy().into(),
                "--out".into(),
                s1_out.to_string_lossy().into(),
            ])
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            j_s1.get("composite_schema").and_then(DocValue::as_str),
            Some("tv-jev-jam-composite/v1")
        );
        assert_eq!(
            j_s1.get("frozen_jam_verified").and_then(DocValue::as_bool),
            Some(true)
        );
        assert!(
            j_s1.get("grad_check_open_max_rel_err")
                .and_then(DocValue::as_f64)
                .unwrap()
                <= 1e-3
        );

        // S2 4 uninterrupted steps vs 2 + 2 resumed steps parity!
        let rec_s2_4 = root.join("recipe_s2_4.json");
        fs::write(
            &rec_s2_4,
            r#"{"stage":"S2","steps":4,"s0_warmup_steps":6,"batch_size":1,"lr":0.006,"bridge_rank":4,"lora_rank":4,"lora_alpha":8.0,"run_grad_check":true}"#,
        )
        .unwrap();
        let rec_s2_2 = root.join("recipe_s2_2.json");
        fs::write(
            &rec_s2_2,
            r#"{"stage":"S2","steps":2,"s0_warmup_steps":6,"batch_size":1,"lr":0.006,"bridge_rank":4,"lora_rank":4,"lora_alpha":8.0,"run_grad_check":false}"#,
        )
        .unwrap();
        let s2_full_out = root.join("s2_4_release");
        let s2_half_out = root.join("s2_2_release");
        let s2_res_out = root.join("s2_2_resumed_release");
        let s2_ckpt = root.join("ckpts/s2_step2.train_ckpt.json");

        let j_s2_4 = parse_json_doc(
            &execute_tv_train_compose(&[
                "tv-train".into(),
                "compose".into(),
                "train".into(),
                "--model".into(),
                "tier0".into(),
                "--features".into(),
                feat_dir.to_string_lossy().into(),
                "--head-schema".into(),
                "v3".into(),
                "--predictor".into(),
                "jam-residual".into(),
                "--predictor-dir".into(),
                pred_dir.to_string_lossy().into(),
                "--recipe".into(),
                rec_s2_4.to_string_lossy().into(),
                "--out".into(),
                s2_full_out.to_string_lossy().into(),
            ])
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            j_s2_4
                .get("lora_disable_restores_parent")
                .and_then(DocValue::as_bool),
            Some(true)
        );

        execute_tv_train_compose(&[
            "tv-train".into(),
            "compose".into(),
            "train".into(),
            "--model".into(),
            "tier0".into(),
            "--features".into(),
            feat_dir.to_string_lossy().into(),
            "--head-schema".into(),
            "v3".into(),
            "--predictor".into(),
            "jam-residual".into(),
            "--predictor-dir".into(),
            pred_dir.to_string_lossy().into(),
            "--recipe".into(),
            rec_s2_2.to_string_lossy().into(),
            "--save-ckpt".into(),
            s2_ckpt.to_string_lossy().into(),
            "--out".into(),
            s2_half_out.to_string_lossy().into(),
        ])
        .unwrap();
        execute_tv_train_compose(&[
            "tv-train".into(),
            "compose".into(),
            "train".into(),
            "--model".into(),
            "tier0".into(),
            "--features".into(),
            feat_dir.to_string_lossy().into(),
            "--head-schema".into(),
            "v3".into(),
            "--predictor".into(),
            "jam-residual".into(),
            "--predictor-dir".into(),
            pred_dir.to_string_lossy().into(),
            "--recipe".into(),
            rec_s2_2.to_string_lossy().into(),
            "--resume-ckpt".into(),
            s2_ckpt.to_string_lossy().into(),
            "--out".into(),
            s2_res_out.to_string_lossy().into(),
        ])
        .unwrap();

        let (p_full, _, _) =
            load_composite_release_strict(&resolve_composite_release_dir(&s2_full_out).unwrap())
                .unwrap();
        let (p_res, _, _) =
            load_composite_release_strict(&resolve_composite_release_dir(&s2_res_out).unwrap())
                .unwrap();
        assert_eq!(p_full.adapters, p_res.adapters);
        assert_eq!(p_full.lora, p_res.lora);
        assert_eq!(p_full.jev_head.compute_value, p_res.jev_head.compute_value);

        // 7. D08 A–F 3-seed controlled comparison + negative controls!
        let loaded_jam = JamStandaloneBundle::load_verified(&pred_dir).unwrap();
        let jam_arc = Arc::new(JamSharedCausalPredictor::from_bundle(&loaded_jam).unwrap());
        let bench = build_synthetic_branched_benchmark(16, 6).unwrap();
        let ab_rep = run_jam_jev_ablation_suite(jam_arc, &bench, &[11, 22, 33], 4, false).unwrap();
        assert_eq!(ab_rep.groups.len(), 6);
        assert!(ab_rep.negative_controls.gate_closed_g0_matches_a_exact);
        assert!(ab_rep.negative_controls.permuted_19_candidates_max_diff <= 1e-5);
        assert!(ab_rep.negative_controls.wrong_dt_max_delta_shift > 1e-6);
        assert_eq!(ab_rep.negative_controls.cross_episode_prepend_max_diff, 0.0);
        assert!(!ab_rep.default_enable_jam_recommended);

        let _ = fs::remove_dir_all(&root);
    }
}
