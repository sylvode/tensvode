//! `D08` Composite `JEV v3 × JAM-Small` analytical loss, causal episode windowing, AdamW slot
//! state, separated training checkpoint types, and two-stage central finite-difference gradient
//! verification (`g = 0` and `g != 0`).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_head::{
    CandidateBinding, CausalHistory, ForecastHeadV3, ForecastSupervisionTargets,
    PastExecutedAction, deterministic_action_embedding,
};
use tensvode_model_ir::{ClockProfileSpec, CostNormalizationSpec, sha256_hex};
use tensvode_model_jam::{JamAttentionLora, JamResidualPredictor, JamSharedCausalPredictor};

use crate::compose_train::ExtractedFeatureRow;
use crate::forecast_data::OrderedTransitionSampleV3;

/// Schema identifier for separated training checkpoints (NEVER emitted inside serving releases).
pub const TV_JEV_JAM_TRAIN_CKPT_SCHEMA_V1: &str = "tv-jev-jam-train-ckpt/v1";

/// Training stage selector (`D08` §7.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompositeTrainingStage {
    /// `S0`: Repaired JEV v3 linear head & readout baseline.
    S0,
    /// `S1`: Frozen JAM + frozen `S0` & target encoder; trainable `P_in, P_cond, U, V, c, g`.
    S1,
    /// `S2`: `S1` + designated JEV `ComputeValueHead` (`w_value, b_value, w_gain, b_gain`) + JAM last-2-layer `[4, 5]` attention LoRA (`rank = 8`).
    S2,
}

impl CompositeTrainingStage {
    pub fn parse_strict(raw: &str) -> CoreResult<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "S0" => Ok(Self::S0),
            "S1" => Ok(Self::S1),
            "S2" => Ok(Self::S2),
            _ => Err(CoreError::Config(
                "unsupported composite training stage; expected `S0`, `S1`, or `S2`",
            )),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::S0 => "S0",
            Self::S1 => "S1",
            Self::S2 => "S2",
        }
    }
}

/// Loss term weights for `S1`/`S2` composite training (`D08` §7.2).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompositeLossWeights {
    pub successor: f32,
    pub value: f32,
    pub cost: f32,
    pub ranking: f32,
}

impl Default for CompositeLossWeights {
    fn default() -> Self {
        Self {
            successor: 1.0,
            value: 0.2,
            cost: 0.1,
            ranking: 0.1,
        }
    }
}

/// Recipe configuration for `tv-train compose train --head-schema v3 --recipe <json>` (`D08`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JamCompositeRecipe {
    #[serde(default = "default_stage_s1")]
    pub stage: String,
    #[serde(default = "default_steps")]
    pub steps: usize,
    #[serde(default = "default_s0_warmup_steps")]
    pub s0_warmup_steps: usize,
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,
    #[serde(default = "default_lr")]
    pub lr: f32,
    #[serde(default = "default_weight_decay")]
    pub weight_decay: f32,
    #[serde(default = "default_grad_clip")]
    pub grad_clip_norm: f32,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default = "default_latent_dim")]
    pub jev_latent_dim: usize,
    #[serde(default = "default_action_dim")]
    pub action_dim: usize,
    #[serde(default = "default_bridge_rank")]
    pub bridge_rank: usize,
    #[serde(default = "default_lora_rank")]
    pub lora_rank: usize,
    #[serde(default = "default_lora_alpha")]
    pub lora_alpha: f32,
    #[serde(default = "default_cost_lambda")]
    pub cost_lambda: f32,
    #[serde(default)]
    pub cost_spec: CostNormalizationSpec,
    #[serde(default)]
    pub action_cost_estimates_ms: BTreeMap<String, u64>,
    #[serde(default)]
    pub paired_step_compute_gains: BTreeMap<String, f32>,
    #[serde(default = "default_true")]
    pub run_grad_check: bool,
    #[serde(default)]
    pub allow_degrade_to_linear: bool,
    #[serde(default)]
    pub loss_weights: CompositeLossWeights,
}

fn default_stage_s1() -> String {
    "S1".to_string()
}
const fn default_steps() -> usize {
    16
}
const fn default_s0_warmup_steps() -> usize {
    24
}
const fn default_batch_size() -> usize {
    4
}
const fn default_lr() -> f32 {
    0.008
}
const fn default_weight_decay() -> f32 {
    0.01
}
const fn default_grad_clip() -> f32 {
    1.0
}
const fn default_seed() -> u64 {
    20_261_225
}
const fn default_latent_dim() -> usize {
    16
}
const fn default_action_dim() -> usize {
    8
}
const fn default_bridge_rank() -> usize {
    16
}
const fn default_lora_rank() -> usize {
    8
}
const fn default_lora_alpha() -> f32 {
    16.0
}
pub const fn default_cost_lambda() -> f32 {
    0.05
}
const fn default_true() -> bool {
    true
}

impl Default for JamCompositeRecipe {
    fn default() -> Self {
        Self {
            stage: default_stage_s1(),
            steps: default_steps(),
            s0_warmup_steps: default_s0_warmup_steps(),
            batch_size: default_batch_size(),
            lr: default_lr(),
            weight_decay: default_weight_decay(),
            grad_clip_norm: default_grad_clip(),
            seed: default_seed(),
            jev_latent_dim: default_latent_dim(),
            action_dim: default_action_dim(),
            bridge_rank: default_bridge_rank(),
            lora_rank: default_lora_rank(),
            lora_alpha: default_lora_alpha(),
            cost_lambda: default_cost_lambda(),
            cost_spec: CostNormalizationSpec::default(),
            action_cost_estimates_ms: BTreeMap::new(),
            paired_step_compute_gains: BTreeMap::new(),
            run_grad_check: true,
            allow_degrade_to_linear: false,
            loss_weights: CompositeLossWeights::default(),
        }
    }
}

impl JamCompositeRecipe {
    pub fn validate(&self) -> CoreResult<CompositeTrainingStage> {
        let st = CompositeTrainingStage::parse_strict(&self.stage)?;
        if self.steps == 0
            || self.batch_size == 0
            || self.bridge_rank == 0
            || self.lora_rank == 0
            || self.jev_latent_dim == 0
            || self.action_dim < 2
        {
            return Err(CoreError::Config(
                "JamCompositeRecipe requires positive steps, batch_size, ranks, latent_dim, and action_dim >= 2",
            ));
        }
        if !self.lr.is_finite()
            || self.lr <= 0.0
            || !self.weight_decay.is_finite()
            || self.weight_decay < 0.0
            || !self.grad_clip_norm.is_finite()
            || self.grad_clip_norm <= 0.0
            || !self.lora_alpha.is_finite()
            || self.lora_alpha <= 0.0
            || !self.cost_lambda.is_finite()
            || self.cost_lambda < 0.0
            || self
                .paired_step_compute_gains
                .values()
                .any(|v| !v.is_finite())
        {
            return Err(CoreError::NumericalFault(
                "non-finite or out-of-range scalar in JamCompositeRecipe",
            ));
        }
        self.cost_spec.validate()?;
        Ok(st)
    }
}

/// Causal trajectory window sample pairing a step `t` with its strictly prior episode history (`D06`, `D07`).
#[derive(Clone, Debug)]
pub struct CausalCompositeWindow {
    pub episode_id: String,
    pub step_id: String,
    pub step_index: u64,
    pub raw_prior_states: Vec<Vec<f32>>,
    pub past_actions: Vec<PastExecutedAction>,
    pub raw_state_t: Vec<f32>,
    pub candidates: Vec<CandidateBinding>,
    pub chosen_idx: usize,
    pub raw_observed_next: Option<Vec<f32>>,
    pub task_value_target: Option<f32>,
    pub compute_gain_target: Option<f32>,
}

/// Simple deterministic FP32 AdamW buffer state for separated training checkpoints (`D02`, `D08`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AdamWSlotState {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub step: u64,
}

impl AdamWSlotState {
    #[must_use]
    pub fn zeros(len: usize) -> Self {
        Self {
            m: vec![0.0; len],
            v: vec![0.0; len],
            step: 0,
        }
    }

    /// Updates `params` in place ONLY when `active_supervision_count > 0` (`D08` §7.2: skips
    /// unsupervised parameter groups so zero-count losses never apply spurious weight decay!).
    pub fn step_if_supervised(
        &mut self,
        params: &mut [f32],
        grads: &[f32],
        active_supervision_count: usize,
        lr: f32,
        weight_decay: f32,
    ) -> CoreResult<()> {
        if active_supervision_count == 0 {
            return Ok(());
        }
        if params.len() != grads.len()
            || self.m.len() != params.len()
            || self.v.len() != params.len()
        {
            return Err(CoreError::InvalidLayout("AdamWSlotState length mismatch"));
        }
        self.step = self.step.saturating_add(1);
        let beta1 = 0.9_f64;
        let beta2 = 0.999_f64;
        let eps = 1e-8_f64;
        let lr64 = f64::from(lr);
        let wd64 = f64::from(weight_decay);
        let bc1 = 1.0 - beta1.powi(self.step.min(i32::MAX as u64) as i32);
        let bc2 = 1.0 - beta2.powi(self.step.min(i32::MAX as u64) as i32);

        for i in 0..params.len() {
            let g = f64::from(grads[i]);
            if !g.is_finite() {
                return Err(CoreError::NumericalFault("non-finite gradient in AdamW"));
            }
            let p = f64::from(params[i]);
            let m_new = beta1 * f64::from(self.m[i]) + (1.0 - beta1) * g;
            let v_new = beta2 * f64::from(self.v[i]) + (1.0 - beta2) * g * g;
            self.m[i] = m_new as f32;
            self.v[i] = v_new as f32;
            let m_hat = m_new / bc1;
            let v_hat = v_new / bc2;
            let p_decayed = p * (1.0 - lr64 * wd64);
            params[i] = (p_decayed - lr64 * m_hat / (v_hat.sqrt() + eps)) as f32;
        }
        Ok(())
    }
}

/// Standalone training checkpoint (`tv-jev-jam-train-ckpt/v1`) isolated from serving bundles (`D02`, `D08`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JamCompositeTrainCheckpoint {
    pub schema: String,
    pub stage: String,
    pub base_model_sha256: String,
    pub jam_predictor_sha256: String,
    pub global_step: usize,
    pub data_cursor: usize,
    pub rng_state: u64,
    pub trainable_whitelist: Vec<String>,
    pub frozen_mask: Vec<String>,
    pub p_in_weight: Vec<f32>,
    pub p_in_bias: Vec<f32>,
    pub p_cond_weight: Vec<f32>,
    pub p_cond_bias: Vec<f32>,
    pub bridge_u: Vec<f32>,
    pub bridge_v: Vec<f32>,
    pub bridge_bias: Vec<f32>,
    pub bridge_gate: f32,
    pub jev_w_value: Vec<f32>,
    pub jev_b_value: f32,
    pub jev_w_gain: Vec<f32>,
    pub jev_b_gain: f32,
    pub lora: Option<JamAttentionLora>,
    pub opt_slots: BTreeMap<String, AdamWSlotState>,
}

/// Two-stage central finite-difference gradient verification receipt (`D08` §7.2).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompositeGradCheckReceipt {
    pub zero_gate_output_bit_identical: bool,
    pub zero_gate_grad_analytical: f64,
    pub zero_gate_grad_finite_diff: f64,
    pub zero_gate_rel_err: f64,
    pub open_gate_max_rel_err: f64,
    pub open_gate_max_abs_err: f64,
    pub checked_groups: Vec<String>,
}

pub fn compute_f32_slices_sha256(slices: &[&[f32]]) -> String {
    let mut raw = Vec::new();
    for s in slices {
        raw.extend_from_slice(&(s.len() as u64).to_le_bytes());
        for &v in *s {
            raw.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    sha256_hex(&raw)
}

pub fn compute_jam_frozen_digest(jam: &JamSharedCausalPredictor) -> String {
    let mut raw = Vec::new();
    for layer in &jam.layers {
        for s in [
            layer.norm_self_w.as_slice(),
            layer.norm_self_b.as_slice(),
            layer.self_qkv_w.as_slice(),
            layer.self_out_w.as_slice(),
            layer.self_out_b.as_slice(),
            layer.norm_cross_w.as_slice(),
            layer.norm_cross_b.as_slice(),
            layer.cross_norm_kv_w.as_slice(),
            layer.cross_norm_kv_b.as_slice(),
            layer.cross_q_w.as_slice(),
            layer.cross_kv_w.as_slice(),
            layer.cross_out_w.as_slice(),
            layer.cross_out_b.as_slice(),
            layer.norm_ff_w.as_slice(),
            layer.norm_ff_b.as_slice(),
            layer.ffn_0_w.as_slice(),
            layer.ffn_0_b.as_slice(),
            layer.ffn_3_w.as_slice(),
            layer.ffn_3_b.as_slice(),
        ] {
            for &v in s {
                raw.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
    }
    if let Some(ref ent_pos) = jam.action_entity_pos {
        for &v in ent_pos {
            raw.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    for s in [
        jam.final_norm_w.as_slice(),
        jam.final_norm_b.as_slice(),
        jam.time_net_0_w.as_slice(),
        jam.time_net_0_b.as_slice(),
        jam.time_net_2_w.as_slice(),
        jam.time_net_2_b.as_slice(),
        jam.rate_0_w.as_slice(),
        jam.rate_0_b.as_slice(),
        jam.rate_1_w.as_slice(),
        jam.rate_1_b.as_slice(),
        jam.rate_3_w.as_slice(),
        jam.rate_3_b.as_slice(),
        jam.action_proj_w.as_slice(),
        jam.action_proj_b.as_slice(),
        jam.condition_type_w.as_slice(),
    ] {
        for &v in s {
            raw.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    sha256_hex(&raw)
}

fn build_row_candidate_bindings_with_costs(
    row: &ExtractedFeatureRow,
    action_dim: usize,
    action_costs_ms: Option<&BTreeMap<String, u64>>,
    cost_spec: &CostNormalizationSpec,
) -> CoreResult<Vec<CandidateBinding>> {
    cost_spec.validate()?;
    let mut staged: Vec<(String, Vec<f32>)> = Vec::with_capacity(row.candidate_count);
    for idx in 0..row.candidate_count {
        let (act_id, sem) =
            if idx < row.candidate_actions.len() && !row.candidate_actions[idx].trim().is_empty() {
                let lbl = &row.candidate_actions[idx];
                (lbl.clone(), deterministic_action_embedding(lbl, action_dim))
            } else {
                let mut one_hot = vec![0.0_f32; action_dim];
                one_hot[idx % action_dim] = 1.0;
                (format!("action_{idx}"), one_hot)
            };
        staged.push((act_id, sem));
    }

    // §3.3 / A-N3-02: Derive expected_cost strictly from action-ID-bound host estimate metadata
    // (`min(estimate_ms / reference_ms, cap)`) or uniform `0.0` cost-free policy — NEVER positional `idx * 0.25`.
    let resolved_costs: Vec<f32> = match action_costs_ms.filter(|m| !m.is_empty()) {
        None => vec![0.0_f32; staged.len()],
        Some(cost_map) => {
            let mut per_cand = Vec::with_capacity(staged.len());
            let mut any_missing = false;
            for (act_id, _) in &staged {
                if let Some(&est_ms) = cost_map.get(act_id) {
                    per_cand.push(cost_spec.normalize_estimate_ms(est_ms)? as f32);
                } else {
                    any_missing = true;
                    break;
                }
            }
            if any_missing {
                if cost_spec.allow_cost_free_policy {
                    vec![0.0_f32; staged.len()]
                } else {
                    return Err(CoreError::Config(
                        "partial candidate cost metadata without allow_cost_free_policy (§3.3)",
                    ));
                }
            } else {
                per_cand
            }
        }
    };

    let mut out = Vec::with_capacity(staged.len());
    for ((act_id, sem), expected_cost) in staged.into_iter().zip(resolved_costs) {
        out.push(CandidateBinding {
            action_id: act_id.clone(),
            semantic_vector: sem,
            expected_cost,
            description: Some(act_id),
        });
    }
    Ok(out)
}

/// Orders feature rows within each episode along real `step_id -> next_state_id` chains (never
/// renumbering unrelated rows to `0 -> 1`) and builds causal history windows (`D07`, `F08`).
pub fn build_episode_windows_from_rows(
    rows: &[&ExtractedFeatureRow],
    action_dim: usize,
    step_seconds: f32,
) -> CoreResult<(Vec<OrderedTransitionSampleV3>, Vec<CausalCompositeWindow>)> {
    build_episode_windows_from_rows_with_supervision(
        rows,
        action_dim,
        step_seconds,
        None,
        &CostNormalizationSpec::default(),
        None,
    )
}

/// Action-ID-cost-bound and paired-gain-masked causal episode window builder (`§2.2` P0 #8, `A-N3-02`).
pub fn build_episode_windows_from_rows_with_supervision(
    rows: &[&ExtractedFeatureRow],
    action_dim: usize,
    step_seconds: f32,
    action_costs_ms: Option<&BTreeMap<String, u64>>,
    cost_spec: &CostNormalizationSpec,
    paired_compute_gains: Option<&BTreeMap<String, f32>>,
) -> CoreResult<(Vec<OrderedTransitionSampleV3>, Vec<CausalCompositeWindow>)> {
    if let Some(gains) = paired_compute_gains
        && gains.values().any(|v| !v.is_finite())
    {
        return Err(CoreError::NumericalFault(
            "non-finite paired counterfactual compute_gain target",
        ));
    }
    let mut by_ep: BTreeMap<&str, Vec<&ExtractedFeatureRow>> = BTreeMap::new();
    for &r in rows {
        by_ep.entry(r.episode_id.as_str()).or_default().push(r);
    }

    let mut ordered_v3 = Vec::with_capacity(rows.len());
    let mut windows = Vec::with_capacity(rows.len());

    for (ep_idx, (ep_id, ep_rows)) in by_ep.into_iter().enumerate() {
        let by_step: BTreeMap<&str, &ExtractedFeatureRow> =
            ep_rows.iter().map(|&r| (r.step_id.as_str(), r)).collect();
        let pointed_to: BTreeSet<&str> = ep_rows
            .iter()
            .filter_map(|r| r.next_state_id.as_deref())
            .collect();

        // Walk each chain starting from roots (nodes not pointed to by any predecessor in the episode).
        let mut roots: Vec<&ExtractedFeatureRow> = ep_rows
            .iter()
            .copied()
            .filter(|r| !pointed_to.contains(r.step_id.as_str()))
            .collect();
        roots.sort_by(|a, b| a.step_id.cmp(&b.step_id));

        let mut visited = BTreeSet::new();
        for root in roots {
            let mut chain: Vec<&ExtractedFeatureRow> = Vec::new();
            let mut cur_opt = Some(root);
            while let Some(cur) = cur_opt {
                if !visited.insert(cur.step_id.as_str()) {
                    break;
                }
                chain.push(cur);
                cur_opt = cur
                    .next_state_id
                    .as_deref()
                    .and_then(|nid| by_step.get(nid).copied());
            }

            let mut prior_states: Vec<Vec<f32>> = Vec::new();
            let mut past_actions: Vec<PastExecutedAction> = Vec::new();
            for (t_idx, &row) in chain.iter().enumerate() {
                let cands = build_row_candidate_bindings_with_costs(
                    row,
                    action_dim,
                    action_costs_ms,
                    cost_spec,
                )?;
                let chosen = &cands[row.chosen_index];
                let step_t = t_idx as u64;
                let succ_step = row.next_hidden.as_ref().map(|_| step_t + 1);
                let paired_gain = paired_compute_gains.and_then(|m| m.get(&row.step_id).copied());
                ordered_v3.push(OrderedTransitionSampleV3 {
                    family_id: format!("fam_{ep_id}"),
                    trajectory_id: ep_id.to_string(),
                    trajectory_num_id: (ep_idx + 1) as u64,
                    step_t,
                    successor_step: succ_step,
                    obs_time_s: (t_idx as f32) * step_seconds,
                    state_t: row.hidden.clone(),
                    candidates: cands.clone(),
                    chosen_action_id: chosen.action_id.clone(),
                    observed_next: row.next_hidden.clone(),
                    targets: ForecastSupervisionTargets {
                        task_value: Some(row.outcome_reward),
                        completion: if row.next_hidden.is_none() {
                            Some(row.outcome_reward.clamp(0.0, 1.0))
                        } else {
                            None
                        },
                        compute_gain: paired_gain,
                        ..Default::default()
                    },
                    terminal: row.next_hidden.is_none(),
                });

                windows.push(CausalCompositeWindow {
                    episode_id: ep_id.to_string(),
                    step_id: row.step_id.clone(),
                    step_index: step_t,
                    raw_prior_states: prior_states.clone(),
                    past_actions: past_actions.clone(),
                    raw_state_t: row.hidden.clone(),
                    candidates: cands.clone(),
                    chosen_idx: row.chosen_index,
                    raw_observed_next: row.next_hidden.clone(),
                    task_value_target: Some(row.outcome_reward),
                    compute_gain_target: paired_gain,
                });

                prior_states.push(row.hidden.clone());
                past_actions.push(PastExecutedAction {
                    action_id: chosen.action_id.clone(),
                    semantic_vector: chosen.semantic_vector.clone(),
                    planned_duration_s: step_seconds,
                });
            }
        }
    }
    Ok((ordered_v3, windows))
}

pub fn make_causal_history_for_window(
    jev_head: &ForecastHeadV3,
    win: &CausalCompositeWindow,
    clock: &ClockProfileSpec,
) -> CoreResult<CausalHistory> {
    let mut prior_z = Vec::with_capacity(win.raw_prior_states.len());
    for s in &win.raw_prior_states {
        prior_z.push(jev_head.encode_online_state(s)?);
    }
    let current_z_t = jev_head.encode_online_state(&win.raw_state_t)?;
    let total_t = prior_z.len() + 1;
    let state_times_s: Vec<f32> = (0..total_t)
        .map(|i| (i as f32) * clock.step_seconds)
        .collect();
    Ok(CausalHistory {
        prior_z_states: prior_z,
        current_z_t,
        past_executed_actions: win.past_actions.clone(),
        state_times_s,
        state_valid: vec![true; total_t],
        episode_ids: vec![0_i64; total_t],
        clock_profile: clock.clone(),
    })
}

/// Computes exact composite loss & parameter gradients on a single [`CausalCompositeWindow`] (`D08`).
#[allow(clippy::type_complexity)]
pub fn composite_window_loss_and_grads(
    pred: &JamResidualPredictor,
    win: &CausalCompositeWindow,
    stage: CompositeTrainingStage,
    weights: &CompositeLossWeights,
    cost_lambda: f32,
    clock: &ClockProfileSpec,
) -> CoreResult<(
    f64,
    tensvode_model_jam::JamAdapterGradients,
    Vec<f32>,
    f32,
    Vec<f32>,
    f32,
    [usize; 4],
)> {
    let d = pred.jev_head.latent_dim;
    let a = pred.jev_head.action_dim;
    let jam_d = pred.adapters.jam_dim;
    let rank = pred.adapters.bridge.rank;
    let hist = make_causal_history_for_window(&pred.jev_head, win, clock)?;
    let chosen_cand = &win.candidates[win.chosen_idx];

    let mut total_loss = 0.0_f64;
    let mut active_counts = [0_usize; 4]; // [succ, val, cost, rank]

    let use_rank = weights.ranking > 0.0 && win.candidates.len() >= 2;
    let mut cand_ys_64: Vec<Vec<f64>> = Vec::with_capacity(win.candidates.len());
    let zero_d = vec![0.0_f32; d];
    let gate64 = f64::from(pred.adapters.bridge.gate);
    let mut y_chosen_f32 = Vec::new();
    if use_rank {
        for (ci, cand) in win.candidates.iter().enumerate() {
            let b_i = pred
                .jev_head
                .predictor
                .predict_latent(&hist.current_z_t, &cand.semantic_vector)?;
            let (yi_f32, g_probe) = pred.forward_backward_candidate_train(&hist, cand, &zero_d)?;
            if ci == win.chosen_idx {
                y_chosen_f32 = yi_f32;
            }
            cand_ys_64.push(
                b_i.iter()
                    .zip(g_probe.bridge_bwd.delta.iter())
                    .map(|(&b, &del)| f64::from(b) + gate64 * f64::from(del))
                    .collect(),
            );
        }
    } else {
        let b_i = pred
            .jev_head
            .predictor
            .predict_latent(&hist.current_z_t, &chosen_cand.semantic_vector)?;
        let (yi_f32, g_probe) =
            pred.forward_backward_candidate_train(&hist, chosen_cand, &zero_d)?;
        y_chosen_f32 = yi_f32;
        cand_ys_64.push(
            b_i.iter()
                .zip(g_probe.bridge_bwd.delta.iter())
                .map(|(&b, &del)| f64::from(b) + gate64 * f64::from(del))
                .collect(),
        );
    }
    let y_chosen = y_chosen_f32;
    let y_chosen_64 = if use_rank {
        cand_ys_64[win.chosen_idx].clone()
    } else {
        cand_ys_64[0].clone()
    };

    let mut d_y_per_cand: Vec<Vec<f32>> = if use_rank {
        vec![vec![0.0_f32; d]; win.candidates.len()]
    } else {
        vec![vec![0.0_f32; d]; 1]
    };
    let chosen_slot = if use_rank { win.chosen_idx } else { 0 };

    let mut d_w_value = vec![0.0_f32; d];
    let mut d_b_value = 0.0_f32;
    let mut d_w_gain = vec![0.0_f32; d];
    let mut d_b_gain = 0.0_f32;

    // 1. Successor MSE term (only when real `raw_observed_next` is present; stop-grad target encoder!)
    if weights.successor > 0.0
        && let Some(ref raw_next) = win.raw_observed_next
    {
        let z_target = pred.jev_head.target_encoder.encode_stop_grad(raw_next)?;
        let ws = f64::from(weights.successor);
        let inv_d = 1.0_f64 / (d as f64);
        let mut mse = 0.0_f64;
        for j in 0..d {
            let diff = y_chosen_64[j] - f64::from(z_target[j]);
            mse += diff * diff * inv_d;
            d_y_per_cand[chosen_slot][j] += (ws * 2.0 * diff * inv_d) as f32;
        }
        total_loss += ws * mse;
        active_counts[0] = 1;
    }

    // 2. Task-value term on predicted successor `y_chosen`
    if weights.value > 0.0
        && let Some(v_tgt) = win.task_value_target
    {
        let wv = f64::from(weights.value);
        let v_pred: f64 = f64::from(pred.jev_head.compute_value.b_value)
            + pred
                .jev_head
                .compute_value
                .w_value
                .iter()
                .zip(y_chosen_64.iter())
                .map(|(&w, &y)| f64::from(w) * y)
                .sum::<f64>();
        let err = v_pred - f64::from(v_tgt);
        total_loss += wv * err * err;
        let dv = wv * 2.0 * err;
        for j in 0..d {
            d_y_per_cand[chosen_slot][j] +=
                (dv * f64::from(pred.jev_head.compute_value.w_value[j])) as f32;
            if stage == CompositeTrainingStage::S2 {
                d_w_value[j] += (dv * y_chosen_64[j]) as f32;
            }
        }
        if stage == CompositeTrainingStage::S2 {
            d_b_value += dv as f32;
        }
        active_counts[1] = 1;
    }

    // 3. Current-state compute-gain / cost term on `z_t` (separated from candidate successor!)
    if stage == CompositeTrainingStage::S2
        && weights.cost > 0.0
        && let Some(g_tgt) = win.compute_gain_target
    {
        let wc = f64::from(weights.cost);
        let g_pred: f64 = f64::from(pred.jev_head.compute_value.b_gain)
            + pred
                .jev_head
                .compute_value
                .w_gain
                .iter()
                .zip(hist.current_z_t.iter())
                .map(|(&w, &z)| f64::from(w) * f64::from(z))
                .sum::<f64>();
        let err = g_pred - f64::from(g_tgt);
        total_loss += wc * err * err;
        let dg = wc * 2.0 * err;
        for j in 0..d {
            d_w_gain[j] += (dg * f64::from(hist.current_z_t[j])) as f32;
        }
        d_b_gain += dg as f32;
        active_counts[2] = 1;
    }

    // 4. Multi-candidate ranking cross-entropy term
    if use_rank {
        let wr = f64::from(weights.ranking);
        let mut scores = Vec::with_capacity(win.candidates.len());
        for (ci, cand) in win.candidates.iter().enumerate() {
            let val_i: f64 = f64::from(pred.jev_head.compute_value.b_value)
                + pred
                    .jev_head
                    .compute_value
                    .w_value
                    .iter()
                    .zip(cand_ys_64[ci].iter())
                    .map(|(&w, &y)| f64::from(w) * y)
                    .sum::<f64>();
            scores.push(val_i - f64::from(cost_lambda) * f64::from(cand.expected_cost));
        }
        let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
        let sum_e: f64 = exps.iter().sum();
        let ce = (max_s + sum_e.ln()) - scores[win.chosen_idx];
        total_loss += wr * ce;
        for ci in 0..win.candidates.len() {
            let d_score = wr * ((exps[ci] / sum_e) - if ci == win.chosen_idx { 1.0 } else { 0.0 });
            for j in 0..d {
                d_y_per_cand[ci][j] +=
                    (d_score * f64::from(pred.jev_head.compute_value.w_value[j])) as f32;
                if stage == CompositeTrainingStage::S2 {
                    d_w_value[j] += (d_score * cand_ys_64[ci][j]) as f32;
                }
            }
            if stage == CompositeTrainingStage::S2 {
                d_b_value += d_score as f32;
            }
        }
        active_counts[3] = 1;
    }

    let mut acc_p_in_w = vec![0.0_f32; jam_d * d];
    let mut acc_p_in_b = vec![0.0_f32; jam_d];
    let mut acc_p_cond_w = vec![0.0_f32; jam_d * a];
    let mut acc_p_cond_b = vec![0.0_f32; jam_d];
    let mut acc_u = vec![0.0_f32; d * rank];
    let mut acc_v = vec![0.0_f32; rank * jam_d];
    let mut acc_c = vec![0.0_f32; d];
    let mut acc_gate = 0.0_f32;
    let mut acc_z_t = vec![0.0_f32; d];
    let mut acc_lora = tensvode_model_jam::JamLoraGradients::default();

    if use_rank {
        for (ci, cand) in win.candidates.iter().enumerate() {
            let (_, g) = pred.forward_backward_candidate_train(&hist, cand, &d_y_per_cand[ci])?;
            add_inplace(&mut acc_p_in_w, &g.d_p_in_weight);
            add_inplace(&mut acc_p_in_b, &g.d_p_in_bias);
            add_inplace(&mut acc_p_cond_w, &g.d_p_cond_weight);
            add_inplace(&mut acc_p_cond_b, &g.d_p_cond_bias);
            add_inplace(&mut acc_u, &g.bridge_bwd.d_u_mat);
            add_inplace(&mut acc_v, &g.bridge_bwd.d_v_mat);
            add_inplace(&mut acc_c, &g.bridge_bwd.d_bias);
            acc_gate += g.bridge_bwd.d_gate;
            add_inplace(&mut acc_z_t, &g.d_z_t);
            if stage == CompositeTrainingStage::S2 {
                merge_lora_grads(&mut acc_lora, &g.lora_grads);
            }
        }
    } else {
        let (_, g) = pred.forward_backward_candidate_train(&hist, chosen_cand, &d_y_per_cand[0])?;
        acc_p_in_w = g.d_p_in_weight;
        acc_p_in_b = g.d_p_in_bias;
        acc_p_cond_w = g.d_p_cond_weight;
        acc_p_cond_b = g.d_p_cond_bias;
        acc_u = g.bridge_bwd.d_u_mat;
        acc_v = g.bridge_bwd.d_v_mat;
        acc_c = g.bridge_bwd.d_bias;
        acc_gate = g.bridge_bwd.d_gate;
        acc_z_t = g.d_z_t;
        if stage == CompositeTrainingStage::S2 {
            acc_lora = g.lora_grads;
        }
    }

    let combined = tensvode_model_jam::JamAdapterGradients {
        d_p_in_weight: acc_p_in_w,
        d_p_in_bias: acc_p_in_b,
        d_p_cond_weight: acc_p_cond_w,
        d_p_cond_bias: acc_p_cond_b,
        bridge_bwd: tensvode_model_head::GatedBridgeBackward {
            output: y_chosen,
            delta: vec![0.0; d],
            d_base: vec![0.0; d],
            d_source: vec![0.0; jam_d],
            d_v_mat: acc_v,
            d_u_mat: acc_u,
            d_bias: acc_c,
            d_gate: acc_gate,
        },
        lora_grads: acc_lora,
        d_z_t: acc_z_t,
    };

    Ok((
        total_loss,
        combined,
        d_w_value,
        d_b_value,
        d_w_gain,
        d_b_gain,
        active_counts,
    ))
}

pub(crate) fn add_inplace(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = (f64::from(*d) + f64::from(s)) as f32;
    }
}

pub(crate) fn merge_lora_grads(
    dst: &mut tensvode_model_jam::JamLoraGradients,
    src: &tensvode_model_jam::JamLoraGradients,
) {
    for (k, (da, db)) in &src.sites {
        let entry = dst
            .sites
            .entry(k.clone())
            .or_insert_with(|| (vec![0.0; da.len()], vec![0.0; db.len()]));
        add_inplace(&mut entry.0, da);
        add_inplace(&mut entry.1, db);
    }
}

/// Executes the mandatory two-stage central finite-difference gradient check (`D08` §7.2).
pub fn verify_composite_gradients_two_stage(
    base_pred: &JamResidualPredictor,
    win: &CausalCompositeWindow,
    stage: CompositeTrainingStage,
    weights: &CompositeLossWeights,
    cost_lambda: f32,
    clock: &ClockProfileSpec,
) -> CoreResult<CompositeGradCheckReceipt> {
    use tensvode_model_head::SuccessorPredictor;

    let mut probe = base_pred.clone();
    probe.adapters.bridge.gate = 0.0;
    let hist = make_causal_history_for_window(&probe.jev_head, win, clock)?;

    // Step 1A: Bit-exact identity at `g == 0.0`
    let succs = probe.predict_batch(&hist, &win.candidates)?;
    let mut zero_gate_output_bit_identical = true;
    for (s, cand) in succs.iter().zip(win.candidates.iter()) {
        let lin = probe
            .jev_head
            .predictor
            .predict_latent(&hist.current_z_t, &cand.semantic_vector)?;
        let bits_a: Vec<u32> = s.next_jev.iter().map(|v| v.to_bits()).collect();
        let bits_b: Vec<u32> = lin.iter().map(|v| v.to_bits()).collect();
        if bits_a != bits_b {
            zero_gate_output_bit_identical = false;
        }
    }
    if !zero_gate_output_bit_identical {
        return Err(CoreError::NumericalFault(
            "g=0 composite inference failed bit-exact identity check against linear baseline",
        ));
    }

    // Step 1B: Central finite-difference on `g` at `g == 0.0`
    let eps0 = 2e-3_f32;
    let (_, g0_grads, _, _, _, _, _) =
        composite_window_loss_and_grads(&probe, win, stage, weights, cost_lambda, clock)?;
    let ana_dg0 = f64::from(g0_grads.bridge_bwd.d_gate);
    probe.adapters.bridge.gate = eps0;
    let (lp, _, _, _, _, _, _) =
        composite_window_loss_and_grads(&probe, win, stage, weights, cost_lambda, clock)?;
    probe.adapters.bridge.gate = -eps0;
    let (lm, _, _, _, _, _, _) =
        composite_window_loss_and_grads(&probe, win, stage, weights, cost_lambda, clock)?;
    probe.adapters.bridge.gate = 0.0;
    let fd_dg0 = (lp - lm) / (2.0 * f64::from(eps0));
    let denom0 = ana_dg0.abs().max(fd_dg0.abs()).max(1e-6);
    let zero_gate_rel_err = (ana_dg0 - fd_dg0).abs() / denom0;
    if zero_gate_rel_err > 1e-3 && (ana_dg0 - fd_dg0).abs() > 1e-4 {
        return Err(CoreError::NumericalFault(
            "g=0 gate gradient failed central finite-difference check (> 1e-3)",
        ));
    }

    // Step 2: Non-zero gate (`g = 0.35`, and small non-zero LoRA `B` in `S2` so `dL/dA` is non-zero!)
    probe.adapters.bridge.gate = 0.35;
    if stage == CompositeTrainingStage::S2
        && let Some(ref mut lora) = probe.lora
    {
        for ((li, sname), site) in &mut lora.sites {
            for (idx, b_val) in site.b_weight.iter_mut().enumerate() {
                *b_val = (((li + 1) * 13 + sname.len() * 7 + idx) as f32 * 0.17).sin() * 0.05;
            }
        }
    }

    let (_, ana, ana_wv, ana_bv, ana_wg, _ana_bg, _) =
        composite_window_loss_and_grads(&probe, win, stage, weights, cost_lambda, clock)?;

    let mut max_rel = 0.0_f64;
    let mut max_abs = 0.0_f64;
    let mut checked_groups = Vec::new();
    let eps = 3e-3_f64;

    let make_probe_dir = |ana_slice: &[f32], dir_k: u64, dir_seed: u64| -> Vec<f64> {
        if dir_k == 0 {
            let norm_sq: f64 = ana_slice.iter().map(|&g| f64::from(g) * f64::from(g)).sum();
            if norm_sq > 1e-16 {
                let inv = 1.0 / norm_sq.sqrt();
                return ana_slice.iter().map(|&g| f64::from(g) * inv).collect();
            }
        }
        let mut st = (dir_seed ^ dir_k) ^ 0xD1B5_4A32_D192_ED03;
        let mut v = Vec::with_capacity(ana_slice.len());
        let mut sq = 0.0_f64;
        for _ in 0..ana_slice.len() {
            st = st
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let val = ((st >> 33) as f64 / f64::from(u32::MAX >> 1)) - 1.0;
            sq += val * val;
            v.push(val);
        }
        let inv = 1.0 / sq.sqrt().max(1e-12);
        for x in &mut v {
            *x *= inv;
        }
        v
    };

    let loss_grad_scale = (ana
        .bridge_bwd
        .d_u_mat
        .iter()
        .chain(&ana.bridge_bwd.d_v_mat)
        .chain(&ana.bridge_bwd.d_bias)
        .chain(&ana.d_p_in_weight)
        .chain(&ana.d_p_cond_weight)
        .map(|&g| f64::from(g) * f64::from(g))
        .sum::<f64>())
    .sqrt()
    .max(1.0);
    let near_zero_abs_floor = 5e-5 * loss_grad_scale;
    let sig_denom_floor = 5e-2 * loss_grad_scale;

    let mut record_check = |group: &str, ana_v: f64, fd_v: f64| -> CoreResult<()> {
        let abs_e = (ana_v - fd_v).abs();
        let denom = ana_v.abs().max(fd_v.abs()).max(1e-6);
        let rel_e = abs_e / denom;
        if abs_e > max_abs {
            max_abs = abs_e;
        }
        if denom >= sig_denom_floor && rel_e > max_rel {
            max_rel = rel_e;
        }
        if rel_e > 1e-3 && abs_e > near_zero_abs_floor {
            return Err(CoreError::NumericalFault(
                "composite analytical gradient diverged from central finite difference (> 1e-3)",
            ));
        }
        if !checked_groups.iter().any(|g| g == group) {
            checked_groups.push(group.to_string());
        }
        Ok(())
    };

    let eval_dir_fd = |probe: &mut JamResidualPredictor,
                       ana_slice: &[f32],
                       dir_k: u64,
                       seed: u64,
                       slot_fn: fn(&mut JamResidualPredictor) -> &mut Vec<f32>|
     -> CoreResult<(f64, f64)> {
        let orig = slot_fn(probe).clone();
        let u = make_probe_dir(ana_slice, dir_k, seed);
        let p_plus: Vec<f32> = orig
            .iter()
            .zip(&u)
            .map(|(&p, &ui)| (f64::from(p) + eps * ui) as f32)
            .collect();
        let p_minus: Vec<f32> = orig
            .iter()
            .zip(&u)
            .map(|(&p, &ui)| (f64::from(p) - eps * ui) as f32)
            .collect();
        let ana_dir: f64 = ana_slice
            .iter()
            .zip(p_plus.iter().zip(&p_minus))
            .map(|(&g, (&pp, &pm))| f64::from(g) * (f64::from(pp) - f64::from(pm)) / (2.0 * eps))
            .sum();
        *slot_fn(probe) = p_plus;
        let (lp, _, _, _, _, _, _) =
            composite_window_loss_and_grads(probe, win, stage, weights, cost_lambda, clock)?;
        *slot_fn(probe) = p_minus;
        let (lm, _, _, _, _, _, _) =
            composite_window_loss_and_grads(probe, win, stage, weights, cost_lambda, clock)?;
        *slot_fn(probe) = orig;
        Ok((ana_dir, (lp - lm) / (2.0 * eps)))
    };

    // Check full-tensor directional derivatives across dir_k=0 (analytical grad) and dir_k=1 (random unit).
    for dir_k in 0..2_u64 {
        let (a, f) = eval_dir_fd(&mut probe, &ana.bridge_bwd.d_u_mat, dir_k, 0x100, |p| {
            &mut p.adapters.bridge.u_mat
        })?;
        record_check("bridge.u_mat", a, f)?;
        let (a, f) = eval_dir_fd(&mut probe, &ana.bridge_bwd.d_v_mat, dir_k, 0x200, |p| {
            &mut p.adapters.bridge.v_mat
        })?;
        record_check("bridge.v_mat", a, f)?;
        let (a, f) = eval_dir_fd(&mut probe, &ana.bridge_bwd.d_bias, dir_k, 0x280, |p| {
            &mut p.adapters.bridge.bias
        })?;
        record_check("bridge.bias", a, f)?;
        let (a, f) = eval_dir_fd(&mut probe, &ana.d_p_in_weight, dir_k, 0x300, |p| {
            &mut p.adapters.p_in_weight
        })?;
        record_check("adapters.p_in", a, f)?;
        let (a, f) = eval_dir_fd(&mut probe, &ana.d_p_cond_weight, dir_k, 0x400, |p| {
            &mut p.adapters.p_cond_weight
        })?;
        record_check("adapters.p_cond", a, f)?;
    }

    if stage == CompositeTrainingStage::S2 {
        let eps_f = eps as f32;
        let (a, f) = eval_dir_fd(&mut probe, &ana_wv, 0, 0x501, |p| {
            &mut p.jev_head.compute_value.w_value
        })?;
        record_check("jev.compute_value.w_value", a, f)?;
        {
            let orig_bv = probe.jev_head.compute_value.b_value;
            let (pp, pm) = (orig_bv + eps_f, orig_bv - eps_f);
            probe.jev_head.compute_value.b_value = pp;
            let (lp, _, _, _, _, _, _) =
                composite_window_loss_and_grads(&probe, win, stage, weights, cost_lambda, clock)?;
            probe.jev_head.compute_value.b_value = pm;
            let (lm, _, _, _, _, _, _) =
                composite_window_loss_and_grads(&probe, win, stage, weights, cost_lambda, clock)?;
            probe.jev_head.compute_value.b_value = orig_bv;
            record_check(
                "jev.compute_value.b_value",
                f64::from(ana_bv),
                (lp - lm) / (f64::from(pp) - f64::from(pm)),
            )?;
        }
        let (a, f) = eval_dir_fd(&mut probe, &ana_wg, 0, 0x502, |p| {
            &mut p.jev_head.compute_value.w_gain
        })?;
        record_check("jev.compute_value.w_gain", a, f)?;

        let lora_layers: Vec<usize> = probe
            .lora
            .as_ref()
            .map(|l| l.target_layers.clone())
            .unwrap_or_default();
        for li in lora_layers {
            let key = (li, "self_attn.to_qkv".to_string());
            if let Some((ana_a, ana_b)) = ana.lora_grads.sites.get(&key) {
                for (is_b, ana_s, seed_b, lbl) in [
                    (
                        false,
                        ana_a.as_slice(),
                        0x600_u64,
                        format!("jam.lora.layer{li}.a"),
                    ),
                    (
                        true,
                        ana_b.as_slice(),
                        0x700_u64,
                        format!("jam.lora.layer{li}.b"),
                    ),
                ] {
                    let orig = {
                        let s = &probe
                            .lora
                            .as_ref()
                            .ok_or(CoreError::Config("missing lora"))?
                            .sites[&key];
                        if is_b {
                            s.b_weight.clone()
                        } else {
                            s.a_weight.clone()
                        }
                    };
                    let u = make_probe_dir(ana_s, 0, seed_b + li as u64);
                    let p_plus: Vec<f32> = orig
                        .iter()
                        .zip(&u)
                        .map(|(&p, &ui)| (f64::from(p) + eps * ui) as f32)
                        .collect();
                    let p_minus: Vec<f32> = orig
                        .iter()
                        .zip(&u)
                        .map(|(&p, &ui)| (f64::from(p) - eps * ui) as f32)
                        .collect();
                    let ana_dir: f64 = ana_s
                        .iter()
                        .zip(p_plus.iter().zip(&p_minus))
                        .map(|(&g, (&pp, &pm))| {
                            f64::from(g) * (f64::from(pp) - f64::from(pm)) / (2.0 * eps)
                        })
                        .sum();
                    let set_w = |pr: &mut JamResidualPredictor, w: Vec<f32>| -> CoreResult<()> {
                        let site = pr
                            .lora
                            .as_mut()
                            .ok_or(CoreError::Config("missing lora"))?
                            .sites
                            .get_mut(&key)
                            .ok_or(CoreError::Config("missing lora key"))?;
                        if is_b {
                            site.b_weight = w;
                        } else {
                            site.a_weight = w;
                        }
                        Ok(())
                    };
                    set_w(&mut probe, p_plus)?;
                    let (lp, _, _, _, _, _, _) = composite_window_loss_and_grads(
                        &probe,
                        win,
                        stage,
                        weights,
                        cost_lambda,
                        clock,
                    )?;
                    set_w(&mut probe, p_minus)?;
                    let (lm, _, _, _, _, _, _) = composite_window_loss_and_grads(
                        &probe,
                        win,
                        stage,
                        weights,
                        cost_lambda,
                        clock,
                    )?;
                    set_w(&mut probe, orig)?;
                    record_check(&lbl, ana_dir, (lp - lm) / (2.0 * eps))?;
                }
            }
        }
    }

    Ok(CompositeGradCheckReceipt {
        zero_gate_output_bit_identical,
        zero_gate_grad_analytical: ana_dg0,
        zero_gate_grad_finite_diff: fd_dg0,
        zero_gate_rel_err,
        open_gate_max_rel_err: max_rel,
        open_gate_max_abs_err: max_abs,
        checked_groups,
    })
}

pub(crate) fn clip_grad_norm(slices: &mut [&mut [f32]], max_norm: f32) {
    let mut sq = 0.0_f64;
    for s in slices.iter() {
        for &v in s.iter() {
            sq += f64::from(v) * f64::from(v);
        }
    }
    let norm = sq.sqrt();
    if norm > f64::from(max_norm) && norm > 0.0 {
        let scale = f64::from(max_norm) / norm;
        for s in slices.iter_mut() {
            for v in s.iter_mut() {
                *v = (f64::from(*v) * scale) as f32;
            }
        }
    }
}

/// Predictor-matched replay calibration for `S1`/`S2` `JamResidualPredictor` (`§2.2` P0 #8, `A-N4-03`).
///
/// Replays `cal_windows` through `composite.jev_head.forecast_open_with_predictor(..., composite)`
/// rather than falling back to the `S0` linear predictor, fitting `(temperature, ece)` via log-grid NLL.
pub fn calibrate_composite_predictor_replay(
    composite: &JamResidualPredictor,
    cal_windows: &[CausalCompositeWindow],
    cost_lambda: f32,
    clock: &ClockProfileSpec,
) -> CoreResult<(f32, f64)> {
    composite.jev_head.validate()?;
    if cal_windows.is_empty() {
        return Err(CoreError::Config(
            "calibrate_composite_predictor_replay requires non-empty cal_windows",
        ));
    }
    let mut raw_rows: Vec<(Vec<f64>, usize)> = Vec::with_capacity(cal_windows.len());
    for cw in cal_windows {
        if cw.candidates.len() < 2 || cw.chosen_idx >= cw.candidates.len() {
            continue;
        }
        let hist = make_causal_history_for_window(&composite.jev_head, cw, clock)?;
        let open = composite.jev_head.forecast_open_with_predictor(
            &cw.raw_state_t,
            Some(&hist),
            None,
            &cw.candidates,
            cost_lambda,
            None,
            composite,
        )?;
        let mut scores = Vec::with_capacity(cw.candidates.len());
        for cand in &cw.candidates {
            let found = open
                .candidates
                .iter()
                .find(|r| r.action_id == cand.action_id)
                .ok_or(CoreError::InvalidLayout(
                    "forecast_open_with_predictor missing candidate during replay calibration",
                ))?;
            scores.push(found.rank_score);
        }
        raw_rows.push((scores, cw.chosen_idx));
    }
    if raw_rows.is_empty() {
        return Ok((1.0, 0.0));
    }

    let mut best_temp = 1.0_f32;
    let mut best_nll = f64::INFINITY;
    for step in 0..=60 {
        let log_t = -2.0_f64 + (step as f64) * (4.0 / 60.0);
        let temp = log_t.exp();
        let mut nll = 0.0_f64;
        for (scores, ci) in &raw_rows {
            let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let lse = max_s
                + scores
                    .iter()
                    .map(|&v| ((v - max_s) / temp).exp())
                    .sum::<f64>()
                    .ln();
            nll += lse - (scores[*ci] / temp);
        }
        if nll < best_nll {
            best_nll = nll;
            best_temp = temp as f32;
        }
    }

    let t = f64::from(best_temp);
    let mut bin_count = [0_usize; 10];
    let mut bin_conf = [0.0_f64; 10];
    let mut bin_acc = [0.0_f64; 10];
    for (scores, ci) in &raw_rows {
        let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = scores.iter().map(|&v| ((v - max_s) / t).exp()).collect();
        let sum_e: f64 = exps.iter().sum();
        let mut argmax = 0_usize;
        let mut max_p = 0.0_f64;
        for (i, &e) in exps.iter().enumerate() {
            let p = e / sum_e;
            if p > max_p {
                max_p = p;
                argmax = i;
            }
        }
        let b = ((max_p * 10.0).floor() as usize).min(9);
        bin_count[b] += 1;
        bin_conf[b] += max_p;
        if argmax == *ci {
            bin_acc[b] += 1.0;
        }
    }
    let total = raw_rows.len() as f64;
    let mut ece = 0.0_f64;
    for b in 0..10 {
        if bin_count[b] > 0 {
            let n_b = bin_count[b] as f64;
            ece += (n_b / total) * ((bin_acc[b] / n_b) - (bin_conf[b] / n_b)).abs();
        }
    }
    Ok((best_temp, ece))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn p0_8_action_bound_cost_permutation_invariance_paired_gain_mask_and_unified_lambda() {
        let rec = JamCompositeRecipe::default();
        assert_eq!(
            rec.cost_lambda,
            CostNormalizationSpec::default().lambda_action as f32
        );
        assert!((rec.cost_lambda - 0.05).abs() < 1e-7);

        let row_fwd = ExtractedFeatureRow {
            step_id: "step_a".into(),
            episode_id: "ep_1".into(),
            split: "train".into(),
            chosen_index: 0,
            candidate_count: 3,
            candidate_actions: vec!["read_logs".into(), "run_test".into(), "ask_user".into()],
            outcome_reward: 0.9,
            hidden: vec![0.1, -0.2, 0.3, 0.4],
            next_state_id: None,
            next_hidden: None,
        };
        let mut row_rev = row_fwd.clone();
        row_rev.candidate_actions.reverse();
        row_rev.chosen_index = 2;

        // 1. Default without host cost metadata -> uniform 0.0 cost-free policy (never idx * 0.25!)
        //    and compute_gain_target == None (never fabricated from single outcome_reward!).
        let (v3_def, wins_def) = build_episode_windows_from_rows(&[&row_fwd], 8, 0.05).unwrap();
        assert!(
            wins_def[0]
                .candidates
                .iter()
                .all(|c| c.expected_cost == 0.0)
        );
        assert_eq!(wins_def[0].compute_gain_target, None);
        assert_eq!(v3_def[0].targets.compute_gain, None);

        // 2. Action-ID-bound costs remain 100% invariant under candidate order permutation!
        let costs = BTreeMap::from([
            ("read_logs".to_string(), 25_u64),
            ("run_test".to_string(), 240_u64),
            ("ask_user".to_string(), 60_u64),
        ]);
        let paired = BTreeMap::from([("step_a".to_string(), 0.125_f32)]);
        let spec = CostNormalizationSpec::default();
        let (_, wins_fwd) = build_episode_windows_from_rows_with_supervision(
            &[&row_fwd],
            8,
            0.05,
            Some(&costs),
            &spec,
            Some(&paired),
        )
        .unwrap();
        let (_, wins_rev) = build_episode_windows_from_rows_with_supervision(
            &[&row_rev],
            8,
            0.05,
            Some(&costs),
            &spec,
            Some(&paired),
        )
        .unwrap();
        assert_eq!(wins_fwd[0].compute_gain_target, Some(0.125));
        for cf in &wins_fwd[0].candidates {
            let cr = wins_rev[0]
                .candidates
                .iter()
                .find(|x| x.action_id == cf.action_id)
                .unwrap();
            assert_eq!(cf.expected_cost.to_bits(), cr.expected_cost.to_bits());
        }
        assert!(
            (wins_fwd[0].candidates[0].expected_cost - 0.25).abs() < 1e-6
                && (wins_fwd[0].candidates[1].expected_cost - 2.40).abs() < 1e-6
        );

        // 3. Partial cost map without allow_cost_free_policy fails closed (§3.3)!
        let partial_costs = BTreeMap::from([("read_logs".to_string(), 25_u64)]);
        assert!(
            build_episode_windows_from_rows_with_supervision(
                &[&row_fwd],
                8,
                0.05,
                Some(&partial_costs),
                &spec,
                None,
            )
            .is_err()
        );
    }
}
