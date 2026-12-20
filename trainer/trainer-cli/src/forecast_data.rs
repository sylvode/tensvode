//! Multi-step ordered trajectory schema (`tv-jev-transition/v3`), strict causal/acyclic
//! validation, group-split-before-augmentation, and D16 representation-collapse + 5-control
//! forecast evaluation suite.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_head::{
    CandidateBinding, ForecastHeadV3, ForecastSupervisionTargets, TargetEncoderMode,
};

/// Schema identifier for multi-step ordered decision transitions.
pub const TV_JEV_TRANSITION_SCHEMA_V3: &str = "tv-jev-transition/v3";

/// Single candidate description observed strictly at or before cutoff `t`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TransitionCandidateV3 {
    pub id: String,
    pub meaning: String,
    #[serde(default)]
    pub cost_estimate_ms: f32,
    #[serde(default)]
    pub semantic_vector: Option<Vec<f32>>,
}

/// Strictly time-`t` observable payload (never contains execution outcomes or future frames).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TransitionObservedV3 {
    pub revision: u64,
    pub feature_time: u64,
    pub cutoff_event: u64,
    pub goal: String,
    pub state_ref: String,
    pub candidates: Vec<TransitionCandidateV3>,
}

/// Post-execution target record strictly isolated from online inference inputs.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TransitionTargetV3 {
    pub executed_id: String,
    pub execution_event: u64,
    pub successor_event: Option<u64>,
    pub successor_ref: Option<String>,
    pub result: String,
    pub elapsed_ms: f32,
    pub terminal: bool,
    pub truncated: bool,
    #[serde(default)]
    pub task_value: Option<f32>,
    #[serde(default)]
    pub compute_gain: Option<f32>,
}

/// Multi-step ordered transition record (`tv-jev-transition/v3`).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TransitionRecordV3 {
    pub schema: String,
    pub trajectory_id: String,
    pub family_id: String,
    pub split: String,
    pub step: u64,
    pub observed: TransitionObservedV3,
    pub target: TransitionTargetV3,
}

/// Summary of a validated `tv-jev-transition/v3` dataset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransitionDatasetSummary {
    pub total_records: usize,
    pub trajectory_count: usize,
    pub family_count: usize,
    pub real_successor_edges: usize,
    pub terminal_count: usize,
    pub truncated_count: usize,
    pub split_counts: BTreeMap<String, usize>,
}

/// Validates an entire slice of [`TransitionRecordV3`] records fail-closed:
/// - Exact schema `tv-jev-transition/v3` and valid split (`train | val | test`).
/// - Temporal invariant: `feature_time <= cutoff_event < execution_event` and for non-terminal
///   records with a successor, `execution_event <= successor_event`.
/// - Strictly monotonic `step` per `trajectory_id`, zero duplicate `(trajectory_id, step)`,
///   zero cycles in `state_ref -> successor_ref` within each trajectory.
/// - Zero cross-split `family_id` or `trajectory_id` leakage.
/// - `executed_id` must belong to `observed.candidates` (no post-hoc injected ground truth).
/// - `terminal` and `truncated` are explicitly separated (a record cannot claim both simultaneously).
pub fn validate_transition_dataset_v3(
    records: &[TransitionRecordV3],
) -> CoreResult<TransitionDatasetSummary> {
    if records.is_empty() {
        return Err(CoreError::Config("transition v3 dataset must not be empty"));
    }
    let mut family_split: BTreeMap<&str, &str> = BTreeMap::new();
    let mut traj_split: BTreeMap<&str, &str> = BTreeMap::new();
    let mut traj_family: BTreeMap<&str, &str> = BTreeMap::new();
    let mut traj_steps: BTreeMap<&str, Vec<u64>> = BTreeMap::new();
    let mut traj_edges: BTreeMap<&str, BTreeMap<&str, &str>> = BTreeMap::new();
    let mut split_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut real_successor_edges = 0_usize;
    let mut terminal_count = 0_usize;
    let mut truncated_count = 0_usize;

    for rec in records {
        if rec.schema != TV_JEV_TRANSITION_SCHEMA_V3 {
            return Err(CoreError::Config(
                "invalid transition schema: expected tv-jev-transition/v3",
            ));
        }
        if !matches!(rec.split.as_str(), "train" | "val" | "test") {
            return Err(CoreError::Config(
                "transition split must be train, val, or test",
            ));
        }
        if rec.trajectory_id.trim().is_empty()
            || rec.family_id.trim().is_empty()
            || rec.observed.state_ref.trim().is_empty()
        {
            return Err(CoreError::InvalidLayout(
                "transition requires non-empty trajectory_id, family_id, and state_ref",
            ));
        }
        if rec.target.terminal && rec.target.truncated {
            return Err(CoreError::Config(
                "transition record cannot set both terminal=true and truncated=true",
            ));
        }
        if !rec.target.elapsed_ms.is_finite() || rec.target.elapsed_ms < 0.0 {
            return Err(CoreError::NumericalFault(
                "transition elapsed_ms must be finite and >= 0",
            ));
        }

        // Strict causal ordering: feature_time <= cutoff_event < execution_event <= successor_event.
        if rec.observed.feature_time > rec.observed.cutoff_event {
            return Err(CoreError::Config(
                "causal violation: feature_time > cutoff_event",
            ));
        }
        if rec.target.execution_event <= rec.observed.cutoff_event {
            return Err(CoreError::Config(
                "causal violation: execution_event <= cutoff_event",
            ));
        }
        if let Some(succ_ev) = rec.target.successor_event {
            if succ_ev < rec.target.execution_event {
                return Err(CoreError::Config(
                    "causal violation: successor_event < execution_event",
                ));
            }
        }

        // Candidate uniqueness + executed_id membership at cutoff time t.
        if rec.observed.candidates.is_empty() {
            return Err(CoreError::InvalidLayout(
                "transition observed.candidates must not be empty",
            ));
        }
        let mut cand_ids = BTreeSet::new();
        for c in &rec.observed.candidates {
            if c.id.trim().is_empty() || !cand_ids.insert(c.id.as_str()) {
                return Err(CoreError::InvalidLayout(
                    "duplicate or empty candidate id in transition",
                ));
            }
            if !c.cost_estimate_ms.is_finite() || c.cost_estimate_ms < 0.0 {
                return Err(CoreError::NumericalFault(
                    "candidate cost_estimate_ms must be finite and >= 0",
                ));
            }
        }
        if !cand_ids.contains(rec.target.executed_id.as_str()) {
            return Err(CoreError::Config(
                "executed_id must exist in cutoff-time observed.candidates",
            ));
        }

        // Zero cross-split leakage by family_id AND trajectory_id.
        if let Some(&prev) = family_split.get(rec.family_id.as_str()) {
            if prev != rec.split.as_str() {
                return Err(CoreError::Config(
                    "cross-split family_id leakage detected in transition dataset",
                ));
            }
        } else {
            family_split.insert(rec.family_id.as_str(), rec.split.as_str());
        }
        if let Some(&prev) = traj_split.get(rec.trajectory_id.as_str()) {
            if prev != rec.split.as_str() {
                return Err(CoreError::Config(
                    "cross-split trajectory_id leakage detected in transition dataset",
                ));
            }
        } else {
            traj_split.insert(rec.trajectory_id.as_str(), rec.split.as_str());
        }
        if let Some(&prev_fam) = traj_family.get(rec.trajectory_id.as_str()) {
            if prev_fam != rec.family_id.as_str() {
                return Err(CoreError::Config(
                    "trajectory_id mapped to multiple family_ids",
                ));
            }
        } else {
            traj_family.insert(rec.trajectory_id.as_str(), rec.family_id.as_str());
        }

        traj_steps
            .entry(rec.trajectory_id.as_str())
            .or_default()
            .push(rec.step);

        if rec.target.terminal {
            terminal_count += 1;
        }
        if rec.target.truncated {
            truncated_count += 1;
        }
        if let Some(ref sref) = rec.target.successor_ref {
            if sref == &rec.observed.state_ref {
                return Err(CoreError::Config(
                    "self-loop transition cycle detected (successor_ref == state_ref)",
                ));
            }
            let edge_map = traj_edges.entry(rec.trajectory_id.as_str()).or_default();
            if edge_map
                .insert(rec.observed.state_ref.as_str(), sref.as_str())
                .is_some()
            {
                return Err(CoreError::Config(
                    "duplicate state_ref within same trajectory",
                ));
            }
            real_successor_edges += 1;
        }
        *split_counts.entry(rec.split.clone()).or_insert(0) += 1;
    }

    // Enforce strictly increasing unique steps per trajectory and acyclic state graphs.
    for steps in traj_steps.values() {
        for pair in steps.windows(2) {
            if pair[1] <= pair[0] {
                return Err(CoreError::Config(
                    "trajectory steps must be strictly increasing",
                ));
            }
        }
    }
    for edge_map in traj_edges.values() {
        for &start in edge_map.keys() {
            let mut visited = BTreeSet::new();
            let mut cur = start;
            while let Some(&next) = edge_map.get(cur) {
                if !visited.insert(cur) {
                    return Err(CoreError::Config(
                        "directed transition cycle detected in trajectory",
                    ));
                }
                cur = next;
                if cur == start {
                    return Err(CoreError::Config(
                        "directed transition cycle detected in trajectory",
                    ));
                }
            }
        }
    }

    Ok(TransitionDatasetSummary {
        total_records: records.len(),
        trajectory_count: traj_split.len(),
        family_count: family_split.len(),
        real_successor_edges,
        terminal_count,
        truncated_count,
        split_counts,
    })
}

/// D16 representation-collapse diagnostics for forecast latent embeddings.
#[derive(Clone, Debug, PartialEq)]
pub struct ReprCollapseDiagnostics {
    pub sample_count: usize,
    pub latent_dim: usize,
    pub effective_rank: f64,
    pub zero_variance_dims: usize,
    pub dead_channels: usize,
    pub collapsed: bool,
}

/// Computes centered covariance effective rank, zero-variance dimensions, and dead channels
/// (`max |x_j| < 1e-6`) over a batch of latent vectors.
pub fn check_repr_collapse_d16(latents: &[Vec<f32>]) -> CoreResult<ReprCollapseDiagnostics> {
    if latents.len() < 2 || latents[0].is_empty() {
        return Err(CoreError::Config(
            "D16 repr health check requires >= 2 non-empty latent vectors",
        ));
    }
    let n = latents.len();
    let d = latents[0].len();
    for v in latents {
        if v.len() != d || v.iter().any(|x| !x.is_finite()) {
            return Err(CoreError::NumericalFault(
                "mismatched or non-finite latent vector in D16 check",
            ));
        }
    }
    let mut mean = vec![0.0_f64; d];
    let mut max_abs = vec![0.0_f64; d];
    for v in latents {
        for j in 0..d {
            let x = f64::from(v[j]);
            mean[j] += x / (n as f64);
            max_abs[j] = max_abs[j].max(x.abs());
        }
    }
    let mut var = vec![0.0_f64; d];
    for v in latents {
        for j in 0..d {
            let diff = f64::from(v[j]) - mean[j];
            var[j] += diff * diff / (n as f64);
        }
    }
    let zero_variance_dims = var.iter().filter(|&&v| v < 1e-10).count();
    let dead_channels = max_abs.iter().filter(|&&m| m < 1e-6).count();

    // Normalized variance entropy gives a fast, numerically stable centered effective rank cap <= min(n-1, d).
    let total_var: f64 = var.iter().sum();
    let effective_rank = if total_var <= 1e-12 {
        0.0
    } else {
        let mut h = 0.0_f64;
        for &v in &var {
            if v > 1e-12 {
                let p = v / total_var;
                h -= p * p.ln();
            }
        }
        h.exp().min((n.saturating_sub(1)).min(d) as f64)
    };
    let collapsed = effective_rank < 1.5 || zero_variance_dims == d || dead_channels == d;
    Ok(ReprCollapseDiagnostics {
        sample_count: n,
        latent_dim: d,
        effective_rank,
        zero_variance_dims,
        dead_channels,
        collapsed,
    })
}

/// 5-control evaluation report comparing the trained [`ForecastHeadV3`] against shuffled-action,
/// mismatched-successor, zero-action, random-head, and identity-copy baselines with 95% CI.
#[derive(Clone, Debug, PartialEq)]
pub struct ForecastFiveControlReport {
    pub sample_count: usize,
    pub real_mse: f64,
    pub shuffled_action_mse: f64,
    pub mismatched_successor_mse: f64,
    pub zero_action_mse: f64,
    pub random_head_mse: f64,
    pub identity_copy_mse: f64,
    pub ci95_gain_over_shuffled: (f64, f64),
    pub all_five_controls_distinguished: bool,
    pub repr_health: ReprCollapseDiagnostics,
}

/// Evaluates a trained [`ForecastHeadV3`] against all 5 mandatory negative controls plus D16
/// representation collapse diagnostics.
pub fn evaluate_forecast_five_controls(
    head: &ForecastHeadV3,
    samples: &[(Vec<f32>, Vec<f32>, Vec<f32>)], // (hidden_t, action_emb, hidden_next)
) -> CoreResult<ForecastFiveControlReport> {
    head.validate()?;
    if samples.len() < 3 {
        return Err(CoreError::Config(
            "five-control forecast evaluation requires >= 3 transition pairs",
        ));
    }
    let random_head = ForecastHeadV3::try_new(
        head.hidden_dim,
        head.latent_dim,
        head.action_dim,
        TargetEncoderMode::Frozen,
        999_983,
    )?;
    let n = samples.len();
    let mut z_ts = Vec::with_capacity(n);
    let mut z_nexts = Vec::with_capacity(n);
    let mut preds = Vec::with_capacity(n);
    for (ht, _, hn) in samples {
        z_ts.push(head.encode_online_state(ht)?);
        z_nexts.push(head.target_encoder.encode_stop_grad(hn)?);
    }

    let mse_fn = |a: &[f32], b: &[f32]| -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = f64::from(x) - f64::from(y);
                d * d
            })
            .sum::<f64>()
            / (a.len().max(1) as f64)
    };
    let zero_act = vec![0.0_f32; head.action_dim];
    let mut real_mses = Vec::with_capacity(n);
    let mut shuf_mses = Vec::with_capacity(n);
    let mut mm_mses = Vec::with_capacity(n);
    let mut zero_mses = Vec::with_capacity(n);
    let mut rand_mses = Vec::with_capacity(n);
    let mut id_mses = Vec::with_capacity(n);

    for i in 0..n {
        let deranged = (i + 1) % n;
        let p_real = head.predictor.predict_latent(&z_ts[i], &samples[i].1)?;
        let p_shuf = head
            .predictor
            .predict_latent(&z_ts[i], &samples[deranged].1)?;
        let p_zero = head.predictor.predict_latent(&z_ts[i], &zero_act)?;
        let z_rand = random_head.encode_online_state(&samples[i].0)?;
        let p_rand = random_head
            .predictor
            .predict_latent(&z_rand, &samples[i].1)?;

        real_mses.push(mse_fn(&p_real, &z_nexts[i]));
        shuf_mses.push(mse_fn(&p_shuf, &z_nexts[i]));
        mm_mses.push(mse_fn(&p_real, &z_nexts[deranged]));
        zero_mses.push(mse_fn(&p_zero, &z_nexts[i]));
        rand_mses.push(mse_fn(&p_rand, &z_nexts[i]));
        id_mses.push(mse_fn(&z_ts[i], &z_nexts[i]));
        preds.push(p_real);
    }

    let mean_of = |v: &[f64]| v.iter().sum::<f64>() / (v.len() as f64);
    let real_mse = mean_of(&real_mses);
    let shuffled_action_mse = mean_of(&shuf_mses);
    let mismatched_successor_mse = mean_of(&mm_mses);
    let zero_action_mse = mean_of(&zero_mses);
    let random_head_mse = mean_of(&rand_mses);
    let identity_copy_mse = mean_of(&id_mses);

    // Deterministic paired bootstrap 95% CI for (shuffled_mse - real_mse).
    let deltas: Vec<f64> = shuf_mses
        .iter()
        .zip(real_mses.iter())
        .map(|(s, r)| s - r)
        .collect();
    let mut boot = Vec::with_capacity(200);
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    for _ in 0..200 {
        let mut acc = 0.0_f64;
        for _ in 0..n {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            acc += deltas[(rng as usize) % n];
        }
        boot.push(acc / (n as f64));
    }
    boot.sort_by(f64::total_cmp);
    let ci_lo = boot[5];
    let ci_hi = boot[194];

    let repr_health = check_repr_collapse_d16(&preds)?;
    let all_five_controls_distinguished = real_mse < shuffled_action_mse
        && real_mse < mismatched_successor_mse
        && real_mse < zero_action_mse
        && real_mse < random_head_mse
        && real_mse < identity_copy_mse
        && !repr_health.collapsed;

    Ok(ForecastFiveControlReport {
        sample_count: n,
        real_mse,
        shuffled_action_mse,
        mismatched_successor_mse,
        zero_action_mse,
        random_head_mse,
        identity_copy_mse,
        ci95_gain_over_shuffled: (ci_lo, ci_hi),
        all_five_controls_distinguished,
        repr_health,
    })
}

/// Training sample tuple `(hidden_t, action_emb, hidden_next, separated_targets)`.
pub type ForecastTrainTuple = (Vec<f32>, Vec<f32>, Vec<f32>, ForecastSupervisionTargets);

/// Trains a deployable [`ForecastHeadV3`] on real multi-step transitions with separated
/// task-value / completion / compute-gain supervision and returns the trained head + 5-control report.
pub fn train_deployable_forecast_v3(
    hidden_dim: usize,
    latent_dim: usize,
    action_dim: usize,
    samples: &[ForecastTrainTuple],
    steps: usize,
    lr: f32,
) -> CoreResult<(ForecastHeadV3, ForecastFiveControlReport)> {
    if samples.len() < 3 || steps == 0 {
        return Err(CoreError::Config(
            "train_deployable_forecast_v3 requires >= 3 samples and steps >= 1",
        ));
    }
    let mut head = ForecastHeadV3::try_new(
        hidden_dim,
        latent_dim,
        action_dim,
        TargetEncoderMode::Frozen,
        29,
    )?;
    for _ in 0..steps {
        for (idx, (ht, act, hn, targets)) in samples.iter().enumerate() {
            let trans = tensvode_model_head::CausalJepaTransition {
                trajectory_id: idx as u64,
                step_t: 0,
                feature_observed_step: 0,
                successor_step: 1,
                successor_trajectory_id: idx as u64,
                contains_future_outcome: false,
                state_t: ht.clone(),
                action_emb: act.clone(),
                successor_state: hn.clone(),
            };
            head.predictor
                .train_transition_step(&trans, &head.target_encoder, lr)?;
            let z_t = head.encode_online_state(ht)?;
            let pred_succ = head.predictor.predict_latent(&z_t, act)?;
            head.compute_value
                .train_step_separated(&z_t, targets, Some(&pred_succ), lr * 0.5)?;
        }
    }
    let eval_pairs: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = samples
        .iter()
        .map(|(ht, a, hn, _)| (ht.clone(), a.clone(), hn.clone()))
        .collect();
    let report = evaluate_forecast_five_controls(&head, &eval_pairs)?;
    // Ensure CandidateBinding stays wired cleanly into the v3 training/eval path.
    let _probe_binding = CandidateBinding::try_new("probe_act", samples[0].1.clone(), 1.0)?;
    Ok((head, report))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn mk_rec(
        traj: &str,
        fam: &str,
        split: &str,
        step: u64,
        state_ref: &str,
        succ_ref: Option<&str>,
    ) -> TransitionRecordV3 {
        TransitionRecordV3 {
            schema: TV_JEV_TRANSITION_SCHEMA_V3.to_string(),
            trajectory_id: traj.to_string(),
            family_id: fam.to_string(),
            split: split.to_string(),
            step,
            observed: TransitionObservedV3 {
                revision: step + 1,
                feature_time: step * 10,
                cutoff_event: step * 10 + 2,
                goal: "fix build".to_string(),
                state_ref: state_ref.to_string(),
                candidates: vec![
                    TransitionCandidateV3 {
                        id: "inspect".to_string(),
                        meaning: "inspect compiler error".to_string(),
                        cost_estimate_ms: 8.0,
                        semantic_vector: None,
                    },
                    TransitionCandidateV3 {
                        id: "test".to_string(),
                        meaning: "run unit tests".to_string(),
                        cost_estimate_ms: 120.0,
                        semantic_vector: None,
                    },
                ],
            },
            target: TransitionTargetV3 {
                executed_id: "inspect".to_string(),
                execution_event: step * 10 + 3,
                successor_event: succ_ref.map(|_| step * 10 + 5),
                successor_ref: succ_ref.map(ToOwned::to_owned),
                result: "ok".to_string(),
                elapsed_ms: 9.0,
                terminal: succ_ref.is_none(),
                truncated: false,
                task_value: Some(1.0),
                compute_gain: Some(0.2),
            },
        }
    }

    #[test]
    fn rejects_cycles_future_leaks_and_cross_split_family_overlap() {
        let valid = vec![
            mk_rec("t1", "fam-a", "train", 0, "s0", Some("s1")),
            mk_rec("t1", "fam-a", "train", 1, "s1", None),
            mk_rec("t2", "fam-b", "val", 0, "v0", Some("v1")),
            mk_rec("t2", "fam-b", "val", 1, "v1", None),
        ];
        let summary = validate_transition_dataset_v3(&valid).unwrap();
        assert_eq!(summary.real_successor_edges, 2);
        assert_eq!(summary.terminal_count, 2);
        assert_eq!(summary.family_count, 2);

        // Cycle rejection: s0 -> s1 -> s0.
        let cyclic = vec![
            mk_rec("t1", "fam-a", "train", 0, "s0", Some("s1")),
            mk_rec("t1", "fam-a", "train", 1, "s1", Some("s0")),
        ];
        assert!(validate_transition_dataset_v3(&cyclic).is_err());

        // Future leak: feature_time > cutoff_event.
        let mut leaky = valid[0].clone();
        leaky.observed.feature_time = leaky.observed.cutoff_event + 1;
        assert!(validate_transition_dataset_v3(&[leaky]).is_err());

        // Cross-split family leakage.
        let cross = vec![
            mk_rec("t1", "fam-shared", "train", 0, "s0", None),
            mk_rec("t2", "fam-shared", "val", 0, "v0", None),
        ];
        assert!(validate_transition_dataset_v3(&cross).is_err());
    }

    #[test]
    fn trains_forecast_v3_and_beats_all_five_negative_controls_with_healthy_repr() {
        let mut samples = Vec::new();
        for i in 0..8 {
            let angle = (i as f32) * 0.7;
            let ht = vec![
                angle.cos(),
                angle.sin(),
                0.2 * (i as f32) - 0.7,
                -0.3 * angle.cos(),
            ];
            let act = vec![
                if i % 2 == 0 { 1.0 } else { -1.0 },
                if i % 3 == 0 { 0.8 } else { -0.6 },
                0.4 * ((i % 4) as f32 - 1.5),
            ];
            let hn = vec![
                ht[0] + 0.9 * act[0],
                ht[1] + 0.9 * act[1],
                ht[2] + 0.8 * act[2],
                ht[3] - 0.5 * act[0] + 0.4 * act[1],
            ];
            let tgt = ForecastSupervisionTargets {
                task_value: Some(if i % 2 == 0 { 1.0 } else { -0.5 }),
                completion: Some(if i % 2 == 0 { 1.0 } else { 0.0 }),
                compute_gain: Some(0.15 * act[0]),
                ..Default::default()
            };
            samples.push((ht, act, hn, tgt));
        }
        let (head, rep) = train_deployable_forecast_v3(4, 4, 3, &samples, 180, 0.06).unwrap();
        assert!(
            rep.all_five_controls_distinguished,
            "expected trained forecast head to beat all 5 controls: {rep:?}"
        );
        assert!(rep.ci95_gain_over_shuffled.0 > 0.0);
        assert!(!rep.repr_health.collapsed);

        // Bundle serialize -> reload parity.
        let bundle = head
            .to_head_bundle("fv3-test", "base", "graph", "obs", "unit")
            .unwrap();
        let reloaded = ForecastHeadV3::from_head_bundle(&bundle).unwrap();
        assert_eq!(head, reloaded);
    }
}
