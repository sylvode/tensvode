//! Multi-step ordered trajectory schema (`tv-jev-transition/v3`), strict causal/acyclic
//! validation, group-split-before-augmentation, and D16 representation-collapse + 5-control
//! forecast evaluation suite.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_distillation_feature::exact_centered_covariance_spectrum;
use tensvode_model_head::{
    CandidateBinding, CausalJepaTransition, ForecastHeadV3, ForecastSupervisionTargets,
    TargetEncoderMode,
};
use tensvode_model_ir::sha256_hex;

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
        if !matches!(
            rec.split.as_str(),
            "train" | "val" | "calibrate" | "test" | "blind_test"
        ) {
            return Err(CoreError::Config(
                "transition split must be train, val, calibrate, test, or blind_test",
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

/// D16 representation-collapse diagnostics for forecast latent embeddings (`D07`, `F08`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReprCollapseDiagnostics {
    pub sample_count: usize,
    pub latent_dim: usize,
    pub effective_rank: f64,
    pub theoretical_max_rank: usize,
    pub sample_limited: bool,
    pub zero_variance_dims: usize,
    pub dead_channels: usize,
    pub collapsed: bool,
}

/// Computes exact centered covariance / `n x n` Gram eigenspectrum effective rank
/// (`exp(-sum p ln p) <= min(d, n - 1)`), supporting 384-D JAM latent representations and
/// detecting collinear 1-D collapse (e.g. `[-1,-1], [0,0], [1,1]` -> `effective_rank == 1.0`) (`D07`, `F08`).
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

    // Exact centered covariance / sample Gram spectrum (raised budget >= 1024 so 384-D & 768-D JAM run exact!).
    let max_gram_dim = n.min(d).max(1024);
    let max_gram_work = 536_870_912_usize.max(n.saturating_mul(d).saturating_mul(n.min(d)));
    let (_eigs, rank_opt, cov_trace) =
        exact_centered_covariance_spectrum(latents, max_gram_dim, max_gram_work)?;
    let theoretical_max_rank = n.saturating_sub(1).min(d);
    let sample_limited = n.saturating_sub(1) < d;
    let effective_rank = if cov_trace <= 1e-12 {
        0.0
    } else {
        rank_opt.unwrap_or(0.0).min(theoretical_max_rank as f64)
    };
    // Separate true rank collapse from small-sample `n == 2` ceiling (`theoretical_max_rank == 1`).
    let collapsed = zero_variance_dims == d
        || dead_channels == d
        || cov_trace <= 1e-12
        || (theoretical_max_rank >= 2 && effective_rank < 1.5);
    Ok(ReprCollapseDiagnostics {
        sample_count: n,
        latent_dim: d,
        effective_rank,
        theoretical_max_rank,
        sample_limited,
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
        // F08 fix: Keep the shared online/target state representation fixed (`z_ts[i]` -> `z_nexts[i]`)
        // and replace ONLY `random_head.predictor` so the random control strictly isolates predictor gain!
        let p_rand = random_head
            .predictor
            .predict_latent(&z_ts[i], &samples[i].1)?;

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

/// Ordered multi-step causal transition sample preserving real `(family_id, trajectory_id, step_t)`
/// and masking missing `observed_next` instead of renumbering `0 -> 1` or synthesizing centroids (`D01`, `D07`, `F08`).
#[derive(Clone, Debug)]
pub struct OrderedTransitionSampleV3 {
    pub family_id: String,
    pub trajectory_id: String,
    pub trajectory_num_id: u64,
    pub step_t: u64,
    pub successor_step: Option<u64>,
    pub obs_time_s: f32,
    pub state_t: Vec<f32>,
    pub candidates: Vec<CandidateBinding>,
    pub chosen_action_id: String,
    pub observed_next: Option<Vec<f32>>,
    pub targets: ForecastSupervisionTargets,
    pub terminal: bool,
}

/// Strictly disjoint 4-way group-first dataset split (`train`, `val`, `calibrate`, `blind_test`) (`D07`).
#[derive(Clone, Debug)]
pub struct GroupedTransitionSplitsV3 {
    pub train: Vec<OrderedTransitionSampleV3>,
    pub val: Vec<OrderedTransitionSampleV3>,
    pub calibrate: Vec<OrderedTransitionSampleV3>,
    pub blind_test: Vec<OrderedTransitionSampleV3>,
    pub train_group_digest: String,
    pub val_group_digest: String,
    pub calibrate_group_digest: String,
    pub blind_test_group_digest: String,
}

fn digest_group_ids<'a>(items: impl Iterator<Item = &'a OrderedTransitionSampleV3>) -> String {
    let mut fams = BTreeSet::new();
    let mut trajs = BTreeSet::new();
    for s in items {
        fams.insert(s.family_id.as_str());
        trajs.insert(s.trajectory_id.as_str());
    }
    let joined = format!(
        "families={}|trajectories={}",
        fams.into_iter().collect::<Vec<_>>().join(","),
        trajs.into_iter().collect::<Vec<_>>().join(",")
    );
    sha256_hex(joined.as_bytes())
}

/// Splits ordered transitions strictly by `family_id` (verifying `0` cross-family trajectory reuse
/// and `0` cross-split transition edges) BEFORE constructing any causal windows (`D07`, `F08`).
pub fn group_split_ordered_transitions_v3(
    samples: &[OrderedTransitionSampleV3],
) -> CoreResult<GroupedTransitionSplitsV3> {
    if samples.is_empty() {
        return Err(CoreError::Config(
            "OrderedTransitionSampleV3 dataset must not be empty",
        ));
    }
    let mut traj_family: BTreeMap<&str, &str> = BTreeMap::new();
    let mut family_order: Vec<String> = Vec::new();
    let mut seen_fam: BTreeSet<String> = BTreeSet::new();
    for s in samples {
        if s.family_id.trim().is_empty() || s.trajectory_id.trim().is_empty() {
            return Err(CoreError::Config(
                "OrderedTransitionSampleV3 requires non-empty family_id and trajectory_id",
            ));
        }
        if let Some(&prev) = traj_family.get(s.trajectory_id.as_str()) {
            if prev != s.family_id.as_str() {
                return Err(CoreError::Config(
                    "trajectory_id mapped to multiple family_ids in group split",
                ));
            }
        } else {
            traj_family.insert(s.trajectory_id.as_str(), s.family_id.as_str());
        }
        if seen_fam.insert(s.family_id.clone()) {
            family_order.push(s.family_id.clone());
        }
    }
    family_order.sort();
    if family_order.len() < 4 {
        return Err(CoreError::Config(
            "4-way group split (train/val/calibrate/blind_test) requires >= 4 distinct task families",
        ));
    }

    let mut fam_assignment: BTreeMap<&str, &str> = BTreeMap::new();
    let n_fam = family_order.len();
    for (idx, fam) in family_order.iter().enumerate() {
        let bucket = if idx == n_fam - 1 {
            "blind_test"
        } else if idx == n_fam - 2 {
            "calibrate"
        } else if idx == n_fam - 3 {
            "val"
        } else {
            "train"
        };
        fam_assignment.insert(fam.as_str(), bucket);
    }

    let mut train = Vec::new();
    let mut val = Vec::new();
    let mut calibrate = Vec::new();
    let mut blind_test = Vec::new();
    for s in samples {
        match *fam_assignment.get(s.family_id.as_str()).unwrap_or(&"train") {
            "train" => train.push(s.clone()),
            "val" => val.push(s.clone()),
            "calibrate" => calibrate.push(s.clone()),
            "blind_test" => blind_test.push(s.clone()),
            _ => unreachable!(),
        }
    }

    // Double-check zero cross-split family or trajectory overlap.
    fn collect_split_keys(xs: &[OrderedTransitionSampleV3]) -> (BTreeSet<&str>, BTreeSet<&str>) {
        let f = xs.iter().map(|s| s.family_id.as_str()).collect();
        let t = xs.iter().map(|s| s.trajectory_id.as_str()).collect();
        (f, t)
    }
    let sets = [
        collect_split_keys(&train),
        collect_split_keys(&val),
        collect_split_keys(&calibrate),
        collect_split_keys(&blind_test),
    ];
    for i in 0..sets.len() {
        for j in (i + 1)..sets.len() {
            if !sets[i].0.is_disjoint(&sets[j].0) || !sets[i].1.is_disjoint(&sets[j].1) {
                return Err(CoreError::ArtifactVerify(
                    "group split invariant violated: cross-split family or trajectory overlap",
                ));
            }
        }
    }

    let train_group_digest = digest_group_ids(train.iter());
    let val_group_digest = digest_group_ids(val.iter());
    let calibrate_group_digest = digest_group_ids(calibrate.iter());
    let blind_test_group_digest = digest_group_ids(blind_test.iter());
    Ok(GroupedTransitionSplitsV3 {
        train,
        val,
        calibrate,
        blind_test,
        train_group_digest,
        val_group_digest,
        calibrate_group_digest,
        blind_test_group_digest,
    })
}

/// Stage 1 of separated v3 lifecycle (`D01`, `D07`): fits `ForecastHeadV3` strictly on `train_samples`
/// preserving real `(trajectory_num_id, step_t, successor_step)` and masking missing `observed_next`.
pub fn fit_forecast_v3(
    hidden_dim: usize,
    latent_dim: usize,
    action_dim: usize,
    train_samples: &[OrderedTransitionSampleV3],
    steps: usize,
    lr: f32,
    seed: u64,
) -> CoreResult<(ForecastHeadV3, f32, f32, usize)> {
    if train_samples.is_empty() || steps == 0 || !lr.is_finite() || lr <= 0.0 {
        return Err(CoreError::Config(
            "fit_forecast_v3 requires non-empty train_samples, steps >= 1, and finite lr > 0",
        ));
    }
    let mut head = ForecastHeadV3::try_new(
        hidden_dim,
        latent_dim,
        action_dim,
        TargetEncoderMode::Frozen,
        seed,
    )?;

    // Bound step size by the Lipschitz constant `2 * (||z_t||^2 + ||a||^2 + 1) / latent_dim` so
    // unclipped linear SGD contracts monotonically (`1 - lr * L >= 0.3`) on high-norm real LLM states
    // while keeping `safe_lr == lr` on unit-norm fixtures.
    let mut max_feat_sq = 1.0_f32;
    for sample in train_samples {
        if sample.state_t.len() == hidden_dim {
            let z = head.target_encoder.encode_stop_grad(&sample.state_t)?;
            let z_sq: f32 = z.iter().map(|&v| v * v).sum();
            let a_sq: f32 = sample
                .candidates
                .first()
                .map_or(1.0, |c| c.semantic_vector.iter().map(|&v| v * v).sum());
            max_feat_sq = max_feat_sq.max(z_sq + a_sq + 1.0);
        }
    }
    let safe_lr = lr.min(0.35 * (latent_dim as f32) / max_feat_sq);

    let mut loss_start = 0.0_f32;
    let mut loss_end = 0.0_f32;
    let mut valid_edges = 0_usize;

    for step_idx in 0..steps {
        let mut step_loss_sum = 0.0_f64;
        let mut step_count = 0_usize;
        for sample in train_samples {
            if sample.state_t.len() != hidden_dim {
                return Err(CoreError::InvalidLayout(
                    "OrderedTransitionSampleV3 state_t hidden_dim mismatch",
                ));
            }
            let chosen = sample
                .candidates
                .iter()
                .find(|c| c.action_id == sample.chosen_action_id)
                .ok_or(CoreError::Config(
                    "chosen_action_id missing from cutoff-time candidates in fit_forecast_v3",
                ))?;
            let z_t = head.encode_online_state(&sample.state_t)?;

            if let Some(ref next_h) = sample.observed_next {
                if next_h.len() != hidden_dim {
                    return Err(CoreError::InvalidLayout(
                        "OrderedTransitionSampleV3 observed_next hidden_dim mismatch",
                    ));
                }
                let succ_step = sample.successor_step.unwrap_or(sample.step_t + 1);
                if succ_step <= sample.step_t {
                    return Err(CoreError::Config(
                        "OrderedTransitionSampleV3 requires successor_step > step_t",
                    ));
                }
                if step_idx == 0 {
                    valid_edges += 1;
                }
                let trans = CausalJepaTransition {
                    trajectory_id: sample.trajectory_num_id,
                    step_t: sample.step_t,
                    feature_observed_step: sample.step_t,
                    successor_step: succ_step,
                    successor_trajectory_id: sample.trajectory_num_id,
                    contains_future_outcome: false,
                    state_t: sample.state_t.clone(),
                    action_emb: chosen.semantic_vector.clone(),
                    successor_state: next_h.clone(),
                };
                let l_tr =
                    head.predictor
                        .train_transition_step(&trans, &head.target_encoder, safe_lr)?;
                step_loss_sum += f64::from(l_tr);
                step_count += 1;

                let pred_succ = head
                    .predictor
                    .predict_latent(&z_t, &chosen.semantic_vector)?;
                let l_cv = head.compute_value.train_step_separated(
                    &z_t,
                    &sample.targets,
                    Some(&pred_succ),
                    safe_lr * 0.5,
                )?;
                if l_cv.active_terms > 0 {
                    step_loss_sum += f64::from(l_cv.total_loss);
                }
            } else {
                // Missing observed_next (terminal/truncated): 0 successor loss, never zero-filled!
                let l_cv = head.compute_value.train_step_separated(
                    &z_t,
                    &sample.targets,
                    None,
                    safe_lr * 0.5,
                )?;
                if l_cv.active_terms > 0 {
                    step_loss_sum += f64::from(l_cv.total_loss);
                    step_count += 1;
                }
            }
        }
        let mean_l = if step_count > 0 {
            (step_loss_sum / (step_count as f64)) as f32
        } else {
            0.0
        };
        if step_idx == 0 {
            loss_start = mean_l;
        }
        loss_end = mean_l;
    }

    if valid_edges == 0 {
        return Err(CoreError::Config(
            "fit_forecast_v3 requires >= 1 real observed_next successor edge in train split",
        ));
    }
    Ok((head, loss_start, loss_end, valid_edges))
}

/// Stage 2 of separated v3 lifecycle (`D01`, `D07`): fits candidate softmax temperature `T > 0`
/// strictly on `calibrate_samples` via log-grid NLL minimization without mutating model weights,
/// returning `(fitted_temperature, calibrated_ece)`.
pub fn calibrate_forecast_v3(
    head: &ForecastHeadV3,
    calibrate_samples: &[OrderedTransitionSampleV3],
    cost_lambda: f32,
) -> CoreResult<(f32, f64)> {
    head.validate()?;
    if calibrate_samples.is_empty() {
        return Err(CoreError::Config(
            "calibrate_forecast_v3 requires non-empty calibrate_samples",
        ));
    }
    let mut raw_rows: Vec<(Vec<f64>, usize)> = Vec::with_capacity(calibrate_samples.len());
    for s in calibrate_samples {
        if s.candidates.len() < 2 {
            continue;
        }
        let open = head.forecast_open(&s.state_t, None, &s.candidates, cost_lambda, None)?;
        let mut scores = Vec::with_capacity(s.candidates.len());
        let mut chosen_idx = None;
        for (i, cand) in s.candidates.iter().enumerate() {
            let found = open
                .candidates
                .iter()
                .find(|r| r.action_id == cand.action_id)
                .ok_or(CoreError::InvalidLayout(
                    "forecast_open missing candidate during calibration",
                ))?;
            scores.push(found.rank_score);
            if cand.action_id == s.chosen_action_id {
                chosen_idx = Some(i);
            }
        }
        if let Some(ci) = chosen_idx {
            raw_rows.push((scores, ci));
        }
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

    // Compute 10-bin Expected Calibration Error (ECE) at `best_temp`.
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

/// Disjoint evaluation report emitted by [`evaluate_forecast_v3`] (`D01`, `D07`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ForecastSeparatedEvalReport {
    pub eval_samples: usize,
    pub eval_trajectories: usize,
    pub valid_successor_edges: usize,
    pub successor_mse: f64,
    pub top1_accuracy: f64,
    pub ece: f64,
    pub ci95_top1: (f64, f64),
    pub repr_health: Option<ReprCollapseDiagnostics>,
}

/// Stage 3 of separated v3 lifecycle (`D01`, `D07`): evaluates `head` strictly on a disjoint
/// held-out split (`val` or `blind_test`) with trajectory-level bootstrap 95% CI.
pub fn evaluate_forecast_v3(
    head: &ForecastHeadV3,
    eval_samples: &[OrderedTransitionSampleV3],
    calibration_temp: f32,
    cost_lambda: f32,
) -> CoreResult<ForecastSeparatedEvalReport> {
    head.validate()?;
    if eval_samples.is_empty() {
        return Err(CoreError::Config(
            "evaluate_forecast_v3 requires non-empty disjoint eval_samples",
        ));
    }
    let temp = f64::from(calibration_temp.max(1e-3));
    let mut mse_sum = 0.0_f64;
    let mut valid_edges = 0_usize;
    let mut pred_latents = Vec::new();
    let mut traj_hits: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    let mut bin_count = [0_usize; 10];
    let mut bin_conf = [0.0_f64; 10];
    let mut bin_acc = [0.0_f64; 10];
    let mut ranked_count = 0_usize;
    let mut top1_hits = 0_usize;

    for s in eval_samples {
        let open = head.forecast_open(&s.state_t, None, &s.candidates, cost_lambda, None)?;
        let best_id = &open.candidates[0].action_id;
        let hit = best_id == &s.chosen_action_id;
        if hit {
            top1_hits += 1;
        }
        ranked_count += 1;
        let entry = traj_hits.entry(s.trajectory_id.as_str()).or_insert((0, 0));
        if hit {
            entry.0 += 1;
        }
        entry.1 += 1;

        // Calibrated top-1 confidence for ECE
        let scores: Vec<f64> = open.candidates.iter().map(|c| c.rank_score).collect();
        let max_s = scores[0];
        let sum_e: f64 = scores.iter().map(|&v| ((v - max_s) / temp).exp()).sum();
        let max_p = (1.0 / sum_e).clamp(0.0, 1.0);
        let b = ((max_p * 10.0).floor() as usize).min(9);
        bin_count[b] += 1;
        bin_conf[b] += max_p;
        if hit {
            bin_acc[b] += 1.0;
        }

        if let Some(ref next_h) = s.observed_next {
            let chosen = s
                .candidates
                .iter()
                .find(|c| c.action_id == s.chosen_action_id)
                .ok_or(CoreError::Config(
                    "chosen_action_id missing in evaluate_forecast_v3",
                ))?;
            let z_t = head.encode_online_state(&s.state_t)?;
            let z_next = head.target_encoder.encode_stop_grad(next_h)?;
            let pred = head
                .predictor
                .predict_latent(&z_t, &chosen.semantic_vector)?;
            let mse = pred
                .iter()
                .zip(z_next.iter())
                .map(|(&a, &b)| {
                    let d = f64::from(a) - f64::from(b);
                    d * d
                })
                .sum::<f64>()
                / (pred.len().max(1) as f64);
            mse_sum += mse;
            valid_edges += 1;
            pred_latents.push(pred);
        }
    }

    let top1_accuracy = (top1_hits as f64) / (ranked_count.max(1) as f64);
    let successor_mse = if valid_edges > 0 {
        mse_sum / (valid_edges as f64)
    } else {
        0.0
    };
    let mut ece = 0.0_f64;
    for b in 0..10 {
        if bin_count[b] > 0 {
            let n_b = bin_count[b] as f64;
            let tot = ranked_count.max(1) as f64;
            ece += (n_b / tot) * ((bin_acc[b] / n_b) - (bin_conf[b] / n_b)).abs();
        }
    }

    // Paired trajectory-unit bootstrap 95% CI (`D07` §7.3).
    let traj_accs: Vec<f64> = traj_hits
        .values()
        .map(|&(h, tot)| (h as f64) / (tot.max(1) as f64))
        .collect();
    let ci95_top1 = if traj_accs.len() >= 2 {
        let m = traj_accs.len();
        let mut boot = Vec::with_capacity(400);
        let mut rng: u64 = 0xD07F_08CA_FEBA_BE01;
        for _ in 0..400 {
            let mut sum = 0.0_f64;
            for _ in 0..m {
                rng = rng
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                sum += traj_accs[((rng >> 33) as usize) % m];
            }
            boot.push(sum / (m as f64));
        }
        boot.sort_by(f64::total_cmp);
        (boot[10], boot[389])
    } else {
        (top1_accuracy, top1_accuracy)
    };

    let repr_health = if pred_latents.len() >= 2 {
        Some(check_repr_collapse_d16(&pred_latents)?)
    } else {
        None
    };

    Ok(ForecastSeparatedEvalReport {
        eval_samples: eval_samples.len(),
        eval_trajectories: traj_hits.len(),
        valid_successor_edges: valid_edges,
        successor_mse,
        top1_accuracy,
        ece,
        ci95_top1,
        repr_health,
    })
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

    #[test]
    fn d07_collinear_points_yield_rank_one_and_384d_gram_spectrum_works() {
        // F08 mandatory counterexample: 3 collinear points `[-1,-1], [0,0], [1,1]` have a rank-1
        // centered covariance matrix (`effective_rank == 1.0`, `collapsed == true`)!
        let collinear = vec![vec![-1.0_f32, -1.0], vec![0.0_f32, 0.0], vec![1.0_f32, 1.0]];
        let diag_col = check_repr_collapse_d16(&collinear).unwrap();
        assert!(
            (diag_col.effective_rank - 1.0).abs() < 1e-6,
            "collinear 3-point set must have spectral effective_rank == 1.0, got {}",
            diag_col.effective_rank
        );
        assert!(
            diag_col.collapsed,
            "collinear rank-1 set must report collapsed=true"
        );

        // Small-sample `n == 2` in 384-D is honestly marked `sample_limited = true` without false collapse!
        let mut two_384 = vec![vec![0.0_f32; 384], vec![0.0_f32; 384]];
        for j in 0..384 {
            two_384[0][j] = ((j as f32) * 0.11).sin();
            two_384[1][j] = ((j as f32) * 0.11).cos();
        }
        let diag_small = check_repr_collapse_d16(&two_384).unwrap();
        assert!(diag_small.sample_limited);
        assert_eq!(diag_small.theoretical_max_rank, 1);
        assert!(!diag_small.collapsed);

        // Full 384-D JAM-width multi-sample batch runs exact Gram spectrum (`> 256` old limit) and yields rank > 4.
        let mut rich_384 = Vec::with_capacity(12);
        for i in 0..12 {
            let row: Vec<f32> = (0..384)
                .map(|j| {
                    (((i + 1) * (j + 3)) as f32 * 0.073).sin() + ((i * 17 + j) as f32 * 0.029).cos()
                })
                .collect();
            rich_384.push(row);
        }
        let diag_384 = check_repr_collapse_d16(&rich_384).unwrap();
        assert_eq!(diag_384.latent_dim, 384);
        assert!(
            diag_384.effective_rank > 4.0,
            "expected rich 384-D batch effective_rank > 4.0, got {}",
            diag_384.effective_rank
        );
        assert!(!diag_384.collapsed);
    }
}
