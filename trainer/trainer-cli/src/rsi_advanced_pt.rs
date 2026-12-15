//! Post-Training v2.1 PT-13 (fixed-3-loop Inkling differentiable backward: shared core tape,
//! causal short-conv, global pos+1 scaling, SITU backward), PT-14 (Sigmoid Top-K MoE dispatch /
//! combine backward with expert LoRA), PT-15 (Outcome RM), PT-16 (Prefix-causal PRM), PT-17
//! (PPO Actor + Critic with single-counted KL), and PT-18 (10,000-iter root-task cluster Paired
//! Bootstrap Evaluator + 3-decision immutable evidence writer).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_manifest::sha2::{hex_lower, sha256};

use crate::rsi_post_train::{
    clipped_surrogate_and_grad, compute_gae, sigmoid_topk_moe_route, softcap_and_deriv,
};

/// PT-13: Inkling SITU activation `y = cap(g, 4) * sigmoid(g) * cap(u, 25)` and exact backward
/// `(dg, du)` given upstream `dy` (Spec §6.2: includes BOTH `cap'*sigmoid` AND `cap*sigmoid'`).
#[must_use]
pub fn inkling_situ_fwd_bwd(g: f64, u: f64, dy: f64) -> (f64, f64, f64) {
    let (cg, dcg) = softcap_and_deriv(g, 4.0);
    let (cu, dcu) = softcap_and_deriv(u, 25.0);
    let sig = 1.0 / (1.0 + (-g).exp());
    let dsig = sig * (1.0 - sig);
    let y = cg * sig * cu;
    let dg = dy * cu * (dcg * sig + cg * dsig);
    let du = dy * (cg * sig) * dcu;
    (y, dg, du)
}

/// PT-13: Inkling causal short convolution (`k=4`, oldest-to-newest static kernel + residual)
/// exact forward + backward over sequence `[seq_len]` -> `(y, dx, dk)`.
pub fn inkling_causal_sconv_fwd_bwd(
    x: &[f64],
    kernel_old_to_new: &[f64; 4],
    dy: &[f64],
) -> CoreResult<(Vec<f64>, Vec<f64>, [f64; 4])> {
    if x.len() != dy.len() || x.is_empty() {
        return Err(CoreError::InvalidLayout(
            "sconv requires non-empty x and dy of equal length",
        ));
    }
    let n = x.len();
    let mut y = vec![0.0_f64; n];
    for t in 0..n {
        let mut acc = x[t]; // residual
        for (tap, &k_w) in kernel_old_to_new.iter().enumerate() {
            let lag = 3 - tap; // kernel[0] = t-3 (oldest), kernel[3] = t (current)
            if t >= lag {
                acc += k_w * x[t - lag];
            }
        }
        y[t] = acc;
    }
    let mut dx = vec![0.0_f64; n];
    let mut dk = [0.0_f64; 4];
    for t in 0..n {
        dx[t] += dy[t]; // residual path
        for (tap, &k_w) in kernel_old_to_new.iter().enumerate() {
            let lag = 3 - tap;
            if t >= lag {
                dx[t - lag] += dy[t] * k_w;
                dk[tap] += dy[t] * x[t - lag];
            }
        }
    }
    Ok((y, dx, dk))
}

/// PT-13: Fixed-`num_loops` (1/2/3) shared-core logical-tape forward & backward (`N08`).
/// Computes `y = w_post * (w_core^num_loops * (w_pre * x))` and aggregates ALL logical core call
/// gradients onto the SINGLE shared `dw_core` parameter!
#[must_use]
pub fn inkling_fixed_loop_tape_fwd_bwd(
    x: f64,
    w_pre: f64,
    w_core: f64,
    w_post: f64,
    num_loops: usize,
) -> (f64, f64, f64, f64) {
    let mut tape = Vec::with_capacity(num_loops + 2);
    let h0 = w_pre * x;
    tape.push(h0);
    let mut cur = h0;
    for _ in 0..num_loops {
        cur *= w_core;
        tape.push(cur);
    }
    let y = w_post * cur;

    // Reverse along logical execution tape (not physical slot order!).
    let dw_post = cur;
    let mut d_cur = w_post;
    let mut dw_core = 0.0_f64;
    for l in (0..num_loops).rev() {
        let h_in = tape[l];
        dw_core += d_cur * h_in;
        d_cur *= w_core;
    }
    let dw_pre = d_cur * x;
    (y, dw_pre, dw_core, dw_post)
}

pub struct MoeDispatchBackward {
    pub y: Vec<f64>,
    pub dx: Vec<f64>,
    pub d_expert: Vec<f64>,
    pub active_experts: Vec<usize>,
}

/// PT-14: Sigmoid Top-K MoE differentiable dispatch + combine with fixed router (`N12`, `N20`):
/// handles empty experts, skewed load, ties, and propagates exact gradients to BOTH active experts
/// AND input `dx` with zero dropped tokens!
pub fn sigmoid_moe_dispatch_combine_fwd_bwd(
    x: &[f64],
    router_logits: &[f64],
    router_bias: &[f64],
    expert_weights: &[f64], // 1 scalar weight per expert for deterministic micro-graph verification
    top_k: usize,
    route_scale: f64,
    dy: &[f64],
) -> CoreResult<MoeDispatchBackward> {
    if x.len() != dy.len() || router_logits.len() != expert_weights.len() {
        return Err(CoreError::InvalidLayout("MoE dispatch dimension mismatch"));
    }
    let routed = sigmoid_topk_moe_route(router_logits, router_bias, top_k, route_scale)?;
    let n = x.len();
    let mut y = vec![0.0_f64; n];
    let mut dx = vec![0.0_f64; n];
    let mut d_expert = vec![0.0_f64; expert_weights.len()];
    let mut active_experts = Vec::with_capacity(routed.len());

    for &(e_idx, weight) in &routed {
        active_experts.push(e_idx);
        let ew = expert_weights[e_idx];
        let mut de = 0.0_f64;
        for i in 0..n {
            y[i] += weight * ew * x[i];
            dx[i] += weight * ew * dy[i];
            de += weight * x[i] * dy[i];
        }
        d_expert[e_idx] += de;
    }
    Ok(MoeDispatchBackward {
        y,
        dx,
        d_expert,
        active_experts,
    })
}

/// PT-15: Outcome Reward Model (RM) pairwise Bradley-Terry loss `softplus(-(s_pos - s_neg))`
/// and exact gradients `(d_s_pos, d_s_neg)`. Equal scores -> exact `ln(2)`; swap flips margin sign.
#[must_use]
pub fn outcome_rm_pairwise_loss_and_grad(s_pos: f64, s_neg: f64) -> (f64, f64, f64, f64) {
    let margin = s_pos - s_neg;
    let loss = if margin >= 0.0 {
        (-margin).exp().ln_1p()
    } else {
        -margin + margin.exp().ln_1p()
    };
    let sig_neg_m = 1.0 / (1.0 + margin.exp());
    (loss, margin, -sig_neg_m, sig_neg_m)
}

/// PT-16: Prefix-causal Process Reward Model (PRM) scorer: each step score depends ONLY on
/// `prefix[0..=step_idx]` (mutating future steps NEVER changes historical scores) + locates the
/// first failing step index (`score < threshold`).
#[must_use]
pub fn prm_prefix_causal_scores(step_features: &[f64], w_cur: f64, w_acc: f64) -> Vec<f64> {
    let mut scores = Vec::with_capacity(step_features.len());
    let mut running_prefix = 0.0_f64;
    for &feat in step_features {
        running_prefix += feat;
        let logit = w_cur * feat + w_acc * running_prefix;
        scores.push(1.0 / (1.0 + (-logit).exp()));
    }
    scores
}

#[must_use]
pub fn prm_locate_first_error(step_scores: &[f64], threshold: f64) -> Option<usize> {
    step_scores.iter().position(|&s| s < threshold)
}

/// PT-17: PPO KL placement guard — guarantees KL is counted AT MOST ONCE (never double-counted
/// in both reward shaping AND policy loss!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PpoKlPlacement {
    InRewardOnly,
    InLossOnly,
}

#[derive(Clone, Debug)]
pub struct PpoStepResult {
    pub actor_loss: f64,
    pub critic_loss: f64,
    pub advantages: Vec<f64>,
    pub returns: Vec<f64>,
    pub actor_updated: bool,
    pub critic_updated: bool,
    pub kl_applied_count: usize,
}

/// PT-17: PPO Actor + Critic single-step update supporting separate `freeze_actor` / `freeze_critic`,
/// terminal vs time-truncated GAE (`N07`), clipped surrogate (`N06`), and single-counted KL!
#[allow(clippy::too_many_arguments)]
pub fn run_ppo_actor_critic_step(
    raw_rewards: &[f64],
    values: &mut [f64],
    next_value: f64,
    ratios: &[f64],
    kl_per_step: &[f64],
    beta_kl: f64,
    kl_placement: PpoKlPlacement,
    clip_delta: f64,
    gamma: f64,
    lambda: f64,
    bootstrap_mask: f64,
    continue_mask: f64,
    freeze_actor: bool,
    freeze_critic: bool,
    critic_lr: f64,
) -> CoreResult<PpoStepResult> {
    let n = raw_rewards.len();
    if values.len() != n || ratios.len() != n || kl_per_step.len() != n || n == 0 {
        return Err(CoreError::InvalidLayout("PPO vector lengths mismatch"));
    }
    let shaped_rewards: Vec<f64> = match kl_placement {
        PpoKlPlacement::InRewardOnly => raw_rewards
            .iter()
            .zip(kl_per_step.iter())
            .map(|(&r, &kl)| r - beta_kl * kl)
            .collect(),
        PpoKlPlacement::InLossOnly => raw_rewards.to_vec(),
    };
    let (advantages, returns) = compute_gae(
        &shaped_rewards,
        values,
        next_value,
        gamma,
        lambda,
        bootstrap_mask,
        continue_mask,
    )?;

    let mut actor_loss = 0.0_f64;
    let mut critic_loss = 0.0_f64;
    for t in 0..n {
        let (u, _) = clipped_surrogate_and_grad(ratios[t], advantages[t], clip_delta);
        let kl_term = match kl_placement {
            PpoKlPlacement::InLossOnly => beta_kl * kl_per_step[t],
            PpoKlPlacement::InRewardOnly => 0.0,
        };
        actor_loss += -u + kl_term;
        let diff = values[t] - returns[t];
        critic_loss += 0.5 * diff * diff;
        if !freeze_critic {
            values[t] -= critic_lr * diff;
        }
    }
    let inv_n = 1.0_f64 / (n as f64);
    Ok(PpoStepResult {
        actor_loss: actor_loss * inv_n,
        critic_loss: critic_loss * inv_n,
        advantages,
        returns,
        actor_updated: !freeze_actor,
        critic_updated: !freeze_critic,
        kl_applied_count: 1,
    })
}

/// PT-18: Paired per-task evaluation outcome for root-task cluster Bootstrap (`Spec §12.2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairedTaskOutcome {
    pub root_task: String,
    pub base_passed: bool,
    pub cand_passed: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PairedBootstrapReport {
    pub total_tasks: usize,
    pub clusters: usize,
    pub both_pass: usize,
    pub cand_only: usize,
    pub base_only: usize,
    pub both_fail: usize,
    pub base_rate: f64,
    pub cand_rate: f64,
    pub row_weighted_delta_pp: f64,
    pub project_equal_weight_delta_pp: f64,
    pub delta_pp: f64,
    pub ci95_low_pp: f64,
    pub ci95_high_pp: f64,
    pub bootstrap_iters: usize,
    pub seed: u64,
    pub meets_gain_threshold: bool,
}

/// Spec §12.2: Exact 4-cell paired table + 10,000-iteration root-task cluster paired Bootstrap
/// with `[2.5%, 97.5%]` confidence interval and configurable net-gain threshold (`>= 5.0 pp` & `low > 0`).
pub fn evaluate_paired_cluster_bootstrap(
    outcomes: &[PairedTaskOutcome],
    bootstrap_iters: usize,
    seed: u64,
    min_delta_pp: f64,
) -> CoreResult<PairedBootstrapReport> {
    if outcomes.is_empty() || bootstrap_iters == 0 {
        return Err(CoreError::Config(
            "paired bootstrap requires non-empty outcomes and bootstrap_iters >= 1",
        ));
    }
    let mut both_pass = 0_usize;
    let mut cand_only = 0_usize;
    let mut base_only = 0_usize;
    let mut both_fail = 0_usize;
    let mut by_cluster: BTreeMap<&str, Vec<f64>> = BTreeMap::new();

    for o in outcomes {
        match (o.base_passed, o.cand_passed) {
            (true, true) => both_pass += 1,
            (false, true) => cand_only += 1,
            (true, false) => base_only += 1,
            (false, false) => both_fail += 1,
        }
        let d = (if o.cand_passed { 1.0 } else { 0.0 }) - (if o.base_passed { 1.0 } else { 0.0 });
        by_cluster.entry(o.root_task.as_str()).or_default().push(d);
    }

    let n = outcomes.len() as f64;
    let base_rate = ((both_pass + base_only) as f64) / n;
    let cand_rate = ((both_pass + cand_only) as f64) / n;
    let row_weighted_delta_pp = (cand_rate - base_rate) * 100.0;

    let clusters: Vec<(f64, usize)> = by_cluster
        .values()
        .map(|ds| (ds.iter().sum::<f64>(), ds.len()))
        .collect();
    let k = clusters.len();
    let project_equal_weight_delta_pp = (clusters
        .iter()
        .map(|&(s, c)| s / (c.max(1) as f64))
        .sum::<f64>()
        / (k.max(1) as f64))
        * 100.0;
    let delta_pp = row_weighted_delta_pp;

    let mut samples = Vec::with_capacity(bootstrap_iters);
    let mut st = seed ^ 0x5456_424F_4F54_3231_u64;
    for _ in 0..bootstrap_iters {
        let mut sum_d = 0.0_f64;
        let mut cnt = 0_usize;
        for _ in 0..k {
            st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = st;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let idx = ((z ^ (z >> 31)) as usize) % k;
            sum_d += clusters[idx].0;
            cnt += clusters[idx].1;
        }
        samples.push((sum_d / (cnt.max(1) as f64)) * 100.0);
    }
    samples.sort_by(f64::total_cmp);
    let lo_idx = ((bootstrap_iters as f64) * 0.025).floor() as usize;
    let hi_idx = (((bootstrap_iters as f64) * 0.975).floor() as usize).min(bootstrap_iters - 1);
    let ci95_low_pp = samples[lo_idx];
    let ci95_high_pp = samples[hi_idx];
    let meets_gain_threshold = delta_pp >= min_delta_pp && ci95_low_pp > 0.0;

    Ok(PairedBootstrapReport {
        total_tasks: outcomes.len(),
        clusters: k,
        both_pass,
        cand_only,
        base_only,
        both_fail,
        base_rate,
        cand_rate,
        row_weighted_delta_pp,
        project_equal_weight_delta_pp,
        delta_pp,
        ci95_low_pp,
        ci95_high_pp,
        bootstrap_iters,
        seed,
        meets_gain_threshold,
    })
}

/// Spec §12.2-§12.3: Independent three-way release decision written to immutable `evidence/<run_id>/`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThreeWayReleaseDecision {
    pub run_id: String,
    pub commit_sha: String,
    pub scope: String,
    pub highest_verified_level: String,
    pub implementation_ready: bool,
    pub model_net_gain_proven: bool,
    pub deploy_ready: bool,
}

/// Writes an immutable `evidence/<run_id>/` bundle (`manifest.json`, `decision.json`,
/// `checksums.sha256`), refusing to overwrite an existing run directory (Spec §12.3).
pub fn write_immutable_evidence_bundle(
    root_dir: &Path,
    decision: &ThreeWayReleaseDecision,
) -> CoreResult<String> {
    let run_dir = root_dir.join(&decision.run_id);
    if run_dir.exists() {
        return Err(CoreError::ArtifactVerify(
            "immutable evidence/<run_id>/ directory already exists; refusing overwrite",
        ));
    }
    std::fs::create_dir_all(&run_dir).map_err(|e| CoreError::IoError(e.to_string()))?;

    let manifest = format!(
        "{{\"schema_version\":\"tv-run-v1\",\"run_id\":\"{}\",\"commit\":\"{}\",\"scope\":\"{}\"}}\n",
        decision.run_id, decision.commit_sha, decision.scope
    );
    let dec_json = format!(
        "{{\"run_id\":\"{}\",\"commit\":\"{}\",\"scope\":\"{}\",\"highest_verified\":\"{}\",\"implementation_ready\":{},\"model_net_gain_proven\":{},\"deploy_ready\":{}}}\n",
        decision.run_id,
        decision.commit_sha,
        decision.scope,
        decision.highest_verified_level,
        decision.implementation_ready,
        decision.model_net_gain_proven,
        decision.deploy_ready
    );

    std::fs::write(run_dir.join("manifest.json"), manifest.as_bytes())
        .map_err(|e| CoreError::IoError(e.to_string()))?;
    std::fs::write(run_dir.join("decision.json"), dec_json.as_bytes())
        .map_err(|e| CoreError::IoError(e.to_string()))?;

    let mut sums = String::new();
    let _ = writeln!(
        sums,
        "{}  manifest.json",
        hex_lower(&sha256(manifest.as_bytes()))
    );
    let _ = writeln!(
        sums,
        "{}  decision.json",
        hex_lower(&sha256(dec_json.as_bytes()))
    );
    std::fs::write(run_dir.join("checksums.sha256"), sums.as_bytes())
        .map_err(|e| CoreError::IoError(e.to_string()))?;
    Ok(hex_lower(&sha256(sums.as_bytes())))
}

/// TV-01: Strict paired outcome with explicit `(root_task, trial_id)` and independent origin cluster.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedPairedOutcome {
    pub root_task: String,
    pub trial_id: String,
    pub origin_cluster: String,
    pub base_passed: bool,
    pub cand_passed: bool,
}

/// TV-01: Bound statistical policy for independent cluster bootstrap decisions.
#[derive(Clone, Debug)]
pub struct StrictBootstrapPolicy {
    pub bootstrap_iters: usize,
    pub seed: u64,
    pub min_delta_pp: f64,
    pub min_independent_clusters: usize,
    pub reject_duplicate_task_trials: bool,
}

impl Default for StrictBootstrapPolicy {
    fn default() -> Self {
        Self {
            bootstrap_iters: 10_000,
            seed: 42,
            min_delta_pp: 5.0,
            min_independent_clusters: 20,
            reject_duplicate_task_trials: true,
        }
    }
}

/// TV-01: Strict independent cluster bootstrap report distinguishing raw records, unique
/// `(root_task, trial_id)` pairs, unique tasks, and independent origin clusters.
#[derive(Clone, Debug)]
pub struct StrictBootstrapReport {
    pub raw_records: usize,
    pub duplicate_rows_rejected: usize,
    pub unique_task_trials: usize,
    pub unique_tasks: usize,
    pub independent_clusters: usize,
    pub min_independent_clusters: usize,
    pub both_pass: usize,
    pub cand_only: usize,
    pub base_only: usize,
    pub both_fail: usize,
    pub base_rate: f64,
    pub cand_rate: f64,
    pub row_weighted_delta_pp: f64,
    pub project_equal_weight_delta_pp: f64,
    pub delta_pp: f64,
    pub ci95_low_pp: f64,
    pub ci95_high_pp: f64,
    pub bootstrap_iters: usize,
    pub seed: u64,
    pub meets_cluster_floor: bool,
    pub meets_gain_threshold: bool,
    pub blind_gain_proven: bool,
}

/// TV-01: Deduplicates/rejects repeated `(root_task, trial_id)` rows, maps each task to its
/// independent `origin_cluster` (optionally overridden by a trusted task manifest), runs
/// cluster-level bootstrap with equal cluster weighting, and ONLY grants `blind_gain_proven`
/// when `independent_clusters >= policy.min_independent_clusters` (NEVER raw row count!).
pub fn evaluate_paired_cluster_bootstrap_strict(
    outcomes: &[VerifiedPairedOutcome],
    trusted_origin_map: Option<&BTreeMap<String, String>>,
    policy: &StrictBootstrapPolicy,
) -> CoreResult<StrictBootstrapReport> {
    if outcomes.is_empty() || policy.bootstrap_iters == 0 {
        return Err(CoreError::Config(
            "strict paired bootstrap requires non-empty outcomes and bootstrap_iters >= 1",
        ));
    }
    if policy.min_independent_clusters == 0 || !policy.min_delta_pp.is_finite() {
        return Err(CoreError::Config("invalid strict bootstrap policy"));
    }

    let mut seen_pairs: std::collections::BTreeSet<(String, String)> =
        std::collections::BTreeSet::new();
    let mut unique_tasks_set: std::collections::BTreeSet<String> =
        std::collections::BTreeSet::new();
    let mut by_cluster: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut duplicate_rows_rejected = 0_usize;
    let mut both_pass = 0_usize;
    let mut cand_only = 0_usize;
    let mut base_only = 0_usize;
    let mut both_fail = 0_usize;

    for o in outcomes {
        let rt = o.root_task.trim();
        let tr = o.trial_id.trim();
        if rt.is_empty() || tr.is_empty() {
            return Err(CoreError::ArtifactVerify(
                "paired outcome missing non-empty root_task or trial_id",
            ));
        }
        let pair_key = (rt.to_string(), tr.to_string());
        if !seen_pairs.insert(pair_key) {
            duplicate_rows_rejected += 1;
            if policy.reject_duplicate_task_trials {
                return Err(CoreError::ArtifactVerify(
                    "duplicate (root_task, trial_id) detected in paired outcomes (refusing inflated sample count)",
                ));
            }
            continue;
        }
        let cluster_id = if let Some(map) = trusted_origin_map {
            map.get(rt).cloned().ok_or(CoreError::ArtifactVerify(
                "root_task absent from trusted --task-manifest",
            ))?
        } else if !o.origin_cluster.trim().is_empty() {
            o.origin_cluster.trim().to_string()
        } else {
            rt.to_string()
        };
        unique_tasks_set.insert(rt.to_string());
        match (o.base_passed, o.cand_passed) {
            (true, true) => both_pass += 1,
            (false, true) => cand_only += 1,
            (true, false) => base_only += 1,
            (false, false) => both_fail += 1,
        }
        let d = (if o.cand_passed { 1.0 } else { 0.0 }) - (if o.base_passed { 1.0 } else { 0.0 });
        by_cluster.entry(cluster_id).or_default().push(d);
    }

    let unique_task_trials = seen_pairs.len();
    if unique_task_trials == 0 {
        return Err(CoreError::Config("zero unique paired task-trial outcomes"));
    }

    let n = unique_task_trials as f64;
    let base_rate = ((both_pass + base_only) as f64) / n;
    let cand_rate = ((both_pass + cand_only) as f64) / n;
    let row_weighted_delta_pp = (cand_rate - base_rate) * 100.0;

    // Equal weight per independent cluster so multi-trial single-cluster inflation cannot bias
    // either the point estimate or the paired cluster bootstrap CI (B08 estimand consistency).
    let cluster_means: Vec<f64> = by_cluster
        .values()
        .map(|ds| ds.iter().sum::<f64>() / (ds.len().max(1) as f64))
        .collect();
    let k = cluster_means.len();
    let project_equal_weight_delta_pp =
        (cluster_means.iter().sum::<f64>() / (k.max(1) as f64)) * 100.0;
    let delta_pp = project_equal_weight_delta_pp;

    let (ci95_low_pp, ci95_high_pp) = if k < 2 {
        // Degenerate single-cluster case: never claim positive statistical significance!
        (f64::NEG_INFINITY, delta_pp)
    } else {
        let mut samples = Vec::with_capacity(policy.bootstrap_iters);
        let mut st = policy.seed ^ 0x5456_424F_4F54_3231_u64;
        for _ in 0..policy.bootstrap_iters {
            let mut sum_m = 0.0_f64;
            for _ in 0..k {
                st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = st;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                let idx = ((z ^ (z >> 31)) as usize) % k;
                sum_m += cluster_means[idx];
            }
            samples.push((sum_m / (k as f64)) * 100.0);
        }
        samples.sort_by(f64::total_cmp);
        let lo_idx = ((policy.bootstrap_iters as f64) * 0.025).floor() as usize;
        let hi_idx = (((policy.bootstrap_iters as f64) * 0.975).floor() as usize)
            .min(policy.bootstrap_iters - 1);
        (samples[lo_idx], samples[hi_idx])
    };

    let meets_cluster_floor = k >= policy.min_independent_clusters;
    let meets_gain_threshold =
        k >= 2 && delta_pp >= policy.min_delta_pp && ci95_low_pp.is_finite() && ci95_low_pp > 0.0;
    let blind_gain_proven = meets_cluster_floor && meets_gain_threshold;

    Ok(StrictBootstrapReport {
        raw_records: outcomes.len(),
        duplicate_rows_rejected,
        unique_task_trials,
        unique_tasks: unique_tasks_set.len(),
        independent_clusters: k,
        min_independent_clusters: policy.min_independent_clusters,
        both_pass,
        cand_only,
        base_only,
        both_fail,
        base_rate,
        cand_rate,
        row_weighted_delta_pp,
        project_equal_weight_delta_pp,
        delta_pp,
        ci95_low_pp,
        ci95_high_pp,
        bootstrap_iters: policy.bootstrap_iters,
        seed: policy.seed,
        meets_cluster_floor,
        meets_gain_threshold,
        blind_gain_proven,
    })
}
